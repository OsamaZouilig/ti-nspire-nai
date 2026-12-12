"""
Shared OOD-hardened Stage 2 SFT dataset builder, Stage-1 replay mixer, and
anti-overfitting trainer loop for nAI v2.0 (EN and FR).
"""

from __future__ import annotations

import math
import os
import random
import sys
import time
from dataclasses import asdict
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINER_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if TRAINER_ROOT not in sys.path:
    sys.path.insert(0, TRAINER_ROOT)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from math_eval import is_strict_ascii, sanitize_ascii, validate_calc_tags  # noqa: E402
from model_v2 import LlamaModel, LlamaV2Config, build_v2_config  # noqa: E402

MAX_SEQ_LEN = 256
REPLAY_FRAC = 0.15


def build_sft_examples(
    tok: Tokenizer,
    pool: Sequence[Tuple[int, Callable[[random.Random], Tuple[str, str]], bool]],
    num_examples: int,
    seed: int,
) -> List[Tuple[List[int], List[int]]]:
    """Generate strict-ASCII SFT pairs with `<calc>` validation and `-100` prompt loss masking."""
    rng = random.Random(seed)
    weighted: List[Tuple[Callable[[random.Random], Tuple[str, str]], bool]] = []
    for weight, fn, req_calc in pool:
        weighted.extend([(fn, req_calc)] * weight)

    bos_id = tok.token_to_id("<bos>")
    eos_id = tok.token_to_id("<eos>")

    examples: List[Tuple[List[int], List[int]]] = []
    calc_count = 0
    for i in range(num_examples):
        fn, req_calc = weighted[rng.randrange(len(weighted))]
        q_raw, a_raw = fn(rng)
        q = sanitize_ascii(q_raw)
        a = sanitize_ascii(a_raw)
        assert is_strict_ascii(q) and is_strict_ascii(a), f"Non-ASCII in SFT example {i}"

        checks = validate_calc_tags(a)
        if req_calc:
            assert checks and all(err == 0 for _, _, err in checks), f"Invalid <calc> in {a!r}: {checks}"
            calc_count += len(checks)
        else:
            assert not checks, f"Unexpected <calc> in non-calc example {a!r}"

        prompt_ids = [bos_id] + tok.encode(f"<|user|>{q}<|assistant|>", add_special_tokens=False).ids
        reply_ids = tok.encode(a, add_special_tokens=False).ids + [eos_id]
        full_ids = prompt_ids + reply_ids

        if len(full_ids) > MAX_SEQ_LEN:
            full_ids = full_ids[:MAX_SEQ_LEN]
            full_ids[-1] = eos_id
            reply_len = max(1, len(full_ids) - len(prompt_ids))
            labels = ([-100] * (len(full_ids) - reply_len)) + full_ids[-reply_len:]
        else:
            labels = ([-100] * len(prompt_ids)) + reply_ids

        examples.append((full_ids, labels))

    print(
        f"[Dataset] Built {len(examples):,} SFT pairs ({calc_count:,} verified <calc> tags, 0 errors)",
        flush=True,
    )
    return examples


def load_core_replay_memmap(core_bin_path: Optional[str]) -> Optional[np.memmap]:
    """Open Stage-1 `train_core.bin` for 15% textbook replay to curb SFT over-refusal."""
    if not core_bin_path or not os.path.isfile(core_bin_path):
        print(f"[Replay] Core replay binary not found ({core_bin_path}); using pure SFT batches.", flush=True)
        return None
    mm = np.memmap(core_bin_path, dtype=np.uint16, mode="r")
    if len(mm) <= MAX_SEQ_LEN + 2:
        return None
    print(f"[Replay] Enabled 15% Stage-1 STEM replay from {core_bin_path} ({len(mm):,} tokens)", flush=True)
    return mm


def make_mixed_sft_batch(
    data: Sequence[Tuple[List[int], List[int]]],
    sft_indices: np.ndarray,
    core_mm: Optional[np.ndarray],
    rng: np.random.Generator,
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collate SFT examples mixed with optional Stage-1 replay sequences into aligned `(x, y)` tensors."""
    n_sft = len(sft_indices)
    n_replay = int(round(n_sft * REPLAY_FRAC / (1.0 - REPLAY_FRAC))) if core_mm is not None else 0
    if n_replay > n_sft // 2:
        n_replay = n_sft // 2
    n_keep = n_sft - n_replay

    sft_items = [data[int(i)] for i in sft_indices[:n_keep]]
    seq_t = max((len(x) for x, _ in sft_items), default=MAX_SEQ_LEN) - 1
    if n_replay > 0:
        seq_t = max(seq_t, MAX_SEQ_LEN - 1)
    seq_t = min(seq_t, MAX_SEQ_LEN - 1)

    bsz = n_keep + n_replay
    x_np = np.full((bsz, seq_t), pad_id, dtype=np.int64)
    y_np = np.full((bsz, seq_t), -100, dtype=np.int64)

    for b, (ids, lbls) in enumerate(sft_items):
        n = min(len(ids) - 1, seq_t)
        x_np[b, :n] = ids[:n]
        y_np[b, :n] = lbls[1 : n + 1]

    if n_replay > 0 and core_mm is not None:
        win = seq_t + 1
        starts = rng.integers(0, len(core_mm) - win, size=n_replay, dtype=np.int64)
        for j, s in enumerate(starts):
            row = np.asarray(core_mm[s : s + win], dtype=np.int64)
            x_np[n_keep + j] = row[:-1]
            y_np[n_keep + j] = row[1:]

    return (
        torch.from_numpy(x_np).to(device, non_blocking=True),
        torch.from_numpy(y_np).to(device, non_blocking=True),
    )


@torch.no_grad()
def eval_sft_val(
    model: LlamaModel,
    val_data: Sequence[Tuple[List[int], List[int]]],
    batch_size: int,
    val_batches: int,
    pad_id: int,
    device: torch.device,
) -> float:
    """Evaluate average assistant cross-entropy loss across holdout SFT batches."""
    model.eval()
    rng = np.random.default_rng(99)
    losses = []
    for _ in range(val_batches):
        idx = rng.integers(0, len(val_data), size=min(batch_size, len(val_data)))
        xb, yb = make_mixed_sft_batch(val_data, idx, None, rng, pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(xb, None)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), yb.view(-1), ignore_index=-100)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def run_sft_training(
    lang: str,
    pool: Sequence[Tuple[int, Callable[[random.Random], Tuple[str, str]], bool]],
    init_ckpt: str,
    tok_json: str,
    core_bin: Optional[str],
    out_ckpt: str,
    num_examples: int = 100_000,
    batch_size: int = 32,
    peak_lr: float = 8.0e-5,
    min_lr: float = 8.0e-6,
    target_val_loss: float = 0.025,
    max_epochs: int = 1,
    min_early_stop_steps: int = 800,
    q4_qat: bool = True,
    seed: int = 777,
    smoke_test: bool = False,
) -> None:
    """Fine-tune WSD base checkpoint with Q4_0 STE-QAT, 15% replay, and val-loss early stopping."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for Stage 2 SFT")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if not os.path.isfile(tok_json):
        raise FileNotFoundError(f"Tokenizer JSON not found: {tok_json}")
    tok = Tokenizer.from_file(tok_json)
    pad_id = tok.token_to_id("<pad>")

    n_gen = 512 if smoke_test else num_examples
    examples = build_sft_examples(tok, pool, n_gen, seed=seed)
    val_cut = max(1, int(0.96 * len(examples)))
    train_data = examples[:val_cut]
    val_data = examples[val_cut:]
    core_mm = None if smoke_test else load_core_replay_memmap(core_bin)
    print(f"[Split] ({lang.upper()}) train={len(train_data):,}, val={len(val_data):,}", flush=True)

    if os.path.isfile(init_ckpt):
        ckpt = torch.load(init_ckpt, map_location=device, weights_only=False)
        cfg = LlamaV2Config(**ckpt["config"])
        model = LlamaModel(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        print(f"[Init] Loaded {init_ckpt} (step={ckpt.get('step', '?')})", flush=True)
    elif smoke_test:
        cfg = build_v2_config(max_seq_len=MAX_SEQ_LEN)
        model = LlamaModel(cfg).to(device)
        print(f"[Smoke] {init_ckpt} not present; using fresh v2.0 ({model.count_parameters():,} params) on CUDA.", flush=True)
    else:
        raise FileNotFoundError(f"Base WSD checkpoint not found: {init_ckpt}")

    model.set_q4_qat(q4_qat)
    if q4_qat:
        print("[QAT] Enabled exact Q4_0 (group=32, fp16 scale, [-8..7]) Straight-Through Estimator", flush=True)

    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2 and "token_emb" not in n]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and not (p.dim() >= 2 and "token_emb" not in n)]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=peak_lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    steps_per_epoch = max(1, len(train_data) // batch_size)
    total_steps = 4 if smoke_test else max(1, steps_per_epoch * max_epochs)
    warmup_steps = min(100, max(1, total_steps // 10))
    eval_interval = 2 if smoke_test else 100
    val_batches = 2 if smoke_test else 25

    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(len(train_data))
    perm_pos = 0
    t0 = time.perf_counter()
    running_loss = 0.0
    best_val = float("inf")
    best_state = None
    stopped_early = False

    print(
        f"[Train] {lang.upper()} SFT | max_epochs={max_epochs} ({total_steps:,} steps, bsz={batch_size}) | "
        f"target_val_loss={target_val_loss:.3f} (anti-overfitting cap)",
        flush=True,
    )

    model.train()
    cur = 0
    for step in range(total_steps):
        if step < warmup_steps:
            lr = peak_lr * float(step + 1) / float(warmup_steps)
        else:
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            lr = min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (peak_lr - min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if perm_pos + batch_size > len(perm):
            perm = rng.permutation(len(train_data))
            perm_pos = 0
        idx = perm[perm_pos : perm_pos + batch_size]
        perm_pos += batch_size

        xb, yb = make_mixed_sft_batch(train_data, idx, core_mm, rng, pad_id, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(xb, None)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), yb.view(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_loss += float(loss.item())
        cur = step + 1
        if smoke_test or cur % 50 == 0 or cur == 1:
            denom = 1 if (cur == 1 or smoke_test) else 50
            print(
                f"step {cur:4d}/{total_steps} | sft_loss {running_loss / denom:.4f} | "
                f"lr {lr:.2e} | {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            running_loss = 0.0

        if cur % eval_interval == 0 or cur == total_steps:
            val_loss = eval_sft_val(model, val_data, batch_size, val_batches, pad_id, device)
            mark = ""
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = " [best]"
            print(f"[EVAL] step {cur:4d} | val_loss {val_loss:.4f} | best {best_val:.4f}{mark}", flush=True)
            if not smoke_test and cur >= min_early_stop_steps and val_loss <= target_val_loss:
                print(
                    f"[EarlyStop] Reached val_loss={val_loss:.4f} <= {target_val_loss:.4f} at step {cur}; "
                    f"halting to preserve Stage-1 STEM generalization.",
                    flush=True,
                )
                stopped_early = True
                break

    if smoke_test:
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"[SMOKE PASS] ({lang.upper()}) peak_vram={peak_gb:.2f} GB, steps={cur}, best_val={best_val:.4f}", flush=True)
        return

    os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)
    tmp_ckpt = f"{out_ckpt}.tmp"
    torch.save(
        {
            "model": best_state if best_state is not None else {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": asdict(cfg),
            "step": cur,
            "val_loss": best_val,
            "stopped_early": stopped_early,
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, out_ckpt)
    print(f"[DONE] Saved OOD-hardened v2.0 SFT checkpoint -> {out_ckpt}", flush=True)
