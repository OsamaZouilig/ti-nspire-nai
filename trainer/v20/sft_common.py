"""
Shared OOD-hardened Stage 2 SFT dataset builder, Stage-1 replay mixer, and
Q4_0 STE-QAT trainer loop for nAI v2.1 (EN and FR).
"""

from __future__ import annotations

import math
import os
import random
import re
import sys
import time
from dataclasses import asdict
from typing import Callable, List, Optional, Sequence, Tuple, Union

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
MAX_SFT_TOKENS = 220
REPLAY_FRAC = 0.20

_CAS_SPAN_RE = re.compile(r"<cas>(.*?)</cas>", re.DOTALL)
_PLOT_SPAN_RE = re.compile(r"<plot>(.*?)</plot>", re.DOTALL)
_CAS_ALLOWED_CMDS = ("diff(", "integrate(", "solve(", "factor(", "expand(", "abs(", "angle(")


def validate_tool_tags(text: str) -> Tuple[int, int, int, List[str]]:
    """Validate `<calc>`, `<cas>`, and `<plot>` spans in `text`.

    Returns `(n_calc, n_cas, n_plot, errors)`.
    """
    errors: List[str] = []

    calc_checks = validate_calc_tags(text)
    for expr, _, err in calc_checks:
        if err != 0:
            errors.append(f"invalid <calc> '{expr}' (err={err})")

    stripped_cas = _CAS_SPAN_RE.sub("", text)
    if "<cas>" in stripped_cas or "</cas>" in stripped_cas:
        errors.append("unbalanced <cas> tag")
    cas_matches = list(_CAS_SPAN_RE.finditer(text))
    for m in cas_matches:
        payload = m.group(1).strip()
        if not payload or len(payload) > 88:
            errors.append(f"invalid <cas> length '{payload}'")
        elif not payload.startswith(_CAS_ALLOWED_CMDS):
            errors.append(f"unsupported <cas> command '{payload}'")

    stripped_plot = _PLOT_SPAN_RE.sub("", text)
    if "<plot>" in stripped_plot or "</plot>" in stripped_plot:
        errors.append("unbalanced <plot> tag")
    plot_matches = list(_PLOT_SPAN_RE.finditer(text))
    for m in plot_matches:
        payload = m.group(1).strip()
        if not payload or len(payload) > 68:
            errors.append(f"invalid <plot> length '{payload}'")

    return len(calc_checks), len(cas_matches), len(plot_matches), errors


def _normalize_mode(tag_mode: Union[bool, str]) -> str:
    if isinstance(tag_mode, bool):
        return "calc" if tag_mode else "none"
    return tag_mode


def build_sft_examples(
    tok: Tokenizer,
    pool: Sequence[Tuple[int, Callable[[random.Random], Tuple[str, str]], Union[bool, str]]],
    num_examples: int,
    seed: int,
) -> List[Tuple[List[int], List[int]]]:
    """Generate strict-ASCII <=220-token SFT pairs with tool validation and `-100` loss masking."""
    rng = random.Random(seed)
    weighted: List[Tuple[Callable[[random.Random], Tuple[str, str]], str]] = []
    for weight, fn, tag_mode in pool:
        weighted.extend([(fn, _normalize_mode(tag_mode))] * weight)

    bos_id = tok.token_to_id("<bos>")
    eos_id = tok.token_to_id("<eos>")

    examples: List[Tuple[List[int], List[int]]] = []
    counts = {"calc": 0, "cas": 0, "plot": 0}
    filtered_len = 0
    chunk_size = 8192

    while len(examples) < num_examples:
        need = num_examples - len(examples)
        batch_n = min(chunk_size, int(need * 1.05) + 64)
        prompt_strs: List[str] = []
        reply_strs: List[str] = []

        for _ in range(batch_n):
            fn, mode = weighted[rng.randrange(len(weighted))]
            q_raw, a_raw = fn(rng)
            q = sanitize_ascii(q_raw)
            a = sanitize_ascii(a_raw)
            assert is_strict_ascii(q) and is_strict_ascii(a), f"Non-ASCII in SFT example: {q!r} / {a!r}"

            n_calc, n_cas, n_plot, errs = validate_tool_tags(a)
            assert not errs, f"Tool tag validation failed in {a!r}: {errs}"

            if mode == "calc":
                assert n_calc > 0 and n_cas == 0 and n_plot == 0, f"Mode 'calc' mismatch in {a!r}"
            elif mode == "cas":
                assert n_cas > 0 and n_calc == 0 and n_plot == 0, f"Mode 'cas' mismatch in {a!r}"
            elif mode == "plot":
                assert n_plot > 0 and n_calc == 0 and n_cas == 0, f"Mode 'plot' mismatch in {a!r}"
            elif mode == "none":
                assert n_calc == 0 and n_cas == 0 and n_plot == 0, f"Mode 'none' mismatch in {a!r}"
            else:
                raise ValueError(f"Unknown mode: {mode}")

            counts["calc"] += n_calc
            counts["cas"] += n_cas
            counts["plot"] += n_plot
            prompt_strs.append(f"<|user|>{q}<|assistant|>")
            reply_strs.append(a)

        enc_prompts = tok.encode_batch(prompt_strs, add_special_tokens=False)
        enc_replies = tok.encode_batch(reply_strs, add_special_tokens=False)

        for ep, er in zip(enc_prompts, enc_replies):
            prompt_ids = [bos_id] + ep.ids
            reply_ids = er.ids + [eos_id]
            full_ids = prompt_ids + reply_ids
            if len(full_ids) > MAX_SFT_TOKENS:
                filtered_len += 1
                continue
            labels = ([-100] * len(prompt_ids)) + reply_ids
            examples.append((full_ids, labels))
            if len(examples) >= num_examples:
                break

    print(
        f"[Dataset] Built {len(examples):,} SFT pairs (<={MAX_SFT_TOKENS} tok, filtered={filtered_len}) | "
        f"<calc>={counts['calc']:,}, <cas>={counts['cas']:,}, <plot>={counts['plot']:,}",
        flush=True,
    )
    return examples


def load_core_replay_memmap(core_bin_path: Optional[str]) -> Optional[np.memmap]:
    """Open Stage-1 `train_core.bin` for 20% textbook replay to preserve Stage-1 STEM knowledge."""
    if not core_bin_path or not os.path.isfile(core_bin_path):
        print(f"[Replay] Core replay binary not found ({core_bin_path}); using pure SFT batches.", flush=True)
        return None
    mm = np.memmap(core_bin_path, dtype=np.uint16, mode="r")
    if len(mm) <= MAX_SEQ_LEN + 2:
        return None
    print(f"[Replay] Enabled {int(REPLAY_FRAC * 100)}% Stage-1 STEM replay from {core_bin_path} ({len(mm):,} tokens)", flush=True)
    return mm


def make_mixed_sft_batch(
    data: Sequence[Tuple[List[int], List[int]]],
    sft_indices: np.ndarray,
    core_mm: Optional[np.ndarray],
    rng: np.random.Generator,
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collate SFT examples mixed with optional 20% Stage-1 replay sequences into `(x, y)` tensors."""
    n_total = len(sft_indices)
    n_replay = int(round(n_total * REPLAY_FRAC)) if core_mm is not None else 0
    if n_replay > n_total // 2:
        n_replay = n_total // 2
    n_keep = n_total - n_replay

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


@torch.no_grad()
def probe_greedy_responses(
    model: LlamaModel,
    tok: Tokenizer,
    prompts: Sequence[str],
    device: torch.device,
    max_new_tokens: int = 96,
) -> None:
    """Print greedy sample generations on diagnostic prompts under active Q4 QAT weights."""
    model.eval()
    bos_id = tok.token_to_id("<bos>")
    eos_id = tok.token_to_id("<eos>")
    user_id = tok.token_to_id("<|user|>")
    for q in prompts:
        ids = [bos_id] + tok.encode(f"<|user|>{sanitize_ascii(q)}<|assistant|>", add_special_tokens=False).ids
        x = torch.tensor([ids], dtype=torch.long, device=device)
        gen_ids: List[int] = []
        for _ in range(max_new_tokens):
            if x.size(1) >= MAX_SEQ_LEN:
                break
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(x, None)
            nxt = int(torch.argmax(logits[0, -1, :]).item())
            if nxt in (eos_id, bos_id, user_id):
                break
            gen_ids.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        out = tok.decode(gen_ids, skip_special_tokens=False)
        print(f"[Probe] Q: {q!r} -> {out!r}", flush=True)
    model.train()


def run_sft_training(
    lang: str,
    pool: Sequence[Tuple[int, Callable[[random.Random], Tuple[str, str]], Union[bool, str]]],
    init_ckpt: str,
    tok_json: str,
    core_bin: Optional[str],
    out_ckpt: str,
    num_examples: int = 280_000,
    batch_size: int = 32,
    grad_accum_steps: int = 2,
    max_steps: int = 1400,
    peak_lr: float = 3.0e-4,
    min_lr: float = 1.0e-5,
    q4_qat: bool = True,
    seed: int = 777,
    smoke_test: bool = False,
    probe_prompts: Optional[Sequence[str]] = None,
) -> None:
    """Fine-tune Stage-1/v2 checkpoint with Q4_0 STE-QAT, 20% replay, and cosine LR decay."""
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
        print(f"[Smoke] {init_ckpt} not present; using fresh v2.1 ({model.count_parameters():,} params) on CUDA.", flush=True)
    else:
        raise FileNotFoundError(f"Base checkpoint not found: {init_ckpt}")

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

    total_steps = 4 if smoke_test else max(1, max_steps)
    accum = max(1, grad_accum_steps)
    warmup_steps = 1 if smoke_test else min(100, max(1, total_steps // 12))
    eval_interval = 2 if smoke_test else 100
    val_batches = 2 if smoke_test else 25

    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(len(train_data))
    perm_pos = 0
    t0 = time.perf_counter()
    running_loss = 0.0
    best_val = float("inf")
    best_state = None

    print(
        f"[Train] {lang.upper()} v2.1 SFT | opt_steps={total_steps:,}, batch={batch_size}x{accum}={batch_size*accum} | "
        f"lr={peak_lr:.1e}->{min_lr:.1e} | replay={int(REPLAY_FRAC*100)}%",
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

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(accum):
            if perm_pos + batch_size > len(perm):
                perm = rng.permutation(len(train_data))
                perm_pos = 0
            idx = perm[perm_pos : perm_pos + batch_size]
            perm_pos += batch_size

            xb, yb = make_mixed_sft_batch(train_data, idx, core_mm, rng, pad_id, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(xb, None)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), yb.view(-1), ignore_index=-100)
                loss_scaled = loss / float(accum)
            loss_scaled.backward()
            step_loss += float(loss.item()) / float(accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_loss += step_loss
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

    if smoke_test:
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"[SMOKE PASS] ({lang.upper()}) peak_vram={peak_gb:.2f} GB, steps={cur}, best_val={best_val:.4f}", flush=True)
        return

    if best_state is not None:
        model.load_state_dict(best_state)
    if probe_prompts:
        probe_greedy_responses(model, tok, probe_prompts, device)

    os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)
    tmp_ckpt = f"{out_ckpt}.tmp"
    torch.save(
        {
            "model": best_state if best_state is not None else {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": asdict(cfg),
            "step": cur,
            "val_loss": best_val,
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, out_ckpt)
    print(f"[DONE] Saved v2.1 SFT checkpoint -> {out_ckpt}", flush=True)
