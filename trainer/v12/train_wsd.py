#!/usr/bin/env python3
"""
3.50B-Token Warmup-Stable-Decay (WSD) Pretraining for TI-Nspire CX II-T CAS.

Architecture (100% compatible with ~/nspire-llm/repo/nspire-llm/main.c v1.1 SMLABB):
  dim=384, hidden_dim=1120, n_layers=10, n_heads=6, n_kv_heads=2 (3:1 GQA),
  vocab_size=4096, max_seq_len=256, shared_weights=True, RMSNorm (eps=1e-5),
  SwiGLU, interleaved RoPE (theta=10000.0).
  -> 18,415,488 params | 20,741,292 B (19.78 MiB) Q8_0 | ~20.64 MiB total RAM.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from dataclasses import asdict
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

TRAINER_DIR = os.path.expanduser("~/nspire-llm/repo/trainer")
sys.path.insert(0, TRAINER_DIR)

from export_q8 import expected_q8_file_size  # noqa: E402
from model import LlamaConfig, LlamaModel  # noqa: E402

BASE_DIR = os.path.expanduser("~/nspire-llm")
CORE_BIN = os.path.join(BASE_DIR, "data", "tokenized_en", "train_core.bin")
POOL_BIN = os.path.join(BASE_DIR, "data", "tokenized_en", "train_pool.bin")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")

VAL_HOLDOUT_TOKENS = 2_000_000

TOTAL_STEPS = 53_400
WARMUP_STEPS = 1_000
DECAY_START_STEP = 45_400
PEAK_LR = 1.2e-3
MIN_LR = 1.2e-4

MICRO_BATCH = 64
SEQ_LEN = 256
GRAD_ACCUM = 4
TOKENS_PER_STEP = MICRO_BATCH * SEQ_LEN * GRAD_ACCUM  # 65,536

Z_LOSS_COEFF = 1e-4
EVAL_INTERVAL = 1_000
SAVE_INTERVAL = 2_500
KEEP_ROLLING_CKPTS = 3
VAL_BATCHES = 40
LOG_INTERVAL = 20


def build_config() -> LlamaConfig:
    return LlamaConfig(
        dim=384,
        hidden_dim=1120,
        n_layers=10,
        n_heads=6,
        n_kv_heads=2,
        vocab_size=4096,
        max_seq_len=SEQ_LEN,
        shared_weights=True,
        norm_eps=1e-5,
        rope_theta=10000.0,
    )


def get_wsd_lr_and_core_ratio(step: int) -> Tuple[float, float]:
    """Return (lr, train_core_fraction) for optimizer step index `step`."""
    if step < WARMUP_STEPS:
        lr = PEAK_LR * float(step + 1) / float(WARMUP_STEPS)
        return lr, 0.15
    if step < DECAY_START_STEP:
        return PEAK_LR, 0.15
    decay_steps = max(1, TOTAL_STEPS - DECAY_START_STEP)
    progress = min(1.0, float(step - DECAY_START_STEP + 1) / float(decay_steps))
    lr = PEAK_LR - progress * (PEAK_LR - MIN_LR)
    return lr, 0.50


def open_splits(path: str, val_tokens: int) -> Tuple[np.memmap, np.memmap]:
    mm = np.memmap(path, dtype=np.uint16, mode="r")
    n = len(mm)
    if n <= val_tokens + SEQ_LEN + 2:
        raise ValueError(f"{path} too short ({n} tokens) for holdout {val_tokens}")
    split = n - val_tokens
    return mm[:split], mm[split:]


def sample_mixed_batch(
    rng: np.random.Generator,
    core_arr: np.memmap,
    pool_arr: np.memmap,
    core_ratio: float,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a mixed batch of `batch_size` sequences of length `seq_len`."""
    n_core = int(round(batch_size * core_ratio))
    n_pool = batch_size - n_core
    win = seq_len + 1

    buf = np.empty((batch_size, win), dtype=np.int64)
    if n_core > 0:
        max_c = len(core_arr) - win
        starts_c = rng.integers(0, max_c, size=n_core, dtype=np.int64)
        for i, s in enumerate(starts_c):
            buf[i] = core_arr[s : s + win]
    if n_pool > 0:
        max_p = len(pool_arr) - win
        starts_p = rng.integers(0, max_p, size=n_pool, dtype=np.int64)
        for i, s in enumerate(starts_p):
            buf[n_core + i] = pool_arr[s : s + win]

    if n_core > 0 and n_pool > 0:
        rng.shuffle(buf, axis=0)

    t = torch.from_numpy(buf)
    if device.type == "cuda":
        t = t.pin_memory()
    x = t[:, :-1].to(device, non_blocking=True)
    y = t[:, 1:].to(device, non_blocking=True)
    return x, y


def sample_single_source_batch(
    rng: np.random.Generator,
    arr: np.memmap,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    win = seq_len + 1
    max_start = len(arr) - win
    starts = rng.integers(0, max_start, size=batch_size, dtype=np.int64)
    buf = np.empty((batch_size, win), dtype=np.int64)
    for i, s in enumerate(starts):
        buf[i] = arr[s : s + win]
    t = torch.from_numpy(buf)
    if device.type == "cuda":
        t = t.pin_memory()
    x = t[:, :-1].to(device, non_blocking=True)
    y = t[:, 1:].to(device, non_blocking=True)
    return x, y


@torch.no_grad()
def evaluate(
    eval_model: torch.nn.Module,
    val_core: np.memmap,
    val_pool: np.memmap,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    device: torch.device,
) -> Tuple[float, float, float]:
    eval_model.eval()
    rng_c = np.random.default_rng(1001)
    rng_p = np.random.default_rng(2002)

    losses_c = []
    losses_p = []
    for _ in range(n_batches):
        xc, yc = sample_single_source_batch(rng_c, val_core, batch_size, seq_len, device)
        xp, yp = sample_single_source_batch(rng_p, val_pool, batch_size, seq_len, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, lc = eval_model(xc, yc)
            _, lp = eval_model(xp, yp)
        losses_c.append(float(lc.item()))
        losses_p.append(float(lp.item()))

    eval_model.train()
    mean_c = float(np.mean(losses_c))
    mean_p = float(np.mean(losses_p))
    return mean_c, mean_p, 0.5 * (mean_c + mean_p)


def save_checkpoint(
    path: str,
    raw_model: LlamaModel,
    optimizer: torch.optim.Optimizer,
    cfg: LlamaConfig,
    step: int,
    val_core: float,
    val_pool: float,
    val_avg: float,
    best_val: float,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(cfg),
            "step": step,
            "tokens_seen": step * TOKENS_PER_STEP,
            "val_core": val_core,
            "val_pool": val_pool,
            "val_loss": val_avg,
            "best_val_loss": best_val,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def prune_rolling_checkpoints(ckpt_dir: str, keep: int) -> None:
    ckpts = sorted(glob.glob(os.path.join(ckpt_dir, "ckpt_step_*.pt")))
    if len(ckpts) > keep:
        for old in ckpts[:-keep]:
            try:
                os.remove(old)
            except OSError:
                pass


def build_optimizer(raw_model: LlamaModel, lr: float, device: torch.device) -> torch.optim.Optimizer:
    decay_params = []
    nodecay_params = []
    for name, param in raw_model.named_parameters():
        if not param.requires_grad:
            continue
        # Weight decay 0.1 strictly on 2D linear weights; 0.0 on embeddings & RMSNorms
        if param.dim() >= 2 and "token_emb" not in name:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    n_decay = sum(p.numel() for p in decay_params)
    n_nodecay = sum(p.numel() for p in nodecay_params)
    print(
        f"[Optim] AdamW decay={n_decay:,} params (wd=0.1) | "
        f"no_decay={n_nodecay:,} params (wd=0.0)",
        flush=True,
    )
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="WSD 3.5B-token pretrainer for TI-Nspire CX II.")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true", help="Run 3 steps + eval and exit")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for WSD training.")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = build_config()
    q8_bytes = expected_q8_file_size(asdict(cfg))
    raw_model = LlamaModel(cfg).to(device)
    n_params = raw_model.count_parameters()

    print("=== TI-Nspire CX II-T CAS WSD Pretraining ===", flush=True)
    print(f"Device    : {torch.cuda.get_device_name(0)} (BF16 autocast + torch.compile)", flush=True)
    print(
        f"Model     : dim={cfg.dim}, hidden_dim={cfg.hidden_dim}, n_layers={cfg.n_layers}, "
        f"n_heads={cfg.n_heads}, n_kv_heads={cfg.n_kv_heads}, V={cfg.vocab_size}, seq={cfg.max_seq_len}",
        flush=True,
    )
    print(
        f"Footprint : {n_params:,} params ({n_params / 1e6:.2f}M) | "
        f"Q8_0 = {q8_bytes:,} B ({q8_bytes / 1048576:.2f} MiB)",
        flush=True,
    )
    print(
        f"Schedule  : {TOTAL_STEPS:,} steps x {TOKENS_PER_STEP:,} tok/step = "
        f"{TOTAL_STEPS * TOKENS_PER_STEP / 1e9:.3f}B tokens",
        flush=True,
    )

    train_core, val_core = open_splits(CORE_BIN, VAL_HOLDOUT_TOKENS)
    train_pool, val_pool = open_splits(POOL_BIN, VAL_HOLDOUT_TOKENS)
    print(
        f"Data      : train_core={len(train_core):,} | val_core={len(val_core):,} | "
        f"train_pool={len(train_pool):,} | val_pool={len(val_pool):,}",
        flush=True,
    )

    optimizer = build_optimizer(raw_model, PEAK_LR, device)

    start_step = 0
    best_val = float("inf")
    last_vc, last_vp, last_va = float("nan"), float("nan"), float("nan")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        best_val = float(ckpt.get("best_val_loss", float("inf")))
        print(f"[Resume] Loaded {args.resume} at step {start_step} (best_val={best_val:.4f})", flush=True)

    compiled_model = torch.compile(raw_model)

    max_steps = (start_step + 3) if args.smoke_test else TOTAL_STEPS
    val_batches = 4 if args.smoke_test else VAL_BATCHES
    rng = np.random.default_rng(args.seed + start_step)

    t_start = time.perf_counter()
    t_log = t_start
    ce_acc = 0.0
    z_acc = 0.0
    steps_since_log = 0

    compiled_model.train()
    for step in range(start_step, max_steps):
        lr, core_ratio = get_wsd_lr_and_core_ratio(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_z = 0.0

        for _ in range(GRAD_ACCUM):
            xb, yb = sample_mixed_batch(
                rng, train_core, train_pool, core_ratio, MICRO_BATCH, SEQ_LEN, device
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = compiled_model(xb, None)
                logits_f32 = logits.float()
                ce_loss = F.cross_entropy(
                    logits_f32.view(-1, logits_f32.size(-1)),
                    yb.view(-1),
                )
                lse = torch.logsumexp(logits_f32, dim=-1)
                z_loss = Z_LOSS_COEFF * lse.pow(2).mean()
                loss = (ce_loss + z_loss) / float(GRAD_ACCUM)

            loss.backward()
            step_ce += float(ce_loss.item()) / float(GRAD_ACCUM)
            step_z += float(z_loss.item()) / float(GRAD_ACCUM)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0))
        optimizer.step()

        ce_acc += step_ce
        z_acc += step_z
        steps_since_log += 1
        cur_step = step + 1

        if args.smoke_test or cur_step == 1 or cur_step % LOG_INTERVAL == 0 or cur_step == max_steps:
            now = time.perf_counter()
            dt_win = max(1e-6, now - t_log)
            tok_s = (steps_since_log * TOKENS_PER_STEP) / dt_win
            avg_ce = ce_acc / steps_since_log
            avg_z = z_acc / steps_since_log
            elapsed_h = (now - t_start) / 3600.0
            eta_h = ((max_steps - cur_step) * TOKENS_PER_STEP) / max(1.0, tok_s) / 3600.0
            print(
                f"step {cur_step:5d}/{max_steps} ({cur_step * TOKENS_PER_STEP / 1e9:5.3f}B tok) | "
                f"ce {avg_ce:.4f} | z {avg_z:.5f} | gnorm {grad_norm:.2f} | "
                f"lr {lr:.2e} | core {int(core_ratio * 100):2d}% | "
                f"{tok_s:,.0f} tok/s | elapsed {elapsed_h:.2f}h | eta {eta_h:.2f}h",
                flush=True,
            )
            t_log = now
            ce_acc = 0.0
            z_acc = 0.0
            steps_since_log = 0

        if not args.smoke_test and (cur_step % EVAL_INTERVAL == 0 or cur_step == max_steps):
            last_vc, last_vp, last_va = evaluate(
                compiled_model, val_core, val_pool, MICRO_BATCH, SEQ_LEN, val_batches, device
            )
            saved_best = ""
            if last_va < best_val:
                best_val = last_va
                save_checkpoint(
                    os.path.join(CKPT_DIR, "best_val.pt"),
                    raw_model,
                    optimizer,
                    cfg,
                    cur_step,
                    last_vc,
                    last_vp,
                    last_va,
                    best_val,
                )
                saved_best = " [saved best_val.pt]"
            print(
                f"[EVAL] step {cur_step:5d} | val_core {last_vc:.4f} | val_pool {last_vp:.4f} | "
                f"val_avg {last_va:.4f} | best {best_val:.4f}{saved_best}",
                flush=True,
            )

        if not args.smoke_test and cur_step % SAVE_INTERVAL == 0:
            ckpt_path = os.path.join(CKPT_DIR, f"ckpt_step_{cur_step:06d}.pt")
            save_checkpoint(
                ckpt_path, raw_model, optimizer, cfg, cur_step, last_vc, last_vp, last_va, best_val
            )
            save_checkpoint(
                os.path.join(CKPT_DIR, "latest.pt"),
                raw_model,
                optimizer,
                cfg,
                cur_step,
                last_vc,
                last_vp,
                last_va,
                best_val,
            )
            prune_rolling_checkpoints(CKPT_DIR, KEEP_ROLLING_CKPTS)
            print(f"[CKPT] Saved rolling checkpoint {ckpt_path}", flush=True)

    if args.smoke_test:
        vc, vp, va = evaluate(
            compiled_model, val_core, val_pool, MICRO_BATCH, SEQ_LEN, val_batches, device
        )
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(
            f"[SMOKE PASS] val_core={vc:.4f}, val_pool={vp:.4f}, val_avg={va:.4f}, "
            f"peak_vram={peak_gb:.2f} GB",
            flush=True,
        )
    else:
        final_path = os.path.join(CKPT_DIR, "final_wsd.pt")
        save_checkpoint(
            final_path, raw_model, optimizer, cfg, max_steps, last_vc, last_vp, last_va, best_val
        )
        print(f"[DONE] Saved final checkpoint -> {final_path}", flush=True)


if __name__ == "__main__":
    main()
