#!/usr/bin/env python3
"""
Cloud-Ready 3.50B-Token Warmup-Stable-Decay (WSD) Pretraining for nAI v2.0.

Architecture (NSQ4 Q4_0 target for TI-Nspire CX II-T CAS, < 21.5 MiB total RAM):
  dim=512, hidden_dim=1408, n_layers=12, n_heads=8, n_kv_heads=2 (4:1 GQA),
  vocab_size=4096, max_seq_len=256, shared_weights=True, RMSNorm, SwiGLU, RoPE.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from dataclasses import asdict
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from model_v2 import (  # noqa: E402
    LlamaModel,
    build_v2_config,
    expected_q4_file_size,
    expected_total_ram_bytes,
)

SEQ_LEN = 256
VAL_HOLDOUT_TOKENS = 2_000_000
Z_LOSS_COEFF = 1e-4
EVAL_INTERVAL = 1_000
SAVE_INTERVAL = 2_500
KEEP_ROLLING_CKPTS = 3
VAL_BATCHES = 40
LOG_INTERVAL = 20


def get_wsd_lr_and_core_ratio(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_start_step: int,
    peak_lr: float,
    min_lr: float,
) -> Tuple[float, float]:
    """Return (learning_rate, train_core_sampling_ratio) for the current WSD phase (15% -> 50% in cooldown)."""
    if step < warmup_steps:
        lr = peak_lr * float(step + 1) / float(max(1, warmup_steps))
        return lr, 0.15
    if step < decay_start_step:
        return peak_lr, 0.15
    decay_steps = max(1, total_steps - decay_start_step)
    progress = min(1.0, float(step - decay_start_step + 1) / float(decay_steps))
    lr = peak_lr - progress * (peak_lr - min_lr)
    return lr, 0.50


def open_splits(path: str, val_tokens: int) -> Tuple[np.memmap, np.memmap]:
    """Memory-map a uint16 token binary and reserve the last `val_tokens` for validation."""
    mm = np.memmap(path, dtype=np.uint16, mode="r")
    n = len(mm)
    if n <= val_tokens + SEQ_LEN + 2:
        raise ValueError(f"{path} too short ({n} tokens) for holdout {val_tokens}")
    split = n - val_tokens
    return mm[:split], mm[split:]


def sample_mixed_batch(
    rng: np.random.Generator,
    core_arr: np.ndarray,
    pool_arr: np.ndarray,
    core_ratio: float,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a random contiguous-window batch mixing core textbooks and general STEM pool."""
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
    return t[:, :-1].to(device, non_blocking=True), t[:, 1:].to(device, non_blocking=True)


def sample_single_source_batch(
    rng: np.random.Generator,
    arr: np.ndarray,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a validation batch of `(seq_len + 1)` windows from a single token memmap."""
    win = seq_len + 1
    starts = rng.integers(0, len(arr) - win, size=batch_size, dtype=np.int64)
    buf = np.empty((batch_size, win), dtype=np.int64)
    for i, s in enumerate(starts):
        buf[i] = arr[s : s + win]
    t = torch.from_numpy(buf)
    if device.type == "cuda":
        t = t.pin_memory()
    return t[:, :-1].to(device, non_blocking=True), t[:, 1:].to(device, non_blocking=True)


@torch.no_grad()
def evaluate(
    eval_model: torch.nn.Module,
    val_core: np.ndarray,
    val_pool: np.ndarray,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Compute fixed-seed BF16 validation losses across core and pool holdouts."""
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
    cfg_dict: dict,
    step: int,
    tokens_per_step: int,
    val_core: float,
    val_pool: float,
    val_avg: float,
    best_val: float,
) -> None:
    """Atomically save model weights, optimizer state, config, and validation metrics."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": cfg_dict,
            "step": step,
            "tokens_seen": step * tokens_per_step,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cloud-ready v2.0 (~36M) WSD pretrainer.")
    parser.add_argument("--lang", choices=["en", "fr"], default="en")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing train_core.bin & train_pool.bin")
    parser.add_argument("--out-dir", type=str, default=None, help="Checkpoint output directory")
    parser.add_argument("--micro-batch-size", type=int, default=64)
    parser.add_argument("--effective-batch-tokens", type=int, default=65536)
    parser.add_argument("--total-steps", type=int, default=53400)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--decay-start-step", type=int, default=45400)
    parser.add_argument("--peak-lr", type=float, default=1.0e-3)
    parser.add_argument("--min-lr", type=float, default=1.0e-4)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    parser.add_argument("--smoke-test", action="store_true", help="Run 3 steps + eval and verify VRAM")
    return parser.parse_args()


def load_data_or_synthetic(
    data_dir: str, smoke_test: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    core_path = os.path.join(data_dir, "train_core.bin")
    pool_path = os.path.join(data_dir, "train_pool.bin")
    if os.path.isfile(core_path) and os.path.isfile(pool_path):
        train_core, val_core = open_splits(core_path, VAL_HOLDOUT_TOKENS)
        train_pool, val_pool = open_splits(pool_path, VAL_HOLDOUT_TOKENS)
        return train_core, val_core, train_pool, val_pool

    if not smoke_test:
        raise FileNotFoundError(
            f"Missing tokenized binaries in {data_dir} (expected train_core.bin and train_pool.bin)"
        )
    print(f"[Smoke] {data_dir} not found; using synthetic uint16 tokens for CUDA smoke test.", flush=True)
    rng = np.random.default_rng(1234)
    synth = rng.integers(9, 4096, size=200_000, dtype=np.uint16)
    return synth[:160_000], synth[160_000:], synth[:160_000], synth[160_000:]


def main() -> None:
    """Run 3.50B-token WSD pretraining with Z-loss regularization and rolling checkpoints."""
    args = parse_args()

    data_dir = args.data_dir or os.path.expanduser(f"~/nspire-llm/data/tokenized_{args.lang}")
    out_dir = args.out_dir or os.path.expanduser(f"~/nspire-llm/checkpoints_v2_{args.lang}")

    tokens_per_micro = args.micro_batch_size * SEQ_LEN
    if args.effective_batch_tokens % tokens_per_micro != 0:
        raise ValueError(
            f"--effective-batch-tokens ({args.effective_batch_tokens}) must be divisible by "
            f"micro_batch_size * seq_len ({tokens_per_micro})"
        )
    grad_accum = args.effective_batch_tokens // tokens_per_micro

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for WSD v2.0 training.")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = build_v2_config(max_seq_len=SEQ_LEN)
    cfg_dict = asdict(cfg)
    q4_bytes = expected_q4_file_size(cfg_dict)
    total_ram = expected_total_ram_bytes(cfg_dict)

    raw_model = LlamaModel(cfg).to(device)
    n_params = raw_model.count_parameters()

    print(f"=== nAI v2.0 ({args.lang.upper()}) WSD Pretraining ===", flush=True)
    print(
        f"Device    : {torch.cuda.get_device_name(0)} (BF16 autocast"
        f"{'' if args.no_compile else ' + torch.compile'})",
        flush=True,
    )
    print(
        f"Model     : dim={cfg.dim}, hidden_dim={cfg.hidden_dim}, n_layers={cfg.n_layers}, "
        f"n_heads={cfg.n_heads}, n_kv_heads={cfg.n_kv_heads}, V={cfg.vocab_size}, seq={cfg.max_seq_len}",
        flush=True,
    )
    print(
        f"Footprint : {n_params:,} params ({n_params / 1e6:.2f}M) | "
        f"NSQ4 = {q4_bytes:,} B ({q4_bytes / 1048576:.2f} MiB) | "
        f"Est. CX II RAM = {total_ram / 1048576:.2f} MiB",
        flush=True,
    )
    print(
        f"Schedule  : {args.total_steps:,} steps x {args.effective_batch_tokens:,} tok/step "
        f"(micro={args.micro_batch_size}, accum={grad_accum}) = "
        f"{args.total_steps * args.effective_batch_tokens / 1e9:.3f}B tokens",
        flush=True,
    )

    train_core, val_core, train_pool, val_pool = load_data_or_synthetic(data_dir, args.smoke_test)
    print(
        f"Data      : train_core={len(train_core):,} | val_core={len(val_core):,} | "
        f"train_pool={len(train_pool):,} | val_pool={len(val_pool):,}",
        flush=True,
    )

    optimizer = build_optimizer(raw_model, args.peak_lr, device)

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

    train_model: torch.nn.Module = raw_model if args.no_compile else torch.compile(raw_model)

    max_steps = (start_step + 3) if args.smoke_test else args.total_steps
    val_batches = 4 if args.smoke_test else VAL_BATCHES
    rng = np.random.default_rng(args.seed + start_step)

    t_start = time.perf_counter()
    t_log = t_start
    ce_acc = 0.0
    z_acc = 0.0
    steps_since_log = 0

    train_model.train()
    for step in range(start_step, max_steps):
        lr, core_ratio = get_wsd_lr_and_core_ratio(
            step, args.total_steps, args.warmup_steps, args.decay_start_step, args.peak_lr, args.min_lr
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_z = 0.0

        for _ in range(grad_accum):
            xb, yb = sample_mixed_batch(
                rng, train_core, train_pool, core_ratio, args.micro_batch_size, SEQ_LEN, device
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = train_model(xb, None)
                logits_f32 = logits.float()
                ce_loss = F.cross_entropy(
                    logits_f32.view(-1, logits_f32.size(-1)),
                    yb.view(-1),
                )
                lse = torch.logsumexp(logits_f32, dim=-1)
                z_loss = Z_LOSS_COEFF * lse.pow(2).mean()
                loss = (ce_loss + z_loss) / float(grad_accum)

            loss.backward()
            step_ce += float(ce_loss.item()) / float(grad_accum)
            step_z += float(z_loss.item()) / float(grad_accum)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0))
        optimizer.step()

        ce_acc += step_ce
        z_acc += step_z
        steps_since_log += 1
        cur_step = step + 1

        if args.smoke_test or cur_step == 1 or cur_step % LOG_INTERVAL == 0 or cur_step == max_steps:
            now = time.perf_counter()
            dt_win = max(1e-6, now - t_log)
            tok_s = (steps_since_log * args.effective_batch_tokens) / dt_win
            avg_ce = ce_acc / steps_since_log
            avg_z = z_acc / steps_since_log
            elapsed_h = (now - t_start) / 3600.0
            eta_h = ((max_steps - cur_step) * args.effective_batch_tokens) / max(1.0, tok_s) / 3600.0
            print(
                f"step {cur_step:5d}/{max_steps} ({cur_step * args.effective_batch_tokens / 1e9:5.3f}B tok) | "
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
                train_model, val_core, val_pool, args.micro_batch_size, SEQ_LEN, val_batches, device
            )
            saved_best = ""
            if last_va < best_val:
                best_val = last_va
                save_checkpoint(
                    os.path.join(out_dir, "best_val.pt"),
                    raw_model,
                    optimizer,
                    cfg_dict,
                    cur_step,
                    args.effective_batch_tokens,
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
            ckpt_path = os.path.join(out_dir, f"ckpt_step_{cur_step:06d}.pt")
            save_checkpoint(
                ckpt_path,
                raw_model,
                optimizer,
                cfg_dict,
                cur_step,
                args.effective_batch_tokens,
                last_vc,
                last_vp,
                last_va,
                best_val,
            )
            save_checkpoint(
                os.path.join(out_dir, "latest.pt"),
                raw_model,
                optimizer,
                cfg_dict,
                cur_step,
                args.effective_batch_tokens,
                last_vc,
                last_vp,
                last_va,
                best_val,
            )
            prune_rolling_checkpoints(out_dir, KEEP_ROLLING_CKPTS)
            print(f"[CKPT] Saved rolling checkpoint {ckpt_path}", flush=True)

    if args.smoke_test:
        vc, vp, va = evaluate(
            train_model, val_core, val_pool, args.micro_batch_size, SEQ_LEN, val_batches, device
        )
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        print(
            f"[SMOKE PASS] val_core={vc:.4f}, val_pool={vp:.4f}, val_avg={va:.4f}, "
            f"peak_vram={peak_gb:.2f} GB",
            flush=True,
        )
    else:
        final_path = os.path.join(out_dir, f"final_wsd_v2_{args.lang}.pt")
        save_checkpoint(
            final_path,
            raw_model,
            optimizer,
            cfg_dict,
            max_steps,
            args.effective_batch_tokens,
            last_vc,
            last_vp,
            last_va,
            best_val,
        )
        print(f"[DONE] Saved final checkpoint -> {final_path}", flush=True)


if __name__ == "__main__":
    main()
