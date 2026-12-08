#!/usr/bin/env python3
"""
PyTorch CUDA trainer for the 15M-class (7.15M param / ~8 MB Q8_0) STEM Llama-2 model.

Optimized for Windows + NVIDIA RTX 4070 8GB using:
  - torch.amp.autocast('cuda', dtype=torch.bfloat16)
  - Sample-aligned BOS-at-pos-0 batching (matching main.c runtime inference)
  - Cosine LR schedule with linear warmup
  - Periodic validation loss logging and greedy <calc> sample generation
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from math_eval import validate_calc_tags
from model import LlamaConfig, LlamaModel
from tokenizer_io import NspireTokenizer

SAMPLE_PROMPTS: Dict[str, List[str]] = {
    "en": [
        "Q: a 6 ohm resistor under 12v give current\nA:",
        "Q: hi\nA:",
        "Q: power for I=2A and R=6 ohm\nA:",
        "Q: A 12V source feeds a 470 ohm and 1000 ohm resistor in series. Find the current.\nA:",
    ],
    "fr": [
        "Q: une resistance 6 ohm est sous 12v donne intesite\nA:",
        "Q: salut\nA:",
        "Q: puissance pour I=2A et R=6 ohm\nA:",
        "Q: Une source de 12V alimente deux resistances de 470 ohm et 1000 ohm en serie. Calcule le courant.\nA:",
    ],
}


def load_or_tokenize_dataset(
    data_path: str,
    tokenizer_path: str,
    cache_path: str,
    max_seq_len: int,
    vocab_size: int,
    seed: int,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Tokenize `<|endoftext|>`-delimited samples and split 98% train / 2% val."""
    data_mtime = os.path.getmtime(data_path)
    tok_mtime = os.path.getmtime(tokenizer_path)
    tok = NspireTokenizer(tokenizer_path, vocab_size=vocab_size)

    if os.path.isfile(cache_path):
        cached = np.load(cache_path, allow_pickle=False)
        if (
            "eos_id" in cached
            and float(cached["data_mtime"]) == data_mtime
            and float(cached["tok_mtime"]) == tok_mtime
            and int(cached["max_seq_len"]) == max_seq_len
            and int(cached["eos_id"]) == tok.eos_id
        ):
            print(f"Loaded tokenized cache from {cache_path}")
            flat = cached["tokens"]
            offsets = cached["offsets"]
            split_idx = int(cached["split_idx"])
            seqs = [flat[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]
            return seqs[:split_idx], seqs[split_idx:]

    with open(data_path, "r", encoding="ascii") as f:
        raw_docs = [s.strip() for s in f.read().split("<|endoftext|>") if s.strip()]

    print(f"Tokenizing {len(raw_docs):,} samples with NspireTokenizer (eos_id={tok.eos_id})...")
    seqs: List[np.ndarray] = []
    truncated = 0
    for doc in tqdm(raw_docs, desc="Tokenizing", unit="doc"):
        ids = tok.encode_fast(doc, bos=True, add_dummy_prefix=True)
        ids.append(tok.eos_id)
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            ids[-1] = tok.eos_id
            truncated += 1
        seqs.append(np.asarray(ids, dtype=np.uint16))

    rng = random.Random(seed)
    rng.shuffle(seqs)

    val_count = max(1, int(0.02 * len(seqs)))
    split_idx = len(seqs) - val_count
    train_seqs = seqs[:split_idx]
    val_seqs = seqs[split_idx:]

    # Save flat cache for instant resume / restarts.
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    lengths = np.asarray([len(s) for s in seqs], dtype=np.int64)
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    flat = np.concatenate(seqs)
    np.savez(
        cache_path,
        tokens=flat,
        offsets=offsets,
        split_idx=np.int64(split_idx),
        data_mtime=np.float64(data_mtime),
        tok_mtime=np.float64(tok_mtime),
        max_seq_len=np.int64(max_seq_len),
        eos_id=np.int64(tok.eos_id),
    )
    avg_len = float(lengths.mean())
    print(
        f"Tokenized {len(seqs):,} samples (train={len(train_seqs):,}, val={len(val_seqs):,}, "
        f"avg_len={avg_len:.1f} tok, max_len={int(lengths.max())}, truncated={truncated})"
    )
    return train_seqs, val_seqs


def make_batch(
    seqs: List[np.ndarray], indices: np.ndarray, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collate sample-aligned batch starting at pos=0 with -100 target padding."""
    batch_seqs = [seqs[int(i)] for i in indices]
    max_len = max(len(s) for s in batch_seqs)
    # Need at least 2 tokens for next-token prediction; sequences have BOS + text + EOS.
    seq_t = max_len - 1
    bsz = len(batch_seqs)

    x_np = np.zeros((bsz, seq_t), dtype=np.int64)
    y_np = np.full((bsz, seq_t), -100, dtype=np.int64)

    for b, s in enumerate(batch_seqs):
        n = len(s) - 1
        x_np[b, :n] = s[:-1]
        y_np[b, :n] = s[1:]

    x = torch.from_numpy(x_np).to(device, non_blocking=True)
    y = torch.from_numpy(y_np).to(device, non_blocking=True)
    return x, y


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def estimate_val_loss(
    model: LlamaModel,
    val_seqs: List[np.ndarray],
    batch_size: int,
    val_batches: int,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.eval()
    rng = np.random.default_rng(0)
    losses: List[float] = []
    n_val = len(val_seqs)
    for _ in range(val_batches):
        idx = rng.integers(0, n_val, size=min(batch_size, n_val))
        xb, yb = make_batch(val_seqs, idx, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, loss = model(xb, yb)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def log_sample_generations(
    model: LlamaModel,
    tok: NspireTokenizer,
    lang: str,
    device: torch.device,
    step: int,
) -> None:
    print(f"\n=== Sample generations @ step {step} ({lang.upper()}) ===")
    for prompt in SAMPLE_PROMPTS[lang]:
        p_ids = tok.encode_fast(prompt, bos=True, add_dummy_prefix=True)
        idx = torch.tensor([p_ids], dtype=torch.long, device=device)
        out_ids = model.generate_greedy(
            idx, max_new_tokens=96, eos_token_ids=(1, tok.eos_id)
        )[0].tolist()
        gen_only = out_ids[len(p_ids) :]
        gen_text = tok.decode(gen_only, strip_bos_space=False)
        calcs = validate_calc_tags(gen_text)
        calc_summary = ", ".join(
            f"[{expr} => {res} (err={err})]" for expr, res, err in calcs
        ) or "[no <calc> tags]"
        print(f"Prompt: {prompt!r}")
        print(f"Output: {gen_text!r}")
        print(f"Calc  : {calc_summary}")
    print("=" * 52)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 15M STEM Llama-2 model on CUDA.")
    parser.add_argument("--lang", choices=["en", "fr"], required=True, help="Target language")
    parser.add_argument("--data", type=str, default=None, help="Training text path")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer binary path")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--max_steps", type=int, default=8000, help="Training steps")
    parser.add_argument("--lr", type=float, default=5e-4, help="Peak learning rate")
    parser.add_argument("--min_lr", type=float, default=5e-5, help="Minimum cosine LR")
    parser.add_argument("--warmup_steps", type=int, default=300, help="Linear warmup steps")
    parser.add_argument("--eval_interval", type=int, default=500, help="Val eval interval")
    parser.add_argument("--sample_interval", type=int, default=1000, help="Sample generation interval")
    parser.add_argument("--val_batches", type=int, default=40, help="Batches per val eval")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from out/<lang>/ckpt.pt")
    args = parser.parse_args()

    data_path = args.data or os.path.join("data", f"stem_train_{args.lang}.txt")
    tok_path = args.tokenizer or os.path.join("out", args.lang, "tokenizer.bin.tns")
    out_dir = args.out_dir or os.path.join("out", args.lang)
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    cache_path = os.path.join(out_dir, "tokens_cache.npz")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_amp = device.type == "cuda"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)} (bfloat16 autocast)")
    else:
        print("WARNING: CUDA not available, running on CPU.")

    cfg = LlamaConfig(
        dim=288,
        hidden_dim=768,
        n_layers=6,
        n_heads=6,
        n_kv_heads=6,
        vocab_size=4096,
        max_seq_len=256,
        shared_weights=True,
    )

    train_seqs, val_seqs = load_or_tokenize_dataset(
        data_path, tok_path, cache_path, cfg.max_seq_len, cfg.vocab_size, args.seed
    )
    tok = NspireTokenizer(tok_path, vocab_size=cfg.vocab_size)

    model = LlamaModel(cfg).to(device)
    print(f"Model parameters: {model.count_parameters():,} (shared_weights={cfg.shared_weights})")

    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": 0.1},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(
        optim_groups,
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    start_step = 0
    best_val = float("inf")
    if args.resume and os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        best_val = float(ckpt.get("best_val_loss", float("inf")))
        print(f"Resumed from {ckpt_path} at step {start_step} (best_val={best_val:.4f})")

    rng = np.random.default_rng(args.seed + 1)
    n_train = len(train_seqs)
    t0 = time.perf_counter()
    running_loss = 0.0
    log_every = 50

    model.train()
    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args.max_steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        idx = rng.integers(0, n_train, size=args.batch_size)
        xb, yb = make_batch(train_seqs, idx, device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, loss = model(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_loss += float(loss.item())

        if (step + 1) % log_every == 0 or step == start_step:
            dt = time.perf_counter() - t0
            avg_loss = running_loss / (1 if step == start_step else log_every)
            running_loss = 0.0
            print(
                f"step {step + 1:5d}/{args.max_steps} | loss {avg_loss:.4f} | "
                f"lr {lr:.2e} | elapsed {dt:.1f}s"
            )

        is_last = (step + 1) == args.max_steps
        if (step + 1) % args.eval_interval == 0 or is_last:
            val_loss = estimate_val_loss(
                model, val_seqs, args.batch_size, args.val_batches, device, use_amp
            )
            marker = ""
            if val_loss < best_val or not os.path.isfile(ckpt_path):
                if val_loss < best_val:
                    best_val = val_loss
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "config": asdict(cfg),
                        "step": step + 1,
                        "val_loss": val_loss,
                        "best_val_loss": best_val,
                        "lang": args.lang,
                    },
                    ckpt_path,
                )
                marker = " [saved best ckpt]"
            print(
                f"[EVAL] step {step + 1:5d} | val_loss {val_loss:.4f} | "
                f"best_val {best_val:.4f}{marker}"
            )

        if (step + 1) % args.sample_interval == 0 or is_last:
            log_sample_generations(model, tok, args.lang, device, step + 1)


if __name__ == "__main__":
    main()
