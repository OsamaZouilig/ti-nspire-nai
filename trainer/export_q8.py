#!/usr/bin/env python3
"""
Export a trained PyTorch STEM checkpoint (`out/<lang>/ckpt.pt`) directly to
`out/<lang>/model_q8.bin.tns` in the exact NSQ8 v1 binary layout expected by
nspire-llm/main.c.
"""

from __future__ import annotations

import argparse
import os
import struct
from typing import Dict, Mapping, Tuple

import numpy as np

Q8_MAGIC = 0x3851534E  # "NSQ8" little-endian
Q8_VERSION = 1
Q8_GROUP_SIZE = 32


def quantize_f32_to_q8(
    weights: np.ndarray, group_size: int = Q8_GROUP_SIZE
) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize a 1D/ND float32 array into (int8 payload, int32 Q16.16 block scales).

    Matches nspire-llm/quantize_fp32_to_q8.py and nspire-llm/main.c bit-for-bit.
    """
    flat = np.ascontiguousarray(weights, dtype=np.float32).reshape(-1)
    n = flat.size
    if n % group_size != 0:
        raise ValueError(f"Tensor size {n} is not divisible by group_size={group_size}")

    blocks = flat.astype(np.float64).reshape(-1, group_size)
    w_max = np.max(np.abs(blocks), axis=1)
    nonzero = w_max > 0.0

    scales = np.zeros(blocks.shape[0], dtype=np.int32)
    if np.any(nonzero):
        q16 = np.rint(w_max[nonzero] * 65536.0).astype(np.int64)
        q16 = np.clip(q16, 1, 0x7FFFFFFF).astype(np.int32)
        scales[nonzero] = q16

    inv_scale = np.zeros_like(w_max)
    inv_scale[nonzero] = 127.0 / w_max[nonzero]
    q_blocks = np.clip(np.rint(blocks * inv_scale[:, None]), -127, 127).astype(np.int8)

    return q_blocks.reshape(-1), scales


def dequantize_q8_to_f32(q: np.ndarray, s: np.ndarray, group_size: int = Q8_GROUP_SIZE) -> np.ndarray:
    """Inverse of quantize_f32_to_q8 matching dequantize_row_q8() in main.c."""
    inv_127_q16 = 1.0 / (127.0 * 65536.0)
    scales_f = s.astype(np.float32) * inv_127_q16
    return (q.astype(np.float32).reshape(-1, group_size) * scales_f[:, None]).reshape(-1)


def _strip_compile_prefix(state_dict: Mapping[str, object]) -> Dict[str, np.ndarray]:
    cleaned: Dict[str, np.ndarray] = {}
    for k, v in state_dict.items():
        key = k[10:] if k.startswith("_orig_mod.") else k
        if hasattr(v, "detach"):
            arr = v.detach().cpu().float().numpy()
        else:
            arr = np.asarray(v, dtype=np.float32)
        cleaned[key] = np.ascontiguousarray(arr, dtype=np.float32)
    return cleaned


def _write_q8_tensor(out_f, tensor: np.ndarray, expected_shape: Tuple[int, ...]) -> None:
    if tensor.shape != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {tensor.shape}")
    q, s = quantize_f32_to_q8(tensor, Q8_GROUP_SIZE)
    out_f.write(q.tobytes())
    out_f.write(np.ascontiguousarray(s, dtype="<i4").tobytes())


def _write_f32_tensor(out_f, tensor: np.ndarray, expected_shape: Tuple[int, ...]) -> None:
    if tensor.shape != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {tensor.shape}")
    out_f.write(np.ascontiguousarray(tensor, dtype="<f4").tobytes())


def expected_q8_file_size(cfg: Mapping[str, int]) -> int:
    dim = int(cfg["dim"])
    hidden_dim = int(cfg["hidden_dim"])
    n_layers = int(cfg["n_layers"])
    n_heads = int(cfg["n_heads"])
    n_kv_heads = int(cfg["n_kv_heads"])
    vocab_size = int(cfg["vocab_size"])
    shared = 1 if cfg.get("shared_weights", True) else 0
    kv_dim = (dim * n_kv_heads) // n_heads

    def q8_bytes(n_elems: int) -> int:
        return n_elems + (n_elems // Q8_GROUP_SIZE) * 4

    total = 44  # Q8Header (11 x int32)
    total += q8_bytes(vocab_size * dim)  # token_emb
    per_layer = (
        2 * dim * 4  # rms_att, rms_ffn
        + q8_bytes(dim * dim)  # wq
        + q8_bytes(kv_dim * dim)  # wk
        + q8_bytes(kv_dim * dim)  # wv
        + q8_bytes(dim * dim)  # wo
        + q8_bytes(hidden_dim * dim)  # w1
        + q8_bytes(dim * hidden_dim)  # w2
        + q8_bytes(hidden_dim * dim)  # w3
    )
    total += n_layers * per_layer
    total += dim * 4  # rms_final
    if not shared:
        total += q8_bytes(vocab_size * dim)
    return total


def export_state_dict_to_q8(
    raw_state_dict: Mapping[str, object],
    cfg: Mapping[str, object],
    out_path: str,
) -> int:
    """Write model_q8.bin.tns in the exact NSQ8 v1 layout expected by nspire-llm/main.c."""
    sd = _strip_compile_prefix(raw_state_dict)

    dim = int(cfg["dim"])
    hidden_dim = int(cfg["hidden_dim"])
    n_layers = int(cfg["n_layers"])
    n_heads = int(cfg["n_heads"])
    n_kv_heads = int(cfg["n_kv_heads"])
    vocab_size = int(cfg["vocab_size"])
    seq_len = int(cfg.get("max_seq_len", cfg.get("seq_len", 256)))
    shared_weights = 1 if cfg.get("shared_weights", True) else 0

    if dim % Q8_GROUP_SIZE != 0 or hidden_dim % Q8_GROUP_SIZE != 0:
        raise ValueError("dim and hidden_dim must be multiples of 32")
    if dim % n_heads != 0:
        raise ValueError("dim must be divisible by n_heads")
    kv_dim = (dim * n_kv_heads) // n_heads
    if kv_dim % Q8_GROUP_SIZE != 0:
        raise ValueError("kv_dim must be divisible by 32")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as out_f:
        header = struct.pack(
            "<11i",
            Q8_MAGIC,
            Q8_VERSION,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            vocab_size,
            seq_len,
            shared_weights,
            Q8_GROUP_SIZE,
        )
        out_f.write(header)

        _write_q8_tensor(out_f, sd["token_emb.weight"], (vocab_size, dim))

        for l in range(n_layers):
            prefix = f"layers.{l}"
            _write_f32_tensor(out_f, sd[f"{prefix}.rms_att.weight"], (dim,))
            _write_f32_tensor(out_f, sd[f"{prefix}.rms_ffn.weight"], (dim,))
            _write_q8_tensor(out_f, sd[f"{prefix}.attn.wq.weight"], (dim, dim))
            _write_q8_tensor(out_f, sd[f"{prefix}.attn.wk.weight"], (kv_dim, dim))
            _write_q8_tensor(out_f, sd[f"{prefix}.attn.wv.weight"], (kv_dim, dim))
            _write_q8_tensor(out_f, sd[f"{prefix}.attn.wo.weight"], (dim, dim))
            _write_q8_tensor(out_f, sd[f"{prefix}.ffn.w1.weight"], (hidden_dim, dim))
            _write_q8_tensor(out_f, sd[f"{prefix}.ffn.w2.weight"], (dim, hidden_dim))
            _write_q8_tensor(out_f, sd[f"{prefix}.ffn.w3.weight"], (hidden_dim, dim))

        _write_f32_tensor(out_f, sd["rms_final.weight"], (dim,))
        if not shared_weights:
            _write_q8_tensor(out_f, sd["wcls.weight"], (vocab_size, dim))

    actual_size = os.path.getsize(out_path)
    exp_size = expected_q8_file_size(
        {
            "dim": dim,
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "vocab_size": vocab_size,
            "shared_weights": shared_weights,
        }
    )
    if actual_size != exp_size:
        raise RuntimeError(f"File size mismatch: wrote {actual_size} bytes, expected {exp_size}")

    verify_q8_binary(out_path, sd)
    return actual_size


def verify_q8_binary(bin_path: str, ref_sd: Dict[str, np.ndarray]) -> None:
    """Re-open exported Q8 binary, check header/size, and report quantization error."""
    with open(bin_path, "rb") as f:
        hdr = struct.unpack("<11i", f.read(44))
        magic, ver, dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len, shared, grp = hdr
        assert magic == Q8_MAGIC and ver == Q8_VERSION and grp == Q8_GROUP_SIZE

        # Read token_emb Q8Tensor
        n_emb = vocab_size * dim
        emb_q = np.frombuffer(f.read(n_emb), dtype=np.int8)
        emb_s = np.frombuffer(f.read((n_emb // grp) * 4), dtype="<i4")
        emb_deq = dequantize_q8_to_f32(emb_q, emb_s, grp)
        emb_ref = ref_sd["token_emb.weight"].reshape(-1)
        emb_err = np.abs(emb_deq - emb_ref)

        # Skip layer 0 rms_att and rms_ffn, check layer 0 wq
        f.seek(dim * 2 * 4, os.SEEK_CUR)
        n_wq = dim * dim
        wq_q = np.frombuffer(f.read(n_wq), dtype=np.int8)
        wq_s = np.frombuffer(f.read((n_wq // grp) * 4), dtype="<i4")
        wq_deq = dequantize_q8_to_f32(wq_q, wq_s, grp)
        wq_ref = ref_sd["layers.0.attn.wq.weight"].reshape(-1)
        wq_err = np.abs(wq_deq - wq_ref)

    size_bytes = os.path.getsize(bin_path)
    print(
        f"Verified {bin_path}: {size_bytes:,} bytes ({size_bytes / 1e6:.2f} MB / "
        f"{size_bytes / (1024 * 1024):.2f} MiB) | "
        f"NSQ8 v{ver} dim={dim} hidden={hidden_dim} L={n_layers} H={n_heads} "
        f"V={vocab_size} seq={seq_len} shared={shared}"
    )
    print(
        f"  Quantization error token_emb: max={emb_err.max():.6f}, rmse={np.sqrt(np.mean(emb_err**2)):.6f}"
    )
    print(
        f"  Quantization error L0.wq    : max={wq_err.max():.6f}, rmse={np.sqrt(np.mean(wq_err**2)):.6f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PyTorch checkpoint to NSQ8 model_q8.bin.tns.")
    parser.add_argument("--lang", choices=["en", "fr"], required=True, help="Target language")
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint path (default: out/<lang>/ckpt.pt)")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output Q8 binary path (default: out/<lang>/model_q8.bin.tns)",
    )
    args = parser.parse_args()

    ckpt_path = args.ckpt or os.path.join("out", args.lang, "ckpt.pt")
    out_path = args.output or os.path.join("out", args.lang, "model_q8.bin.tns")

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    export_state_dict_to_q8(ckpt["model"], ckpt["config"], out_path)


if __name__ == "__main__":
    main()
