#!/usr/bin/env python3
"""
nAI v2.0 Q4_0 Exporter (`NSQ4` v1), Calculator RAM Verifier & Release Packager.

Exports a v2.0 checkpoint to:
  - model_q4.bin.tns (magic "NSQ4" v1, 18 bytes per 32-weight block: fp16 scale + 16 packed nibbles)
  - tokenizer.bin.tns (V=4096 Byte-Level BPE with C-parity verification)
  - Optional nspire-llm-v2.0-<lang>.zip bundle
  - --dummy-test: generates a synthetic v2.0 checkpoint, exports model_q4.bin.tns, runs
                  dequantized Python reference forward() on [1, 42, 100], and writes
                  ref_logits.bin for C/Python host parity testing.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import zipfile
from dataclasses import asdict
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import torch
from tokenizers import Tokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from model_v2 import (  # noqa: E402
    LlamaModel,
    Q4_GROUP_SIZE,
    Q4_MAGIC,
    Q4_VERSION,
    build_v2_config,
    expected_q4_file_size,
    expected_total_ram_bytes,
)

MAX_CALC_RAM_BYTES = int(21.5 * 1024 * 1024)


def quantize_f32_to_q4(weights: np.ndarray, group_size: int = Q4_GROUP_SIZE) -> bytes:
    """Pack weights into interleaved Q4Block structs (uint16 fp16 scale + uint8 qs[16])."""
    flat = np.ascontiguousarray(weights, dtype=np.float32).reshape(-1)
    n = flat.size
    if n % group_size != 0:
        raise ValueError(f"Tensor length {n} is not a multiple of group_size={group_size}")

    blocks = flat.reshape(-1, group_size)
    n_blocks = blocks.shape[0]
    amax = np.max(np.abs(blocks), axis=1)

    d_f16 = (amax / 7.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)

    q_vals = np.zeros_like(blocks, dtype=np.int16)
    nonzero = d_f32 > 0.0
    if np.any(nonzero):
        scaled = blocks[nonzero] / d_f32[nonzero, None]
        q_vals[nonzero] = np.clip(np.rint(scaled), -8, 7).astype(np.int16)

    u_vals = (q_vals + 8).astype(np.uint8)
    packed = (u_vals[:, 0::2] & 0x0F) | ((u_vals[:, 1::2] & 0x0F) << 4)  # [n_blocks, 16]

    rec_dtype = np.dtype([("d", "<u2"), ("qs", "u1", 16)])
    out_arr = np.empty(n_blocks, dtype=rec_dtype)
    out_arr["d"] = d_f16.view(np.uint16)
    out_arr["qs"] = packed
    return out_arr.tobytes()


def dequantize_q4_bytes(raw: bytes, n_elems: int, group_size: int = Q4_GROUP_SIZE) -> np.ndarray:
    """Unpack NSQ4 18-byte blocks back into float32 weights for error and parity verification."""
    n_blocks = n_elems // group_size
    rec_dtype = np.dtype([("d", "<u2"), ("qs", "u1", 16)])
    arr = np.frombuffer(raw, dtype=rec_dtype, count=n_blocks)
    d_f32 = arr["d"].view(np.float16).astype(np.float32)
    qs = arr["qs"]

    out = np.empty((n_blocks, group_size), dtype=np.float32)
    even = (qs & 0x0F).astype(np.int16) - 8
    odd = ((qs >> 4) & 0x0F).astype(np.int16) - 8
    out[:, 0::2] = even.astype(np.float32) * d_f32[:, None]
    out[:, 1::2] = odd.astype(np.float32) * d_f32[:, None]
    return out.reshape(-1)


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


def _write_q4_tensor(out_f, tensor: np.ndarray, expected_shape: Tuple[int, ...]) -> None:
    if tensor.shape != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {tensor.shape}")
    out_f.write(quantize_f32_to_q4(tensor, Q4_GROUP_SIZE))


def _write_f32_tensor(out_f, tensor: np.ndarray, expected_shape: Tuple[int, ...]) -> None:
    if tensor.shape != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {tensor.shape}")
    out_f.write(np.ascontiguousarray(tensor, dtype="<f4").tobytes())


def export_state_dict_to_q4(
    raw_state_dict: Mapping[str, object],
    cfg: Mapping[str, object],
    out_path: str,
) -> int:
    """Serialize a PyTorch state_dict into NSQ4 format and assert calculator RAM < 21.5 MiB."""
    sd = _strip_compile_prefix(raw_state_dict)

    dim = int(cfg["dim"])
    hidden_dim = int(cfg["hidden_dim"])
    n_layers = int(cfg["n_layers"])
    n_heads = int(cfg["n_heads"])
    n_kv_heads = int(cfg["n_kv_heads"])
    vocab_size = int(cfg["vocab_size"])
    seq_len = int(cfg.get("max_seq_len", cfg.get("seq_len", 256)))
    shared_weights = 1 if cfg.get("shared_weights", True) else 0
    kv_dim = (dim * n_kv_heads) // n_heads

    for name, val in (("dim", dim), ("hidden_dim", hidden_dim), ("kv_dim", kv_dim)):
        if val % Q4_GROUP_SIZE != 0:
            raise ValueError(f"{name}={val} must be divisible by {Q4_GROUP_SIZE}")

    total_ram = expected_total_ram_bytes(cfg)
    assert total_ram < MAX_CALC_RAM_BYTES, (
        f"Total runtime footprint {total_ram / 1048576:.2f} MiB exceeds 21.5 MiB target!"
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as out_f:
        header = struct.pack(
            "<11i",
            Q4_MAGIC,
            Q4_VERSION,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            vocab_size,
            seq_len,
            shared_weights,
            Q4_GROUP_SIZE,
        )
        out_f.write(header)

        _write_q4_tensor(out_f, sd["token_emb.weight"], (vocab_size, dim))
        for l in range(n_layers):
            prefix = f"layers.{l}"
            _write_f32_tensor(out_f, sd[f"{prefix}.rms_att.weight"], (dim,))
            _write_f32_tensor(out_f, sd[f"{prefix}.rms_ffn.weight"], (dim,))
            _write_q4_tensor(out_f, sd[f"{prefix}.attn.wq.weight"], (dim, dim))
            _write_q4_tensor(out_f, sd[f"{prefix}.attn.wk.weight"], (kv_dim, dim))
            _write_q4_tensor(out_f, sd[f"{prefix}.attn.wv.weight"], (kv_dim, dim))
            _write_q4_tensor(out_f, sd[f"{prefix}.attn.wo.weight"], (dim, dim))
            _write_q4_tensor(out_f, sd[f"{prefix}.ffn.w1.weight"], (hidden_dim, dim))
            _write_q4_tensor(out_f, sd[f"{prefix}.ffn.w2.weight"], (dim, hidden_dim))
            _write_q4_tensor(out_f, sd[f"{prefix}.ffn.w3.weight"], (hidden_dim, dim))

        _write_f32_tensor(out_f, sd["rms_final.weight"], (dim,))
        if not shared_weights:
            _write_q4_tensor(out_f, sd["wcls.weight"], (vocab_size, dim))

    actual_size = os.path.getsize(out_path)
    exp_size = expected_q4_file_size(cfg)
    if actual_size != exp_size:
        raise RuntimeError(f"Size mismatch: wrote {actual_size} bytes, expected {exp_size}")

    verify_q4_binary(out_path, sd, total_ram)
    return actual_size


def verify_q4_binary(bin_path: str, ref_sd: Dict[str, np.ndarray], total_ram: int) -> None:
    """Validate NSQ4 header fields, exact file size, and sample tensor quantization RMSE."""
    with open(bin_path, "rb") as f:
        hdr = struct.unpack("<11i", f.read(44))
        magic, ver, dim, hidden_dim, n_layers, n_heads, _, vocab_size, seq_len, shared, grp = hdr
        assert magic == Q4_MAGIC and ver == Q4_VERSION and grp == Q4_GROUP_SIZE

        n_emb = vocab_size * dim
        emb_raw = f.read((n_emb // grp) * 18)
        emb_deq = dequantize_q4_bytes(emb_raw, n_emb, grp)
        emb_err = np.abs(emb_deq - ref_sd["token_emb.weight"].reshape(-1))

        f.seek(dim * 2 * 4, os.SEEK_CUR)
        n_wq = dim * dim
        wq_raw = f.read((n_wq // grp) * 18)
        wq_deq = dequantize_q4_bytes(wq_raw, n_wq, grp)
        wq_err = np.abs(wq_deq - ref_sd["layers.0.attn.wq.weight"].reshape(-1))

    size_bytes = os.path.getsize(bin_path)
    print(
        f"Verified {bin_path}: {size_bytes:,} B ({size_bytes / 1048576:.2f} MiB) | "
        f"NSQ4 v{ver} dim={dim} hidden={hidden_dim} L={n_layers} H={n_heads} "
        f"V={vocab_size} seq={seq_len} shared={shared} | Est. total RAM={total_ram / 1048576:.2f} MiB"
    )
    print(f"  Quant error token_emb: max={emb_err.max():.6f}, rmse={np.sqrt(np.mean(emb_err**2)):.6f}")
    print(f"  Quant error L0.wq    : max={wq_err.max():.6f}, rmse={np.sqrt(np.mean(wq_err**2)):.6f}")


def build_byte_level_u2b() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def export_byte_level_tokenizer(tok_json_path: str, out_bin_path: str) -> None:
    """Export HuggingFace ByteLevel BPE JSON to tokenizer.bin.tns and verify C/Python BPE parity."""
    with open(tok_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    vocab_map = data["model"]["vocab"]
    merges = data["model"]["merges"]
    added = {item["id"]: item["content"] for item in data.get("added_tokens", [])}
    vocab_size = len(vocab_map)
    assert vocab_size == 4096, f"Expected vocab_size=4096, got {vocab_size}"

    inv_vocab = {idx: tok for tok, idx in vocab_map.items()}
    merge_rank = {}
    for rank, m in enumerate(merges):
        piece = "".join(m) if isinstance(m, list) else m.replace(" ", "")
        merge_rank[piece] = rank

    u2b = build_byte_level_u2b()
    pieces_bytes = []
    scores = []

    for idx in range(vocab_size):
        sym = inv_vocab[idx]
        if idx in added:
            raw = added[idx].encode("ascii")
            score = 0.0
        else:
            raw = bytes(u2b[ch] for ch in sym)
            if raw == b"\x00":
                raw = b"<0x00>"
            assert b"\x00" not in raw
            score = -float(merge_rank[sym] + 1) if sym in merge_rank else -100000.0
        pieces_bytes.append(raw)
        scores.append(score)

    max_len = max(len(b) for b in pieces_bytes)
    os.makedirs(os.path.dirname(os.path.abspath(out_bin_path)), exist_ok=True)
    with open(out_bin_path, "wb") as f:
        f.write(struct.pack("<i", max_len))
        for raw, sc in zip(pieces_bytes, scores):
            f.write(struct.pack("<fi", float(sc), len(raw)))
            f.write(raw)

    hf_tok = Tokenizer.from_file(tok_json_path)
    raw_to_id = {b: i for i, b in enumerate(pieces_bytes)}
    sp_list = sorted(((i, pieces_bytes[i]) for i in added), key=lambda x: x[0])
    sample = "<|user|>R = ? if V = 9 V, I = 30 mA<|assistant|>"
    btext = sample.encode("utf-8")
    tokens = []
    pos = 0
    while pos < len(btext):
        matched = False
        for sid, sb in sp_list:
            if btext.startswith(sb, pos):
                tokens.append(sid)
                pos += len(sb)
                matched = True
                break
        if not matched:
            b = btext[pos : pos + 1]
            tokens.append(raw_to_id[b"<0x00>" if b == b"\x00" else b])
            pos += 1
    while len(tokens) >= 2:
        best_s, best_id, best_i = -1e10, -1, -1
        for i in range(len(tokens) - 1):
            if tokens[i] <= 8 or tokens[i + 1] <= 8:
                continue
            cand = pieces_bytes[tokens[i]] + pieces_bytes[tokens[i + 1]]
            tid = raw_to_id.get(cand, -1)
            if tid != -1 and scores[tid] > best_s:
                best_s, best_id, best_i = scores[tid], tid, i
        if best_i == -1:
            break
        tokens[best_i] = best_id
        del tokens[best_i + 1]
    assert tokens == hf_tok.encode(sample, add_special_tokens=False).ids
    print(f"Exported & verified BPE tokenizer -> {out_bin_path} ({os.path.getsize(out_bin_path) / 1024:.1f} KB)")


def dequantize_model_from_q4_file(bin_path: str) -> LlamaModel:
    """Reconstruct exact Q4-dequantized float32 LlamaModel from NSQ4 binary for parity checking."""
    with open(bin_path, "rb") as f:
        hdr = struct.unpack("<11i", f.read(44))
        magic, _, dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len, shared, grp = hdr
        assert magic == Q4_MAGIC
        from model_v2 import LlamaV2Config

        cfg = LlamaV2Config(
            dim=dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            vocab_size=vocab_size,
            max_seq_len=seq_len,
            shared_weights=bool(shared),
        )
        kv_dim = (dim * n_kv_heads) // n_heads
        model = LlamaModel(cfg)
        sd: Dict[str, torch.Tensor] = {}

        def read_q4_tensor(shape: Tuple[int, ...]) -> torch.Tensor:
            n = int(np.prod(shape))
            raw = f.read((n // grp) * 18)
            return torch.from_numpy(dequantize_q4_bytes(raw, n, grp).copy()).view(*shape)

        def read_f32_tensor(shape: Tuple[int, ...]) -> torch.Tensor:
            n = int(np.prod(shape))
            return torch.from_numpy(np.frombuffer(f.read(n * 4), dtype="<f4").copy()).view(*shape)

        sd["token_emb.weight"] = read_q4_tensor((vocab_size, dim))
        for l in range(n_layers):
            sd[f"layers.{l}.rms_att.weight"] = read_f32_tensor((dim,))
            sd[f"layers.{l}.rms_ffn.weight"] = read_f32_tensor((dim,))
            sd[f"layers.{l}.attn.wq.weight"] = read_q4_tensor((dim, dim))
            sd[f"layers.{l}.attn.wk.weight"] = read_q4_tensor((kv_dim, dim))
            sd[f"layers.{l}.attn.wv.weight"] = read_q4_tensor((kv_dim, dim))
            sd[f"layers.{l}.attn.wo.weight"] = read_q4_tensor((dim, dim))
            sd[f"layers.{l}.ffn.w1.weight"] = read_q4_tensor((hidden_dim, dim))
            sd[f"layers.{l}.ffn.w2.weight"] = read_q4_tensor((dim, hidden_dim))
            sd[f"layers.{l}.ffn.w3.weight"] = read_q4_tensor((hidden_dim, dim))
        sd["rms_final.weight"] = read_f32_tensor((dim,))
        if not shared:
            sd["wcls.weight"] = read_q4_tensor((vocab_size, dim))

    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def run_dummy_test(out_dir: str) -> None:
    """Export a synthetic v2.0 NSQ4 checkpoint plus ref_logits.bin for host C forward parity."""
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(2026)
    cfg = build_v2_config(max_seq_len=256)
    model = LlamaModel(cfg)
    model_path = os.path.join(out_dir, "model_q4.bin.tns")
    export_state_dict_to_q4(model.state_dict(), asdict(cfg), model_path)

    deq_model = dequantize_model_from_q4_file(model_path)
    with torch.no_grad():
        idx = torch.tensor([[1, 42, 100]], dtype=torch.long)
        logits, _ = deq_model(idx)
        last_logits = logits[0, -1, :].numpy().astype("<f4")

    ref_path = os.path.join(out_dir, "ref_logits.bin")
    last_logits.tofile(ref_path)
    print(
        f"[Dummy Parity Ready] Wrote {ref_path} (shape={last_logits.shape}, "
        f"argmax={int(np.argmax(last_logits))}, max={last_logits.max():.4f})"
    )


def package_zip(
    zip_path: str,
    model_path: str,
    tok_path: str,
    nspire_llm_tns: str,
    bench_tns: Optional[str],
) -> None:
    """Bundle nspire_llm.tns, bench.tns, model_q4.bin.tns, and tokenizer.bin.tns into a release zip."""
    os.makedirs(os.path.dirname(os.path.abspath(zip_path)), exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(nspire_llm_tns, "nspire_llm.tns")
        if bench_tns and os.path.isfile(bench_tns):
            zf.write(bench_tns, "bench.tns")
        zf.write(model_path, "model_q4.bin.tns")
        zf.write(tok_path, "tokenizer.bin.tns")
    print(f"Packaged release archive -> {zip_path} ({os.path.getsize(zip_path) / 1048576:.2f} MiB)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="nAI v2.0 Q4_0 exporter and release packager.")
    p.add_argument("--lang", choices=["en", "fr"], default="en")
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--tokenizer", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--package-zip", type=str, default=None, help="Optional output zip path")
    p.add_argument("--nspire-llm-tns", type=str, default=os.path.expanduser("~/nspire-llm/release/nspire_llm.tns"))
    p.add_argument("--bench-tns", type=str, default=os.path.expanduser("~/nspire-llm/release/bench.tns"))
    p.add_argument("--dummy-test", action="store_true", help="Export synthetic v2.0 NSQ4 + ref_logits.bin")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.dummy_test:
        run_dummy_test(args.out_dir or "/tmp/test_v20_q4")
        return

    base = os.path.expanduser("~/nspire-llm")
    ckpt_path = args.ckpt or os.path.join(base, f"checkpoints_v2_{args.lang}", f"sft_v2_{args.lang}_final.pt")
    tok_json = args.tokenizer or os.path.join(base, "data", f"tokenized_{args.lang}", "tokenizer.json")
    out_dir = args.out_dir or os.path.join(base, f"release_v2_{args.lang}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_out = os.path.join(out_dir, "model_q4.bin.tns")
    tok_out = os.path.join(out_dir, "tokenizer.bin.tns")

    export_state_dict_to_q4(ckpt["model"], ckpt["config"], model_out)
    export_byte_level_tokenizer(tok_json, tok_out)

    if args.package_zip:
        package_zip(args.package_zip, model_out, tok_out, args.nspire_llm_tns, args.bench_tns)


if __name__ == "__main__":
    main()
