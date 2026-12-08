#!/usr/bin/env python3
"""
Convert a llama2.c FP32 checkpoint (v0 or v1) into a compact Q8_0 binary
(model_q8.bin.tns) for the TI-Nspire bare-metal C inference engine.

Pure Python standard library only (no NumPy required).

Q8_0 Format ("NSQ8" v1):
  Header: 11 x int32 (44 bytes, little-endian)
    magic (0x3851534E), version (1), dim, hidden_dim, n_layers, n_heads,
    n_kv_heads, vocab_size, seq_len, shared_weights, group_size (32)

  Each Q8Tensor of N weights (N % 32 == 0, n_blocks = N // 32):
    - int8[N]   : symmetric quantized weights in [-127, 127]
    - int32[n_blocks] : Q16.16 fixed-point block max abs (round(w_max * 65536))

  Tensor layout on disk (grouped per layer for single-pass per-layer malloc):
    1. token_embedding_table  (Q8Tensor, vocab_size * dim)
    2. For each layer l in 0..n_layers-1:
         - rms_att_weight     (float32[dim])
         - rms_ffn_weight     (float32[dim])
         - wq                 (Q8Tensor, dim * dim)
         - wk                 (Q8Tensor, kv_dim * dim)
         - wv                 (Q8Tensor, kv_dim * dim)
         - wo                 (Q8Tensor, dim * dim)
         - w1                 (Q8Tensor, hidden_dim * dim)
         - w2                 (Q8Tensor, dim * hidden_dim)
         - w3                 (Q8Tensor, hidden_dim * dim)
    3. rms_final_weight       (float32[dim])
    4. If shared_weights == 0:
         - wcls               (Q8Tensor, vocab_size * dim)
"""

import array
import os
import struct
import sys

Q8_MAGIC = 0x3851534E  # "NSQ8" little-endian
Q8_VERSION = 1
Q8_GROUP_SIZE = 32
LLAMA2C_V1_MAGIC = 0x616B3432  # "ak42"


def read_f32_array(f, count):
    """Read `count` little-endian float32 values from binary file `f`."""
    arr = array.array("f")
    arr.fromfile(f, count)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def quantize_f32_to_q8(weights, group_size=Q8_GROUP_SIZE):
    """Quantize a float32 array into (int8 array, Q16.16 int32 scale array)."""
    n = len(weights)
    if n % group_size != 0:
        raise ValueError(f"Tensor length {n} is not divisible by group_size {group_size}")

    n_blocks = n // group_size
    q_arr = array.array("b", [0]) * n
    s_arr = array.array("i", [0]) * n_blocks

    for b in range(n_blocks):
        base = b * group_size
        w_max = 0.0
        for i in range(base, base + group_size):
            val = weights[i]
            av = val if val >= 0.0 else -val
            if av > w_max:
                w_max = av

        if w_max == 0.0:
            s_arr[b] = 0
            # q_arr[base:base+group_size] is already 0
            continue

        # Q16.16 fixed-point representation of w_max.
        # Clamp to int32 max just in case an extreme weight exceeds 32767.
        scale_q16 = int(round(w_max * 65536.0))
        if scale_q16 > 0x7FFFFFFF:
            scale_q16 = 0x7FFFFFFF
        elif scale_q16 == 0:
            # Preserve tiny non-zero weights as 1 LSB in Q16.16.
            scale_q16 = 1
        s_arr[b] = scale_q16

        inv_scale = 127.0 / w_max
        for i in range(base, base + group_size):
            qv = int(round(weights[i] * inv_scale))
            if qv > 127:
                qv = 127
            elif qv < -127:
                qv = -127
            q_arr[i] = qv

    return q_arr, s_arr


def write_q8_tensor(out_f, q_arr, s_arr):
    """Write int8 payload followed by little-endian int32 scales."""
    out_f.write(q_arr.tobytes())
    if sys.byteorder != "little":
        s_out = array.array("i", s_arr)
        s_out.byteswap()
        out_f.write(s_out.tobytes())
    else:
        out_f.write(s_arr.tobytes())


def write_f32_tensor(out_f, arr):
    """Write little-endian float32 array."""
    if sys.byteorder != "little":
        f_out = array.array("f", arr)
        f_out.byteswap()
        out_f.write(f_out.tobytes())
    else:
        out_f.write(arr.tobytes())


def parse_header(f):
    """Parse llama2.c v0 (28-byte) or v1 (256-byte 'ak42') header."""
    first_bytes = f.read(4)
    if len(first_bytes) < 4:
        raise ValueError("Input file too small")
    (first_int,) = struct.unpack("<i", first_bytes)

    if first_int == LLAMA2C_V1_MAGIC:
        (version,) = struct.unpack("<i", f.read(4))
        if version != 1:
            raise ValueError(f"Unsupported llama2.c v1+ version: {version}")
        dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = struct.unpack(
            "<7i", f.read(28)
        )
        (shared_flag,) = struct.unpack("<B", f.read(1))
        shared_weights = 1 if shared_flag != 0 else 0
        f.seek(256)
        fmt_ver = 1
    else:
        dim = first_int
        hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = struct.unpack(
            "<6i", f.read(24)
        )
        shared_weights = 1 if vocab_size > 0 else 0
        vocab_size = abs(vocab_size)
        fmt_ver = 0

    return {
        "fmt_ver": fmt_ver,
        "dim": dim,
        "hidden_dim": hidden_dim,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "vocab_size": vocab_size,
        "seq_len": seq_len,
        "shared_weights": shared_weights,
    }


def convert_checkpoint(in_path, out_path):
    in_size = os.path.getsize(in_path)
    with open(in_path, "rb") as f:
        cfg = parse_header(f)
        dim = cfg["dim"]
        hidden_dim = cfg["hidden_dim"]
        n_layers = cfg["n_layers"]
        n_heads = cfg["n_heads"]
        n_kv_heads = cfg["n_kv_heads"]
        vocab_size = cfg["vocab_size"]
        seq_len = cfg["seq_len"]
        shared_weights = cfg["shared_weights"]

        if dim <= 0 or hidden_dim <= 0 or n_layers <= 0 or n_heads <= 0:
            raise ValueError(f"Invalid model dimensions in header: {cfg}")
        if dim % Q8_GROUP_SIZE != 0 or hidden_dim % Q8_GROUP_SIZE != 0:
            raise ValueError(
                f"dim ({dim}) and hidden_dim ({hidden_dim}) must be multiples of {Q8_GROUP_SIZE}"
            )
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")

        head_size = dim // n_heads
        kv_dim = (dim * n_kv_heads) // n_heads
        if kv_dim % Q8_GROUP_SIZE != 0:
            raise ValueError(f"kv_dim ({kv_dim}) must be divisible by {Q8_GROUP_SIZE}")

        print(
            f"Input llama2.c v{cfg['fmt_ver']}: dim={dim}, hidden_dim={hidden_dim}, "
            f"n_layers={n_layers}, n_heads={n_heads}, n_kv_heads={n_kv_heads}, "
            f"vocab_size={vocab_size}, seq_len={seq_len}, shared_weights={shared_weights}"
        )

        # Read standard llama2.c tensor order (all weights for one tensor type
        # across layers are contiguous in the input file).
        print("Reading FP32 weights...")
        token_emb = read_f32_array(f, vocab_size * dim)
        rms_att_all = [read_f32_array(f, dim) for _ in range(n_layers)]
        wq_all = [read_f32_array(f, dim * dim) for _ in range(n_layers)]
        wk_all = [read_f32_array(f, kv_dim * dim) for _ in range(n_layers)]
        wv_all = [read_f32_array(f, kv_dim * dim) for _ in range(n_layers)]
        wo_all = [read_f32_array(f, dim * dim) for _ in range(n_layers)]
        rms_ffn_all = [read_f32_array(f, dim) for _ in range(n_layers)]
        w1_all = [read_f32_array(f, hidden_dim * dim) for _ in range(n_layers)]
        w2_all = [read_f32_array(f, dim * hidden_dim) for _ in range(n_layers)]
        w3_all = [read_f32_array(f, hidden_dim * dim) for _ in range(n_layers)]
        rms_final = read_f32_array(f, dim)

        # v0 checkpoints (such as stories15M.bin) include RoPE freq_cis_real/imag
        # right after rms_final_weight; skip them if present before optional wcls.
        if cfg["fmt_ver"] == 0:
            remaining = in_size - f.tell()
            freq_bytes = seq_len * (head_size // 2) * 2 * 4
            if remaining >= freq_bytes:
                f.seek(freq_bytes, os.SEEK_CUR)

        wcls = None
        if not shared_weights:
            wcls = read_f32_array(f, vocab_size * dim)

    print("Quantizing to Q8_0 (group_size=32, Q16.16 scales)...")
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

        q, s = quantize_f32_to_q8(token_emb)
        write_q8_tensor(out_f, q, s)

        for l in range(n_layers):
            write_f32_tensor(out_f, rms_att_all[l])
            write_f32_tensor(out_f, rms_ffn_all[l])
            for tensor in (
                wq_all[l],
                wk_all[l],
                wv_all[l],
                wo_all[l],
                w1_all[l],
                w2_all[l],
                w3_all[l],
            ):
                q, s = quantize_f32_to_q8(tensor)
                write_q8_tensor(out_f, q, s)
            print(f"  Layer {l + 1}/{n_layers} quantized")

        write_f32_tensor(out_f, rms_final)
        if not shared_weights and wcls is not None:
            q, s = quantize_f32_to_q8(wcls)
            write_q8_tensor(out_f, q, s)

    out_size = os.path.getsize(out_path)
    print(
        f"Done! {out_path}: {out_size:,} bytes ({out_size / (1024 * 1024):.2f} MB), "
        f"compression={in_size / out_size:.2f}x"
    )


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <input_fp32.bin> <output_model_q8.bin.tns>")
        sys.exit(1)
    convert_checkpoint(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()
