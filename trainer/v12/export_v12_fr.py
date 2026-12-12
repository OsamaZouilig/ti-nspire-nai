#!/usr/bin/env python3
"""
Export French Stage 2 SFT checkpoint and V=4096 Byte-Level BPE tokenizer for nspire-llm v1.2:
  - ~/nspire-llm/release_fr/model_q8.bin.tns
  - ~/nspire-llm/release_fr/tokenizer.bin.tns
"""

from __future__ import annotations

import json
import os
import struct
import sys

import torch
from tokenizers import Tokenizer

TRAINER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if not os.path.exists(os.path.join(TRAINER_DIR, "export_q8.py")):
    TRAINER_DIR = os.path.expanduser("~/nspire-llm/repo/trainer")
sys.path.insert(0, TRAINER_DIR)

from export_q8 import export_state_dict_to_q8  # noqa: E402

BASE_DIR = os.path.expanduser("~/nspire-llm")
CKPT_PATH = os.path.join(BASE_DIR, "checkpoints", "sft_fr_final.pt")
TOK_JSON = os.path.join(BASE_DIR, "data", "tokenized_fr", "tokenizer.json")
RELEASE_DIR = os.path.join(BASE_DIR, "release_fr")


def build_byte_level_u2b() -> dict[str, int]:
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
    pieces_bytes: list[bytes] = []
    scores: list[float] = []

    for idx in range(vocab_size):
        sym = inv_vocab[idx]
        if idx in added:
            raw = added[idx].encode("ascii")
            score = 0.0
        else:
            raw = bytes(u2b[ch] for ch in sym)
            if raw == b"\x00":
                raw = b"<0x00>"
            assert b"\x00" not in raw, f"Unexpected NUL byte in token {idx}: {sym!r}"
            score = -float(merge_rank[sym] + 1) if sym in merge_rank else -100000.0
        pieces_bytes.append(raw)
        scores.append(score)

    assert len(set(pieces_bytes)) == vocab_size, "Duplicate token byte strings detected!"
    max_len = max(len(b) for b in pieces_bytes)

    os.makedirs(os.path.dirname(out_bin_path), exist_ok=True)
    with open(out_bin_path, "wb") as f:
        f.write(struct.pack("<i", max_len))
        for raw, sc in zip(pieces_bytes, scores):
            f.write(struct.pack("<fi", float(sc), len(raw)))
            f.write(raw)

    size_kb = os.path.getsize(out_bin_path) / 1024.0
    print(
        f"Exported {out_bin_path}: vocab_size={vocab_size}, max_token_length={max_len}, size={size_kb:.1f} KB"
    )

    hf_tok = Tokenizer.from_file(tok_json_path)
    raw_to_id = {b: i for i, b in enumerate(pieces_bytes)}
    sp_list = sorted(((i, pieces_bytes[i]) for i in added), key=lambda x: x[0])

    def c_greedy_encode(text: str) -> list[int]:
        tokens: list[int] = []
        btext = text.encode("utf-8")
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
        return tokens

    for sample in [
        "<|user|>R = ? si U = 9 V, I = 30 mA<|assistant|>",
        "<|user|>P = ? si U = 12 V, I = 2 A<|assistant|>",
        "<|user|>f = ? si T = 20 ms<|assistant|>",
        "<|user|>Quelle est l'aire d'un cercle ?<|assistant|>",
        "<|user|>Derivee de x^3 ?<|assistant|>",
        " = 300</calc>",
    ]:
        hf_ids = hf_tok.encode(sample, add_special_tokens=False).ids
        c_ids = c_greedy_encode(sample)
        assert hf_ids == c_ids, f"Parity mismatch on {sample!r}: {hf_ids} != {c_ids}"
    print("Byte-Level BPE C-parity verification PASSED (100% match with HuggingFace)")


def main() -> None:
    os.makedirs(RELEASE_DIR, exist_ok=True)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model_out = os.path.join(RELEASE_DIR, "model_q8.bin.tns")
    tok_out = os.path.join(RELEASE_DIR, "tokenizer.bin.tns")

    export_state_dict_to_q8(ckpt["model"], ckpt["config"], model_out)
    export_byte_level_tokenizer(TOK_JSON, tok_out)


if __name__ == "__main__":
    main()
