#!/usr/bin/env python3
"""
Train a V=4096 Byte-Level BPE tokenizer and tokenize the English STEM datasets
into contiguous uint16 binary arrays:
  - openstax                -> ~/nspire-llm/data/tokenized_en/train_core.bin
  - auto_math_text+stanford -> ~/nspire-llm/data/tokenized_en/train_pool.bin
"""

from __future__ import annotations

import glob
import json
import os
import time
from typing import Dict, Iterator, List, Tuple

os.environ["TOKENIZERS_PARALLELISM"] = "true"

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

BASE_DIR = os.path.expanduser("~/nspire-llm")
DATA_EN_DIR = os.path.join(BASE_DIR, "data", "en")
OUT_DIR = os.path.join(BASE_DIR, "data", "tokenized_en")

VOCAB_SIZE = 4096
SPECIAL_TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<calc>",
    "</calc>",
]

TRAIN_SAMPLES_PER_SOURCE = 50_000
BATCH_SIZE = 2048


def list_parquet_files(source_name: str) -> List[str]:
    pattern = os.path.join(DATA_EN_DIR, source_name, "*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No parquet files found for {source_name}: {pattern}")
    return files


def iter_source_texts(source_name: str, limit: int | None = None, batch_size: int = BATCH_SIZE) -> Iterator[str]:
    count = 0
    for fpath in list_parquet_files(source_name):
        pf = pq.ParquetFile(fpath)
        for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
            col = batch.column(0).to_pylist()
            for text in col:
                if text and isinstance(text, str):
                    stripped = text.strip()
                    if stripped:
                        yield stripped
                        count += 1
                        if limit is not None and count >= limit:
                            return


def balanced_tokenizer_corpus() -> Iterator[str]:
    for src in ("openstax", "auto_math_text", "stanford"):
        print(f"[Tokenizer] Streaming up to {TRAIN_SAMPLES_PER_SOURCE:,} docs from {src}...", flush=True)
        yield from iter_source_texts(src, limit=TRAIN_SAMPLES_PER_SOURCE)


def train_and_verify_tokenizer(tok_path: str) -> Tokenizer:
    t0 = time.perf_counter()
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(balanced_tokenizer_corpus(), trainer=trainer)
    os.makedirs(os.path.dirname(tok_path), exist_ok=True)
    tok.save(tok_path)

    # Verify vocab size & exact special token IDs
    actual_vocab = tok.get_vocab_size()
    assert actual_vocab == VOCAB_SIZE, f"Expected vocab_size={VOCAB_SIZE}, got {actual_vocab}"
    for expected_id, sp in enumerate(SPECIAL_TOKENS):
        got_id = tok.token_to_id(sp)
        assert got_id == expected_id, f"Special token {sp!r}: expected ID {expected_id}, got {got_id}"

    # Verify atomic special tokens & round-trip decoding
    probe = "<|system|>STEM<|user|>Compute <calc>12 / 6</calc><|assistant|>"
    enc = tok.encode(probe, add_special_tokens=False)
    for sp in ("<|system|>", "<|user|>", "<calc>", "</calc>", "<|assistant|>"):
        sp_id = tok.token_to_id(sp)
        assert sp_id in enc.ids, f"Special token {sp!r} (id={sp_id}) not indivisible in {enc.tokens}"
    decoded = tok.decode(enc.ids, skip_special_tokens=False)
    assert "<calc>12 / 6</calc>" in decoded and "<|user|>" in decoded, f"Unexpected decode: {decoded!r}"

    dt = time.perf_counter() - t0
    print(f"[Tokenizer] Trained V={actual_vocab} ByteLevel BPE in {dt:.1f}s -> {tok_path}", flush=True)
    print(f"[Tokenizer] Special IDs verified: { {sp: tok.token_to_id(sp) for sp in SPECIAL_TOKENS} }", flush=True)
    return tok


def tokenize_sources_to_bin(
    tok: Tokenizer,
    sources: List[str],
    out_bin_path: str,
    eos_id: int,
    batch_size: int = BATCH_SIZE,
) -> Dict[str, Dict[str, int]]:
    os.makedirs(os.path.dirname(out_bin_path), exist_ok=True)
    stats: Dict[str, Dict[str, int]] = {}
    t_start = time.perf_counter()

    with open(out_bin_path, "wb") as fout:
        for src in sources:
            files = list_parquet_files(src)
            src_docs = 0
            src_tokens = 0
            t_src = time.perf_counter()
            print(f"[Tokenize] {src} ({len(files)} shards) -> {out_bin_path}", flush=True)

            for shard_idx, fpath in enumerate(files, 1):
                pf = pq.ParquetFile(fpath)
                shard_docs = 0
                shard_tokens = 0
                for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
                    texts = [t for t in batch.column(0).to_pylist() if t and isinstance(t, str) and t.strip()]
                    if not texts:
                        continue
                    encs = tok.encode_batch(texts, add_special_tokens=False)

                    total_len = sum(len(e.ids) + 1 for e in encs)
                    buf = np.empty(total_len, dtype=np.uint16)
                    pos = 0
                    for e in encs:
                        ids = e.ids
                        n = len(ids)
                        if n > 0:
                            buf[pos : pos + n] = ids
                            pos += n
                        buf[pos] = eos_id
                        pos += 1

                    fout.write(buf.tobytes())
                    shard_docs += len(encs)
                    shard_tokens += total_len

                src_docs += shard_docs
                src_tokens += shard_tokens
                dt_src = time.perf_counter() - t_src
                print(
                    f"  [{src}] shard {shard_idx:2d}/{len(files)} | "
                    f"+{shard_tokens:,} tok (cum {src_tokens:,} tok, {src_docs:,} docs, {dt_src:.1f}s)",
                    flush=True,
                )

            stats[src] = {"docs": src_docs, "tokens": src_tokens}

    total_dt = time.perf_counter() - t_start
    total_tokens = sum(v["tokens"] for v in stats.values())
    total_docs = sum(v["docs"] for v in stats.values())
    print(
        f"[Tokenize] Completed {out_bin_path}: {total_tokens:,} tokens across {total_docs:,} docs in {total_dt:.1f}s",
        flush=True,
    )
    return stats


def verify_bin(path: str, expected_tokens: int, tok: Tokenizer) -> int:
    actual_bytes = os.path.getsize(path)
    expected_bytes = expected_tokens * 2
    assert actual_bytes == expected_bytes, (
        f"Byte size mismatch for {path}: got {actual_bytes:,}, expected {expected_bytes:,}"
    )
    mm = np.memmap(path, dtype=np.uint16, mode="r")
    assert len(mm) == expected_tokens
    sample_max = int(mm[: min(1_000_000, len(mm))].max())
    assert sample_max < VOCAB_SIZE, f"Token ID >= {VOCAB_SIZE} found in {path}: {sample_max}"
    preview = tok.decode(mm[:80].tolist(), skip_special_tokens=False)
    print(f"[Verify] {path}: {len(mm):,} uint16 tokens ({actual_bytes / (1024**2):.2f} MiB), preview={preview[:120]!r}", flush=True)
    del mm
    return actual_bytes


def main() -> None:
    tok_path = os.path.join(OUT_DIR, "tokenizer.json")
    core_path = os.path.join(OUT_DIR, "train_core.bin")
    pool_path = os.path.join(OUT_DIR, "train_pool.bin")
    meta_path = os.path.join(OUT_DIR, "meta.json")

    tok = train_and_verify_tokenizer(tok_path)
    eos_id = tok.token_to_id("<eos>")

    core_stats = tokenize_sources_to_bin(tok, ["openstax"], core_path, eos_id)
    pool_stats = tokenize_sources_to_bin(tok, ["auto_math_text", "stanford"], pool_path, eos_id)

    core_tokens = sum(v["tokens"] for v in core_stats.values())
    pool_tokens = sum(v["tokens"] for v in pool_stats.values())
    core_bytes = verify_bin(core_path, core_tokens, tok)
    pool_bytes = verify_bin(pool_path, pool_tokens, tok)

    meta = {
        "vocab_size": VOCAB_SIZE,
        "dtype": "uint16",
        "special_tokens": {sp: tok.token_to_id(sp) for sp in SPECIAL_TOKENS},
        "train_core": {
            "path": core_path,
            "bytes": core_bytes,
            "tokens": core_tokens,
            "sources": core_stats,
        },
        "train_pool": {
            "path": pool_path,
            "bytes": pool_bytes,
            "tokens": pool_tokens,
            "sources": pool_stats,
        },
        "grand_total_tokens": core_tokens + pool_tokens,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("\n================ FINAL TOKEN COUNTS ================", flush=True)
    print(f"openstax (train_core.bin)     : {core_stats['openstax']['tokens']:>15,} tokens ({core_stats['openstax']['docs']:,} docs)")
    print(f"auto_math_text                : {pool_stats['auto_math_text']['tokens']:>15,} tokens ({pool_stats['auto_math_text']['docs']:,} docs)")
    print(f"stanford                      : {pool_stats['stanford']['tokens']:>15,} tokens ({pool_stats['stanford']['docs']:,} docs)")
    print(f"train_pool.bin total          : {pool_tokens:>15,} tokens ({pool_bytes / (1024**3):.2f} GiB)")
    print(f"train_core.bin total          : {core_tokens:>15,} tokens ({core_bytes / (1024**2):.2f} MiB)")
    print(f"GRAND TOTAL                   : {core_tokens + pool_tokens:>15,} tokens", flush=True)
    print("====================================================", flush=True)


if __name__ == "__main__":
    main()
