#!/usr/bin/env python3
"""
Download, ASCII-normalize, tokenize, and verify the French STEM corpus & V=4096
Byte-Level BPE tokenizer for nspire-llm v1.2 (TI-Nspire CX II-T CAS):
  - STEM-filtered Wikipedia FR + HAL (000..003) -> ~/nspire-llm/data/tokenized_fr/train_core.bin
  - General Wikipedia FR + HAL (000..015) + Theses (000..002) -> ~/nspire-llm/data/tokenized_fr/train_pool.bin
  - Tokenizer + C binary parity export -> tokenizer.json, tokenizer.bin.tns, meta.json
"""

from __future__ import annotations

import json
import os
import re
import struct
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Dict, Iterator, List, Tuple

os.environ["TOKENIZERS_PARALLELISM"] = "true"

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

REPO_TRAINER = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.exists(os.path.join(REPO_TRAINER, "math_eval.py")):
    sys.path.insert(0, REPO_TRAINER)
else:
    sys.path.insert(0, os.path.expanduser("~/nspire-llm/repo/trainer"))

from math_eval import is_strict_ascii, sanitize_ascii  # noqa: E402

BASE_DIR = os.path.expanduser("~/nspire-llm")
FR_CACHE_DIR = os.path.join(BASE_DIR, "data", "fr")
OUT_DIR = os.path.join(BASE_DIR, "data", "tokenized_fr")

HF_REPO = "OpenLLM-France/Lucie-Training-Dataset"
WIKI_SHARDS = [f"data/v1.1/natural/fr/Wikipedia/Wikipedia--fr--{i:03d}.parquet" for i in range(127)]
HAL_CORE_SHARDS = [f"data/v1.1/natural/fr/HAL/HAL--{i:03d}.parquet" for i in range(4)]
HAL_POOL_SHARDS = [f"data/v1.1/natural/fr/HAL/HAL--{i:03d}.parquet" for i in range(4, 16)]
THESES_SHARDS = [f"data/v1.1/natural/fr/Theses/Theses--{i:03d}.parquet" for i in range(3)]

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

BATCH_SIZE = 512
MIN_DOC_CHARS = 120

_WHITESPACE_LINE_RE = re.compile(r"[ \t]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_TRANSLATE_MAP = str.maketrans(
    {
        "\u03a9": "ohm",
        "\u2126": "ohm",
        "\u00b5": "u",
        "\u03bc": "u",
        "\u00d7": "*",
        "\u00f7": "/",
        "\u00b2": "^2",
        "\u00b3": "^3",
        "\u2212": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u0153": "oe",
        "\u0152": "OE",
        "\u00e6": "ae",
        "\u00c6": "AE",
        "\u00b0": " deg",
        "\u03c0": "pi",
        "\u00ab": '"',
        "\u00bb": '"',
        "\u2026": "...",
        "\u2248": "~=",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2260": "!=",
        "\u2192": "->",
        "\u21d2": "=>",
        "\u00b1": "+/-",
    }
)

_STEM_RE = re.compile(
    r"\b("
    r"mathematiques?|physique|chimie|electronique|electricite|mecanique|thermodynamique|"
    r"informatique|reseaux?|algebre|geometrie|derivees?|integrales?|equations?|theoremes?|"
    r"resistances?|condensateurs?|bobines?|inductances?|circuits?|courants?|tensions?|"
    r"puissances?|energies?|cinetique|potentielle|atomes?|molecules?|mole|molarite|"
    r"calculs?|frequences?|periodes?|oscillations?|optiques?|quantiques?|algorithmes?|"
    r"binaires?|hexadecimal|adresse ip|sous-reseau|masque|loi d'ohm|kirchhoff|volt|"
    r"ampere|ohm|watt|joule|newton|pascal|kelvin|hertz|farad|henry|vecteur|matrice|"
    r"polynome|fonction|logarithme|exponentielle|trigonometrie|probabilite|statistique|"
    r"vitesse|acceleration|force|masse|volume|densite|pression|temperature|entropie|"
    r"enthalpie|solution|acide|base|reaction|stoechiometrie|pont diviseur|reactance|impedance"
    r")\b",
    re.IGNORECASE,
)


import unicodedata

def clean_fr_ascii(text: str) -> str:
    """Fast vectorized-friendly strict 7-bit printable ASCII cleaner for TI-Nspire."""
    mapped = text.translate(_TRANSLATE_MAP)
    if mapped.isascii():
        ascii_text = mapped
    else:
        ascii_text = unicodedata.normalize("NFKD", mapped).encode("ascii", "ignore").decode("ascii")
    ascii_text = _WHITESPACE_LINE_RE.sub(" ", ascii_text)
    ascii_text = _BLANK_LINES_RE.sub("\n\n", ascii_text)
    return ascii_text.strip()


def is_stem_doc(ascii_text: str) -> bool:
    if len(_STEM_RE.findall(ascii_text[:3000])) >= 2:
        return True
    if "$" in ascii_text and ("^" in ascii_text or "=" in ascii_text) and _STEM_RE.search(ascii_text[:3000]):
        return True
    return False


def download_shard(rel_path: str, retries: int = 5) -> str:
    os.makedirs(FR_CACHE_DIR, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return hf_hub_download(
                repo_id=HF_REPO,
                filename=rel_path,
                repo_type="dataset",
                local_dir=FR_CACHE_DIR,
            )
        except Exception as exc:
            last_err = exc
            wait_s = min(30, 3 * attempt)
            print(f"[HF Retry {attempt}/{retries}] {rel_path}: {exc} (sleep {wait_s}s)", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Failed downloading {rel_path} after {retries} attempts: {last_err}")


def iter_cleaned_shard_texts(local_path: str, limit: int | None = None) -> Iterator[str]:
    pf = pq.ParquetFile(local_path)
    count = 0
    for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=["text"]):
        for raw in batch.column(0).to_pylist():
            if not raw or not isinstance(raw, str):
                continue
            cleaned = clean_fr_ascii(raw)
            if len(cleaned) < MIN_DOC_CHARS:
                continue
            yield cleaned
            count += 1
            if limit is not None and count >= limit:
                return


def collect_tokenizer_corpus(
    wiki_paths: List[str],
    hal_paths: List[str],
    theses_paths: List[str],
) -> Iterator[str]:
    # Bound total BPE training corpus to ~120 MB of balanced STEM slices so BpeTrainer finishes in <15s cleanly
    wiki_target = 50_000
    hal_target = 10_000
    theses_target = 4_000
    max_chars_per_doc = 4_000

    n_stem = 0
    print(f"[Tokenizer] Collecting up to {wiki_target:,} French STEM Wikipedia slices...", flush=True)
    for p in wiki_paths:
        for txt in iter_cleaned_shard_texts(p):
            if is_stem_doc(txt):
                yield txt[:max_chars_per_doc]
                n_stem += 1
                if n_stem >= wiki_target:
                    break
        if n_stem >= wiki_target:
            break
    print(f"[Tokenizer] Collected {n_stem:,} STEM Wikipedia slices.", flush=True)

    n_hal = 0
    print(f"[Tokenizer] Collecting up to {hal_target:,} French HAL slices...", flush=True)
    for p in hal_paths:
        for txt in iter_cleaned_shard_texts(p):
            yield txt[:max_chars_per_doc]
            n_hal += 1
            if n_hal >= hal_target:
                break
        if n_hal >= hal_target:
            break
    print(f"[Tokenizer] Collected {n_hal:,} HAL slices.", flush=True)

    n_theses = 0
    print(f"[Tokenizer] Collecting up to {theses_target:,} French Theses slices...", flush=True)
    for p in theses_paths:
        for txt in iter_cleaned_shard_texts(p):
            # Sample intro + middle slice of each thesis so vocabulary covers science/equations cleanly
            mid = max(0, len(txt) // 3)
            yield txt[mid : mid + max_chars_per_doc]
            n_theses += 1
            if n_theses >= theses_target:
                break
        if n_theses >= theses_target:
            break
    print(f"[Tokenizer] Collected {n_theses:,} Theses slices.", flush=True)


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
    with open(tok_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    vocab_map = data["model"]["vocab"]
    merges = data["model"]["merges"]
    added = {item["id"]: item["content"] for item in data.get("added_tokens", [])}
    vocab_size = len(vocab_map)
    assert vocab_size == VOCAB_SIZE, f"Expected vocab_size={VOCAB_SIZE}, got {vocab_size}"

    inv_vocab = {idx: tok for tok, idx in vocab_map.items()}
    merge_rank = {}
    for rank, m in enumerate(merges):
        piece = "".join(m) if isinstance(m, list) else m.replace(" ", "")
        merge_rank[piece] = rank

    u2b = build_byte_level_u2b()
    pieces_bytes: List[bytes] = []
    scores: List[float] = []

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

    # Exact C greedy BPE parity verification
    hf_tok = Tokenizer.from_file(tok_json_path)
    raw_to_id = {b: i for i, b in enumerate(pieces_bytes)}
    sp_list = sorted(((i, pieces_bytes[i]) for i in added), key=lambda x: x[0])

    def c_greedy_encode(text: str) -> List[int]:
        tokens: List[int] = []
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
        "<|user|>Quelle est l'aire d'un cercle ?<|assistant|>",
        "<|user|>Calcule l'energie cinetique d'une balle de 500 g a 72 km/h.<|assistant|>",
        " = 300</calc>",
    ]:
        hf_ids = hf_tok.encode(sample, add_special_tokens=False).ids
        c_ids = c_greedy_encode(sample)
        assert hf_ids == c_ids, f"BPE C-parity mismatch on {sample!r}: {hf_ids} != {c_ids}"

    print(
        f"[Tokenizer] Exported {out_bin_path} ({os.path.getsize(out_bin_path) / 1024:.1f} KB, "
        f"max_len={max_len}) — Byte-Level BPE C-parity PASSED",
        flush=True,
    )


def train_and_verify_tokenizer(
    tok_json_path: str,
    tok_bin_path: str,
    wiki_paths: List[str],
    hal_paths: List[str],
    theses_paths: List[str],
) -> Tokenizer:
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
    tok.train_from_iterator(
        collect_tokenizer_corpus(wiki_paths, hal_paths, theses_paths),
        trainer=trainer,
    )
    os.makedirs(os.path.dirname(tok_json_path), exist_ok=True)
    tok.save(tok_json_path)

    assert tok.get_vocab_size() == VOCAB_SIZE
    for expected_id, sp in enumerate(SPECIAL_TOKENS):
        got_id = tok.token_to_id(sp)
        assert got_id == expected_id, f"Special token {sp!r}: expected {expected_id}, got {got_id}"

    probe = "<|system|>STEM<|user|>Calcule <calc>9 / (30 / 1000)</calc><|assistant|>"
    enc = tok.encode(probe, add_special_tokens=False)
    for sp in ("<|system|>", "<|user|>", "<calc>", "</calc>", "<|assistant|>"):
        assert tok.token_to_id(sp) in enc.ids, f"Special token {sp!r} split unexpectedly!"
    decoded = tok.decode(enc.ids, skip_special_tokens=False)
    assert "<calc>9 / (30 / 1000)</calc>" in decoded and is_strict_ascii(decoded)

    print(
        f"[Tokenizer] Trained French V={VOCAB_SIZE} ByteLevel BPE in {time.perf_counter() - t0:.1f}s -> {tok_json_path}",
        flush=True,
    )
    export_byte_level_tokenizer(tok_json_path, tok_bin_path)
    return tok


def _encode_write_batch(tok: Tokenizer, texts: List[str], fout, eos_id: int) -> Tuple[int, int]:
    if not texts:
        return 0, 0
    # Split very large HAL/Theses papers into 64KB chunks before encode_batch to keep RAM low & Rayon balanced,
    # while emitting <eos> only at true document boundaries.
    chunk_size = 65536
    chunks: List[str] = []
    doc_end_mask: List[bool] = []
    for t in texts:
        if len(t) <= chunk_size:
            chunks.append(t)
            doc_end_mask.append(True)
        else:
            for start in range(0, len(t), chunk_size):
                chunks.append(t[start : start + chunk_size])
                doc_end_mask.append(start + chunk_size >= len(t))

    encs = tok.encode_batch(chunks, add_special_tokens=False)
    total_len = sum(len(e.ids) + (1 if is_end else 0) for e, is_end in zip(encs, doc_end_mask))
    buf = np.empty(total_len, dtype=np.uint16)
    pos = 0
    for e, is_end in zip(encs, doc_end_mask):
        ids = e.ids
        n = len(ids)
        if n > 0:
            buf[pos : pos + n] = ids
            pos += n
        if is_end:
            buf[pos] = eos_id
            pos += 1
    fout.write(buf.tobytes())
    return len(texts), total_len


def download_many(shards: List[str], max_workers: int = 4, label: str = "HF") -> List[str]:
    print(f"[Download] Ensuring {len(shards)} {label} parquet shard(s)...", flush=True)
    t0 = time.perf_counter()
    results: List[str] = [""] * len(shards)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs: List[Tuple[int, Future[str]]] = [
            (idx, ex.submit(download_shard, s)) for idx, s in enumerate(shards)
        ]
        for idx, fut in futs:
            results[idx] = fut.result()
            if (idx + 1) % 20 == 0 or (idx + 1) == len(shards):
                print(
                    f"  [{label}] {idx + 1}/{len(shards)} ready ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    return results


def verify_bin(path: str, expected_tokens: int, tok: Tokenizer) -> int:
    actual_bytes = os.path.getsize(path)
    expected_bytes = expected_tokens * 2
    assert actual_bytes == expected_bytes, f"Byte size mismatch: {actual_bytes} != {expected_bytes}"
    mm = np.memmap(path, dtype=np.uint16, mode="r")
    assert len(mm) == expected_tokens
    sample_max = int(mm[: min(1_000_000, len(mm))].max())
    assert sample_max < VOCAB_SIZE, f"Token ID >= {VOCAB_SIZE}: {sample_max}"
    preview = tok.decode(mm[:80].tolist(), skip_special_tokens=False)
    assert is_strict_ascii(preview), f"Non-ASCII token decoded in {path}: {preview!r}"
    print(
        f"[Verify] {path}: {len(mm):,} uint16 tokens ({actual_bytes / (1024**2):.2f} MiB) | preview={preview[:110]!r}",
        flush=True,
    )
    del mm
    return actual_bytes


def main() -> None:
    os.makedirs(FR_CACHE_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    # Phase 1: Download initial subset to train V=4096 French BPE tokenizer
    wiki_head = download_many(WIKI_SHARDS[:20], max_workers=4, label="Wiki-head")
    hal_core_paths = download_many(HAL_CORE_SHARDS, max_workers=4, label="HAL-core")
    theses_paths = download_many(THESES_SHARDS, max_workers=3, label="Theses")

    tok_json_path = os.path.join(OUT_DIR, "tokenizer.json")
    tok_bin_path = os.path.join(OUT_DIR, "tokenizer.bin.tns")
    tok = train_and_verify_tokenizer(
        tok_json_path, tok_bin_path, wiki_head, hal_core_paths, theses_paths
    )
    eos_id = tok.token_to_id("<eos>")

    # Phase 2: Download remaining Wikipedia + HAL pool shards
    wiki_rest = download_many(WIKI_SHARDS[20:], max_workers=4, label="Wiki-rest")
    wiki_paths = wiki_head + wiki_rest
    hal_pool_paths = download_many(HAL_POOL_SHARDS, max_workers=4, label="HAL-pool")

    core_path = os.path.join(OUT_DIR, "train_core.bin")
    pool_path = os.path.join(OUT_DIR, "train_pool.bin")
    meta_path = os.path.join(OUT_DIR, "meta.json")

    stats: Dict[str, Dict[str, int]] = {
        "wikipedia_stem": {"docs": 0, "tokens": 0},
        "wikipedia_general": {"docs": 0, "tokens": 0},
        "hal_stem_core": {"docs": 0, "tokens": 0},
        "hal_general_pool": {"docs": 0, "tokens": 0},
        "theses_pool": {"docs": 0, "tokens": 0},
    }

    t_tok = time.perf_counter()
    with open(core_path, "wb") as f_core, open(pool_path, "wb") as f_pool:
        # 1. Wikipedia (STEM -> core, General -> pool)
        print(f"[Tokenize] Streaming {len(wiki_paths)} Wikipedia FR shards...", flush=True)
        for idx, p in enumerate(wiki_paths, 1):
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=["text"]):
                core_texts: List[str] = []
                pool_texts: List[str] = []
                for raw in batch.column(0).to_pylist():
                    if not raw or not isinstance(raw, str):
                        continue
                    c = clean_fr_ascii(raw)
                    if len(c) < MIN_DOC_CHARS:
                        continue
                    if is_stem_doc(c):
                        core_texts.append(c)
                    else:
                        pool_texts.append(c)
                d, tk = _encode_write_batch(tok, core_texts, f_core, eos_id)
                stats["wikipedia_stem"]["docs"] += d
                stats["wikipedia_stem"]["tokens"] += tk
                d, tk = _encode_write_batch(tok, pool_texts, f_pool, eos_id)
                stats["wikipedia_general"]["docs"] += d
                stats["wikipedia_general"]["tokens"] += tk
            if idx % 20 == 0 or idx == len(wiki_paths):
                print(
                    f"  [Wiki {idx:3d}/{len(wiki_paths)}] core={stats['wikipedia_stem']['tokens']:,} "
                    f"| pool={stats['wikipedia_general']['tokens']:,} ({time.perf_counter() - t_tok:.1f}s)",
                    flush=True,
                )

        # 2. HAL core shards (STEM -> core, non-STEM -> pool)
        print(f"[Tokenize] Streaming {len(hal_core_paths)} HAL-core shards...", flush=True)
        for idx, p in enumerate(hal_core_paths, 1):
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=["text"]):
                core_texts = []
                pool_texts = []
                for raw in batch.column(0).to_pylist():
                    if not raw or not isinstance(raw, str):
                        continue
                    c = clean_fr_ascii(raw)
                    if len(c) < MIN_DOC_CHARS:
                        continue
                    if is_stem_doc(c):
                        core_texts.append(c)
                    else:
                        pool_texts.append(c)
                d, tk = _encode_write_batch(tok, core_texts, f_core, eos_id)
                stats["hal_stem_core"]["docs"] += d
                stats["hal_stem_core"]["tokens"] += tk
                d, tk = _encode_write_batch(tok, pool_texts, f_pool, eos_id)
                stats["hal_general_pool"]["docs"] += d
                stats["hal_general_pool"]["tokens"] += tk
            print(
                f"  [HAL-core {idx}/{len(hal_core_paths)}] hal_core={stats['hal_stem_core']['tokens']:,} tok",
                flush=True,
            )

        # 3. HAL pool shards -> pool
        print(f"[Tokenize] Streaming {len(hal_pool_paths)} HAL-pool shards...", flush=True)
        for idx, p in enumerate(hal_pool_paths, 1):
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=["text"]):
                pool_texts = []
                for raw in batch.column(0).to_pylist():
                    if not raw or not isinstance(raw, str):
                        continue
                    c = clean_fr_ascii(raw)
                    if len(c) >= MIN_DOC_CHARS:
                        pool_texts.append(c)
                d, tk = _encode_write_batch(tok, pool_texts, f_pool, eos_id)
                stats["hal_general_pool"]["docs"] += d
                stats["hal_general_pool"]["tokens"] += tk
            if idx % 4 == 0 or idx == len(hal_pool_paths):
                print(
                    f"  [HAL-pool {idx:2d}/{len(hal_pool_paths)}] hal_pool={stats['hal_general_pool']['tokens']:,} tok",
                    flush=True,
                )

        # 4. Theses shards -> pool
        print(f"[Tokenize] Streaming {len(theses_paths)} Theses shards...", flush=True)
        for idx, p in enumerate(theses_paths, 1):
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=["text"]):
                pool_texts = []
                for raw in batch.column(0).to_pylist():
                    if not raw or not isinstance(raw, str):
                        continue
                    c = clean_fr_ascii(raw)
                    if len(c) >= MIN_DOC_CHARS:
                        pool_texts.append(c)
                d, tk = _encode_write_batch(tok, pool_texts, f_pool, eos_id)
                stats["theses_pool"]["docs"] += d
                stats["theses_pool"]["tokens"] += tk
            print(
                f"  [Theses {idx}/{len(theses_paths)}] theses_pool={stats['theses_pool']['tokens']:,} tok",
                flush=True,
            )

    core_tokens = stats["wikipedia_stem"]["tokens"] + stats["hal_stem_core"]["tokens"]
    pool_tokens = (
        stats["wikipedia_general"]["tokens"]
        + stats["hal_general_pool"]["tokens"]
        + stats["theses_pool"]["tokens"]
    )
    core_bytes = verify_bin(core_path, core_tokens, tok)
    pool_bytes = verify_bin(pool_path, pool_tokens, tok)

    assert core_tokens >= 50_000_000, f"train_core.bin too small: {core_tokens:,} < 50M"
    assert pool_tokens >= 500_000_000, f"train_pool.bin too small: {pool_tokens:,} < 500M"

    meta = {
        "lang": "fr",
        "ascii_normalized": True,
        "vocab_size": VOCAB_SIZE,
        "dtype": "uint16",
        "special_tokens": {sp: tok.token_to_id(sp) for sp in SPECIAL_TOKENS},
        "train_core": {
            "path": core_path,
            "bytes": core_bytes,
            "tokens": core_tokens,
            "sources": {
                "wikipedia_stem": stats["wikipedia_stem"],
                "hal_stem_core": stats["hal_stem_core"],
            },
        },
        "train_pool": {
            "path": pool_path,
            "bytes": pool_bytes,
            "tokens": pool_tokens,
            "sources": {
                "wikipedia_general": stats["wikipedia_general"],
                "hal_general_pool": stats["hal_general_pool"],
                "theses_pool": stats["theses_pool"],
            },
        },
        "grand_total_tokens": core_tokens + pool_tokens,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("\n================ FINAL FRENCH TOKEN COUNTS ================", flush=True)
    for k, v in stats.items():
        print(f"{k:22s}: {v['tokens']:>15,} tokens ({v['docs']:,} docs)")
    print(f"train_core.bin total  : {core_tokens:>15,} tokens ({core_bytes / (1024**2):.2f} MiB)")
    print(f"train_pool.bin total  : {pool_tokens:>15,} tokens ({pool_bytes / (1024**3):.2f} GiB)")
    print(f"GRAND TOTAL           : {core_tokens + pool_tokens:>15,} tokens", flush=True)
    print("===========================================================", flush=True)


if __name__ == "__main__":
    main()
