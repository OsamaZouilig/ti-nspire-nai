#!/usr/bin/env python3
"""
Train a custom 4,096-token BPE tokenizer for EN or FR STEM data and export
to `out/<lang>/tokenizer.bin.tns` in the exact binary format of nspire-llm/main.c.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Iterator, List, Tuple

from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from tokenizer_io import NspireTokenizer, write_tokenizer_bin

CALC_MERGE_CHAIN: List[Tuple[str, float]] = [
    ("<c", 100.0),
    ("<ca", 99.0),
    ("<cal", 98.0),
    ("<calc", 97.0),
    ("<calc>", 96.0),
    ("</", 100.0),
    ("</c", 99.0),
    ("</ca", 98.0),
    ("</cal", 97.0),
    ("</calc", 96.0),
    ("</calc>", 95.0),
]

DISALLOWED_MERGE_CHARS = set("<>\n\r\t0123456789")


def iter_clean_lines(path: str) -> Iterator[str]:
    """Yield training lines stripped of special delimiters so BPE learns clean words."""
    with open(path, "r", encoding="ascii") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line or line == "<|endoftext|>":
                continue
            cleaned = line.replace("<calc>", " ").replace("</calc>", " ")
            yield cleaned


def is_valid_learned_merge(token_str: str) -> bool:
    """Ensure learned merges cannot interfere with <calc>, digits, newlines, or chunking."""
    if not token_str or len(token_str) < 2:
        return False
    if any(ch in DISALLOWED_MERGE_CHARS for ch in token_str):
        return False
    # Space is only allowed as a word-initial prefix (SentencePiece style).
    if " " in token_str[1:]:
        return False
    # Require strictly printable ASCII.
    if not all(0x20 <= ord(ch) <= 0x7E for ch in token_str):
        return False
    return True


def train_and_export(
    lang: str, input_path: str, output_path: str, vocab_size: int = 4096
) -> None:
    if vocab_size != 4096:
        raise ValueError(f"Expected vocab_size=4096 for nspire-llm, got {vocab_size}")
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Training corpus not found: {input_path}")

    print(f"[{lang.upper()}] Training BPE merges on {input_path}...")
    hf_tok = Tokenizer(models.BPE(unk_token="<unk>"))
    hf_tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always"),
            pre_tokenizers.Digits(individual_digits=True),
        ]
    )
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size + 512,  # over-train slightly so filtering still yields full 4096
        min_frequency=2,
        special_tokens=["<unk>", "<s>", "</s>"],
        show_progress=True,
    )
    hf_tok.train_from_iterator(iter_clean_lines(input_path), trainer=trainer)

    model_json = json.loads(hf_tok.to_str())
    raw_merges = model_json["model"]["merges"]

    # Build exact 4,096-entry vocab matching nspire-llm/main.c layout:
    #   0..2     : <unk>, <s>, </s>
    #   3..258   : <0x00> .. <0xFF>
    #   259..269 : <calc> & </calc> priority merge chain
    #   270..364 : printable ASCII 0x20 .. 0x7E
    #   365..4095: learned BPE merges (score = -rank) + <unused_k> padding if needed
    vocab: List[str] = []
    scores: List[float] = []
    seen = set()

    def add_token(piece: str, score: float) -> None:
        if piece in seen:
            raise ValueError(f"Duplicate fixed vocabulary entry: {piece!r}")
        seen.add(piece)
        vocab.append(piece)
        scores.append(score)

    # 0..2: Special tokens (ID 1 is both BOS and stop/EOS in main.c)
    add_token("<unk>", 0.0)
    add_token("<s>", 0.0)
    add_token("</s>", 0.0)

    # 3..258: Byte fallback tokens <0x00> .. <0xFF>
    for b in range(256):
        add_token(f"<0x{b:02X}>", -100000.0)

    # 259..269: <calc> and </calc> greedy merge chain
    for piece, sc in CALC_MERGE_CHAIN:
        add_token(piece, sc)

    # 270..364: Single printable ASCII chars 0x20..0x7E
    for code in range(0x20, 0x7F):
        add_token(chr(code), -10000.0)

    assert len(vocab) == 365, f"Expected 365 fixed tokens, got {len(vocab)}"

    # 365..4095: Learned BPE merges from HuggingFace tokenizers
    n_needed = vocab_size - len(vocab)
    added_merges = 0
    for rank, merge in enumerate(raw_merges):
        if added_merges >= n_needed:
            break
        if isinstance(merge, (list, tuple)):
            merged_raw = "".join(merge)
        else:
            merged_raw = merge.replace(" ", "")
        merged_ascii = merged_raw.replace("\u2581", " ")
        if merged_ascii in seen:
            continue
        if not is_valid_learned_merge(merged_ascii):
            continue
        seen.add(merged_ascii)
        vocab.append(merged_ascii)
        scores.append(-float(rank))
        added_merges += 1

    pad_idx = 0
    while len(vocab) < vocab_size:
        pad_tok = f"<unused_{pad_idx}>"
        pad_idx += 1
        if pad_tok not in seen:
            seen.add(pad_tok)
            vocab.append(pad_tok)
            scores.append(-1000000.0)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    max_len = write_tokenizer_bin(output_path, vocab, scores)
    size_kb = os.path.getsize(output_path) / 1024.0
    print(
        f"[{lang.upper()}] Exported {output_path}: vocab_size={len(vocab)}, "
        f"learned_merges={added_merges}, padded={pad_idx}, "
        f"max_token_length={max_len}, size={size_kb:.1f} KB"
    )

    verify_tokenizer(lang, output_path, input_path)


def verify_tokenizer(lang: str, bin_path: str, corpus_path: str) -> None:
    """Automatic round-trip and C-parity verification after export."""
    tok = NspireTokenizer(bin_path, vocab_size=4096)
    assert len(tok.vocab) == 4096
    assert len(set(tok.vocab)) == 4096
    assert tok.calc_open_id == 263, f"Expected <calc>=263, got {tok.calc_open_id}"
    assert tok.calc_close_id == 269, f"Expected </calc>=269, got {tok.calc_close_id}"

    # 1. Verify newline maps to <0x0A> (token 13)
    nl_ids = tok.encode_exact("\n", bos=False, add_dummy_prefix=False)
    assert nl_ids == [13], f"Expected newline -> [13], got {nl_ids}"
    assert tok.decode(nl_ids, strip_bos_space=False) == "\n"

    # 2. Verify main.c's resolve_and_inject_calc() string " = 1470</calc>"
    inj_str = " = 1470</calc>"
    inj_exact = tok.encode_exact(inj_str, bos=False, add_dummy_prefix=False)
    inj_fast = tok.encode_fast(inj_str, bos=False, add_dummy_prefix=False)
    assert inj_exact == inj_fast, f"Injection mismatch: {inj_exact} vs {inj_fast}"
    assert inj_exact[-1] == tok.calc_close_id, f"Expected </calc> at end, got {inj_exact}"
    assert tok.decode(inj_exact, strip_bos_space=False) == inj_str

    # 3. Verify canonical EN/FR prompts and 200 sampled lines from corpus
    samples: List[str] = [
        (
            "Q: A 12V source feeds a 470 ohm and 1000 ohm resistor in series. Find the current.\n"
            "A: Total resistance R = <calc>470 + 1000</calc> ohm. Current I = V / R = <calc>12 / (470 + 1000)</calc> A.\n"
            if lang == "en"
            else "Q: Une source de 12V alimente deux resistances de 470 ohm et 1000 ohm en serie. Calcule le courant.\n"
            "A: Resistance totale R = <calc>470 + 1000</calc> ohm. Courant I = V / R = <calc>12 / (470 + 1000)</calc> A.\n"
        )
    ]

    with open(corpus_path, "r", encoding="ascii") as f:
        raw_samples = [s.strip() + "\n" for s in f.read().split("<|endoftext|>") if s.strip()]
    rng = random.Random(1234)
    if len(raw_samples) > 200:
        samples.extend(rng.sample(raw_samples, 200))
    else:
        samples.extend(raw_samples)

    total_chars = 0
    total_tokens = 0
    for idx, text in enumerate(samples):
        ids_exact = tok.encode_exact(text, bos=True, add_dummy_prefix=True)
        ids_fast = tok.encode_fast(text, bos=True, add_dummy_prefix=True)
        assert ids_exact == ids_fast, (
            f"encode_fast != encode_exact on sample {idx}:\n"
            f"text={text!r}\nexact={ids_exact}\nfast={ids_fast}"
        )
        assert tok.calc_open_id in ids_exact, f"<calc> not atomic in sample {idx}: {text!r}"
        assert tok.calc_close_id in ids_exact, f"</calc> not atomic in sample {idx}: {text!r}"
        decoded = tok.decode(ids_exact[1:], strip_bos_space=True)
        # Note: encode_text adds a leading " " dummy prefix; decode() strips leading " "
        # only when prev_token == 1. Check with full [1, ...] decode too:
        decoded_with_bos = tok.decode(ids_exact, strip_bos_space=True)
        expected_with_bos = "<s>" + text
        assert decoded_with_bos == expected_with_bos, (
            f"Round-trip mismatch on sample {idx}:\n"
            f"expected={expected_with_bos!r}\ngot     ={decoded_with_bos!r}"
        )
        total_chars += len(text)
        total_tokens += len(ids_exact)

    chars_per_tok = total_chars / max(total_tokens, 1)
    print(
        f"[{lang.upper()}] Verification PASSED: {len(samples)} samples round-tripped cleanly "
        f"(<calc>={tok.calc_open_id}, </calc>={tok.calc_close_id}, "
        f"avg {chars_per_tok:.2f} chars/token)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 4K BPE tokenizer for nspire-llm.")
    parser.add_argument("--lang", choices=["en", "fr"], required=True, help="Target language")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Input corpus path (default: data/stem_train_<lang>.txt)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output binary path (default: out/<lang>/tokenizer.bin.tns)",
    )
    parser.add_argument("--vocab_size", type=int, default=4096, help="Vocabulary size (4096)")
    args = parser.parse_args()

    input_path = args.input or os.path.join("data", f"stem_train_{args.lang}.txt")
    output_path = args.output or os.path.join("out", args.lang, "tokenizer.bin.tns")
    train_and_export(args.lang, input_path, output_path, args.vocab_size)


if __name__ == "__main__":
    main()
