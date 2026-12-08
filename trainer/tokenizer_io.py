"""
C-parity binary tokenizer I/O for nspire-llm/main.c (`tokenizer.bin.tns`).

Binary format:
  - int32 max_token_length
  - For each token i in 0 .. vocab_size - 1:
      - float32 score
      - int32 len
      - bytes[len]
"""

from __future__ import annotations

import re
import struct
from typing import Dict, List, Optional

_CHUNK_SPLIT_RE = re.compile(
    r"(<\|endoftext\|>|<calc>|</calc>|[\n\r\t<>|0-9]| +[^\n\r\t<>|0-9 ]*)"
)


def parse_hex_byte(s: str) -> Optional[int]:
    """Parse '<0xHH>' into 0..255, matching parse_hex_byte() in main.c."""
    if len(s) == 6 and s[0] == "<" and s[1] == "0" and s[2] in ("x", "X") and s[5] == ">":
        try:
            return int(s[3:5], 16)
        except ValueError:
            return None
    return None


class NspireTokenizer:
    """Exact Python mirror of nspire-llm/main.c's Tokenizer."""

    def __init__(self, path: str, vocab_size: int = 4096) -> None:
        self.path = path
        self.vocab_size = vocab_size
        self.vocab: List[str] = []
        self.vocab_scores: List[float] = []
        self.str_to_id: Dict[str, int] = {}
        self._chunk_cache: Dict[str, List[int]] = {}

        with open(path, "rb") as f:
            raw_hdr = f.read(4)
            if len(raw_hdr) < 4:
                raise ValueError(f"Tokenizer file too small: {path}")
            (self.max_token_length,) = struct.unpack("<i", raw_hdr)

            for idx in range(vocab_size):
                meta = f.read(8)
                if len(meta) < 8:
                    raise ValueError(
                        f"Unexpected EOF in {path} at token {idx}/{vocab_size}"
                    )
                score, length = struct.unpack("<fi", meta)
                if length < 0:
                    raise ValueError(f"Negative token length {length} at token {idx}")
                piece_bytes = f.read(length)
                if len(piece_bytes) != length:
                    raise ValueError(f"Truncated token {idx} in {path}")
                piece = piece_bytes.decode("utf-8", errors="surrogateescape")
                self.vocab.append(piece)
                self.vocab_scores.append(score)
                self.str_to_id[piece] = idx

        self.bos_id = 1
        self.eos_id = self.str_to_id.get("<|endoftext|>", 2)
        self.calc_open_id = self.str_to_id.get("<calc>", -1)
        self.calc_close_id = self.str_to_id.get("</calc>", -1)

    def _greedy_merge(self, tokens: List[int]) -> List[int]:
        """Exact greedy BPE merge loop matching main.c lines 834-858."""
        while len(tokens) >= 2:
            best_score = -1e10
            best_id = -1
            best_idx = -1
            for i in range(len(tokens) - 1):
                merged = self.vocab[tokens[i]] + self.vocab[tokens[i + 1]]
                tid = self.str_to_id.get(merged, -1)
                if tid != -1 and self.vocab_scores[tid] > best_score:
                    best_score = self.vocab_scores[tid]
                    best_id = tid
                    best_idx = i
            if best_idx == -1:
                break
            tokens[best_idx] = best_id
            del tokens[best_idx + 1]
        return tokens

    def _encode_chunk_raw(self, chunk: str) -> List[int]:
        """Encode a single non-empty UTF-8 chunk with character lookup + greedy BPE."""
        tokens: List[int] = []
        for ch in chunk:
            tid = self.str_to_id.get(ch, -1)
            if tid != -1:
                tokens.append(tid)
            else:
                for b in ch.encode("utf-8"):
                    tokens.append(b + 3)
        return self._greedy_merge(tokens)

    def encode_exact(
        self, text: str, bos: bool = True, add_dummy_prefix: bool = True
    ) -> List[int]:
        """Exact line-by-line port of encode_text() in nspire-llm/main.c."""
        tokens: List[int] = []
        if bos:
            tokens.append(1)
        if add_dummy_prefix and text != "":
            dummy = self.str_to_id.get(" ", -1)
            if dummy != -1:
                tokens.append(dummy)

        for ch in text:
            tid = self.str_to_id.get(ch, -1)
            if tid != -1:
                tokens.append(tid)
            else:
                for b in ch.encode("utf-8"):
                    tokens.append(b + 3)

        return self._greedy_merge(tokens)

    def encode_fast(
        self, text: str, bos: bool = True, add_dummy_prefix: bool = True
    ) -> List[int]:
        """Chunk-cached greedy BPE matching encode_exact() on valid vocabularies.

        Splits at boundaries across which no BPE merge exists in the trained
        vocabulary (<calc>, </calc>, digits, newlines, <, >, and before spaces).
        """
        tokens: List[int] = []
        if bos:
            tokens.append(1)

        if text == "":
            return tokens

        if add_dummy_prefix:
            # Mirror main.c: dummy prefix is a leading " " merged with text.
            # If text does not already start with " ", prepend " " before splitting
            # so leading-space word merges (e.g. " Q:") match encode_exact().
            work = " " + text
        else:
            work = text

        pos = 0
        n = len(work)
        for m in _CHUNK_SPLIT_RE.finditer(work):
            if m.start() > pos:
                seg = work[pos : m.start()]
                cached = self._chunk_cache.get(seg)
                if cached is None:
                    cached = self._encode_chunk_raw(seg)
                    self._chunk_cache[seg] = cached
                tokens.extend(cached)
            seg = m.group(0)
            if seg == "<calc>" and self.calc_open_id != -1:
                tokens.append(self.calc_open_id)
            elif seg == "</calc>" and self.calc_close_id != -1:
                tokens.append(self.calc_close_id)
            elif seg == "<|endoftext|>" and self.eos_id != -1:
                tokens.append(self.eos_id)
            else:
                cached = self._chunk_cache.get(seg)
                if cached is None:
                    cached = self._encode_chunk_raw(seg)
                    self._chunk_cache[seg] = cached
                tokens.extend(cached)
            pos = m.end()

        if pos < n:
            seg = work[pos:]
            cached = self._chunk_cache.get(seg)
            if cached is None:
                cached = self._encode_chunk_raw(seg)
                self._chunk_cache[seg] = cached
            tokens.extend(cached)

        return tokens

    def decode(self, tokens: List[int], strip_bos_space: bool = True) -> str:
        """Exact port of decode_token() in nspire-llm/main.c."""
        out_bytes = bytearray()
        prev_token = -1
        for tok in tokens:
            if tok < 0 or tok >= self.vocab_size:
                continue
            piece = self.vocab[tok]
            if strip_bos_space and prev_token == 1 and piece.startswith(" "):
                piece = piece[1:]
            hb = parse_hex_byte(piece)
            if hb is not None:
                out_bytes.append(hb)
            else:
                out_bytes.extend(piece.encode("utf-8", errors="surrogateescape"))
            prev_token = tok
        return out_bytes.decode("utf-8", errors="replace")


def write_tokenizer_bin(
    out_path: str, vocab: List[str], scores: List[float]
) -> int:
    """Write tokenizer.bin.tns in the exact binary layout expected by main.c."""
    if len(vocab) != len(scores):
        raise ValueError("vocab and scores length mismatch")
    if len(set(vocab)) != len(vocab):
        raise ValueError("Duplicate token strings in vocabulary; qsort/bsearch requires uniqueness")

    encoded_pieces = [piece.encode("utf-8") for piece in vocab]
    max_token_length = max((len(b) for b in encoded_pieces), default=1)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<i", max_token_length))
        for piece_bytes, score in zip(encoded_pieces, scores):
            f.write(struct.pack("<fi", float(score), len(piece_bytes)))
            f.write(piece_bytes)

    return max_token_length
