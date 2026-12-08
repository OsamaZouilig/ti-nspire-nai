"""
Strict ASCII sanitizer and C-parity arithmetic evaluator for <calc>...</calc>.

Mirrors nspire-llm/main.c:
  - eval_math_expr() / parse_expr() / parse_term() / parse_unary() / parse_power() / parse_primary()
  - format_calc_result()
  - CALC_MAX_EXPR = 64
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import List, Tuple

CALC_MAX_EXPR = 64
CALC_SAFE_MAX_LEN = 55
CALC_ALLOWED_CHARS = frozenset("0123456789.+-*/^() ")

_SYMBOL_MAP = str.maketrans(
    {
        "\u03a9": "ohm",  # Greek capital Omega
        "\u2126": "ohm",  # Ohm sign
        "\u00b5": "u",    # Micro sign
        "\u03bc": "u",    # Greek small letter mu
        "\u00d7": "*",    # Multiplication sign
        "\u00f7": "/",    # Division sign
        "\u00b2": "^2",   # Superscript 2
        "\u00b3": "^3",   # Superscript 3
        "\u2212": "-",    # Minus sign
        "\u2013": "-",    # En dash
        "\u2014": "-",    # Em dash
        "\u2018": "'",    # Left single quote
        "\u2019": "'",    # Right single quote
        "\u201c": '"',    # Left double quote
        "\u201d": '"',    # Right double quote
        "\u0153": "oe",   # oe ligature
        "\u0152": "OE",   # OE ligature
        "\u00e6": "ae",   # ae ligature
        "\u00c6": "AE",   # AE ligature
        "\u00b0": " deg", # Degree sign
        "\u03c0": "pi",   # Greek pi
    }
)

_CALC_SPAN_RE = re.compile(r"<calc>(.*?)</calc>", re.DOTALL)


def sanitize_ascii(text: str) -> str:
    """Convert Unicode/accented STEM text into strict printable 7-bit ASCII."""
    mapped = text.translate(_SYMBOL_MAP)
    normalized = unicodedata.normalize("NFKD", mapped)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    # Collapse any accidental multi-spaces inside lines while keeping newlines intact.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in ascii_text.splitlines()]
    return "\n".join(lines)


def is_strict_ascii(text: str) -> bool:
    """Return True if every char is '\n' or printable ASCII [0x20, 0x7E]."""
    return all(ch == "\n" or 0x20 <= ord(ch) <= 0x7E for ch in text)


class _MathParser:
    """Recursive-descent arithmetic parser matching nspire-llm/main.c."""

    def __init__(self, expr: str) -> None:
        self.expr = expr
        self.pos = 0
        self.n = len(expr)
        self.err = 0
        self.depth = 0

    def skip_ws(self) -> None:
        while self.pos < self.n and self.expr[self.pos] in " \t\n\r":
            self.pos += 1

    def parse_primary(self) -> float:
        self.skip_ws()
        if self.err:
            return 0.0

        if self.pos < self.n and self.expr[self.pos] == "(":
            self.depth += 1
            if self.depth > 32:
                self.err = 1
                return 0.0
            self.pos += 1
            val = self.parse_expr()
            self.skip_ws()
            if self.pos >= self.n or self.expr[self.pos] != ")":
                self.err = 1
                return 0.0
            self.pos += 1
            self.depth -= 1
            return val

        if self.pos >= self.n or (
            not self.expr[self.pos].isdigit() and self.expr[self.pos] != "."
        ):
            self.err = 1
            return 0.0

        # Match C strtod()-like float literal without allowing spaces or invalid forms.
        start = self.pos
        has_digit = False
        while self.pos < self.n and self.expr[self.pos].isdigit():
            has_digit = True
            self.pos += 1
        if self.pos < self.n and self.expr[self.pos] == ".":
            self.pos += 1
            while self.pos < self.n and self.expr[self.pos].isdigit():
                has_digit = True
                self.pos += 1
        if not has_digit:
            self.err = 1
            return 0.0

        # Note: C strtod supports e/E, though generated <calc> tags avoid scientific notation.
        if self.pos < self.n and self.expr[self.pos] in "eE":
            save = self.pos
            self.pos += 1
            if self.pos < self.n and self.expr[self.pos] in "+-":
                self.pos += 1
            exp_digits = 0
            while self.pos < self.n and self.expr[self.pos].isdigit():
                self.pos += 1
                exp_digits += 1
            if exp_digits == 0:
                self.pos = save

        try:
            return float(self.expr[start : self.pos])
        except ValueError:
            self.err = 1
            return 0.0

    def parse_power(self) -> float:
        base = self.parse_primary()
        self.skip_ws()
        if not self.err and self.pos < self.n and self.expr[self.pos] == "^":
            self.pos += 1
            exp_val = self.parse_unary()
            if not self.err:
                try:
                    base = math.pow(base, exp_val)
                except (ValueError, OverflowError):
                    self.err = 3
                    return 0.0
        return base

    def parse_unary(self) -> float:
        self.skip_ws()
        if self.err:
            return 0.0
        if self.pos < self.n and self.expr[self.pos] == "+":
            self.pos += 1
            return self.parse_unary()
        if self.pos < self.n and self.expr[self.pos] == "-":
            self.pos += 1
            return -self.parse_unary()
        return self.parse_power()

    def parse_term(self) -> float:
        left = self.parse_unary()
        while True:
            self.skip_ws()
            if self.err or self.pos >= self.n:
                return 0.0 if self.err else left
            op = self.expr[self.pos]
            if op not in ("*", "/"):
                break
            self.pos += 1
            right = self.parse_unary()
            if self.err:
                return 0.0
            if op == "*":
                left *= right
            else:
                if right == 0.0:
                    self.err = 2
                    return 0.0
                left /= right
        return left

    def parse_expr(self) -> float:
        left = self.parse_term()
        while True:
            self.skip_ws()
            if self.err or self.pos >= self.n:
                return 0.0 if self.err else left
            op = self.expr[self.pos]
            if op not in ("+", "-"):
                break
            self.pos += 1
            right = self.parse_term()
            if self.err:
                return 0.0
            if op == "+":
                left += right
            else:
                left -= right
        return left


def eval_math_expr(expr: str) -> Tuple[float, int]:
    """Evaluate `expr` using the exact grammar and error codes of main.c.

    Returns (value, err) where err is:
      0 = OK
      1 = syntax / empty / trailing chars
      2 = division by zero
      3 = non-finite / domain error
    """
    if expr is None or len(expr) >= CALC_MAX_EXPR:
        return 0.0, 1
    mp = _MathParser(expr)
    val = mp.parse_expr()
    mp.skip_ws()
    if not mp.err and mp.pos != mp.n:
        mp.err = 1
    if not mp.err and not math.isfinite(val):
        mp.err = 3
    return (0.0, mp.err) if mp.err else (val, 0)


def format_calc_result(val: float) -> str:
    """Format a float result identically to format_calc_result() in main.c."""
    if abs(val) < 1e-12:
        val = 0.0
    rounded = round(val)
    if abs(val - rounded) < 1e-9 and abs(rounded) < 1e15:
        return f"{rounded:.0f}"
    return f"{val:.6g}"


def validate_calc_tags(text: str) -> List[Tuple[str, str, int]]:
    """Find and evaluate all <calc>...</calc> blocks in `text`.

    Also flags unclosed/stray tags and disallowed characters inside <calc>.
    Returns list of (expr, formatted_result, err_code).
    """
    results: List[Tuple[str, str, int]] = []
    stripped = _CALC_SPAN_RE.sub("", text)
    if "<calc>" in stripped or "</calc>" in stripped:
        results.append(("UNCLOSED_TAG", "ERR", 1))

    for match in _CALC_SPAN_RE.finditer(text):
        expr = match.group(1)
        if (
            not expr.strip()
            or len(expr) > CALC_SAFE_MAX_LEN
            or any(ch not in CALC_ALLOWED_CHARS for ch in expr)
        ):
            results.append((expr, "ERR", 1))
            continue
        val, err = eval_math_expr(expr)
        if err != 0:
            results.append((expr, "ERR", err))
        else:
            results.append((expr, format_calc_result(val), 0))
    return results
