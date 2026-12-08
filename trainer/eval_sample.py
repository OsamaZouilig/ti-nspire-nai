#!/usr/bin/env python3
"""
Verify trained EN/FR STEM checkpoints using the exact prompt wrapper (`Q: ...\nA:`),
greedy decoding, stop conditions, and <calc> evaluation of nspire-llm/main.c.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Tuple

import torch

from math_eval import validate_calc_tags
from model import LlamaConfig, LlamaModel
from tokenizer_io import NspireTokenizer

TEST_SUITES: Dict[str, List[Tuple[str, Optional[str]]]] = {
    "fr": [
        ("une resistance 6 ohm est sous 12v donne intesite", "2"),
        ("salut", None),
        ("trouve le courant pour 12v et 6 ohm", "2"),
        ("calculer I avec U=12V et R=6 ohm", "2"),
        ("puissance pour I=2A et R=6 ohm", "24"),
        (
            "Une source de 12V alimente deux resistances de 470 ohm et 1000 ohm en serie. Calcule le courant.",
            "0.00816327",
        ),
    ],
    "en": [
        ("a 6 ohm resistor under 12v give current", "2"),
        ("hi", None),
        ("find current for 12v and 6 ohm", "2"),
        ("calculate I with V=12V and R=6 ohm", "2"),
        ("power for I=2A and R=6 ohm", "24"),
        (
            "A 12V source feeds a 470 ohm and 1000 ohm resistor in series. Find the current.",
            "0.00816327",
        ),
    ],
}


def format_stem_prompt(raw_input: str) -> str:
    s = raw_input.strip()
    if len(s) >= 2 and s[0] in ("Q", "q") and s[1] == ":":
        return f"Q:{s[2:]}\nA:"
    return f"Q: {s}\nA:"


def run_prompt(
    model: LlamaModel,
    tok: NspireTokenizer,
    device: torch.device,
    raw_input: str,
) -> Tuple[str, List[Tuple[str, str, int]]]:
    formatted = format_stem_prompt(raw_input)
    p_ids = tok.encode_exact(formatted, bos=True, add_dummy_prefix=True)
    idx = torch.tensor([p_ids], dtype=torch.long, device=device)
    out_ids = model.generate_greedy(
        idx, max_new_tokens=96, eos_token_ids=(1, tok.eos_id)
    )[0].tolist()
    gen_ids = out_ids[len(p_ids) :]
    raw_out = tok.decode(gen_ids, strip_bos_space=False)
    # Mirror main.c stop-sequence trim
    for marker in ("<|endoftext|>", "\n\n", "\nQ:"):
        pos = raw_out.find(marker)
        if pos != -1:
            raw_out = raw_out[:pos]
    calcs = validate_calc_tags(raw_out)
    return raw_out.strip(), calcs


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate STEM model prompts.")
    parser.add_argument("--lang", choices=["en", "fr"], required=True)
    parser.add_argument("--prompt", type=str, default=None, help="Single raw prompt to test")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--tokenizer", type=str, default=None)
    args = parser.parse_args()

    ckpt_path = args.ckpt or os.path.join("out", args.lang, "ckpt.pt")
    tok_path = args.tokenizer or os.path.join("out", args.lang, "tokenizer.bin.tns")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = LlamaConfig(**ckpt["config"])
    model = LlamaModel(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tok = NspireTokenizer(tok_path, vocab_size=cfg.vocab_size)

    if args.prompt is not None:
        out, calcs = run_prompt(model, tok, device, args.prompt)
        print(f"Input : {args.prompt}")
        print(f"Output: {out}")
        print(f"Calc  : {calcs}")
        return

    failures = 0
    print(f"=== Evaluating {args.lang.upper()} checkpoint (step={ckpt['step']}, val_loss={ckpt['val_loss']:.4f}) ===")
    for raw_q, expected_val in TEST_SUITES[args.lang]:
        out, calcs = run_prompt(model, tok, device, raw_q)
        ok = True
        if expected_val is None:
            if calcs or not out:
                ok = False
        else:
            if not calcs or any(err != 0 for _, _, err in calcs):
                ok = False
            elif calcs[-1][1] != expected_val:
                ok = False
        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"[{status}] Input : {raw_q}")
        print(f"       Output: {out}")
        print(f"       Calc  : {calcs} (expected final={expected_val})")

    if failures > 0:
        raise SystemExit(f"{failures} evaluation check(s) failed.")
    print(f"All {len(TEST_SUITES[args.lang])} {args.lang.upper()} checks PASSED!")


if __name__ == "__main__":
    main()
