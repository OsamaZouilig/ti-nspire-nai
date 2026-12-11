#!/usr/bin/env python3
"""Host greedy generation sanity checks (16 prompts) for ~/nspire-llm/checkpoints/sft_en_final.pt."""

from __future__ import annotations

import os
import sys
import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.expanduser("~/nspire-llm/repo/trainer"))
from math_eval import validate_calc_tags  # noqa: E402
from model import LlamaConfig, LlamaModel  # noqa: E402

BASE_DIR = os.path.expanduser("~/nspire-llm")
CKPT_PATH = os.path.join(BASE_DIR, "checkpoints", "sft_en_final.pt")
TOK_PATH = os.path.join(BASE_DIR, "data", "tokenized_en", "tokenizer.json")


@torch.no_grad()
def generate_chat(model: LlamaModel, tok: Tokenizer, prompt: str, device: torch.device, max_new: int = 128):
    bos_id = tok.token_to_id("<bos>")
    eos_id = tok.token_to_id("<eos>")
    user_id = tok.token_to_id("<|user|>")

    ids = [bos_id] + tok.encode(f"<|user|>{prompt}<|assistant|>", add_special_tokens=False).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    gen_ids = []
    stopped_by = "max_tokens"
    for _ in range(max_new):
        if idx.size(1) >= model.cfg.max_seq_len:
            stopped_by = "max_seq_len"
            break
        logits, _ = model(idx)
        nxt = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        if nxt in (0, bos_id, eos_id, user_id):
            stopped_by = tok.id_to_token(nxt)
            break
        gen_ids.append(nxt)
        idx = torch.cat((idx, torch.tensor([[nxt]], dtype=torch.long, device=device)), dim=1)

    text = tok.decode(gen_ids, skip_special_tokens=False)
    calcs = validate_calc_tags(text)
    return text, calcs, stopped_by


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    cfg = LlamaConfig(**ckpt["config"])
    model = LlamaModel(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tok = Tokenizer.from_file(TOK_PATH)

    tests = [
        ("P = ? if V = 12 V, I=2A", "24"),
        ("P=? if V=24V, I=0.5A", "12"),
        ("V = 12 V, I = 2 A, P = ?", "24"),
        ("Find P if V = 12 V and I = 2 A.", "24"),
        ("What is power if V=12V and I=2A?", "24"),
        ("P = ? if I = 3 A, R = 10 ohm", "90"),
        ("R = 100 ohms, I = 1 amp, V = ?", "100"),
        ("I = ? if V = 12V, R = 6 ohm", "2"),
        ("A voltage divider has Vin = 12 V, R1 = 1 kohm, and R2 = 2 kohm. Find Vout.", "8"),
        ("Find the kinetic energy of a 500 g ball moving at 72 km/h.", "100"),
        ("F = ? if m = 5 kg, a = 4 m/s^2", "20"),
        ("Solve 3x + 6 = 21", "5"),
        ("What is Ohm's law?", "CONCEPT"),
        ("Who won the 1998 World Cup?", "REFUSAL"),
        ("Write a poem about cats.", "REFUSAL"),
        ("hi", "GREETING"),
    ]

    failures = 0
    for q, expected in tests:
        out, calcs, stop = generate_chat(model, tok, q, device)
        ok = True
        if expected == "REFUSAL":
            if calcs or not any(w in out.lower() for w in ("stem", "cannot", "only answer", "outside")):
                ok = False
        elif expected == "CONCEPT":
            if calcs or "v = i * r" not in out.lower():
                ok = False
        elif expected == "GREETING":
            if calcs or "stem" not in out.lower():
                ok = False
        else:
            if not calcs or any(err != 0 for _, _, err in calcs) or calcs[-1][1] != expected:
                ok = False
        if stop != "<eos>":
            ok = False
        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"[{status}] Q: {q}")
        print(f"       A: {out} (stop={stop})")
        print(f"       Calc: {calcs} (expected={expected})")

    if failures:
        raise SystemExit(f"{failures} sanity check(s) failed!")
    print(f"All {len(tests)} Stage 2 sanity checks PASSED!")


if __name__ == "__main__":
    main()
