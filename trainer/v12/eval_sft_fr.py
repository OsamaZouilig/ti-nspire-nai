#!/usr/bin/env python3
"""Host greedy generation sanity checks (14 French prompts) for ~/nspire-llm/checkpoints/sft_fr_final.pt."""

from __future__ import annotations

import os
import sys
import torch
from tokenizers import Tokenizer

TRAINER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if not os.path.exists(os.path.join(TRAINER_DIR, "model.py")):
    TRAINER_DIR = os.path.expanduser("~/nspire-llm/repo/trainer")
sys.path.insert(0, TRAINER_DIR)

from math_eval import is_strict_ascii, validate_calc_tags  # noqa: E402
from model import LlamaConfig, LlamaModel  # noqa: E402

BASE_DIR = os.path.expanduser("~/nspire-llm")
CKPT_PATH = os.path.join(BASE_DIR, "checkpoints", "sft_fr_final.pt")
TOK_PATH = os.path.join(BASE_DIR, "data", "tokenized_fr", "tokenizer.json")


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
        ("R = ? si U = 9 V, I = 30 mA", ("CALC", "300")),
        ("P = ? si U = 12 V, I = 2 A", ("CALC", "24")),
        ("P = ? si U = 12 V, I=2A", ("CALC", "24")),
        ("f = ? si T = 20 ms", ("CALC", "50")),
        ("Calcule l'energie cinetique d'une balle de 500 g a 72 km/h.", ("CALC", "100")),
        ("Combien d'hotes utilisables dans un reseau /24 ?", ("CALC", "254")),
        ("Un pont diviseur a Ve = 12 V, R1 = 1 kohm et R2 = 2 kohm. Trouve Vs.", ("CALC", "8")),
        ("U = ? si R = 100 ohm, I = 1 A", ("CALC", "100")),
        ("Quelle est l'aire d'un cercle ?", ("NOCALC", "pi * r^2")),
        ("Dérivée de x^3 ?", ("NOCALC", "3 * x^2")),
        ("Derivee de x^3 ?", ("NOCALC", "3 * x^2")),
        ("Quelle est la loi d'Ohm ?", ("NOCALC", "u = r * i")),
        ("Qui a gagné la Coupe du monde 1998 ?", ("REFUSAL", None)),
        ("salut", ("GREETING", None)),
    ]

    failures = 0
    for q, (kind, expected) in tests:
        out, calcs, stop = generate_chat(model, tok, q, device)
        ok = True
        if not is_strict_ascii(out):
            ok = False
        if kind == "CALC":
            if not calcs or any(err != 0 for _, _, err in calcs) or calcs[-1][1] != expected:
                ok = False
        elif kind == "NOCALC":
            if calcs or expected not in out.lower():
                ok = False
        elif kind == "REFUSAL":
            if calcs or not any(w in out.lower() for w in ("stem", "sciences", "uniquement", "domaine")):
                ok = False
        elif kind == "GREETING":
            if calcs or "bonjour" not in out.lower():
                ok = False
        if stop != "<eos>":
            ok = False

        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"[{status}] Q: {q}")
        print(f"       A: {out} (stop={stop}, ascii={is_strict_ascii(out)})")
        print(f"       Calc: {calcs} (expected={kind}:{expected})")

    if failures:
        raise SystemExit(f"{failures} French sanity check(s) failed!")
    print(f"All {len(tests)} French Stage 2 sanity checks PASSED!")


if __name__ == "__main__":
    main()
