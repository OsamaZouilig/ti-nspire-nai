#!/usr/bin/env python3
"""
Stage 2 Rebalanced French STEM SFT for the 18.42M WSD-pretrained TI-Nspire CX II-T CAS model.

Trains from ~/nspire-llm/checkpoints/final_wsd_fr.pt with assistant-only loss
masking (<|user|> prompt tokens masked with -100) on 80,000 French STEM pairs:
  - ~50% numeric STEM calculations & SI base-unit conversions WITH <calc>...</calc>
    (Ohm's law, power, circuits, frequency/period f=1/T, mechanics, chemistry,
     IPv4 subnetting 2^(32-n)-2, algebra/numeric math)
  - ~50% direct formulas & symbolic math WITHOUT <calc>
    (geometry formulas like aire d'un cercle, symbolic derivatives/primitives,
     core physics/electronics laws, greetings, polite out-of-scope refusals)
All assistant replies are 100% strict printable 7-bit ASCII for libnspireio.
Saves ~/nspire-llm/checkpoints/sft_fr_final.pt.
"""

from __future__ import annotations

import math
import os
import random
import sys
import time
from dataclasses import asdict
from typing import Callable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

TRAINER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if not os.path.exists(os.path.join(TRAINER_DIR, "model.py")):
    TRAINER_DIR = os.path.expanduser("~/nspire-llm/repo/trainer")
sys.path.insert(0, TRAINER_DIR)

from math_eval import is_strict_ascii, sanitize_ascii, validate_calc_tags  # noqa: E402
from model import LlamaConfig, LlamaModel  # noqa: E402

BASE_DIR = os.path.expanduser("~/nspire-llm")
TOK_JSON = os.path.join(BASE_DIR, "data", "tokenized_fr", "tokenizer.json")
INIT_CKPT = os.path.join(BASE_DIR, "checkpoints", "final_wsd_fr.pt")
OUT_CKPT = os.path.join(BASE_DIR, "checkpoints", "sft_fr_final.pt")

NUM_EXAMPLES = 80_000
MAX_SEQ_LEN = 256
BATCH_SIZE = 64
TOTAL_STEPS = 3_000
WARMUP_STEPS = 150
PEAK_LR = 8.0e-5
MIN_LR = 8.0e-6
EVAL_INTERVAL = 250
VAL_BATCHES = 30

PI_STR = "3.14159"
E24 = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 22, 33, 47, 68, 100, 120, 150, 220, 330, 470, 680, 1000, 2200, 4700]

SUBSTANCES_FR = [
    ("eau (H2O)", "18.015"),
    ("dioxyde de carbone (CO2)", "44.01"),
    ("chlorure de sodium (NaCl)", "58.44"),
    ("acide sulfurique (H2SO4)", "98.08"),
    ("glucose (C6H12O6)", "180.16"),
    ("dioxygene (O2)", "32.00"),
    ("ammoniac (NH3)", "17.03"),
    ("carbonate de calcium (CaCO3)", "100.09"),
]

# ---------------------------------------------------------------------------
# Helpers for phrasing diversity & optional accented user input (0-acc reply)
# ---------------------------------------------------------------------------

def _fmt(x: float) -> str:
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer()):
        return str(int(x))
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _pick(rng: random.Random, seq: Sequence[str]) -> str:
    return seq[rng.randrange(len(seq))]


def _maybe_deaccent_q(rng: random.Random, q: str) -> str:
    """Keep ~70% TI-Nspire ASCII keypad style and ~30% accented French user prompts."""
    if rng.random() < 0.70:
        return sanitize_ascii(q)
    return q


def _kv(rng: random.Random, sym: str, val: str, unit: str = "") -> str:
    eq = _pick(rng, [" = ", "="])
    if unit:
        gap = _pick(rng, [" ", ""])
        return f"{sym}{eq}{val}{gap}{unit}"
    return f"{sym}{eq}{val}"


def _qmark(rng: random.Random, sym: str) -> str:
    return _pick(rng, [f"{sym} = ?", f"{sym}=?"])


def _sep(rng: random.Random) -> str:
    return _pick(rng, [", ", " et ", "; ", " "])


def _join_given(rng: random.Random, items: Sequence[str]) -> str:
    if len(items) == 2:
        return f"{items[0]}{_sep(rng)}{items[1]}"
    s1 = _pick(rng, [", ", "; "])
    s2 = _pick(rng, [", ", " et ", "; "])
    return f"{items[0]}{s1}{items[1]}{s2}{items[2]}"


def _compact_pair(rng: random.Random, target: str, a: str, b: str) -> str:
    c_if = _pick(rng, ["si", "quand", "pour", "avec"])
    qm = _qmark(rng, target)
    given = _join_given(rng, [a, b] if rng.random() < 0.5 else [b, a])
    return _pick(rng, [
        f"{qm} {c_if} {given}",
        f"{given}, {qm}",
        f"{given} -> {qm}",
        f"Trouve {target} {c_if} {given}.",
        f"Calcule {target} {c_if} {given}.",
        f"Quelle est {target} {c_if} {given} ?",
    ])


def _num_r(rng: random.Random, max_v: int = 2200) -> str:
    p = rng.random()
    if p < 0.35:
        return str(rng.choice([v for v in E24 if v <= max_v]))
    if p < 0.60:
        return str(rng.randint(1, 9))
    if p < 0.85:
        return str(rng.randint(10, 250))
    return str(rng.randint(250, max_v))


def _num_u(rng: random.Random) -> str:
    p = rng.random()
    if p < 0.45:
        return _fmt(rng.choice([1.5, 3.3, 5, 6, 9, 10, 12, 15, 18, 24, 36, 48, 100, 120]))
    if p < 0.75:
        return str(rng.randint(1, 30))
    return _fmt(round(rng.uniform(1.0, 24.0), 1))


def _num_i(rng: random.Random) -> str:
    p = rng.random()
    if p < 0.50:
        return _fmt(rng.choice([0.1, 0.2, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 8, 10]))
    if p < 0.80:
        return str(rng.randint(1, 12))
    return _fmt(round(rng.uniform(0.2, 6.0), 1))


def _num_p(rng: random.Random) -> str:
    return _fmt(rng.choice([5, 10, 12, 15, 20, 24, 30, 36, 48, 50, 60, 75, 100, 120, 150, 200, 500]))


# ---------------------------------------------------------------------------
# PART 1: ~50% Numeric STEM Generators WITH <calc>...</calc>
# ---------------------------------------------------------------------------

def gen_ohms_law_fr(rng: random.Random) -> Tuple[str, str]:
    mode = rng.choice(["U", "I", "R"])
    u_sym = rng.choice(["U", "V"])
    u_r = rng.choice(["ohm", "ohms"])
    if mode == "U":
        r = _num_r(rng, 1000)
        sub = rng.random()
        if sub < 0.22:
            ima = str(rng.choice([5, 10, 20, 25, 30, 50, 100, 150, 250, 500]))
            q = _pick(rng, [
                _compact_pair(rng, u_sym, _kv(rng, "R", r, u_r), _kv(rng, "I", ima, "mA")),
                f"Un courant de {ima} mA traverse une résistance de {r} ohm. Calcule la tension.",
                f"Trouve la tension {u_sym} pour R = {r} ohm et I = {ima} mA.",
            ])
            a = f"Convertis {ima} mA = {ima} / 1000 A. Par la loi d'Ohm, U = R * I = <calc>{r} * ({ima} / 1000)</calc> V."
        elif sub < 0.38:
            rk = _fmt(rng.choice([1, 1.5, 2.2, 3.3, 4.7, 10]))
            ia = _num_i(rng)
            q = _pick(rng, [
                _compact_pair(rng, u_sym, _kv(rng, "R", rk, "kohm"), _kv(rng, "I", ia, "A")),
                f"Calcule la tension aux bornes de {rk} kohm parcourus par {ia} A.",
            ])
            a = f"Convertis {rk} kohm = {rk} * 1000 ohm. Par la loi d'Ohm, U = R * I = <calc>({rk} * 1000) * {ia}</calc> V."
        else:
            ia = _num_i(rng)
            q = _pick(rng, [
                _compact_pair(rng, u_sym, _kv(rng, "R", r, u_r), _kv(rng, "I", ia, "A")),
                f"Un courant de {ia} A traverse une résistance de {r} ohm. Calcule la tension.",
            ])
            a = f"Par la loi d'Ohm, U = R * I = <calc>{r} * {ia}</calc> V."
        return q, a

    if mode == "I":
        v = _num_u(rng)
        if rng.random() < 0.25:
            rk = _fmt(rng.choice([1, 1.5, 2.2, 3.3, 4.7, 6.8, 10]))
            q = _pick(rng, [
                _compact_pair(rng, "I", _kv(rng, u_sym, v, "V"), _kv(rng, "R", rk, "kohm")),
                f"Une source de {v} V alimente {rk} kohm. Calcule le courant I.",
            ])
            a = f"Convertis {rk} kohm = {rk} * 1000 ohm. Par la loi d'Ohm, I = U / R = <calc>{v} / ({rk} * 1000)</calc> A."
        else:
            r = _num_r(rng, 1000)
            q = _pick(rng, [
                _compact_pair(rng, "I", _kv(rng, u_sym, v, "V"), _kv(rng, "R", r, u_r)),
                f"Une résistance de {r} ohm est sous {v} V. Trouve l'intensité I.",
                f"Calculer I pour {v} V et {r} ohm.",
            ])
            a = f"Par la loi d'Ohm, I = U / R = <calc>{v} / {r}</calc> A."
        return q, a

    v = _num_u(rng)
    if rng.random() < 0.40:
        ima = str(rng.choice([5, 10, 15, 20, 25, 30, 50, 100, 150, 200, 250, 500]))
        q = _pick(rng, [
            _compact_pair(rng, "R", _kv(rng, u_sym, v, "V"), _kv(rng, "I", ima, "mA")),
            f"Une charge consomme {ima} mA sous {v} V. Trouve sa résistance R.",
            f"Calcule R pour une tension de {v} V et un courant de {ima} mA.",
        ])
        a = f"Convertis {ima} mA = {ima} / 1000 A. Par la loi d'Ohm, R = U / I = <calc>{v} / ({ima} / 1000)</calc> ohm."
    else:
        ia = _num_i(rng)
        q = _pick(rng, [
            _compact_pair(rng, "R", _kv(rng, u_sym, v, "V"), _kv(rng, "I", ia, "A")),
            f"Un dipôle absorbe {ia} A sous {v} V. Trouve sa résistance.",
        ])
        a = f"Par la loi d'Ohm, R = U / I = <calc>{v} / {ia}</calc> ohm."
    return q, a


def gen_power_fr(rng: random.Random) -> Tuple[str, str]:
    sub = rng.choices(["ui", "ui_ma", "i2r", "u2r", "inv_i", "inv_u"], weights=[38, 12, 18, 18, 7, 7])[0]
    u_sym = rng.choice(["U", "V"])
    u_r = rng.choice(["ohm", "ohms"])

    if sub == "ui":
        v, ia = _num_u(rng), _num_i(rng)
        q = _pick(rng, [
            _compact_pair(rng, "P", _kv(rng, u_sym, v, "V"), _kv(rng, "I", ia, "A")),
            f"Quelle est la puissance si {u_sym}={v}V et I={ia}A ?",
            f"Calcule la puissance électrique pour {u_sym} = {v} V et I = {ia} A.",
            f"Un circuit fonctionne sous {v} V avec un courant de {ia} A. Trouve la puissance P.",
        ])
        a = f"Puissance P = U * I = <calc>{v} * {ia}</calc> W."
    elif sub == "ui_ma":
        v = _num_u(rng)
        ima = str(rng.choice([10, 20, 30, 50, 100, 200, 250, 500]))
        q = _pick(rng, [
            _compact_pair(rng, "P", _kv(rng, u_sym, v, "V"), _kv(rng, "I", ima, "mA")),
            f"Un appareil consomme {ima} mA sous {v} V. Calcule la puissance en watts.",
        ])
        a = f"Convertis {ima} mA = {ima} / 1000 A. Puissance P = U * I = <calc>{v} * ({ima} / 1000)</calc> W."
    elif sub == "i2r":
        ia, r = _num_i(rng), _num_r(rng, 500)
        q = _pick(rng, [
            _compact_pair(rng, "P", _kv(rng, "I", ia, "A"), _kv(rng, "R", r, u_r)),
            f"Trouve la puissance dissipée dans une résistance de {r} ohm parcourue par {ia} A.",
        ])
        a = f"Puissance P = I^2 * R = <calc>{ia}^2 * {r}</calc> W."
    elif sub == "u2r":
        v, r = _num_u(rng), _num_r(rng, 500)
        q = _pick(rng, [
            _compact_pair(rng, "P", _kv(rng, u_sym, v, "V"), _kv(rng, "R", r, u_r)),
            f"Une résistance de {r} ohm est branchée sous {v} V. Calcule la puissance dissipée.",
        ])
        a = f"Puissance P = U^2 / R = <calc>{v}^2 / {r}</calc> W."
    elif sub == "inv_i":
        p, v = _num_p(rng), _num_u(rng)
        q = _pick(rng, [
            _compact_pair(rng, "I", _kv(rng, "P", p, "W"), _kv(rng, u_sym, v, "V")),
            f"Un appareil de {p} W fonctionne sous {v} V. Trouve le courant I.",
        ])
        a = f"Comme P = U * I, courant I = P / U = <calc>{p} / {v}</calc> A."
    else:
        p, ia = _num_p(rng), _num_i(rng)
        q = _pick(rng, [
            _compact_pair(rng, u_sym, _kv(rng, "P", p, "W"), _kv(rng, "I", ia, "A")),
            f"Un circuit dissipe {p} W sous {ia} A. Calcule la tension.",
        ])
        a = f"Comme P = U * I, tension U = P / I = <calc>{p} / {ia}</calc> V."
    return q, a


def gen_circuits_freq_fr(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choices(
        ["series", "parallel", "divider", "kvl", "kcl", "rc_rl", "ac", "freq_period"],
        weights=[12, 12, 18, 8, 8, 12, 10, 20],
    )[0]
    if kind == "series":
        v = _num_u(rng)
        r1, r2 = _num_r(rng, 1500), _num_r(rng, 1500)
        q = _pick(rng, [
            f"Une source de {v} V alimente {r1} ohm et {r2} ohm en série. Calcule R totale et le courant.",
            f"Circuit série : {_kv(rng, 'U', v, 'V')}, {_kv(rng, 'R1', r1, 'ohm')}, {_kv(rng, 'R2', r2, 'ohm')}. Trouve I.",
            f"I = ? pour {v} V aux bornes de {r1} ohm et {r2} ohm en série",
        ])
        a = f"Resistance serie R = <calc>{r1} + {r2}</calc> ohm. Courant I = U / R = <calc>{v} / ({r1} + {r2})</calc> A."
    elif kind == "parallel":
        r1, r2 = _num_r(rng, 1000), _num_r(rng, 1000)
        q = _pick(rng, [
            f"Deux résistances de {r1} ohm et {r2} ohm sont en parallèle. Trouve la résistance équivalente.",
            f"Req = ? si {_kv(rng, 'R1', r1, 'ohm')}, {_kv(rng, 'R2', r2, 'ohm')} en parallèle",
        ])
        a = f"En parallele, Req = (R1 * R2) / (R1 + R2) = <calc>({r1} * {r2}) / ({r1} + {r2})</calc> ohm."
    elif kind == "divider":
        vin = _num_u(rng)
        ve_sym = rng.choice(["Ve", "Vin"])
        vs_sym = rng.choice(["Vs", "Vout"])
        if rng.random() < 0.55:
            r1k = _fmt(rng.choice([1, 1.5, 2, 2.2, 3.3, 4.7, 10]))
            r2k = _fmt(rng.choice([1, 1.5, 2, 2.2, 3.3, 4.7, 10]))
            q = _pick(rng, [
                f"Un pont diviseur a {ve_sym} = {vin} V, R1 = {r1k} kohm et R2 = {r2k} kohm. Trouve {vs_sym}.",
                f"Pont diviseur : {_kv(rng, ve_sym, vin, 'V')}, {_kv(rng, 'R1', r1k, 'kohm')}, {_kv(rng, 'R2', r2k, 'kohm')}, {vs_sym} = ?",
            ])
            a = (
                f"Convertis en ohms : R1 = {r1k} * 1000, R2 = {r2k} * 1000. "
                f"Tension de sortie {vs_sym} = {ve_sym} * R2 / (R1 + R2) = <calc>{vin} * ({r2k} * 1000) / ({r1k} * 1000 + {r2k} * 1000)</calc> V."
            )
        else:
            r1, r2 = _num_r(rng, 2200), _num_r(rng, 2200)
            q = _pick(rng, [
                f"Un pont diviseur a {ve_sym} = {vin} V, R1 = {r1} ohm et R2 = {r2} ohm. Calcule {vs_sym}.",
                f"{vs_sym} = ? pour pont {_kv(rng, ve_sym, vin, 'V')}, {_kv(rng, 'R1', r1, 'ohm')}, {_kv(rng, 'R2', r2, 'ohm')}",
            ])
            a = f"{vs_sym} = {ve_sym} * R2 / (R1 + R2) = <calc>{vin} * {r2} / ({r1} + {r2})</calc> V."
    elif kind == "kvl":
        vs = rng.randint(10, 30)
        v1 = rng.randint(2, vs - 2)
        q = f"Dans une maille fermée, une source de {vs} V alimente deux résistances ; U1 = {v1} V. Par la loi des mailles, trouve U2."
        a = f"Par la loi des mailles, Us - U1 - U2 = 0, donc U2 = <calc>{vs} - {v1}</calc> V."
    elif kind == "kcl":
        i1 = _fmt(round(rng.uniform(0.5, 5.0), 1))
        i2 = _fmt(round(rng.uniform(0.5, 5.0), 1))
        q = f"Deux courants de {i1} A et {i2} A entrent dans un noeud et un fil en sort. Par la loi des noeuds, trouve le courant sortant."
        a = f"Par la loi des noeuds, I_sortant = <calc>{i1} + {i2}</calc> A."
    elif kind == "rc_rl":
        if rng.random() < 0.6:
            rk = _fmt(rng.choice([1, 2.2, 4.7, 10, 22, 47]))
            cuf = _fmt(rng.choice([1, 2.2, 4.7, 10, 47, 100]))
            q = _pick(rng, [
                f"Un circuit RC a R = {rk} kohm et C = {cuf} uF. Calcule la constante de temps tau en secondes.",
                _compact_pair(rng, "tau", _kv(rng, "R", rk, "kohm"), _kv(rng, "C", cuf, "uF")),
            ])
            a = f"En unites de base, R = {rk} * 1000 ohm et C = {cuf} / 1000000 F. tau = R * C = <calc>{rk} * 1000 * {cuf} / 1000000</calc> s."
        else:
            lmh = _fmt(rng.choice([1, 2.2, 4.7, 10, 22, 47, 100]))
            r = _num_r(rng, 470)
            q = _pick(rng, [
                f"Un circuit RL a L = {lmh} mH et R = {r} ohm. Trouve tau en secondes.",
                _compact_pair(rng, "tau", _kv(rng, "L", lmh, "mH"), _kv(rng, "R", r, "ohm")),
            ])
            a = f"Convertis L = {lmh} / 1000 H. Constante de temps tau = L / R = <calc>({lmh} / 1000) / {r}</calc> s."
    elif kind == "ac":
        f = rng.choice([50, 60, 100, 500, 1000, 5000])
        if rng.random() < 0.5:
            cuf = _fmt(rng.choice([1, 2.2, 4.7, 10, 47, 100]))
            q = _pick(rng, [
                f"Calcule la réactance capacitive Xc d'un condensateur de {cuf} uF à {f} Hz.",
                _compact_pair(rng, "Xc", _kv(rng, "C", cuf, "uF"), _kv(rng, "f", f, "Hz")),
            ])
            a = f"Xc = 1 / (2 * pi * f * C) = <calc>1000000 / (2 * {PI_STR} * {f} * {cuf})</calc> ohm."
        else:
            lmh = _fmt(rng.choice([1, 2.2, 4.7, 10, 22, 47, 100]))
            q = _pick(rng, [
                f"Calcule la réactance inductive XL d'une bobine de {lmh} mH à {f} Hz.",
                _compact_pair(rng, "XL", _kv(rng, "L", lmh, "mH"), _kv(rng, "f", f, "Hz")),
            ])
            a = f"XL = 2 * pi * f * L = <calc>2 * {PI_STR} * {f} * ({lmh} / 1000)</calc> ohm."
    else:
        sub_fp = rng.choice(["f_ms", "f_us", "f_s", "t_hz", "t_khz"])
        if sub_fp == "f_ms":
            tms = _fmt(rng.choice([1, 2, 4, 5, 10, 16, 20, 25, 40, 50, 100, 200, 500]))
            q = _pick(rng, [
                f"f = ? si {_kv(rng, 'T', tms, 'ms')}",
                f"Calcule la fréquence si T = {tms} ms.",
                f"Une période vaut T = {tms} ms. Trouve la fréquence f en Hz.",
                f"T = {tms} ms, quelle est la fréquence f ?",
            ])
            a = f"Convertis T = {tms} / 1000 s. Frequence f = 1 / T = <calc>1 / ({tms} / 1000)</calc> Hz."
        elif sub_fp == "f_us":
            tus = _fmt(rng.choice([10, 20, 25, 40, 50, 100, 200, 250, 500]))
            q = _pick(rng, [
                f"f = ? si {_kv(rng, 'T', tus, 'us')}",
                f"Calcule la fréquence pour une période T = {tus} us.",
            ])
            a = f"Convertis T = {tus} / 1000000 s. Frequence f = 1 / T = <calc>1 / ({tus} / 1000000)</calc> Hz."
        elif sub_fp == "f_s":
            ts = _fmt(rng.choice([0.01, 0.02, 0.04, 0.05, 0.1, 0.2, 0.25, 0.5, 2, 4]))
            q = _pick(rng, [f"f = ? si {_kv(rng, 'T', ts, 's')}", f"Quelle est la fréquence pour T = {ts} s ?"])
            a = f"Frequence f = 1 / T = <calc>1 / {ts}</calc> Hz."
        elif sub_fp == "t_hz":
            f = rng.choice([10, 20, 25, 50, 60, 100, 200, 400, 500, 1000])
            q = _pick(rng, [f"T = ? si {_kv(rng, 'f', f, 'Hz')}", f"Calcule la période T pour f = {f} Hz."])
            a = f"Periode T = 1 / f = <calc>1 / {f}</calc> s."
        else:
            fkhz = _fmt(rng.choice([1, 2, 5, 10, 20, 25, 40, 50, 100]))
            q = _pick(rng, [f"T = ? si {_kv(rng, 'f', fkhz, 'kHz')}", f"Calcule la période T en secondes pour f = {fkhz} kHz."])
            a = f"Convertis f = {fkhz} * 1000 Hz. Periode T = 1 / f = <calc>1 / ({fkhz} * 1000)</calc> s."
    return q, a


def gen_mechanics_fr(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["ke_si", "ke_conv", "pe", "fma", "work", "kinematics", "momentum"])
    if kind == "ke_si":
        m = _fmt(rng.choice([0.5, 1, 2, 3, 4, 5, 10, 12, 20, 50]))
        v = _fmt(rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15, 20]))
        q = _pick(rng, [
            _compact_pair(rng, "Ec", _kv(rng, "m", m, "kg"), _kv(rng, "v", v, "m/s")),
            f"Calcule l'énergie cinétique d'un objet de {m} kg à {v} m/s.",
        ])
        a = f"Energie cinetique Ec = 0.5 * m * v^2 = <calc>0.5 * {m} * {v}^2</calc> J."
    elif kind == "ke_conv":
        mg = rng.choice([100, 200, 250, 400, 500, 750, 800, 1200, 1500])
        vkmh = rng.choice([18, 36, 54, 72, 90, 108, 126, 144])
        q = _pick(rng, [
            f"Calcule l'énergie cinétique d'une balle de {mg} g à {vkmh} km/h.",
            f"Trouve l'énergie cinétique en joules d'une masse de {mg} g se déplaçant à {vkmh} km/h.",
            _compact_pair(rng, "Ec", _kv(rng, "m", mg, "g"), _kv(rng, "v", vkmh, "km/h")),
        ])
        a = (
            f"Convertis m = {mg} / 1000 kg et v = {vkmh} / 3.6 m/s. "
            f"Ec = 0.5 * m * v^2 = <calc>0.5 * ({mg} / 1000) * ({vkmh} / 3.6)^2</calc> J."
        )
    elif kind == "pe":
        m = str(rng.randint(1, 50))
        if rng.random() < 0.4:
            hcm = rng.choice([50, 100, 150, 200, 250, 500])
            q = f"Trouve l'énergie potentielle d'une masse de {m} kg élevée de {hcm} cm."
            a = f"Convertis h = {hcm} / 100 m. Ep = m * g * h = <calc>{m} * 9.81 * ({hcm} / 100)</calc> J."
        else:
            h = str(rng.randint(1, 40))
            q = _pick(rng, [
                f"Calcule l'énergie potentielle de pesanteur d'un objet de {m} kg à {h} m de hauteur.",
                _compact_pair(rng, "Ep", _kv(rng, "m", m, "kg"), _kv(rng, "h", h, "m")),
            ])
            a = f"Ep = m * g * h = <calc>{m} * 9.81 * {h}</calc> J."
    elif kind == "fma":
        m = _fmt(rng.choice([0.5, 2, 5, 10, 12, 25, rng.randint(2, 40)]))
        acc = _fmt(rng.choice([1.5, 2, 3, 4, 5, 9.81]))
        q = _pick(rng, [
            _compact_pair(rng, "F", _kv(rng, "m", m, "kg"), _kv(rng, "a", acc, "m/s^2")),
            f"Un bloc de {m} kg accélère à {acc} m/s^2. Calcule la force nette F.",
        ])
        a = f"Selon la deuxieme loi de Newton, F = m * a = <calc>{m} * {acc}</calc> N."
    elif kind == "work":
        f_val = str(rng.randint(5, 200))
        d = str(rng.randint(2, 50))
        q = _pick(rng, [
            _compact_pair(rng, "W", _kv(rng, "F", f_val, "N"), _kv(rng, "d", d, "m")),
            f"Une force constante de {f_val} N déplace un objet de {d} m. Calcule le travail W.",
        ])
        a = f"Travail W = F * d = <calc>{f_val} * {d}</calc> J."
    elif kind == "momentum":
        m = _fmt(rng.choice([1, 2, 4, 5, 8, 10, 20]))
        v = _fmt(rng.choice([2, 3, 5, 8, 10, 15, 25]))
        q = _pick(rng, [
            _compact_pair(rng, "p", _kv(rng, "m", m, "kg"), _kv(rng, "v", v, "m/s")),
            f"Calcule la quantité de mouvement d'un chariot de {m} kg à {v} m/s.",
        ])
        a = f"Quantite de mouvement p = m * v = <calc>{m} * {v}</calc> kg*m/s."
    else:
        v0 = rng.randint(0, 20)
        acc = _fmt(rng.choice([1, 2, 2.5, 3, 4, 5, 9.81]))
        t = rng.randint(2, 12)
        q = _pick(rng, [
            f"Un mobile part à {v0} m/s avec une accélération de {acc} m/s^2 pendant {t} s. Trouve la distance parcourue.",
            f"d = ? si {_join_given(rng, [_kv(rng, 'v0', str(v0), 'm/s'), _kv(rng, 'a', acc, 'm/s^2'), _kv(rng, 't', str(t), 's')])}",
        ])
        a = f"Distance d = v0*t + 0.5*a*t^2 = <calc>{v0} * {t} + 0.5 * {acc} * {t}^2</calc> m."
    return q, a


def gen_chem_thermo_fr(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["ideal_gas", "heat", "carnot", "temp", "moles", "mass", "molarity", "dilution"])
    name, mm = rng.choice(SUBSTANCES_FR)
    if kind == "ideal_gas":
        n = _fmt(rng.choice([0.5, 1, 2, 3, 4, 5]))
        tc = rng.choice([0, 20, 25, 27, 50, 100])
        vl = rng.choice([2, 5, 10, 20, 25, 50])
        q = f"Calcule la pression en Pa de {n} mol de gaz parfait dans {vl} L à {tc} C."
        a = (
            f"Convertis V = {vl} / 1000 m^3 et T = {tc} + 273.15 K. "
            f"P = n * R * T / V = <calc>{n} * 8.314 * ({tc} + 273.15) / ({vl} / 1000)</calc> Pa."
        )
    elif kind == "heat":
        mg = rng.choice([100, 200, 250, 500, 1000, 2000])
        t1 = rng.randint(10, 30)
        t2 = t1 + rng.randint(10, 70)
        q = f"Quelle chaleur faut-il pour chauffer {mg} g d'eau (c = 4184 J/kg*K) de {t1} C à {t2} C ?"
        a = f"Convertis m = {mg} / 1000 kg. Q = m * c * (T2 - T1) = <calc>({mg} / 1000) * 4184 * ({t2} - {t1})</calc> J."
    elif kind == "carnot":
        tc = rng.choice([250, 280, 300, 320, 350])
        th = tc + rng.choice([150, 200, 300, 450, 600])
        q = f"Un moteur de Carnot fonctionne entre {tc} K et {th} K. Calcule son rendement maximal."
        a = f"Rendement de Carnot eta = 1 - Tc / Th = <calc>1 - {tc} / {th}</calc>."
    elif kind == "temp":
        tc = rng.randint(-40, 200)
        if rng.random() < 0.5:
            q = _pick(rng, [f"Convertis {tc} C en kelvin.", f"T = {tc} C en K"])
            a = f"T(K) = T(C) + 273.15 = <calc>{tc} + 273.15</calc> K."
        else:
            q = _pick(rng, [f"Convertis {tc} C en Fahrenheit.", f"T = {tc} C en F"])
            a = f"T(F) = 1.8 * T(C) + 32 = <calc>1.8 * {tc} + 32</calc> F."
    elif kind == "moles":
        g = _fmt(rng.choice([2, 5, 10, 18, 25, 44, 50, 100]))
        q = f"Calcule le nombre de moles dans {g} g de {name} (M = {mm} g/mol)."
        a = f"Quantite de matiere n = m / M = <calc>{g} / {mm}</calc> mol."
    elif kind == "mass":
        n = _fmt(rng.choice([0.1, 0.25, 0.5, 1.5, 2, 3]))
        q = f"Trouve la masse en grammes de {n} mol de {name} (M = {mm} g/mol)."
        a = f"Masse m = n * M = <calc>{n} * {mm}</calc> g."
    elif kind == "molarity":
        n = _fmt(rng.choice([0.05, 0.1, 0.2, 0.25, 0.5, 1.2, 2]))
        vml = rng.choice([50, 100, 200, 250, 500, 750, 1000])
        q = f"Calcule la concentration molaire de {n} mol de soluté dans {vml} mL de solution."
        a = f"Convertis V = {vml} / 1000 L. Concentration C = n / V = <calc>{n} / ({vml} / 1000)</calc> mol/L."
    else:
        c1 = _fmt(rng.choice([0.5, 1, 2, 4, 6, 10]))
        v1 = rng.choice([10, 20, 25, 50, 100])
        v2 = v1 + rng.choice([100, 150, 200, 400, 450])
        q = f"On dilue {v1} mL d'une solution à {c1} mol/L jusqu'à {v2} mL. Trouve la concentration finale."
        a = f"Par C1 * V1 = C2 * V2, C2 = <calc>{c1} * {v1} / {v2}</calc> mol/L."
    return q, a


def gen_subnet_calc_fr(rng: random.Random) -> Tuple[str, str]:
    cidr = rng.choice([8, 12, 16, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30])
    if rng.random() < 0.7:
        q = _pick(rng, [
            f"Combien d'hôtes utilisables dans un réseau /{cidr} ?",
            f"Nombre d'hôtes utilisables pour un masque /{cidr} ?",
            f"Combien d'adresses IP d'hôte utilisables en IPv4 /{cidr} ?",
            f"Trouve le nombre d'hôtes pour un sous-réseau /{cidr}.",
        ])
        a = (
            f"Un masque /{cidr} laisse 32 - {cidr} = <calc>32 - {cidr}</calc> bits d'hote, "
            f"soit <calc>2^(32 - {cidr}) - 2</calc> hotes utilisables."
        )
    else:
        q = _pick(rng, [
            f"Combien d'adresses totales dans un réseau IPv4 /{cidr} ?",
            f"Taille totale d'un sous-réseau /{cidr} en nombre d'adresses ?",
        ])
        a = f"Un reseau /{cidr} possede 2^(32 - {cidr}) = <calc>2^(32 - {cidr})</calc> adresses IP au total."
    return q, a


def gen_math_num_fr(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["linear", "quad", "deriv_pt", "integral", "si", "circle_num"])
    if kind == "linear":
        a_c = rng.randint(2, 12)
        b_c = rng.randint(1, 25)
        c_v = rng.randint(-20, 60)
        if rng.random() < 0.5:
            q = _pick(rng, [f"Résous pour x : {a_c}x + {b_c} = {c_v}.", f"Résous {a_c}x + {b_c} = {c_v}"])
            a = f"Isole {a_c}x = <calc>{c_v} - {b_c}</calc>. Donc x = <calc>({c_v} - {b_c}) / {a_c}</calc>."
        else:
            q = _pick(rng, [f"Résous pour x : {a_c}x - {b_c} = {c_v}.", f"Résous {a_c}x - {b_c} = {c_v}"])
            a = f"Isole {a_c}x = <calc>{c_v} + {b_c}</calc>. Donc x = <calc>({c_v} + {b_c}) / {a_c}</calc>."
    elif kind == "quad":
        r1, r2 = rng.randint(-6, 6), rng.randint(-6, 6)
        b_c = -(r1 + r2)
        c_c = r1 * r2
        b_s = f"+ {b_c}x" if b_c >= 0 else f"- {abs(b_c)}x"
        c_s = f"+ {c_c}" if c_c >= 0 else f"- {abs(c_c)}"
        b_ex = f"({b_c})" if b_c < 0 else str(b_c)
        c_ex = f"({c_c})" if c_c < 0 else str(c_c)
        disc = f"{b_ex}^2 - 4 * 1 * {c_ex}"
        q = f"Trouve les racines réelles de x^2 {b_s} {c_s} = 0."
        if r1 == r2:
            a = f"Discriminant D = <calc>{disc}</calc>. Racine double x = <calc>{-b_c} / 2</calc>."
        else:
            a = (
                f"D = <calc>{disc}</calc>. "
                f"Racines : x1 = <calc>({-b_c} + ({disc})^0.5) / 2</calc>, "
                f"x2 = <calc>({-b_c} - ({disc})^0.5) / 2</calc>."
            )
    elif kind == "deriv_pt":
        a_c = rng.randint(1, 6)
        n_p = rng.randint(2, 4)
        b_c = rng.randint(1, 10)
        x0 = rng.randint(1, 5)
        q = f"Soit f(x) = {a_c}x^{n_p} + {b_c}x. Calcule f'({x0})."
        a = f"Par derivation, f'(x) = {a_c * n_p}x^{n_p - 1} + {b_c}. En x = {x0}, f'({x0}) = <calc>{a_c} * {n_p} * {x0}^{n_p - 1} + {b_c}</calc>."
    elif kind == "integral":
        a_c = rng.choice([2, 3, 4, 6])
        b_val = rng.randint(1, 4)
        q = f"Calcule l'intégrale définie de {a_c}x de x = 0 à x = {b_val}."
        a = f"Une primitive de {a_c}x est 0.5 * {a_c} * x^2. De 0 a {b_val}, la valeur est <calc>0.5 * {a_c} * {b_val}^2</calc>."
    elif kind == "circle_num":
        r = rng.randint(2, 20)
        q = _pick(rng, [
            f"Calcule l'aire d'un cercle de rayon {r} cm.",
            f"Trouve l'aire d'un disque de rayon r = {r}.",
        ])
        a = f"Aire A = pi * r^2 = <calc>{PI_STR} * {r}^2</calc>."
    else:
        conv = rng.choice([
            ("mA", "A", "/ 1000", str(rng.randint(10, 2000))),
            ("kohm", "ohm", "* 1000", _fmt(rng.choice([1, 2.2, 4.7, 10, 47]))),
            ("ms", "s", "/ 1000", str(rng.choice([5, 10, 20, 50, 100, 250]))),
            ("km/h", "m/s", "/ 3.6", str(rng.choice([18, 36, 54, 72, 90, 108]))),
        ])
        su, du, op, val = conv
        q = f"Convertis {val} {su} en {du}."
        a = f"{val} {su} = <calc>{val} {op}</calc> {du}."
    return q, a


# ---------------------------------------------------------------------------
# PART 2: ~50% Direct Formulas, Geometry, Symbolic Calculus, Concepts & Refusals (NO <calc>)
# ---------------------------------------------------------------------------

GEOM_FORMULAS_FR: List[Tuple[List[str], str]] = [
    (
        [
            "Quelle est l'aire d'un cercle ?",
            "Formule de l'aire d'un cercle ?",
            "Comment calculer l'aire d'un cercle ?",
            "Quelle est la formule de l'aire d'un disque de rayon r ?",
            "Aire d'un cercle de rayon r ?",
            "Donne la formule de l'aire d'un cercle.",
        ],
        "L'aire d'un cercle (ou d'un disque) de rayon r est A = pi * r^2 (avec r le rayon et pi ~= 3.14159).",
    ),
    (
        [
            "Quel est le périmètre d'un cercle ?",
            "Formule de la circonférence d'un cercle ?",
            "Comment calculer le périmètre d'un cercle de rayon r ?",
        ],
        "Le perimetre (circonference) d'un cercle de rayon r (ou diametre d) est P = 2 * pi * r = pi * d.",
    ),
    (
        [
            "Quelle est l'aire d'un triangle ?",
            "Formule de l'aire d'un triangle ?",
        ],
        "L'aire d'un triangle de base b et de hauteur h est A = (b * h) / 2.",
    ),
    (
        [
            "Quelle est l'aire d'un trapèze ?",
            "Formule de l'aire d'un trapèze ?",
        ],
        "L'aire d'un trapeze de grande base B, petite base b et hauteur h est A = ((B + b) * h) / 2.",
    ),
    (
        [
            "Quel est le volume d'une sphère ?",
            "Formule du volume d'une boule de rayon r ?",
            "Quelle est l'aire d'une sphère ?",
        ],
        "Pour une sphere de rayon r, l'aire vaut A = 4 * pi * r^2 et le volume vaut V = (4 / 3) * pi * r^3.",
    ),
    (
        [
            "Quel est le volume d'un cylindre ?",
            "Formule du volume d'un cylindre de rayon r et hauteur h ?",
        ],
        "Le volume d'un cylindre de rayon r et de hauteur h est V = pi * r^2 * h.",
    ),
    (
        [
            "Quel est le volume d'un cône ?",
            "Formule du volume d'un cône de révolution ?",
        ],
        "Le volume d'un cone de rayon r et de hauteur h est V = (1 / 3) * pi * r^2 * h.",
    ),
    (
        [
            "Quel est le théorème de Pythagore ?",
            "Énonce le théorème de Pythagore.",
            "Formule de Pythagore dans un triangle rectangle ?",
        ],
        "Dans un triangle rectangle d'hypotenuse c et de cotes a et b, le theoreme de Pythagore donne a^2 + b^2 = c^2.",
    ),
    (
        [
            "Quelle est la formule d'Al-Kashi ?",
            "Énonce le théorème d'Al-Kashi.",
        ],
        "Dans un triangle quelconque de cotes a, b, c avec l'angle C oppose a c, c^2 = a^2 + b^2 - 2*a*b*cos(C).",
    ),
    (
        [
            "Identités trigonométriques fondamentales ?",
            "Relation entre cos(x) et sin(x) ?",
        ],
        "Pour tout reel x, cos(x)^2 + sin(x)^2 = 1, et tan(x) = sin(x) / cos(x) (pour cos(x) != 0).",
    ),
]


def gen_geom_formula_fr(rng: random.Random) -> Tuple[str, str]:
    qs, ans = GEOM_FORMULAS_FR[rng.randrange(len(GEOM_FORMULAS_FR))]
    return _pick(rng, qs), ans


SYM_CALCULUS_STATIC_FR: List[Tuple[List[str], str]] = [
    (["Dérivée de x^2 ?", "Quelle est la dérivée de x^2 ?"], "La derivee de x^2 par rapport a x est 2 * x."),
    (["Dérivée de x^3 ?", "Quelle est la dérivée de x^3 ?", "Calcule la dérivée de f(x) = x^3."], "La derivee de x^3 par rapport a x est 3 * x^2."),
    (["Dérivée de x^4 ?", "Quelle est la dérivée de x^4 ?"], "La derivee de x^4 par rapport a x est 4 * x^3."),
    (["Quelle est la dérivée de x^n ?", "Règle de dérivation d'une puissance x^n ?"], "La derivee de x^n par rapport a x est n * x^(n - 1) pour tout exposant reel n."),
    (["Dérivée de sin(x) ?", "Quelle est la dérivée de sin(x) ?"], "La derivee de sin(x) est cos(x)."),
    (["Dérivée de cos(x) ?", "Quelle est la dérivée de cos(x) ?"], "La derivee de cos(x) est -sin(x)."),
    (["Dérivée de exp(x) ?", "Dérivée de e^x ?"], "La derivee de exp(x) (ou e^x) est elle-meme : exp(x)."),
    (["Dérivée de ln(x) ?", "Quelle est la dérivée de ln(x) ?"], "Pour x > 0, la derivee du logarithme neperien ln(x) est 1 / x."),
    (["Dérivée de 1/x ?", "Quelle est la dérivée de 1 / x ?"], "Pour x != 0, la derivee de 1 / x est -1 / x^2."),
    (["Dérivée de sqrt(x) ?", "Quelle est la dérivée de racine de x ?"], "Pour x > 0, la derivee de sqrt(x) est 1 / (2 * sqrt(x))."),
    (["Dérivée d'un produit u*v ?", "Formule de dérivation d'un produit ?"], "La derivee d'un produit (u * v)' vaut u' * v + u * v'."),
    (["Dérivée d'un quotient u/v ?", "Formule de dérivation d'un quotient ?"], "La derivee d'un quotient (u / v)' vaut (u' * v - u * v') / v^2 (pour v != 0)."),
    (["Primitive de x^n ?", "Quelle est une primitive de x^n ?"], "Pour n != -1, une primitive de x^n est x^(n + 1) / (n + 1)."),
    (["Primitive de 1/x ?", "Quelle est une primitive de 1 / x ?"], "Pour x > 0, une primitive de 1 / x est ln(x)."),
    (["Primitive de exp(x) ?", "Quelle est une primitive de e^x ?"], "Une primitive de exp(x) est exp(x)."),
    (["Comment résoudre ax^2 + bx + c = 0 ?", "Formule des racines du second degré ?"], "Calcule le discriminant D = b^2 - 4*a*c ; si D >= 0, les racines reelles sont x = (-b +/- sqrt(D)) / (2*a)."),
]


def gen_calculus_sym_fr(rng: random.Random) -> Tuple[str, str]:
    if rng.random() < 0.65:
        qs, ans = SYM_CALCULUS_STATIC_FR[rng.randrange(len(SYM_CALCULUS_STATIC_FR))]
        return _pick(rng, qs), ans
    kind = rng.choice(["poly_d", "monomial_d", "poly_p"])
    if kind == "monomial_d":
        n_p = rng.randint(2, 9)
        q = _pick(rng, [
            f"Dérivée de x^{n_p} ?",
            f"Quelle est la dérivée de x^{n_p} ?",
            f"Calcule la dérivée de f(x) = x^{n_p}.",
        ])
        a = f"La derivee de x^{n_p} par rapport a x est {n_p} * x^{n_p - 1}."
    elif kind == "poly_d":
        a_c = rng.randint(2, 8)
        n_p = rng.randint(2, 5)
        b_c = rng.randint(1, 9)
        q = _pick(rng, [
            f"Dérivée de {a_c}x^{n_p} + {b_c}x ?",
            f"Quelle est la dérivée de f(x) = {a_c}x^{n_p} + {b_c}x ?",
        ])
        exp_str = "x" if n_p == 2 else f"x^{n_p - 1}"
        a = f"Par linearite et regle de puissance, f'(x) = {a_c * n_p} * {exp_str} + {b_c}."
    else:
        n_p = rng.randint(2, 6)
        q = _pick(rng, [f"Primitive de x^{n_p} ?", f"Quelle est une primitive de x^{n_p} ?"])
        a = f"Une primitive de x^{n_p} est x^{n_p + 1} / {n_p + 1}."
    return q, a


CONCEPTS_LAWS_FR: List[Tuple[List[str], str]] = [
    (["Quelle est la loi d'Ohm ?", "Explique la loi d'Ohm.", "Formule de la loi d'Ohm ?"],
     "La loi d'Ohm relie la tension U (en volts), la resistance R (en ohms) et le courant I (en amperes) : U = R * I (ou I = U / R, R = U / I)."),
    (["Quelle est la loi des noeuds ?", "Explique la loi des noeuds (Kirchhoff)."],
     "La loi des noeuds (KCL) indique que la somme des courants entrant dans un noeud est egale a la somme des courants qui en sortent (conservation de la charge)."),
    (["Quelle est la loi des mailles ?", "Explique la loi des mailles (Kirchhoff)."],
     "La loi des mailles (KVL) indique que la somme algebrique des tensions le long d'une maille fermee est nulle (conservation de l'energie)."),
    (["Formule des résistances en série ?", "Comment associer des résistances en série ?"],
     "En serie, le courant est identique et les resistances s'additionnent : R_totale = R1 + R2 + ... + Rn."),
    (["Formule des résistances en parallèle ?", "Comment associer des résistances en parallèle ?"],
     "En parallele, la tension est commune et 1 / Req = 1 / R1 + 1 / R2 + ... ; pour deux resistances, Req = (R1 * R2) / (R1 + R2)."),
    (["Qu'est-ce qu'un pont diviseur de tension ?", "Formule du pont diviseur ?"],
     "Un pont diviseur de tension entre R1 (haut) et R2 (bas) donne Vs = Ve * R2 / (R1 + R2)."),
    (["Quelle est la formule de la puissance électrique ?", "Comment calculer la puissance en électricité ?"],
     "La puissance electrique en courant continu s'exprime en watts par P = U * I = I^2 * R = U^2 / R."),
    (["Lien entre fréquence et période ?", "Quelle est la formule de la fréquence f et de la période T ?"],
     "La frequence f (en Hz) est l'inverse de la periode T (en secondes) : f = 1 / T et T = 1 / f."),
    (["Constante de temps d'un circuit RC ?", "Que vaut tau pour un circuit RC ?"],
     "La constante de temps d'un circuit RC est tau = R * C (en secondes, avec R en ohms et C en farads)."),
    (["Constante de temps d'un circuit RL ?", "Que vaut tau pour un circuit RL ?"],
     "La constante de temps d'un circuit RL est tau = L / R (en secondes, avec L en henrys et R en ohms)."),
    (["Quelle est la réactance capacitive ?", "Formule de Xc ?"],
     "La reactance d'un condensateur est Xc = 1 / (2 * pi * f * C) en ohms et diminue lorsque la frequence f augmente."),
    (["Quelle est la réactance inductive ?", "Formule de XL ?"],
     "La reactance d'une bobine est XL = 2 * pi * f * L en ohms et augmente proportionnellement a la frequence f."),
    (["Qu'est-ce que l'impédance Z ?", "Formule de l'impédance en alternatif ?"],
     "L'impedance Z combine la resistance R et la reactance nette X = XL - Xc : |Z| = sqrt(R^2 + X^2)."),
    (["Quelle est la formule de l'énergie cinétique ?", "Formule de Ec en physique ?"],
     "L'energie cinetique de translation vaut Ec = 0.5 * m * v^2 (en joules, avec m en kg et v en m/s)."),
    (["Quelle est la formule de l'énergie potentielle ?", "Formule de Ep de pesanteur ?"],
     "L'energie potentielle de pesanteur vaut Ep = m * g * h (avec m en kg, g = 9.81 m/s^2 et h en m)."),
    (["Énonce la deuxième loi de Newton.", "Quelle est la relation fondamentale de la dynamique ?"],
     "La deuxieme loi de Newton relie la force nette F a la masse m et l'acceleration a : F = m * a (en newtons)."),
    (["Qu'est-ce que la quantité de mouvement ?", "Formule de p = m * v ?"],
     "La quantite de mouvement vaut p = m * v (en kg*m/s) et se conserve dans un systeme isole."),
    (["Quelle est la loi des gaz parfaits ?", "Équation d'état des gaz parfaits ?"],
     "La loi des gaz parfaits relie pression P (Pa), volume V (m^3), moles n, R = 8.314 J/(mol*K) et T (K) : P * V = n * R * T."),
    (["Quelle est la formule de la chaleur sensible ?", "Explique Q = m * c * delta T."],
     "Sans changement d'etat, l'energie thermique vaut Q = m * c * (T2 - T1), avec c la capacite thermique massique en J/(kg*K)."),
    (["Comment calculer le nombre de moles et la molarité ?", "Formule n = m / M ?"],
     "Le nombre de moles est n = m / M (masse divisee par masse molaire) et la concentration molaire vaut C = n / V."),
    (["Quelle est la formule de dilution ?", "Explique C1 * V1 = C2 * V2."],
     "Lors d'une dilution, la quantite de solute se conserve : C1 * V1 = C2 * V2."),
    (["Comment calculer le nombre d'hôtes d'un sous-réseau IPv4 ?", "Formule d'hôtes utilisables en CIDR ?"],
     "Pour un masque /n en IPv4, il reste 32 - n bits d'hote, soit 2^(32 - n) adresses totales et 2^(32 - n) - 2 hotes utilisables (hors /31 et /32)."),
]


def gen_laws_fr(rng: random.Random) -> Tuple[str, str]:
    qs, ans = CONCEPTS_LAWS_FR[rng.randrange(len(CONCEPTS_LAWS_FR))]
    return _pick(rng, qs), ans


GREETINGS_FR: List[Tuple[List[str], str]] = [
    (["salut", "bonjour", "coucou", "hello", "bonsoir"],
     "Bonjour ! Pose une question de maths, physique, chimie, electronique ou reseaux."),
    (["aide", "que sais-tu faire ?", "qui es-tu ?", "help"],
     "Je suis un assistant STEM hors-ligne sur TI-Nspire. Pose-moi une question de physique, electronique, chimie ou maths."),
]


def gen_greeting_fr(rng: random.Random) -> Tuple[str, str]:
    qs, ans = GREETINGS_FR[rng.randrange(len(GREETINGS_FR))]
    return _pick(rng, qs), ans


REFUSAL_TOPICS_FR = [
    "Qui a gagné la Coupe du monde {year} ?",
    "Qui a remporté la médaille d'or olympique de {sport} en {year} ?",
    "Qui était président de {country} en {year} ?",
    "Quelle est la capitale de {country} ?",
    "Qui a écrit le livre {book} ?",
    "Qui a réalisé le film {movie} ?",
    "Écris un poème sur {noun}.",
    "Raconte une histoire courte sur {noun}.",
    "Raconte-moi une blague sur {noun}.",
    "Quelle est la meilleure recette pour {food} ?",
    "Quel temps fera-t-il demain ?",
    "Donne-moi des conseils amoureux.",
    "Quelle action boursière dois-je acheter ?",
    "Résume la Seconde Guerre mondiale en cinq phrases.",
    "Qui a peint la Joconde ?",
    "Quelle est ta couleur préférée ?",
    "Traduis 'bonjour' en espagnol.",
    "Recommande un bon film à regarder ce soir.",
]
REFUSAL_REPLIES_FR = [
    "Desole, je reponds uniquement aux questions de maths, physique, chimie, electronique et sciences.",
    "Je suis un assistant STEM hors-ligne dedie aux sciences et aux maths, je ne peux donc pas repondre a cette demande.",
    "Ce sujet sort de mon domaine STEM ; pose-moi plutot une question de maths, physique, chimie ou electronique.",
]


def gen_refusal_fr(rng: random.Random) -> Tuple[str, str]:
    tmpl = _pick(rng, REFUSAL_TOPICS_FR)
    q = tmpl.format(
        year=rng.choice([1969, 1986, 1994, 1998, 2002, 2010, 2014, 2018, 2022, 2026]),
        sport=rng.choice(["100m", "natation", "basketball", "football", "tennis"]),
        country=rng.choice(["France", "Bresil", "Japon", "Canada", "Italie", "Allemagne", "Egypte", "Espagne"]),
        book=rng.choice(["1984", "Les Miserables", "Germinal", "Dune", "Le Petit Prince"]),
        movie=rng.choice(["Inception", "Titanic", "Matrix", "Interstellar", "Intouchables"]),
        noun=rng.choice(["les chats", "la pluie", "l'ocean", "le cafe", "les dragons"]),
        food=rng.choice(["la pizza", "les crepes", "les pates", "les lasagnes", "le gateau au chocolat"]),
    )
    return q, _pick(rng, REFUSAL_REPLIES_FR)


# Exact 50% <calc> (50) / 50% no-<calc> (50) balance
POOL_FR: List[Tuple[int, Callable[[random.Random], Tuple[str, str]], bool]] = [
    # Numeric with <calc> (weight sum = 50)
    (11, gen_ohms_law_fr, True),
    (9, gen_power_fr, True),
    (12, gen_circuits_freq_fr, True),
    (6, gen_mechanics_fr, True),
    (4, gen_chem_thermo_fr, True),
    (4, gen_subnet_calc_fr, True),
    (4, gen_math_num_fr, True),
    # Direct formula / symbolic / concept / greeting / refusal WITHOUT <calc> (weight sum = 50)
    (14, gen_geom_formula_fr, False),
    (14, gen_calculus_sym_fr, False),
    (14, gen_laws_fr, False),
    (2, gen_greeting_fr, False),
    (6, gen_refusal_fr, False),
]


def build_dataset(tok: Tokenizer, num_examples: int, seed: int) -> List[Tuple[List[int], List[int]]]:
    rng = random.Random(seed)
    weighted: List[Tuple[Callable[[random.Random], Tuple[str, str]], bool]] = []
    for w, fn, req in POOL_FR:
        weighted.extend([(fn, req)] * w)
    assert sum(w for w, _, _ in POOL_FR) == 100

    bos_id = tok.token_to_id("<bos>")
    eos_id = tok.token_to_id("<eos>")

    examples: List[Tuple[List[int], List[int]]] = []
    calc_examples = 0
    calc_tags = 0
    for i in range(num_examples):
        fn, req_calc = weighted[rng.randrange(len(weighted))]
        q_raw, a_raw = fn(rng)
        q = _maybe_deaccent_q(rng, q_raw)
        a = sanitize_ascii(a_raw)
        assert is_strict_ascii(a), f"Non-ASCII in French SFT reply {i}: {a!r}"

        checks = validate_calc_tags(a)
        if req_calc:
            assert checks and all(err == 0 for _, _, err in checks), f"Bad <calc> in {a!r}"
            calc_examples += 1
            calc_tags += len(checks)
        else:
            assert not checks, f"Unexpected <calc> in non-calc example {a!r}"

        prompt_ids = [bos_id] + tok.encode(f"<|user|>{q}<|assistant|>", add_special_tokens=False).ids
        reply_ids = tok.encode(a, add_special_tokens=False).ids + [eos_id]

        full_ids = prompt_ids + reply_ids
        if len(full_ids) > MAX_SEQ_LEN:
            full_ids = full_ids[:MAX_SEQ_LEN]
            full_ids[-1] = eos_id
            reply_len = max(1, len(full_ids) - len(prompt_ids))
            labels = ([-100] * (len(full_ids) - reply_len)) + full_ids[-reply_len:]
        else:
            labels = ([-100] * len(prompt_ids)) + reply_ids

        examples.append((full_ids, labels))

    pct_calc = 100.0 * calc_examples / max(1, len(examples))
    print(
        f"[Dataset FR] Built {len(examples):,} SFT examples | "
        f"with_<calc>={calc_examples:,} ({pct_calc:.1f}%, {calc_tags:,} tags, 0 errors) | "
        f"no_<calc>={len(examples) - calc_examples:,} ({100.0 - pct_calc:.1f}%)",
        flush=True,
    )
    return examples


def make_sft_batch(
    data: List[Tuple[List[int], List[int]]],
    indices: np.ndarray,
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch = [data[int(i)] for i in indices]
    max_len = max(len(x) for x, _ in batch)
    seq_t = max_len - 1
    bsz = len(batch)

    x_np = np.full((bsz, seq_t), pad_id, dtype=np.int64)
    y_np = np.full((bsz, seq_t), -100, dtype=np.int64)
    for b, (ids, lbls) in enumerate(batch):
        n = len(ids) - 1
        x_np[b, :n] = ids[:n]
        y_np[b, :n] = lbls[1:]

    return (
        torch.from_numpy(x_np).to(device, non_blocking=True),
        torch.from_numpy(y_np).to(device, non_blocking=True),
    )


def get_lr(step: int) -> float:
    if step < WARMUP_STEPS:
        return PEAK_LR * float(step + 1) / float(WARMUP_STEPS)
    progress = float(step - WARMUP_STEPS) / float(max(1, TOTAL_STEPS - WARMUP_STEPS))
    return MIN_LR + 0.5 * (1.0 + math.cos(math.pi * progress)) * (PEAK_LR - MIN_LR)


@torch.no_grad()
def eval_val(
    model: LlamaModel,
    val_data: List[Tuple[List[int], List[int]]],
    pad_id: int,
    device: torch.device,
) -> float:
    model.eval()
    rng = np.random.default_rng(99)
    losses = []
    for _ in range(VAL_BATCHES):
        idx = rng.integers(0, len(val_data), size=min(BATCH_SIZE, len(val_data)))
        xb, yb = make_sft_batch(val_data, idx, pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(xb, None)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), yb.view(-1), ignore_index=-100)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required for French SFT")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tok = Tokenizer.from_file(TOK_JSON)
    pad_id = tok.token_to_id("<pad>")

    examples = build_dataset(tok, NUM_EXAMPLES, seed=888)
    val_cut = int(0.98 * len(examples))
    train_data = examples[:val_cut]
    val_data = examples[val_cut:]
    print(f"[Split FR] train={len(train_data):,}, val={len(val_data):,}", flush=True)

    ckpt = torch.load(INIT_CKPT, map_location=device, weights_only=False)
    cfg = LlamaConfig(**ckpt["config"])
    model = LlamaModel(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    print(
        f"[Init FR] Loaded {INIT_CKPT} (step={ckpt['step']}, val_loss={ckpt['val_loss']:.4f})",
        flush=True,
    )

    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2 and "token_emb" not in n]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and not (p.dim() >= 2 and "token_emb" not in n)]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=PEAK_LR,
        betas=(0.9, 0.95),
        fused=True,
    )

    rng = np.random.default_rng(321)
    t0 = time.perf_counter()
    running_loss = 0.0
    best_val = float("inf")

    model.train()
    for step in range(TOTAL_STEPS):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        idx = rng.integers(0, len(train_data), size=BATCH_SIZE)
        xb, yb = make_sft_batch(train_data, idx, pad_id, device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(xb, None)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), yb.view(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_loss += float(loss.item())
        cur = step + 1
        if cur % 200 == 0 or cur == 1:
            avg = running_loss / (1 if cur == 1 else 200)
            running_loss = 0.0
            print(
                f"step {cur:4d}/{TOTAL_STEPS} | sft_fr_loss {avg:.4f} | lr {lr:.2e} | {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

        if cur % EVAL_INTERVAL == 0 or cur == TOTAL_STEPS:
            val_loss = eval_val(model, val_data, pad_id, device)
            mark = ""
            if val_loss < best_val:
                best_val = val_loss
                mark = " [best]"
            print(f"[EVAL FR] step {cur:4d} | val_loss {val_loss:.4f} | best {best_val:.4f}{mark}", flush=True)

    tmp_ckpt = f"{OUT_CKPT}.tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(cfg),
            "step": TOTAL_STEPS,
            "val_loss": best_val,
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, OUT_CKPT)
    print(f"[DONE] Saved French Stage 2 SFT checkpoint -> {OUT_CKPT}", flush=True)


if __name__ == "__main__":
    main()
