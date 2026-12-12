#!/usr/bin/env python3
"""
nAI v2.0 OOD-Hardened English Stage 2 STEM SFT.

Directly addresses all 7 failure modes from the v1.2 42-prompt OOD audit:
  1. Format & typo robustness (~40% lowercase units, dropped apostrophes, shorthand)
  2. Multi-step 2-step chained derivations (series R -> I -> P; V,R,t -> P -> E; F,m -> a -> d)
  3. Expanded physics constants, trigonometry, pH, Snell's law, LC resonance, binary->dec
  4. Chain-rule derivatives and exact definite integrals
  5. 15% Stage-1 textbook replay + Q4_0 STE-QAT + early-stop floor (step >= 800)
  6. Singularity & domain guardrails (R=0 short circuit, sqrt(-n), complex quadratic roots)
  7. Clean polite refusals strictly for non-STEM topics
"""

from __future__ import annotations

import argparse
import math
import os
import random
import re
import sys
from typing import Callable, List, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from sft_common import run_sft_training  # noqa: E402

E24 = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 22, 33, 47, 68, 100, 120, 150, 220, 330, 470, 680, 1000]


def _fmt(x: float) -> str:
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer()):
        return str(int(x))
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _pick(rng: random.Random, seq: Sequence[str]) -> str:
    return seq[rng.randrange(len(seq))]


def augment_casual_en(rng: random.Random, q: str) -> str:
    """Apply ~40% casual student/keypad perturbation to prompts."""
    if rng.random() > 0.40:
        return q
    s = q
    if rng.random() < 0.70:
        s = re.sub(r"(\d)\s+(mA|kohm|Mohm|ohm|ohms|ms|km/h|MHz|kHz|uF|mH|kg|Hz|V|A|W|N|s|g)\b", r"\1\2", s)
    if rng.random() < 0.65:
        s = s.lower()
    if rng.random() < 0.60:
        s = s.replace("'", "")
    if rng.random() < 0.45:
        s = s.rstrip("?.!")
    return s


def _kv(rng: random.Random, sym: str, val: str, unit: str = "") -> str:
    eq = _pick(rng, [" = ", "="])
    gap = _pick(rng, [" ", ""]) if unit else ""
    return f"{sym}{eq}{val}{gap}{unit}"


def _num_r(rng: random.Random, max_v: int = 1000) -> str:
    p = rng.random()
    if p < 0.40:
        return str(rng.choice([v for v in E24 if v <= max_v]))
    return str(rng.randint(2, max_v))


def _num_v(rng: random.Random) -> str:
    if rng.random() < 0.55:
        return _fmt(rng.choice([1.5, 3.3, 5, 6, 9, 10, 12, 15, 18, 24, 36, 48, 100, 120]))
    return str(rng.randint(2, 30))


def _num_i(rng: random.Random) -> str:
    if rng.random() < 0.60:
        return _fmt(rng.choice([0.1, 0.2, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 8]))
    return str(rng.randint(1, 10))


def gen_ohms_power_en(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["I", "V", "R_ma", "P_vi", "P_v_ma", "P_i2r"])
    v = _num_v(rng)
    r = _num_r(rng, 470)
    ia = _num_i(rng)
    if kind == "I":
        q = _pick(rng, [
            f"I = ? if {_kv(rng, 'V', v, 'V')}, {_kv(rng, 'R', r, 'ohm')}",
            f"{v}v battery {r} ohm resistor whats the current",
            f"A {v} V source feeds a {r} ohm resistor. Find the current.",
            f"current for {v}V and {r} ohm",
        ])
        a = f"By Ohm's law, I = V / R = <calc>{v} / {r}</calc> A."
    elif kind == "V":
        q = _pick(rng, [
            f"{_kv(rng, 'R', r, 'ohm')}, {_kv(rng, 'I', ia, 'A')}, V = ?",
            f"{ia}A through {r} ohm resistor find voltage",
        ])
        a = f"By Ohm's law, V = I * R = <calc>{ia} * {r}</calc> V."
    elif kind == "R_ma":
        ima = str(rng.choice([5, 10, 20, 25, 30, 50, 100, 250, 500]))
        q = _pick(rng, [
            f"R = ? if {_kv(rng, 'V', v, 'V')}, {_kv(rng, 'I', ima, 'mA')}",
            f"resistance for {v}v at {ima}ma",
        ])
        a = f"Convert {ima} mA = {ima} / 1000 A. By Ohm's law, R = V / I = <calc>{v} / ({ima} / 1000)</calc> ohm."
    elif kind == "P_vi":
        q = _pick(rng, [
            f"P = ? if {_kv(rng, 'V', v, 'V')}, {_kv(rng, 'I', ia, 'A')}",
            f"how many watts for {v}v at {ia}a",
            f"power with {v} V and {ia} A",
        ])
        a = f"Power P = V * I = <calc>{v} * {ia}</calc> W."
    elif kind == "P_v_ma":
        ima = str(rng.choice([50, 100, 200, 250, 500, 750]))
        q = _pick(rng, [
            f"how many watts for {v}v at {ima}ma",
            f"P = ? if {_kv(rng, 'V', v, 'V')}, {_kv(rng, 'I', ima, 'mA')}",
            f"find watts for {v} V drawing {ima} mA",
        ])
        a = f"Convert {ima} mA = {ima} / 1000 A. Power P = V * I = <calc>{v} * ({ima} / 1000)</calc> W."
    else:
        q = _pick(rng, [
            f"P = ? if {_kv(rng, 'I', ia, 'A')}, {_kv(rng, 'R', r, 'ohm')}",
            f"power dissipated in {r} ohm carrying {ia}A",
        ])
        a = f"Power P = I^2 * R = <calc>{ia}^2 * {r}</calc> W."
    return augment_casual_en(rng, q), a


def gen_multistep_en(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["series_p", "energy_t", "force_dist", "drop_speed", "parallel_req", "divider", "ke_conv"])
    if kind == "series_p":
        r1 = rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 47, 100])
        r2 = rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 47, 100])
        v = rng.choice([5, 6, 9, 10, 12, 15, 18, 20, 24, 30])
        target_idx = rng.choice([1, 2])
        rtarg = r1 if target_idx == 1 else r2
        q = _pick(rng, [
            f"Two resistors {r1} ohm and {r2} ohm are in series across {v} V. Find the power dissipated in the {rtarg} ohm resistor.",
            f"{r1} ohm and {r2} ohm in series with {v}V, power in {rtarg} ohm?",
        ])
        a = (
            f"Step 1: Total series resistance R = <calc>{r1} + {r2}</calc> ohm. "
            f"Step 2: Current I = V / R = <calc>{v} / ({r1} + {r2})</calc> A. "
            f"Step 3: Power in {rtarg} ohm P = I^2 * R = <calc>({v} / ({r1} + {r2}))^2 * {rtarg}</calc> W."
        )
    elif kind == "energy_t":
        v = rng.choice([5, 6, 9, 10, 12, 15, 20, 24])
        r = rng.choice([2, 4, 5, 8, 10, 12, 20, 50, 100])
        t = rng.choice([10, 15, 20, 30, 45, 60, 120])
        q = _pick(rng, [
            f"A {v} V battery powers a {r} ohm resistor for {t} seconds. How much energy in joules is used?",
            f"{v}V across {r} ohm for {t} s, total energy in joules?",
        ])
        a = (
            f"Step 1: Power P = V^2 / R = <calc>{v}^2 / {r}</calc> W. "
            f"Step 2: Energy E = P * t = <calc>({v}^2 / {r}) * {t}</calc> J."
        )
    elif kind == "force_dist":
        m = rng.choice([2, 4, 5, 8, 10, 12, 20])
        f_val = rng.choice([6, 8, 10, 12, 15, 16, 20, 24, 30, 40])
        t = rng.choice([2, 3, 4, 5, 6, 8, 10])
        q = _pick(rng, [
            f"A {m} kg cart experiences a constant net force of {f_val} N starting from rest. How far does it travel in {t} seconds?",
            f"net force {f_val} N pushes {m} kg from rest for {t} s, find distance",
        ])
        a = (
            f"Step 1: Acceleration a = F / m = <calc>{f_val} / {m}</calc> m/s^2. "
            f"Step 2: From rest, distance d = 0.5 * a * t^2 = <calc>0.5 * ({f_val} / {m}) * {t}^2</calc> m."
        )
    elif kind == "drop_speed":
        m = rng.choice([1, 2, 3, 5, 10])
        t = rng.choice([2, 3, 4, 5, 6, 8])
        q = _pick(rng, [
            f"A {m} kg box drops from rest, speed after {t} seconds?",
            f"An object is dropped from rest. Find its speed after {t} s.",
        ])
        a = f"In free fall from rest (g = 9.81 m/s^2), speed v = g * t = <calc>9.81 * {t}</calc> m/s."
    elif kind == "parallel_req":
        r1 = rng.choice([10, 20, 30, 47, 50, 60, 100, 120, 220, 330, 470, 1000])
        r2 = r1 if rng.random() < 0.4 else rng.choice([20, 50, 100, 150, 200, 470])
        q = _pick(rng, [
            f"two {r1} ohm resistors in parallel total resistance?" if r1 == r2 else f"Two resistors {r1} ohm and {r2} ohm in parallel. Find Req.",
            f"Req = ? for {r1} ohm in parallel with {r2} ohm",
        ])
        a = f"Parallel resistance Req = (R1 * R2) / (R1 + R2) = <calc>({r1} * {r2}) / ({r1} + {r2})</calc> ohm."
    elif kind == "divider":
        vin = rng.choice([5, 9, 10, 12, 15, 24])
        r1 = rng.choice([1, 2, 3.3, 4.7, 10])
        r2 = rng.choice([1, 2, 3.3, 4.7, 10])
        q = f"A voltage divider has Vin = {vin} V, R1 = {_fmt(r1)} kohm, and R2 = {_fmt(r2)} kohm. Find Vout."
        a = f"Vout = Vin * R2 / (R1 + R2) = <calc>{vin} * {_fmt(r2)} / ({_fmt(r1)} + {_fmt(r2)})</calc> V."
    else:
        mg = rng.choice([200, 250, 400, 500, 800])
        vkmh = rng.choice([18, 36, 54, 72, 90, 108])
        q = f"Find the kinetic energy of a {mg} g ball moving at {vkmh} km/h."
        a = f"Convert m = {mg} / 1000 kg and v = {vkmh} / 3.6 m/s. KE = 0.5 * m * v^2 = <calc>0.5 * ({mg} / 1000) * ({vkmh} / 3.6)^2</calc> J."
    return augment_casual_en(rng, q), a


def gen_freq_chem_math_en(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["freq", "bin2dec", "linear", "quad_real", "int_x2", "arith", "subnet", "lc_freq"])
    if kind == "freq":
        tms = rng.choice([1, 2, 4, 5, 10, 20, 25, 40, 50, 100])
        q = _pick(rng, [f"f = ? if T = {tms} ms", f"Find frequency when period T = {tms} ms."])
        a = f"Convert T = {tms} / 1000 s. Frequency f = 1 / T = <calc>1 / ({tms} / 1000)</calc> Hz."
    elif kind == "bin2dec":
        bits = rng.randint(5, 63)
        bstr = format(bits, "b")
        terms = [f"{int(bit)}*{2**idx}" for idx, bit in enumerate(reversed(bstr))]
        expr = " + ".join(reversed(terms))
        q = _pick(rng, [f"Convert binary {bstr} to decimal.", f"What is binary {bstr} in base 10?"])
        a = f"Sum weighted powers of 2: {bstr} (base 2) = <calc>{expr}</calc>."
    elif kind == "linear":
        a_c = rng.randint(2, 9)
        x_v = rng.randint(1, 15)
        b_c = rng.randint(1, 20)
        c_c = a_c * x_v + b_c
        q = f"Solve {a_c}x + {b_c} = {c_c}"
        a = f"Isolate x: {a_c}x = {c_c} - {b_c}, so x = <calc>({c_c} - {b_c}) / {a_c}</calc>."
    elif kind == "quad_real":
        r1 = rng.randint(1, 7)
        r2 = rng.randint(1, 7)
        b = -(r1 + r2)
        c = r1 * r2
        q = f"Solve x^2 {'-' if b < 0 else '+'} {abs(b)}x + {c} = 0"
        a = f"Discriminant D = <calc>({b})^2 - 4 * 1 * {c}</calc>. Roots: x1 = <calc>(-({b}) - ({abs(r1 - r2)})) / 2</calc>, x2 = <calc>(-({b}) + ({abs(r1 - r2)})) / 2</calc>."
    elif kind == "int_x2":
        b = rng.choice([2, 3, 4, 5, 6, 9])
        q = f"Integral of x^2 from 0 to {b}?"
        a = f"The antiderivative of x^2 is x^3 / 3. From 0 to {b}, the definite integral is <calc>{b}^3 / 3</calc>."
    elif kind == "arith":
        x1 = rng.randint(11, 99)
        x2 = rng.randint(11, 49)
        q = _pick(rng, [f"What is {x1} * {x2}?", f"Calculate {x1} * {x2}."])
        a = f"Result: <calc>{x1} * {x2}</calc>."
    elif kind == "subnet":
        cidr = rng.randint(20, 30)
        q = f"How many usable host IPs are in a /{cidr} subnet?"
        a = f"Usable IPv4 hosts = 2^(32 - {cidr}) - 2 = <calc>2^(32 - {cidr}) - 2</calc>."
    else:
        lmh = rng.choice([1, 2, 10, 25, 100])
        cuf = rng.choice([1, 4, 10, 25, 100])
        q = f"Find the resonant frequency of an LC circuit with L = {lmh} mH and C = {cuf} uF."
        a = (
            f"Convert L = {lmh} / 1000 H and C = {cuf} / 1000000 F. "
            f"Using f = 1 / (2 * pi * sqrt(L * C)) = 1 / (2 * 3.14159 * ({lmh} * {cuf} * 1e-9)^0.5) = "
            f"<calc>1 / (6.28318 * (({lmh} / 1000) * ({cuf} / 1000000))^0.5)</calc> Hz."
        )
    return augment_casual_en(rng, q), a


CONSTANTS_AND_FACTS_EN: List[Tuple[List[str], str]] = [
    (["What is the speed of light in vacuum?", "Give the speed of light c.", "speed of light in m/s"],
     "The speed of light in vacuum is c = 2.998e8 m/s (often approximated as 3e8 m/s)."),
    (["What is Snell's law of refraction?", "State Snell's law."],
     "Snell's law relates the angles of incidence and refraction to refractive indices: n1 * sin(theta1) = n2 * sin(theta2)."),
    (["What is the resonant frequency formula of an LC circuit?", "LC resonance formula"],
     "The resonant frequency of an ideal LC circuit is f_0 = 1 / (2 * pi * sqrt(L * C)) Hz."),
    (["What is Ohm's law?", "ohms law formula", "State Ohm's law."],
     "Ohm's law relates voltage V (V), current I (A), and resistance R (ohm): V = I * R, I = V / R, R = V / I."),
    (["What is mitosis?", "Define mitosis in biology."],
     "Mitosis is the process of eukaryotic nuclear cell division that produces two genetically identical diploid daughter cells."),
    (["What is photosynthesis?", "State the photosynthesis equation."],
     "Photosynthesis converts CO2, H2O, and light energy into glucose and oxygen: 6 CO2 + 6 H2O -> C6H12O6 + 6 O2."),
    (["What is Planck's constant?", "Value of Planck constant h"],
     "Planck's constant is h = 6.626e-34 J*s, relating photon energy E = h * f to frequency f."),
    (["What is the ideal gas constant R?", "Value of universal gas constant R"],
     "The universal gas constant is R = 8.314 J/(mol*K) in the ideal gas law P * V = n * R * T."),
    (["What is standard gravity g?", "Acceleration due to gravity on Earth"],
     "Standard gravitational acceleration near Earth's surface is g = 9.81 m/s^2."),
    (["What is sin(0 degrees)?", "sin(0 deg)"], "sin(0 degrees) = 0."),
    (["What is sin(30 degrees)?", "sin(30 deg)", "sin 30"], "sin(30 degrees) = 0.5 (exact fraction 1/2)."),
    (["What is sin(45 degrees)?", "sin(45 deg)"], "sin(45 degrees) = sqrt(2) / 2 ~= 0.7071."),
    (["What is sin(60 degrees)?", "sin(60 deg)"], "sin(60 degrees) = sqrt(3) / 2 ~= 0.8660."),
    (["What is sin(90 degrees)?", "sin(90 deg)"], "sin(90 degrees) = 1."),
    (["What is cos(0 degrees)?", "cos(0 deg)"], "cos(0 degrees) = 1."),
    (["What is cos(60 degrees)?", "cos(60 deg)"], "cos(60 degrees) = 0.5 (exact fraction 1/2)."),
    (["What is tan(45 degrees)?", "tan(45 deg)"], "tan(45 degrees) = 1."),
    (["What is the Pythagorean theorem?", "State Pythagorean theorem"],
     "In a right triangle with legs a and b and hypotenuse c: a^2 + b^2 = c^2."),
]


def gen_noncalc_stem_en(rng: random.Random) -> Tuple[str, str]:
    sub = rng.choice(["fact", "ph", "chain_rule", "singularity", "complex", "greeting"])
    if sub == "fact":
        qs, ans = rng.choice(CONSTANTS_AND_FACTS_EN)
        return augment_casual_en(rng, _pick(rng, qs)), ans
    if sub == "ph":
        exp = rng.choice([1, 2, 3, 4, 5])
        conc = f"0.{'0' * (exp - 1)}1"
        q = f"What is the pH of a {conc} M HCl solution?"
        a = f"HCl is a strong monoprotic acid, so [H+] = {conc} M = 10^(-{exp}) M and pH = -log10([H+]) = {exp}."
        return augment_casual_en(rng, q), a
    if sub == "chain_rule":
        choice = rng.choice(["sin_x2", "cos_kx", "sin_kx", "xn"])
        if choice == "sin_x2":
            q = _pick(rng, ["Derivative of sin(x^2)?", "Differentiate sin(x^2) with respect to x."])
            a = "By the chain rule, d/dx sin(x^2) = cos(x^2) * 2x = 2x * cos(x^2)."
        elif choice == "cos_kx":
            k = rng.randint(2, 9)
            q = f"Derivative of cos({k}x)?"
            a = f"By the chain rule, d/dx cos({k}x) = -{k} * sin({k}x)."
        elif choice == "sin_kx":
            k = rng.randint(2, 9)
            q = f"Derivative of sin({k}x)?"
            a = f"By the chain rule, d/dx sin({k}x) = {k} * cos({k}x)."
        else:
            n = rng.randint(2, 9)
            q = f"Derivative of x^{n}?"
            a = f"By the power rule, d/dx (x^{n}) = {n} * x^{n - 1}."
        return augment_casual_en(rng, q), a
    if sub == "singularity":
        v = rng.choice([5, 9, 12, 24])
        q = _pick(rng, [
            f"I = ? if V = {v} V, R = 0 ohm",
            f"Find current when {v} V is placed across 0 ohm.",
        ])
        a = f"Division by zero is undefined: if R = 0 ohm across {v} V, I = V / R represents an ideal short circuit (current is unbounded)."
        return augment_casual_en(rng, q), a
    if sub == "complex":
        if rng.random() < 0.5:
            root = rng.choice([2, 3, 4, 5, 6, 9])
            sq = root * root
            q = f"What is the square root of -{sq}?"
            a = f"sqrt(-{sq}) is not a real number; in complex numbers, sqrt(-{sq}) = {root}i (and -{root}i)."
        else:
            root = rng.choice([1, 2, 3, 4, 5])
            sq = root * root
            q = f"Solve x^2 + {sq} = 0"
            a = f"x^2 = -{sq} has no real solution. Over the complex numbers, x = {root}i or x = -{root}i."
        return augment_casual_en(rng, q), a
    q = _pick(rng, ["hi", "hello", "hey", "help", "who are you?"])
    return q, "Hello! I am nAI, your offline TI-Nspire STEM assistant for math, physics, chemistry, and electronics."


REFUSALS_EN = [
    ("Who won the {y} World Cup?", "I am an offline STEM assistant for math, physics, chemistry, and electronics, so I cannot answer sports trivia."),
    ("Who invented calculus?", "I focus strictly on solving STEM problems and formulas rather than historical biographies."),
    ("Tell me about Nikola Tesla.", "I only answer STEM calculations, equations, and science concepts rather than biographies."),
    ("What is the best programming language?", "Choosing the best programming language is subjective; I focus on STEM formulas and calculations."),
    ("Write a poem about robots.", "Sorry, creative writing is outside my STEM scope. Ask me a math, physics, chemistry, or electronics question."),
    ("What is the capital of France?", "Geography trivia is outside my STEM scope. Ask me a math, physics, chemistry, or electronics question."),
]


def gen_refusal_en(rng: random.Random) -> Tuple[str, str]:
    tpl, ans = rng.choice(REFUSALS_EN)
    q = tpl.format(y=rng.choice([1998, 2006, 2018, 2022]))
    return augment_casual_en(rng, q), ans


POOL_EN: List[Tuple[int, Callable[[random.Random], Tuple[str, str]], bool]] = [
    (22, gen_ohms_power_en, True),
    (24, gen_multistep_en, True),
    (18, gen_freq_chem_math_en, True),
    (30, gen_noncalc_stem_en, False),
    (6, gen_refusal_en, False),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="nAI v2.0 OOD-hardened English Stage 2 SFT")
    p.add_argument("--init-ckpt", type=str, default=os.path.expanduser("~/nspire-llm/checkpoints_v2_en/final_wsd_v2_en.pt"))
    p.add_argument("--tokenizer", type=str, default=os.path.expanduser("~/nspire-llm/data/tokenized_en/tokenizer.json"))
    p.add_argument("--core-bin", type=str, default=os.path.expanduser("~/nspire-llm/data/tokenized_en/train_core.bin"))
    p.add_argument("--out-ckpt", type=str, default=os.path.expanduser("~/nspire-llm/checkpoints_v2_en/sft_v2_en_final.pt"))
    p.add_argument("--num-examples", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=8.0e-5)
    p.add_argument("--target-val-loss", type=float, default=0.025)
    p.add_argument("--max-epochs", type=int, default=1)
    p.add_argument("--min-early-stop-steps", type=int, default=800)
    p.add_argument("--no-qat", action="store_true", help="Disable Q4_0 STE QAT")
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    """Parse CLI arguments and launch English Stage 2 Q4_0 STE-QAT SFT training."""
    args = parse_args()
    run_sft_training(
        lang="en",
        pool=POOL_EN,
        init_ckpt=args.init_ckpt,
        tok_json=args.tokenizer,
        core_bin=args.core_bin,
        out_ckpt=args.out_ckpt,
        num_examples=args.num_examples,
        batch_size=args.batch_size,
        peak_lr=args.lr,
        min_lr=args.lr * 0.1,
        target_val_loss=args.target_val_loss,
        max_epochs=args.max_epochs,
        min_early_stop_steps=args.min_early_stop_steps,
        q4_qat=not args.no_qat,
        seed=args.seed,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
