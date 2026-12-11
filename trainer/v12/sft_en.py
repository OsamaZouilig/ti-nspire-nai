#!/usr/bin/env python3
"""
Stage 2 STEM SFT for the 18.42M WSD-pretrained TI-Nspire CX II-T CAS model.

Trains from ~/nspire-llm/checkpoints/final_wsd.pt with assistant-only loss
masking (<|user|> prompt tokens masked with -100) on 120,000 curated STEM
calculations (<calc>...</calc>) featuring both natural word problems and compact
calculator notation, plus textbook concepts, greetings, and STEM refusals.
Saves ~/nspire-llm/checkpoints/sft_en_final.pt.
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

REPO_TRAINER = os.path.expanduser("~/nspire-llm/repo/trainer")
sys.path.insert(0, REPO_TRAINER)

from math_eval import is_strict_ascii, sanitize_ascii, validate_calc_tags  # noqa: E402
from model import LlamaConfig, LlamaModel  # noqa: E402

BASE_DIR = os.path.expanduser("~/nspire-llm")
TOK_JSON = os.path.join(BASE_DIR, "data", "tokenized_en", "tokenizer.json")
INIT_CKPT = os.path.join(BASE_DIR, "checkpoints", "final_wsd.pt")
OUT_CKPT = os.path.join(BASE_DIR, "checkpoints", "sft_en_final.pt")

NUM_EXAMPLES = 120_000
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

SUBSTANCES = [
    ("water (H2O)", "18.015"),
    ("carbon dioxide (CO2)", "44.01"),
    ("sodium chloride (NaCl)", "58.44"),
    ("sulfuric acid (H2SO4)", "98.08"),
    ("glucose (C6H12O6)", "180.16"),
    ("oxygen gas (O2)", "32.00"),
    ("ammonia (NH3)", "17.03"),
    ("calcium carbonate (CaCO3)", "100.09"),
]

CONCEPTS: List[Tuple[List[str], str]] = [
    (["What is Ohm's law?", "Explain Ohm's law.", "State Ohm's law formula.", "ohms law formula"],
     "Ohm's law states that voltage across an ideal resistor equals current times resistance: V = I * R (or I = V / R, R = V / I)."),
    (["What is Kirchhoff's Current Law?", "Explain KCL.", "State Kirchhoff's current rule."],
     "Kirchhoff's Current Law (KCL) states that the sum of currents entering a circuit node equals the sum of currents leaving it, reflecting charge conservation."),
    (["What is Kirchhoff's Voltage Law?", "Explain KVL.", "State Kirchhoff's voltage rule."],
     "Kirchhoff's Voltage Law (KVL) states that the algebraic sum of all voltages around any closed circuit loop is zero, reflecting energy conservation."),
    (["How do series resistors combine?", "What is the formula for resistors in series?"],
     "Resistors in series carry the same current, and their total resistance is the sum of individual resistances: R_total = R1 + R2 + ... + Rn."),
    (["How do parallel resistors combine?", "What is the formula for resistors in parallel?"],
     "Resistors in parallel share the same voltage, and their reciprocals add: 1 / R_eq = 1 / R1 + 1 / R2 + ...; for two resistors, R_eq = (R1 * R2) / (R1 + R2)."),
    (["What is a voltage divider?", "Explain the voltage divider formula."],
     "A resistive voltage divider scales an input voltage Vin across R1 (top) and R2 (bottom) to produce Vout = Vin * R2 / (R1 + R2)."),
    (["What is electrical power?", "Give the formulas for electrical power.", "power formula circuits"],
     "Electrical power is the rate of energy transfer in watts: P = V * I. Using Ohm's law, it also equals P = I^2 * R = V^2 / R."),
    (["What is an RC time constant?", "Explain tau = RC."],
     "The RC time constant tau = R * C (in seconds) is the time for a capacitor voltage to reach ~63.2% of a step change through resistance R."),
    (["What is an RL time constant?", "Explain tau = L/R."],
     "The RL time constant tau = L / R (in seconds) characterizes how fast inductor current rises or decays through resistance R."),
    (["What is capacitive reactance?", "State the formula for Xc."],
     "Capacitive reactance Xc = 1 / (2 * pi * f * C) measures opposition to AC current in ohms and decreases as frequency f increases."),
    (["What is inductive reactance?", "State the formula for XL."],
     "Inductive reactance XL = 2 * pi * f * L measures opposition to AC current in ohms and increases linearly with frequency f."),
    (["What is AC impedance?", "Explain electrical impedance Z."],
     "Impedance Z generalizes resistance to AC circuits by combining resistance R and net reactance X = XL - XC: |Z| = sqrt(R^2 + X^2)."),
    (["What is kinetic energy?", "Give the formula for kinetic energy.", "kinetic energy formula"],
     "Translational kinetic energy is the energy of motion: KE = 0.5 * m * v^2, measured in joules with mass m in kg and speed v in m/s."),
    (["What is gravitational potential energy?", "Give the potential energy formula."],
     "Near Earth's surface, gravitational potential energy is PE = m * g * h, where m is mass (kg), g = 9.81 m/s^2, and h is height (m)."),
    (["State Newton's second law.", "What is Newton's second law of motion?", "Newton second law formula"],
     "Newton's second law states that net force equals mass times acceleration: F = m * a (in newtons, with m in kg and a in m/s^2)."),
    (["What is conservation of momentum?", "Define linear momentum."],
     "Linear momentum is p = m * v (kg*m/s). In a closed system with no external net force, total momentum remains constant during collisions."),
    (["What is mechanical work?", "Give the formula for work in physics."],
     "Mechanical work done by a constant force F along displacement d at angle theta is W = F * d * cos(theta), measured in joules."),
    (["What is the ideal gas law?", "State PV = nRT.", "ideal gas equation"],
     "The ideal gas law relates pressure P (Pa), volume V (m^3), moles n, gas constant R = 8.314 J/(mol*K), and absolute temperature T (K): P * V = n * R * T."),
    (["What is the first law of thermodynamics?", "Explain the first law of thermodynamics."],
     "The first law of thermodynamics expresses energy conservation: delta_U = Q - W, where Q is heat added to the system and W is work done by it."),
    (["What is specific heat capacity?", "Give the heat formula Q = mc delta T."],
     "Heat energy absorbed or released without a phase change is Q = m * c * (T2 - T1), where c is specific heat capacity in J/(kg*K)."),
    (["What is Carnot efficiency?", "State the Carnot efficiency formula."],
     "The maximum theoretical efficiency of a heat engine operating between absolute temperatures Th (hot) and Tc (cold) in kelvin is eta = 1 - Tc / Th."),
    (["What is a mole in chemistry?", "Define molarity."],
     "One mole equals 6.022e23 particles, with n = m / M (mass divided by molar mass). Molarity is concentration in moles of solute per liter of solution: C = n / V."),
    (["What is the dilution equation?", "Explain C1 V1 = C2 V2."],
     "Because solute moles stay constant during dilution, C1 * V1 = C2 * V2 relates initial concentration/volume to final concentration/volume."),
    (["What is the quadratic formula?", "How do you solve ax^2 + bx + c = 0?"],
     "For a*x^2 + b*x + c = 0 (a != 0), discriminant D = b^2 - 4*a*c gives real roots x = (-b +/- sqrt(D)) / (2*a) when D >= 0."),
    (["What is the power rule in calculus?", "How do you differentiate x^n?"],
     "The power rule states that the derivative of x^n with respect to x is n * x^(n - 1) for any real constant n."),
    (["What is the Fundamental Theorem of Calculus?", "Explain definite integration."],
     "If F'(x) = f(x), the Fundamental Theorem of Calculus states that the definite integral of f(x) from a to b equals F(b) - F(a)."),
    (["What is the Pythagorean theorem?", "State the Pythagorean theorem."],
     "In a right triangle with legs a and b and hypotenuse c, the side lengths satisfy a^2 + b^2 = c^2."),
]

GREETINGS: List[Tuple[List[str], str]] = [
    (["hi", "hello", "hey", "hi!", "hello!", "good morning", "greetings"],
     "Hello! Ask me a STEM question in math, physics, chemistry, or electronics."),
    (["help", "what can you do", "what can you do?", "who are you", "who are you?"],
     "I am an offline STEM assistant on TI-Nspire. Ask me about circuits, physics, chemistry, calculus, or algebra."),
]

REFUSAL_TOPICS = [
    "Who won the {year} World Cup?",
    "Who won the {year} Olympic {sport} gold medal?",
    "Who was the president of {country} in {year}?",
    "What is the capital of {country}?",
    "Who wrote {book}?",
    "Who directed the movie {movie}?",
    "Write a poem about {noun}.",
    "Write a short story about {noun}.",
    "Tell me a joke about {noun}.",
    "What is the best recipe for {food}?",
    "What is the weather forecast tomorrow?",
    "Give me dating advice.",
    "Which stock should I buy right now?",
    "Summarize World War II in five sentences.",
    "Who painted the Mona Lisa?",
    "What is your favorite color?",
    "Translate 'good morning' into Spanish.",
    "Recommend a good movie to watch tonight.",
]
REFUSAL_REPLIES = [
    "I am an offline STEM assistant focused on math, physics, chemistry, and electronics, so I cannot help with that topic.",
    "Sorry, I only answer math, physics, chemistry, and engineering questions.",
    "That is outside my STEM scope; ask me a math, physics, chemistry, or electronics question instead.",
]


def _fmt(x: float) -> str:
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer()):
        return str(int(x))
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _pick(rng: random.Random, seq: Sequence[str]) -> str:
    return seq[rng.randrange(len(seq))]


def _kv(rng: random.Random, sym: str, val: str, unit: str = "") -> str:
    """Vary spacing around '=' and between value and unit."""
    eq = _pick(rng, [" = ", "="])
    if unit:
        gap = _pick(rng, [" ", ""])
        return f"{sym}{eq}{val}{gap}{unit}"
    return f"{sym}{eq}{val}"


def _qmark(rng: random.Random, sym: str) -> str:
    return _pick(rng, [f"{sym} = ?", f"{sym}=?", f"{sym} = ??"[:-1]])


def _sep(rng: random.Random) -> str:
    return _pick(rng, [", ", " and ", "; ", " "])


def _join_given(rng: random.Random, items: Sequence[str]) -> str:
    if len(items) == 2:
        return f"{items[0]}{_sep(rng)}{items[1]}"
    s1 = _pick(rng, [", ", "; "])
    s2 = _pick(rng, [", ", ", and ", "; "])
    return f"{items[0]}{s1}{items[1]}{s2}{items[2]}"


def _compact_pair(rng: random.Random, target: str, a: str, b: str) -> str:
    """Produce diverse compact formula queries in both target-first and given-first orders."""
    c_if = _pick(rng, ["if", "when", "for", "with", "given"])
    qm = _qmark(rng, target)
    given = _join_given(rng, [a, b] if rng.random() < 0.5 else [b, a])
    return _pick(rng, [
        f"{qm} {c_if} {given}",
        f"{given}, {qm}",
        f"{given} -> {qm}",
        f"Find {target} {c_if} {given}.",
        f"Calculate {target} {c_if} {given}",
        f"What is {target} {c_if} {given}?",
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


def _num_v(rng: random.Random) -> str:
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


def gen_ohms_law(rng: random.Random) -> Tuple[str, str]:
    mode = rng.choice(["V", "I", "R"])
    u_r = rng.choice(["ohm", "ohms"])
    u_i = rng.choice(["A", "amp", "amps"])
    if mode == "V":
        r = _num_r(rng, 1000)
        sub = rng.random()
        if sub < 0.20:
            ima = str(rng.choice([5, 10, 20, 25, 50, 100, 150, 250, 500]))
            q = _pick(rng, [
                _compact_pair(rng, "V", _kv(rng, "R", r, u_r), _kv(rng, "I", ima, "mA")),
                f"A {ima} mA current flows through a {r} ohm resistor. Find the voltage.",
                f"Find voltage V when R = {r} ohm and I = {ima} mA.",
            ])
            a = f"Convert {ima} mA = {ima} / 1000 A. By Ohm's law, V = I * R = <calc>({ima} / 1000) * {r}</calc> V."
        elif sub < 0.38:
            rk = _fmt(rng.choice([1, 1.5, 2.2, 3.3, 4.7, 10]))
            ia = _num_i(rng)
            q = _pick(rng, [
                _compact_pair(rng, "V", _kv(rng, "R", rk, "kohm"), _kv(rng, "I", ia, u_i)),
                f"Find voltage across a {rk} kohm resistor carrying {ia} A.",
            ])
            a = f"Convert {rk} kohm = {rk} * 1000 ohm. By Ohm's law, V = I * R = <calc>{ia} * ({rk} * 1000)</calc> V."
        else:
            ia = _num_i(rng)
            q = _pick(rng, [
                _compact_pair(rng, "V", _kv(rng, "R", r, u_r), _kv(rng, "I", ia, u_i)),
                _compact_pair(rng, "V", _kv(rng, "R", r, u_r), _kv(rng, "I", ia, "A")),
                f"A {ia} A current passes through a {r} ohm resistor. Calculate the voltage.",
                f"Calculate voltage across {r} {u_r} with current {ia} {u_i}.",
            ])
            a = f"By Ohm's law, V = I * R = <calc>{ia} * {r}</calc> V."
        return q, a

    if mode == "I":
        v = _num_v(rng)
        if rng.random() < 0.25:
            rk = _fmt(rng.choice([1, 1.5, 2.2, 3.3, 4.7, 6.8, 10]))
            q = _pick(rng, [
                _compact_pair(rng, "I", _kv(rng, "V", v, "V"), _kv(rng, "R", rk, "kohm")),
                f"A {v} V source drives a {rk} kohm resistor. Find current in A.",
                f"Calculate current through {rk} kohm at {v} V.",
            ])
            a = f"Convert {rk} kohm = {rk} * 1000 ohm. By Ohm's law, I = V / R = <calc>{v} / ({rk} * 1000)</calc> A."
        else:
            r = _num_r(rng, 1000)
            q = _pick(rng, [
                _compact_pair(rng, "I", _kv(rng, "V", v, "V"), _kv(rng, "R", r, u_r)),
                _compact_pair(rng, "I", _kv(rng, "U", v, "V"), _kv(rng, "R", r, "ohm")),
                f"A {r} ohm resistor is connected across {v} V. Find the current.",
                f"{v} V across a {r} ohm resistor gives what current?",
                f"Find current for {v}V and {r} ohm.",
            ])
            a = f"By Ohm's law, I = V / R = <calc>{v} / {r}</calc> A."
        return q, a

    v = _num_v(rng)
    ia = _num_i(rng)
    q = _pick(rng, [
        _compact_pair(rng, "R", _kv(rng, "V", v, "V"), _kv(rng, "I", ia, u_i)),
        f"A load draws {ia} A at {v} V. Find its resistance.",
        f"What resistance draws {ia} A from a {v} V source?",
    ])
    a = f"By Ohm's law, R = V / I = <calc>{v} / {ia}</calc> ohm."
    return q, a


def gen_power(rng: random.Random) -> Tuple[str, str]:
    sub = rng.choices(["vi", "vi_ma", "i2r", "v2r", "inv_i", "inv_v"], weights=[38, 10, 20, 18, 7, 7])[0]
    u_i = rng.choice(["A", "amp", "amps"])
    u_r = rng.choice(["ohm", "ohms"])

    if sub == "vi":
        v, i = _num_v(rng), _num_i(rng)
        q = _pick(rng, [
            _compact_pair(rng, "P", _kv(rng, "V", v, "V"), _kv(rng, "I", i, u_i)),
            _compact_pair(rng, "P", _kv(rng, "V", v, "V"), _kv(rng, "I", i, "A")),
            f"What is power if V={v}V and I={i}A?",
            f"What is the electrical power when V = {v} V and I = {i} A?",
            f"Calculate electrical power for V = {v} V and I = {i} A.",
            f"Find power P for {v} V and {i} A.",
            f"A circuit runs at {v} V and draws {i} A. Find electrical power.",
            f"A {v} V source supplies {i} A. Compute power P in watts.",
        ])
        a = f"Power P = V * I = <calc>{v} * {i}</calc> W."
    elif sub == "vi_ma":
        v = _num_v(rng)
        ima = str(rng.choice([10, 20, 50, 100, 200, 250, 500, 750]))
        q = _pick(rng, [
            _compact_pair(rng, "P", _kv(rng, "V", v, "V"), _kv(rng, "I", ima, "mA")),
            f"A device draws {ima} mA at {v} V. Find power in watts.",
        ])
        a = f"Convert {ima} mA = {ima} / 1000 A. Power P = V * I = <calc>{v} * ({ima} / 1000)</calc> W."
    elif sub == "i2r":
        i, r = _num_i(rng), _num_r(rng, 500)
        q = _pick(rng, [
            _compact_pair(rng, "P", _kv(rng, "I", i, u_i), _kv(rng, "R", r, u_r)),
            f"Find power dissipated in a {r} ohm resistor carrying {i} A.",
            f"What power is lost in R = {r} ohm with current {i} A?",
        ])
        a = f"Power P = I^2 * R = <calc>{i}^2 * {r}</calc> W."
    elif sub == "v2r":
        v, r = _num_v(rng), _num_r(rng, 500)
        q = _pick(rng, [
            _compact_pair(rng, "P", _kv(rng, "V", v, "V"), _kv(rng, "R", r, u_r)),
            f"A {r} ohm resistor is connected across {v} V. Find dissipated power.",
            f"Calculate power P across a {r} ohm load at {v} V.",
        ])
        a = f"Power P = V^2 / R = <calc>{v}^2 / {r}</calc> W."
    elif sub == "inv_i":
        p, v = _num_p(rng), _num_v(rng)
        q = _pick(rng, [
            _compact_pair(rng, "I", _kv(rng, "P", p, "W"), _kv(rng, "V", v, "V")),
            f"A {p} W load runs at {v} V. Find the current.",
        ])
        a = f"Since P = V * I, current I = P / V = <calc>{p} / {v}</calc> A."
    else:
        p, i = _num_p(rng), _num_i(rng)
        q = _pick(rng, [
            _compact_pair(rng, "V", _kv(rng, "P", p, "W"), _kv(rng, "I", i, u_i)),
            f"A circuit uses {p} W at {i} A. Find voltage V.",
        ])
        a = f"Since P = V * I, voltage V = P / I = <calc>{p} / {i}</calc> V."
    return q, a


def gen_circuits(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["series", "parallel", "divider", "kvl", "kcl", "rc_rl", "ac"])
    if kind == "series":
        v = _num_v(rng)
        r1, r2 = _num_r(rng, 1500), _num_r(rng, 1500)
        if rng.random() < 0.35:
            q = _pick(rng, [
                f"{_kv(rng, 'R1', r1, 'ohm')}, {_kv(rng, 'R2', r2, 'ohm')} in series, R_total = ?",
                f"Find total series resistance of {r1} ohm and {r2} ohm.",
            ])
            a = f"Series resistance R = <calc>{r1} + {r2}</calc> ohm."
        else:
            q = _pick(rng, [
                f"A {v} V source feeds {r1} ohm and {r2} ohm resistors in series. Find total R and current.",
                f"Series circuit: {_kv(rng, 'Vin', v, 'V')}, {_kv(rng, 'R1', r1, 'ohm')}, {_kv(rng, 'R2', r2, 'ohm')}. Find current I.",
                f"I = ? for {v} V across {r1} ohm and {r2} ohm in series",
            ])
            a = f"Series resistance R = <calc>{r1} + {r2}</calc> ohm. Current I = V / R = <calc>{v} / ({r1} + {r2})</calc> A."
    elif kind == "parallel":
        r1, r2 = _num_r(rng, 1000), _num_r(rng, 1000)
        q = _pick(rng, [
            f"Two resistors of {r1} ohm and {r2} ohm are in parallel. Find equivalent resistance.",
            f"Find Req for {_kv(rng, 'R1', r1, 'ohm')} and {_kv(rng, 'R2', r2, 'ohm')} in parallel.",
            f"Req = ? if {_kv(rng, 'R1', r1, 'ohm')}, {_kv(rng, 'R2', r2, 'ohm')} in parallel",
        ])
        a = f"Parallel resistance Req = (R1 * R2) / (R1 + R2) = <calc>({r1} * {r2}) / ({r1} + {r2})</calc> ohm."
    elif kind == "divider":
        vin = _num_v(rng)
        if rng.random() < 0.5:
            r1k = _fmt(rng.choice([1, 1.5, 2, 2.2, 3.3, 4.7, 10]))
            r2k = _fmt(rng.choice([1, 1.5, 2, 2.2, 3.3, 4.7, 10]))
            q = _pick(rng, [
                f"A voltage divider has Vin = {vin} V, R1 = {r1k} kohm, and R2 = {r2k} kohm. Find Vout.",
                f"Voltage divider with {_kv(rng, 'Vin', vin, 'V')}, {_kv(rng, 'R1', r1k, 'kohm')}, {_kv(rng, 'R2', r2k, 'kohm')}. Compute Vout.",
                f"Vout = ? if {_kv(rng, 'Vin', vin, 'V')}, {_kv(rng, 'R1', r1k, 'kohm')}, {_kv(rng, 'R2', r2k, 'kohm')}",
            ])
            a = (
                f"Convert to ohms: R1 = {r1k} * 1000, R2 = {r2k} * 1000. "
                f"Vout = Vin * R2 / (R1 + R2) = <calc>{vin} * ({r2k} * 1000) / ({r1k} * 1000 + {r2k} * 1000)</calc> V."
            )
        else:
            r1, r2 = _num_r(rng, 2200), _num_r(rng, 2200)
            q = _pick(rng, [
                f"A voltage divider has Vin = {vin} V, R1 = {r1} ohm, and R2 = {r2} ohm. Find Vout.",
                f"Vout = ? for divider {_kv(rng, 'Vin', vin, 'V')}, {_kv(rng, 'R1', r1, 'ohm')}, {_kv(rng, 'R2', r2, 'ohm')}",
            ])
            a = f"Vout = Vin * R2 / (R1 + R2) = <calc>{vin} * {r2} / ({r1} + {r2})</calc> V."
    elif kind == "kvl":
        vs = rng.randint(10, 30)
        v1 = rng.randint(2, vs - 2)
        q = _pick(rng, [
            f"In a closed loop, a {vs} V source feeds two resistors; R1 drops {v1} V. Using KVL, find V2.",
            f"KVL loop: {_kv(rng, 'Vs', vs, 'V')}, {_kv(rng, 'V1', v1, 'V')}. Find V2.",
        ])
        a = f"By KVL, Vs - V1 - V2 = 0, so V2 = <calc>{vs} - {v1}</calc> V."
    elif kind == "kcl":
        i1 = _fmt(round(rng.uniform(0.5, 5.0), 1))
        i2 = _fmt(round(rng.uniform(0.5, 5.0), 1))
        q = _pick(rng, [
            f"Two currents of {i1} A and {i2} A enter a node and one wire leaves it. By KCL, find the outgoing current.",
            f"KCL node: {i1} A and {i2} A enter; find outgoing current.",
        ])
        a = f"By KCL, total outgoing current equals incoming sum: I_out = <calc>{i1} + {i2}</calc> A."
    elif kind == "rc_rl":
        if rng.random() < 0.6:
            rk = _fmt(rng.choice([1, 2.2, 4.7, 10, 22, 47]))
            cuf = _fmt(rng.choice([1, 2.2, 4.7, 10, 47, 100]))
            q = _pick(rng, [
                f"An RC circuit has R = {rk} kohm and C = {cuf} uF. Find time constant tau in seconds.",
                _compact_pair(rng, "tau", _kv(rng, "R", rk, "kohm"), _kv(rng, "C", cuf, "uF")),
            ])
            a = f"In base units, R = {rk}*1000 ohm and C = {cuf}/1000000 F. tau = R * C = <calc>{rk} * 1000 * {cuf} / 1000000</calc> s."
        else:
            lmh = _fmt(rng.choice([1, 2.2, 4.7, 10, 22, 47, 100]))
            r = _num_r(rng, 470)
            q = _pick(rng, [
                f"An RL circuit has L = {lmh} mH and R = {r} ohm. Find time constant tau in seconds.",
                _compact_pair(rng, "tau", _kv(rng, "L", lmh, "mH"), _kv(rng, "R", r, "ohm")),
            ])
            a = f"Convert L = {lmh} / 1000 H. Time constant tau = L / R = <calc>({lmh} / 1000) / {r}</calc> s."
    else:
        f = rng.choice([50, 60, 100, 500, 1000, 5000])
        if rng.random() < 0.5:
            cuf = _fmt(rng.choice([1, 2.2, 4.7, 10, 47, 100]))
            q = _pick(rng, [
                f"Find capacitive reactance Xc of a {cuf} uF capacitor at {f} Hz.",
                _compact_pair(rng, "Xc", _kv(rng, "C", cuf, "uF"), _kv(rng, "f", f, "Hz")),
            ])
            a = f"Xc = 1 / (2 * pi * f * C) = <calc>1000000 / (2 * {PI_STR} * {f} * {cuf})</calc> ohm."
        else:
            lmh = _fmt(rng.choice([1, 2.2, 4.7, 10, 22, 47, 100]))
            q = _pick(rng, [
                f"Find inductive reactance XL of a {lmh} mH inductor at {f} Hz.",
                _compact_pair(rng, "XL", _kv(rng, "L", lmh, "mH"), _kv(rng, "f", f, "Hz")),
            ])
            a = f"XL = 2 * pi * f * L = <calc>2 * {PI_STR} * {f} * ({lmh} / 1000)</calc> ohm."
    return q, a


def gen_mechanics(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["ke_si", "ke_conv", "pe", "fma", "work", "kinematics", "momentum"])
    if kind == "ke_si":
        m = _fmt(rng.choice([0.5, 1, 2, 3, 4, 5, 10, 12, 20, 50]))
        v = _fmt(rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15, 20]))
        q = _pick(rng, [
            _compact_pair(rng, "KE", _kv(rng, "m", m, "kg"), _kv(rng, "v", v, "m/s")),
            f"Find the kinetic energy of a {m} kg object moving at {v} m/s.",
        ])
        a = f"Kinetic energy KE = 0.5 * m * v^2 = <calc>0.5 * {m} * {v}^2</calc> J."
    elif kind == "ke_conv":
        mg = rng.choice([100, 200, 250, 400, 500, 750, 800, 1200, 1500])
        vkmh = rng.choice([18, 36, 54, 72, 90, 108, 126, 144])
        q = _pick(rng, [
            f"Find the kinetic energy of a {mg} g ball moving at {vkmh} km/h.",
            f"A {mg} g mass travels at {vkmh} km/h. Compute its kinetic energy in joules.",
            _compact_pair(rng, "KE", _kv(rng, "m", mg, "g"), _kv(rng, "v", vkmh, "km/h")),
        ])
        a = (
            f"Convert m = {mg} / 1000 kg and v = {vkmh} / 3.6 m/s. "
            f"KE = 0.5 * m * v^2 = <calc>0.5 * ({mg} / 1000) * ({vkmh} / 3.6)^2</calc> J."
        )
    elif kind == "pe":
        m = str(rng.randint(1, 50))
        if rng.random() < 0.4:
            hcm = rng.choice([50, 100, 150, 200, 250, 500])
            q = _pick(rng, [
                f"Find the potential energy of a {m} kg mass lifted {hcm} cm.",
                _compact_pair(rng, "PE", _kv(rng, "m", m, "kg"), _kv(rng, "h", hcm, "cm")),
            ])
            a = f"Convert h = {hcm} / 100 m. PE = m * g * h = <calc>{m} * 9.81 * ({hcm} / 100)</calc> J."
        else:
            h = str(rng.randint(1, 40))
            q = _pick(rng, [
                f"Find the gravitational potential energy of a {m} kg object at height {h} m.",
                _compact_pair(rng, "PE", _kv(rng, "m", m, "kg"), _kv(rng, "h", h, "m")),
            ])
            a = f"PE = m * g * h = <calc>{m} * 9.81 * {h}</calc> J."
    elif kind == "fma":
        m = _fmt(rng.choice([0.5, 2, 5, 10, 12, 25, rng.randint(2, 40)]))
        acc = _fmt(rng.choice([1.5, 2, 3, 4, 5, 9.81]))
        q = _pick(rng, [
            _compact_pair(rng, "F", _kv(rng, "m", m, "kg"), _kv(rng, "a", acc, "m/s^2")),
            f"A {m} kg block accelerates at {acc} m/s^2. Find the net force.",
        ])
        a = f"By Newton's second law, F = m * a = <calc>{m} * {acc}</calc> N."
    elif kind == "work":
        f_val = str(rng.randint(5, 200))
        d = str(rng.randint(2, 50))
        q = _pick(rng, [
            _compact_pair(rng, "W", _kv(rng, "F", f_val, "N"), _kv(rng, "d", d, "m")),
            f"A constant force of {f_val} N pushes an object {d} m along the direction of motion. Find the work done.",
        ])
        a = f"Work W = F * d = <calc>{f_val} * {d}</calc> J."
    elif kind == "momentum":
        m = _fmt(rng.choice([1, 2, 4, 5, 8, 10, 20]))
        v = _fmt(rng.choice([2, 3, 5, 8, 10, 15, 25]))
        q = _pick(rng, [
            _compact_pair(rng, "p", _kv(rng, "m", m, "kg"), _kv(rng, "v", v, "m/s")),
            f"Find the linear momentum of a {m} kg cart moving at {v} m/s.",
        ])
        a = f"Momentum p = m * v = <calc>{m} * {v}</calc> kg*m/s."
    else:
        v0 = rng.randint(0, 20)
        acc = _fmt(rng.choice([1, 2, 2.5, 3, 4, 5, 9.81]))
        t = rng.randint(2, 12)
        q = _pick(rng, [
            f"An object starts at {v0} m/s with acceleration {acc} m/s^2 for {t} s. Find the distance traveled.",
            f"d = ? if {_join_given(rng, [_kv(rng, 'v0', str(v0), 'm/s'), _kv(rng, 'a', acc, 'm/s^2'), _kv(rng, 't', str(t), 's')])}",
        ])
        a = f"Distance d = v0*t + 0.5*a*t^2 = <calc>{v0} * {t} + 0.5 * {acc} * {t}^2</calc> m."
    return q, a


def gen_thermo(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["ideal_gas", "heat", "carnot", "temp"])
    if kind == "ideal_gas":
        n = _fmt(rng.choice([0.5, 1, 2, 3, 4, 5]))
        tc = rng.choice([0, 20, 25, 27, 50, 100])
        vl = rng.choice([2, 5, 10, 20, 25, 50])
        q = _pick(rng, [
            f"Find the pressure in Pa of {n} mol of an ideal gas in {vl} L at {tc} C.",
            f"Ideal gas: {_join_given(rng, [_kv(rng, 'n', n, 'mol'), _kv(rng, 'V', str(vl), 'L'), _kv(rng, 'T', str(tc), 'C')])}. P = ?",
        ])
        a = (
            f"Convert V = {vl} / 1000 m^3 and T = {tc} + 273.15 K. "
            f"P = n * R * T / V = <calc>{n} * 8.314 * ({tc} + 273.15) / ({vl} / 1000)</calc> Pa."
        )
    elif kind == "heat":
        mg = rng.choice([100, 200, 250, 500, 1000, 2000])
        t1 = rng.randint(10, 30)
        t2 = t1 + rng.randint(10, 70)
        q = _pick(rng, [
            f"How much heat raises {mg} g of water (c = 4184 J/kg*K) from {t1} C to {t2} C?",
            f"Find heat Q for {mg} g water warmed from {t1} C to {t2} C.",
        ])
        a = f"Convert m = {mg} / 1000 kg. Q = m * c * (T2 - T1) = <calc>({mg} / 1000) * 4184 * ({t2} - {t1})</calc> J."
    elif kind == "carnot":
        tc = rng.choice([250, 280, 300, 320, 350])
        th = tc + rng.choice([150, 200, 300, 450, 600])
        q = _pick(rng, [
            f"A Carnot engine operates between {tc} K and {th} K. Find its maximum efficiency.",
            f"Carnot efficiency if {_kv(rng, 'Tc', str(tc), 'K')} and {_kv(rng, 'Th', str(th), 'K')}?",
        ])
        a = f"Carnot efficiency eta = 1 - Tc / Th = <calc>1 - {tc} / {th}</calc>."
    else:
        tc = rng.randint(-40, 200)
        if rng.random() < 0.5:
            q = _pick(rng, [f"Convert {tc} C to kelvin.", f"T = {tc} C to K"])
            a = f"T(K) = T(C) + 273.15 = <calc>{tc} + 273.15</calc> K."
        else:
            q = _pick(rng, [f"Convert {tc} C to Fahrenheit.", f"T = {tc} C to F"])
            a = f"T(F) = 1.8 * T(C) + 32 = <calc>1.8 * {tc} + 32</calc> F."
    return q, a


def gen_chemistry(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["moles", "mass", "molarity", "dilution"])
    name, mm = rng.choice(SUBSTANCES)
    if kind == "moles":
        if rng.random() < 0.35:
            mg = rng.choice([100, 250, 500, 1200, 2500])
            q = f"How many moles are in {mg} mg of {name} (M = {mm} g/mol)?"
            a = f"Convert m = {mg} / 1000 g. Moles n = m / M = <calc>({mg} / 1000) / {mm}</calc> mol."
        else:
            g = _fmt(rng.choice([2, 5, 10, 18, 25, 44, 50, 100]))
            q = _pick(rng, [
                f"Calculate the number of moles in {g} g of {name} (M = {mm} g/mol).",
                f"n = ? for {g} g of {name} with molar mass M = {mm} g/mol.",
            ])
            a = f"Moles n = m / M = <calc>{g} / {mm}</calc> mol."
    elif kind == "mass":
        n = _fmt(rng.choice([0.1, 0.25, 0.5, 1.5, 2, 3]))
        q = f"Find the mass in grams of {n} mol of {name} (M = {mm} g/mol)."
        a = f"Mass m = n * M = <calc>{n} * {mm}</calc> g."
    elif kind == "molarity":
        n = _fmt(rng.choice([0.05, 0.1, 0.2, 0.25, 0.5, 1.2, 2]))
        vml = rng.choice([50, 100, 200, 250, 500, 750, 1000])
        q = _pick(rng, [
            f"Find the molarity of {n} mol of solute dissolved in {vml} mL of solution.",
            f"Molarity C = ? if n = {n} mol and V = {vml} mL.",
        ])
        a = f"Convert V = {vml} / 1000 L. Molarity C = n / V = <calc>{n} / ({vml} / 1000)</calc> M."
    else:
        c1 = _fmt(rng.choice([0.5, 1, 2, 4, 6, 10]))
        v1 = rng.choice([10, 20, 25, 50, 100])
        v2 = v1 + rng.choice([100, 150, 200, 400, 450])
        q = _pick(rng, [
            f"Diluting {v1} mL of a {c1} M solution to {v2} mL gives what final molarity?",
            f"C2 = ? if C1 = {c1} M, V1 = {v1} mL, V2 = {v2} mL",
        ])
        a = f"By C1 * V1 = C2 * V2, C2 = <calc>{c1} * {v1} / {v2}</calc> M."
    return q, a


def gen_math_calc(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["linear", "quad", "deriv", "integral", "si", "arith"])
    if kind == "linear":
        a_c = rng.randint(2, 12)
        b_c = rng.randint(1, 25)
        c_v = rng.randint(-20, 60)
        if rng.random() < 0.5:
            q = _pick(rng, [
                f"Solve for x: {a_c}x + {b_c} = {c_v}.",
                f"Solve {a_c}x + {b_c} = {c_v}",
                f"Find x if {a_c}x + {b_c} = {c_v}.",
            ])
            a = f"Isolate {a_c}x = <calc>{c_v} - {b_c}</calc>. Then x = <calc>({c_v} - {b_c}) / {a_c}</calc>."
        else:
            q = _pick(rng, [
                f"Solve for x: {a_c}x - {b_c} = {c_v}.",
                f"Solve {a_c}x - {b_c} = {c_v}",
                f"Find x if {a_c}x - {b_c} = {c_v}.",
            ])
            a = f"Isolate {a_c}x = <calc>{c_v} + {b_c}</calc>. Then x = <calc>({c_v} + {b_c}) / {a_c}</calc>."
    elif kind == "quad":
        r1, r2 = rng.randint(-6, 6), rng.randint(-6, 6)
        b_c = -(r1 + r2)
        c_c = r1 * r2
        b_s = f"+ {b_c}x" if b_c >= 0 else f"- {abs(b_c)}x"
        c_s = f"+ {c_c}" if c_c >= 0 else f"- {abs(c_c)}"
        b_ex = f"({b_c})" if b_c < 0 else str(b_c)
        c_ex = f"({c_c})" if c_c < 0 else str(c_c)
        disc = f"{b_ex}^2 - 4 * 1 * {c_ex}"
        q = _pick(rng, [
            f"Find the real roots of x^2 {b_s} {c_s} = 0.",
            f"Solve x^2 {b_s} {c_s} = 0",
        ])
        if r1 == r2:
            a = f"Discriminant D = <calc>{disc}</calc>. Double root x = <calc>{-b_c} / 2</calc>."
        else:
            a = (
                f"D = <calc>{disc}</calc>. "
                f"Roots: x1 = <calc>({-b_c} + ({disc})^0.5) / 2</calc>, "
                f"x2 = <calc>({-b_c} - ({disc})^0.5) / 2</calc>."
            )
    elif kind == "deriv":
        a_c = rng.randint(1, 6)
        n_p = rng.randint(2, 4)
        b_c = rng.randint(1, 10)
        x0 = rng.randint(1, 5)
        q = _pick(rng, [
            f"Let f(x) = {a_c}x^{n_p} + {b_c}x. Find f'({x0}).",
            f"For f(x) = {a_c}x^{n_p} + {b_c}x, evaluate derivative at x = {x0}.",
        ])
        a = f"By the power rule, f'(x) = {a_c * n_p}x^{n_p - 1} + {b_c}. At x = {x0}, f'({x0}) = <calc>{a_c} * {n_p} * {x0}^{n_p - 1} + {b_c}</calc>."
    elif kind == "integral":
        a_c = rng.choice([2, 3, 4, 6])
        b_val = rng.randint(1, 4)
        q = _pick(rng, [
            f"Evaluate the definite integral of {a_c}x from x = 0 to x = {b_val}.",
            f"Integrate {a_c}x from 0 to {b_val}.",
        ])
        a = f"An antiderivative of {a_c}x is 0.5 * {a_c} * x^2. From 0 to {b_val}, the value is <calc>0.5 * {a_c} * {b_val}^2</calc>."
    elif kind == "si":
        conv = rng.choice([
            ("mA", "A", "/ 1000", str(rng.randint(10, 2000))),
            ("kohm", "ohm", "* 1000", _fmt(rng.choice([1, 2.2, 4.7, 10, 47]))),
            ("uF", "nF", "* 1000", _fmt(rng.choice([0.1, 0.47, 1, 4.7, 10]))),
            ("km/h", "m/s", "/ 3.6", str(rng.choice([18, 36, 54, 72, 90, 108]))),
        ])
        su, du, op, val = conv
        q = _pick(rng, [f"Convert {val} {su} to {du}.", f"{val} {su} in {du}?"])
        a = f"{val} {su} = <calc>{val} {op}</calc> {du}."
    else:
        x1 = rng.randint(2, 50)
        x2 = rng.randint(2, 25)
        op = rng.choice(["+", "-", "*", "/"])
        expr = f"{x1} {op} {x2}"
        q = _pick(rng, [f"What is {expr}?", f"Calculate {expr}", f"{expr} = ?"])
        a = f"Result: <calc>{expr}</calc>."
    return q, a


def gen_concept(rng: random.Random) -> Tuple[str, str]:
    qs, ans = CONCEPTS[rng.randrange(len(CONCEPTS))]
    return _pick(rng, qs), ans


def gen_greeting(rng: random.Random) -> Tuple[str, str]:
    qs, ans = GREETINGS[rng.randrange(len(GREETINGS))]
    return _pick(rng, qs), ans


def gen_refusal(rng: random.Random) -> Tuple[str, str]:
    tmpl = _pick(rng, REFUSAL_TOPICS)
    q = tmpl.format(
        year=rng.choice([1969, 1986, 1994, 1998, 2002, 2010, 2014, 2018, 2022, 2026]),
        sport=rng.choice(["100m", "swimming", "basketball", "soccer", "tennis"]),
        country=rng.choice(["France", "Brazil", "Japan", "Canada", "Italy", "Germany", "Egypt", "Spain"]),
        book=rng.choice(["1984", "Hamlet", "The Odyssey", "Dune", "Pride and Prejudice"]),
        movie=rng.choice(["Inception", "Titanic", "The Matrix", "Interstellar", "Gladiator"]),
        noun=rng.choice(["cats", "rain", "oceans", "coffee", "monday mornings", "dragons"]),
        food=rng.choice(["pizza", "pancakes", "pasta", "lasagna", "chocolate cake"]),
    )
    return q, _pick(rng, REFUSAL_REPLIES)


POOL: List[Tuple[int, Callable[[random.Random], Tuple[str, str]], bool]] = [
    (15, gen_ohms_law, True),
    (14, gen_power, True),
    (18, gen_circuits, True),
    (12, gen_mechanics, True),
    (8, gen_thermo, True),
    (8, gen_chemistry, True),
    (8, gen_math_calc, True),
    (10, gen_concept, False),
    (2, gen_greeting, False),
    (5, gen_refusal, False),
]


def build_dataset(tok: Tokenizer, num_examples: int, seed: int) -> List[Tuple[List[int], List[int]]]:
    rng = random.Random(seed)
    weighted: List[Tuple[Callable[[random.Random], Tuple[str, str]], bool]] = []
    for w, fn, req in POOL:
        weighted.extend([(fn, req)] * w)

    bos_id = tok.token_to_id("<bos>")
    eos_id = tok.token_to_id("<eos>")

    examples: List[Tuple[List[int], List[int]]] = []
    calc_count = 0
    for i in range(num_examples):
        fn, req_calc = weighted[rng.randrange(len(weighted))]
        q_raw, a_raw = fn(rng)
        q = sanitize_ascii(q_raw)
        a = sanitize_ascii(a_raw)
        assert is_strict_ascii(q) and is_strict_ascii(a), f"Non-ASCII in SFT example {i}"

        checks = validate_calc_tags(a)
        if req_calc:
            assert checks and all(err == 0 for _, _, err in checks), f"Bad <calc> in {a!r}"
            calc_count += len(checks)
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

    print(
        f"[Dataset] Built {len(examples):,} SFT examples ({calc_count:,} verified <calc> tags, 0 errors)",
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
        raise RuntimeError("CUDA required for SFT")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tok = Tokenizer.from_file(TOK_JSON)
    pad_id = tok.token_to_id("<pad>")

    examples = build_dataset(tok, NUM_EXAMPLES, seed=777)
    val_cut = int(0.98 * len(examples))
    train_data = examples[:val_cut]
    val_data = examples[val_cut:]
    print(f"[Split] train={len(train_data):,}, val={len(val_data):,}", flush=True)

    ckpt = torch.load(INIT_CKPT, map_location=device, weights_only=False)
    cfg = LlamaConfig(**ckpt["config"])
    model = LlamaModel(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    print(
        f"[Init] Loaded {INIT_CKPT} (step={ckpt['step']}, val_loss={ckpt['val_loss']:.4f})",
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

    rng = np.random.default_rng(123)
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
                f"step {cur:4d}/{TOTAL_STEPS} | sft_loss {avg:.4f} | lr {lr:.2e} | {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

        if cur % EVAL_INTERVAL == 0 or cur == TOTAL_STEPS:
            val_loss = eval_val(model, val_data, pad_id, device)
            mark = ""
            if val_loss < best_val:
                best_val = val_loss
                mark = " [best]"
            print(f"[EVAL] step {cur:4d} | val_loss {val_loss:.4f} | best {best_val:.4f}{mark}", flush=True)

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
    print(f"[DONE] Saved Stage 2 SFT checkpoint -> {OUT_CKPT}", flush=True)


if __name__ == "__main__":
    main()
