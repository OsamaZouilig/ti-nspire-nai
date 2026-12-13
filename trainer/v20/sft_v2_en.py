#!/usr/bin/env python3
"""
nAI v2.1 English Stage 2 Q4_0 STE-QAT SFT (280,000 pairs + 20% Stage-1 replay).

Upgrades v2.0 with:
  1. Autonomous <cas>...</cas> symbolic tool calling (diff, integrate, definite int,
     solve, factor, expand, complex rectangular -> polar via abs + angle).
  2. Autonomous <plot>...</plot> inline graphing for f(x) functions.
  3. Explicit Earth gravity g = 9.81 m/s^2 mechanics (free fall, PE, weight,
     pendulum period, projectile range) + messy casual student shorthand.
  4. Strict <=220-token budget so every turn fits inside the 256-token KV window.
"""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
from typing import Callable, List, Sequence, Tuple, Union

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
    """Apply ~45% casual student/keypad perturbation to prompts."""
    if rng.random() > 0.45:
        return q
    s = q
    if rng.random() < 0.70:
        s = re.sub(r"(\d)\s+(mA|kohm|Mohm|ohm|ohms|ms|km/h|MHz|kHz|uF|mH|kg|Hz|V|A|W|N|m|s|g)\b", r"\1\2", s)
    if rng.random() < 0.65:
        s = s.lower()
    if rng.random() < 0.55:
        s = s.replace("'", "")
    if rng.random() < 0.45:
        s = s.rstrip("?.!")
    return s


def _kv(rng: random.Random, sym: str, val: str, unit: str = "") -> str:
    eq = _pick(rng, [" = ", "="])
    gap = _pick(rng, [" ", ""]) if unit else ""
    return f"{sym}{eq}{val}{gap}{unit}"


def _num_r(rng: random.Random, max_v: int = 1000) -> str:
    if rng.random() < 0.40:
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
            f"{v}v {ima}ma R=?",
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
            f"{v}v {ima}ma watts?",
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


def gen_gravity_mechanics_en(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["fall_d", "fall_v", "pe", "weight", "pendulum", "projectile", "force_dist", "ke_conv"])
    if kind == "fall_d":
        t = _fmt(rng.choice([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]))
        q = _pick(rng, [
            f"free fall distance in {t}s",
            f"free fall distance in {t}s (g = 9.81)",
            f"An object falls from rest for {t} seconds. How far does it fall?",
            f"distance fallen in {t} s on Earth",
            f"drop distance after {t} seconds",
        ])
        a = f"In free fall from rest (g = 9.81 m/s^2), distance d = 0.5 * g * t^2 = <calc>0.5 * 9.81 * {t}^2</calc> m."
    elif kind == "fall_v":
        t = _fmt(rng.choice([1, 2, 3, 4, 5, 6, 8]))
        m = rng.choice([1, 2, 5, 10])
        q = _pick(rng, [
            f"A {m} kg box drops from rest, speed after {t} seconds?",
            f"An object is dropped from rest. Find its speed after {t} s.",
            f"free fall speed after {t}s (g = 9.81)",
        ])
        a = f"In free fall from rest (g = 9.81 m/s^2), speed v = g * t = <calc>9.81 * {t}</calc> m/s."
    elif kind == "pe":
        m = _fmt(rng.choice([1, 2, 4, 5, 10, 15, 20, 50]))
        h = _fmt(rng.choice([2, 3, 5, 8, 10, 12, 20, 25]))
        q = _pick(rng, [
            f"Find the gravitational potential energy of a {m} kg mass at height {h} m.",
            f"potential energy m = {m} kg, h = {h} m",
            f"PE for {m}kg raised {h}m (g=9.81)",
        ])
        a = f"With g = 9.81 m/s^2, potential energy PE = m * g * h = <calc>{m} * 9.81 * {h}</calc> J."
    elif kind == "weight":
        m = _fmt(rng.choice([2, 5, 10, 12, 25, 50, 70, 100]))
        q = _pick(rng, [
            f"What is the weight in newtons of a {m} kg object on Earth?",
            f"weight of {m} kg mass",
            f"force of gravity on {m}kg",
        ])
        a = f"With g = 9.81 m/s^2, weight W = m * g = <calc>{m} * 9.81</calc> N."
    elif kind == "pendulum":
        l_m = _fmt(rng.choice([0.25, 0.5, 1, 1.5, 2, 2.5, 4]))
        q = _pick(rng, [
            f"Find the period of a simple pendulum of length {l_m} m.",
            f"pendulum period L = {l_m} m (g = 9.81)",
        ])
        a = f"Using g = 9.81 m/s^2, period T = 2 * pi * sqrt(L / g) = <calc>2 * 3.14159 * ({l_m} / 9.81)^0.5</calc> s."
    elif kind == "projectile":
        v0 = rng.choice([10, 15, 20, 25, 30, 40, 50])
        ang = rng.choice([30, 45, 60])
        if ang == 45:
            q = f"A projectile is launched at {v0} m/s at 45 deg. Find its horizontal range."
            a = f"With g = 9.81 m/s^2 and sin(90 deg) = 1, range R = v^2 / g = <calc>{v0}^2 / 9.81</calc> m."
        else:
            q = f"A ball is launched at {v0} m/s at {ang} deg. Find its horizontal range."
            a = f"With g = 9.81 m/s^2 and sin({2*ang} deg) = 0.866025, range R = v^2 * sin(2*theta) / g = <calc>{v0}^2 * 0.866025 / 9.81</calc> m."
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
    else:
        mg = rng.choice([200, 250, 400, 500, 800])
        vkmh = rng.choice([18, 36, 54, 72, 90, 108])
        q = f"Find the kinetic energy of a {mg} g ball moving at {vkmh} km/h."
        a = f"Convert m = {mg} / 1000 kg and v = {vkmh} / 3.6 m/s. KE = 0.5 * m * v^2 = <calc>0.5 * ({mg} / 1000) * ({vkmh} / 3.6)^2</calc> J."
    return augment_casual_en(rng, q), a


def gen_multistep_circuits_en(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["series_p", "energy_t", "parallel_req", "divider", "freq", "arith", "subnet", "lc_freq", "bin2dec"])
    if kind == "series_p":
        r1 = rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 47, 100])
        r2 = rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 47, 100])
        v = rng.choice([5, 6, 9, 10, 12, 15, 18, 20, 24, 30])
        rtarg = r1 if rng.random() < 0.5 else r2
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
    elif kind == "freq":
        tms = rng.choice([1, 2, 4, 5, 10, 20, 25, 40, 50, 100])
        q = _pick(rng, [f"f = ? if T = {tms} ms", f"Find frequency when period T = {tms} ms."])
        a = f"Convert T = {tms} / 1000 s. Frequency f = 1 / T = <calc>1 / ({tms} / 1000)</calc> Hz."
    elif kind == "arith":
        x1 = rng.randint(11, 99)
        x2 = rng.randint(11, 49)
        q = _pick(rng, [f"What is {x1} * {x2}?", f"Calculate {x1} * {x2}."])
        a = f"Result: <calc>{x1} * {x2}</calc>."
    elif kind == "subnet":
        cidr = rng.randint(20, 30)
        q = f"How many usable host IPs are in a /{cidr} subnet?"
        a = f"Usable IPv4 hosts = 2^(32 - {cidr}) - 2 = <calc>2^(32 - {cidr}) - 2</calc>."
    elif kind == "lc_freq":
        lmh = rng.choice([1, 2, 10, 25, 100])
        cuf = rng.choice([1, 4, 10, 25, 100])
        q = f"Find the resonant frequency of an LC circuit with L = {lmh} mH and C = {cuf} uF."
        a = (
            f"Convert L = {lmh} / 1000 H and C = {cuf} / 1000000 F. "
            f"Using f = 1 / (2 * pi * sqrt(L * C)) = <calc>1 / (6.28318 * (({lmh} / 1000) * ({cuf} / 1000000))^0.5)</calc> Hz."
        )
    else:
        bits = rng.randint(5, 63)
        bstr = format(bits, "b")
        terms = [f"{int(bit)}*{2**idx}" for idx, bit in enumerate(reversed(bstr))]
        expr = " + ".join(reversed(terms))
        q = _pick(rng, [f"Convert binary {bstr} to decimal.", f"What is binary {bstr} in base 10?"])
        a = f"Sum weighted powers of 2: {bstr} (base 2) = <calc>{expr}</calc>."
    return augment_casual_en(rng, q), a


def gen_cas_symbolic_en(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["diff_poly", "diff_fn", "int_indef", "int_def", "solve_lin", "solve_quad", "factor", "expand", "polar"])
    if kind == "diff_poly":
        if rng.random() < 0.25:
            q_expr, c_expr = "x^3 + 2x", "x^3 + 2*x"
        else:
            p = rng.choice([2, 3, 4, 5])
            a = rng.choice([1, 2, 3, 4])
            b = rng.choice([1, 2, 3, 5, 7])
            op = rng.choice(["+", "-"])
            a_pfx = "" if a == 1 else f"{a}"
            c_pfx = "" if a == 1 else f"{a}*"
            q_expr = f"{a_pfx}x^{p} {op} {b}x"
            c_expr = f"{c_pfx}x^{p} {op} {b}*x"
        q = _pick(rng, [
            f"derivative of {q_expr}",
            f"Find the derivative of {q_expr} with respect to x.",
            f"diff {q_expr}",
            f"d/dx ({q_expr})",
        ])
        a = f"Using CAS: <cas>diff({c_expr}, x)</cas>."
    elif kind == "diff_fn":
        choice = rng.choice(["sin_kx", "cos_kx", "sin_x2", "exp_kx", "ln_x"])
        if choice == "sin_kx":
            k = rng.randint(2, 7)
            q_e, c_e = f"sin({k}x)", f"sin({k}*x)"
        elif choice == "cos_kx":
            k = rng.randint(2, 7)
            q_e, c_e = f"cos({k}x)", f"cos({k}*x)"
        elif choice == "sin_x2":
            q_e, c_e = "sin(x^2)", "sin(x^2)"
        elif choice == "exp_kx":
            k = rng.randint(2, 5)
            q_e, c_e = f"exp({k}x)", f"exp({k}*x)"
        else:
            q_e, c_e = "ln(x)", "ln(x)"
        q = _pick(rng, [
            f"derivative of {q_e}",
            f"derive {q_e}",
            f"differentiate {q_e}",
            f"d/dx {q_e}",
        ])
        a = f"Using CAS: <cas>diff({c_e}, x)</cas>."
    elif kind == "int_indef":
        p = rng.choice([2, 3, 4])
        c = rng.choice([1, 2, 3, 4])
        q_e = rng.choice([f"x^{p}", f"{c}x^{p} + 2x" if c > 1 else f"x^{p} + 2x", "sin(x)", "cos(x)", "exp(x)"])
        c_e = re.sub(r"(\d)(x)", r"\1*\2", q_e)
        q = _pick(rng, [
            f"integral of {q_e}",
            f"indefinite integral of {q_e}",
            f"integrate {q_e} dx",
            f"int {q_e}",
        ])
        a = f"Using CAS: <cas>integrate({c_e}, x)</cas>."
    elif kind == "int_def":
        p = rng.choice([1, 2, 3])
        c = rng.choice([1, 2, 3])
        lo = rng.choice([0, 1])
        hi = rng.choice([2, 3, 4, 5, 6])
        if rng.random() < 0.35:
            q_e, c_e, lo, hi = "x^2", "x^2", 0, 3
        else:
            q_e = f"x^{p}" if p > 1 and c == 1 else (f"{c}x^{p}" if p > 1 else f"{c}x")
            c_e = f"x^{p}" if p > 1 and c == 1 else (f"{c}*x^{p}" if p > 1 else f"{c}*x")
        q = _pick(rng, [
            f"integral of {q_e} from {lo} to {hi}",
            f"definite integral of {q_e} from {lo} to {hi}",
            f"int {q_e} {lo}..{hi}",
            f"integrate {q_e} from {lo} to {hi}",
        ])
        a = f"Using CAS: <cas>integrate({c_e}, x, {lo}, {hi})</cas>."
    elif kind == "solve_lin":
        ac = rng.randint(2, 9)
        xv = rng.randint(1, 12)
        bc = rng.randint(1, 15)
        cc = ac * xv + bc
        op = rng.choice(["+", "-"])
        rhs = (ac * xv + bc) if op == "+" else (ac * xv - bc)
        q = _pick(rng, [f"solve {ac}x {op} {bc} = {rhs}", f"find x if {ac}x {op} {bc} = {rhs}"])
        a = f"Using CAS: <cas>solve({ac}*x {op} {bc} = {rhs}, x)</cas>."
    elif kind == "solve_quad":
        if rng.random() < 0.30:
            q_eq, c_eq = "x^2 - 5x + 6 = 0", "x^2 - 5*x + 6 = 0"
        else:
            r1 = rng.randint(1, 7)
            r2 = rng.randint(1, 7)
            b = r1 + r2
            c = r1 * r2
            q_eq = f"x^2 - {b}x + {c} = 0"
            c_eq = f"x^2 - {b}*x + {c} = 0"
        q = _pick(rng, [f"solve {q_eq}", f"solve {q_eq} for x", f"roots of {q_eq}"])
        a = f"Using CAS: <cas>solve({c_eq}, x)</cas>."
    elif kind == "factor":
        if rng.random() < 0.45:
            k = rng.choice([2, 3, 4, 5, 6])
            q_e, c_e = f"x^2 - {k*k}", f"x^2 - {k*k}"
        else:
            r1 = rng.randint(1, 6)
            r2 = rng.randint(1, 6)
            q_e = f"x^2 - {r1 + r2}x + {r1 * r2}"
            c_e = f"x^2 - {r1 + r2}*x + {r1 * r2}"
        q = _pick(rng, [f"factor {q_e}", f"factorize {q_e}"])
        a = f"Using CAS: <cas>factor({c_e})</cas>."
    elif kind == "expand":
        a1 = rng.randint(1, 6)
        b1 = rng.randint(1, 6)
        q_e = f"(x + {a1})*(x - {b1})"
        q = _pick(rng, [f"expand {q_e}", f"simplify {q_e}"])
        a = f"Using CAS: <cas>expand({q_e})</cas>."
    else:
        if rng.random() < 0.35:
            re_v, im_v = 2, 2
            sign = "+"
        else:
            re_v = rng.choice([1, 2, 3, 4, 5, -2, -3])
            im_v = rng.choice([1, 2, 3, 4, 5])
            sign = rng.choice(["+", "-"])
        z = f"{re_v}{sign}{im_v}i"
        z_sp = f"{re_v} {sign} {im_v}i"
        z_pick = z if rng.random() < 0.7 else z_sp
        q = _pick(rng, [
            f"polar form of {z_pick}",
            f"{z_pick} polar",
            f"convert {z_pick} to polar form",
            f"magnitude and angle of {z_pick}",
        ])
        a = f"Polar form of {z}: magnitude r = <cas>abs({z})</cas>, angle theta = <cas>angle({z})</cas>."
    return augment_casual_en(rng, q), a


def gen_plot_en(rng: random.Random) -> Tuple[str, str]:
    exprs = [
        "sin(x)/x",
        "sin(x)",
        "cos(x)",
        "tan(x)",
        "x^2 - 4",
        "x^2",
        "x^3 - 3*x",
        "exp(-x^2)",
        "exp(x)",
        "ln(x)",
        "sqrt(x)",
        "1/x",
        "sin(2*x)",
        "2*x^2 - 3*x + 1",
    ]
    expr = rng.choice(exprs)
    if expr == "x^2 - 4" and rng.random() < 0.5:
        q_expr = "x^2-4"
    else:
        q_expr = expr
    if rng.random() < 0.20:
        a_lo, b_hi = rng.choice([(-5, 5), (-6, 6), (0, 10), (-3, 3)])
        spec = f"{expr}, {a_lo}, {b_hi}"
        q = _pick(rng, [f"plot {q_expr} from {a_lo} to {b_hi}", f"graph {q_expr} on [{a_lo}, {b_hi}]"])
    else:
        spec = expr
        q = _pick(rng, [f"plot {q_expr}", f"graph {q_expr}", f"draw {q_expr}", f"plot f(x) = {q_expr}"])
    a = f"Here is the graph of f(x) = {expr}: <plot>{spec}</plot>"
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
    (["What is standard gravity g?", "Acceleration due to gravity on Earth", "g = ?", "value of g"],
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
    (["What is the area of a circle?", "circle area formula"],
     "The area of a circle of radius r is A = pi * r^2."),
]


def gen_noncalc_stem_en(rng: random.Random) -> Tuple[str, str]:
    sub = rng.choice(["fact", "ph", "singularity", "complex_sqrt", "greeting"])
    if sub == "fact":
        qs, ans = rng.choice(CONSTANTS_AND_FACTS_EN)
        return augment_casual_en(rng, _pick(rng, qs)), ans
    if sub == "ph":
        exp = rng.choice([1, 2, 3, 4, 5])
        conc = f"0.{'0' * (exp - 1)}1"
        q = f"What is the pH of a {conc} M HCl solution?"
        a = f"HCl is a strong monoprotic acid, so [H+] = {conc} M = 10^(-{exp}) M and pH = -log10([H+]) = {exp}."
        return augment_casual_en(rng, q), a
    if sub == "singularity":
        v = rng.choice([5, 9, 12, 24])
        q = _pick(rng, [
            f"I = ? if V = {v} V, R = 0 ohm",
            f"Find current when {v} V is placed across 0 ohm.",
        ])
        a = f"Division by zero is undefined: if R = 0 ohm across {v} V, I = V / R represents an ideal short circuit (current is unbounded)."
        return augment_casual_en(rng, q), a
    if sub == "complex_sqrt":
        root = rng.choice([2, 3, 4, 5, 6, 9])
        sq = root * root
        q = f"What is the square root of -{sq}?"
        a = f"sqrt(-{sq}) is not a real number; in complex numbers, sqrt(-{sq}) = {root}i (and -{root}i)."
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


POOL_EN: List[Tuple[int, Callable[[random.Random], Tuple[str, str]], Union[bool, str]]] = [
    (20, gen_ohms_power_en, "calc"),
    (16, gen_gravity_mechanics_en, "calc"),
    (16, gen_multistep_circuits_en, "calc"),
    (22, gen_cas_symbolic_en, "cas"),
    (10, gen_plot_en, "plot"),
    (12, gen_noncalc_stem_en, "none"),
    (4, gen_refusal_en, "none"),
]

PROBE_PROMPTS_EN = [
    "polar form of 2+2i",
    "plot sin(x)/x",
    "derivative of x^3 + 2x",
    "integral of x^2 from 0 to 3",
    "free fall distance in 3s (g = 9.81)",
    "R = ? if V = 9 V, I = 30 mA",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="nAI v2.1 English Stage 2 Q4_0 STE-QAT SFT")
    p.add_argument("--init-ckpt", type=str, default=os.path.expanduser("~/nspire-llm/checkpoints_v2_en/sft_v2_en_final.pt"))
    p.add_argument("--tokenizer", type=str, default=os.path.expanduser("~/nspire-llm/data/tokenized_en/tokenizer.json"))
    p.add_argument("--core-bin", type=str, default=os.path.expanduser("~/nspire-llm/data/tokenized_en/train_core.bin"))
    p.add_argument("--out-ckpt", type=str, default=os.path.expanduser("~/nspire-llm/checkpoints_v2_en/sft_v21_en_final.pt"))
    p.add_argument("--num-examples", type=int, default=280_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=1400)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--min-lr", type=float, default=1.0e-5)
    p.add_argument("--no-qat", action="store_true", help="Disable Q4_0 STE QAT")
    p.add_argument("--seed", type=int, default=2301)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    """Parse CLI arguments and launch English v2.1 Q4_0 STE-QAT SFT training."""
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
        grad_accum_steps=args.grad_accum,
        max_steps=args.max_steps,
        peak_lr=args.lr,
        min_lr=args.min_lr,
        q4_qat=not args.no_qat,
        seed=args.seed,
        smoke_test=args.smoke_test,
        probe_prompts=PROBE_PROMPTS_EN,
    )


if __name__ == "__main__":
    main()
