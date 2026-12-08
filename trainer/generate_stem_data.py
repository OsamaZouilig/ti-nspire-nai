#!/usr/bin/env python3
"""
Dual-language (EN/FR) synthetic STEM dataset generator for TI-Nspire Q8_0 LLM.

Generates step-by-step word problems and solutions with strict ASCII-safe text
and C-parser-verified <calc>...</calc> tool-call expressions covering:
  - DC/AC Electronics (Ohm's law, series/parallel R, voltage divider, power,
    RC/RL time constants, AC reactance XC/XL)
  - SI Unit Conversions (mA/A, ohm/kohm/Mohm, uF/nF/pF, Hz/kHz/MHz, km/h <-> m/s)
  - Algebra & Physics (linear equations, quadratic roots, kinematics)
"""

from __future__ import annotations

import argparse
import os
import random
from typing import Callable, List, Tuple

from math_eval import is_strict_ascii, sanitize_ascii, validate_calc_tags

E24_OHMS = [
    10, 12, 15, 22, 33, 47, 56, 68, 82,
    100, 120, 150, 220, 270, 330, 390, 470, 560, 680, 820,
    1000, 1200, 1500, 2200, 3300, 4700, 6800, 10000,
]
VOLTAGES = [3.3, 5, 6, 9, 12, 15, 18, 24, 30, 36, 48]
CURRENTS_A = [0.2, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 8, 10]
CURRENTS_MA = [5, 10, 15, 20, 25, 40, 50, 75, 100, 150, 200, 250, 500]
CAPS_UF = [1, 2.2, 4.7, 10, 22, 47, 100, 220, 470]
INDS_MH = [1, 2.2, 4.7, 10, 22, 47, 100, 220, 470]
FREQS_HZ = [50, 60, 100, 200, 400, 500, 1000, 2000, 5000]
PI_STR = "3.14159"


def _fmt_num(x: float) -> str:
    """Format a Python int or float cleanly without scientific notation."""
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer()):
        return str(int(x))
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _signed_term(val: int, var: str) -> str:
    if val >= 0:
        return f"+ {val}{var}"
    return f"- {abs(val)}{var}"


def _signed_const(val: int) -> str:
    if val >= 0:
        return f"+ {val}"
    return f"- {abs(val)}"


# ---------------------------------------------------------------------------
# 1. DC/AC Electronics Generators
# ---------------------------------------------------------------------------

def gen_ohms_law(rng: random.Random, lang: str) -> Tuple[str, str]:
    mode = rng.choice(["V", "I", "R"])
    if mode == "V":
        use_ma = rng.random() < 0.4
        r = rng.choice(E24_OHMS)
        if use_ma:
            i_ma = rng.choice(CURRENTS_MA)
            q = (
                f"A {i_ma} mA current flows through a {r} ohm resistor. Find the voltage."
                if lang == "en"
                else f"Un courant de {i_ma} mA traverse une resistance de {r} ohm. Calcule la tension."
            )
            a = (
                f"Current I = <calc>{i_ma} / 1000</calc> A. Voltage V = I * R = <calc>({i_ma} / 1000) * {r}</calc> V."
                if lang == "en"
                else f"Courant I = <calc>{i_ma} / 1000</calc> A. Tension V = I * R = <calc>({i_ma} / 1000) * {r}</calc> V."
            )
        else:
            i_a = _fmt_num(rng.choice(CURRENTS_A))
            q = (
                rng.choice([
                    f"A {i_a} A current flows through a {r} ohm resistor. What is the voltage drop?",
                    f"Find the voltage across a {r} ohm resistor carrying {i_a} A.",
                ])
                if lang == "en"
                else rng.choice([
                    f"Un courant de {i_a} A traverse une resistance de {r} ohm. Quelle est la tension?",
                    f"Calcule la tension aux bornes d'une resistance de {r} ohm parcourue par {i_a} A.",
                ])
            )
            a = (
                f"By Ohm's law, V = I * R = <calc>{i_a} * {r}</calc> V."
                if lang == "en"
                else f"D'apres la loi d'Ohm, V = I * R = <calc>{i_a} * {r}</calc> V."
            )
    elif mode == "I":
        v = _fmt_num(rng.choice(VOLTAGES))
        use_kohm = rng.random() < 0.35
        if use_kohm:
            r_k = rng.choice([1, 1.5, 2.2, 3.3, 4.7, 6.8, 10, 22, 47])
            r_k_s = _fmt_num(r_k)
            q = (
                f"A {v}V voltage is applied across a {r_k_s} kohm resistor. Find the current in A."
                if lang == "en"
                else f"Une tension de {v}V est appliquee a une resistance de {r_k_s} kohm. Calcule le courant en A."
            )
            a = (
                f"R = <calc>{r_k_s} * 1000</calc> ohm. Current I = V / R = <calc>{v} / ({r_k_s} * 1000)</calc> A."
                if lang == "en"
                else f"R = <calc>{r_k_s} * 1000</calc> ohm. Courant I = V / R = <calc>{v} / ({r_k_s} * 1000)</calc> A."
            )
        else:
            r = rng.choice(E24_OHMS[:20])
            q = (
                rng.choice([
                    f"A {v}V battery connects to a {r} ohm resistor. Calculate the current.",
                    f"Find the current when {v}V is across a {r} ohm load.",
                ])
                if lang == "en"
                else rng.choice([
                    f"Une pile de {v}V alimente une resistance de {r} ohm. Calcule le courant.",
                    f"Trouve le courant sous {v}V pour une resistance de {r} ohm.",
                ])
            )
            a = (
                f"Current I = V / R = <calc>{v} / {r}</calc> A."
                if lang == "en"
                else f"Courant I = V / R = <calc>{v} / {r}</calc> A."
            )
    else:
        v = _fmt_num(rng.choice(VOLTAGES))
        i_a = _fmt_num(rng.choice(CURRENTS_A))
        q = (
            f"A resistor draws {i_a} A from a {v}V source. Find its resistance."
            if lang == "en"
            else f"Une resistance consomme {i_a} A sous {v}V. Calcule sa valeur."
        )
        a = (
            f"Resistance R = V / I = <calc>{v} / {i_a}</calc> ohm."
            if lang == "en"
            else f"Resistance R = V / I = <calc>{v} / {i_a}</calc> ohm."
        )
    return q, a


def gen_series_resistors(rng: random.Random, lang: str) -> Tuple[str, str]:
    v = _fmt_num(rng.choice(VOLTAGES))
    n_res = 2 if rng.random() < 0.7 else 3
    if n_res == 2:
        r1 = rng.choice(E24_OHMS[:22])
        r2 = rng.choice(E24_OHMS[:22])
        q = (
            rng.choice([
                f"A {v}V source feeds a {r1} ohm and {r2} ohm resistor in series. Find the current.",
                f"Two resistors of {r1} ohm and {r2} ohm are in series across {v}V. Compute total R and current.",
            ])
            if lang == "en"
            else rng.choice([
                f"Une source de {v}V alimente deux resistances de {r1} ohm et {r2} ohm en serie. Calcule le courant.",
                f"Deux resistances de {r1} ohm et {r2} ohm sont en serie sous {v}V. Trouve R totale et le courant.",
            ])
        )
        a = (
            f"Total resistance R = <calc>{r1} + {r2}</calc> ohm. Current I = V / R = <calc>{v} / ({r1} + {r2})</calc> A."
            if lang == "en"
            else f"Resistance totale R = <calc>{r1} + {r2}</calc> ohm. Courant I = V / R = <calc>{v} / ({r1} + {r2})</calc> A."
        )
    else:
        r1, r2, r3 = [rng.choice(E24_OHMS[:18]) for _ in range(3)]
        q = (
            f"Three resistors of {r1} ohm, {r2} ohm, and {r3} ohm are in series with a {v}V source. Find the current."
            if lang == "en"
            else f"Trois resistances de {r1} ohm, {r2} ohm et {r3} ohm sont en serie avec une source de {v}V. Calcule le courant."
        )
        a = (
            f"Total R = <calc>{r1} + {r2} + {r3}</calc> ohm. Current I = <calc>{v} / ({r1} + {r2} + {r3})</calc> A."
            if lang == "en"
            else f"R totale = <calc>{r1} + {r2} + {r3}</calc> ohm. Courant I = <calc>{v} / ({r1} + {r2} + {r3})</calc> A."
        )
    return q, a


def gen_parallel_resistors(rng: random.Random, lang: str) -> Tuple[str, str]:
    r1 = rng.choice(E24_OHMS[6:22])
    r2 = rng.choice(E24_OHMS[6:22])
    with_voltage = rng.random() < 0.45
    if with_voltage:
        v = _fmt_num(rng.choice(VOLTAGES))
        q = (
            f"A {v}V supply drives {r1} ohm and {r2} ohm resistors in parallel. Find equivalent R and total current."
            if lang == "en"
            else f"Une source de {v}V alimente {r1} ohm et {r2} ohm en parallele. Calcule R eq et le courant total."
        )
        a = (
            f"R eq = <calc>({r1} * {r2}) / ({r1} + {r2})</calc> ohm. Total current I = <calc>{v} * (1 / {r1} + 1 / {r2})</calc> A."
            if lang == "en"
            else f"R eq = <calc>({r1} * {r2}) / ({r1} + {r2})</calc> ohm. Courant total I = <calc>{v} * (1 / {r1} + 1 / {r2})</calc> A."
        )
    else:
        q = (
            rng.choice([
                f"Two resistors of {r1} ohm and {r2} ohm are connected in parallel. Find the equivalent resistance.",
                f"Calculate the parallel resistance of {r1} ohm and {r2} ohm.",
            ])
            if lang == "en"
            else rng.choice([
                f"Deux resistances de {r1} ohm et {r2} ohm sont montees en parallele. Calcule la resistance equivalente.",
                f"Trouve la resistance equivalente de {r1} ohm et {r2} ohm en parallele.",
            ])
        )
        a = (
            f"Equivalent resistance Req = (R1 * R2) / (R1 + R2) = <calc>({r1} * {r2}) / ({r1} + {r2})</calc> ohm."
            if lang == "en"
            else f"Resistance equivalente Req = (R1 * R2) / (R1 + R2) = <calc>({r1} * {r2}) / ({r1} + {r2})</calc> ohm."
        )
    return q, a


def gen_voltage_divider(rng: random.Random, lang: str) -> Tuple[str, str]:
    vin = _fmt_num(rng.choice(VOLTAGES))
    r1 = rng.choice(E24_OHMS[8:24])
    r2 = rng.choice(E24_OHMS[8:24])
    q = (
        rng.choice([
            f"A voltage divider has Vin = {vin}V, top resistor R1 = {r1} ohm, and bottom R2 = {r2} ohm. Find Vout.",
            f"Given Vin = {vin}V with R1 = {r1} ohm and R2 = {r2} ohm in a divider, calculate Vout across R2.",
        ])
        if lang == "en"
        else rng.choice([
            f"Un pont diviseur a Vin = {vin}V, R1 = {r1} ohm en haut et R2 = {r2} ohm en bas. Calcule Vout.",
            f"Avec Vin = {vin}V, R1 = {r1} ohm et R2 = {r2} ohm, trouve la tension Vout aux bornes de R2.",
        ])
    )
    a = (
        f"Vout = Vin * R2 / (R1 + R2) = <calc>{vin} * {r2} / ({r1} + {r2})</calc> V."
        if lang == "en"
        else f"Vout = Vin * R2 / (R1 + R2) = <calc>{vin} * {r2} / ({r1} + {r2})</calc> V."
    )
    return q, a


def gen_electrical_power(rng: random.Random, lang: str) -> Tuple[str, str]:
    variant = rng.choice(["VI", "I2R", "V2R"])
    if variant == "VI":
        v = _fmt_num(rng.choice(VOLTAGES))
        i_a = _fmt_num(rng.choice(CURRENTS_A))
        q = (
            f"A load operates at {v}V and draws {i_a} A. Calculate the electrical power."
            if lang == "en"
            else f"Une charge fonctionne sous {v}V et consomme {i_a} A. Calcule la puissance electrique."
        )
        a = (
            f"Power P = V * I = <calc>{v} * {i_a}</calc> W."
            if lang == "en"
            else f"Puissance P = V * I = <calc>{v} * {i_a}</calc> W."
        )
    elif variant == "I2R":
        i_a = _fmt_num(rng.choice(CURRENTS_A[:7]))
        r = rng.choice(E24_OHMS[:18])
        q = (
            f"A {i_a} A current passes through a {r} ohm resistor. How much power is dissipated?"
            if lang == "en"
            else f"Un courant de {i_a} A traverse une resistance de {r} ohm. Quelle puissance est dissipee?"
        )
        a = (
            f"Power P = I^2 * R = <calc>{i_a}^2 * {r}</calc> W."
            if lang == "en"
            else f"Puissance P = I^2 * R = <calc>{i_a}^2 * {r}</calc> W."
        )
    else:
        v = _fmt_num(rng.choice(VOLTAGES))
        r = rng.choice(E24_OHMS[4:20])
        q = (
            f"A {r} ohm resistor is connected across a {v}V source. Find the dissipated power."
            if lang == "en"
            else f"Une resistance de {r} ohm est branchee sur {v}V. Calcule la puissance dissipee."
        )
        a = (
            f"Power P = V^2 / R = <calc>{v}^2 / {r}</calc> W."
            if lang == "en"
            else f"Puissance P = V^2 / R = <calc>{v}^2 / {r}</calc> W."
        )
    return q, a


def gen_rc_rl_time_constant(rng: random.Random, lang: str) -> Tuple[str, str]:
    if rng.random() < 0.6:
        r_k = _fmt_num(rng.choice([1, 2.2, 4.7, 10, 22, 47, 100]))
        c_uf = _fmt_num(rng.choice(CAPS_UF))
        q = (
            f"An RC circuit has R = {r_k} kohm and C = {c_uf} uF. Find the time constant tau in seconds."
            if lang == "en"
            else f"Un circuit RC a R = {r_k} kohm et C = {c_uf} uF. Calcule la constante de temps tau en secondes."
        )
        a = (
            f"R = <calc>{r_k} * 1000</calc> ohm, C = {c_uf} uF. Time constant tau = R * C = <calc>{r_k} * 1000 * {c_uf} / 1000000</calc> s."
            if lang == "en"
            else f"R = <calc>{r_k} * 1000</calc> ohm, C = {c_uf} uF. Constante tau = R * C = <calc>{r_k} * 1000 * {c_uf} / 1000000</calc> s."
        )
    else:
        l_mh = _fmt_num(rng.choice(INDS_MH))
        r = rng.choice(E24_OHMS[4:18])
        q = (
            f"An RL circuit has L = {l_mh} mH and R = {r} ohm. Calculate the time constant tau in seconds."
            if lang == "en"
            else f"Un circuit RL a L = {l_mh} mH et R = {r} ohm. Calcule la constante de temps tau en secondes."
        )
        a = (
            f"L = <calc>{l_mh} / 1000</calc> H. Time constant tau = L / R = <calc>({l_mh} / 1000) / {r}</calc> s."
            if lang == "en"
            else f"L = <calc>{l_mh} / 1000</calc> H. Constante tau = L / R = <calc>({l_mh} / 1000) / {r}</calc> s."
        )
    return q, a


def gen_ac_reactance(rng: random.Random, lang: str) -> Tuple[str, str]:
    f = rng.choice(FREQS_HZ)
    if rng.random() < 0.5:
        c_uf = _fmt_num(rng.choice(CAPS_UF))
        q = (
            f"Find the capacitive reactance Xc of a {c_uf} uF capacitor at {f} Hz."
            if lang == "en"
            else f"Calcule la reactance capacitive Xc d'un condensateur de {c_uf} uF a {f} Hz."
        )
        a = (
            f"Xc = 1 / (2 * pi * f * C) = <calc>1000000 / (2 * {PI_STR} * {f} * {c_uf})</calc> ohm."
            if lang == "en"
            else f"Xc = 1 / (2 * pi * f * C) = <calc>1000000 / (2 * {PI_STR} * {f} * {c_uf})</calc> ohm."
        )
    else:
        l_mh = _fmt_num(rng.choice(INDS_MH))
        q = (
            f"Find the inductive reactance XL of a {l_mh} mH inductor at {f} Hz."
            if lang == "en"
            else f"Calcule la reactance inductive XL d'une bobine de {l_mh} mH a {f} Hz."
        )
        a = (
            f"XL = 2 * pi * f * L = <calc>2 * {PI_STR} * {f} * ({l_mh} / 1000)</calc> ohm."
            if lang == "en"
            else f"XL = 2 * pi * f * L = <calc>2 * {PI_STR} * {f} * ({l_mh} / 1000)</calc> ohm."
        )
    return q, a


# ---------------------------------------------------------------------------
# 2. SI Unit Conversion Generators
# ---------------------------------------------------------------------------

def gen_unit_conversion(rng: random.Random, lang: str) -> Tuple[str, str]:
    kind = rng.choice(["mA_A", "A_mA", "kohm_ohm", "Mohm_kohm", "uF_nF", "nF_pF", "MHz_kHz", "kmh_ms", "ms_kmh"])
    if kind == "mA_A":
        val = rng.choice([5, 12, 25, 45, 80, 120, 250, 470, 750, 1250])
        q = f"Convert {val} mA to A." if lang == "en" else f"Convertis {val} mA en A."
        a = f"{val} mA = <calc>{val} / 1000</calc> A."
    elif kind == "A_mA":
        val = _fmt_num(rng.choice([0.02, 0.05, 0.12, 0.25, 0.45, 0.8, 1.2, 2.5, 3.6]))
        q = f"Convert {val} A to mA." if lang == "en" else f"Convertis {val} A en mA."
        a = f"{val} A = <calc>{val} * 1000</calc> mA."
    elif kind == "kohm_ohm":
        val = _fmt_num(rng.choice([1.2, 2.2, 3.3, 4.7, 6.8, 10, 15, 47, 100]))
        q = f"Convert {val} kohm to ohm." if lang == "en" else f"Convertis {val} kohm en ohm."
        a = f"{val} kohm = <calc>{val} * 1000</calc> ohm."
    elif kind == "Mohm_kohm":
        val = _fmt_num(rng.choice([0.22, 0.47, 1, 1.5, 2.2, 4.7, 10]))
        q = f"Convert {val} Mohm to kohm." if lang == "en" else f"Convertis {val} Mohm en kohm."
        a = f"{val} Mohm = <calc>{val} * 1000</calc> kohm."
    elif kind == "uF_nF":
        val = _fmt_num(rng.choice([0.01, 0.047, 0.1, 0.22, 0.47, 1, 2.2, 4.7, 10]))
        q = f"Convert {val} uF to nF." if lang == "en" else f"Convertis {val} uF en nF."
        a = f"{val} uF = <calc>{val} * 1000</calc> nF."
    elif kind == "nF_pF":
        val = _fmt_num(rng.choice([0.1, 0.22, 0.47, 1, 2.2, 4.7, 10, 22, 47, 100]))
        q = f"Convert {val} nF to pF." if lang == "en" else f"Convertis {val} nF en pF."
        a = f"{val} nF = <calc>{val} * 1000</calc> pF."
    elif kind == "MHz_kHz":
        val = _fmt_num(rng.choice([0.5, 1.2, 2.4, 4, 8, 12, 16, 25, 48, 132]))
        q = f"Convert {val} MHz to kHz." if lang == "en" else f"Convertis {val} MHz en kHz."
        a = f"{val} MHz = <calc>{val} * 1000</calc> kHz."
    elif kind == "kmh_ms":
        val = rng.choice([18, 27, 36, 45, 54, 72, 90, 108, 120, 130])
        q = f"Convert {val} km/h to m/s." if lang == "en" else f"Convertis {val} km/h en m/s."
        a = (
            f"Speed in m/s = <calc>{val} / 3.6</calc> m/s."
            if lang == "en"
            else f"Vitesse en m/s = <calc>{val} / 3.6</calc> m/s."
        )
    else:
        val = rng.choice([5, 8, 10, 12, 15, 20, 25, 30, 35])
        q = f"Convert {val} m/s to km/h." if lang == "en" else f"Convertis {val} m/s en km/h."
        a = (
            f"Speed in km/h = <calc>{val} * 3.6</calc> km/h."
            if lang == "en"
            else f"Vitesse en km/h = <calc>{val} * 3.6</calc> km/h."
        )
    return q, a


# ---------------------------------------------------------------------------
# 3. Algebra & Physics Generators
# ---------------------------------------------------------------------------

def gen_linear_equation(rng: random.Random, lang: str) -> Tuple[str, str]:
    a_coef = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12])
    b_coef = rng.randint(-30, 30)
    if b_coef == 0:
        b_coef = 7
    c_val = rng.randint(-40, 60)
    eq = f"{a_coef}x {_signed_const(b_coef)} = {c_val}"
    rhs = f"{c_val} - {b_coef}" if b_coef > 0 else f"{c_val} + {abs(b_coef)}"
    q = (
        rng.choice([
            f"Solve for x: {eq}.",
            f"Find x in the linear equation {eq}.",
        ])
        if lang == "en"
        else rng.choice([
            f"Resous pour x : {eq}.",
            f"Trouve x dans l'equation {eq}.",
        ])
    )
    ans = (
        f"Isolate {a_coef}x = <calc>{rhs}</calc>. Then x = <calc>({rhs}) / {a_coef}</calc>."
        if lang == "en"
        else f"On isole {a_coef}x = <calc>{rhs}</calc>. Donc x = <calc>({rhs}) / {a_coef}</calc>."
    )
    return q, ans


def gen_quadratic_roots(rng: random.Random, lang: str) -> Tuple[str, str]:
    # Construct real-root quadratics a*x^2 + b*x + c = 0 with a in [1..4]
    a_c = rng.choice([1, 1, 2, 3])
    r1 = rng.randint(-8, 8)
    r2 = rng.randint(-8, 8)
    b_c = -a_c * (r1 + r2)
    c_c = a_c * r1 * r2
    # Guarantee clean non-trivial terms
    if b_c == 0 and c_c == 0:
        r1, r2 = 2, -3
        b_c = -a_c * (r1 + r2)
        c_c = a_c * r1 * r2

    a_prefix = "x^2" if a_c == 1 else f"{a_c}x^2"
    b_part = f" {_signed_term(b_c, 'x')}" if b_c != 0 else ""
    c_part = f" {_signed_const(c_c)}" if c_c != 0 else ""
    eq = f"{a_prefix}{b_part}{c_part} = 0"

    b_expr = f"({b_c})" if b_c < 0 else str(b_c)
    c_expr = f"({c_c})" if c_c < 0 else str(c_c)
    neg_b = str(-b_c)
    disc_expr = f"{b_expr}^2 - 4 * {a_c} * {c_expr}"
    denom = 2 * a_c

    q = (
        f"Find the real roots of {eq}."
        if lang == "en"
        else f"Trouve les racines reelles de {eq}."
    )
    if r1 == r2:
        ans = (
            f"Discriminant D = <calc>{disc_expr}</calc>. Double root x = <calc>{neg_b} / {denom}</calc>."
            if lang == "en"
            else f"Discriminant D = <calc>{disc_expr}</calc>. Racine double x = <calc>{neg_b} / {denom}</calc>."
        )
    else:
        root1_expr = f"({neg_b} + ({disc_expr})^0.5) / {denom}"
        root2_expr = f"({neg_b} - ({disc_expr})^0.5) / {denom}"
        ans = (
            f"D = <calc>{disc_expr}</calc>. Roots: x1 = <calc>{root1_expr}</calc>, x2 = <calc>{root2_expr}</calc>."
            if lang == "en"
            else f"D = <calc>{disc_expr}</calc>. Racines : x1 = <calc>{root1_expr}</calc>, x2 = <calc>{root2_expr}</calc>."
        )
    return q, ans


def gen_kinematics(rng: random.Random, lang: str) -> Tuple[str, str]:
    mode = rng.choice(["dist", "vel", "accel", "fall"])
    if mode == "dist":
        v = rng.choice([0, 2, 4, 5, 8, 10, 12, 15, 20])
        a = _fmt_num(rng.choice([1, 1.5, 2, 2.5, 3, 4, 5, 9.81]))
        t = rng.choice([2, 3, 4, 5, 6, 8, 10, 12])
        q = (
            f"An object starts at {v} m/s with acceleration {a} m/s^2 for {t} s. Find the distance."
            if lang == "en"
            else f"Un objet part a {v} m/s avec une acceleration de {a} m/s^2 pendant {t} s. Calcule la distance."
        )
        ans = (
            f"Distance d = v*t + 0.5*a*t^2 = <calc>{v} * {t} + 0.5 * {a} * {t}^2</calc> m."
            if lang == "en"
            else f"Distance d = v*t + 0.5*a*t^2 = <calc>{v} * {t} + 0.5 * {a} * {t}^2</calc> m."
        )
    elif mode == "vel":
        v0 = rng.choice([0, 3, 5, 10, 12, 18, 25])
        a = _fmt_num(rng.choice([1.5, 2, 3, 4, 5, -2, -3]))
        t = rng.choice([2, 3, 4, 5, 6, 8])
        a_expr = f"({a})" if str(a).startswith("-") else a
        q = (
            f"A car starts at {v0} m/s and accelerates at {a} m/s^2 for {t} s. Find final velocity."
            if lang == "en"
            else f"Une voiture part a {v0} m/s avec une acceleration de {a} m/s^2 pendant {t} s. Calcule sa vitesse finale."
        )
        ans = (
            f"Final velocity v = v0 + a*t = <calc>{v0} + {a_expr} * {t}</calc> m/s."
            if lang == "en"
            else f"Vitesse finale v = v0 + a*t = <calc>{v0} + {a_expr} * {t}</calc> m/s."
        )
    elif mode == "accel":
        vi = rng.choice([0, 4, 6, 10, 15, 20])
        vf = vi + rng.choice([8, 12, 16, 20, 24, 30])
        t = rng.choice([2, 4, 5, 6, 8, 10])
        q = (
            f"Speed increases from {vi} m/s to {vf} m/s in {t} s. Calculate the acceleration."
            if lang == "en"
            else f"La vitesse passe de {vi} m/s a {vf} m/s en {t} s. Calcule l'acceleration."
        )
        ans = (
            f"Acceleration a = (vf - vi) / t = <calc>({vf} - {vi}) / {t}</calc> m/s^2."
            if lang == "en"
            else f"Acceleration a = (vf - vi) / t = <calc>({vf} - {vi}) / {t}</calc> m/s^2."
        )
    else:
        t = _fmt_num(rng.choice([1, 1.5, 2, 2.5, 3, 4, 5, 6]))
        q = (
            f"A stone drops from rest for {t} s under g = 9.81 m/s^2. How far does it fall?"
            if lang == "en"
            else f"Une pierre tombe sans vitesse initiale pendant {t} s avec g = 9.81 m/s^2. Calcule la hauteur de chute."
        )
        ans = (
            f"Height h = 0.5 * g * t^2 = <calc>0.5 * 9.81 * {t}^2</calc> m."
            if lang == "en"
            else f"Hauteur h = 0.5 * g * t^2 = <calc>0.5 * 9.81 * {t}^2</calc> m."
        )
    return q, ans


GENERATORS: List[Tuple[int, Callable[[random.Random, str], Tuple[str, str]]]] = [
    # DC/AC Electronics (~50%)
    (10, gen_ohms_law),
    (10, gen_series_resistors),
    (8, gen_parallel_resistors),
    (7, gen_voltage_divider),
    (7, gen_electrical_power),
    (5, gen_rc_rl_time_constant),
    (5, gen_ac_reactance),
    # SI Unit Conversions (~18%)
    (18, gen_unit_conversion),
    # Algebra & Physics (~32%)
    (11, gen_linear_equation),
    (9, gen_quadratic_roots),
    (10, gen_kinematics),
]


def build_weighted_pool() -> List[Callable[[random.Random, str], Tuple[str, str]]]:
    pool: List[Callable[[random.Random, str], Tuple[str, str]]] = []
    for weight, fn in GENERATORS:
        pool.extend([fn] * weight)
    return pool


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EN or FR synthetic STEM dataset.")
    parser.add_argument("--lang", choices=["en", "fr"], required=True, help="Target language")
    parser.add_argument("--num_samples", type=int, default=100000, help="Number of Q/A samples")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path (default: data/stem_train_<lang>.txt)",
    )
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed")
    args = parser.parse_args()

    out_path = args.output or os.path.join("data", f"stem_train_{args.lang}.txt")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    rng = random.Random(args.seed + (0 if args.lang == "en" else 10007))
    pool = build_weighted_pool()

    total_calc_tags = 0
    max_calc_len = 0
    samples_preview: List[str] = []

    with open(out_path, "w", encoding="ascii", newline="\n") as f:
        for i in range(args.num_samples):
            gen_fn = pool[rng.randrange(len(pool))]
            q_raw, a_raw = gen_fn(rng, args.lang)
            q_clean = sanitize_ascii(q_raw)
            a_clean = sanitize_ascii(a_raw)
            sample = f"Q: {q_clean}\nA: {a_clean}\n"

            if not is_strict_ascii(sample):
                raise ValueError(f"Non-ASCII character leaked into sample {i}: {sample!r}")

            calc_checks = validate_calc_tags(a_clean)
            if not calc_checks:
                raise ValueError(f"No <calc> tag found in sample {i}: {sample!r}")
            for expr, _res, err in calc_checks:
                if err != 0:
                    raise ValueError(f"Invalid <calc> expr ({err}) in sample {i}: {expr!r}")
                if len(expr) > max_calc_len:
                    max_calc_len = len(expr)
                total_calc_tags += 1

            f.write(sample)
            f.write("<|endoftext|>\n")

            if i < 3:
                samples_preview.append(sample.strip())

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Generated {args.num_samples:,} {args.lang.upper()} samples -> {out_path} ({size_mb:.2f} MB)")
    print(f"Validated {total_calc_tags:,} <calc> expressions (0 errors, max expr len = {max_calc_len} chars)")
    print("--- Sample previews ---")
    for idx, s in enumerate(samples_preview, 1):
        print(f"[{idx}]\n{s}")


if __name__ == "__main__":
    main()
