#!/usr/bin/env python3
"""
Dual-language (EN/FR) synthetic STEM dataset generator for TI-Nspire Q8_0 LLM.

Generates 250K diverse step-by-step word problems, informal TI-Nspire keypad
queries, and conversational greeting fallbacks with strict ASCII-safe text and
C-parser-verified <calc>...</calc> tool-call expressions.
"""

from __future__ import annotations

import argparse
import os
import random
from typing import Callable, List, Sequence, Tuple

from math_eval import is_strict_ascii, sanitize_ascii, validate_calc_tags

E24_OHMS = [
    1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 27, 33, 39, 47, 56, 68, 82,
    100, 120, 150, 220, 270, 330, 390, 470, 560, 680, 820,
    1000, 1200, 1500, 2200, 3300, 4700, 6800, 10000,
]
VOLTAGES_STD = [1.5, 3, 3.3, 5, 6, 9, 12, 15, 18, 24, 30, 36, 48, 60, 110, 230]
CURRENTS_A_STD = [0.1, 0.2, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12]
CURRENTS_MA_STD = [2, 5, 10, 15, 20, 25, 40, 50, 75, 100, 150, 200, 250, 500]
CAPS_UF = [1, 2.2, 4.7, 10, 22, 47, 100, 220, 470]
INDS_MH = [1, 2.2, 4.7, 10, 22, 47, 100, 220, 470]
FREQS_HZ = [50, 60, 100, 200, 400, 500, 1000, 2000, 5000]
PI_STR = "3.14159"

TYPOS_FR = [
    ("intensite", "intesite"),
    ("resistance", "resitance"),
    ("tension", "tensoin"),
    ("courant", "courrant"),
    ("puissance", "puisance"),
    ("calcule", "calc"),
    ("parallele", "paralelle"),
    ("equation", "equaton"),
]

TYPOS_EN = [
    ("current", "curent"),
    ("resistor", "resister"),
    ("resistance", "resistence"),
    ("voltage", "voltge"),
    ("power", "powr"),
    ("calculate", "calc"),
    ("parallel", "paralel"),
    ("equation", "equaton"),
]

GREETINGS_FR: List[Tuple[str, str]] = [
    ("salut", "Bonjour! Pose une question de maths, physique ou electronique."),
    ("bonjour", "Bonjour! Pose une question de maths, physique ou electronique."),
    ("bonsoir", "Bonsoir! Pose une question de maths, physique ou electronique."),
    ("coucou", "Salut! Je peux t'aider en maths, physique et electronique."),
    ("hello", "Bonjour! Pose une question de maths, physique ou electronique."),
    ("hi", "Bonjour! Pose une question de maths, physique ou electronique."),
    ("hey", "Salut! Pose une question de maths, physique ou electronique."),
    ("ca va", "Oui, pret pour tes calculs! Pose une question de sciences."),
    ("comment ca va", "Tres bien! Pose une question de maths, physique ou electronique."),
    ("aide", "Donne une formule ou un probleme (loi d'Ohm, puissance, conversions, equations)."),
    ("help", "Donne une formule ou un probleme (loi d'Ohm, puissance, conversions, equations)."),
    ("tu fais quoi", "Je resous des exercices de maths, physique et electronique."),
    ("qui es tu", "Je suis un assistant STEM hors-ligne sur TI-Nspire."),
    ("merci", "Avec plaisir! Pose une autre question quand tu veux."),
    ("merci beaucoup", "De rien! Pret pour la prochaine question."),
    ("au revoir", "A bientot!"),
    ("bye", "A bientot!"),
]

GREETINGS_EN: List[Tuple[str, str]] = [
    ("hi", "Hello! Ask a math, physics, or electronics question."),
    ("hello", "Hello! Ask a math, physics, or electronics question."),
    ("hey", "Hi! Ask a math, physics, or electronics question."),
    ("salut", "Hello! Ask a math, physics, or electronics question."),
    ("good morning", "Good morning! Ask a math, physics, or electronics question."),
    ("good evening", "Good evening! Ask a math, physics, or electronics question."),
    ("how are you", "Ready to help! Ask a math, physics, or electronics question."),
    ("help", "Enter a STEM problem (Ohm's law, power, unit conversions, equations, kinematics)."),
    ("who are you", "I am an offline STEM assistant running on TI-Nspire."),
    ("what can you do", "I solve electronics, unit conversion, algebra, and physics problems."),
    ("thanks", "You're welcome! Ask another STEM question anytime."),
    ("thank you", "You're welcome! Ready for your next question."),
    ("bye", "Goodbye!"),
    ("goodbye", "Goodbye!"),
]


def _fmt_num(x: float) -> str:
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer()):
        return str(int(x))
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _sample_resistance(rng: random.Random, max_val: int = 5000) -> str:
    p = rng.random()
    if p < 0.35:
        choices = [r for r in E24_OHMS if r <= max_val]
        return str(rng.choice(choices))
    if p < 0.58:
        return str(rng.randint(1, 9))
    if p < 0.78:
        return str(rng.randint(10, 99))
    if p < 0.92:
        return str(rng.randint(100, min(999, max_val)))
    return str(rng.randint(1000, max(1000, max_val)))


def _sample_voltage(rng: random.Random) -> str:
    p = rng.random()
    if p < 0.35:
        return _fmt_num(rng.choice(VOLTAGES_STD))
    if p < 0.58:
        return str(rng.randint(1, 9))
    if p < 0.85:
        return str(rng.randint(10, 60))
    return _fmt_num(round(rng.uniform(1.0, 24.0), 1))


def _sample_current_a(rng: random.Random) -> str:
    p = rng.random()
    if p < 0.35:
        return _fmt_num(rng.choice(CURRENTS_A_STD))
    if p < 0.65:
        return str(rng.randint(1, 15))
    return _fmt_num(round(rng.uniform(0.1, 9.9), 1))


def _u_volt(rng: random.Random, v: str) -> str:
    return rng.choice([f"{v}V", f"{v} V", f"{v}v", f"{v} v"])


def _u_ohm(rng: random.Random, r: str) -> str:
    return rng.choice([f"{r} ohm", f"{r} ohms", f"{r}ohm"])


def _u_amp(rng: random.Random, i: str) -> str:
    return rng.choice([f"{i} A", f"{i}A", f"{i}a", f"{i} a"])


def _maybe_casual(rng: random.Random, q: str, lang: str) -> str:
    """Apply realistic TI-Nspire student keypad variations to question text only."""
    if rng.random() < 0.35:
        q = q.lower()
    if rng.random() < 0.30 and q.endswith((".", "?")):
        q = q[:-1]
    if rng.random() < 0.08:
        typos = TYPOS_FR if lang == "fr" else TYPOS_EN
        src, dst = rng.choice(typos)
        if src in q:
            q = q.replace(src, dst, 1)
    return q


def _pick(rng: random.Random, options: Sequence[str]) -> str:
    return options[rng.randrange(len(options))]


def _signed_term(val: int, var: str) -> str:
    return f"+ {val}{var}" if val >= 0 else f"- {abs(val)}{var}"


def _signed_const(val: int) -> str:
    return f"+ {val}" if val >= 0 else f"- {abs(val)}"


# ---------------------------------------------------------------------------
# 1. DC/AC Electronics Generators (15+ natural phrasings each)
# ---------------------------------------------------------------------------

def gen_ohms_law(rng: random.Random, lang: str) -> Tuple[str, str]:
    mode = rng.choice(["I", "I", "V", "R"])  # emphasize I=V/R & U/R
    if mode == "I":
        use_kohm = rng.random() < 0.25
        v = _sample_voltage(rng)
        uv = _u_volt(rng, v)
        if use_kohm:
            rk = _fmt_num(rng.choice([1, 1.5, 2, 2.2, 3.3, 4.7, 5, 6.8, 10, 22, 47]))
            ur = f"{rk} kohm"
            if lang == "fr":
                q = _pick(rng, [
                    f"Une tension de {uv} est appliquee a une resistance de {ur}. Calcule le courant en A.",
                    f"Une resistance de {ur} est sous {uv}. Donne l'intensite en A.",
                    f"Calculer I avec U={uv} et R={ur}.",
                    f"resistance {ur} sous {uv} intensite en A",
                    f"Trouve le courant pour {uv} et {ur}.",
                    f"U={uv} R={ur} I=?",
                ])
                a = f"R = <calc>{rk} * 1000</calc> ohm. Loi d'Ohm: I = U / R = <calc>{v} / ({rk} * 1000)</calc> A."
            else:
                q = _pick(rng, [
                    f"A {uv} voltage is applied across a {ur} resistor. Find the current in A.",
                    f"A {ur} resistor is under {uv}. Give the current in A.",
                    f"Calculate I with V={uv} and R={ur}.",
                    f"resistor {ur} under {uv} current in A",
                    f"Find current for {uv} and {ur}.",
                    f"V={uv} R={ur} I=?",
                ])
                a = f"R = <calc>{rk} * 1000</calc> ohm. Ohm's law: I = V / R = <calc>{v} / ({rk} * 1000)</calc> A."
            return _maybe_casual(rng, q, lang), a

        r = _sample_resistance(rng, max_val=2200)
        ur = _u_ohm(rng, r)
        if lang == "fr":
            q = _pick(rng, [
                f"Une resistance {ur} est sous {uv} donne intensite",
                f"une resistance de {ur} est sous {uv} donne l'intensite",
                f"resistance {ur} sous {uv} intensite",
                f"Une pile de {uv} alimente une resistance de {ur}. Calcule le courant.",
                f"Trouve le courant pour {uv} et {ur}.",
                f"Trouve l'intensite avec {ur} sous {uv}.",
                f"Calculer I avec U={uv} et R={ur}.",
                f"Calcule I pour R={ur} et U={uv}.",
                f"U={uv} R={ur} I=?",
                f"R={ur} U={uv} donne I",
                f"Quelle est l'intensite dans une resistance de {ur} sous {uv}?",
                f"Quel courant traverse {ur} alimente par {uv}?",
                f"Donne le courant pour une charge de {ur} sous {uv}.",
                f"Sous {uv}, une resistance de {ur} laisse passer quel courant?",
                f"Loi d'Ohm: U = {uv}, R = {ur}, trouve I.",
                f"courant pour {ur} et {uv}",
                f"{v} sur {r} ohm courant",
                f"{v} sur {r} ohm intensite",
                f"{v}V {r} ohm courant",
                f"{v} avec {r} ohm donne intensite",
                f"{v} dans {r} ohm trouve I",
                f"U={v} R={r} trouve I",
                f"R={r} U={v} courant",
            ])
            a = f"Loi d'Ohm: I = U / R = <calc>{v} / {r}</calc> A."
        else:
            q = _pick(rng, [
                f"A {ur} resistor is under {uv}, give the current.",
                f"resistor {ur} under {uv} current",
                f"A {uv} battery connects to a {ur} resistor. Calculate the current.",
                f"Find the current for {uv} and {ur}.",
                f"Find current when {ur} is across {uv}.",
                f"Calculate I with V={uv} and R={ur}.",
                f"Compute I for R={ur} and V={uv}.",
                f"V={uv} R={ur} I=?",
                f"R={ur} V={uv} find I",
                f"What current flows through a {ur} resistor at {uv}?",
                f"Give the current for a {ur} load powered by {uv}.",
                f"How much current passes through {ur} under {uv}?",
                f"Ohm's law: V = {uv}, R = {ur}, find I.",
                f"Determine I when voltage is {uv} and resistance is {ur}.",
                f"current for {ur} and {uv}",
                f"{v} across {r} ohm find current",
                f"{v}V {r} ohm current",
                f"{v} over {r} ohm current",
                f"{v} on {r} ohm give current",
                f"{v} with {r} ohm find I",
                f"V={v} R={r} find I",
                f"R={r} V={v} current",
            ])
            a = f"Ohm's law: I = V / R = <calc>{v} / {r}</calc> A."
        return _maybe_casual(rng, q, lang), a

    if mode == "V":
        use_ma = rng.random() < 0.30
        r = _sample_resistance(rng, max_val=2200)
        ur = _u_ohm(rng, r)
        if use_ma:
            i_ma = str(rng.choice(CURRENTS_MA_STD))
            if lang == "fr":
                q = _pick(rng, [
                    f"Un courant de {i_ma} mA traverse une resistance de {ur}. Calcule la tension.",
                    f"resistance {ur} courant {i_ma} mA tension",
                    f"Calculer U avec R={ur} et I={i_ma} mA.",
                    f"Trouve la tension pour {i_ma} mA dans {ur}.",
                    f"I={i_ma} mA R={ur} U=?",
                ])
                a = f"I = <calc>{i_ma} / 1000</calc> A. Loi d'Ohm: U = R * I = <calc>{r} * ({i_ma} / 1000)</calc> V."
            else:
                q = _pick(rng, [
                    f"A {i_ma} mA current flows through a {ur} resistor. Find the voltage.",
                    f"resistor {ur} current {i_ma} mA voltage",
                    f"Calculate V with R={ur} and I={i_ma} mA.",
                    f"Find voltage for {i_ma} mA across {ur}.",
                    f"I={i_ma} mA R={ur} V=?",
                ])
                a = f"I = <calc>{i_ma} / 1000</calc> A. Ohm's law: V = I * R = <calc>({i_ma} / 1000) * {r}</calc> V."
            return _maybe_casual(rng, q, lang), a

        i_a = _sample_current_a(rng)
        ui = _u_amp(rng, i_a)
        if lang == "fr":
            q = _pick(rng, [
                f"Un courant de {ui} traverse une resistance de {ur}. Quelle est la tension?",
                f"Calcule la tension aux bornes de {ur} avec un courant de {ui}.",
                f"Une resistance {ur} parcourue par {ui} donne quelle tension?",
                f"resistance {ur} courant {ui} tension",
                f"Calculer U avec I={ui} et R={ur}.",
                f"Trouve U pour R={ur} et I={ui}.",
                f"I={ui} R={ur} U=?",
                f"R={ur} I={ui} donne U",
                f"Donne la tension pour {ui} dans {ur}.",
                f"Loi d'Ohm: I = {ui}, R = {ur}, calcule U.",
            ])
            a = f"Loi d'Ohm: U = R * I = <calc>{r} * {i_a}</calc> V."
        else:
            q = _pick(rng, [
                f"A {ui} current flows through a {ur} resistor. What is the voltage drop?",
                f"Find the voltage across a {ur} resistor carrying {ui}.",
                f"resistor {ur} current {ui} voltage",
                f"Calculate V with I={ui} and R={ur}.",
                f"Find V for R={ur} and I={ui}.",
                f"I={ui} R={ur} V=?",
                f"R={ur} I={ui} find V",
                f"Give the voltage drop across {ur} at {ui}.",
                f"Ohm's law: I = {ui}, R = {ur}, find V.",
                f"Compute voltage when current is {ui} and resistance is {ur}.",
            ])
            a = f"Ohm's law: V = I * R = <calc>{i_a} * {r}</calc> V."
        return _maybe_casual(rng, q, lang), a

    # mode == "R"
    v = _sample_voltage(rng)
    i_a = _sample_current_a(rng)
    uv = _u_volt(rng, v)
    ui = _u_amp(rng, i_a)
    if lang == "fr":
        q = _pick(rng, [
            f"Une resistance consomme {ui} sous {uv}. Calcule sa valeur.",
            f"Sous {uv}, le courant est de {ui}. Trouve la resistance R.",
            f"Calculer R avec U={uv} et I={ui}.",
            f"tension {uv} courant {ui} resistance",
            f"U={uv} I={ui} R=?",
            f"I={ui} U={uv} donne R",
            f"Quelle resistance faut-il pour avoir {ui} sous {uv}?",
            f"Donne R pour U={uv} et I={ui}.",
        ])
        a = f"Loi d'Ohm: R = U / I = <calc>{v} / {i_a}</calc> ohm."
    else:
        q = _pick(rng, [
            f"A resistor draws {ui} from a {uv} source. Find its resistance.",
            f"Under {uv}, current is {ui}. Calculate resistance R.",
            f"Calculate R with V={uv} and I={ui}.",
            f"voltage {uv} current {ui} resistance",
            f"V={uv} I={ui} R=?",
            f"I={ui} V={uv} find R",
            f"What resistance gives {ui} at {uv}?",
            f"Give R for V={uv} and I={ui}.",
        ])
        a = f"Ohm's law: R = V / I = <calc>{v} / {i_a}</calc> ohm."
    return _maybe_casual(rng, q, lang), a


def gen_series_resistors(rng: random.Random, lang: str) -> Tuple[str, str]:
    v = _sample_voltage(rng)
    uv = _u_volt(rng, v)
    n_res = 2 if rng.random() < 0.72 else 3
    if n_res == 2:
        r1 = _sample_resistance(rng, max_val=2200)
        r2 = _sample_resistance(rng, max_val=2200)
        ur1, ur2 = _u_ohm(rng, r1), _u_ohm(rng, r2)
        if lang == "fr":
            q = _pick(rng, [
                f"Une source de {uv} alimente deux resistances de {ur1} et {ur2} en serie. Calcule le courant.",
                f"Deux resistances de {ur1} et {ur2} sont en serie sous {uv}. Trouve R totale et le courant.",
                f"{ur1} et {ur2} en serie sous {uv} donne intensite",
                f"serie R1={ur1} R2={ur2} U={uv} courant",
                f"Calcule R et I pour {ur1} et {ur2} en serie avec {uv}.",
                f"Resistance totale et courant pour {ur1} en serie avec {ur2} sous {uv}.",
                f"R1={ur1} R2={ur2} en serie sous {uv} I=?",
                f"Sous {uv}, {ur1} et {ur2} sont en serie. Quel est le courant?",
            ])
            a = (
                f"Serie: R = R1 + R2 = <calc>{r1} + {r2}</calc> ohm. "
                f"Courant I = U / R = <calc>{v} / ({r1} + {r2})</calc> A."
            )
        else:
            q = _pick(rng, [
                f"A {uv} source feeds a {ur1} and {ur2} resistor in series. Find the current.",
                f"Two resistors of {ur1} and {ur2} are in series across {uv}. Compute total R and current.",
                f"{ur1} and {ur2} in series under {uv} find current",
                f"series R1={ur1} R2={ur2} V={uv} current",
                f"Calculate R and I for {ur1} and {ur2} in series with {uv}.",
                f"Total resistance and current for {ur1} in series with {ur2} at {uv}.",
                f"R1={ur1} R2={ur2} in series across {uv} I=?",
                f"Under {uv}, {ur1} and {ur2} are in series. What is the current?",
            ])
            a = (
                f"Series: R = R1 + R2 = <calc>{r1} + {r2}</calc> ohm. "
                f"Current I = V / R = <calc>{v} / ({r1} + {r2})</calc> A."
            )
    else:
        r1, r2, r3 = (_sample_resistance(rng, max_val=1500) for _ in range(3))
        ur1, ur2, ur3 = _u_ohm(rng, r1), _u_ohm(rng, r2), _u_ohm(rng, r3)
        if lang == "fr":
            q = _pick(rng, [
                f"Trois resistances de {ur1}, {ur2} et {ur3} sont en serie avec {uv}. Calcule le courant.",
                f"{ur1}, {ur2}, {ur3} en serie sous {uv} trouve R totale et I.",
                f"serie R1={ur1} R2={ur2} R3={ur3} U={uv} courant",
            ])
            a = (
                f"Serie: R = <calc>{r1} + {r2} + {r3}</calc> ohm. "
                f"Courant I = U / R = <calc>{v} / ({r1} + {r2} + {r3})</calc> A."
            )
        else:
            q = _pick(rng, [
                f"Three resistors of {ur1}, {ur2}, and {ur3} are in series with a {uv} source. Find the current.",
                f"{ur1}, {ur2}, {ur3} in series across {uv} find total R and I.",
                f"series R1={ur1} R2={ur2} R3={ur3} V={uv} current",
            ])
            a = (
                f"Series: R = <calc>{r1} + {r2} + {r3}</calc> ohm. "
                f"Current I = V / R = <calc>{v} / ({r1} + {r2} + {r3})</calc> A."
            )
    return _maybe_casual(rng, q, lang), a


def gen_parallel_resistors(rng: random.Random, lang: str) -> Tuple[str, str]:
    r1 = _sample_resistance(rng, max_val=2200)
    r2 = _sample_resistance(rng, max_val=2200)
    ur1, ur2 = _u_ohm(rng, r1), _u_ohm(rng, r2)
    if rng.random() < 0.45:
        v = _sample_voltage(rng)
        uv = _u_volt(rng, v)
        if lang == "fr":
            q = _pick(rng, [
                f"Une source de {uv} alimente {ur1} et {ur2} en parallele. Calcule Req et le courant total.",
                f"{ur1} et {ur2} en parallele sous {uv} donne Req et intensite.",
                f"parallele R1={ur1} R2={ur2} U={uv} courant",
                f"Sous {uv}, deux resistances {ur1} et {ur2} en parallele. Trouve Req et I.",
            ])
            a = (
                f"Parallele: Req = (R1 * R2) / (R1 + R2) = <calc>({r1} * {r2}) / ({r1} + {r2})</calc> ohm. "
                f"Courant I = <calc>{v} * (1 / {r1} + 1 / {r2})</calc> A."
            )
        else:
            q = _pick(rng, [
                f"A {uv} supply drives {ur1} and {ur2} resistors in parallel. Find equivalent R and total current.",
                f"{ur1} and {ur2} in parallel under {uv} find Req and current.",
                f"parallel R1={ur1} R2={ur2} V={uv} current",
                f"Across {uv}, {ur1} and {ur2} are in parallel. Compute Req and I.",
            ])
            a = (
                f"Parallel: Req = (R1 * R2) / (R1 + R2) = <calc>({r1} * {r2}) / ({r1} + {r2})</calc> ohm. "
                f"Current I = <calc>{v} * (1 / {r1} + 1 / {r2})</calc> A."
            )
    else:
        if lang == "fr":
            q = _pick(rng, [
                f"Deux resistances de {ur1} et {ur2} sont montees en parallele. Calcule la resistance equivalente.",
                f"Trouve la resistance equivalente de {ur1} et {ur2} en parallele.",
                f"parallele {ur1} et {ur2} Req",
                f"R1={ur1} R2={ur2} en parallele Req=?",
            ])
            a = f"Parallele: Req = (R1 * R2) / (R1 + R2) = <calc>({r1} * {r2}) / ({r1} + {r2})</calc> ohm."
        else:
            q = _pick(rng, [
                f"Two resistors of {ur1} and {ur2} are connected in parallel. Find the equivalent resistance.",
                f"Calculate the parallel resistance of {ur1} and {ur2}.",
                f"parallel {ur1} and {ur2} Req",
                f"R1={ur1} R2={ur2} in parallel Req=?",
            ])
            a = f"Parallel: Req = (R1 * R2) / (R1 + R2) = <calc>({r1} * {r2}) / ({r1} + {r2})</calc> ohm."
    return _maybe_casual(rng, q, lang), a


def gen_voltage_divider(rng: random.Random, lang: str) -> Tuple[str, str]:
    vin = _sample_voltage(rng)
    r1 = _sample_resistance(rng, max_val=4700)
    r2 = _sample_resistance(rng, max_val=4700)
    uv = _u_volt(rng, vin)
    ur1, ur2 = _u_ohm(rng, r1), _u_ohm(rng, r2)
    if lang == "fr":
        q = _pick(rng, [
            f"Un pont diviseur a Vin = {uv}, R1 = {ur1} en haut et R2 = {ur2} en bas. Calcule Vout.",
            f"Avec Vin = {uv}, R1 = {ur1} et R2 = {ur2}, trouve la tension Vout aux bornes de R2.",
            f"diviseur de tension Vin={uv} R1={ur1} R2={ur2} Vout",
            f"Pont diviseur: U={uv}, R1={ur1}, R2={ur2}. Donne Vout.",
        ])
        a = f"Pont diviseur: Vout = Vin * R2 / (R1 + R2) = <calc>{vin} * {r2} / ({r1} + {r2})</calc> V."
    else:
        q = _pick(rng, [
            f"A voltage divider has Vin = {uv}, top resistor R1 = {ur1}, and bottom R2 = {ur2}. Find Vout.",
            f"Given Vin = {uv} with R1 = {ur1} and R2 = {ur2} in a divider, calculate Vout across R2.",
            f"voltage divider Vin={uv} R1={ur1} R2={ur2} Vout",
            f"Divider: V={uv}, R1={ur1}, R2={ur2}. Give Vout.",
        ])
        a = f"Voltage divider: Vout = Vin * R2 / (R1 + R2) = <calc>{vin} * {r2} / ({r1} + {r2})</calc> V."
    return _maybe_casual(rng, q, lang), a


def gen_electrical_power(rng: random.Random, lang: str) -> Tuple[str, str]:
    variant = rng.choice(["VI", "I2R", "V2R"])
    if variant == "VI":
        v = _sample_voltage(rng)
        i_a = _sample_current_a(rng)
        uv, ui = _u_volt(rng, v), _u_amp(rng, i_a)
        if lang == "fr":
            q = _pick(rng, [
                f"Une charge fonctionne sous {uv} et consomme {ui}. Calcule la puissance electrique.",
                f"Calcule la puissance P pour U={uv} et I={ui}.",
                f"puissance pour I={ui} et U={uv}",
                f"U={uv} I={ui} P=?",
                f"Donne P en watts pour {uv} et {ui}.",
            ])
            a = f"Puissance: P = U * I = <calc>{v} * {i_a}</calc> W."
        else:
            q = _pick(rng, [
                f"A load operates at {uv} and draws {ui}. Calculate the electrical power.",
                f"Calculate power P for V={uv} and I={ui}.",
                f"power for I={ui} and V={uv}",
                f"V={uv} I={ui} P=?",
                f"Give power in watts for {uv} and {ui}.",
            ])
            a = f"Power: P = V * I = <calc>{v} * {i_a}</calc> W."
    elif variant == "I2R":
        i_a = _sample_current_a(rng)
        r = _sample_resistance(rng, max_val=1000)
        ui, ur = _u_amp(rng, i_a), _u_ohm(rng, r)
        if lang == "fr":
            q = _pick(rng, [
                f"Un courant de {ui} traverse une resistance de {ur}. Quelle puissance est dissipee?",
                f"puissance pour I={ui} et R={ur}",
                f"Calculer P avec R={ur} et I={ui}.",
                f"Calcule la puissance dissipee dans {ur} parcourue par {ui}.",
                f"I={ui} R={ur} P=?",
                f"resistance {ur} courant {ui} puissance",
            ])
            a = f"Puissance: P = I^2 * R = <calc>{i_a}^2 * {r}</calc> W."
        else:
            q = _pick(rng, [
                f"A {ui} current passes through a {ur} resistor. How much power is dissipated?",
                f"power for I={ui} and R={ur}",
                f"Calculate P with R={ur} and I={ui}.",
                f"Find power dissipated in {ur} carrying {ui}.",
                f"I={ui} R={ur} P=?",
                f"resistor {ur} current {ui} power",
            ])
            a = f"Power: P = I^2 * R = <calc>{i_a}^2 * {r}</calc> W."
    else:
        v = _sample_voltage(rng)
        r = _sample_resistance(rng, max_val=1000)
        uv, ur = _u_volt(rng, v), _u_ohm(rng, r)
        if lang == "fr":
            q = _pick(rng, [
                f"Une resistance de {ur} est branchee sur {uv}. Calcule la puissance dissipee.",
                f"puissance pour U={uv} et R={ur}",
                f"Calculer P avec R={ur} et U={uv}.",
                f"U={uv} R={ur} P=?",
                f"resistance {ur} sous {uv} puissance",
            ])
            a = f"Puissance: P = U^2 / R = <calc>{v}^2 / {r}</calc> W."
        else:
            q = _pick(rng, [
                f"A {ur} resistor is connected across a {uv} source. Find the dissipated power.",
                f"power for V={uv} and R={ur}",
                f"Calculate P with R={ur} and V={uv}.",
                f"V={uv} R={ur} P=?",
                f"resistor {ur} under {uv} power",
            ])
            a = f"Power: P = V^2 / R = <calc>{v}^2 / {r}</calc> W."
    return _maybe_casual(rng, q, lang), a


def gen_rc_rl_time_constant(rng: random.Random, lang: str) -> Tuple[str, str]:
    if rng.random() < 0.6:
        rk = _fmt_num(rng.choice([1, 2.2, 4.7, 10, 22, 47, 100]))
        c_uf = _fmt_num(rng.choice(CAPS_UF))
        if lang == "fr":
            q = _pick(rng, [
                f"Un circuit RC a R = {rk} kohm et C = {c_uf} uF. Calcule la constante de temps tau en secondes.",
                f"constante de temps RC pour R={rk} kohm C={c_uf} uF",
                f"RC: R={rk} kohm, C={c_uf} uF. Trouve tau en s.",
            ])
            a = f"R = <calc>{rk} * 1000</calc> ohm. Constante tau = R * C = <calc>{rk} * 1000 * {c_uf} / 1000000</calc> s."
        else:
            q = _pick(rng, [
                f"An RC circuit has R = {rk} kohm and C = {c_uf} uF. Find the time constant tau in seconds.",
                f"RC time constant for R={rk} kohm C={c_uf} uF",
                f"RC: R={rk} kohm, C={c_uf} uF. Find tau in s.",
            ])
            a = f"R = <calc>{rk} * 1000</calc> ohm. Time constant tau = R * C = <calc>{rk} * 1000 * {c_uf} / 1000000</calc> s."
    else:
        l_mh = _fmt_num(rng.choice(INDS_MH))
        r = _sample_resistance(rng, max_val=1000)
        ur = _u_ohm(rng, r)
        if lang == "fr":
            q = _pick(rng, [
                f"Un circuit RL a L = {l_mh} mH et R = {ur}. Calcule la constante de temps tau en secondes.",
                f"constante de temps RL pour L={l_mh} mH R={ur}",
                f"RL: L={l_mh} mH, R={ur}. Trouve tau en s.",
            ])
            a = f"L = <calc>{l_mh} / 1000</calc> H. Constante tau = L / R = <calc>({l_mh} / 1000) / {r}</calc> s."
        else:
            q = _pick(rng, [
                f"An RL circuit has L = {l_mh} mH and R = {ur}. Calculate the time constant tau in seconds.",
                f"RL time constant for L={l_mh} mH R={ur}",
                f"RL: L={l_mh} mH, R={ur}. Find tau in s.",
            ])
            a = f"L = <calc>{l_mh} / 1000</calc> H. Time constant tau = L / R = <calc>({l_mh} / 1000) / {r}</calc> s."
    return _maybe_casual(rng, q, lang), a


def gen_ac_reactance(rng: random.Random, lang: str) -> Tuple[str, str]:
    f = rng.choice(FREQS_HZ)
    if rng.random() < 0.5:
        c_uf = _fmt_num(rng.choice(CAPS_UF))
        if lang == "fr":
            q = _pick(rng, [
                f"Calcule la reactance capacitive Xc d'un condensateur de {c_uf} uF a {f} Hz.",
                f"reactance Xc pour C={c_uf} uF et f={f} Hz",
                f"Trouve Xc d'une capacite {c_uf} uF a {f} Hz.",
            ])
            a = f"Xc = 1 / (2 * pi * f * C) = <calc>1000000 / (2 * {PI_STR} * {f} * {c_uf})</calc> ohm."
        else:
            q = _pick(rng, [
                f"Find the capacitive reactance Xc of a {c_uf} uF capacitor at {f} Hz.",
                f"reactance Xc for C={c_uf} uF and f={f} Hz",
                f"Calculate Xc of {c_uf} uF at {f} Hz.",
            ])
            a = f"Xc = 1 / (2 * pi * f * C) = <calc>1000000 / (2 * {PI_STR} * {f} * {c_uf})</calc> ohm."
    else:
        l_mh = _fmt_num(rng.choice(INDS_MH))
        if lang == "fr":
            q = _pick(rng, [
                f"Calcule la reactance inductive XL d'une bobine de {l_mh} mH a {f} Hz.",
                f"reactance XL pour L={l_mh} mH et f={f} Hz",
                f"Trouve XL d'une inductance {l_mh} mH a {f} Hz.",
            ])
            a = f"XL = 2 * pi * f * L = <calc>2 * {PI_STR} * {f} * ({l_mh} / 1000)</calc> ohm."
        else:
            q = _pick(rng, [
                f"Find the inductive reactance XL of a {l_mh} mH inductor at {f} Hz.",
                f"reactance XL for L={l_mh} mH and f={f} Hz",
                f"Calculate XL of {l_mh} mH at {f} Hz.",
            ])
            a = f"XL = 2 * pi * f * L = <calc>2 * {PI_STR} * {f} * ({l_mh} / 1000)</calc> ohm."
    return _maybe_casual(rng, q, lang), a


# ---------------------------------------------------------------------------
# 2. SI Unit Conversion Generators
# ---------------------------------------------------------------------------

def gen_unit_conversion(rng: random.Random, lang: str) -> Tuple[str, str]:
    kind = rng.choice(["mA_A", "A_mA", "kohm_ohm", "ohm_kohm", "Mohm_kohm", "uF_nF", "nF_pF", "MHz_kHz", "kmh_ms", "ms_kmh"])
    if kind == "mA_A":
        val = str(rng.randint(1, 2500))
        src_u, dst_u, expr = "mA", "A", f"{val} / 1000"
    elif kind == "A_mA":
        val = _fmt_num(round(rng.uniform(0.01, 5.0), 2))
        src_u, dst_u, expr = "A", "mA", f"{val} * 1000"
    elif kind == "kohm_ohm":
        val = _fmt_num(rng.choice([0.47, 1, 1.2, 2.2, 3.3, 4.7, 6.8, 10, 15, 47, 100, rng.randint(1, 50)]))
        src_u, dst_u, expr = "kohm", "ohm", f"{val} * 1000"
    elif kind == "ohm_kohm":
        val = str(rng.randint(50, 50000))
        src_u, dst_u, expr = "ohm", "kohm", f"{val} / 1000"
    elif kind == "Mohm_kohm":
        val = _fmt_num(rng.choice([0.22, 0.47, 1, 1.5, 2.2, 4.7, 10]))
        src_u, dst_u, expr = "Mohm", "kohm", f"{val} * 1000"
    elif kind == "uF_nF":
        val = _fmt_num(rng.choice([0.01, 0.047, 0.1, 0.22, 0.47, 1, 2.2, 4.7, 10, 22, 47]))
        src_u, dst_u, expr = "uF", "nF", f"{val} * 1000"
    elif kind == "nF_pF":
        val = _fmt_num(rng.choice([0.1, 0.22, 0.47, 1, 2.2, 4.7, 10, 22, 47, 100]))
        src_u, dst_u, expr = "nF", "pF", f"{val} * 1000"
    elif kind == "MHz_kHz":
        val = _fmt_num(rng.choice([0.5, 1, 1.2, 2.4, 4, 8, 12, 16, 25, 48, 132]))
        src_u, dst_u, expr = "MHz", "kHz", f"{val} * 1000"
    elif kind == "kmh_ms":
        val = str(rng.randint(10, 200))
        src_u, dst_u, expr = "km/h", "m/s", f"{val} / 3.6"
    else:
        val = str(rng.randint(2, 60))
        src_u, dst_u, expr = "m/s", "km/h", f"{val} * 3.6"

    if lang == "fr":
        q = _pick(rng, [
            f"Convertis {val} {src_u} en {dst_u}.",
            f"Conversion: {val} {src_u} en {dst_u}",
            f"{val} {src_u} = ? {dst_u}",
            f"Combien font {val} {src_u} en {dst_u}?",
        ])
    else:
        q = _pick(rng, [
            f"Convert {val} {src_u} to {dst_u}.",
            f"Conversion: {val} {src_u} to {dst_u}",
            f"{val} {src_u} = ? {dst_u}",
            f"How many {dst_u} is {val} {src_u}?",
        ])
    a = f"{val} {src_u} = <calc>{expr}</calc> {dst_u}."
    return _maybe_casual(rng, q, lang), a


# ---------------------------------------------------------------------------
# 3. Algebra & Physics Generators
# ---------------------------------------------------------------------------

def gen_linear_equation(rng: random.Random, lang: str) -> Tuple[str, str]:
    a_coef = rng.randint(2, 15)
    b_coef = rng.randint(-35, 35)
    if b_coef == 0:
        b_coef = 7
    c_val = rng.randint(-50, 80)
    eq = f"{a_coef}x {_signed_const(b_coef)} = {c_val}"
    rhs = f"{c_val} - {b_coef}" if b_coef > 0 else f"{c_val} + {abs(b_coef)}"
    if lang == "fr":
        q = _pick(rng, [
            f"Resous pour x : {eq}.",
            f"Trouve x dans l'equation {eq}.",
            f"resoudre {eq}",
            f"equation {eq} trouve x",
        ])
        ans = f"On isole {a_coef}x = <calc>{rhs}</calc>. Donc x = <calc>({rhs}) / {a_coef}</calc>."
    else:
        q = _pick(rng, [
            f"Solve for x: {eq}.",
            f"Find x in the linear equation {eq}.",
            f"solve {eq}",
            f"equation {eq} find x",
        ])
        ans = f"Isolate {a_coef}x = <calc>{rhs}</calc>. Then x = <calc>({rhs}) / {a_coef}</calc>."
    return _maybe_casual(rng, q, lang), ans


def gen_quadratic_roots(rng: random.Random, lang: str) -> Tuple[str, str]:
    a_c = rng.choice([1, 1, 2, 3])
    r1 = rng.randint(-9, 9)
    r2 = rng.randint(-9, 9)
    b_c = -a_c * (r1 + r2)
    c_c = a_c * r1 * r2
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

    if lang == "fr":
        q = _pick(rng, [
            f"Trouve les racines reelles de {eq}.",
            f"Resous l'equation {eq}.",
            f"racines de {eq}",
        ])
        if r1 == r2:
            ans = f"Discriminant D = <calc>{disc_expr}</calc>. Racine double x = <calc>{neg_b} / {denom}</calc>."
        else:
            root1 = f"({neg_b} + ({disc_expr})^0.5) / {denom}"
            root2 = f"({neg_b} - ({disc_expr})^0.5) / {denom}"
            ans = f"D = <calc>{disc_expr}</calc>. Racines: x1 = <calc>{root1}</calc>, x2 = <calc>{root2}</calc>."
    else:
        q = _pick(rng, [
            f"Find the real roots of {eq}.",
            f"Solve the quadratic {eq}.",
            f"roots of {eq}",
        ])
        if r1 == r2:
            ans = f"Discriminant D = <calc>{disc_expr}</calc>. Double root x = <calc>{neg_b} / {denom}</calc>."
        else:
            root1 = f"({neg_b} + ({disc_expr})^0.5) / {denom}"
            root2 = f"({neg_b} - ({disc_expr})^0.5) / {denom}"
            ans = f"D = <calc>{disc_expr}</calc>. Roots: x1 = <calc>{root1}</calc>, x2 = <calc>{root2}</calc>."
    return _maybe_casual(rng, q, lang), ans


def gen_kinematics(rng: random.Random, lang: str) -> Tuple[str, str]:
    mode = rng.choice(["dist", "vel", "accel", "fall"])
    if mode == "dist":
        v = rng.randint(0, 25)
        a = _fmt_num(rng.choice([1, 1.5, 2, 2.5, 3, 4, 5, 9.81]))
        t = rng.randint(1, 15)
        if lang == "fr":
            q = _pick(rng, [
                f"Un objet part a {v} m/s avec une acceleration de {a} m/s^2 pendant {t} s. Calcule la distance.",
                f"distance pour v0={v} m/s a={a} m/s^2 t={t} s",
                f"Cinematique: v={v} m/s, a={a} m/s^2, t={t} s. Trouve d.",
            ])
            ans = f"Distance: d = v*t + 0.5*a*t^2 = <calc>{v} * {t} + 0.5 * {a} * {t}^2</calc> m."
        else:
            q = _pick(rng, [
                f"An object starts at {v} m/s with acceleration {a} m/s^2 for {t} s. Find the distance.",
                f"distance for v0={v} m/s a={a} m/s^2 t={t} s",
                f"Kinematics: v={v} m/s, a={a} m/s^2, t={t} s. Find d.",
            ])
            ans = f"Distance: d = v*t + 0.5*a*t^2 = <calc>{v} * {t} + 0.5 * {a} * {t}^2</calc> m."
    elif mode == "vel":
        v0 = rng.randint(0, 30)
        a = _fmt_num(rng.choice([1.5, 2, 3, 4, 5, -2, -3]))
        t = rng.randint(2, 10)
        a_expr = f"({a})" if str(a).startswith("-") else a
        if lang == "fr":
            q = _pick(rng, [
                f"Une voiture part a {v0} m/s avec une acceleration de {a} m/s^2 pendant {t} s. Calcule sa vitesse finale.",
                f"vitesse finale pour v0={v0} m/s a={a} m/s^2 t={t} s",
            ])
            ans = f"Vitesse finale: v = v0 + a*t = <calc>{v0} + {a_expr} * {t}</calc> m/s."
        else:
            q = _pick(rng, [
                f"A car starts at {v0} m/s and accelerates at {a} m/s^2 for {t} s. Find final velocity.",
                f"final velocity for v0={v0} m/s a={a} m/s^2 t={t} s",
            ])
            ans = f"Final velocity: v = v0 + a*t = <calc>{v0} + {a_expr} * {t}</calc> m/s."
    elif mode == "accel":
        vi = rng.randint(0, 20)
        vf = vi + rng.randint(4, 35)
        t = rng.randint(2, 12)
        if lang == "fr":
            q = _pick(rng, [
                f"La vitesse passe de {vi} m/s a {vf} m/s en {t} s. Calcule l'acceleration.",
                f"acceleration de {vi} m/s a {vf} m/s en {t} s",
            ])
            ans = f"Acceleration: a = (vf - vi) / t = <calc>({vf} - {vi}) / {t}</calc> m/s^2."
        else:
            q = _pick(rng, [
                f"Speed increases from {vi} m/s to {vf} m/s in {t} s. Calculate the acceleration.",
                f"acceleration from {vi} m/s to {vf} m/s in {t} s",
            ])
            ans = f"Acceleration: a = (vf - vi) / t = <calc>({vf} - {vi}) / {t}</calc> m/s^2."
    else:
        t = _fmt_num(rng.choice([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8]))
        if lang == "fr":
            q = _pick(rng, [
                f"Une pierre tombe sans vitesse initiale pendant {t} s avec g = 9.81 m/s^2. Calcule la hauteur de chute.",
                f"chute libre pendant {t} s hauteur",
            ])
            ans = f"Hauteur: h = 0.5 * g * t^2 = <calc>0.5 * 9.81 * {t}^2</calc> m."
        else:
            q = _pick(rng, [
                f"A stone drops from rest for {t} s under g = 9.81 m/s^2. How far does it fall?",
                f"free fall for {t} s distance",
            ])
            ans = f"Height: h = 0.5 * g * t^2 = <calc>0.5 * 9.81 * {t}^2</calc> m."
    return _maybe_casual(rng, q, lang), ans


def gen_greeting(rng: random.Random, lang: str) -> Tuple[str, str]:
    table = GREETINGS_FR if lang == "fr" else GREETINGS_EN
    q, a = rng.choice(table)
    if rng.random() < 0.25:
        q = q + rng.choice(["!", " ?", ""])
    return q, a


GENERATORS: List[Tuple[int, Callable[[random.Random, str], Tuple[str, str]], bool]] = [
    # DC/AC Electronics (~55%), bool = requires_calc
    (18, gen_ohms_law, True),
    (11, gen_series_resistors, True),
    (8, gen_parallel_resistors, True),
    (6, gen_voltage_divider, True),
    (10, gen_electrical_power, True),
    (4, gen_rc_rl_time_constant, True),
    (4, gen_ac_reactance, True),
    # SI Unit Conversions (~15%)
    (15, gen_unit_conversion, True),
    # Algebra & Physics (~23%)
    (9, gen_linear_equation, True),
    (7, gen_quadratic_roots, True),
    (7, gen_kinematics, True),
    # Conversational greeting & help fallbacks (~1.2%)
    (1, gen_greeting, False),
]


def build_weighted_pool() -> List[Tuple[Callable[[random.Random, str], Tuple[str, str]], bool]]:
    pool: List[Tuple[Callable[[random.Random, str], Tuple[str, str]], bool]] = []
    for weight, fn, req_calc in GENERATORS:
        pool.extend([(fn, req_calc)] * weight)
    return pool


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EN or FR synthetic STEM dataset.")
    parser.add_argument("--lang", choices=["en", "fr"], required=True, help="Target language")
    parser.add_argument("--num_samples", type=int, default=250000, help="Number of Q/A samples")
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
    total_greetings = 0
    max_calc_len = 0
    samples_preview: List[str] = []

    with open(out_path, "w", encoding="ascii", newline="\n") as f:
        for i in range(args.num_samples):
            gen_fn, req_calc = pool[rng.randrange(len(pool))]
            q_raw, a_raw = gen_fn(rng, args.lang)
            q_clean = sanitize_ascii(q_raw)
            a_clean = sanitize_ascii(a_raw)
            sample = f"Q: {q_clean}\nA: {a_clean}"

            if not is_strict_ascii(sample):
                raise ValueError(f"Non-ASCII character leaked into sample {i}: {sample!r}")

            calc_checks = validate_calc_tags(a_clean)
            if req_calc and not calc_checks:
                raise ValueError(f"No <calc> tag found in STEM sample {i}: {sample!r}")
            if not req_calc:
                total_greetings += 1
            for expr, _res, err in calc_checks:
                if err != 0:
                    raise ValueError(f"Invalid <calc> expr ({err}) in sample {i}: {expr!r}")
                if len(expr) > max_calc_len:
                    max_calc_len = len(expr)
                total_calc_tags += 1

            f.write(sample)
            f.write("<|endoftext|>\n")

            if i < 4:
                samples_preview.append(sample)

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(
        f"Generated {args.num_samples:,} {args.lang.upper()} samples -> {out_path} ({size_mb:.2f} MB)"
    )
    print(
        f"Validated {total_calc_tags:,} <calc> expressions (0 errors, max expr len = {max_calc_len} chars, "
        f"greetings = {total_greetings:,})"
    )
    print("--- Sample previews ---")
    for idx, s in enumerate(samples_preview, 1):
        print(f"[{idx}]\n{s}")


if __name__ == "__main__":
    main()
