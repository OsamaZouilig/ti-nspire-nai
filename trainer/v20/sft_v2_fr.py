#!/usr/bin/env python3
"""
nAI v2.0 OOD-Hardened French Stage 2 STEM SFT.

Directly addresses all 7 failure modes from the v1.2 42-prompt OOD audit:
  1. Format & typo robustness (~40% lowercase units, dropped apostrophes/accents, shorthand)
  2. Multi-step 2-step chained derivations (series R -> I -> P; U,R,t -> P -> E; F,m -> a -> d)
  3. Expanded physics constants, trigonometry, pH, Snell, LC resonance, binary->dec, raw arithmetic
  4. Chain-rule derivatives and exact definite integrals
  5. 15% Stage-1 French STEM replay + Q4_0 STE-QAT + early-stop floor (step >= 800)
  6. Singularity & domain guardrails (R=0 court-circuit, sqrt(-n), racines complexes)
  7. Clean polite French refusals strictly for non-STEM topics (100% ASCII replies)
"""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
from typing import Callable, List, Sequence, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINER_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
for p in (TRAINER_ROOT, SCRIPT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from math_eval import sanitize_ascii  # noqa: E402
from sft_common import run_sft_training  # noqa: E402

E24 = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 22, 33, 47, 68, 100, 120, 150, 220, 330, 470, 680, 1000]


def _fmt(x: float) -> str:
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer()):
        return str(int(x))
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _pick(rng: random.Random, seq: Sequence[str]) -> str:
    return seq[rng.randrange(len(seq))]


def augment_casual_fr(rng: random.Random, q: str) -> str:
    """Apply ~40% TI-Nspire ASCII keypad & casual shorthand perturbation to French prompts."""
    s = sanitize_ascii(q) if rng.random() < 0.70 else q
    if rng.random() > 0.45:
        return s
    if rng.random() < 0.70:
        s = re.sub(r"(\d)\s+(mA|kohm|Mohm|ohm|ohms|ms|km/h|MHz|kHz|uF|mH|kg|Hz|V|A|W|N|s|g)\b", r"\1\2", s)
    if rng.random() < 0.65:
        s = s.lower()
    if rng.random() < 0.60:
        s = s.replace("'", " ")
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


def _num_u(rng: random.Random) -> str:
    if rng.random() < 0.55:
        return _fmt(rng.choice([1.5, 3.3, 5, 6, 9, 10, 12, 15, 18, 24, 36, 48, 100, 120]))
    return str(rng.randint(2, 30))


def _num_i(rng: random.Random) -> str:
    if rng.random() < 0.60:
        return _fmt(rng.choice([0.1, 0.2, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 8]))
    return str(rng.randint(1, 10))


def gen_ohms_power_fr(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["I", "U", "R_ma", "P_ui", "P_u_ma", "P_i2r"])
    u = _num_u(rng)
    r = _num_r(rng, 470)
    ia = _num_i(rng)
    u_sym = rng.choice(["U", "V"])

    if kind == "I":
        q = _pick(rng, [
            f"I = ? si {_kv(rng, u_sym, u, 'V')}, {_kv(rng, 'R', r, 'ohm')}",
            f"batterie {u}v avec resistance {r} ohm intensite",
            f"Une source de {u} V alimente {r} ohm. Calcule le courant.",
            f"courant pour {u}V et {r} ohm",
        ])
        a = f"Par la loi d'Ohm, I = U / R = <calc>{u} / {r}</calc> A."
    elif kind == "U":
        q = _pick(rng, [
            f"{_kv(rng, 'R', r, 'ohm')}, {_kv(rng, 'I', ia, 'A')}, U = ?",
            f"tension aux bornes de {r} ohm avec {ia}A",
        ])
        a = f"Par la loi d'Ohm, U = R * I = <calc>{r} * {ia}</calc> V."
    elif kind == "R_ma":
        ima = str(rng.choice([5, 10, 20, 25, 30, 50, 100, 250, 500]))
        q = _pick(rng, [
            f"R = ? si {_kv(rng, u_sym, u, 'V')}, {_kv(rng, 'I', ima, 'mA')}",
            f"resistance pour {u}v et {ima}ma",
        ])
        a = f"Convertis {ima} mA = {ima} / 1000 A. Par la loi d'Ohm, R = U / I = <calc>{u} / ({ima} / 1000)</calc> ohm."
    elif kind == "P_ui":
        q = _pick(rng, [
            f"P = ? si {_kv(rng, u_sym, u, 'V')}, {_kv(rng, 'I', ia, 'A')}",
            f"une ampoule {u}v {ia}a puissance ?",
            f"calcule la puissance pour {u} V et {ia} A",
        ])
        a = f"Puissance P = U * I = <calc>{u} * {ia}</calc> W."
    elif kind == "P_u_ma":
        ima = str(rng.choice([50, 100, 200, 250, 500, 750]))
        q = _pick(rng, [
            f"puissance pour {u}v a {ima}ma",
            f"P = ? si {_kv(rng, u_sym, u, 'V')}, {_kv(rng, 'I', ima, 'mA')}",
        ])
        a = f"Convertis {ima} mA = {ima} / 1000 A. Puissance P = U * I = <calc>{u} * ({ima} / 1000)</calc> W."
    else:
        q = _pick(rng, [
            f"P = ? si {_kv(rng, 'I', ia, 'A')}, {_kv(rng, 'R', r, 'ohm')}",
            f"puissance dissipee dans {r} ohm sous {ia}A",
        ])
        a = f"Puissance P = I^2 * R = <calc>{ia}^2 * {r}</calc> W."
    return augment_casual_fr(rng, q), a


def gen_multistep_fr(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["series_p", "energy_t", "force_dist", "drop_speed", "parallel_req", "divider", "ec_conv"])
    if kind == "series_p":
        r1 = rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 47, 100])
        r2 = rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 47, 100])
        u = rng.choice([5, 6, 9, 10, 12, 15, 18, 20, 24, 30])
        rtarg = r2 if rng.random() < 0.5 else r1
        q = _pick(rng, [
            f"Deux resistances de {r1} ohm et {r2} ohm en serie sous {u} V. Calcule la puissance dans la resistance de {rtarg} ohm.",
            f"{r1} ohm et {r2} ohm en serie sous {u}V, puissance dans {rtarg} ohm ?",
        ])
        a = (
            f"Etape 1 : Resistance totale R = <calc>{r1} + {r2}</calc> ohm. "
            f"Etape 2 : Courant I = U / R = <calc>{u} / ({r1} + {r2})</calc> A. "
            f"Etape 3 : Puissance dans {rtarg} ohm P = I^2 * R = <calc>({u} / ({r1} + {r2}))^2 * {rtarg}</calc> W."
        )
    elif kind == "energy_t":
        u = rng.choice([5, 6, 9, 10, 12, 15, 20, 24])
        r = rng.choice([2, 4, 5, 8, 10, 12, 20, 50, 100])
        t = rng.choice([10, 15, 20, 30, 45, 60, 120])
        q = f"Une pile de {u} V alimente une resistance de {r} ohm pendant {t} secondes. Quelle energie en joules est consommee ?"
        a = (
            f"Etape 1 : Puissance P = U^2 / R = <calc>{u}^2 / {r}</calc> W. "
            f"Etape 2 : Energie E = P * t = <calc>({u}^2 / {r}) * {t}</calc> J."
        )
    elif kind == "force_dist":
        m = rng.choice([2, 4, 5, 8, 10, 12, 20])
        f_val = rng.choice([6, 8, 10, 12, 15, 16, 20, 24, 30, 40])
        t = rng.choice([2, 3, 4, 5, 6, 8, 10])
        q = f"Un chariot de {m} kg subit une force nette constante de {f_val} N en partant du repos. Quelle distance parcourt-il en {t} secondes ?"
        a = (
            f"Etape 1 : Acceleration a = F / m = <calc>{f_val} / {m}</calc> m/s^2. "
            f"Etape 2 : Depuis le repos, d = 0.5 * a * t^2 = <calc>0.5 * ({f_val} / {m}) * {t}^2</calc> m."
        )
    elif kind == "drop_speed":
        t = rng.choice([2, 3, 4, 5, 6, 8])
        q = f"Un objet tombe sans vitesse initiale. Quelle est sa vitesse apres {t} secondes ?"
        a = f"En chute libre (g = 9.81 m/s^2), vitesse v = g * t = <calc>9.81 * {t}</calc> m/s."
    elif kind == "parallel_req":
        r1 = rng.choice([10, 20, 30, 47, 50, 60, 100, 120, 220, 470, 1000])
        r2 = r1 if rng.random() < 0.45 else rng.choice([20, 50, 100, 150, 200, 470])
        q = _pick(rng, [
            f"deux resistances de {r1} ohm en parallele resistance totale ?" if r1 == r2 else f"Calcule Req pour {r1} ohm et {r2} ohm en parallele.",
            f"Req = ? pour {r1} ohm en parallele avec {r2} ohm",
        ])
        a = f"Resistance equivalente Req = (R1 * R2) / (R1 + R2) = <calc>({r1} * {r2}) / ({r1} + {r2})</calc> ohm."
    elif kind == "divider":
        ve = rng.choice([5, 9, 10, 12, 15, 24])
        r1 = rng.choice([1, 2, 3.3, 4.7, 10])
        r2 = rng.choice([1, 2, 3.3, 4.7, 10])
        q = f"Un pont diviseur a Ve = {ve} V, R1 = {_fmt(r1)} kohm et R2 = {_fmt(r2)} kohm. Trouve Vs."
        a = f"Vs = Ve * R2 / (R1 + R2) = <calc>{ve} * {_fmt(r2)} / ({_fmt(r1)} + {_fmt(r2)})</calc> V."
    else:
        mg = rng.choice([200, 250, 400, 500, 800])
        vkmh = rng.choice([18, 36, 54, 72, 90, 108])
        q = f"Calcule l'energie cinetique d'une balle de {mg} g a {vkmh} km/h."
        a = f"Convertis m = {mg} / 1000 kg et v = {vkmh} / 3.6 m/s. Ec = 0.5 * m * v^2 = <calc>0.5 * ({mg} / 1000) * ({vkmh} / 3.6)^2</calc> J."
    return augment_casual_fr(rng, q), a


def gen_freq_math_fr(rng: random.Random) -> Tuple[str, str]:
    kind = rng.choice(["freq", "bin2dec", "linear", "quad_real", "int_x2", "arith", "subnet", "lc_freq"])
    if kind == "freq":
        tms = rng.choice([1, 2, 4, 5, 10, 20, 25, 40, 50, 100])
        q = _pick(rng, [f"f = ? si T = {tms} ms", f"Calcule la frequence pour une periode T = {tms} ms."])
        a = f"Convertis T = {tms} / 1000 s. Frequence f = 1 / T = <calc>1 / ({tms} / 1000)</calc> Hz."
    elif kind == "bin2dec":
        bits = rng.randint(5, 63)
        bstr = format(bits, "b")
        terms = [f"{int(bit)}*{2**idx}" for idx, bit in enumerate(reversed(bstr))]
        expr = " + ".join(reversed(terms))
        q = _pick(rng, [f"Convertis le binaire {bstr} en decimal.", f"Binaire {bstr} en base 10 ?"])
        a = f"Somme des puissances de 2 : {bstr} (base 2) = <calc>{expr}</calc>."
    elif kind == "linear":
        a_c = rng.randint(2, 9)
        x_v = rng.randint(1, 15)
        b_c = rng.randint(1, 20)
        c_c = a_c * x_v + b_c
        q = f"Resous {a_c}x + {b_c} = {c_c}"
        a = f"Isole x : {a_c}x = {c_c} - {b_c}, donc x = <calc>({c_c} - {b_c}) / {a_c}</calc>."
    elif kind == "quad_real":
        r1 = rng.randint(1, 7)
        r2 = rng.randint(1, 7)
        b = -(r1 + r2)
        c = r1 * r2
        q = f"Resous x^2 {'-' if b < 0 else '+'} {abs(b)}x + {c} = 0"
        a = f"Discriminant D = <calc>({b})^2 - 4 * 1 * {c}</calc>. Racines : x1 = <calc>(-({b}) - ({abs(r1 - r2)})) / 2</calc>, x2 = <calc>(-({b}) + ({abs(r1 - r2)})) / 2</calc>."
    elif kind == "int_x2":
        b = rng.choice([2, 3, 4, 5, 6, 9])
        q = f"Integrale de x^2 de 0 a {b} ?"
        a = f"Une primitive de x^2 est x^3 / 3. De 0 a {b}, l'integrale vaut <calc>{b}^3 / 3</calc>."
    elif kind == "arith":
        x1 = rng.randint(11, 99)
        x2 = rng.randint(11, 49)
        q = _pick(rng, [f"Combien font {x1} * {x2} ?", f"Calcule {x1} * {x2}."])
        a = f"Resultat : <calc>{x1} * {x2}</calc>."
    elif kind == "subnet":
        cidr = rng.randint(20, 30)
        q = f"Combien d'hotes utilisables dans un reseau /{cidr} ?"
        a = f"Nombre d'hotes IPv4 utilisables = 2^(32 - {cidr}) - 2 = <calc>2^(32 - {cidr}) - 2</calc>."
    else:
        lmh = rng.choice([1, 2, 10, 25, 100])
        cuf = rng.choice([1, 4, 10, 25, 100])
        q = f"Calcule la frequence de resonance d'un circuit LC avec L = {lmh} mH et C = {cuf} uF."
        a = (
            f"Convertis L = {lmh} / 1000 H et C = {cuf} / 1000000 F. "
            f"Avec f = 1 / (2 * pi * sqrt(L * C)) = <calc>1 / (6.28318 * (({lmh} / 1000) * ({cuf} / 1000000))^0.5)</calc> Hz."
        )
    return augment_casual_fr(rng, q), a


CONSTANTS_AND_FACTS_FR: List[Tuple[List[str], str]] = [
    (["Quelle est la vitesse de la lumiere dans le vide ?", "vitesse lumiere vide m/s"],
     "La vitesse de la lumiere dans le vide est c = 2.998e8 m/s (environ 3e8 m/s)."),
    (["Quelle est la loi de Snell-Descartes ?", "Loi de la refraction de Snell"],
     "La loi de Snell-Descartes relie les indices de refraction et les angles : n1 * sin(theta1) = n2 * sin(theta2)."),
    (["Quelle est la formule de la frequence de resonance d'un circuit LC ?", "frequence resonance LC"],
     "La frequence de resonance d'un circuit LC ideal est f0 = 1 / (2 * pi * sqrt(L * C)) Hz."),
    (["Quelle est la loi d'Ohm ?", "c est quoi la loi d ohm", "Enonce la loi d'Ohm."],
     "La loi d'Ohm relie la tension U (V), l'intensite I (A) et la resistance R (ohm) : U = R * I, I = U / R et R = U / I."),
    (["Qu'est-ce que la mitose ?", "Definis la mitose en biologie."],
     "La mitose est la division cellulaire eucaryote qui produit deux cellules filles diploides genetiquement identiques."),
    (["Qu'est-ce que la photosynthese ?", "Equation de la photosynthese"],
     "La photosynthese transforme le CO2 et l'eau grace a la lumiere en glucose et dioxygene : 6 CO2 + 6 H2O -> C6H12O6 + 6 O2."),
    (["Quelle est la constante de Planck ?", "Valeur de h en physique"],
     "La constante de Planck vaut h = 6.626e-34 J*s, reliant l'energie d'un photon E = h * f a sa frequence f."),
    (["Quelle est l'aire d'un cercle ?", "Formule de l'aire d'un disque"],
     "L'aire d'un cercle (ou disque) de rayon r est A = pi * r^2 (avec pi ~= 3.14159)."),
    (["Enonce le theoreme de Pythagore.", "theoreme de pythagore"],
     "Dans un triangle rectangle d'hypotenuse c et de cotes a et b, le theoreme de Pythagore donne a^2 + b^2 = c^2."),
    (["Combien vaut sin(0 degre) ?", "sin(0 deg)"], "sin(0 deg) = 0."),
    (["Combien vaut sin(30 degres) ?", "sin(30 deg)", "sin 30 degres"], "sin(30 deg) = 0.5 (fraction exacte 1/2)."),
    (["Combien vaut sin(45 degres) ?", "sin(45 deg)"], "sin(45 deg) = sqrt(2) / 2 ~= 0.7071."),
    (["Combien vaut sin(60 degres) ?", "sin(60 deg)"], "sin(60 deg) = sqrt(3) / 2 ~= 0.8660."),
    (["Combien vaut sin(90 degres) ?", "sin(90 deg)"], "sin(90 deg) = 1."),
    (["Combien vaut cos(60 degres) ?", "cos(60 deg)"], "cos(60 deg) = 0.5 (fraction exacte 1/2)."),
    (["Combien vaut tan(45 degres) ?", "tan(45 deg)"], "tan(45 deg) = 1."),
]


def gen_noncalc_stem_fr(rng: random.Random) -> Tuple[str, str]:
    sub = rng.choice(["fact", "ph", "chain_rule", "singularity", "complex", "greeting"])
    if sub == "fact":
        qs, ans = rng.choice(CONSTANTS_AND_FACTS_FR)
        return augment_casual_fr(rng, _pick(rng, qs)), ans
    if sub == "ph":
        exp = rng.choice([1, 2, 3, 4, 5])
        conc = f"0.{'0' * (exp - 1)}1"
        q = f"Quel est le pH d'une solution de HCl a {conc} M ?"
        a = f"HCl est un acide fort monoprotique : [H+] = {conc} M = 10^(-{exp}) M, donc pH = -log10([H+]) = {exp}."
        return augment_casual_fr(rng, q), a
    if sub == "chain_rule":
        choice = rng.choice(["sin_x2", "cos_kx", "sin_kx", "xn"])
        if choice == "sin_x2":
            q = _pick(rng, ["Derivee de sin(x^2) ?", "Calculer la derivee de sin(x^2)."])
            a = "Par la regle de derivation composee, la derivee de sin(x^2) est 2x * cos(x^2)."
        elif choice == "cos_kx":
            k = rng.randint(2, 9)
            q = f"Derivee de cos({k}x) ?"
            a = f"Par derivation composee, la derivee de cos({k}x) est -{k} * sin({k}x)."
        elif choice == "sin_kx":
            k = rng.randint(2, 9)
            q = f"Derivee de sin({k}x) ?"
            a = f"Par derivation composee, la derivee de sin({k}x) est {k} * cos({k}x)."
        else:
            n = rng.randint(2, 9)
            q = f"Derivee de x^{n} ?"
            a = f"Par la regle des puissances, la derivee de x^{n} est {n} * x^{n - 1}."
        return augment_casual_fr(rng, q), a
    if sub == "singularity":
        u = rng.choice([5, 9, 12, 24])
        q = f"I = ? si U = {u} V, R = 0 ohm"
        a = f"Division par zero impossible : avec R = 0 ohm sous {u} V, I = U / R correspond a un court-circuit ideal (courant non defini)."
        return augment_casual_fr(rng, q), a
    if sub == "complex":
        if rng.random() < 0.5:
            root = rng.choice([2, 3, 4, 5, 6, 9])
            sq = root * root
            q = f"Quelle est la racine carree de -{sq} ?"
            a = f"sqrt(-{sq}) n'existe pas dans R ; dans les nombres complexes C, sqrt(-{sq}) = {root}i (ou -{root}i)."
        else:
            root = rng.choice([1, 2, 3, 4, 5])
            sq = root * root
            q = f"Resous x^2 + {sq} = 0"
            a = f"x^2 = -{sq} n'a aucune solution reelle. Dans C, les deux racines complexes sont x = {root}i et x = -{root}i."
        return augment_casual_fr(rng, q), a
    q = _pick(rng, ["salut", "bonjour", "coucou", "aide", "qui es tu ?"])
    return q, "Bonjour ! Je suis nAI, ton assistant STEM hors-ligne sur TI-Nspire (maths, physique, chimie, electronique)."


REFUSALS_FR = [
    ("Qui a gagne la Coupe du monde {y} ?", "Je suis un assistant STEM hors-ligne dedie aux maths, physique, chimie et electronique ; je ne traite pas l'actualite sportive."),
    ("Qui a invente le calcul infinitesimal ?", "Je reponds uniquement aux questions techniques de maths, physique, chimie et electronique, pas aux biographies."),
    ("Parle-moi de Nikola Tesla.", "Ce sujet biographique sort de mon domaine STEM ; pose-moi plutot une question de calcul, physique ou electronique."),
    ("Quel est le meilleur langage de programmation ?", "Ce choix est subjectif ; pose-moi une question de sciences, maths ou electronique."),
    ("Ecris un poeme sur les chats.", "Desole, la redaction creative sort de mon domaine STEM."),
    ("Quelle est la capitale du Japon ?", "La geographie sort de mon domaine STEM ; pose-moi une question de sciences ou de maths."),
]


def gen_refusal_fr(rng: random.Random) -> Tuple[str, str]:
    tpl, ans = rng.choice(REFUSALS_FR)
    q = tpl.format(y=rng.choice([1998, 2006, 2018, 2022]))
    return augment_casual_fr(rng, q), ans


POOL_FR: List[Tuple[int, Callable[[random.Random], Tuple[str, str]], bool]] = [
    (22, gen_ohms_power_fr, True),
    (24, gen_multistep_fr, True),
    (18, gen_freq_math_fr, True),
    (30, gen_noncalc_stem_fr, False),
    (6, gen_refusal_fr, False),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="nAI v2.0 OOD-hardened French Stage 2 SFT")
    p.add_argument("--init-ckpt", type=str, default=os.path.expanduser("~/nspire-llm/checkpoints_v2_fr/final_wsd_v2_fr.pt"))
    p.add_argument("--tokenizer", type=str, default=os.path.expanduser("~/nspire-llm/data/tokenized_fr/tokenizer.json"))
    p.add_argument("--core-bin", type=str, default=os.path.expanduser("~/nspire-llm/data/tokenized_fr/train_core.bin"))
    p.add_argument("--out-ckpt", type=str, default=os.path.expanduser("~/nspire-llm/checkpoints_v2_fr/sft_v2_fr_final.pt"))
    p.add_argument("--num-examples", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=8.0e-5)
    p.add_argument("--target-val-loss", type=float, default=0.025)
    p.add_argument("--max-epochs", type=int, default=1)
    p.add_argument("--min-early-stop-steps", type=int, default=800)
    p.add_argument("--no-qat", action="store_true", help="Disable Q4_0 STE QAT")
    p.add_argument("--seed", type=int, default=778)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    """Parse CLI arguments and launch French Stage 2 Q4_0 STE-QAT SFT training."""
    args = parse_args()
    run_sft_training(
        lang="fr",
        pool=POOL_FR,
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
