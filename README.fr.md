[English](README.md) | Français

nAI — IA STEM hors-ligne pour calculatrices TI-Nspire

Note de transparence : Environ 99 % du moteur en C et du code d'entraînement Python de ce dépôt a été écrit avec Gemini et Antigravity — mon rôle a été de diriger l'architecture, configurer l'environnement matériel et de compilation Linux, flasher les binaires et réaliser tous les tests et le débogage en conditions réelles sur la calculatrice physique.

nAI est un assistant IA entièrement hors-ligne qui tourne directement sur les calculatrices TI-Nspire CX / CX II CAS grâce à Ndless.

Aucun module Wi-Fi, aucun pont série ESP32 et aucune connexion cloud ne sont utilisés. Tout s'exécute localement sur le processeur ARM926EJ-S 32 bits de la calculatrice (sans unité de calcul flottant matérielle, avec 64 Mo de RAM).

Comment ça fonctionne

Dans la version `v2.2`, un modèle de langage de style Llama de **35,93M de paramètres** (`dim=512`, `hidden_dim=1408`, `12` couches, `8` têtes d'attention, `2` têtes KV en GQA 4:1, tokenizer Byte-Level BPE `V=4096`, `seq=256`, embeddings partagés) est quantifié en **`Q4_0` 4 bits (`NSQ4`, `19,31 Mio`)** via un **SFT sensible à la quantification par estimateur direct (STE-QAT)** afin de faire tenir près de 2 fois plus de paramètres que la `v1.2` (`18,42M` `Q8_0`) dans la RAM de la calculatrice.

Chaque modèle de langue suit un **pré-entraînement WSD STEM sur 3,50 milliards de tokens** (OpenStax, AutoMathText et notes universitaires STEM en anglais ; corpus français normalisé ASCII de 7,15B tokens issu de Wikipédia STEM, HAL et thèses doctorales en français) suivi d'un **SFT STE-QAT Stage 2 `v2.2`** (**`280 000` paires STEM + `20 %` de rappel de manuels Stage 1**, `<= 220` tokens/paire) pour l'appel autonome d'outils neuro-symboliques **`<cas>` et `<plot>`**, la mécanique `$g = 9,81\text{ m/s}^2$`, la tolérance au langage abrégé, les conversions d'unités SI automatiques et `<calc>...</calc>` dans une **interface graphique native RGB565 320x240 à bulles arrondies** :

1. Choisir la formule et la balise d'outil : Tu poses une question STEM — calcul numérique (`R = ? si U = 9 V, I = 30 mA`, `chute libre distance en 3s`), CAS symbolique (`derivee de x^3 + 2x`, `integrale de x^2 de 0 a 3`, `forme polaire de 2+2i`) ou graphique (`trace sin(x)/x`). Le modèle émet automatiquement `<calc>...</calc>`, `<cas>...</cas>` ou `<plot>...</plot>`.
2. Calculer et tracer en natif : Dès que le moteur C détecte `<calc>` ou `<cas>`, il met en pause la génération, évalue l'opération arithmétique ou CAS symbolique directement sur le processeur de la calculatrice et affiche une pilule interactive (`[ 300 > ]` en orange ou `[ 3*x^2 + 2 > ]` en cyan) dans la bulle — appuie sur `VAR` à tout moment pour ouvrir le tiroir de détail (`C:` / `CAS:`). `<plot>expr</plot>` trace une courbe RGB565 150x76 directement dans la bulle.
3. Continuer la phrase : Le résultat exact est réinjecté proprement dans le cache KV du modèle pour qu'il termine sa réponse en plusieurs étapes (par ex. en enchaînant `abs(2+2i)` puis `angle(2+2i)` pour la forme polaire).

## Architecture `v2.2`, Quantification, Vitesse et Benchmarks Matériels

Tous les binaires `.tns` fonctionnent **nativement tels quels** sous Ndless — la version `v2.2` cible la **TI-Nspire CX II / CX II-T CAS** (`CX2=1`) tout en restant compatible à la compilation avec les **TI-Nspire CX / CX CAS** d'origine (`CX2=0`). Elle améliore à la fois les **modèles EN & FR `35,93M` `Q4_0` STE-QAT** (280K paires + `<cas>`/`<plot>` autonomes) et le **moteur C ARM926EJ-S** pour accélérer la génération sur la calculatrice physique.

| Modèle de calculatrice | Fréquence CPU | Tas `malloc()` contigu max | MatMul `INT8` brut (`512x512`) | Vitesse LLM 15M estimée / mesurée |
| --- | --- | --- | --- | --- |
| **TI-Nspire CX CAS** *(overclockée via Nover 3)* | ~220–240 MHz *(132 MHz d'origine)* | ~24 Mo | **20,59 MMAC/s** *(base)* | **~0,93–1,66 tok/s** *(`v1.0`)* |
| **TI-Nspire CX II-T CAS** *(OS 5.3.0.564 + Ndless 5.3)* | 396 MHz *(fréquence d'origine)* | **22 Mo** (`23 068 672` o, `errs=0`, checksum `0x338578C4`) | **48,14 MMAC/s** *(262 144 000 MAC en 5 445 ms, 178 433 ticks @ 32 768 Hz, `CX2=1` `SMLABB` — contre 35,54 MMAC/s / 7 375 ms)* | **1,60 tok/s** *(estimés sur 15M à ~30M MAC/tok ; référence `v1.0` 1,10 tok/s)* |

> **Précisions (`v2.2` Moteur, Optimisations Vitesse, Modèle & Entraînement) :**
> - **Architecture :** `35,93M` de paramètres (`35 926 528` ; `dim=512`, `hidden_dim=1408`, `12` couches, `8` têtes d'attention, `2` têtes KV en GQA 4:1, tokenizer Byte-Level BPE `V=4096`, `seq=256`, embeddings partagés).
> - **Quantification et empreinte (`NSQ4` / `Q4_0`) :** `18` octets par bloc de `32` poids (échelle FP16 `uint16_t` + `16` octets de quartets compactés = `0,5625` o/poids). `model_q4.bin.tns` pèse **`19,31 Mio`** (`20 252 716` o) + `50–53 Ko` pour `tokenizer.bin.tns` (`54 236` o EN / `51 296` o FR), soit une empreinte RAM totale estimée sur CX II de **`~20,44 Mio`** (`< 22 Mio`). Précharge tout le modèle en un bloc RAM contigu (`[RAM preload]`) avec repli par tenseur ou streaming flash, tout en restant rétrocompatible avec la `v1.2` `NSQ8` (`model_q8.bin.tns`).
> - **Optimisations vitesse & cache ARM926EJ-S `v2.2` (`nspire-llm/main.c`, `Makefile`) :** `nspire_llm.tns` (`237 232` o) doté de :
>   - **Noyaux 16 bits pré-élargis `SMLABB`/`SMLABT` sans débordement de pile :** Les vecteurs d'activation quantifiés (`Q8Vec`) pré-élargissent les valeurs sur `int16_t` alignés sur 32 octets (`q16`) pour que `dot32_2row_q4`, `dot32_1row_q4` et `dot32_1row_2vec_q4` chargent quartets compactés et paires `int16_t` directement dans les registres ARM (`144` instructions `smlabb`/`smlabt` + `37` `smlal` dans `main.o`, zéro spill pile).
>   - **Réutilisation des poids sur 2 tokens (`forward_batch2` / `matmul_q4_batch2`) :** Partage chaque lecture de ligne de poids quantifiés entre deux tokens lors du prefill et de la vérification spéculative.
>   - **Alignement L1 32 octets et tables précalculées :** `aligned32_alloc` sur `RunState`, caches KV, tampons de travail, tables RoPE cos/sin et bloc de poids contigu, plus constantes `inv_sqrt_head` / `inv_dim` précalculées (zéro `sinf`/`cosf`/`sqrtf` par token), compilé avec `-O3 -mcpu=arm926ej-s -mtune=arm926ej-s -fomit-frame-pointer -funroll-loops` sur `main.c` (`-Os` sur l'UI/CAS).
>   - **Décodeur spéculatif statique de suffixes STEM (`16 Ko`, `g_draft_tbl`) :** Prédit jusqu'à 3 tokens sur les motifs STEM récurrents (`Convertis `, `<cas>diff(`, `<cas>integrate(`, `<cas>solve(`, `<plot>`, etc.) avec vérification batch-2 strictement équivalente bit à bit au décodage glouton.
> - **Interface graphique native & contrôles (`v2.1` + `v2.2` dans `ui.c`, `ui.h`, `cas_bridge.c`) :** Réinitialisation du cache KV par question (`kv_pos = 0`), pont CAS symbolique `<cas>` (`solve()`, `diff()`, `integrate()`, `factor()`, `expand()`, `abs()`, `angle()`, complexes + `math.evalStr` sous Lua), traceur graphique `<plot>` 150×76 RGB565 avec écrêtage des asymptotes, 26 glyphes 5×7 TI-Nspire math & français (`√ π Ω ° θ × ÷ ± ≤ ≥ ≠ ∞ ² ³ · → é è ê à â ç ù û î ô` + normalisation ASCII), les 4 palettes façon Scratchpad (`π`, `trig`, `Ctrl+=`, `Livre/Drapeau/Ctrl+×`) + raccourcis `Ctrl` directs (`Ctrl+x²`, `Ctrl+eˣ`, `Ctrl+10ˣ`, `Ctrl+÷`), glissement capacitif Touchpad (`touchpad_scan()`), effacement rapide `DOC`, changement de langue `TAB` + reset KV, tiroir `VAR` (`C:` & `CAS:`), garde-fou anti-boucle, télémétrie `tok/s` en direct et badge net `EN 37M` / `FR 37M`.
> - **Entraînement (`v2.2`) :** Pré-entraînement WSD STEM sur `3,50B` tokens (`53 400` étapes) + **SFT Stage 2 `Q4_0` STE-QAT `v2.2`** (`280 000` paires STEM + `20 %` rappel Stage 1, `<= 220` tokens/paire, `1 400` étapes cosinus LR `3e-4 -> 1e-5` sur RTX 4070 ; EN `val_loss=0,0002`, FR `val_loss=0,0004`).
> - Les mesures précédentes sur CX CAS (`20,59 MMAC/s`, `~0,93–1,66 tok/s`) ont été réalisées avec **l'overclocking Nover 3 actif (~220–240 MHz)** et non à 132 MHz d'origine.

## Vérification `v2.2` d'appels d'outils neuro-symboliques et parité runtime

Vérifié directement côté hôte en C (`gcc -O2 -DNSPIRE_HOST_TEST`) sur les poids exportés `NSQ4` (`model_q4.bin.tns`) avec **`forward_batch2()` + décodage spéculatif statique 16 Ko** (parité gloutonne 100 % bit à bit avec `forward()`, alignement `[ALIGN OK]` sur 32 octets) :

- **Calcul formel & algèbre `<cas>` autonomes (EN + FR) :** `derivee de x^3 + 2x` -> `[CAS] diff(x^3 + 2*x, x) = 3*x^2 + 2` ; `integrale de x^2 de 0 a 3` -> `[CAS] integrate(x^2, x, 0, 3) = 9` ; `solve x^2 - 5x + 6 = 0` -> `[CAS] solve(...)`.
- **Conversion polaire complexe multi-balises (EN + FR) :** `forme polaire de 2+2i` / `polar form of 2+2i` -> émet proprement `[CAS] abs(2+2i) = 2.82843 (sqrt(8))` et `[CAS] angle(2+2i) = 45 deg (0.785398 rad)` dans une même réponse.
- **Tracé de courbe `<plot>` autonome (EN + FR) :** `trace sin(x)/x` / `plot sin(x)/x` -> génère `[PLOT] y=sin(x)/x [-10, 10]` directement dans la bulle.
- **Mécanique `$g = 9,81\text{ m/s}^2$`, langage abrégé et conversions SI (EN + FR) :** `chute libre distance en 3s` / `free fall distance in 3s (g = 9.81)` -> `[CALC] 0.5 * 9.81 * 3^2 = 44.145` ; `R = ? si U = 9 V, I = 30 mA` -> `[CALC] 9 / (30 / 1000) = 300` ; `5v 500ma` / `how many watts for 5v at 500ma` -> réponses exactes par la loi d'Ohm et de puissance.

Exemples sur la calculatrice (`v2.2`)

Dans l'interface native `320x240`, les blocs `<calc>expr</calc>` s'affichent en pilules orange (`[ result > ]`), `<cas>expr</cas>` en pilules cyan (`[ result > ]`), `<plot>expr</plot>` trace un graphique intégré, et `VAR` ouvre le tiroir de détail (`C:` / `CAS:`) :

```text
[FR 37M]> forme polaire de 2+2i
Forme polaire de 2+2i : module r = [ 2.82843 (sqrt(8)) > ], argument theta = [ 45 deg (0.785398 rad) > ].
  └─ Tiroir VAR : CAS: abs(2+2i) = 2.82843 (sqrt(8)) | CAS: angle(2+2i) = 45 deg (0.785398 rad)

[FR 37M]> derivee de x^3 + 2x
Par le CAS : [ 3*x^2 + 2 > ].
  └─ Tiroir VAR : CAS: diff(x^3 + 2*x, x) = 3*x^2 + 2

[FR 37M]> trace sin(x)/x
Voici la courbe de f(x) = sin(x)/x :
  └─ Affiche une courbe RGB565 150x76 (grille 4x4, axes, domaine [-10, 10])

[FR 37M]> chute libre distance en 3s
En chute libre sans vitesse initiale (g = 9.81 m/s^2), d = 0.5 * g * t^2 = [ 44.145 > ] m.
  └─ Tiroir VAR : C: 0.5 * 9.81 * 3^2 = 44.145

[FR 37M]> R = ? si U = 9 V, I = 30 mA
Convertis 30 mA = 30 / 1000 A. Par la loi d'Ohm, R = U / I = [ 300 > ] ohm.
  └─ Tiroir VAR : C: 9 / (30 / 1000) = 300

[FR 37M]> = 9 / (30 / 1000)
Calcul direct (0 ms) : [ 300 > ]
  └─ Tiroir VAR : C: 9 / (30 / 1000) = 300
```

Contenu du dépôt

`nspire-llm/` — Le moteur d'inférence pur C `Q4_0` (`NSQ4`) + `Q8_0` (`NSQ8`) (`main.c`), le pont CAS symbolique `<cas>` & évaluateur réel/complexe (`cas_bridge.c`, `cas_bridge.h`), l'interface graphique native `320x240` RGB565 avec traceur `<plot>` (`ui.c`, `ui.h`) et `Makefile` supportant `CX2=1` et `CX2=0`

`nspire-bench/` — Un petit benchmark en C utilisé pour mesurer la limite RAM contiguë (`malloc` + checksum) et la vitesse brute `INT8` `SMLABB` de la calculatrice (`nspire-bench/bench.c`)

`nspire-libtest/` — Un test de base pour vérifier Ndless et l'affichage console

`trainer/` — Scripts Python d'entraînement et d'export (`trainer/v20/` contient l'architecture `v2.0` `35,93M` `model_v2.py`, le pré-entraînement WSD `train_wsd_v2.py`, les scripts SFT STE-QAT EN/FR renforcés OOD `sft_v2_en.py` / `sft_v2_fr.py` et l'exportateur `Q4_0` `export_v20.py` ; les scripts `trainer/v12/` et `trainer/` historiques sont conservés)

Installation et utilisation (archive précompilée — `v2.2`)

- **Anglais `v2.2` (`nspire-llm-v2.2-en.zip`, `18,05 Mio` / `18 928 136` o)** et **Français `v2.2` (`nspire-llm-v2.2-fr.zip`, `18,03 Mio` / `18 906 130` o)** contiennent chacun l'exécutable optimisé `v2.2` `nspire_llm.tns` (`237 232` o), `bench.tns` (`88 124` o), et les nouveaux poids `v2.2` `280K` `Q4_0` STE-QAT `model_q4.bin.tns` (`20 252 716` o / `19,31 Mio`) + `tokenizer.bin.tns` (`54 236` o EN / `51 296` o FR).
- `nspire_llm.tns` charge automatiquement `model_q4.bin.tns` (`37M` `Q4_0`) en priorité tout en restant rétrocompatible avec `model_q8.bin.tns` (`18,4M` `Q8_0`).

1. Assure-toi que Ndless est installé et actif sur ta TI-Nspire CX / CX II CAS.
2. Télécharge `nspire-llm-v2.2-en.zip` et/ou `nspire-llm-v2.2-fr.zip` depuis la page Releases et décompresse l'archive sur ton ordinateur.
3. Choisis l'installation **monolingue** (à la racine) ou **bilingue côte à côte** (`en/` + `fr/`) dans `/documents/nspire-llm/` (via TI-Nspire Computer Link, nLink ou TILP) :

Option A — Une seule langue (les 4 fichiers à la racine) :
```text
/documents/nspire-llm/
├── nspire_llm.tns
├── bench.tns
├── model_q4.bin.tns
└── tokenizer.bin.tns
```

*(Note : supprime ou vide les anciens sous-dossiers `en/` ou `fr/` si tu places la `v2.2` à la racine, car `nspire_llm.tns` vérifie `en/` et `fr/` avant la racine.)*

Option B — Anglais + Français côte à côte (pour basculer avec `TAB` / `/lang`) :
```text
/documents/nspire-llm/
├── nspire_llm.tns
├── bench.tns
├── en/
│   ├── model_q4.bin.tns
│   └── tokenizer.bin.tns
└── fr/
    ├── model_q4.bin.tns
    └── tokenizer.bin.tns
```

4. Ouvre `/documents/nspire-llm/nspire_llm.tns` sur ta calculatrice (choisis `[1] English` ou `[2] Francais` si les deux packs sont présents) et pose tes questions de maths, physique, chimie, électronique, CAS, tracés de courbes ou réseaux !

Commandes et contrôles UI `v2.2` dans l'application

`= <expr>` ou `/calc <expr>` — Évaluation scientifique directe instantanée en `0 ms` (`+ - * / ^`, trigo, `sqrt`, `ln`, `pi`, `e`)

`= cas <expr>` ou `cas <expr>` — Évaluation CAS symbolique instantanée (`solve()`, `diff()`, `integrate()`, `factor()`, `expand()`, `abs()`, `angle()`, complexes) avec pilule cyan et entrée `CAS:`

`= plot <expr[, xmin, xmax]>` ou `plot <expr>` — Tracer une courbe RGB565 150×76 directement dans une bulle (`[-10, 10]` par défaut, asymptotes écrêtées)

`trig` — Ouvrir la palette trigonométrique 2×3 (`sin(`, `cos(`, `tan(`, `asin(`, `acos(`, `atan(`) avec croix directionnelle / Touchpad + `Entrée`/`Clic`

`π` (`KEY_NSPIRE_PI`) — Ouvrir la palette 3×3 des constantes et symboles (`π`, `e`, `i`, `∞`, `θ`, `°`, `Ω`, `√(`, `±`)

`Ctrl+=` — Ouvrir la palette 2×3 des inégalités et relations (`≠`, `≤`, `≥`, `<`, `>`, `=`)

`Livre / Drapeau / Ctrl+×` — Ouvrir la palette 3×3 de modèles mathématiques et CAS (`()/()` curseur dans le numérateur, `√(`, `²`, `³`, `ln(`, `log(`, `solve(`, `diff(`, `integrate(`)

Raccourcis `Ctrl` directs — `Ctrl+x²` (`√(`), `Ctrl+eˣ` (`ln(`), `Ctrl+10ˣ` (`log(`), `Ctrl+÷` (`()/()` curseur au numérateur), `i` (`i`)

Glissement Touchpad — Glisser le doigt verticalement sur le pavé tactile capacitif pour faire défiler la discussion pixel par pixel, ou naviguer dans un menu/palette ouvert et cliquer au centre pour valider

`MENU` — Ouvrir le menu d'insertion rapide STEM (`R = ? si U = , I = `, `f = ? si T =  ms`, `P = ? si U = , I = `, suffixes d'unités, `/demo`, changement de langue, effacer) avec placement intelligent du curseur au premier paramètre

`VAR` — Afficher ou masquer le tiroir de détail (`C: expr = result` / `CAS: expr = result`) dans les bulles de l'IA

`TAB` (ou `/lang en`, `/lang fr`) — Basculer entre l'anglais et le français à la volée (lorsque les packs `en/` et `fr/` sont installés) et réinitialiser proprement le cache KV

`DOC` (ou `/clear`) — Effacer l'historique visuel de discussion et réinitialiser le cache KV (`kv_pos = 0`)

`Haut` / `Bas` — Faire défiler la discussion ; `Gauche` / `Droite` — déplacer le curseur de saisie

`/demo` — Lancer une question d'exemple intégrée ; `/quit` — revenir à l'OS TI-Nspire

Appuyer sur `ESC` pendant la génération pour l'interrompre immédiatement (la vitesse `tok/s` en direct, l'empreinte `RAM 19.3M` et le badge `EN 37M` / `FR 37M` s'affichent dans la barre supérieure)

Limites connues et bonnes pratiques (`v2.0`)

La `v2.0` (`35,93M` `Q4_0` STE-QAT) a résolu les principales limites OOD de la `v1.2` — langage familier/sans accents (`5v 500ma`), problèmes chaînés en 2 ou 3 étapes, constantes physiques et cas limites `R = 0` / `sqrt(-n)` — atteignant **`25/26` (EN)** et **`22/23` (FR)** sur nos tests hors-distribution. Garde ces dernières limites en tête :

- **Conversions binaires/radices multi-bits :** Avec un vocabulaire BPE de `4 096` tokens, les longues chaînes de chiffres binaires ou hexadécimaux (comme convertir `101101` en décimal) peuvent être découpées en morceaux et dévier de `+/-1` à `3` (`46` ou `42` au lieu de `45`). Utilise `= <expr>` (ex. `= 32+8+4+1`) ou le convertisseur de base natif de l'OS TI-Nspire pour les conversions exactes.
- **Pas un CAS symbolique généraliste :** Idéal pour les explications STEM, les dérivées/intégrales usuelles, les conversions SI et les formules numériques chaînées — mais inadapté aux intégrales symboliques complexes, à l'algèbre matricielle symbolique ou à l'analyse complexe.
- **Contrôles de sécurité intégrés :** `ESC` stoppe la génération instantanément ; un **garde-fou contre les boucles `<calc>` imbriquées** interrompt automatiquement les répétitions dégénérées (`[loop stopped]`) ; et le préfixe `= <expr>` (ou `/calc <expr>`) exécute le calcul natif en C sans solliciter le réseau de neurones.

Compiler le projet soi-même

1. Compiler l'application calculatrice (Linux / WSL2 avec le SDK Ndless)

```bash
cd nspire-llm
make clean && make CX2=1   # TI-Nspire CX II / CX II-T CAS (cible par défaut des releases)
make clean && make CX2=0   # TI-Nspire CX / CX CAS d'origine
```

2. Entraîner et exporter les poids `v2.2` `Q4_0` (Python + CUDA)

```bash
# 1. Pré-entraînement WSD Stage 1 (3,50B tokens, lang = en ou fr) :
python trainer/v20/train_wsd_v2.py --lang fr --data-dir data/tokenized --out-dir runs/v20_fr --total-steps 53400

# 2. SFT Stage 2 v2.2 Q4_0 STE-QAT (280 000 paires + 20 % rappel, <cas>/<plot>/<calc> autonomes) :
python trainer/v20/sft_v2_fr.py --init-ckpt runs/v20_fr/ckpt_final.pt --out-ckpt runs/v22_fr_sft/sft_v22_fr_final.pt
# (ou trainer/v20/sft_v2_en.py pour l'anglais)

# 3. Export NSQ4 model_q4.bin.tns et empaquetage zip :
python trainer/v20/export_v20.py --lang fr --ckpt runs/v22_fr_sft/sft_v22_fr_final.pt --out-dir release/v22_fr --package-zip release/nspire-llm-v2.2-fr.zip
```

*(Les scripts `v1.2` `18,42M` `Q8_0` restent dans `trainer/v12/` et les anciens scripts `v1.0`/`v1.1` dans `trainer/`.)*

Prochaines étapes

[x] Tester et mesurer nativement sur une TI-Nspire CX II-T CAS (`396 MHz`, OS 5.3.0.564 + Ndless 5.3 — `48,14 MMAC/s` MatMul `INT8` brut, `1,60 tok/s` estimés sur 15M)

[x] Optimiser la boucle interne `matmul_q8()` avec des noyaux `SMLABB` ARMv5TE sans débordement de pile et préchargement complet en RAM

[x] Publier la `v1.2` Anglais & Français (`18,42M` `Q8_0` entraînés sur 3,5B tokens STEM + SFT `<calc>`)

[x] Créer une interface graphique de chat native `320x240` RGB565 via `lcd_blit` (bulles arrondies, pilules `<calc>`, tiroir `VAR`, modèles `MENU` avec curseur intelligent, calcul direct `= <expr>`, garde-fou `<calc>`, télémétrie `tok/s` en direct)

[x] Publier la **`v2.0` unifiée** (quantification 4 bits `Q4_0` + noyau `SMLABB` `matmul_q4` sans débordement + modèles EN & FR `35,93M` `Q4_0` STE-QAT à `25/26` EN et `22/23` FR OOD + interface RGB565)

[x] Publier la mise à jour moteur **`v2.1`** (réinitialisation du cache KV sur `256` tokens par question en conservant l'historique visuel + pont CAS symbolique `<cas>` + traceur `<plot>` 150×76 intégré + 26 glyphes 5×7 math & français + 4 palettes `π` / `trig` / `Ctrl+=` / `Livre` + glissement capacitif Touchpad + effacement rapide `DOC` + badge d'en-tête corrigé)

[x] Publier **`v2.2`** (`<cas>` & `<plot>` autonomes via SFT `Q4_0` STE-QAT EN/FR sur `280K` paires + `20 %` de rappel Stage 1 + optimisations ARM926EJ-S : noyaux 16 bits `SMLABB`/`SMLABT` sans spill, réutilisation batch-2, alignement L1 32 o, `-O3`/`-Os` et décodeur spéculatif STEM `16 Ko` à parité gloutonne bit à bit)

[ ] Mesurer la vitesse réelle `tok/s` de la `v2.2` `35,93M` `Q4_0` directement sur la TI-Nspire CX II-T CAS physique

[ ] Explorer la mémoire multi-tours et des fenêtres de contexte plus longues dans la limite de `22 Mio`

Licence

Ce projet est sous licence MIT. Voir le fichier LICENSE pour plus de détails.
