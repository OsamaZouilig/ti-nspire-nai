[English](README.md) | Français

nAI — IA STEM hors-ligne pour calculatrices TI-Nspire

Note de transparence : Environ 99 % du moteur en C et du code d'entraînement Python de ce dépôt a été écrit avec Gemini et Antigravity — mon rôle a été de diriger l'architecture, configurer l'environnement matériel et de compilation Linux, flasher les binaires et réaliser tous les tests et le débogage en conditions réelles sur la calculatrice physique.

nAI est un assistant IA entièrement hors-ligne qui tourne directement sur les calculatrices TI-Nspire CX / CX II CAS grâce à Ndless.

Aucun module Wi-Fi, aucun pont série ESP32 et aucune connexion cloud ne sont utilisés. Tout s'exécute localement sur le processeur ARM926EJ-S 32 bits de la calculatrice (sans unité de calcul flottant matérielle, avec 64 Mo de RAM).

Comment ça fonctionne

Dans la version `v2.1`, un modèle de langage de style Llama de **35,93M de paramètres** (`dim=512`, `hidden_dim=1408`, `12` couches, `8` têtes d'attention, `2` têtes KV en GQA 4:1, tokenizer Byte-Level BPE `V=4096`, `seq=256`, embeddings partagés) est quantifié en **`Q4_0` 4 bits (`NSQ4`, `19,31 Mio`)** via un **SFT sensible à la quantification par estimateur direct (STE-QAT)** afin de faire tenir près de 2 fois plus de paramètres que la `v1.2` (`18,42M` `Q8_0`) dans la RAM de la calculatrice.

Chaque modèle de langue suit un **pré-entraînement WSD STEM sur 3,50 milliards de tokens** (OpenStax, AutoMathText et notes universitaires STEM en anglais ; corpus français normalisé ASCII de 7,15B tokens issu de Wikipédia STEM, HAL et thèses doctorales en français) suivi d'un **SFT STE-QAT Stage 2 `v2.1`** (**`280 000` paires STEM + `20 %` de rappel de manuels Stage 1**, `<= 220` tokens/paire) pour l'appel autonome d'outils neuro-symboliques **`<cas>` et `<plot>`**, la mécanique `$g = 9,81\text{ m/s}^2$`, la tolérance au langage abrégé, les conversions d'unités SI automatiques et `<calc>...</calc>` dans une **interface graphique native RGB565 320x240 à bulles arrondies** :

1. Choisir la formule et la balise d'outil : Tu poses une question STEM — calcul numérique (`R = ? si U = 9 V, I = 30 mA`, `chute libre distance en 3s`), CAS symbolique (`derivee de x^3 + 2x`, `integrale de x^2 de 0 a 3`, `forme polaire de 2+2i`) ou graphique (`trace sin(x)/x`). Le modèle émet automatiquement `<calc>...</calc>`, `<cas>...</cas>` ou `<plot>...</plot>`.
2. Calculer et tracer en natif : Dès que le moteur C détecte `<calc>` ou `<cas>`, il met en pause la génération, évalue l'opération arithmétique ou CAS symbolique directement sur le processeur de la calculatrice et affiche une pilule interactive (`[ 300 > ]` en orange ou `[ 3*x^2 + 2 > ]` en cyan) dans la bulle — appuie sur `VAR` à tout moment pour ouvrir le tiroir de détail (`C:` / `CAS:`). `<plot>expr</plot>` trace une courbe RGB565 150x76 directement dans la bulle.
3. Continuer la phrase : Le résultat exact est réinjecté proprement dans le cache KV du modèle pour qu'il termine sa réponse en plusieurs étapes (par ex. en enchaînant `abs(2+2i)` puis `angle(2+2i)` pour la forme polaire).

## Architecture `v2.2` (mise à jour pur C), Quantification, Vitesse et Benchmarks Matériels

Tous les binaires `.tns` fonctionnent **nativement tels quels** sous Ndless — la version `v2.2` est une mise à jour pur C du moteur, du CAS et de l'interface ciblant la **TI-Nspire CX II / CX II-T CAS** (`CX2=1`) tout en restant compatible avec les **TI-Nspire CX / CX CAS** d'origine (`CX2=0`), 100 % compatible avec nos modèles `v2.1` `35,93M` `Q4_0` EN & FR existants (`model_q4.bin.tns`).

| Modèle de calculatrice | Fréquence CPU | Tas `malloc()` contigu max | MatMul `INT8` brut (`512x512`) | Vitesse LLM 15M estimée / mesurée |
| --- | --- | --- | --- | --- |
| **TI-Nspire CX CAS** *(overclockée via Nover 3)* | ~220–240 MHz *(132 MHz d'origine)* | ~24 Mo | **20,59 MMAC/s** *(base)* | **~0,93–1,66 tok/s** *(`v1.0`)* |
| **TI-Nspire CX II-T CAS** *(OS 5.3.0.564 + Ndless 5.3)* | 396 MHz *(fréquence d'origine)* | **22 Mo** (`23 068 672` o, `errs=0`, checksum `0x338578C4`) | **48,14 MMAC/s** *(262 144 000 MAC en 5 445 ms, 178 433 ticks @ 32 768 Hz, `CX2=1` `SMLABB` — contre 35,54 MMAC/s / 7 375 ms)* | **1,60 tok/s** *(estimés sur 15M à ~30M MAC/tok ; référence `v1.0` 1,10 tok/s)* |

> **Nouveautés `v2.2` (`nspire-llm/cas_bridge.c`, `ui.c`, `main.c`, `Makefile` — `nspire_llm.tns` `261 336` o) :**
> - **Intégration symbolique complète + pont CAS natif TI-OS (`cas_bridge.c`) :**
>   - **Priorité au CAS natif TI-OS (`string(<expr>)`) :** En contexte Lua OS (`nl_lua_getstate() != NULL`), délègue `<cas>...</cas>` à `math.evalStr("string(" + expr + ")")` pour récupérer les formes exactes et radicaux (`sqrt(2)/2`), avec repli automatique propre vers le CAS C embarqué sur lancements natifs standalone ou modèles non-CAS.
>   - **Intégrateur symbolique C amélioré (`cas_integrate`) :** Ajoute l'**intégration par parties LIATE** (`x^n*sin(ax+b)`, `x^n*cos(ax+b)`, `x^n*exp(ax+b)`, `x^n*ln(x)` — ex. `integrate(x*sin(x), x) -> -x*cos(x) + sin(x)` et `integrate(x*exp(2*x), x) -> (2*x - 1)*exp(2*x)/4`), `1/(x^2 + a^2) -> atan(x/a)/a`, `sqrt(ax+b)`, substitution linéaire `f(a*x+b)` et calcul exact des intégrales définies `$F(b) - F(a)$` (avec repli Simpson).
> - **Visionneuse graphique `<plot>` plein écran (`320x240`, traceur, racines & zoom) :** Appuie sur `Entrée` ou clique au centre du Touchpad lorsqu'une courbe `<plot>` est visible pour ouvrir le traceur interactif 320×240 avec curseur vertical (`Gauche`/`Droite` ou glissement horizontal Touchpad), détection locale de zéro (`[ZERO x=...]`), zoom `2x`/`0,5x` centré (`+`/`Haut`, `-`/`Bas`), grille/bornes (`TAB`) et retour au chat (`ESC`).
> - **Export de la session & preuves CAS (`Ctrl+S`) :** Appuie sur `Ctrl+S` (ou choisis `Exporter (.tns)` dans `MENU`) pour enregistrer prompts, réponses IA, preuves `<calc>`/`<cas>` et domaines `<plot>` dans le dossier de lancement (détecté via `argv[0]`, repli `/documents/`) au format `nAI_notes.tns` (conteneur PKZIP/XML Notes TI-Nspire valide avec `Document.xml` + `Problem1.xml`) ainsi que `nAI_notes.txt.tns`, avec vérification `fwrite`/`fflush`/`fclose` et notification toast.
> - **Fenêtre de contexte glissante sur 2 tours & suivi de courbe :** Conserve une ancre compacte (jusqu'à `64` tokens du tour précédent) en tête de la fenêtre KV de `256` tokens tout en réservant `>= 192` tokens frais pour les questions de suivi (`"trace sa derivee"`, `"plot its derivative"`), mémorise `g_last_math_expr` pour résoudre automatiquement les références (avec repli LLM si non traçable), et efface tout via `DOC`.
> - **Architecture, quantification & moteur `SMLABB` :** Poids `35,93M` `Q4_0` (`19,31 Mio`, `~20,44 Mio` RAM `< 22 Mio`), `144` instructions `smlabb`/`smlabt` + `37` `smlal` sans spill, `forward_batch2`, alignement 32 octets, décodeur spéculatif STEM `16 Ko` et contrôles natifs `v2.1`.
> - Les mesures précédentes sur CX CAS (`20,59 MMAC/s`, `~0,93–1,66 tok/s`) ont été réalisées avec **l'overclocking Nover 3 actif (~220–240 MHz)** et non à 132 MHz d'origine.

## Vérification automatisée `v2.2` et parité runtime EN/FR

Compilé avec `-Wall -Wextra` et validé via `test_v22_host.c` sur les modèles `v2.1` `NSQ4` EN et FR :

- **Tests d'intégration symbolique :** `integrate(x*sin(x), x) -> -x*cos(x) + sin(x)`, `integrate(x*exp(2*x), x) -> (2*x - 1)*exp(2*x)/4`, `integrate(x*cos(x), x) -> x*sin(x) + cos(x)`, `integrate(1/(x^2 + 4), x) -> atan(x/2)/2`, `integrate(sin(3*x + 1), x) -> -cos(3*x + 1)/3`, `integrate(sqrt(x), x) -> 2*x^(3/2)/3`, `integrate(x*ln(x), x) -> x^2*(2*ln(x) - 1)/4`, `integrate(x*sin(x), x, 0, pi) -> 3.14159`.
- **Traceur plein écran `<plot>` & export `Ctrl+S` :** Coordonnées `(x, y)` exactes, détection de racine par dichotomie (`x^2 - 4` en `x = 2`), zoom `2x`/`0,5x`, raccourci `UI_ACT_EXPORT`, dossier `argv[0]`, conteneur PKZIP/CRC32 `nAI_notes.tns` (`Document.xml` + `Problem1.xml`, `unzip -t` OK) + `nAI_notes.txt.tns`, et `"integral of x*sin(x)"` → `"plot its derivative"` (`x*sin(x)`).
- **Fenêtre glissante 2 tours + parité `NSQ4` EN/FR :** Ancre de `38` tokens (EN) / `33` tokens (FR) `<= 64`, `>= 192` tokens disponibles, reset complet `DOC`, alignement `[ALIGN OK]` sur 32 octets et parité gloutonne 100 % bit à bit avec `forward()`.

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

`nspire-llm/` — Le moteur d'inférence pur C `Q4_0` (`NSQ4`) + `Q8_0` (`NSQ8`) (`main.c`), le pont CAS hybride TI-OS + intégrateur symbolique LIATE (`cas_bridge.c`, `cas_bridge.h`), l'interface graphique native `320x240` RGB565 avec traceur plein écran `<plot>` (`ui.c`, `ui.h`), les tests unitaires hôte (`test_v22_host.c`) et `Makefile` supportant `CX2=1` et `CX2=0`

`nspire-bench/` — Un petit benchmark en C utilisé pour mesurer la limite RAM contiguë (`malloc` + checksum) et la vitesse brute `INT8` `SMLABB` de la calculatrice (`nspire-bench/bench.c`)

`nspire-libtest/` — Un test de base pour vérifier Ndless et l'affichage console

`trainer/` — Scripts Python d'entraînement et d'export (`trainer/v20/` contient l'architecture `v2.0` `35,93M` `model_v2.py`, le pré-entraînement WSD `train_wsd_v2.py`, les scripts SFT STE-QAT EN/FR renforcés OOD `sft_v2_en.py` / `sft_v2_fr.py` et l'exportateur `Q4_0` `export_v20.py` ; les scripts `trainer/v12/` et `trainer/` historiques sont conservés)

Installation et utilisation (archive précompilée — `v2.2`)

- **Anglais `v2.2` (`nspire-llm-v2.2-en.zip`, `18,06 Mio` / `18 941 370` o)**, **Français `v2.2` (`nspire-llm-v2.2-fr.zip`, `18,04 Mio` / `18 919 364` o)** et **Pack bilingue EN+FR `v2.2` (`nspire-llm-v2.2-en-fr.zip`, `35,93 Mio` / `37 680 138` o, dossier `nspire-llm/` prêt à copier)** contiennent l'exécutable `v2.2` `nspire_llm.tns` (`261 336` o), `bench.tns` (`88 124` o) et nos poids `v2.1` `Q4_0` `model_q4.bin.tns` (`20 252 716` o / `19,31 Mio`) + `tokenizer.bin.tns`.
- Déjà sur `v2.1` ? Remplace simplement `/documents/nspire-llm/nspire_llm.tns` par **`nspire_llm_v2.2.tns`** (tes poids `model_q4.bin.tns` restent 100 % compatibles).

1. Assure-toi que Ndless est installé et actif sur ta TI-Nspire CX / CX II CAS.
2. Télécharge **`nspire-llm-v2.2-en-fr.zip`** (les deux langues prêtes dans `nspire-llm/`), ou **`nspire-llm-v2.2-en.zip`** / **`nspire-llm-v2.2-fr.zip`** depuis la page Releases et décompresse l'archive sur ton ordinateur.
3. Choisis l'installation **monolingue** (à la racine) ou **bilingue côte à côte** (`en/` + `fr/`) dans `/documents/nspire-llm/` (via TI-Nspire Computer Link, nLink ou TILP) :

Option A — Une seule langue (les 4 fichiers à la racine) :
```text
/documents/nspire-llm/
├── nspire_llm.tns
├── bench.tns
├── model_q4.bin.tns
└── tokenizer.bin.tns
```

*(Note : supprime ou vide les anciens sous-dossiers `en/` ou `fr/` si tu places la `v2.1` à la racine, car `nspire_llm.tns` vérifie `en/` et `fr/` avant la racine.)*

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

`= cas <expr>` ou `cas <expr>` — Évaluation CAS symbolique instantanée (`solve()`, `diff()`, `integrate()`, intégration par parties LIATE, `factor()`, `expand()`, `abs()`, `angle()`, complexes) avec pilule cyan et entrée `CAS:`

`= plot <expr[, xmin, xmax]>` ou `plot <expr>` — Tracer une courbe RGB565 150×76 directement dans une bulle (`[-10, 10]` par défaut, asymptotes écrêtées)

`Entrée` / Clic Touchpad (champ vide avec courbe visible) — Ouvrir la **visionneuse `<plot>` plein écran `320x240`** (`Gauche`/`Droite` ou glissement horizontal = curseur traceur + détection `[ZERO x=...]`, `+`/`-` ou `Haut`/`Bas` = zoom `2x`/`0,5x`, `TAB` = grille/bornes, `ESC` = retour)

`Ctrl+S` (ou `/export`) — Exporter toute la session, les preuves `<calc>`/`<cas>` et les courbes dans le dossier de lancement (via `argv[0]`, repli `/documents/`) au format `nAI_notes.tns` (document Notes PKZIP/XML valide) et `nAI_notes.txt.tns` avec bannière de confirmation

`trig` — Ouvrir la palette trigonométrique 2×3 (`sin(`, `cos(`, `tan(`, `asin(`, `acos(`, `atan(`) avec croix directionnelle / Touchpad + `Entrée`/`Clic`

`π` (`KEY_NSPIRE_PI`) — Ouvrir la palette 3×3 des constantes et symboles (`π`, `e`, `i`, `∞`, `θ`, `°`, `Ω`, `√(`, `±`)

`Ctrl+=` — Ouvrir la palette 2×3 des inégalités et relations (`≠`, `≤`, `≥`, `<`, `>`, `=`)

`Livre / Drapeau / Ctrl+×` — Ouvrir la palette 3×3 de modèles mathématiques et CAS (`()/()` curseur dans le numérateur, `√(`, `²`, `³`, `ln(`, `log(`, `solve(`, `diff(`, `integrate(`)

Raccourcis `Ctrl` directs — `Ctrl+x²` (`√(`), `Ctrl+eˣ` (`ln(`), `Ctrl+10ˣ` (`log(`), `Ctrl+÷` (`()/()` curseur au numérateur), `i` (`i`)

Glissement Touchpad — Glisser le doigt verticalement sur le pavé tactile capacitif pour faire défiler la discussion pixel par pixel, ou naviguer dans un menu/palette ouvert et cliquer au centre pour valider

`MENU` — Ouvrir le menu d'insertion rapide STEM (`R = ? si U = , I = `, `f = ? si T =  ms`, `P = ? si U = , I = `, suffixes d'unités, `/demo`, changement de langue, effacer) avec placement intelligent du curseur au premier paramètre

`VAR` — Afficher ou masquer le tiroir de détail (`C: expr = result` / `CAS: expr = result`) dans les bulles de l'IA

`TAB` (ou `/lang en`, `/lang fr`) — Basculer entre l'anglais et le français à la volée (lorsque les packs `en/` et `fr/` sont installés) et réinitialiser proprement le cache KV

`DOC` (ou `/clear`) — Effacer la discussion, l'ancre du tour précédent et le cache KV (`kv_pos = 0`)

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

2. Entraîner et exporter les poids `v2.1` `Q4_0` (Python + CUDA)

```bash
# 1. Pré-entraînement WSD Stage 1 (3,50B tokens, lang = en ou fr) :
python trainer/v20/train_wsd_v2.py --lang fr --data-dir data/tokenized --out-dir runs/v20_fr --total-steps 53400

# 2. SFT Stage 2 v2.1 Q4_0 STE-QAT (280 000 paires + 20 % rappel, <cas>/<plot>/<calc> autonomes) :
python trainer/v20/sft_v2_fr.py --init-ckpt runs/v20_fr/ckpt_final.pt --out-ckpt runs/v21_fr_sft/sft_v21_fr_final.pt
# (ou trainer/v20/sft_v2_en.py pour l'anglais)

# 3. Export NSQ4 model_q4.bin.tns et empaquetage zip :
python trainer/v20/export_v20.py --lang fr --ckpt runs/v21_fr_sft/sft_v21_fr_final.pt --out-dir release/v21_fr --package-zip release/nspire-llm-v2.1-fr.zip
```

*(Les scripts `v1.2` `18,42M` `Q8_0` restent dans `trainer/v12/` et les anciens scripts `v1.0`/`v1.1` dans `trainer/`.)*

Prochaines étapes

[x] Tester et mesurer nativement sur une TI-Nspire CX II-T CAS (`396 MHz`, OS 5.3.0.564 + Ndless 5.3 — `48,14 MMAC/s` MatMul `INT8` brut, `1,60 tok/s` estimés sur 15M)

[x] Optimiser la boucle interne `matmul_q8()` avec des noyaux `SMLABB` ARMv5TE sans débordement de pile et préchargement complet en RAM

[x] Publier la `v1.2` Anglais & Français (`18,42M` `Q8_0` entraînés sur 3,5B tokens STEM + SFT `<calc>`)

[x] Créer une interface graphique de chat native `320x240` RGB565 via `lcd_blit` (bulles arrondies, pilules `<calc>`, tiroir `VAR`, modèles `MENU` avec curseur intelligent, calcul direct `= <expr>`, garde-fou `<calc>`, télémétrie `tok/s` en direct)

[x] Publier la **`v2.0` unifiée** (quantification 4 bits `Q4_0` + noyau `SMLABB` `matmul_q4` sans débordement + modèles EN & FR `35,93M` `Q4_0` STE-QAT à `25/26` EN et `22/23` FR OOD + interface RGB565)

[x] Publier **`v2.1`** (réinitialisation du cache KV sur `256` tokens par question + pont CAS symbolique `<cas>` + traceur `<plot>` 150×76 intégré + 26 glyphes 5×7 math & français + 4 palettes `π` / `trig` / `Ctrl+=` / `Livre` + glissement capacitif Touchpad + `<cas>` & `<plot>` autonomes via SFT `Q4_0` STE-QAT EN/FR sur `280K` paires + optimisations ARM926EJ-S : noyaux 16 bits `SMLABB`/`SMLABT` sans spill, réutilisation batch-2, alignement L1 32 o, `-O3`/`-Os` et décodeur spéculatif STEM `16 Ko` à parité gloutonne bit à bit)

[x] Publier la mise à jour pur C **`v2.2`** (intégrateur symbolique LIATE/arctan/défini + pont CAS TI-OS `string()` + visionneuse `<plot>` plein écran `320x240` avec traceur/racines/zoom + export `Ctrl+S` `.txt.tns` + fenêtre glissante 2 tours `<= 64` tokens, validée via `test_v22_host.c` sur nos poids `v2.1` `NSQ4` EN & FR)

[ ] Mesurer la vitesse réelle `tok/s` de la `v2.2` `35,93M` `Q4_0` directement sur la TI-Nspire CX II-T CAS physique

[ ] Explorer la mémoire multi-tours et des fenêtres de contexte plus longues dans la limite de `22 Mio`

Licence

Ce projet est sous licence MIT. Voir le fichier LICENSE pour plus de détails.
