[English](README.md) | Français

nAI — IA STEM hors-ligne pour calculatrices TI-Nspire

Note de transparence : Environ 99 % du moteur en C et du code d'entraînement Python de ce dépôt a été écrit avec Gemini et Antigravity — mon rôle a été de diriger l'architecture, configurer l'environnement matériel et de compilation Linux, flasher les binaires et réaliser tous les tests et le débogage en conditions réelles sur la calculatrice physique.

nAI est un assistant IA entièrement hors-ligne qui tourne directement sur les calculatrices TI-Nspire CX / CX II CAS grâce à Ndless.

Aucun module Wi-Fi, aucun pont série ESP32 et aucune connexion cloud ne sont utilisés. Tout s'exécute localement sur le processeur ARM926EJ-S 32 bits de la calculatrice (sans unité de calcul flottant matérielle, avec 64 Mo de RAM).

Comment ça fonctionne

Dans la version `v2.0`, un modèle de langage de style Llama de **35,93M de paramètres** (`dim=512`, `hidden_dim=1408`, `12` couches, `8` têtes d'attention, `2` têtes KV en GQA 4:1, tokenizer Byte-Level BPE `V=4096`, `seq=256`, embeddings partagés) est quantifié en **`Q4_0` 4 bits (`NSQ4`, `19,31 Mio`)** via un **SFT sensible à la quantification par estimateur direct (STE-QAT)** afin de faire tenir près de 2 fois plus de paramètres que la `v1.2` (`18,42M` `Q8_0`) dans la RAM de la calculatrice.

Chaque modèle de langue suit un **pré-entraînement WSD STEM sur 3,50 milliards de tokens** (OpenStax, AutoMathText et notes universitaires STEM en anglais ; corpus français normalisé ASCII de 7,15B tokens issu de Wikipédia STEM, HAL et thèses doctorales en français) suivi d'un **SFT STE-QAT Stage 2 renforcé hors-distribution (OOD)** (`100 000` paires + `15 %` de rappel de manuels Stage 1) pour les dérivations en une ou plusieurs étapes, les conversions d'unités SI automatiques et l'appel d'outil `<calc>...</calc>` dans une **interface graphique native RGB565 320x240 à bulles arrondies** :

1. Choisir la formule et convertir les unités : Tu poses une question STEM (par exemple : `R = ? si U = 9 V, I = 30 mA`). Le modèle convertit vers les unités de base (`Convertis 30 mA = 30 / 1000 A.`), écrit l'expression dans les balises `<calc>...</calc>` (`Par la loi d'Ohm, R = U / I = <calc>9 / (30 / 1000)</calc> ohm.`), et enchaîne plusieurs formules si nécessaire.
2. Calculer en natif : Dès que le moteur C détecte `<calc>`, il met en pause la génération de texte, évalue l'expression directement sur le processeur de la calculatrice et affiche une pilule interactive (`[ 300 > ]`) dans la bulle — appuie sur `VAR` à tout moment pour ouvrir le tiroir de détail (`C: 9 / (30 / 1000) = 300`).
3. Continuer la phrase : Le résultat exact (`= 300</calc>`) est re-tokenisé et réinjecté dans le cache KV du modèle pour qu'il termine sa réponse proprement (`ohm.`).

## Architecture `v2.1`, Quantification et Benchmarks Matériels

Tous les binaires `.tns` fonctionnent **nativement tels quels** sous Ndless — la version `v2.1` cible la **TI-Nspire CX II / CX II-T CAS** (`CX2=1`) tout en restant compatible à la compilation avec les **TI-Nspire CX / CX CAS** d'origine (`CX2=0`). Elle réutilise directement les modèles `v2.0` `35,93M` `Q4_0` avec un moteur C amélioré (aucun ré-entraînement requis).

| Modèle de calculatrice | Fréquence CPU | Tas `malloc()` contigu max | MatMul `INT8` brut (`512x512`) | Vitesse LLM 15M estimée / mesurée |
| --- | --- | --- | --- | --- |
| **TI-Nspire CX CAS** *(overclockée via Nover 3)* | ~220–240 MHz *(132 MHz d'origine)* | ~24 Mo | **20,59 MMAC/s** *(base)* | **~0,93–1,66 tok/s** *(`v1.0`)* |
| **TI-Nspire CX II-T CAS** *(OS 5.3.0.564 + Ndless 5.3)* | 396 MHz *(fréquence d'origine)* | **22 Mo** (`23 068 672` o, `errs=0`, checksum `0x338578C4`) | **48,14 MMAC/s** *(262 144 000 MAC en 5 445 ms, 178 433 ticks @ 32 768 Hz, `CX2=1` `SMLABB` — contre 35,54 MMAC/s / 7 375 ms)* | **1,60 tok/s** *(estimés sur 15M à ~30M MAC/tok ; référence `v1.0` 1,10 tok/s)* |

> **Précisions (`v2.1` Moteur, Modèle & Entraînement) :**
> - **Architecture :** `35,93M` de paramètres (`35 926 528` ; `dim=512`, `hidden_dim=1408`, `12` couches, `8` têtes d'attention, `2` têtes KV en GQA 4:1, tokenizer Byte-Level BPE `V=4096`, `seq=256`, embeddings partagés) — près de 2x la capacité de la `v1.2` (`18,42M`) dans un peu moins de RAM.
> - **Quantification et empreinte (`NSQ4` / `Q4_0`) :** `18` octets par bloc de `32` poids (échelle FP16 `uint16_t` + `16` octets de quartets compactés = `0,5625` o/poids). `model_q4.bin.tns` pèse **`19,31 Mio`** (`20 252 716` o) + `50–53 Ko` pour `tokenizer.bin.tns` (`54 236` o EN / `51 296` o FR), soit une empreinte RAM totale estimée sur CX II de **`~20,44 Mio`** (`< 22 Mio`). Précharge tout le modèle en un bloc RAM contigu (`[RAM preload]`) avec repli par tenseur ou streaming flash, tout en restant rétrocompatible avec la `v1.2` `NSQ8` (`model_q8.bin.tns`).
> - **Moteur C et interface native `v2.1` (`nspire-llm/main.c`, `cas_bridge.c`, `ui.c`, `ui.h`) :** `nspire_llm.tns` (`249 976` o) doté de noyaux produit scalaire `Q4_0` et `Q8_0` ARMv5TE `SMLABB` tuilés sur 2 lignes sans débordement de pile (`dot32_2row_q4` / `dot32_1row_q4`, `dot32_2row_q8` / `dot32_1row_q8`), **réinitialisation du cache KV par question** (`kv_pos = 0` à chaque nouveau prompt pour garantir la fenêtre complète de `256` tokens par requête tout en conservant l'historique visuel des bulles), **pont CAS symbolique `<cas>`** (`solve()`, `diff()`, `integrate()`, `factor()`, `expand()`, `abs()`, `angle()`, arithmétique complexe + `math.evalStr` TI-OS sous contexte Lua), **traceur graphique `<plot>` 150×76 RGB565 intégré** avec écrêtage des asymptotes, **26 glyphes 5×7 TI-Nspire math & accents français** (`√ π Ω ° θ × ÷ ± ≤ ≥ ≠ ∞ ² ³ · → é è ê à â ç ù û î ô` avec joli-affichage sans corruption de mots et normalisation ASCII), **les 4 palettes déroulantes façon Scratchpad** (`π`, `trig`, `Ctrl+=`, `Livre/Drapeau/Ctrl+×`) + raccourcis `Ctrl` directs (`Ctrl+x²`, `Ctrl+eˣ`, `Ctrl+10ˣ`, `Ctrl+÷`), **glissement capacitif sur le Touchpad** (`touchpad_scan()` pour défiler le chat pixel par pixel ou naviguer dans les grilles), effacement rapide via `DOC`, reset KV sur changement de langue `TAB`, pilules orange `<calc>` et cyan `<cas>` (`[ result > ]`), tiroir `VAR` (`C:` & `CAS:`), modèles `MENU` à curseur intelligent, raccourcis directs `= <expr>` / `= cas <expr>` / `= plot <expr>`, garde-fou anti-boucle (`[loop stopped]`), télémétrie `tok/s` & `RAM 19.3M` et badge d'en-tête net `0xFFFF` sur `0x1B7D` (`EN 37M` / `FR 37M` / `37M`).
> - **Entraînement (`v2.0`) :** Pré-entraînement WSD STEM sur `3,50B` tokens (`53 400` étapes sur RunPod NVIDIA RTX PRO 6000 Blackwell ; EN `val_core=1,7880`, `val_avg=1,8317` ; FR `val_core=2,3407`, `val_avg=2,3386`) + SFT Stage 2 `Q4_0` STE-QAT (arrêt anticipé à l'étape `800` : EN `val_loss=0,0021`, FR `val_loss=0,0029`).
> - Les mesures précédentes sur CX CAS (`20,59 MMAC/s`, `~0,93–1,66 tok/s`) ont été réalisées avec **l'overclocking Nover 3 actif (~220–240 MHz)** et non à 132 MHz d'origine.

## Tableau de score OOD `v2.0` (Hors-Distribution)

Évalué directement sur les poids exportés en `Q4_0` 4 bits (`model_q4.bin.tns`) sur une batterie de prompts inédits, fautes de frappe, problèmes en plusieurs étapes, singularités et refus hors-sujet :

| Pack modèle (`model_q4.bin.tns`) | Précision OOD | Intégrité runtime & format | Points forts et limite restante |
| --- | --- | --- | --- |
| **Anglais `v2.0`** (`35,93M` `Q4_0` STE-QAT) | **`25/26` (`96,2 %`)** | `0/26` écart BF16 vs `Q4_0` ; `26/26` `<eos>` propre ; `0` boucle | Réussit le langage familier (`how many watts for 5v at 500ma`), les problèmes chaînés en 2 et 3 étapes (`R_tot -> I -> P`, `F=ma -> d`, `V, R, t -> P -> E`), constantes (`c = 3e8 m/s`), `sin(30 deg) = 0.5`, dérivées composées, loi de Snell, résonance LC, pH, mitose, garde-fous `R = 0` & `sqrt(-9)`, et refus hors-sujet. *Seule erreur : binaire `101101` vers décimal (`46` au lieu de `45`).* |
| **Français `v2.0`** (`35,93M` `Q4_0` STE-QAT) | **`22/23` (`95,7 %`)** | `23/23` ASCII strict ; `23/23` `<eos>` propre ; `0` boucle | Réussit le langage courant sans accents/apostrophes (`c est quoi la loi d ohm`, `combien de watts pour 5v 500ma`), les dérivations chaînées (`R_tot -> I -> P`, `F=ma -> d`, `U, R, t -> P -> E`), constantes (`c = 3e8 m/s`), `sin(30 deg)`, dérivée de `sin(2x)`, Snell-Descartes, résonance LC, pH, mitose, garde-fous `R = 0` & `sqrt(-9)`, et refus propres. *Seule erreur : binaire `101101` vers décimal (`42` au lieu de `45`).* |

Exemples sur la calculatrice (`v2.0`)

Dans l'interface native `320x240`, les blocs `<calc>expr</calc>` s'affichent proprement sous forme de pilules orange (`[ result > ]`) ; la touche `VAR` ouvre le tiroir de détail (`C: expr = result`) :

```text
[FR 37M]> R = ? si U = 9 V, I = 30 mA
Convertis 30 mA = 30 / 1000 A. Par la loi d'Ohm, R = U / I = [ 300 > ] ohm.
  └─ Tiroir VAR : C: 9 / (30 / 1000) = 300

[FR 37M]> combien de watts pour 5v 500ma
Convertis 500 mA = 500 / 1000 A. Puissance P = U * I = [ 2.5 > ] W.
  └─ Tiroir VAR : C: 5 * (500 / 1000) = 2.5

[FR 37M]> Deux resistances 10 ohm et 20 ohm en serie sous 12V. Puissance totale ?
Resistance totale R = [ 30 > ] ohm. Courant I = U / R = [ 0.4 > ] A. Puissance P = U * I = [ 4.8 > ] W.
  └─ Tiroir VAR : C: 10 + 20 = 30 | 12 / 30 = 0.4 | 12 * 0.4 = 4.8

[FR 37M]> Calcule le courant pour U = 12 V et R = 0 ohm
La division par zero est impossible : si R = 0 ohm, la loi d'Ohm ideale donne un courant de court-circuit infini.

[FR 37M]> = 9 / (30 / 1000)
Calcul direct (0 ms) : [ 300 > ]
  └─ Tiroir VAR : C: 9 / (30 / 1000) = 300

[FR 37M]> = cas solve(x^2-5*x+6=0, x)
[ x = 2 or x = 3 > ]  (pilule CAS cyan)
  └─ Tiroir VAR : CAS: solve(x^2-5*x+6=0, x) = x = 2 or x = 3

[FR 37M]> = plot sin(x)/x
  └─ Affiche une courbe RGB565 150x76 directement dans la bulle (grille 4x4, axes, domaine [-10, 10])
```

Contenu du dépôt

`nspire-llm/` — Le moteur d'inférence pur C `Q4_0` (`NSQ4`) + `Q8_0` (`NSQ8`) (`main.c`), le pont CAS symbolique `<cas>` & évaluateur réel/complexe (`cas_bridge.c`, `cas_bridge.h`), l'interface graphique native `320x240` RGB565 avec traceur `<plot>` (`ui.c`, `ui.h`) et `Makefile` supportant `CX2=1` et `CX2=0`

`nspire-bench/` — Un petit benchmark en C utilisé pour mesurer la limite RAM contiguë (`malloc` + checksum) et la vitesse brute `INT8` `SMLABB` de la calculatrice (`nspire-bench/bench.c`)

`nspire-libtest/` — Un test de base pour vérifier Ndless et l'affichage console

`trainer/` — Scripts Python d'entraînement et d'export (`trainer/v20/` contient l'architecture `v2.0` `35,93M` `model_v2.py`, le pré-entraînement WSD `train_wsd_v2.py`, les scripts SFT STE-QAT EN/FR renforcés OOD `sft_v2_en.py` / `sft_v2_fr.py` et l'exportateur `Q4_0` `export_v20.py` ; les scripts `trainer/v12/` et `trainer/` historiques sont conservés)

Installation et utilisation (archive précompilée — `v2.1`)

- **Anglais `v2.1` (`nspire-llm-v2.1-en.zip`, `18,05 Mio`)** et **Français `v2.1` (`nspire-llm-v2.1-fr.zip`, `18,03 Mio`)** contiennent chacun l'exécutable mis à jour `nspire_llm.tns` (`249 976` o), `bench.tns`, et les poids `v2.0` `model_q4.bin.tns` (`19,31 Mio`) + `tokenizer.bin.tns`.
- `nspire_llm.tns` charge automatiquement `model_q4.bin.tns` (`v2.0` `37M`) en priorité tout en restant rétrocompatible avec `model_q8.bin.tns` (`v1.2` `18,4M`).

1. Assure-toi que Ndless est installé et actif sur ta TI-Nspire CX / CX II CAS.
2. Télécharge `nspire-llm-v2.1-en.zip` et/ou `nspire-llm-v2.1-fr.zip` depuis la page Releases et décompresse l'archive sur ton ordinateur.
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

4. Ouvre `/documents/nspire-llm/nspire_llm.tns` sur ta calculatrice (choisis `[1] English` ou `[2] Francais` si les deux packs sont présents) et pose tes questions de maths, physique, chimie, électronique ou réseaux !

Commandes et contrôles UI `v2.1` dans l'application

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

2. Entraîner et exporter les poids `v2.0` `Q4_0` (Python + CUDA)

```bash
# 1. Pré-entraînement WSD Stage 1 (3,50B tokens, lang = en ou fr) :
python trainer/v20/train_wsd_v2.py --lang fr --data-dir data/tokenized --out-dir runs/v20_fr --total-steps 53400

# 2. SFT Stage 2 Q4_0 STE-QAT renforcé OOD :
python trainer/v20/sft_v2_fr.py --base-ckpt runs/v20_fr/ckpt_final.pt --out-dir runs/v20_fr_sft
# (ou trainer/v20/sft_v2_en.py pour l'anglais)

# 3. Export NSQ4 model_q4.bin.tns et empaquetage zip :
python trainer/v20/export_v20.py --lang fr --ckpt runs/v20_fr_sft/sft_v2_fr_final.pt --out-dir release/v20_fr --package-zip
```

*(Les scripts `v1.2` `18,42M` `Q8_0` restent dans `trainer/v12/` et les anciens scripts `v1.0`/`v1.1` dans `trainer/`.)*

Prochaines étapes

[x] Tester et mesurer nativement sur une TI-Nspire CX II-T CAS (`396 MHz`, OS 5.3.0.564 + Ndless 5.3 — `48,14 MMAC/s` MatMul `INT8` brut, `1,60 tok/s` estimés sur 15M)

[x] Optimiser la boucle interne `matmul_q8()` avec des noyaux `SMLABB` ARMv5TE sans débordement de pile et préchargement complet en RAM

[x] Publier la `v1.2` Anglais & Français (`18,42M` `Q8_0` entraînés sur 3,5B tokens STEM + SFT `<calc>`)

[x] Créer une interface graphique de chat native `320x240` RGB565 via `lcd_blit` (bulles arrondies, pilules `<calc>`, tiroir `VAR`, modèles `MENU` avec curseur intelligent, calcul direct `= <expr>`, garde-fou `<calc>`, télémétrie `tok/s` en direct)

[x] Publier la **`v2.0` unifiée** (quantification 4 bits `Q4_0` + noyau `SMLABB` `matmul_q4` sans débordement + modèles EN & FR `35,93M` `Q4_0` STE-QAT à `25/26` EN et `22/23` FR OOD + interface RGB565)

[x] Publier la mise à jour moteur **`v2.1`** (réinitialisation du cache KV sur `256` tokens par question en conservant l'historique visuel + pont CAS symbolique `<cas>` + traceur `<plot>` 150×76 intégré + 26 glyphes 5×7 math & français + 4 palettes `π` / `trig` / `Ctrl+=` / `Livre` + glissement capacitif Touchpad + effacement rapide `DOC` + badge d'en-tête corrigé)

[ ] Mesurer la vitesse réelle `tok/s` de la `v2.1` `35,93M` `Q4_0` directement sur la TI-Nspire CX II-T CAS physique

[ ] Explorer la mémoire multi-tours et des fenêtres de contexte plus longues dans la limite de `22 Mio`

Licence

Ce projet est sous licence MIT. Voir le fichier LICENSE pour plus de détails.
