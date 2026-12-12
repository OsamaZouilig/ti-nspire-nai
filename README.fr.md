[English](README.md) | Français

nAI — IA STEM hors-ligne pour calculatrices TI-Nspire

Note de transparence : Environ 99 % du moteur en C et du code d'entraînement Python de ce dépôt a été écrit avec Gemini et Antigravity — mon rôle a été de diriger l'architecture, configurer l'environnement matériel et de compilation Linux, flasher les binaires et réaliser tous les tests et le débogage en conditions réelles sur la calculatrice physique.

nAI est un assistant IA entièrement hors-ligne qui tourne directement sur les calculatrices TI-Nspire CX / CX II CAS grâce à Ndless.

Aucun module Wi-Fi, aucun pont série ESP32 et aucune connexion cloud ne sont utilisés. Tout s'exécute localement sur le processeur ARM926EJ-S 32 bits de la calculatrice (sans unité de calcul flottant matérielle, avec 64 Mo de RAM).

Comment ça fonctionne

Un modèle de langage de 18,42M de paramètres (`dim=384`, `10` couches, `6` têtes d'attention, tokenizer Byte-Level BPE `V=4096`, `seq=256`) tient directement dans la RAM de la calculatrice et comprend les questions de maths, physique, chimie et électronique — mais un petit modèle ne doit pas effectuer d'arithmétique flottante brute tout seul.

Dans la version `v1.2`, chaque modèle de langue suit un **pré-entraînement WSD STEM sur 3,5 milliards de tokens** (OpenStax, AutoMathText et notes universitaires STEM en anglais ; corpus français normalisé ASCII de 7,15B tokens issu de Wikipédia STEM, HAL et thèses doctorales en français) suivi d'un **SFT STEM (Stage 2)** pour les conversions d'unités automatiques, les formules directes et l'appel d'outil `<calc>...</calc>` couplé à un évaluateur natif en C :

1. Choisir la formule et convertir les unités : Tu poses une question STEM (par exemple : `R = ? si U = 9 V, I = 30 mA`). Le modèle convertit vers les unités de base (`Convertis 30 mA = 30 / 1000 A.`), pose l'équation et place l'expression dans les balises `<calc>...</calc>` (`Par la loi d'Ohm, R = U / I = <calc>9 / (30 / 1000)</calc> ohm.`).
2. Calculer en natif : Dès que le moteur C détecte `<calc>`, il met en pause la génération de texte, évalue l'expression directement sur le processeur de la calculatrice et affiche `[calc: 9 / (30 / 1000) = 300]`.
3. Continuer la phrase : Le résultat exact (`= 300</calc>`) est re-tokenisé et réinjecté dans le cache KV du modèle pour qu'il termine sa réponse proprement (`ohm.`).

## Architecture `v1.2`, Quantification et Benchmarks Matériels

Tous les binaires `.tns` fonctionnent **nativement tels quels** sous Ndless — la version `v1.2` cible la **TI-Nspire CX II / CX II-T CAS** (`CX2=1`) tout en restant compatible à la compilation avec les **TI-Nspire CX / CX CAS** d'origine (`CX2=0`).

| Modèle de calculatrice | Fréquence CPU | Tas `malloc()` contigu max | MatMul `INT8` brut (`512x512`) | Vitesse LLM 15M estimée / mesurée |
| --- | --- | --- | --- | --- |
| **TI-Nspire CX CAS** *(overclockée via Nover 3)* | ~220–240 MHz *(132 MHz d'origine)* | ~24 Mo | **20,59 MMAC/s** *(base)* | **~0,93–1,66 tok/s** *(`v1.0`)* |
| **TI-Nspire CX II-T CAS** *(OS 5.3.0.564 + Ndless 5.3)* | 396 MHz *(fréquence d'origine)* | **22 Mo** (`23 068 672` o, `errs=0`, checksum `0x338578C4`) | **48,14 MMAC/s** *(262 144 000 MAC en 5 445 ms, 178 433 ticks @ 32 768 Hz, `CX2=1` `SMLABB` — contre 35,54 MMAC/s / 7 375 ms)* | **1,60 tok/s** *(estimés sur 15M à ~30M MAC/tok ; référence `v1.0` 1,10 tok/s)* |

> **Précisions (`v1.2` Moteur & Modèle) :**
> - **Architecture :** 18,42M de paramètres (`dim=384`, `hidden_dim=1120`, `10` couches, `6` têtes d'attention, `2` têtes KV en GQA 3:1, tokenizer Byte-Level BPE `V=4096`, `seq=256`, embeddings partagés).
> - **Quantification et empreinte :** Quantifié `Q8_0` 8 bits (**`19,78 Mio`** / `20 740 652` o pour `model_q8.bin.tns` + `51–53 Ko` pour `tokenizer.bin.tns` par langue). Précharge tout le modèle en un bloc RAM contigu (`[RAM preload]`) dans le tas de 22 Mio de la CX II-T CAS (avec repli automatique par tenseur ou streaming flash).
> - **Moteur C `v1.2` (`nspire-llm/main.c`) :** Exécutable pur C doté de noyaux produit scalaire `INT8` ARMv5TE `SMLABB` tuilés sur 2 lignes sans débordement de pile (`dot32_2row_q8` / `dot32_1row_q8`, trame de pile de 68 octets), compilation `CX2=1` (`--uses-lcd-blit true`, aussi compilable avec `CX2=0`), et détection automatique du format chat `v1.2` `<|user|>`/`<|assistant|>` + Byte-Level BPE.
> - Les mesures précédentes sur CX CAS (`20,59 MMAC/s`, `~0,93–1,66 tok/s`) ont été réalisées avec **l'overclocking Nover 3 actif (~220–240 MHz)** et non à 132 MHz d'origine.

Exemples sur la calculatrice (`v1.2`)

[FR]> R = ? si U = 9 V, I = 30 mA
Convertis 30 mA = 30 / 1000 A. Par la loi d'Ohm, R = U / I = <calc> [calc: 9 / (30 / 1000) = 300]  ohm.

[FR]> P = ? si U = 12 V, I = 2 A
Puissance P = U * I = <calc> [calc: 12 * 2 = 24]  W.

[FR]> f = ? si T = 20 ms
Convertis T = 20 / 1000 s. Frequence f = 1 / T = <calc> [calc: 1 / (20 / 1000) = 50]  Hz.

[FR]> Quelle est l'aire d'un cercle ?
L'aire d'un cercle (ou d'un disque) de rayon r est A = pi * r^2 (avec r le rayon et pi ~= 3.14159).

[FR]> Derivee de x^3 ?
La derivee de x^3 par rapport a x est 3 * x^2.


Contenu du dépôt

nspire-llm/ — Le moteur d'inférence `Q8_0` pur C (`main.c` et `Makefile` supportant `CX2=1` et `CX2=0`)

nspire-bench/ — Un petit benchmark en C utilisé pour mesurer la limite RAM (`malloc` + checksum) et la vitesse brute `INT8` `SMLABB` de la calculatrice (`nspire-bench/bench.c`)

nspire-libtest/ — Un test de base pour vérifier Ndless et l'affichage console

trainer/ — Scripts Python (`trainer/v12/` contient les scripts `v1.2` de pré-entraînement WSD sur 3,5B tokens EN & FR, de SFT STEM Stage 2, d'évaluation et d'export `Q8_0`/Byte-Level BPE)

Installation et utilisation (archive précompilée — `v1.2`)

**Disponibilité des versions :**
- **Anglais `v1.2` (`nspire-llm-v1.2-en.zip`) — Disponible maintenant** sur la page Releases GitHub !
- **Français `v1.2` (`nspire-llm-v1.2-fr.zip`) — Disponible maintenant** sur la page Releases GitHub !
- Chaque archive contient `nspire_llm.tns`, `bench.tns`, `model_q8.bin.tns` et `tokenizer.bin.tns`.

1. Assure-toi que Ndless est installé et actif sur ta TI-Nspire CX / CX II CAS.
2. Télécharge `nspire-llm-v1.2-en.zip` et/ou `nspire-llm-v1.2-fr.zip` depuis la page Releases et décompresse l'archive sur ton ordinateur.
3. Choisis l'installation **monolingue** (à la racine) ou **bilingue côte à côte** (`en/` + `fr/`) dans `/documents/nspire-llm/` (via TI-Nspire Computer Link, nLink ou TILP) :

Option A — Une seule langue (les 4 fichiers à la racine) :
/documents/nspire-llm/
├── nspire_llm.tns
├── bench.tns
├── model_q8.bin.tns
└── tokenizer.bin.tns

*(Note : supprime ou vide les anciens sous-dossiers `en/` ou `fr/` si tu places la `v1.2` à la racine, car `nspire_llm.tns` vérifie `en/` et `fr/` avant la racine.)*

Option B — Anglais + Français côte à côte (pour basculer avec `/lang`) :
/documents/nspire-llm/
├── nspire_llm.tns
├── bench.tns
├── en/
│   ├── model_q8.bin.tns
│   └── tokenizer.bin.tns
└── fr/
    ├── model_q8.bin.tns
    └── tokenizer.bin.tns

4. Ouvre `/documents/nspire-llm/nspire_llm.tns` sur ta calculatrice (choisis `[1] English` ou `[2] Francais` si les deux packs sont présents) et pose tes questions de maths, physique, chimie, électronique ou réseaux !

Commandes et contrôles `v1.3` dans l'application

`= <expr>` ou `/calc <expr>` — Évaluation mathématique C directe instantanée en `0 ms` (contourne l'inférence LLM et affiche une pilule de résultat inspectable)

`MENU` — Ouvrir le menu d'insertion rapide STEM (`R = ? si U = , I = `, `f = ? si T =  ms`, `P = ? si U = , I = `, suffixes d'unités, `/demo`, changement de langue) avec placement intelligent du curseur

`VAR` — Afficher ou masquer le tiroir de détail `<calc>` (`C: expr = result`) dans les bulles de l'IA

`TAB` (ou `/lang en`, `/lang fr`) — Basculer entre l'anglais et le français à la volée (lorsque les packs `en/` et `fr/` sont installés)

`Haut` / `Bas` — Faire défiler la discussion ; `Gauche` / `Droite` — déplacer le curseur de saisie

`/demo` — Lancer une question d'exemple intégrée ; `/clear` — effacer la discussion ; `/quit` — revenir à l'OS TI-Nspire

Appuyer sur `ESC` pendant la génération pour l'interrompre immédiatement (la vitesse `tok/s` en direct s'affiche en haut à droite)

Limites connues et bonnes pratiques

Évalué sur une batterie de 42 questions inédites / hors-distribution (23 en anglais + 19 en français) :

- **Portée STEM en une étape :** Le modèle de `18,42M` paramètres excelle sur les questions canoniques de physique, électronique, chimie et algèbre en une étape (`Var = val unite` ou modèles via `MENU`). Ce n'est **pas** un solveur de problèmes multi-étapes (enchaîner plusieurs formules comme *résistance série -> courant -> puissance* ou *F=ma -> distance* peut perdre des variables) et ce n'est **pas** un CAS symbolique généraliste (nombres complexes, trigonométrie arbitraire, dérivées composées).
- **Sensibilité au format du prompt :** Utilise une notation claire avec espaces et unités SI (`U = 5 V, I = 500 mA` plutôt que `5v 500ma`) ou insère directement un modèle structuré via la touche `MENU` (curseur placé au premier paramètre).
- **Refus conservateurs hors SFT :** Le conditionnement de périmètre (Stage 2 SFT) refuse proprement les questions hors-sujet, mais peut aussi décliner des constantes physiques ou faits scientifiques généraux absents du SFT (ex. vitesse de la lumière, biologie, trigonométrie).
- **Contrôles de sécurité intégrés :** `ESC` stoppe la génération instantanément ; un **garde-fou contre les boucles `<calc>` imbriquées** interrompt automatiquement les répétitions dégénérées (`[loop stopped]`) ; et le préfixe `= <expr>` (ou `/calc <expr>`) exécute le calcul natif en C sans solliciter le réseau de neurones.

Compiler le projet soi-même

1. Compiler l'application calculatrice (Linux / WSL2 avec le SDK Ndless)

cd nspire-llm
make clean && make CX2=1   # TI-Nspire CX II / CX II-T CAS (cible par défaut des releases)
make clean && make CX2=0   # TI-Nspire CX / CX CAS d'origine

2. Entraîner et exporter les poids `v1.2` (Python + CUDA)

# Pipeline Anglais v1.2 :
python trainer/v12/prepare_data.py
python trainer/v12/train_wsd.py
python trainer/v12/sft_en.py
python trainer/v12/eval_sft_en.py
python trainer/v12/export_v12.py

# Pipeline Français v1.2 :
python trainer/v12/prepare_data_fr.py
python trainer/v12/train_wsd_fr.py
python trainer/v12/sft_fr.py
python trainer/v12/eval_sft_fr.py
python trainer/v12/export_v12_fr.py

(Les anciens scripts synthétiques `v1.0`/`v1.1` restent disponibles dans `trainer/`.)

Prochaines étapes

[x] Tester et mesurer nativement sur une TI-Nspire CX II-T CAS (`396 MHz`, OS 5.3.0.564 + Ndless 5.3 — `48,14 MMAC/s` MatMul `INT8` brut, `1,60 tok/s` estimés sur 15M)

[x] Optimiser la boucle interne `matmul_q8()` avec des noyaux `SMLABB` ARMv5TE sans débordement de pile et préchargement complet en RAM

[x] Publier la version anglaise `v1.2` (`nspire-llm-v1.2-en.zip`) — 18,42M de paramètres entraînés sur 3,5B tokens STEM + SFT `<calc>`

[x] Publier le modèle français `v1.2` (`nspire-llm-v1.2-fr.zip`) — 18,42M de paramètres entraînés sur 3,5B tokens STEM français (corpus 7,15B) + SFT rééquilibré 50/50 `<calc>` / formules directes

[x] Créer une interface graphique de chat native via `lcd_blit` (`v1.3` — bulles RGB565 320x240, pilules `<calc>`, tiroir `VAR`, modèles `MENU` avec curseur intelligent, calcul direct `= <expr>`, garde-fou `<calc>`, télémétrie `tok/s` en direct)

[ ] Ajouter la quantification 4 bits (`Q4_0`, `v2.0`) pour faire tenir de plus gros modèles en RAM

Licence

Ce projet est sous licence MIT. Voir le fichier LICENSE pour plus de détails.
