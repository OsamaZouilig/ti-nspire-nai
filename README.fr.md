[English](README.md) | Français

nAI — IA STEM hors-ligne pour calculatrices TI-Nspire

Note de transparence : Environ 99 % du moteur en C et du code d'entraînement Python de ce dépôt a été écrit avec Gemini et Antigravity — mon rôle a été de diriger l'architecture, configurer l'environnement matériel et de compilation Linux, flasher les binaires et réaliser tous les tests et le débogage en conditions réelles sur la calculatrice physique.

nAI est un assistant IA entièrement hors-ligne qui tourne directement sur les calculatrices TI-Nspire CX / CX II CAS grâce à Ndless.

Aucun module Wi-Fi, aucun pont série ESP32 et aucune connexion cloud ne sont utilisés. Tout s'exécute localement sur le processeur ARM926EJ-S 32 bits de la calculatrice (sans unité de calcul flottant matérielle, avec 64 Mo de RAM).

Comment ça fonctionne

Un modèle de langage de 18,42M de paramètres (`dim=384`, `10` couches, `6` têtes d'attention, tokenizer Byte-Level BPE `V=4096`, `seq=256`) tient directement dans la RAM de la calculatrice et comprend les questions de maths, physique, chimie et électronique — mais un petit modèle ne doit pas effectuer d'arithmétique flottante brute tout seul.

Dans la version `v1.2`, le modèle suit un **pré-entraînement WSD STEM sur 3,5 milliards de tokens** (manuels OpenStax, AutoMathText et notes universitaires STEM) suivi d'un **SFT STEM (Stage 2)** pour les conversions d'unités automatiques, le choix des formules et l'appel d'outil `<calc>...</calc>` couplé à un évaluateur natif en C :

1. Choisir la formule et convertir les unités : Tu poses une question STEM (par exemple : `R = ? if V = 9 V, I = 30 mA`). Le modèle convertit vers les unités de base (`Convert 30 mA = 30 / 1000 A.`), pose l'équation et place l'expression dans les balises `<calc>...</calc>` (`By Ohm's law, R = V / I = <calc>9 / (30 / 1000)</calc> ohm.`).
2. Calculer en natif : Dès que le moteur C détecte `<calc>`, il met en pause la génération de texte, évalue l'expression directement sur le processeur de la calculatrice et affiche `[calc: 9 / (30 / 1000) = 300]`.
3. Continuer la phrase : Le résultat exact (`= 300</calc>`) est re-tokenisé et réinjecté dans le cache KV du modèle pour qu'il termine sa réponse proprement (`ohm.`).

## Architecture `v1.2`, Quantification et Benchmarks Matériels

Tous les binaires `.tns` fonctionnent **nativement tels quels** sous Ndless — la version `v1.2` cible la **TI-Nspire CX II / CX II-T CAS** (`CX2=1`) tout en restant compatible à la compilation avec les **TI-Nspire CX / CX CAS** d'origine (`CX2=0`).

| Modèle de calculatrice | Fréquence CPU | Tas `malloc()` contigu max | MatMul `INT8` brut (`512x512`) | Vitesse de référence (`v1.0`, 8M) |
| --- | --- | --- | --- | --- |
| **TI-Nspire CX CAS** *(overclockée via Nover 3)* | ~220–240 MHz *(132 MHz d'origine)* | ~24 Mo | **20,59 MMAC/s** | **~0,93–1,66 tok/s** |
| **TI-Nspire CX II-T CAS** *(OS 5.3.0.564 + Ndless 5.3)* | 396 MHz *(fréquence d'origine)* | **22 Mo** (`23 068 672` o, 0 erreur RAM) | **35,54 MMAC/s** *(262,1M MAC en 7 375 ms)* | **1,10 tok/s** *(FR `/demo` : 47 tok en 42 353 ms)* |

> **Précisions (`v1.2` Moteur & Modèle) :**
> - **Architecture :** 18,42M de paramètres (`dim=384`, `hidden_dim=1120`, `10` couches, `6` têtes d'attention, `2` têtes KV en GQA 3:1, tokenizer Byte-Level BPE `V=4096`, `seq=256`, embeddings partagés).
> - **Quantification et empreinte :** Quantifié `Q8_0` 8 bits (**`19,78 Mio`** / `20 740 652` o pour `model_q8.bin.tns` + `53 Ko` pour `tokenizer.bin.tns`). Précharge tout le modèle en un bloc RAM contigu (`[RAM preload]`) dans le tas de 22 Mio de la CX II-T CAS (avec repli automatique par tenseur ou streaming flash).
> - **Moteur C `v1.2` (`nspire-llm/main.c`) :** Exécutable pur C doté de noyaux produit scalaire `INT8` ARMv5TE `SMLABB` tuilés sur 2 lignes sans débordement de pile (`dot32_2row_q8` / `dot32_1row_q8`, trame de pile de 68 octets), compilation `CX2=1` (`--uses-lcd-blit true`, aussi compilable avec `CX2=0`), et détection automatique du format chat `v1.2` `<|user|>`/`<|assistant|>` + Byte-Level BPE.
> - Les mesures précédentes sur CX CAS (`20,59 MMAC/s`, `~0,93–1,66 tok/s`) ont été réalisées avec **l'overclocking Nover 3 actif (~220–240 MHz)** et non à 132 MHz d'origine.

Exemples sur la calculatrice (`v1.2`)

[v1.2]> R = 100 ohms, I = 1 amp, V = ?
By Ohm's law, V = I * R = <calc> [calc: 1 * 100 = 100]  V.

[v1.2]> R = ? if V = 9 V, I = 30 mA
Convert 30 mA = 30 / 1000 A. By Ohm's law, R = V / I = <calc> [calc: 9 / (30 / 1000) = 300]  ohm.

[v1.2]> P = ? if V = 12 V, I=2A
Power P = V * I = <calc> [calc: 12 * 2 = 24]  W.

[v1.2]> Find the kinetic energy of a 500 g ball moving at 72 km/h.
Convert m = 500 / 1000 kg and v = 72 / 3.6 m/s. KE = 0.5 * m * v^2 = <calc> [calc: 0.5 * (500 / 1000) * (72 / 3.6)^2 = 100]  J.


Contenu du dépôt

nspire-llm/ — Le moteur d'inférence `Q8_0` pur C (`main.c` et `Makefile` supportant `CX2=1` et `CX2=0`)

nspire-bench/ — Un petit benchmark en C utilisé pour mesurer la limite RAM et la vitesse brute `INT8` de la calculatrice

nspire-libtest/ — Un test de base pour vérifier Ndless et l'affichage console

trainer/ — Scripts Python (`trainer/v12/` contient les scripts `v1.2` de pré-entraînement WSD sur 3,5B tokens, de SFT STEM Stage 2, d'évaluation sur 16 prompts et d'export `Q8_0`/Byte-Level BPE)

Installation et utilisation (archive précompilée — `v1.2`)

**Disponibilité des versions :**
- **Anglais `v1.2` (`nspire-llm-v1.2-en.zip`) — Disponible dès maintenant** sur la page Releases ! Contient `nspire_llm.tns`, `bench.tns`, `model_q8.bin.tns` et `tokenizer.bin.tns`.
- **Français `v1.2` (`nspire-llm-v1.2-fr.zip`) — Arrive très bientôt.**

1. Assure-toi que Ndless est installé et actif sur ta TI-Nspire CX / CX II CAS.
2. Télécharge `nspire-llm-v1.2-en.zip` depuis la page Releases et décompresse-le sur ton ordinateur.
3. Copie les 4 fichiers extraits directement dans `/documents/nspire-llm/` sur ta calculatrice (via TI-Nspire Computer Link, nLink ou TILP) :

/documents/nspire-llm/
├── nspire_llm.tns
├── bench.tns
├── model_q8.bin.tns
└── tokenizer.bin.tns

> **Mise à jour depuis `v1.0`/`v1.1` ?** Supprime ou vide les anciens sous-dossiers `en/` ou `fr/` dans `/documents/nspire-llm/` si tu places la `v1.2` à la racine, car `nspire_llm.tns` vérifie `en/` et `fr/` avant la racine. Dès que les deux packs de langue seront disponibles (à la sortie de `nspire-llm-v1.2-fr.zip`), tu pourras aussi les séparer dans `/documents/nspire-llm/en/` et `/documents/nspire-llm/fr/` pour choisir `[1] English` ou `[2] Francais` au démarrage et basculer avec `/lang`.

4. Ouvre `/documents/nspire-llm/nspire_llm.tns` sur ta calculatrice et pose tes questions de maths, physique, chimie ou électronique !

Commandes dans l'application

/lang en ou /lang fr — Basculer entre l'anglais et le français à la volée (lorsque les packs `en/` et `fr/` sont installés)

/calc <expr> — Tester directement l'évaluateur mathématique C intégré

/demo — Lancer une question d'exemple intégrée

/quit — Quitter et revenir à l'OS TI-Nspire

Maintenir ESC pendant qu'il écrit pour arrêter la génération

Compiler le projet soi-même

1. Compiler l'application calculatrice (Linux / WSL2 avec le SDK Ndless)

cd nspire-llm
make clean && make CX2=1   # TI-Nspire CX II / CX II-T CAS (cible par défaut des releases)
make clean && make CX2=0   # TI-Nspire CX / CX CAS d'origine

2. Entraîner et exporter les poids `v1.2` (Python + CUDA)

# Préparer le tokenizer Byte-Level BPE V=4096 et les jeux uint16 (OpenStax + AutoMathText + notes STEM)
python trainer/v12/prepare_data.py

# Stage 1 : Pré-entraînement WSD sur 3,5B tokens (53 400 pas, BF16, décroissance cosinus)
python trainer/v12/train_wsd.py

# Stage 2 : SFT STEM avec appels d'outils <calc> et conversions d'unités
python trainer/v12/sft_en.py

# Vérifier les 16 prompts de test STEM et exporter le modèle Q8_0 + tokenizer
python trainer/v12/eval_sft_en.py
python trainer/v12/export_v12.py

(Les anciens scripts synthétiques `v1.0`/`v1.1` restent disponibles dans `trainer/`.)

Prochaines étapes

[x] Tester et mesurer nativement sur une TI-Nspire CX II-T CAS (396 MHz, OS 5.3.0.564 + Ndless 5.3)

[x] Optimiser la boucle interne `matmul_q8()` avec des noyaux `SMLABB` ARMv5TE sans débordement de pile et préchargement complet en RAM

[x] Publier la version anglaise `v1.2` (`nspire-llm-v1.2-en.zip`) — 18,42M de paramètres entraînés sur 3,5B tokens STEM + SFT `<calc>`

[ ] Publier le modèle français `v1.2` mis à jour (`nspire-llm-v1.2-fr.zip`) — arrive très bientôt !

[ ] Ajouter la quantification 4 bits (Q4_0) pour faire tenir de plus gros modèles en RAM

[ ] Créer une interface graphique de chat propre pour remplacer la console texte basique

Licence

Ce projet est sous licence MIT. Voir le fichier LICENSE pour plus de détails.
