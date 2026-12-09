English | Français

nAI — IA STEM hors-ligne pour calculatrices TI-Nspire

Note de transparence : Environ 99 % du moteur en C et du code d'entraînement Python de ce dépôt a été écrit avec Gemini et Antigravity — mon rôle a été de diriger l'architecture, configurer l'environnement matériel et de compilation Linux, flasher les binaires et réaliser tous les tests et le débogage en conditions réelles sur la calculatrice physique.

nAI est un assistant IA entièrement hors-ligne qui tourne directement sur les calculatrices TI-Nspire CX / CX II CAS grâce à Ndless.

Aucun module Wi-Fi, aucun pont série ESP32 et aucune connexion cloud ne sont utilisés. Tout s'exécute localement sur le processeur ARM926EJ-S 32 bits de la calculatrice (sans unité de calcul flottant matérielle, avec 64 Mo de RAM).

Comment ça fonctionne

Un petit modèle de langage d'environ 15M de paramètres tient dans la RAM d'une calculatrice et se débrouille très bien pour comprendre une question et choisir la bonne formule de physique ou d'électronique, mais les petits modèles sont mauvais en calcul numérique pur.

Pour résoudre ce problème, nAI associe le réseau de neurones à un moteur de calcul natif en C :

Choisir la formule : Tu poses une question de maths, physique ou électronique (en français ou en anglais). Le modèle écrit l'équation et place les nombres dans des balises <calc>...</calc> (par exemple : I = U / R = <calc>12 / 6).

Calculer en natif : Dès que le programme C détecte <calc>, il met en pause la génération de texte, résout le calcul directement sur le processeur de la calculatrice et affiche [calc: 12 / 6 = 2].

Continuer la phrase : La réponse exacte est réinjectée dans la mémoire du modèle (cache KV) pour qu'il termine sa phrase proprement (A.).

## Benchmarks sur matériel réel (Base `v1.0`)

Les binaires `.tns` de la version `v1.0` (`nspire-bench.tns` et `nai.tns` / `nspire-llm.tns`) fonctionnent **nativement tels quels sur les modèles TI-Nspire CX et CX II / CX II-T** sous Ndless, sans nécessiter de format binaire séparé.

| Modèle de calculatrice | Fréquence CPU | Tas `malloc()` contigu max | MatMul `INT8` brut (`512x512`) | Vitesse LLM bout-en-bout (`v1.0`) |
| --- | --- | --- | --- | --- |
| **TI-Nspire CX CAS** *(overclockée via Nover 3)* | ~220–240 MHz *(132 MHz d'origine)* | ~24 Mo | **20,59 MMAC/s** | **~0,93–1,66 tok/s** |
| **TI-Nspire CX II-T CAS** *(OS 5.3.0.564 + Ndless 5.3)* | 396 MHz *(fréquence d'origine)* | **22 Mo** (`23 068 672` o, 0 erreur RAM) | **35,54 MMAC/s** *(262,1M MAC en 7 375 ms)* | **1,10 tok/s** *(FR `/demo` : 47 tok en 42 353 ms)* |

> **Précisions :**
> - Les résultats précédents sur CX CAS (`20,59 MMAC/s`, `~0,93–1,66 tok/s`) ont été mesurés avec **l'overclocking Nover 3 actif (~220–240 MHz)** et non à 132 MHz d'origine.
> - **Taille du modèle :** ~8,06 Mo par langue (quantifié `Q8_0` 8 bits, 6 couches, `dim=288`, `hidden_dim=768`, vocabulaire de 4 096 tokens).
> - **Optimisations `v1.1` :** Préchargement complet de `model_q8.bin.tns` en un bloc RAM contigu au démarrage (avec repli par tenseur ou streaming flash), noyau produit scalaire `INT8` tuilé sur 2 lignes et déroulé 8× avec `SMLABB` ARMv5TE, sortie de `k_scale` hors de la boucle d'attention et compilation `-O3 -marm -mcpu=arm926ej-s -msoft-float -funroll-loops`.

Exemple sur la calculatrice

[FR]> salut
Bonjour! Pose une question de maths, physique ou electronique.
[9 tok in 6873 ms (1.30 tok/s)]

[FR]> une resistance 6 ohm est sous 12 donne intensit
Loi d'Ohm: I = U / R = <calc> [calc: 12 / 6 = 2] A.
[17 tok in 17657 ms (0.96 tok/s)]


Contenu du dépôt

nspire-llm/ — Le programme C qui tourne sur la calculatrice (main.c et Makefile)

nspire-bench/ — Un petit benchmark en C utilisé pour mesurer la limite RAM et la vitesse brute de calcul de la calculatrice

nspire-libtest/ — Un test de base pour vérifier Ndless et l'affichage console

trainer/ — Scripts Python (PyTorch) pour générer les problèmes STEM synthétiques, entraîner le tokenizer et le modèle, et exporter les fichiers 8 bits .bin.tns

Installation et utilisation (archive précompilée)

Assure-toi que Ndless est installé et actif sur ta TI-Nspire CX / CX CAS.

Télécharge nAI-v1.0-nspire-cx.zip depuis la page Releases et décompresse-le sur ton ordinateur.

Copie le dossier complet nspire-llm dans /documents/ sur ta calculatrice (via TI-Nspire Computer Link, nLink ou TILP) afin d'obtenir cette arborescence :

/documents/nspire-llm/
├── nspire-llm.tns
├── en/
│   ├── model_q8.bin.tns
│   └── tokenizer.bin.tns
└── fr/
    ├── model_q8.bin.tns
    └── tokenizer.bin.tns


Ouvre /documents/nspire-llm/nspire-llm.tns sur ta calculatrice et choisis [1] English ou [2] Francais.

Commandes dans l'application

/lang en ou /lang fr — Basculer entre l'anglais et le français à la volée

/calc <expr> — Tester directement l'évaluateur mathématique C intégré

/demo — Lancer une question d'exemple intégrée

Maintenir ESC pendant qu'il écrit pour arrêter la génération

Compiler le projet soi-même

1. Compiler l'application calculatrice (Linux / WSL2 avec le SDK Ndless)

cd nspire-llm
make clean && make CX2=0   # TI-Nspire CX / CX CAS originale
make clean && make CX2=1   # TI-Nspire CX II / CX II CAS


2. Entraîner et exporter ses propres poids (Python + CUDA)

cd trainer
pip install -r requirements.txt

python generate_stem_data.py --lang fr --num_samples 250000
python train_tokenizer.py --lang fr
python train_stem.py --lang fr
python export_q8.py --lang fr


(Remplace --lang fr par --lang en pour générer les fichiers du modèle anglais dans trainer/out/en/.)

Prochaines étapes

[x] Tester et mesurer nativement sur une TI-Nspire CX II-T CAS (396 MHz, OS 5.3.0.564 + Ndless 5.3)

[x] Optimiser la boucle interne `matmul()` (`SMLABB` tuilé 2 lignes, déroulage 8×) et précharger tout le modèle en RAM (`v1.1`)

[ ] Mesurer les gains de vitesse `v1.1` sur CX II-T CAS et CX CAS

[ ] Ajouter la quantification 4 bits (Q4_0) pour faire tenir de plus gros modèles en RAM

[ ] Créer une interface graphique de chat propre pour remplacer la console texte basique

Licence

Ce projet est sous licence MIT. Voir le fichier LICENSE pour plus de détails.
