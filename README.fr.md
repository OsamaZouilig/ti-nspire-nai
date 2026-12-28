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

## Refonte graphique `v2.3` Graphite + Instrument Teal, pont CAS TI-OS & Moteur pur C

Tous les binaires `.tns` fonctionnent **nativement tels quels** sous Ndless — la version `v2.3` réunit une **refonte graphique complète `320x240` RGB565** adaptée de **`heydamir/unslop`** (CC BY 4.0, Damir Sokolovsky / `@heydamir`), un **pont CAS natif TI-OS via Lua** (`nAI_CAS.tns` + `nspire_llm.luax.tns` double mode), l'épinglage explicite **`@Out[k]`** pour les relances et les optimisations pur C ARM926EJ-S. Validé sur **TI-Nspire CX II-T CAS** physique (OS 5.3.0.564 + Ndless 5.3, `CX2=1`) et compatible **TI-Nspire CX / CX CAS** (`CX2=0`) avec vos poids `v2.1` `35,93M` `Q4_0` EN & FR existants (`model_q4.bin.tns`).

| Modèle de calculatrice | Fréquence CPU | Tas `malloc()` contigu max | MatMul `INT8` brut (`512x512`) | Vitesse `35,93M` `Q4_0` (`v2.3`) mesurée / estimée |
| --- | --- | --- | --- | --- |
| **TI-Nspire CX CAS** *(overclockée via Nover 3)* | ~220–240 MHz *(132 MHz d'origine)* | ~24 Mo | **20,59 MMAC/s** *(base)* | **~0,93–1,66 tok/s** *(`v1.0`)* |
| **TI-Nspire CX II-T CAS** *(OS 5.3.0.564 + Ndless 5.3)* | 396 MHz *(fréquence d'origine)* | **22 Mo** (`23 068 672` o, `errs=0`, checksum `0x338578C4`) | **48,14 MMAC/s** *(262 144 000 MAC en 5 445 ms, 178 433 ticks @ 32 768 Hz, `CX2=1` `SMLABB`)* | **1,21 tok/s** décodage (`32t`, `26 375 ms`, `spec=5`), **1,52–1,53 tok/s** prefill (`21t`, `13 728–13 854 ms`) |

> **Nouveautés `v2.3` (`ui.h`, `ui.c`, `cas_bridge.c`, `nAI_CAS.lua`, `main.c`, `Makefile` — `nspire_llm.tns` / `nspire_llm.luax.tns` `318 620` o, `nAI_CAS.tns` `1 877` o, ELF `576 900` o : `text=293 660`, `data=16 484`, `bss=266 756`) :**
> - **Thème Graphite + Instrument Teal (`unslop` par `@heydamir`, CC BY 4.0) :** Remplace les anciennes bulles multicolores par une rampe neutre **Graphite** (`#0F0F10` chrome `0x0862`, `#141415` fond `0x10A2`, `#19191B` carte `0x18C3`, `#232325` élevé `0x2104`, `#272729` filet `0x2125`) et **un seul accent Instrument Teal** (`0x2EB7` / fond doux `0x1124`) sur une grille stricte de **4 px** (`24 px` barre haute, `24 px` barre de saisie).
> - **Barre d'onglets persistante (`Chat | Plot | Notes | Tools`) :** Navigue entre les 4 vues depuis n'importe où avec **`Ctrl+Gauche`/`Ctrl+Droite`** ou **`Ctrl+1`..`Ctrl+4`** (icônes 9×8 nettes, télémétrie monospace discrète `EN 37M EXPORTED` / `0.83 t/s` et verrou de relâchement sans fuite de chiffres).
> - **Flux cahier sans bordures & police proportionnelle (`ui.c`) :** Cellules façon Jupyter/Scratchpad (`In[n]` / `Out[n]`, rail gauche 2 px, séparateurs fins), **texte proportionnel** avec invites en gras (calculé directement sur `FONT5X7`/`FONT_EXT` sans table supplémentaire) et chasse fixe réservée aux maths, pilules `<calc>`/`<cas>`, tiroirs `VAR` et **touches keycaps** (`VAR`, `DOC`, `D`, `ESC`).
> - **Pont CAS natif TI-OS (`nAI_CAS.tns` + double mode `nspire_llm.luax.tns`) :** Lanceur optionnel ScriptApp Ndless `luaext` (`platform.apilevel = '2.4'`) qui délègue les requêtes `<cas>` au vrai moteur CAS de l'OS TI-Nspire (`math.evalStr` + `cas_translate_to_ti_syntax()` pour `∫`/`𝑑`/`π`/`∞`), tout en gardant **100 % de l'inférence LLM, de la tokenisation et du rendu RGB565 en pur C ARM** sans aucune perte de vitesse (`1,21 tok/s` décodage, `1,53 tok/s` prefill). `nspire_llm.luax.tns` s'exécute aussi directement en autonome.
> - **Relance explicite par clic (`@Out[k]`) :** Chaque question démarre par défaut sur un contexte propre de `256` tokens (zéro pollution silencieuse). Utilise `Haut`/`Bas` pour cibler une réponse précédente (`CLICK:REPLY`) et `Clic` (ou clic central touchpad) pour l'épingler en relance unique (`@Out[k]`, `ESC` pour annuler, réinitialisation automatique après 1 question).
> - **Optimisations ARM926EJ-S pur C & garde-fous :** Chemin rapide `fp16_to_q24()` sans branchement, **LUTs L1 `4 Ko` `sigmoid` + `2 Ko` `exp(-x)`**, produit scalaire d'attention `Q·K` entier déroulé 4×, décodage spéculatif N-gramme dynamique sur invite + réponse (**`spec_hits` `76` → `127`, +67 %** sur 12 invites EN/FR avec parité gloutonne bit à bit 12/12), **`220` `smlabb`/`smlabt` + `47` `smlal`**, garde-fous `[calc limit]` et répétitions (`[loop stopped]`), et récupération `[incomplete tag]`.
> - **CAS C embarqué, Plot, Notes & Tools :** Intégrales de rapports trigo/sec/csc/puissances (`sin(x)^2/cos(x)`, `1/cos(x)`, `sin(x)^2`, etc.), correction de l'annulation float64 de `limit()` (`limit((1-cos(x))/x^2, x, 0) = 0.5`), réparation automatique des parenthèses `<cas>`. **Plot** ajoute graduations numériques, courbe 2 px teal, `f'(x)` en pointillés (`D`) et pied keycaps ; **Notes** affiche `nAI_notes.txt.tns` ; **Tools** aligne 8 actions (`=`, `cas`, `dec`, `/bench`, `^S`, `/load`, `TAB`, `DOC`).

## Vérification matérielle et automatisée `v2.3`

**`/bench` réel sur TI-Nspire CX II-T CAS (`35,93M` `Q4_0` `19,3M`) :**
- **Autonome (`nspire_llm.tns`, `RAM preload`) :** `prefill=13854ms (21t, 1,52 tok/s)`, `decode=26375ms (32t, 1,21 tok/s)`, `matmul 80% / attn 10% / misc 10%`, `spec=5`, `free>=4096KB`.
- **Pont CAS Lua (`nAI_CAS.tns` + `nspire_llm.luax.tns`, `RAM per-tensor`) :** `prefill=13728ms (21t, 1,53 tok/s)`, `decode=26381ms (32t, 1,21 tok/s)`, `spec=5`, `free>=4096KB`.
- **Tests matériels :** `cas limit((1-cos(x))/x^2,x,0)` → `[ 0.5 > ]`, `cas integrate(sin(x^2/cos(x)),x)` → rejet propre (non élémentaire), bascule `TAB` EN↔FR + `derivee de sin(x^2/cos(x))` réparée et exacte, et `integral of x*sin(x)` → `plot its derivative` → courbe teal `y = x*sin(x)` avec `CLICK:REPLY`.

**Tests hôte automatisés (`-Wall -Wextra -Werror`, `test_v23_host.c` + `host_test_ui_v21.c`) :**
- **UI cahier, onglets & rendu proportionnel :** `'iiiiii'` (`x=72`) < `'mmmmmm'` (`x=84`), splash, 4 onglets (`Chat`, `Plot`, `Notes`, `Tools`), `Ctrl+Gauche`/`Ctrl+Droite` & `Ctrl+1..4` sans fuite de chiffres, lanceur Tools (`cas ` + `UI_ACT_BENCH`), épingle `@Out[k]`, et `host_test_ui_v21` (`pix0=14296, max_scroll=428, menu_sel=3`).
- **CAS, conversions, export & parité modèle :** `22/22` tests CAS + `10/10` dérivées trigo, traduction syntaxe TI-CAS, `7/7` conversions de bases, `g_app_dir` déplaçable, dérivée `D` + panoramique `±25%`, PKZIP `nAI_notes.tns` + `nAI_notes.txt.tns` + CRC32 `nAI_session.bin.tns`, `[ALIGN OK]` 32 octets, et **parité gloutonne 12/12 bit à bit EN & FR `NSQ4`**.

Exemples sur la calculatrice (`v2.3`)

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

`nspire-llm/` — Le moteur d'inférence pur C `Q4_0` (`NSQ4`) + `Q8_0` (`NSQ8`) (`main.c`), le pont CAS hybride TI-OS + intégrateur symbolique LIATE/trigo (`cas_bridge.c`, `cas_bridge.h`), le lanceur ScriptApp Ndless `luaext` optionnel (`nAI_CAS.lua`), l'interface graphique native `320x240` RGB565 Graphite Notebook avec traceur plein écran `<plot>` (`ui.c`, `ui.h`), les tests unitaires hôte (`test_v23_host.c`) et `Makefile` supportant `CX2=1` et `CX2=0`

`nspire-bench/` — Un petit benchmark en C utilisé pour mesurer la limite RAM contiguë (`malloc` + checksum) et la vitesse brute `INT8` `SMLABB` de la calculatrice (`nspire-bench/bench.c`)

`nspire-libtest/` — Un test de base pour vérifier Ndless et l'affichage console

`trainer/` — Scripts Python d'entraînement et d'export (`trainer/v20/` contient l'architecture `v2.0` `35,93M` `model_v2.py`, le pré-entraînement WSD `train_wsd_v2.py`, les scripts SFT STE-QAT EN/FR renforcés OOD `sft_v2_en.py` / `sft_v2_fr.py` et l'exportateur `Q4_0` `export_v20.py` ; les scripts `trainer/v12/` et `trainer/` historiques sont conservés)

Installation et utilisation (archive précompilée — `v2.3`)

- **Anglais `v2.3` (`nspire-llm-v2.3-en.zip`, `18,26 Mio` / `19 143 236` o)**, **Français `v2.3` (`nspire-llm-v2.3-fr.zip`, `18,24 Mio` / `19 121 230` o)** et **Pack bilingue EN+FR `v2.3` (`nspire-llm-v2.3-en-fr.zip`, `36,13 Mio` / `37 882 048` o, dossier `nspire-llm/` prêt à copier / TI-Planet)** contiennent `nspire_llm.tns` (`318 620` o), `nspire_llm.luax.tns` double mode (`318 620` o), `nAI_CAS.tns` (`1 877` o), `bench.tns` (`88 124` o) et nos poids `v2.1` `Q4_0` `model_q4.bin.tns` (`20 252 716` o / `19,31 Mio`) + `tokenizer.bin.tns`.
- Déjà sur `v2.1`/`v2.2` ? Remplace simplement les exécutables `.tns` par `nspire_llm.tns`, `nspire_llm.luax.tns` et `nAI_CAS.tns` (tes poids `model_q4.bin.tns` et `tokenizer.bin.tns` restent 100 % compatibles).
- **Lancement :** Ouvre **`nAI_CAS.tns`** pour le vrai moteur CAS natif de l'OS TI-Nspire (nécessite `nspire_llm.luax.tns` dans le même dossier ; `nspire_llm.luax.tns` tourne aussi directement en autonome sans dupliquer `nspire_llm.tns`), ou ouvre **`nspire_llm.tns`** directement.

1. Assure-toi que Ndless est installé et actif sur ta TI-Nspire CX / CX II CAS.
2. Télécharge **`nspire-llm-v2.3-en-fr.zip`** (les deux langues prêtes dans `nspire-llm/`), ou **`nspire-llm-v2.3-en.zip`** / **`nspire-llm-v2.3-fr.zip`** depuis la page Releases et décompresse l'archive sur ton ordinateur.
3. Choisis l'installation **monolingue** (à la racine) ou **bilingue côte à côte** (`en/` + `fr/`) dans `/documents/nspire-llm/` (via TI-Nspire Computer Link, nLink ou TILP) :

Option A — Une seule langue (fichiers à la racine) :
```text
/documents/nspire-llm/
├── nAI_CAS.tns          # lanceur Lua CAS optionnel (appelle nspire_llm.luax.tns)
├── nspire_llm.luax.tns  # binaire double mode (via nAI_CAS.tns ou autonome)
├── nspire_llm.tns
├── bench.tns
├── model_q4.bin.tns
└── tokenizer.bin.tns
```

*(Note : supprime ou vide les anciens sous-dossiers `en/` ou `fr/` si tu places les poids à la racine, car `nspire_llm.tns` vérifie `en/` et `fr/` avant la racine. Tu peux aussi omettre `nspire_llm.tns` et lancer `nspire_llm.luax.tns` directement pour éviter de stocker deux copies du binaire.)*

Option B — Anglais + Français côte à côte (pour basculer avec `TAB` / `/lang`) :
```text
/documents/nspire-llm/
├── nAI_CAS.tns
├── nspire_llm.luax.tns
├── nspire_llm.tns
├── bench.tns
├── en/
│   ├── model_q4.bin.tns
│   └── tokenizer.bin.tns
└── fr/
    ├── model_q4.bin.tns
    └── tokenizer.bin.tns
```

4. Ouvre `/documents/nspire-llm/nAI_CAS.tns` (pour le CAS natif TI-OS) ou `nspire_llm.tns` sur ta calculatrice (choisis `[1] English` ou `[2] Francais` si les deux packs sont présents) et pose tes questions de maths, physique, chimie, électronique, CAS, tracés de courbes ou réseaux !

Commandes et contrôles UI `v2.3` dans l'application

`Ctrl+Gauche` / `Ctrl+Droite` ou `Ctrl+1..4` — Changer d'onglet persistant (`Chat | Plot | Notes | Tools`) depuis n'importe où

`Haut` / `Bas` + `Clic` (onglet Chat) — Parcourir et cibler une réponse précédente (`CLICK:REPLY`) ; appuie sur `Clic` / clic central touchpad pour l'épingler en relance unique (`@Out[k]`, `ESC` annule, auto-effacement après 1 question)

`= <expr>` ou `/calc <expr>` — Évaluation scientifique directe instantanée en `0 ms` (`+ - * / ^`, trigo, `sqrt`, `ln`, `pi`, `e`)

`bin` / `hex` / `dec` / `oct` — Conversions de bases exactes en `0 ms` (ex. `bin 45`, `dec 0b101101`, `hex 255`)

`/bench` — Lancer le profileur matériel SP804 en direct (`tok/s` prefill/décodage, `spec`, % `matmul`/`attn`/`misc`, tas libre)

`/load` — Recharger la session binaire sauvegardée avec CRC32 (`nAI_session.bin.tns`)

`= cas <expr>` ou `cas <expr>` — Évaluation CAS symbolique instantanée (passe par `math.evalStr` de l'OS TI-Nspire via `nAI_CAS.tns`, avec repli CAS C embarqué pour `solve()`, `diff()`, `integrate()`, intégrales LIATE/rapports trigo, `limit()`, `factor()`, `expand()`, `abs()`, `angle()`, complexes)

`= plot <expr[, xmin, xmax]>` ou `plot <expr>` — Tracer une courbe teal avec graduations numériques (`[-10, 10]` par défaut, asymptotes écrêtées) ; appuie sur **`D`** dans `Plot` pour afficher la dérivée `f'(x)` en pointillés

`Entrée` / Clic Touchpad (champ vide avec courbe visible) — Ouvrir la **visionneuse `<plot>` plein écran `320x240`** (`Gauche`/`Droite` ou glissement horizontal = curseur traceur + détection `[ZERO x=...]`, `+`/`-` ou `Haut`/`Bas` = zoom `2x`/`0,5x`, `D` = dérivée `f'(x)`, `TAB` = grille/bornes, `ESC` = retour)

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

Limites connues et bonnes pratiques (`v2.3`)

La `v2.0`/`v2.1` (`35,93M` `Q4_0` STE-QAT) a résolu les principales limites OOD de la `v1.2` — langage familier/sans accents (`5v 500ma`), problèmes chaînés en 2 ou 3 étapes, constantes physiques et cas limites `R = 0` / `sqrt(-n)` — atteignant **`25/26` (EN)** et **`22/23` (FR)** sur nos tests hors-distribution. Garde ces dernières limites en tête (confirmées lors de notre test de stress `v2.3`) :

- **Conversions binaires/radices multi-bits :** Avec un vocabulaire BPE de `4 096` tokens, le modèle neuronal seul peut dévier de `+/-1` à `3` sur les chaînes binaires ou hexadécimales. En `v2.3`, utilise le raccourci instantané **`0 ms` `bin`/`hex`/`dec`/`oct`** (ex. `dec 0b101101` → `45`) ou `= <expr>` pour un calcul exact.
- **Intégrales non élémentaires & problèmes complexes :** Des expressions comme `integrate(sin(x^2/cos(x)), x)` n'ont pas de primitive élémentaire (le CAS TI-OS et le CAS C embarqué les rejettent proprement ; l'intégration numérique définie fonctionne). Sur les dérivées/intégrales imbriquées ou problèmes multi-contraintes jamais vus, le modèle `35,93M` peut encore omettre une parenthèse — lance **`nAI_CAS.tns`** et utilise `cas ...` / `= ...` pour un résultat exact instantané.
- **Contrôles de sécurité intégrés :** `ESC` stoppe la génération immédiatement ; les garde-fous `[calc limit]` et anti-répétition interrompent automatiquement les boucles dégénérées (`[loop stopped]`) ; les balises inachevées sont résolues ou marquées `[incomplete tag]` ; et `= <expr>` / `cas <expr>` contournent complètement le réseau de neurones.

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

[x] Publier la mise à jour pur C **`v2.2`** (intégrateur symbolique LIATE/arctan/défini + pont CAS TI-OS `string()` + visionneuse `<plot>` plein écran `320x240` avec traceur/racines/zoom + export `Ctrl+S` `.tns` ZIP + fenêtre glissante 2 tours `<= 64` tokens, validée via `test_v22_host.c` sur nos poids `v2.1` `NSQ4` EN & FR)

[x] Publier **`v2.3`** Graphite + Instrument Teal Notebook UI (adaptée de `heydamir/unslop`, CC BY 4.0 : grille 4 px, onglets persistants `Chat | Plot | Notes | Tools` via `Ctrl+</>` et `Ctrl+1..4`, cellules `In[n]`/`Out[n]`, police proportionnelle, touches keycaps, graduations plot, `f'(x)` pointillé, lanceur Tools aligné), **pont CAS natif TI-OS Lua** (`nAI_CAS.tns` + double mode `nspire_llm.luax.tns`), épingle de relance explicite **`@Out[k]`**, et optimisations ARM926EJ-S pur C (LUTs `4 Ko` `sigmoid` + `2 Ko` `exp(-x)`, attention `Q·K` entière, spec draft N-gramme dynamique `+67 %`, vérifié sur CX II-T CAS à **`1,21 tok/s` décodage / `1,52–1,53 tok/s` prefill**)

[ ] Explorer un ré-entraînement GPU `v3.0` (SFT multi-tours & quantification Group-64/Q3 pour `seq=512`)

Licence

Ce projet est sous licence MIT. Voir le fichier LICENSE pour plus de détails.
