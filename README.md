English | [Français](README.fr.md)

nAI — Offline STEM AI for TI-Nspire Calculators

Transparency Note: About 99% of the C engine and Python training code in this repo was written with Gemini and Antigravity—my role was directing the architecture, setting up the hardware/Linux build environment, flashing builds, and doing all the real-world testing and debugging on the physical calculator.

nAI is a completely offline AI assistant that runs directly on TI-Nspire CX / CX II CAS calculators using Ndless.

There is no Wi-Fi, no ESP32 serial bridge, and no cloud connection involved. Everything runs locally on the calculator's 32-bit ARM926EJ-S processor (no hardware floating-point unit, 64 MB of RAM).

How It Works

In `v2.0`, a **35.93M-parameter** Llama-style language model (`dim=512`, `hidden_dim=1408`, `12` layers, `8` attention heads, `2` KV heads with 4:1 GQA, `V=4096` Byte-Level BPE tokenizer, `seq=256`, tied embeddings) is quantized to **`Q4_0` 4-bit (`NSQ4`, `19.31 MiB`)** using **Straight-Through Estimator Quantization-Aware SFT (STE-QAT)** so nearly 2x the model capacity of `v1.2` (`18.42M` `Q8_0`) fits comfortably inside the calculator's RAM.

Each language model goes through **3.50B tokens of Warmup-Stable-Decay (WSD) STEM pretraining** (OpenStax, AutoMathText, and university STEM notes for English; 7.15B-token ASCII-normalized Wikipedia STEM, HAL, and doctoral theses corpus for French) followed by **OOD-hardened Stage 2 STE-QAT SFT** (`100,000` pairs + `15%` Stage-1 textbook replay) for single- and multi-step STEM derivations, deterministic SI unit conversions, and `<calc>...</calc>` tool-calling inside a native **320x240 RGB565 rounded-bubble UI**:

1. Pick the Formula & Convert Units: You ask a STEM question (for example: `R = ? if V = 9 V, I = 30 mA`). The model converts to base units (`Convert 30 mA = 30 / 1000 A.`), writes the equation inside `<calc>...</calc>` tags (`By Ohm's law, R = V / I = <calc>9 / (30 / 1000)</calc> ohm.`), and chains multi-step formulas when needed.
2. Calculate Natively: As soon as the C runtime sees `<calc>`, it pauses token generation, solves the arithmetic expression directly on the calculator's CPU, and renders an interactive inline pill (`[ 300 > ]`) inside the chat bubble—press `VAR` at any time to toggle the inset derivation drawer (`C: 9 / (30 / 1000) = 300`).
3. Keep Talking: The exact numerical result (`= 300</calc>`) is re-tokenized and fed back through the model's KV cache so it finishes the answer cleanly (`ohm.`).

## `v2.1` Architecture, Quantization & Hardware Benchmarks

All `.tns` binaries run **natively out-of-the-box** under Ndless—`v2.1` targets **TI-Nspire CX II / CX II-T CAS** (`CX2=1`) and remains source-compatible with original **TI-Nspire CX / CX CAS** (`CX2=0`). It uses the trained `v2.0` `35.93M` `Q4_0` models directly with an upgraded C runtime (zero model retraining needed).

| Calculator Model | CPU Clock | Max Contiguous `malloc()` | Raw `INT8` MatMul (`512x512`) | Est. 15M LLM / Measured Speed |
| --- | --- | --- | --- | --- |
| **TI-Nspire CX CAS** *(Nover 3 overclocked)* | ~220–240 MHz *(stock 132 MHz)* | ~24 MB | **20.59 MMAC/s** *(baseline)* | **~0.93–1.66 tok/s** *(`v1.0`)* |
| **TI-Nspire CX II-T CAS** *(OS 5.3.0.564 + Ndless 5.3)* | 396 MHz *(stock)* | **22 MB** (`23,068,672` B, `errs=0`, checksum `0x338578C4`) | **48.14 MMAC/s** *(262,144,000 MACs in 5,445 ms, 178,433 ticks @ 32,768 Hz, `CX2=1` `SMLABB` — up from 35.54 MMAC/s / 7,375 ms)* | **1.60 tok/s** *(est. 15M-param @ ~30M MACs/tok; `v1.0` baseline 1.10 tok/s)* |

> **Notes (`v2.1` Runtime, Model & Training Specs):**
> - **Architecture:** `35.93M` parameters (`35,926,528`; `dim=512`, `hidden_dim=1408`, `12` layers, `8` attention heads, `2` KV heads with 4:1 GQA, `V=4096` Byte-Level BPE tokenizer, `seq=256`, tied embeddings) — nearly 2x the parameters of `v1.2` (`18.42M`) in slightly less RAM.
> - **Quantization & Footprint (`NSQ4` / `Q4_0`):** `18` B per `32`-weight block (`uint16_t` FP16 scale + `16` packed nibble bytes = `0.5625` B/weight). `model_q4.bin.tns` is **`19.31 MiB`** (`20,252,716` B) + `50–53 KB` `tokenizer.bin.tns` (`54,236` B EN / `51,296` B FR), for a total estimated CX II RAM footprint of **`~20.44 MiB`** (`< 22 MiB` heap ceiling). Preloads into a single contiguous RAM block (`[RAM preload]`) with per-tensor RAM and flash-streaming fallbacks, and stays backwards-compatible with `v1.2` `NSQ8` (`model_q8.bin.tns`).
> - **`v2.1` C Engine & Native UI (`nspire-llm/main.c`, `cas_bridge.c`, `ui.c`, `ui.h`):** `249,976` B `nspire_llm.tns` featuring zero-spill pipelined ARMv5TE `SMLABB` 2-row tiled `Q4_0` and `Q8_0` dot-product kernels (`dot32_2row_q4` / `dot32_1row_q4`, `dot32_2row_q8` / `dot32_1row_q8`), **per-turn KV cache reset** (`kv_pos = 0` at every new prompt so each question gets the full `256`-token context window while keeping visual chat scrollback intact), **`<cas>` Symbolic CAS Bridge** (`solve()`, `diff()`, `integrate()`, `factor()`, `expand()`, `abs()`, `angle()`, complex arithmetic, plus TI-OS `math.evalStr` when hosted in Lua), **Inline `<plot>` 150×76 RGB565 curve renderer** with asymptote clamping, **26 custom 5×7 TI-Nspire math & French glyphs** (`√ π Ω ° θ × ÷ ± ≤ ≥ ≠ ∞ ² ³ · → é è ê à â ç ù û î ô` with boundary-safe ASCII pretty-printing & normalization), **all 4 Scratchpad drop-down palettes** (`π`, `trig`, `Ctrl+=`, `Book/Flag/Ctrl+×`) + direct `Ctrl` combos (`Ctrl+x²`, `Ctrl+eˣ`, `Ctrl+10ˣ`, `Ctrl+÷`), **capacitive touchpad finger-sliding** (`touchpad_scan()` for smooth viewport scrolling & popup gliding), `DOC` key quick-clear, clean KV reset on `TAB` language switch, rounded-bubble chat UI, orange `<calc>` / cyan `<cas>` `[ result > ]` pills, `VAR` derivation drawer (`C:` & `CAS:`), `MENU` smart-cursor templates, instant `= <expr>` / `= cas <expr>` / `= plot <expr>` modes, nested-`<calc>` loop guard (`[loop stopped]`), live `tok/s` & `RAM 19.3M` status telemetry, and crisp `0xFFFF`-on-`0x1B7D` dynamic `EN 37M` / `FR 37M` (`NSQ4`) or `EN 18.4M` / `FR 18.4M` (`NSQ8`) header badges.
> - **Training (`v2.0`):** `3.50B`-token WSD STEM pretraining (`53,400` steps on RunPod NVIDIA RTX PRO 6000 Blackwell; EN `val_core=1.7880`, `val_avg=1.8317`; FR `val_core=2.3407`, `val_avg=2.3386`) + Stage 2 `Q4_0` STE-QAT SFT (early stop at step `800`: EN `val_loss=0.0021`, FR `val_loss=0.0029`).
> - Earlier CX CAS numbers (`20.59 MMAC/s`, `~0.93–1.66 tok/s`) were measured with **Nover 3 overclocking active (~220–240 MHz)** rather than stock 132 MHz.

## `v2.0` Out-of-Distribution (OOD) Benchmark Scorecard

Evaluated directly on the exported `Q4_0` 4-bit weights (`model_q4.bin.tns`) across unseen/OOD STEM prompts, typos, multi-step derivations, singularities, and off-topic refusals:

| Model Pack (`model_q4.bin.tns`) | OOD Accuracy | Runtime & Format Integrity | Key Highlights & Remaining Limit |
| --- | --- | --- | --- |
| **English `v2.0`** (`35.93M` `Q4_0` STE-QAT) | **`25/26` (`96.2%`)** | `0/26` BF16-vs-`Q4_0` drift; `26/26` clean `<eos>`; `0` loops | Passes casual typos (`how many watts for 5v at 500ma`), 2-step & 3-step chained problems (`R_tot -> I -> P`, `F=ma -> d`, `V, R, t -> P -> E`), constants (`c = 3e8 m/s`), `sin(30 deg) = 0.5`, chain rule, Snell's law, LC resonance, pH, mitosis, `R = 0` & `sqrt(-9)` domain guards, and clean refusals. *Only miss: binary `101101` to decimal (`46` vs `45`).* |
| **French `v2.0`** (`35.93M` `Q4_0` STE-QAT) | **`22/23` (`95.7%`)** | `23/23` strict ASCII; `23/23` clean `<eos>`; `0` loops | Passes casual phrasing without accents/apostrophes (`c est quoi la loi d ohm`, `combien de watts pour 5v 500ma`), multi-step chained derivations (`R_tot -> I -> P`, `F=ma -> d`, `U, R, t -> P -> E`), constants (`c = 3e8 m/s`), `sin(30 deg)`, `sin(2x)` derivative, Snell-Descartes, LC resonance, pH, mitosis, `R = 0` & `sqrt(-9)` domain guards, and clean refusals. *Only miss: binary `101101` to decimal (`42` vs `45`).* |

Examples on the Calculator (`v2.0`)

In the native `320x240` UI, `<calc>expr</calc>` blocks render cleanly as inline orange pills (`[ result > ]`); pressing `VAR` toggles the inset derivation drawer (`C: expr = result`):

```text
[EN 37M]> R = ? if V = 9 V, I = 30 mA
Convert 30 mA = 30 / 1000 A. By Ohm's law, R = V / I = [ 300 > ] ohm.
  └─ VAR drawer: C: 9 / (30 / 1000) = 300

[EN 37M]> how many watts for 5v at 500ma
Convert 500 mA = 500 / 1000 A. Power P = V * I = [ 2.5 > ] W.
  └─ VAR drawer: C: 5 * (500 / 1000) = 2.5

[EN 37M]> Two resistors 10 ohm and 20 ohm in series on 12V. Find total power.
Total resistance R = [ 30 > ] ohm. Current I = V / R = [ 0.4 > ] A. Power P = V * I = [ 4.8 > ] W.
  └─ VAR drawer: C: 10 + 20 = 30 | 12 / 30 = 0.4 | 12 * 0.4 = 4.8

[EN 37M]> Find current for V = 12 V and R = 0 ohm
Division by zero is undefined: if R = 0 ohm, ideal Ohm's law gives an infinite short-circuit current.

[EN 37M]> = 9 / (30 / 1000)
Direct calculation (0 ms): [ 300 > ]
  └─ VAR drawer: C: 9 / (30 / 1000) = 300

[EN 37M]> = cas solve(x^2-5*x+6=0, x)
[ x = 2 or x = 3 > ]  (cyan CAS pill)
  └─ VAR drawer: CAS: solve(x^2-5*x+6=0, x) = x = 2 or x = 3

[EN 37M]> = plot sin(x)/x
  └─ Renders inline 150x76 RGB565 curve with 4x4 grid, axes & domain caption [-10, 10]
```

What's in This Repo

`nspire-llm/` — Pure-C `Q4_0` (`NSQ4`) + `Q8_0` (`NSQ8`) inference engine (`main.c`), hybrid symbolic `<cas>` + scientific real/complex evaluator (`cas_bridge.c`, `cas_bridge.h`), native `320x240` RGB565 rounded-bubble & `<plot>` graphing UI (`ui.c`, `ui.h`), and `Makefile` supporting `CX2=1` and `CX2=0`

`nspire-bench/` — Small C benchmark measuring the calculator's contiguous `malloc()` RAM limit (+ checksum) and raw `INT8` `SMLABB` MatMul throughput (`nspire-bench/bench.c`)

`nspire-libtest/` — Basic Ndless/console sanity check

`trainer/` — Python training & export pipelines (`trainer/v20/` contains the `v2.0` `35.93M` architecture `model_v2.py`, WSD pretrainer `train_wsd_v2.py`, OOD-hardened STE-QAT EN/FR SFT scripts `sft_v2_en.py` / `sft_v2_fr.py`, and `Q4_0` packager `export_v20.py`; `trainer/v12/` and legacy `trainer/` scripts remain preserved)

How to Install & Run (Prebuilt Zip — `v2.1`)

- **English `v2.1` (`nspire-llm-v2.1-en.zip`, `18.05 MiB`)** and **French `v2.1` (`nspire-llm-v2.1-fr.zip`, `18.03 MiB`)** each bundle the updated `v2.1` `nspire_llm.tns` (`249,976` B), `bench.tns`, and the trained `v2.0` `model_q4.bin.tns` (`19.31 MiB`) + `tokenizer.bin.tns`.
- `nspire_llm.tns` automatically prefers `model_q4.bin.tns` (`v2.0` `37M`) and remains backwards-compatible with `v1.2` `model_q8.bin.tns` (`18.4M`).

1. Make sure Ndless is installed and active on your TI-Nspire CX / CX II CAS.
2. Download `nspire-llm-v2.1-en.zip` and/or `nspire-llm-v2.1-fr.zip` from the Releases page and unzip on your computer.
3. Choose **single-language** (root) or **dual-language** (`en/` + `fr/`) installation under `/documents/nspire-llm/` (using TI-Nspire Computer Link, nLink, or TILP):

Option A — Single language (all 4 files in root):
```text
/documents/nspire-llm/
├── nspire_llm.tns
├── bench.tns
├── model_q4.bin.tns
└── tokenizer.bin.tns
```

*(Note: delete or empty any older `en/` or `fr/` subfolders if installing in the root folder, since `nspire_llm.tns` checks `en/` and `fr/` before root.)*

Option B — Both English & French side-by-side (for `TAB` / `/lang` switching):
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

4. Open `/documents/nspire-llm/nspire_llm.tns` on your calculator (`[1] English` or `[2] Francais` when both packs are present) and ask any math, physics, chemistry, electronics, or IPv4 question!

Commands & `v2.1` UI Controls Inside the App

`= <expr>` or `/calc <expr>` — Instant `0 ms` direct C scientific math evaluation (`+ - * / ^`, trig, `sqrt`, `ln`, `pi`, `e`)

`= cas <expr>` or `cas <expr>` — Instant symbolic CAS evaluation (`solve()`, `diff()`, `integrate()`, `factor()`, `expand()`, `abs()`, `angle()`, complex numbers) displaying a cyan pill + `CAS:` drawer entry

`= plot <expr[, xmin, xmax]>` or `plot <expr>` — Render a 150×76 RGB565 curve directly inside a chat bubble (default `[-10, 10]`, asymptote-clamped)

`trig` — Open 2×3 trig drop-down palette (`sin(`, `cos(`, `tan(`, `asin(`, `acos(`, `atan(`) with D-pad / Touchpad glide + `Enter`/`Click` insertion

`π` (`KEY_NSPIRE_PI`) — Open 3×3 constants & symbols drop-down palette (`π`, `e`, `i`, `∞`, `θ`, `°`, `Ω`, `√(`, `±`)

`Ctrl+=` — Open 2×3 relations & inequalities drop-down palette (`≠`, `≤`, `≥`, `<`, `>`, `=`)

`Book/Flag/Ctrl+×` — Open 3×3 math templates & CAS drop-down palette (`()/()` with cursor inside numerator, `√(`, `²`, `³`, `ln(`, `log(`, `solve(`, `diff(`, `integrate(`)

Physical `Ctrl` combos — `Ctrl+x²` (`√(`), `Ctrl+eˣ` (`ln(`), `Ctrl+10ˣ` (`log(`), `Ctrl+÷` (`()/()` with cursor in numerator), `i` (`i`)

Touchpad slide — Glide a finger vertically on the capacitive touchpad to scroll chat smoothly pixel-by-pixel, or glide inside any open popup/menu and press center-click to confirm

`MENU` — Open the STEM quick-insert menu (`R = ? if V = , I = `, `f = ? if T =  ms`, `P = ? if V = , I = `, unit suffixes, `/demo`, language toggle, clear chat) with smart cursor placement at the first blank parameter

`VAR` — Toggle the inset derivation drawer (`C: expr = result` / `CAS: expr = result`) inside AI bubbles

`TAB` (or `/lang en`, `/lang fr`) — Switch between English and French on the fly (when both `en/` and `fr/` packs are installed) and reset KV cache state cleanly

`DOC` (or `/clear`) — Clear visual chat history and reset KV cache (`kv_pos = 0`)

`Up` / `Down` — Scroll the chat history; `Left` / `Right` — move the input cursor

`/demo` — Run a built-in example question; `/quit` — exit back to the TI-Nspire OS

Press `ESC` while generating to abort immediately (live `tok/s` telemetry, idle `RAM 19.3M`, and tier badge `EN 37M` / `FR 37M` are shown in the top status bar)

Known Limitations & Best Practices (`v2.0`)

`v2.0` (`35.93M` `Q4_0` STE-QAT) resolved the major `v1.2` OOD gaps—including casual/unformatted inputs (`5v at 500ma`), 2- and 3-step chained derivations, core physical constants/facts, and `R = 0` / `sqrt(-n)` singularities—reaching **`25/26` (EN)** and **`22/23` (FR)** on our OOD suite. Keep these remaining boundaries in mind:

- **Multi-bit radix conversions:** Under a `4,096`-token BPE vocabulary, arbitrary binary/hex digit strings (such as converting `101101` to decimal) split across chunks and can drift by `+/-1` to `3` (`46` or `42` instead of `45`). Use `= <expr>` (e.g., `= 32+8+4+1`) or the TI-Nspire OS base converter for exact radix math.
- **Not a general symbolic CAS:** Best suited for STEM explanations, standard calculus derivatives/integrals, SI conversions, and chained numerical formulas—not high-order symbolic integrals, symbolic matrix algebra, or complex analysis.
- **Built-in safety controls:** Hold or press `ESC` at any time to stop generation immediately; a **nested-`<calc>` loop guard** automatically halts degenerate `<calc>` repetition loops (`[loop stopped]`); and `= <expr>` (or `/calc <expr>`) runs instant native C arithmetic without invoking the neural network.

Building It Yourself

1. Compile the Calculator App (Linux / WSL2 with Ndless SDK)

```bash
cd nspire-llm
make clean && make CX2=1   # TI-Nspire CX II / CX II-T CAS (default release target)
make clean && make CX2=0   # Original TI-Nspire CX / CX CAS
```

2. Train & Export `v2.0` `Q4_0` Weights (Python + CUDA)

```bash
# 1. Stage 1 WSD Pretraining (3.50B tokens, lang = en or fr):
python trainer/v20/train_wsd_v2.py --lang en --data-dir data/tokenized --out-dir runs/v20_en --total-steps 53400

# 2. Stage 2 OOD-Hardened Q4_0 STE-QAT SFT:
python trainer/v20/sft_v2_en.py --base-ckpt runs/v20_en/ckpt_final.pt --out-dir runs/v20_en_sft
# (or trainer/v20/sft_v2_fr.py for French)

# 3. Export NSQ4 model_q4.bin.tns & package release zip:
python trainer/v20/export_v20.py --lang en --ckpt runs/v20_en_sft/sft_v2_en_final.pt --out-dir release/v20_en --package-zip
```

*(Earlier `v1.2` `18.42M` `Q8_0` scripts remain in `trainer/v12/`, and legacy `v1.0`/`v1.1` scripts remain in `trainer/`.)*

What's Next

[x] Test and benchmark natively on a TI-Nspire CX II-T CAS (`396 MHz`, OS 5.3.0.564 + Ndless 5.3 — `48.14 MMAC/s` raw `INT8` MatMul, `1.60 tok/s` est. 15M LLM)

[x] Optimize the inner `matmul_q8()` kernel with zero-spill pipelined ARMv5TE `SMLABB` loops and whole-model RAM preloading

[x] Ship `v1.2` English & French (`18.42M` `Q8_0` trained on 3.5B STEM tokens + Stage 2 `<calc>` SFT)

[x] Build a native `320x240` RGB565 `lcd_blit` graphical chat UI (rounded bubbles, inline `<calc>` pills, `VAR` drawer, `MENU` smart-cursor templates, `= <expr>` instant C math, nested-`<calc>` loop guard, live `tok/s` telemetry)

[x] Ship unified **`v2.0`** (`Q4_0` 4-bit quantization + zero-spill `SMLABB` `matmul_q4` + `35.93M` `Q4_0` STE-QAT EN & FR models reaching `25/26` EN / `22/23` FR OOD + native RGB565 UI)

[x] Ship **`v2.1`** runtime update (per-question `256`-token KV cache reset while preserving visual chat scrollback + native `<cas>` symbolic bridge + inline `<plot>` 150×76 graphing + 26 custom TI math/French 5×7 glyphs & pretty-printer + all 4 Scratchpad palettes `π` / `trig` / `Ctrl+=` / `Book` + capacitive touchpad sliding + `DOC` quick-clear + crisp header badge)

[ ] Benchmark live on-device `v2.1` `35.93M` `Q4_0` `tok/s` on physical TI-Nspire CX II-T CAS hardware

[ ] Explore multi-turn conversation history & longer context windows within the `22 MiB` heap budget

License

See the LICENSE file in this repository for details.
