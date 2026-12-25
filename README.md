English | [Français](README.fr.md)

nAI — Offline STEM AI for TI-Nspire Calculators

Transparency Note: About 99% of the C engine and Python training code in this repo was written with Gemini and Antigravity—my role was directing the architecture, setting up the hardware/Linux build environment, flashing builds, and doing all the real-world testing and debugging on the physical calculator.

nAI is a completely offline AI assistant that runs directly on TI-Nspire CX / CX II CAS calculators using Ndless.

There is no Wi-Fi, no ESP32 serial bridge, and no cloud connection involved. Everything runs locally on the calculator's 32-bit ARM926EJ-S processor (no hardware floating-point unit, 64 MB of RAM).

How It Works

In `v2.1`, a **35.93M-parameter** Llama-style language model (`dim=512`, `hidden_dim=1408`, `12` layers, `8` attention heads, `2` KV heads with 4:1 GQA, `V=4096` Byte-Level BPE tokenizer, `seq=256`, tied embeddings) is quantized to **`Q4_0` 4-bit (`NSQ4`, `19.31 MiB`)** using **Straight-Through Estimator Quantization-Aware SFT (STE-QAT)** so nearly 2x the model capacity of `v1.2` (`18.42M` `Q8_0`) fits comfortably inside the calculator's RAM.

Each language model goes through **3.50B tokens of Warmup-Stable-Decay (WSD) STEM pretraining** (OpenStax, AutoMathText, and university STEM notes for English; 7.15B-token ASCII-normalized Wikipedia STEM, HAL, and doctoral theses corpus for French) followed by **`v2.1` Stage 2 `Q4_0` STE-QAT SFT** (**`280,000` STEM pairs + `20%` Stage-1 textbook replay**, `<= 220` tokens/pair) for autonomous **neuro-symbolic `<cas>` & `<plot>` tool calling**, `$g = 9.81\text{ m/s}^2$` mechanics, casual shorthand tolerance, SI unit conversions, and `<calc>...</calc>` evaluation inside a native **320x240 RGB565 rounded-bubble UI**:

1. Pick the Formula & Tool Tag: You ask a STEM question—whether exact numeric (`R = ? if V = 9 V, I = 30 mA`, `free fall distance in 3s (g = 9.81)`), symbolic CAS (`derivative of x^3 + 2x`, `integral of x^2 from 0 to 3`, `polar form of 2+2i`), or graphing (`plot sin(x)/x`). The model automatically selects `<calc>...</calc>`, `<cas>...</cas>`, or `<plot>...</plot>`.
2. Evaluate & Render Natively: When the C runtime sees `<calc>` or `<cas>`, it pauses token generation, solves the arithmetic or symbolic CAS operation directly on the calculator's CPU, and renders an interactive inline pill (`[ 300 > ]` in orange or `[ 3*x^2 + 2 > ]` in cyan) inside the chat bubble—press `VAR` at any time to toggle the inset derivation drawer (`C:` / `CAS:`). `<plot>expr</plot>` renders an inline 150x76 RGB565 graph directly inside the bubble.
3. Keep Talking: The exact tool result is fed back cleanly through the model's KV cache so it finishes multi-step answers cleanly (e.g., emitting both `abs(2+2i)` and `angle(2+2i)` for polar conversion).

## `v2.2` Pure-C Runtime Upgrade, Quantization, Speed & Hardware Benchmarks

All `.tns` binaries run **natively out-of-the-box** under Ndless—`v2.2` is a pure-C runtime & CAS/UI upgrade targeting **TI-Nspire CX II / CX II-T CAS** (`CX2=1`) and source-compatible with original **TI-Nspire CX / CX CAS** (`CX2=0`), running seamlessly on top of our existing `v2.1` `35.93M` `Q4_0` EN & FR model weights (`model_q4.bin.tns`).

| Calculator Model | CPU Clock | Max Contiguous `malloc()` | Raw `INT8` MatMul (`512x512`) | Est. 15M LLM / Measured Speed |
| --- | --- | --- | --- | --- |
| **TI-Nspire CX CAS** *(Nover 3 overclocked)* | ~220–240 MHz *(stock 132 MHz)* | ~24 MB | **20.59 MMAC/s** *(baseline)* | **~0.93–1.66 tok/s** *(`v1.0`)* |
| **TI-Nspire CX II-T CAS** *(OS 5.3.0.564 + Ndless 5.3)* | 396 MHz *(stock)* | **22 MB** (`23,068,672` B, `errs=0`, checksum `0x338578C4`) | **48.14 MMAC/s** *(262,144,000 MACs in 5,445 ms, 178,433 ticks @ 32,768 Hz, `CX2=1` `SMLABB` — up from 35.54 MMAC/s / 7,375 ms)* | **1.60 tok/s** *(est. 15M-param @ ~30M MACs/tok; `v1.0` baseline 1.10 tok/s)* |

> **What's New in `v2.2` (`nspire-llm/cas_bridge.c`, `ui.c`, `main.c`, `Makefile` — `261,336` B `nspire_llm.tns`):**
> - **Full Symbolic Integration + Native TI-OS CAS Hook (`cas_bridge.c`):**
>   - **TI-OS CAS Priority Hook (`string(<expr>)`):** When hosted in an OS Lua context (`nl_lua_getstate() != NULL`), routes `<cas>...</cas>` through `math.evalStr("string(" + expr + ")")` first for exact OS radicals/identities (`sqrt(2)/2`), with automatic clean fallback to the embedded C CAS engine on standalone `.tns` launches or non-CAS calculators.
>   - **Upgraded Embedded C Symbolic Integrator (`cas_integrate`):** Adds LIATE tabular/recursive **integration by parts** (`x^n*sin(ax+b)`, `x^n*cos(ax+b)`, `x^n*exp(ax+b)`, `x^n*ln(x)` — e.g. `integrate(x*sin(x), x) -> -x*cos(x) + sin(x)` and `integrate(x*exp(2*x), x) -> (2*x - 1)*exp(2*x)/4`), `1/(x^2 + a^2) -> atan(x/a)/a`, `sqrt(ax+b)`, linear substitution `f(a*x+b)`, and exact definite integrals `$F(b) - F(a)$` with Simpson fallback.
> - **Interactive Full-Screen `<plot>` Viewer (`320x240` Trace, Root Finder & Zoom):** Press `Enter` or click when an inline `<plot>` bubble is visible to open full-screen graphing with live vertical trace crosshair (`Left`/`Right` or horizontal touchpad slide) + `[ZERO x=...]` root detection in the top HUD, `2x` / `0.5x` zoom around cursor (`+`/`Up` and `-`/`Down`), `TAB` gridlines/bounds toggle, and `ESC` return.
> - **Export Session Notes & CAS Proofs (`Ctrl+S`):** Press `Ctrl+S` (or select `Export Chat (.tns)` in `MENU`) to write every user question, AI answer, `<calc>`/`<cas>` derivation, and `<plot>` domain into the app's launch folder (derived dynamically from `argv[0]`, falling back to `/documents/`) as both a valid uncompressed PKZIP TI-Nspire Notes document (`nAI_notes.tns` with `Document.xml` + `Problem1.xml`) and `nAI_notes.txt.tns`, verifying `fwrite`/`fflush`/`fclose` before showing the confirmation toast.
> - **Sliding 2-Turn KV Context Window & Plot Follow-Ups:** Retains up to `64` anchor tokens from the immediately preceding turn (`user` + `result`) at the start of the `256`-token KV window while reserving `>= 192` fresh tokens for follow-up questions (`"what if current doubles?"`, `"plot its derivative"`, `"plot it"`), tracks `g_last_math_expr` to resolve derivative/integral plot references automatically (falling through to the LLM if non-plottable), and wipes chat + KV + anchor completely on `DOC`.
> - **Architecture, Quantization & `SMLABB` Engine (`v2.1` weights + `v2.2` C runtime):** `35.93M` Llama (`dim=512`, `hidden_dim=1408`, `12` layers, `8` heads, `2` KV heads, `V=4096`, `seq=256`), `NSQ4` `Q4_0` (`20,252,716` B / `19.31 MiB`, `~20.44 MiB` total RAM `< 22 MiB`), `144` `smlabb`/`smlabt` + `37` `smlal` zero-spill inner loop instructions, `forward_batch2` weight reuse, `32`-byte L1 alignment, static `16 KB` STEM speculative decoder, and all `v2.1` native RGB565 palettes/touchpad controls.
> - Earlier CX CAS numbers (`20.59 MMAC/s`, `~0.93–1.66 tok/s`) were measured with **Nover 3 overclocking active (~220–240 MHz)** rather than stock 132 MHz.

## `v2.2` Automated Host Tests & Parity Scorecard

All checks compiled cleanly (`-Wall -Wextra`) and passed against exported `v2.1` `NSQ4` EN and FR checkpoints (`test_v22_host.c`):

- **Symbolic Integration Tests:** `integrate(x*sin(x), x) -> -x*cos(x) + sin(x)`, `integrate(x*exp(2*x), x) -> (2*x - 1)*exp(2*x)/4`, `integrate(x*cos(x), x) -> x*sin(x) + cos(x)`, `integrate(1/(x^2 + 4), x) -> atan(x/2)/2`, `integrate(sin(3*x + 1), x) -> -cos(3*x + 1)/3`, `integrate(sqrt(x), x) -> 2*x^(3/2)/3`, `integrate(x*ln(x), x) -> x^2*(2*ln(x) - 1)/4`, `integrate(x*sin(x), x, 0, pi) -> 3.14159`.
- **Full-Screen `<plot>` Viewer & `Ctrl+S` Export:** Verified 320x240 trace `(x, y)` coordinates, bisection root finder (`x^2 - 4` zero at `x = 2`), 2x/0.5x zoom bounds around cursor, `UI_ACT_EXPORT` hotkey, `argv[0]` directory resolution, valid PKZIP/CRC32 `nAI_notes.tns` (`Document.xml` + `Problem1.xml`, `unzip -t` OK) + `nAI_notes.txt.tns`, and `"integral of x*sin(x)"` → `"plot its derivative"` (`x*sin(x)`).
- **Sliding 2-Turn KV Anchor + Full EN/FR `NSQ4` Parity:** Verified `anchor=38` (EN) / `anchor=33` (FR) `<= 64` tokens, `>= 192` fresh follow-up tokens, clean `DOC` wipe, `[ALIGN OK]` 32-byte alignment, and 100% bit-for-bit greedy parity with `forward()`.

Examples on the Calculator (`v2.2`)

In the native `320x240` UI, `<calc>expr</calc>` blocks render as inline orange pills (`[ result > ]`), `<cas>expr</cas>` renders as cyan pills (`[ result > ]`), `<plot>expr</plot>` draws an inline graph, and pressing `VAR` toggles the inset derivation drawer (`C:` / `CAS:`):

```text
[EN 37M]> polar form of 2+2i
Polar form of 2+2i: magnitude r = [ 2.82843 (sqrt(8)) > ], angle theta = [ 45 deg (0.785398 rad) > ].
  └─ VAR drawer: CAS: abs(2+2i) = 2.82843 (sqrt(8)) | CAS: angle(2+2i) = 45 deg (0.785398 rad)

[EN 37M]> derivative of x^3 + 2x
Using CAS: [ 3*x^2 + 2 > ].
  └─ VAR drawer: CAS: diff(x^3 + 2*x, x) = 3*x^2 + 2

[EN 37M]> plot sin(x)/x
Here is the graph of f(x) = sin(x)/x:
  └─ Renders inline 150x76 RGB565 curve with 4x4 grid, axes & domain [-10, 10]

[EN 37M]> free fall distance in 3s (g = 9.81)
In free fall from rest (g = 9.81 m/s^2), distance d = 0.5 * g * t^2 = [ 44.145 > ] m.
  └─ VAR drawer: C: 0.5 * 9.81 * 3^2 = 44.145

[EN 37M]> R = ? if V = 9 V, I = 30 mA
Convert 30 mA = 30 / 1000 A. By Ohm's law, R = V / I = [ 300 > ] ohm.
  └─ VAR drawer: C: 9 / (30 / 1000) = 300

[EN 37M]> = 9 / (30 / 1000)
Direct calculation (0 ms): [ 300 > ]
  └─ VAR drawer: C: 9 / (30 / 1000) = 300
```

What's in This Repo

`nspire-llm/` — Pure-C `Q4_0` (`NSQ4`) + `Q8_0` (`NSQ8`) inference engine (`main.c`), hybrid TI-OS + embedded symbolic `<cas>` & LIATE integrator (`cas_bridge.c`, `cas_bridge.h`), native `320x240` RGB565 rounded-bubble & full-screen `<plot>` graphing UI (`ui.c`, `ui.h`), automated host unit tests (`test_v22_host.c`), and `Makefile` supporting `CX2=1` and `CX2=0`

`nspire-bench/` — Small C benchmark measuring the calculator's contiguous `malloc()` RAM limit (+ checksum) and raw `INT8` `SMLABB` MatMul throughput (`nspire-bench/bench.c`)

`nspire-libtest/` — Basic Ndless/console sanity check

`trainer/` — Python training & export pipelines (`trainer/v20/` contains the `v2.0` `35.93M` architecture `model_v2.py`, WSD pretrainer `train_wsd_v2.py`, OOD-hardened STE-QAT EN/FR SFT scripts `sft_v2_en.py` / `sft_v2_fr.py`, and `Q4_0` packager `export_v20.py`; `trainer/v12/` and legacy `trainer/` scripts remain preserved)

How to Install & Run (Prebuilt Zip — `v2.2`)

- **English `v2.2` (`nspire-llm-v2.2-en.zip`, `18.06 MiB` / `18,941,370` B)**, **French `v2.2` (`nspire-llm-v2.2-fr.zip`, `18.04 MiB` / `18,919,364` B)**, and **Dual-Language EN+FR `v2.2` (`nspire-llm-v2.2-en-fr.zip`, `35.93 MiB` / `37,680,138` B, pre-packed in `nspire-llm/`)** each bundle the upgraded `v2.2` `nspire_llm.tns` (`261,336` B), `bench.tns` (`88,124` B), and our `v2.1` `280K` `Q4_0` STE-QAT `model_q4.bin.tns` (`20,252,716` B / `19.31 MiB`) + `tokenizer.bin.tns`.
- Upgrading from `v2.1`? Just overwrite `/documents/nspire-llm/nspire_llm.tns` with **`nspire_llm_v2.2.tns`** (your existing `model_q4.bin.tns` and `tokenizer.bin.tns` files work unchanged).

1. Make sure Ndless is installed and active on your TI-Nspire CX / CX II CAS.
2. Download **`nspire-llm-v2.2-en-fr.zip`** (both languages in `nspire-llm/`), or **`nspire-llm-v2.2-en.zip`** / **`nspire-llm-v2.2-fr.zip`** from the Releases page and unzip on your computer.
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

4. Open `/documents/nspire-llm/nspire_llm.tns` on your calculator (`[1] English` or `[2] Francais` when both packs are present) and ask any math, physics, chemistry, electronics, CAS, plotting, or IPv4 question!

Commands & `v2.2` UI Controls Inside the App

`= <expr>` or `/calc <expr>` — Instant `0 ms` direct C scientific math evaluation (`+ - * / ^`, trig, `sqrt`, `ln`, `pi`, `e`)

`= cas <expr>` or `cas <expr>` — Instant symbolic CAS evaluation (`solve()`, `diff()`, `integrate()`, LIATE by-parts integrals, `factor()`, `expand()`, `abs()`, `angle()`, complex numbers) displaying a cyan pill + `CAS:` drawer entry

`= plot <expr[, xmin, xmax]>` or `plot <expr>` — Render a 150×76 RGB565 curve directly inside a chat bubble (default `[-10, 10]`, asymptote-clamped)

`Enter` / Touchpad click (with empty input & visible plot) — Open interactive **full-screen `320x240` `<plot>` viewer** (`Left`/`Right` or horizontal touchpad slide = trace cursor + `[ZERO x=...]` root HUD, `+`/`-` or `Up`/`Down` = `2x`/`0.5x` zoom, `TAB` = toggle gridlines/bounds, `ESC` = back to chat)

`Ctrl+S` (or `/export`) — Export full conversation, `<calc>`/`<cas>` proofs, and `<plot>` ranges into the app launch folder (from `argv[0]`, fallback `/documents/`) as both `nAI_notes.tns` (valid PKZIP/XML Notes document) and `nAI_notes.txt.tns` with confirmation toast

`trig` — Open 2×3 trig drop-down palette (`sin(`, `cos(`, `tan(`, `asin(`, `acos(`, `atan(`) with D-pad / Touchpad glide + `Enter`/`Click` insertion

`π` (`KEY_NSPIRE_PI`) — Open 3×3 constants & symbols drop-down palette (`π`, `e`, `i`, `∞`, `θ`, `°`, `Ω`, `√(`, `±`)

`Ctrl+=` — Open 2×3 relations & inequalities drop-down palette (`≠`, `≤`, `≥`, `<`, `>`, `=`)

`Book/Flag/Ctrl+×` — Open 3×3 math templates & CAS drop-down palette (`()/()` with cursor inside numerator, `√(`, `²`, `³`, `ln(`, `log(`, `solve(`, `diff(`, `integrate(`)

Physical `Ctrl` combos — `Ctrl+x²` (`√(`), `Ctrl+eˣ` (`ln(`), `Ctrl+10ˣ` (`log(`), `Ctrl+÷` (`()/()` with cursor in numerator), `i` (`i`)

Touchpad slide — Glide a finger vertically on the capacitive touchpad to scroll chat smoothly pixel-by-pixel, or glide inside any open popup/menu and press center-click to confirm

`MENU` — Open the STEM quick-insert menu (`R = ? if V = , I = `, `f = ? if T =  ms`, `P = ? if V = , I = `, unit suffixes, `/demo`, language toggle, clear chat) with smart cursor placement at the first blank parameter

`VAR` — Toggle the inset derivation drawer (`C: expr = result` / `CAS: expr = result`) inside AI bubbles

`TAB` (or `/lang en`, `/lang fr`) — Switch between English and French on the fly (when both `en/` and `fr/` packs are installed) and reset KV cache state cleanly

`DOC` (or `/clear`) — Clear visual chat history, sliding turn anchor, and KV cache (`kv_pos = 0`)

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

2. Train & Export `v2.1` `Q4_0` Weights (Python + CUDA)

```bash
# 1. Stage 1 WSD Pretraining (3.50B tokens, lang = en or fr):
python trainer/v20/train_wsd_v2.py --lang en --data-dir data/tokenized --out-dir runs/v20_en --total-steps 53400

# 2. Stage 2 OOD-Hardened v2.1 Q4_0 STE-QAT SFT (280,000 pairs + 20% replay, autonomous <cas>/<plot>/<calc>):
python trainer/v20/sft_v2_en.py --init-ckpt runs/v20_en/ckpt_final.pt --out-ckpt runs/v21_en_sft/sft_v21_en_final.pt
# (or trainer/v20/sft_v2_fr.py for French)

# 3. Export NSQ4 model_q4.bin.tns & package release zip:
python trainer/v20/export_v20.py --lang en --ckpt runs/v21_en_sft/sft_v21_en_final.pt --out-dir release/v21_en --package-zip release/nspire-llm-v2.1-en.zip
```

*(Earlier `v1.2` `18.42M` `Q8_0` scripts remain in `trainer/v12/`, and legacy `v1.0`/`v1.1` scripts remain in `trainer/`.)*

What's Next

[x] Test and benchmark natively on a TI-Nspire CX II-T CAS (`396 MHz`, OS 5.3.0.564 + Ndless 5.3 — `48.14 MMAC/s` raw `INT8` MatMul, `1.60 tok/s` est. 15M LLM)

[x] Optimize the inner `matmul_q8()` kernel with zero-spill pipelined ARMv5TE `SMLABB` loops and whole-model RAM preloading

[x] Ship `v1.2` English & French (`18.42M` `Q8_0` trained on 3.5B STEM tokens + Stage 2 `<calc>` SFT)

[x] Build a native `320x240` RGB565 `lcd_blit` graphical chat UI (rounded bubbles, inline `<calc>` pills, `VAR` drawer, `MENU` smart-cursor templates, `= <expr>` instant C math, nested-`<calc>` loop guard, live `tok/s` telemetry)

[x] Ship unified **`v2.0`** (`Q4_0` 4-bit quantization + zero-spill `SMLABB` `matmul_q4` + `35.93M` `Q4_0` STE-QAT EN & FR models reaching `25/26` EN / `22/23` FR OOD + native RGB565 UI)

[x] Ship **`v2.1`** (per-question `256`-token KV cache reset + native `<cas>` symbolic bridge + inline `<plot>` 150×76 graphing + 26 custom TI math/French 5×7 glyphs & all 4 Scratchpad palettes + capacitive touchpad sliding + autonomous `<cas>` & `<plot>` neuro-symbolic tool-calling via `280K`-pair `Q4_0` STE-QAT EN/FR models + ARM926EJ-S pre-widened 16-bit `SMLABB`/`SMLABT` 0-spill kernels, `forward_batch2` weight reuse, 32-byte L1 alignment, `-O3`/`-Os` flags, and static `16 KB` STEM speculative decoding)

[x] Ship **`v2.2`** pure-C runtime upgrade (full LIATE by-parts/arctan/definite symbolic integrator + TI-OS `string()` CAS hook + interactive full-screen 320×240 `<plot>` trace/root/zoom viewer + `Ctrl+S` `.txt.tns` session export + 64-token sliding 2-turn KV context window, verified cleanly with `test_v22_host.c` against existing `v2.1` `NSQ4` EN & FR weights)

[ ] Benchmark live on-device `v2.2` `35.93M` `Q4_0` `tok/s` on physical TI-Nspire CX II-T CAS hardware

[ ] Explore multi-turn conversation history & longer context windows within the `22 MiB` heap budget

License

See the LICENSE file in this repository for details.
