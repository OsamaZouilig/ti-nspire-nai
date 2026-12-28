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

## `v2.3` Unslopped Graphite + Instrument Teal Notebook UI, TI-OS CAS Bridge & Pure-C Engine

All `.tns` binaries run **natively out-of-the-box** under Ndless—`v2.3` combines a complete **320×240 RGB565 graphical overhaul** adapted from **`heydamir/unslop`** (CC BY 4.0, Damir Sokolovsky / `@heydamir`) with a native **TI-OS Lua CAS bridge** (`nAI_CAS.tns` + dual-mode `nspire_llm.luax.tns`), explicit **`@Out[k]` click-to-follow-up** reply pinning, and pure-C ARM926EJ-S inference optimizations. Verified on physical **TI-Nspire CX II-T CAS** (OS 5.3.0.564 + Ndless 5.3, `CX2=1`) and source-compatible with **TI-Nspire CX / CX CAS** (`CX2=0`) using your existing `v2.1` `35.93M` `Q4_0` EN & FR model weights (`model_q4.bin.tns`).

| Calculator Model | CPU Clock | Max Contiguous `malloc()` | Raw `INT8` MatMul (`512x512`) | Measured `35.93M` `Q4_0` (`v2.3`) / Est. Speed |
| --- | --- | --- | --- | --- |
| **TI-Nspire CX CAS** *(Nover 3 overclocked)* | ~220–240 MHz *(stock 132 MHz)* | ~24 MB | **20.59 MMAC/s** *(baseline)* | **~0.93–1.66 tok/s** *(`v1.0`)* |
| **TI-Nspire CX II-T CAS** *(OS 5.3.0.564 + Ndless 5.3)* | 396 MHz *(stock)* | **22 MB** (`23,068,672` B, `errs=0`, checksum `0x338578C4`) | **48.14 MMAC/s** *(262,144,000 MACs in 5,445 ms, 178,433 ticks @ 32,768 Hz, `CX2=1` `SMLABB`)* | **1.21 tok/s** decode (`32t`, `26,375 ms`, `spec=5`), **1.52–1.53 tok/s** prefill (`21t`, `13,728–13,854 ms`) |

> **What's New in `v2.3` (`ui.h`, `ui.c`, `cas_bridge.c`, `nAI_CAS.lua`, `main.c`, `Makefile` — `nspire_llm.tns` / `nspire_llm.luax.tns` `318,620` B, `nAI_CAS.tns` `1,877` B, ELF `576,900` B: `text=293,660`, `data=16,484`, `bss=266,756`):**
> - **Unslopped Graphite + Instrument Teal Theme (`unslop` by `@heydamir`, CC BY 4.0):** Replaces the old dark-slate/multi-hue bubble chrome with a strict neutral **Graphite ramp** (`#0F0F10` chrome `0x0862`, `#141415` bg `0x10A2`, `#19191B` card `0x18C3`, `#232325` raised `0x2104`, `#272729` hairline `0x2125`) and **one Instrument Teal accent** (`0x2EB7` / soft bg `0x1124`) on a strict **4px grid** (`24px` top bar, `24px` input bar).
> - **Persistent Top Tab Bar (`Chat | Plot | Notes | Tools`):** Switch across all 4 workspaces from anywhere using **`Ctrl+Left`/`Ctrl+Right`** or **`Ctrl+1`..`Ctrl+4`** (with crisp 9×8 pixel-art line icons, quiet right-aligned mono telemetry `EN 37M EXPORTED` / `0.83 t/s`, and release guards so zero digits leak into input).
> - **Borderless Notebook Flow + Proportional Sans Typography (`ui.c`):** Replaces staggered rounded bubbles with full-width Jupyter/Scratchpad cells (`In[n]` / `Out[n]` mono margin markers, 2px left rail, hairline turn separators), **proportional sans bitmap text** with bold-weight user prompts (computed directly from existing `FONT5X7`/`FONT_EXT` ink bounds — zero extra font tables), and monospace strictly reserved for math, `<calc>`/`<cas>` pills, `VAR` drawers, and **keycap hints** (`VAR`, `DOC`, `D`, `ESC`).
> - **Native TI-OS CAS Bridge (`nAI_CAS.tns` + dual-mode `nspire_llm.luax.tns`):** Optional Ndless `luaext` ScriptApp launcher (`platform.apilevel = '2.4'`) routing `<cas>` queries directly to the calculator's real TI-Nspire OS CAS engine (`math.evalStr` + `cas_translate_to_ti_syntax()` for `∫`/`𝑑`/`π`/`∞`), while keeping **100% of LLM inference, tokenization, and RGB565 rendering in pure ARM C** with zero speed penalty (`1.21 tok/s` decode, `1.53 tok/s` prefill). `nspire_llm.luax.tns` can also be launched directly standalone.
> - **Explicit Click-to-Follow-Up (`@Out[k]`):** Every prompt starts with a clean `256`-token context by default (no silent cross-turn bleed). Use `Up`/`Down` to focus a past answer (`CLICK:REPLY`) and press `Click` (or touchpad center tap) to pin it as a single-turn follow-up (`@Out[k]`, `Esc` to cancel, auto-clears after 1 follow-up).
> - **Pure-C ARM926EJ-S Inference Optimizations & Safety Guards:** Branchless single-range `fp16_to_q24()` fast path, precomputed **`4 KB` `sigmoid` + `2 KB` `exp(-x)` L1 LUTs**, 4×-unrolled integer `Q·K` attention dot products, dynamic prompt/reply N-gram speculative drafting (**`spec_hits` `76` → `127`, +67%** on 12-prompt EN/FR suite with 12/12 bit-for-bit greedy parity), **`220` `smlabb`/`smlabt` + `47` `smlal`** instructions, `[calc limit]` & repeat-token loop guards (`[loop stopped]`), and `[incomplete tag]` recovery.
> - **Embedded C CAS Upgrades, Plot, Notes & Tools Tabs:** Added trig-ratio/sec/csc/power integrals (`sin(x)^2/cos(x)`, `1/cos(x)`, `sin(x)^2`, etc.), fixed float64 `limit()` cancellation (`limit((1-cos(x))/x^2, x, 0) = 0.5`), and auto-repair for mismatched LLM parentheses in `<cas>` calls. **Plot** adds numeric axis ticks, a 2px teal primary curve, quiet dashed neutral `f'(x)` / 2nd curve (`D`), and keycap footer; **Notes** renders saved notes (`nAI_notes.txt.tns`); **Tools** lists 8 aligned launcher rows (`=`, `cas`, `dec`, `/bench`, `^S`, `/load`, `TAB`, `DOC`).

## `v2.3` Hardware & Automated Host Verification Scorecard

**Live Physical TI-Nspire CX II-T CAS `/bench` (`35.93M` `Q4_0` `19.3M`):**
- **Standalone (`nspire_llm.tns`, `RAM preload`):** `prefill=13854ms (21t, 1.52 tok/s)`, `decode=26375ms (32t, 1.21 tok/s)`, `matmul 80% / attn 10% / misc 10%`, `spec=5`, `free>=4096KB`.
- **Lua CAS Bridge (`nAI_CAS.tns` + `nspire_llm.luax.tns`, `RAM per-tensor`):** `prefill=13728ms (21t, 1.53 tok/s)`, `decode=26381ms (32t, 1.21 tok/s)`, `spec=5`, `free>=4096KB`.
- **Hardware Smoke Checks:** `cas limit((1-cos(x))/x^2,x,0)` → `[ 0.5 > ]`, `cas integrate(sin(x^2/cos(x)),x)` → cleanly rejected as non-elementary, `TAB` live EN↔FR switch + `derivee de sin(x^2/cos(x))` exact auto-repaired derivative, and `integral of x*sin(x)` → `plot its derivative` → crisp teal `y = x*sin(x)` curve with `CLICK:REPLY`.

**Automated Host Tests (`-Wall -Wextra -Werror`, `test_v23_host.c` + `host_test_ui_v21.c`):**
- **Notebook UI, Tabs & Proportional Rendering:** `'iiiiii'` (`x=72`) < `'mmmmmm'` (`x=84`), splash, all 4 tabs (`Chat`, `Plot`, `Notes`, `Tools`), `Ctrl+Left`/`Ctrl+Right` & `Ctrl+1..4` with zero digit leak, Tools launcher (`cas ` + `UI_ACT_BENCH`), `@Out[k]` single-turn pin, and `host_test_ui_v21` (`pix0=14296, max_scroll=428, menu_sel=3`).
- **CAS, Base Conversions, Export & Model Parity:** `22/22` core CAS + `10/10` trig derivative checks, TI-CAS syntax translation, `7/7` base conversions, relocatable `g_app_dir`, `D` derivative overlay + `±25%` pan, PKZIP `nAI_notes.tns` + `nAI_notes.txt.tns` + CRC32 `nAI_session.bin.tns`, `[ALIGN OK]` 32-byte alignment, and **12/12 bit-for-bit EN & FR `NSQ4` greedy parity**.

Examples on the Calculator (`v2.3`)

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

`nspire-llm/` — Pure-C `Q4_0` (`NSQ4`) + `Q8_0` (`NSQ8`) inference engine (`main.c`), hybrid TI-OS + embedded symbolic `<cas>` & LIATE/trig integrator (`cas_bridge.c`, `cas_bridge.h`), optional Ndless `luaext` ScriptApp launcher (`nAI_CAS.lua`), native `320x240` RGB565 Graphite Notebook & full-screen `<plot>` UI (`ui.c`, `ui.h`), automated host unit tests (`test_v23_host.c`), and `Makefile` supporting `CX2=1` and `CX2=0`

`nspire-bench/` — Small C benchmark measuring the calculator's contiguous `malloc()` RAM limit (+ checksum) and raw `INT8` `SMLABB` MatMul throughput (`nspire-bench/bench.c`)

`nspire-libtest/` — Basic Ndless/console sanity check

`trainer/` — Python training & export pipelines (`trainer/v20/` contains the `v2.0` `35.93M` architecture `model_v2.py`, WSD pretrainer `train_wsd_v2.py`, OOD-hardened STE-QAT EN/FR SFT scripts `sft_v2_en.py` / `sft_v2_fr.py`, and `Q4_0` packager `export_v20.py`; `trainer/v12/` and legacy `trainer/` scripts remain preserved)

How to Install & Run (Prebuilt Zip — `v2.3`)

- **English `v2.3` (`nspire-llm-v2.3-en.zip`, `18.26 MiB` / `19,143,236` B)**, **French `v2.3` (`nspire-llm-v2.3-fr.zip`, `18.24 MiB` / `19,121,230` B)**, and **Dual-Language EN+FR `v2.3` (`nspire-llm-v2.3-en-fr.zip`, `36.13 MiB` / `37,882,048` B, pre-packed in `nspire-llm/` for single-folder drag-and-drop / TI-Planet)** each bundle `nspire_llm.tns` (`318,620` B), dual-mode `nspire_llm.luax.tns` (`318,620` B), `nAI_CAS.tns` (`1,877` B), `bench.tns` (`88,124` B), and our `v2.1` `280K` `Q4_0` STE-QAT `model_q4.bin.tns` (`20,252,716` B / `19.31 MiB`) + `tokenizer.bin.tns`.
- Upgrading from `v2.1`/`v2.2`? Replace the `.tns` executables with `nspire_llm.tns`, `nspire_llm.luax.tns`, and `nAI_CAS.tns` (your existing `model_q4.bin.tns` and `tokenizer.bin.tns` files work unchanged—zero retraining required).
- **Launching:** Open **`nAI_CAS.tns`** for full native TI-Nspire OS CAS integration (requires `nspire_llm.luax.tns` in the same folder; `nspire_llm.luax.tns` can also run directly standalone without needing a duplicate `nspire_llm.tns`), or launch **`nspire_llm.tns`** directly.

1. Make sure Ndless is installed and active on your TI-Nspire CX / CX II CAS.
2. Download **`nspire-llm-v2.3-en-fr.zip`** (both languages in `nspire-llm/`), or **`nspire-llm-v2.3-en.zip`** / **`nspire-llm-v2.3-fr.zip`** from the Releases page and unzip on your computer.
3. Choose **single-language** (root) or **dual-language** (`en/` + `fr/`) installation under `/documents/nspire-llm/` (using TI-Nspire Computer Link, nLink, or TILP):

Option A — Single language (all files in root):
```text
/documents/nspire-llm/
├── nAI_CAS.tns          # optional Lua CAS launcher (uses nspire_llm.luax.tns)
├── nspire_llm.luax.tns  # dual-mode binary (runs via nAI_CAS.tns or standalone)
├── nspire_llm.tns
├── bench.tns
├── model_q4.bin.tns
└── tokenizer.bin.tns
```

*(Note: delete or empty any older `en/` or `fr/` subfolders if installing in the root folder, since `nspire_llm.tns` checks `en/` and `fr/` before root. You can also omit `nspire_llm.tns` and run `nspire_llm.luax.tns` directly to avoid storing two copies of the binary.)*

Option B — Both English & French side-by-side (for `TAB` / `/lang` switching):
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

4. Open `/documents/nspire-llm/nAI_CAS.tns` (for native TI-OS CAS) or `nspire_llm.tns` on your calculator (`[1] English` or `[2] Francais` when both packs are present) and ask any math, physics, chemistry, electronics, CAS, plotting, or IPv4 question!

Commands & `v2.3` UI Controls Inside the App

`Ctrl+Left` / `Ctrl+Right` or `Ctrl+1..4` — Switch across persistent top tabs (`Chat | Plot | Notes | Tools`) from anywhere

`Up` / `Down` + `Click` (Chat tab) — Scroll and focus past AI answers (`CLICK:REPLY`); press `Click` / touchpad center tap to pin one answer as a single-turn follow-up (`@Out[k]`, `Esc` cancels, auto-clears after 1 turn)

`= <expr>` or `/calc <expr>` — Instant `0 ms` direct C scientific math evaluation (`+ - * / ^`, trig, `sqrt`, `ln`, `pi`, `e`)

`bin` / `hex` / `dec` / `oct` — Instant `0 ms` exact base conversions (e.g., `bin 45`, `dec 0b101101`, `hex 255`)

`/bench` — Run the live on-device SP804 hardware profiler (prefill/decode `tok/s`, `spec` hits, `matmul`/`attn`/`misc` %, free heap)

`/load` — Reload the saved CRC32 binary session (`nAI_session.bin.tns`)

`= cas <expr>` or `cas <expr>` — Instant symbolic CAS evaluation (routes through native TI-OS `math.evalStr` when launched via `nAI_CAS.tns`, with embedded C CAS fallback for `solve()`, `diff()`, `integrate()`, LIATE & trig-ratio integrals, `limit()`, `factor()`, `expand()`, `abs()`, `angle()`, complex numbers)

`= plot <expr[, xmin, xmax]>` or `plot <expr>` — Render a teal curve with numeric axis ticks (default `[-10, 10]`, asymptote-clamped); press **`D`** in `Plot` to toggle the dashed `f'(x)` derivative overlay

`Enter` / Touchpad click (with empty input & visible plot) — Open interactive **full-screen `320x240` `<plot>` viewer** (`Left`/`Right` or horizontal touchpad slide = trace cursor + `[ZERO x=...]` root HUD, `+`/`-` or `Up`/`Down` = `2x`/`0.5x` zoom, `D` = `f'(x)` overlay, `TAB` = toggle gridlines/bounds, `ESC` = back to chat)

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

Known Limitations & Best Practices (`v2.3`)

`v2.0`/`v2.1` (`35.93M` `Q4_0` STE-QAT) resolved the major `v1.2` OOD gaps—including casual/unformatted inputs (`5v at 500ma`), 2- and 3-step chained derivations, core physical constants/facts, and `R = 0` / `sqrt(-n)` singularities—reaching **`25/26` (EN)** and **`22/23` (FR)** on our OOD suite. Keep these remaining boundaries in mind (verified during our `v2.3` unseen stress test):

- **Multi-bit radix conversions:** Under a `4,096`-token BPE vocabulary, the neural model alone can drift by `+/-1` to `3` on binary/hex digit strings. In `v2.3`, use the instant **`0 ms` `bin`/`hex`/`dec`/`oct` fast-path** (e.g., `dec 0b101101` → `45`) or `= <expr>` for exact radix math.
- **Non-elementary integrals & complex word problems:** Expressions such as `integrate(sin(x^2/cos(x)), x)` have no elementary closed-form antiderivative (TI-OS CAS and embedded C CAS both reject them cleanly; definite numerical evaluation works). On deeply nested composite calculus or multi-constraint unseen word problems, the `35.93M` model can still miss parentheses or drift—launching **`nAI_CAS.tns`** and using direct `cas ...` / `= ...` commands gives instant exact results.
- **Built-in safety controls:** Press `ESC` at any time to stop generation immediately; `[calc limit]` and **repeat-token loop guards** halt degenerate loops automatically (`[loop stopped]`); unclosed tool tags resolve or flag `[incomplete tag]`; and `= <expr>` / `cas <expr>` bypass the neural network entirely.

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

[x] Ship **`v2.2`** pure-C runtime upgrade (full LIATE by-parts/arctan/definite symbolic integrator + TI-OS `string()` CAS hook + interactive full-screen 320×240 `<plot>` trace/root/zoom viewer + `Ctrl+S` `.tns` ZIP export + 64-token sliding 2-turn KV context window, verified cleanly with `test_v22_host.c` against existing `v2.1` `NSQ4` EN & FR weights)

[x] Ship **`v2.3`** Graphite + Instrument Teal Notebook UI overhaul (adapted from `heydamir/unslop`, CC BY 4.0: strict 4px grid, persistent `Chat | Plot | Notes | Tools` top tabs via `Ctrl+</>` & `Ctrl+1..4`, borderless `In[n]`/`Out[n]` cells, proportional sans font, keycaps, numeric plot ticks, dashed `f'(x)`, aligned Tools launcher), **native TI-OS Lua CAS bridge** (`nAI_CAS.tns` + dual-mode `nspire_llm.luax.tns`), explicit **`@Out[k]`** click-to-follow-up pin, and pure-C ARM926EJ-S optimizations (`4 KB` `sigmoid` + `2 KB` `exp(-x)` LUTs, integer `Q·K` attention, dynamic N-gram spec draft `+67%` hits, verified live on CX II-T CAS at **`1.21 tok/s` decode / `1.52–1.53 tok/s` prefill**)

[ ] Explore Tier 3 `v3.0` GPU retraining (multi-turn SFT & Group-64/Q3 quantization for `seq=512`)

License

See the LICENSE file in this repository for details.
