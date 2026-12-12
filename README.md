English | [Français](README.fr.md)

nAI — Offline STEM AI for TI-Nspire Calculators

Transparency Note: About 99% of the C engine and Python training code in this repo was written with Gemini and Antigravity—my role was directing the architecture, setting up the hardware/Linux build environment, flashing builds, and doing all the real-world testing and debugging on the physical calculator.

nAI is a completely offline AI assistant that runs directly on TI-Nspire CX / CX II CAS calculators using Ndless.

There is no Wi-Fi, no ESP32 serial bridge, and no cloud connection involved. Everything runs locally on the calculator's 32-bit ARM926EJ-S processor (no hardware floating-point unit, 64 MB of RAM).

How It Works

An 18.42M-parameter language model (`dim=384`, `10` layers, `6` attention heads, `V=4096` Byte-Level BPE tokenizer, `seq=256`) fits inside a calculator's RAM and understands math, physics, chemistry, and electronics questions—but small models shouldn't do raw floating-point arithmetic on their own.

In `v1.2`, each language model goes through **3.5B tokens of Warmup-Stable-Decay (WSD) STEM pretraining** (OpenStax, AutoMathText, and university STEM notes for English; 7.15B-token ASCII-normalized Wikipedia STEM, HAL, and doctoral theses corpus for French) followed by **Stage 2 STEM SFT** for deterministic unit conversions, formula selection, direct geometry/calculus formulas, and `<calc>...</calc>` tool-calling paired with a native C evaluator:

1. Pick the Formula & Convert Units: You ask a STEM question (for example: `R = ? if V = 9 V, I = 30 mA`). The model converts to base units (`Convert 30 mA = 30 / 1000 A.`), states the equation, and writes the expression inside `<calc>...</calc>` tags (`By Ohm's law, R = V / I = <calc>9 / (30 / 1000)</calc> ohm.`).
2. Calculate Natively: As soon as the C runtime sees `<calc>`, it pauses token generation, parses and solves the arithmetic expression directly on the calculator's CPU, and prints `[calc: 9 / (30 / 1000) = 300]`.
3. Keep Talking: The exact numerical result (`= 300</calc>`) is re-tokenized and fed back through the model's KV cache so it finishes the answer cleanly (`ohm.`).

## `v1.2` Architecture, Quantization & Hardware Benchmarks

All `.tns` binaries run **natively out-of-the-box** under Ndless—`v1.2` targets **TI-Nspire CX II / CX II-T CAS** (`CX2=1`) and remains source-compatible with original **TI-Nspire CX / CX CAS** (`CX2=0`).

| Calculator Model | CPU Clock | Max Contiguous `malloc()` | Raw `INT8` MatMul (`512x512`) | Est. 15M LLM / Measured Speed |
| --- | --- | --- | --- | --- |
| **TI-Nspire CX CAS** *(Nover 3 overclocked)* | ~220–240 MHz *(stock 132 MHz)* | ~24 MB | **20.59 MMAC/s** *(baseline)* | **~0.93–1.66 tok/s** *(`v1.0`)* |
| **TI-Nspire CX II-T CAS** *(OS 5.3.0.564 + Ndless 5.3)* | 396 MHz *(stock)* | **22 MB** (`23,068,672` B, `errs=0`, checksum `0x338578C4`) | **48.14 MMAC/s** *(262,144,000 MACs in 5,445 ms, 178,433 ticks @ 32,768 Hz, `CX2=1` `SMLABB` — up from 35.54 MMAC/s / 7,375 ms)* | **1.60 tok/s** *(est. 15M-param @ ~30M MACs/tok; `v1.0` baseline 1.10 tok/s)* |

> **Notes (`v1.2` Runtime & Model Specs):**
> - **Architecture:** 18.42M parameters (`dim=384`, `hidden_dim=1120`, `10` layers, `6` attention heads, `2` KV heads with 3:1 GQA, `V=4096` Byte-Level BPE tokenizer, `seq=256`, tied embeddings).
> - **Quantization & Footprint:** `Q8_0` 8-bit quantized (`19.78 MiB` / `20,740,652` B `model_q8.bin.tns` + `51–53 KB` `tokenizer.bin.tns` per language). Preloads the entire checkpoint in a single contiguous RAM allocation (`[RAM preload]`) inside the CX II-T CAS 22 MiB heap (with automatic per-tensor RAM and flash-streaming fallbacks).
> - **`v1.2` C Engine (`nspire-llm/main.c`):** Pure C runtime featuring zero-spill pipelined ARMv5TE `SMLABB` DSP 2-row tiled `INT8` dot-product kernels (`dot32_2row_q8` / `dot32_1row_q8`, 68-byte stack frame), `CX2=1` build flags (`--uses-lcd-blit true`, also compilable with `CX2=0`), and automatic `<|user|>`/`<|assistant|>` + Byte-Level BPE chat detection.
> - Earlier CX CAS numbers (`20.59 MMAC/s`, `~0.93–1.66 tok/s`) were measured with **Nover 3 overclocking active (~220–240 MHz)** rather than stock 132 MHz.

Examples on the Calculator (`v1.2`)

[v1.2]> R = 100 ohms, I = 1 amp, V = ?
By Ohm's law, V = I * R = <calc> [calc: 1 * 100 = 100]  V.

[v1.2]> R = ? if V = 9 V, I = 30 mA
Convert 30 mA = 30 / 1000 A. By Ohm's law, R = V / I = <calc> [calc: 9 / (30 / 1000) = 300]  ohm.

[v1.2]> P = ? if V = 12 V, I=2A
Power P = V * I = <calc> [calc: 12 * 2 = 24]  W.

[v1.2]> Find the kinetic energy of a 500 g ball moving at 72 km/h.
Convert m = 500 / 1000 kg and v = 72 / 3.6 m/s. KE = 0.5 * m * v^2 = <calc> [calc: 0.5 * (500 / 1000) * (72 / 3.6)^2 = 100]  J.


What's in This Repo

nspire-llm/ — The pure-C `Q8_0` inference engine (`main.c` and `Makefile` supporting `CX2=1` and `CX2=0`)

nspire-bench/ — A small C benchmark used to measure the calculator's RAM limit (`malloc` + checksum) and raw `INT8` `SMLABB` MatMul throughput (`nspire-bench/bench.c`)

nspire-libtest/ — A basic Ndless/console sanity check

trainer/ — Python training scripts (`trainer/v12/` contains the `v1.2` 3.5B-token EN & FR WSD pretrainers, Stage 2 STEM SFT scripts, evaluators, and `Q8_0`/Byte-Level BPE exporters)

How to Install & Run (Prebuilt Zip — `v1.2`)

**Release Status:**
- **English `v1.2` (`nspire-llm-v1.2-en.zip`) — Live now** on the GitHub Releases page!
- **French `v1.2` (`nspire-llm-v1.2-fr.zip`) — Live now** on the GitHub Releases page!
- Each archive bundles `nspire_llm.tns`, `bench.tns`, `model_q8.bin.tns`, and `tokenizer.bin.tns`.

1. Make sure Ndless is installed and active on your TI-Nspire CX / CX II CAS.
2. Download `nspire-llm-v1.2-en.zip` and/or `nspire-llm-v1.2-fr.zip` from the Releases page and unzip on your computer.
3. Choose **single-language** (root) or **dual-language** (`en/` + `fr/`) installation under `/documents/nspire-llm/` (using TI-Nspire Computer Link, nLink, or TILP):

Option A — Single language (all 4 files in root):
/documents/nspire-llm/
├── nspire_llm.tns
├── bench.tns
├── model_q8.bin.tns
└── tokenizer.bin.tns

*(Note: delete or empty any older `en/` or `fr/` subfolders if installing in the root folder, since `nspire_llm.tns` checks `en/` and `fr/` before root.)*

Option B — Both English & French side-by-side (for `/lang` switching):
/documents/nspire-llm/
├── nspire_llm.tns
├── bench.tns
├── en/
│   ├── model_q8.bin.tns
│   └── tokenizer.bin.tns
└── fr/
    ├── model_q8.bin.tns
    └── tokenizer.bin.tns

4. Open `/documents/nspire-llm/nspire_llm.tns` on your calculator (`[1] English` or `[2] Francais` when both packs are present) and ask any math, physics, chemistry, electronics, or IPv4 question!

Commands & `v1.3` Controls Inside the App

`= <expr>` or `/calc <expr>` — Instant `0 ms` direct C math evaluation (bypasses LLM inference and displays an inspectable result pill)

`MENU` — Open the STEM quick-insert menu (`R = ? if V = , I = `, `f = ? if T =  ms`, `P = ? if V = , I = `, unit suffixes, `/demo`, language toggle) with automatic cursor placement

`VAR` — Toggle the inset `<calc>` derivation drawer (`C: expr = result`) inside AI bubbles

`TAB` (or `/lang en`, `/lang fr`) — Switch between English and French on the fly (when both `en/` and `fr/` packs are installed)

`Up` / `Down` — Scroll the chat history; `Left` / `Right` — move the input cursor

`/demo` — Run a built-in example question; `/clear` — clear chat history; `/quit` — exit back to the TI-Nspire OS

Press `ESC` while generating to abort immediately (live `tok/s` telemetry is shown in the top-right status bar)

Known Limitations & Best Practices

Probed across a 42-question unseen/out-of-distribution test suite (23 English + 19 French):

- **Single-step STEM scope:** The `18.42M` model excels on canonical single-step physics, electronics, chemistry, and algebra prompts (`Var = val unit` or templates from `MENU`). It is **not** a multi-step word-problem solver (chained formulas like *series resistance -> current -> power* or *F=ma -> distance* can drop or misbind variables) and is **not** a general symbolic CAS (avoid complex numbers, arbitrary trig, or nested calculus like chain-rule compositions).
- **Prompt formatting sensitivity:** Write clean equations and explicit SI units (`V = 5 V, I = 500 mA` rather than `5v at 500ma`) or use `MENU` to insert pre-formatted templates with smart cursor placement at the first parameter.
- **Over-refusal outside SFT coverage:** Stage 2 safety/scope conditioning intentionally declines off-topic prompts, and may also refuse general science/trivia questions or physics constants not covered in the SFT set (e.g., speed of light, biology definitions, trigonometric tables).
- **Built-in safety controls:** Hold or press `ESC` at any time to stop generation immediately; a **nested-`<calc>` loop guard** automatically halts degenerate `<calc>` repetition loops (`[loop stopped]`); and `= <expr>` (or `/calc <expr>`) runs instant native C arithmetic without invoking the neural network.

Building It Yourself

1. Compile the Calculator App (Linux / WSL2 with Ndless SDK)

cd nspire-llm
make clean && make CX2=1   # TI-Nspire CX II / CX II-T CAS (default release target)
make clean && make CX2=0   # Original TI-Nspire CX / CX CAS

2. Train & Export `v1.2` Weights (Python + CUDA)

# English v1.2 pipeline:
python trainer/v12/prepare_data.py
python trainer/v12/train_wsd.py
python trainer/v12/sft_en.py
python trainer/v12/eval_sft_en.py
python trainer/v12/export_v12.py

# French v1.2 pipeline:
python trainer/v12/prepare_data_fr.py
python trainer/v12/train_wsd_fr.py
python trainer/v12/sft_fr.py
python trainer/v12/eval_sft_fr.py
python trainer/v12/export_v12_fr.py

(Legacy synthetic-only `v1.0`/`v1.1` scripts remain in `trainer/`.)

What's Next

[x] Test and benchmark natively on a TI-Nspire CX II-T CAS (`396 MHz`, OS 5.3.0.564 + Ndless 5.3 — `48.14 MMAC/s` raw `INT8` MatMul, `1.60 tok/s` est. 15M LLM)

[x] Optimize the inner `matmul_q8()` kernel with zero-spill pipelined ARMv5TE `SMLABB` loops and whole-model RAM preloading

[x] Ship `v1.2` English (`nspire-llm-v1.2-en.zip`) — 18.42M parameters trained on 3.5B STEM tokens + Stage 2 `<calc>` SFT

[x] Release updated French `v1.2` pack (`nspire-llm-v1.2-fr.zip`) — 18.42M parameters trained on 3.5B French STEM tokens (7.15B corpus) + rebalanced 50/50 `<calc>` / direct-formula SFT

[x] Build a native `lcd_blit` graphical chat UI (`v1.3` — 320x240 RGB565 bubbles, inline `<calc>` pills, `VAR` drawer, `MENU` smart-cursor templates, `= <expr>` instant C math, nested-`<calc>` loop guard, live `tok/s` telemetry)

[ ] Add 4-bit quantization (`Q4_0`, `v2.0`) so bigger models can fit in RAM

License

See the LICENSE file in this repository for details.
