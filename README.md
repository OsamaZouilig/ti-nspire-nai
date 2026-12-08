nAI — Offline STEM AI for TI-Nspire Calculators

Transparency Note: About 99% of the C engine and Python training code in this repo was written with Gemini and Antigravity—my role was directing the architecture, setting up the hardware/Linux build environment, flashing builds, and doing all the real-world testing and debugging on the physical calculator.

nAI is a completely offline AI assistant that runs directly on TI-Nspire CX / CX II CAS calculators using Ndless.

There is no Wi-Fi, no ESP32 serial bridge, and no cloud connection involved. Everything runs locally on the calculator's 32-bit ARM926EJ-S processor (no hardware floating-point unit, 64 MB of RAM).

How It Works

A small ~15M-parameter language model fits inside a calculator's RAM and is great at understanding a question and picking the right physics or electronics formula, but small models are bad at doing raw math on their own.

To solve that, nAI pairs the neural network with a native C math calculator:

Pick the Formula: You ask a math, physics, or electronics question (in English or French). The model writes out the equation and puts the numbers inside <calc>...</calc> tags (for example: I = U / R = <calc>12 / 6).

Calculate Natively: As soon as the C program sees <calc>, it pauses text generation, solves the math directly on the calculator's CPU, and prints [calc: 12 / 6 = 2].

Keep Talking: The exact answer is fed back into the model's memory (KV-cache) so it finishes the sentence cleanly (A.).

Real Hardware Benchmarks (TI-Nspire CX CAS @ 132 MHz)

Processor: ARM926EJ-S @ 132 MHz (software floating-point)

RAM Limit: ~24 MB max contiguous heap (weights are loaded one layer at a time so it fits)

Raw INT8 Speed: ~20.59 MMAC/s

Model Size: ~9 MB per language (Q8_0 8-bit quantized, 6 layers, dim=288, 4,096-token vocabulary)

Text Speed: ~1.0 to 1.66 tokens/sec on the 132 MHz CX CAS (testing on the 396 MHz CX II CAS next, which should be roughly 3× faster)

Example on the Calculator

[FR]> salut
Bonjour! Pose une question de maths, physique ou electronique.
[9 tok in 6873 ms (1.30 tok/s)]

[FR]> une resistance 6 ohm est sous 12 donne intensit
Loi d'Ohm: I = U / R = <calc> [calc: 12 / 6 = 2] A.
[17 tok in 17657 ms (0.96 tok/s)]


What's in This Repo

nspire-llm/ — The C program that runs on the calculator (main.c and Makefile)

nspire-bench/ — A small C benchmark used to measure the calculator's RAM limit and raw math speed

nspire-libtest/ — A basic Ndless/console sanity check

trainer/ — Python scripts (PyTorch) to generate synthetic STEM problems, train the tokenizer and model, and export the 8-bit .bin.tns files

How to Install & Run (Prebuilt Zip)

Make sure Ndless is installed and active on your TI-Nspire CX / CX CAS.

Download nAI-v1.0-nspire-cx.zip from the Releases page and unzip it on your computer.

Copy the entire nspire-llm folder into /documents/ on your calculator (using TI-Nspire Computer Link, nLink, or TILP) so the folder structure looks like this:

/documents/nspire-llm/
├── nspire-llm.tns
├── en/
│   ├── model_q8.bin.tns
│   └── tokenizer.bin.tns
└── fr/
    ├── model_q8.bin.tns
    └── tokenizer.bin.tns


Open /documents/nspire-llm/nspire-llm.tns on your calculator and pick [1] English or [2] Francais.

Commands Inside the App

/lang en or /lang fr — Switch between English and French on the fly

/calc <expr> — Test the built-in C math evaluator directly

/demo — Run a built-in example question

Hold ESC while it's typing to stop early

Building It Yourself

1. Compile the Calculator App (Linux / WSL2 with Ndless SDK)

cd nspire-llm
make clean && make CX2=0   # Original TI-Nspire CX / CX CAS
make clean && make CX2=1   # TI-Nspire CX II / CX II CAS


2. Train & Export Custom Weights (Python + CUDA)

cd trainer
pip install -r requirements.txt

python generate_stem_data.py --lang fr --samples 250000
python train_tokenizer.py --lang fr
python train_stem.py --lang fr
python export_q8.py --lang fr


(Change --lang fr to --lang en to build the English model files under trainer/out/en/.)

What's Next

[ ] Test and benchmark the CX2=1 build on a TI-Nspire CX II CAS (396 MHz)

[ ] Optimize the inner matmul() loop in ARM assembly/C for faster token speeds

[ ] Add 4-bit quantization (Q4_0) so bigger models can fit in RAM

[ ] Build a clean graphical chat interface to replace the basic text console

License

See the LICENSE file in this repository for details.
