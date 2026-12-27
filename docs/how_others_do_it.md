# How others make models work on very small hardware

Other people have already solved parts of the "potato" problem, often on hardware far weaker than a Raspberry Pi. This page credits each one, says what problem it solves and how, and records what this project took from it, plans to test, or found does not transfer. Game-engine techniques have their own page ([engine_tricks.md](engine_tricks.md)); sources for every method this project implements are in [references.md](references.md).

As of 2026-12-27. "Status" refers to this project: **used** (in the potato stack or the engines), **tested** (measured here, with the result), **planned** (an experiment in [next_experiments.md](next_experiments.md)).

## Microcontrollers: voice on an ESP32-S3

### bog.cool: an expressive companion on a 240 MHz microcontroller

[bog.cool](https://github.com/mitcr006/bog.cool) by mitcr006 (GPLv3) is a fidget companion on a Waveshare ESP32-S3 board (240 MHz dual core, 8 MB PSRAM, 32 MB flash, 466 × 466 AMOLED). It has offline English voice commands, a 6-voice synthesiser, a spring-physics face with 13 expressions, and 32 fidgets.

| What it does | How | What this project takes | Status |
| --- | --- | --- | --- |
| Voice commands with no cloud | Espressif's MultiNet 7 (8-bit) from esp-sr, in its own 6 MB flash partition; push-to-talk; a trailing-silence flush | the closed-set and gating strategies below (E45) | planned |
| New commands from text | Phrases added at run time (`esp_mn_commands_add`), several phrases per command ID ("make a campfire", "campfire") | rank a closed set instead of generating (E45b) | planned |
| LLM-designed fidgets | `v2/describe_a_fidget`: a cloud LLM writes a JSON design against a strict schema; a validator returns actionable errors and the model repairs up to 3 times | the schema and validator as a capability test for a small local model under grammar constraints (E31, E45a) | planned |
| Sound and motion from parameters | Procedural synthesis (oscillators, ADSR, filter) and physics, not stored assets | the principle: generate, do not store | noted |

### esp-sr: Espressif's speech recognition for microcontrollers

[esp-sr](https://github.com/espressif/esp-sr) by Espressif ([documentation](https://github.com/espressif/esp-sr/tree/master/docs/en)).

| What it does | How (from its documentation) | What this project takes | Status |
| --- | --- | --- | --- |
| Always-on listening at low power | A cascade: VADNet (voice activity, 7 % of one ESP32-S3 core, 2.3 ms per 32 ms frame), then WakeNet (wake word, 10 %, 3.3 ms per frame); the command model runs only after them | a cascade for LLMs: a small model answers and the large one runs only when it is unsure (E45c); do not run when nothing is asked (E45d) | planned |
| Up to 300 commands, editable at run time | MultiNet 7 maps text commands to phonemes (grapheme-to-phoneme, ahead of time or at run time) and searches its output only along those phrases (an FST); a phrase is accepted above a probability threshold, otherwise rejected | compute logits only for the tokens a grammar allows, an exact LM-head cut (E45a); rank the allowed answers with a reject threshold (E45b) | planned |
| Robust triggering | WakeNet averages its score over several frames before it triggers | smoothing and hysteresis for any gate in E45c | noted |
| Small, swappable models | 8-bit ("Q8") models in a separate flash partition, memory-mapped, replaceable by language or OTA | the same layout as q3pi's memory-mapped .q3pi file | used (independently) |
| Small, fast networks | WakeNet 9 uses dilated convolutions; WakeNet 9s uses depthwise-separable convolutions | needs training a new architecture; out of scope for pretrained LLMs | does not transfer |

## Neural voice from a small language model

### Soprano: text-to-speech from an 80M Qwen3 model

[Soprano](https://github.com/ekwek1/soprano) by ekwek1 (Apache-2.0; weights at `../model/Soprano-80M`). An 80M-parameter Qwen3 language model produces audio tokens at about 15 tokens per second of speech (0.2 kbps), and a Vocos decoder turns its hidden states into 32 kHz audio. It reports a real-time factor of about 2000x on a GPU, and streams sentence by sentence.

| What it does | How | What this project takes | Status |
| --- | --- | --- | --- |
| Speech from a tiny LM | A very low token rate (15 per second) keeps the LM's work small; a standard Qwen3 architecture | runs on this project's engines as is; real time needs about 1.1 G MACs/s; test the potato stack on audio tokens and estimate real time per machine (E44) | planned |

## CPU inference for LLMs

| Work | What it solves | How | What this project takes | Status |
| --- | --- | --- | --- | --- |
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp), Georgi Gerganov and contributors (MIT) | LLMs on ordinary CPUs | Block quantization formats (Q8_0: 32 int8 weights + an fp16 scale; Q4_0), int8 activations for integer dot products | the Q8_0 and Q4_0 formats and block-32 W8A8 are this project's baseline and storage format | used |
| T-MAC, Wei, Cao, Cao et al. ([arXiv 2407.00088](https://arxiv.org/abs/2407.00088)) | low-bit LLMs on edge CPUs without dequantizing | table lookup replaces multiplication for 1 to 4-bit weights | the codebook dot product (E26): 13.5 cycles per weight on the ATtiny85, 3.6x faster than quarter squares | tested: fastest arithmetic here; needs a 4-bit format |
| LUT-GEMM, Park et al. ([arXiv 2206.09557](https://arxiv.org/abs/2206.09557)) | quantized matrix multiplication without multiplies | lookup tables of partial sums per activation group | the same family as E26 and E27 (distributed arithmetic) | tested (E26); E27 planned |
| TEAL, Liu, Ponnusamy, Cai et al. ([arXiv 2408.14690](https://arxiv.org/abs/2408.14690)) | faster decode by reading fewer weights | training-free activation sparsity: skip weight columns for small activations | E25 | tested: 25 % costs as much as Q8_0 weights (KL 2.5e-3 to 7.6e-3); not in the stack |
| Prompt lookup decoding, Saxena ([repository](https://github.com/apoorvumang/prompt-lookup-decoding)) | draft tokens with no draft model | copy n-grams from the context | E19 | tested: helps little on prose |

## Compression of the weights

| Work | What it solves | How | What this project takes | Status |
| --- | --- | --- | --- | --- |
| QLoRA / NF4, Dettmers, Pagnoni, Holtzman, Zettlemoyer ([arXiv 2305.14314](https://arxiv.org/abs/2305.14314)) | good 4-bit weights | 16 levels at normal quantiles, one scale per block | the `nf4` weight format (E22, E23) | tested: best simple 4-bit here, still 0 to 8 points below 8-bit |
| GPTQ, Frantar, Ashkboos, Hoefler, Alistarh ([arXiv 2210.17323](https://arxiv.org/abs/2210.17323)) | accurate post-training quantization | rounding error pushed onto the not-yet-quantized weights, weighted by the activations' second moments | error-diffusion rounding for 4-bit (E28) | planned |
| Deep Compression, Han, Mao, Dally ([arXiv 1510.00149](https://arxiv.org/abs/1510.00149)) | networks small enough for mobile | prune, share weights by k-means clustering, then Huffman-code | codebooks (E26) followed by entropy coding (E30, E36) | E26 tested; E30, E36 planned |
| Product quantization, Jégou, Douze, Schmid (IEEE TPAMI, 2011) | fast search with compressed vectors | split vectors into sub-vectors, quantize each with its own codebook, compare through lookup tables | E26 is its weight-matrix form (E35) | tested (E26): k-means codebooks at 4.5 bits are no better than nf4 |

## Low-bit training and memorisation (the author's own projects)

| Work | Finding | What this project takes | Status |
| --- | --- | --- | --- |
| `../Adaptive-Quantization` (SNR-aware mixed-precision GGUF planner) | measure every tensor at every level; give each tensor the cheapest level that meets a quality floor (P5-weighted SNR) or a size budget; write a llama-quantize tensor-type file | E46: the same planner over kernels and formats, costed in cycles per token per CPU, with quality from measured KL | planned (first pass computed) |
| `../mixtape` plato experiments (`sources/plato-2026/BITS-MEMORISED-VS-GENERALISED.md`, `docs/plato-algorithms.md`) | What a weight is for sets its bits: memorising parts saturate at about 2 to 3.6 bits per weight and are better built from more, lower-precision weights (1-bit −6.29 dB against 6-bit −5.72 at equal file); rule-like parts are not. The best precision per unit can be predicted before training (AUC 0.94). Rounding a trained float model loses 1.1 to 1.7 dB against low-bit training | E43: per-part bits; the E22 data already shows FFN weights tolerating 4 bits 2.6x better per weight than attention | E43 planned; first evidence in E22 |
| `../morsel`, `../bitshift` (cited in the mixtape note) | 1-bit weights fail for a language skill at every size; 4 bits (16 levels) comes within 0.18 bits per character of float; 1-bit activations cause most of the loss | supports keeping attention and activations at 8 bits | noted |

## Older hardware: arithmetic without a multiplier

| Work | What it solves | What this project took | Status |
| --- | --- | --- | --- |
| Quarter-square multiplication tables (Ludolff 1690, Voisin 1817, Leslie 1820; used again on 8-bit computers) | multiply with two table reads | exact int8 multiply on the ATtiny85, 2.8x the software routine (E11) | tested |
| CORDIC (Volder 1959; Walther 1971) and pseudo-multiplication (Meggitt 1962; the HP-35 calculator, 1972) | functions with shifts and adds only | E24a | tested: accurate, but exp is under 1 % of a token's cycles |
| Compiled sprites (1980s PC and Amiga games) | fast blits by turning each image into code | compiled weights (E24c): 28.5 cycles/MAC on the ATtiny85 | tested: fast, but 55 bytes of code per weight |

## What the list shows so far

- **The systems that work on microcontrollers narrow the task first** (a closed command set, a gate before the expensive model, push-to-talk), and only then shrink the model. Every LLM technique tested here shrinks the model; none yet narrows the task. E45 tests that side.
- **The arithmetic tricks that win are lookups**, from 1690 quarter squares to T-MAC; this project's measurements agree (E11, E26).
- **Low precision works best where it was trained in**, not rounded afterwards (mixtape, QLoRA's own fine-tuning setup); this project's 4-bit results by rounding are the evidence for the other side.
