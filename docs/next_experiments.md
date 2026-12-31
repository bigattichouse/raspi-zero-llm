# Next experiments (E24 to E40)

Plan as of 2026-12-27. After E23 the potato stack makes Gemma 3 270M 3.8x smaller (1,099 MB to 290 MB) and 1.8x faster on one core, with task accuracy unchanged within noise. The main lesson: **the large gains came from reading fewer bytes, not from cheaper arithmetic.** The next experiments follow that rule, and each one is a test, not an assumption.

- Engines: `q3lm` (x86 research engine, KL method) and `q3pi` (portable C99, Q8_0 weights memory-mapped, block-32 int8 activations).
- Models: Gemma 3 270M (290 MB), Qwen3-0.6B (639 MB), Qwen3-1.7B (1,838 MB) as `.q3pi` files.
- Quality: KL against the exact model and top-1 agreement; task accuracy (ARC-Easy, HellaSwag) for anything that joins the stack.
- Speed: ms/token on one core for real CPUs; **cycles per token** for the simulated AVRs (measured cycles per operation × operations per token, `experiments/e24/cycles_per_token.py`); byte counts per token for anything bandwidth-bound.
- Before an idea is called new, check the sibling projects in `~/workspace` (Codebook-Quantization, Vector-Quantization, DFloat11, RLE, Compiled-Model).

## E24: tiny tests of the three dismissed ideas

Three ideas were dismissed on paper; each got a short test (2026-12-27). Details: [`experiments/e24/`](../experiments/e24/README.md).

| Test | Result | Verdict |
| --- | --- | --- |
| E24a CORDIC exp | Shift-add exp (20 steps) matches the float table (1.1e-6) and is 1.8x faster on the ATtiny85; the int16 table is fastest; CORDIC slowest. Every exp version is 0.1 % to 1 % of a token's cycles | irrelevant at the token level |
| E24b weights streamed from storage | Qwen3-1.7B with 1 GB of memory: 14.0 s/token against 0.29 s in RAM (49x); the decode rereads the whole file every token | dropped |
| E24c compiled weights | ATtiny85 -O2: 28.5 cycles/MAC, 1.75x faster than quarter squares (7.8 G against 13.6 G cycles per Gemma token), but 55 bytes of flash per weight; x86: 1.04x faster, 12.4x larger | fast, unusable for size; follow-up E24d |

Plan as written before the runs:

| Test | Origin | Method | Prediction | Drop it if |
| --- | --- | --- | --- | --- |
| E24a CORDIC exp | Volder 1959; HP-35 calculator 1972 | Fixed-point shift-add exp and hyperbolic CORDIC (no multiplies) against the 8-entry float table + cubic and an int16 table + cubic. Max relative error on the host; cycles in simavr for ATtiny85 (no MUL) and ATmega328P (MUL) | Accuracy equal at 24 iterations; slower than the int16 table on both AVRs | slower on the ATtiny85 than the table versions |
| E24b Weights streamed from storage | Overlays and bank switching (1970s to 80s) | Run q3pi on Qwen3-1.7B (1,838 MB) in a memory-limited cgroup (MemoryMax 1 GB, 600 MB) so the page cache evicts and rereads weights; ms/token against unlimited. Measure the disk's direct-read speed | ms/token = streamed bytes / disk read speed; seconds per token, unusable on SD cards (20 to 90 MB/s) | ms/token more than 10x the in-RAM run |
| E24c Compiled weights | Compiled sprites (1980s PC and Amiga games) | Generate C for one Gemma matrix: each int8 weight an immediate, zero weights left out. Compile scalar; compare time and code bytes with the Q8_0 scalar loop. Count zero weights | Code 3x to 6x larger than the 34 bytes per 32 weights; slower; zeros under 2 % | code larger than the weights and not faster |

## Main experiments (E25 to E31)

E25 and E26 are expected to give the most: E25 reads fewer bytes, E26 removes multiplies and could fix 4-bit.

| ID | Technique | Origin | What to measure | Prediction | Joins the stack if |
| --- | --- | --- | --- | --- | --- |
| E25 | Skip near-zero FFN activations (and the matching down-projection columns) | Sparse matrices (Yale format, 1977); Quake span buffer | Sweep a magnitude threshold: share of down-proj bytes skipped, KL, top-1, on 3 models; then gate and up from a predictor | 30 % to 50 % of down-proj skipped near KL 1e-4 (TEAL 2024 reports 40 % to 50 %) | KL ≤ 1e-4 with ≥ 25 % of FFN bytes skipped; tasks within noise |
| E26 | Vector quantization + per-token lookup-table dot products | VGA 256-colour palettes (1987); LBG 1980; Cinepak 1991 | 256-entry codebooks over groups of 2 and 4 weights (4 and 2 bits per weight); KL against NF4; multiplies per token; ATtiny85 cycles | 4 bits per weight with lower KL than NF4 (0.158); no multiplies in the weight loop | beats NF4 on KL at the same bits |
| E27 | Distributed arithmetic (bit-plane lookup) for 1 to 4-bit weights | Croisier; Peled & Liu (1974), DSP filters without multipliers | Cycles per 32-weight block on ATtiny85 and ATmega328P against quarter-square tables | Faster than quarter-squares at 2 bits; equal at 4 | faster on the ATtiny85 |
| E28 | Error-diffusion rounding for 4-bit | Floyd–Steinberg dithering (1976); GPTQ is the Hessian form | Diffuse each weight's rounding error onto the next weights, weighted by activation correlation; KL against round-to-nearest and NF4 | 1.5x to 3x lower KL than round-to-nearest 4-bit | mixed 4/8-bit reaches 1.5x the parameters of Q8 in the same memory |
| E29 | SWAR: two products from one 32-bit multiply | 1990s bit tricks, before MMX | Exact packed int8 × int4 dot on a 32-bit scalar CPU (Pi Zero ARMv6 path, RISC-V without V); ns per block | 1.5x to 1.8x on the scalar dot | exact and faster on a scalar target |
| E30 | Lossless entropy coding of Q8 weights | Huffman (1952); LZW (1984); PKZIP (1989) | Byte entropy per tensor; decode cost per token | Files 10 % to 20 % smaller, decode slower | a model fits in RAM that did not fit before |
| E31 | Capability on a potato: grammar-constrained output, BM25 retrieval, beam search | yacc and regex automata (1975); TF-IDF (1972), BM25 (1994); Harpy (1976) | Task success on JSON or command output and on fact questions, Gemma 3 270M and Qwen3-0.6B | Large gain from the grammar on structured tasks; retrieval helps facts | clear task gain at under 10 % extra time per token |

E24d (follow-up to E24c): weights restricted to ±2^a ± 2^b, one byte each. **Result: fails.** 49.4 cycles/MAC on the AVRs (a tie with exact quarter squares, 50.0) at 10x the KL of Q8_0 (1.1e-2 to 3.0e-2). The compiled-weights speed comes from having no decode step. Details: [`experiments/e24d/`](../experiments/e24d/README.md).

## Results so far

| ID | Result | Verdict |
| --- | --- | --- |
| E48 ARMv6 dot on the Pi Zero (first real board) | Baseline 0.25 tok/s (prediction 0.5–2 failed). SXTB16/SMLAD with two accumulators plus PLD prefetch: 2.0x the plain kernel, 0.38 tok/s whole (1.53x); fp16 scales by bit operations instead of a 256 KB table: 0.49 tok/s; two rows per pass: 0.65 tok/s (2.61x). Tokens identical throughout. RunFast: 2 %, not kept. Lossy, last: `--cull 0.6` 0.81 tok/s with no answer changed in 45 prompts (recommended); `--cull 0.3` 1.03 tok/s, 33 of 40 identical. The matrix kernel is 97.5 % of a token; the ARM11 has no hardware prefetcher | in q3pi for ARMv6 ([details](../experiments/e48/README.md)) |
| E25 FFN activation skipping | 25 % of the down-projection input (smallest magnitudes) costs KL 2.5e-3 to 7.6e-3 on the three models, as much as Q8_0 weights, for 8 % fewer FFN bytes; gate/up skipping is 4x to 13x worse. Prediction (≤ 1e-4) failed: TEAL's "small loss" is a perplexity statement | not in the stack ([details](../experiments/e25/README.md)) |
| E41 MiniCPM5-2B | R1 passes. Against Qwen3-1.7B per level: KL ratio 0.90 (math, formats, multiply; depth prediction 1.5x failed), int8 activations 0.47, int8/int4 KV 0.04 (prediction 2x to 5x worse failed: Qwen3's q/k-normed KV is the fragile one), attention culling 2.3 | stack holds; int8 KV for all positions affordable ([details](../experiments/e41/README.md)) |
| E46a exact 8-bit lookup kernel | 25.4 cycles per weight + 2,597 per input table on both AVRs, bit-identical to the C multiply; 2x fewer cycles than quarter squares on the ATtiny85 for the same output | in the potato stack for multiplier-less CPUs ([details](../experiments/e46/README.md)) |
| E43b predict 4-bit tolerance from statistics | Weights alone: Spearman ρ −0.37 to −0.42 across layers (prediction ρ ≥ 0.8 failed); activation-weighted error is anti-correlated (−0.83); depth predicts (ρ −0.87 without the last layer); nothing predicts the matrix types | measure, do not predict; use a depth prior ([details](../experiments/e43/README.md)) |
| E26 codebook weights | Speed: 13.5 cycles per weight on both AVRs with the lookup-table dot (3.7 G cycles per Gemma token against 13.4 G for quarter squares; 1.5x faster than MULS). Quality: k-means codebook at 4.5 bits 1.0x to 1.7x nf4's KL (prediction 0.5x to 0.8x failed); 2.5 bits breaks every model | speed yes, quality no: use where 4 bits is tolerated ([details](../experiments/e26/README.md)) |

## 2000s and 2010s sweep (E32 to E40)

The same filter: fewer bytes read, fewer cycles per token on a CPU without SIMD or a multiplier, or more capability per byte. Ideas that need retraining (ternary/XNOR nets, hierarchical softmax, distillation) are left out.

| ID | Technique | Origin | Tiny test first | Prediction |
| --- | --- | --- | --- | --- |
| E32 | Empirical autotuning: pick the dot kernel and block size per machine at install time | ATLAS (1998), FFTW (1997) | Time each kernel variant on x86 and the AVRs; does the best one change by machine? | Yes: E11 already showed the best multiply differs by CPU |
| E33 | Data-oriented weight layout: interleave gate and up rows into one stream, weights in exact read order | Data-oriented design (Acton, 2009); structure of arrays | q3pi ms/token with gate/up interleaved, x86 and (later) Pi | 2 % to 8 % on the bandwidth-bound Pi; nothing on x86 |
| E34 | Huge pages and readahead hints for the weight map | Linux hugetlbfs, madvise (2000s) | `MADV_HUGEPAGE` and `MADV_SEQUENTIAL`/`WILLNEED` in q3pi; ms/token and TLB misses (`perf`) | 1 % to 5 % |
| E35 | Product quantization with asymmetric distance tables | Jégou, Douze, Schmid (2011) | Same as E26: PQ is its 2010s name; the lookup tables replace the multiplies | see E26 |
| E36 | Deep Compression pipeline: prune, cluster weights, then entropy-code | Han, Mao, Dally (2015) | Combine E26 codebooks with E30 entropy coding; file bytes per weight | under 3 bits per weight at NF4 quality |
| E37 | tANS entropy coding (table-driven, fast decode) for E30 | Duda (2009, 2014); Zstandard (2016) | Decode cycles per weight against Huffman; file size | decode under 5 cycles/byte on x86 |
| E38 | Delta networks: recompute only what changed since the last token | Neil et al. (2017); temporal reprojection (2010s TAA) | Measure how much each layer's input changes between consecutive tokens (cosine, share of near-equal values) | Too little reuse: hidden states change fully between tokens |
| E39 | Early exit: stop at a middle layer when the prediction is already settled | BranchyNet (2016); CALM (2022) | Top-1 agreement of the LM head applied after each layer, against the final layer | Middle layers agree at 30 % to 60 %; gains need a confidence test that costs quality |
| E40 | Roofline per board: compute and bandwidth ceilings, cycles per token per kernel | Williams, Waterman, Patterson (2009) | A roofline for x86, Pi Zero, Pi 3, Pi 400 from measured numbers | Every decode kernel sits under the bandwidth roof on the Pis |

## A new model: MiniCPM5-2B (E41)

`openbmb/MiniCPM5-2B` is a plain `LlamaForCausalLM` (Qwen3 without q/k norm): D 2048, FF 6144, 16 heads of 128, 2 KV heads, 42 layers, 130,560-token untied LM head, 2.52 B parameters (about 2.7 GB in Q8_0: a 4 GB Pi 400, not the 1 GB boards). Its width equals Qwen3-1.7B's, so it isolates three questions:

| Question | Test | Prediction |
| --- | --- | --- |
| Does damage add up per layer? | The E2/E20 single-factor KLs, against Qwen3-1.7B (same width, 28 layers) | KL about 1.5x Qwen3-1.7B's for each factor (42 / 28 layers) |
| Is q/k norm what keeps int8 activations and attention culling safe? | E12 (W8A8) and E17 (attention culling) | Higher KL than Qwen3 for both; no change for the math functions |
| Does a "reasoning, few facts" model gain more from retrieval? | E31 BM25 retrieval on fact questions, against Qwen3-1.7B | Larger gain than Qwen3-1.7B |

Its 2 KV heads make old-context int8 (E18) save little memory. Engine work: a `llama` path in `q3lm` and `make_q3pi.py` (the Qwen3 path without q/k norm, untied head).

## Noise-level savings (E42)

Any change whose KL is at the noise floor (below about 1e-6) is free in quality, so it joins the stack even when it saves only a little time. Measure each one's KL, then its cycles per token (simulated CPUs) and µs per token (x86 scalar, later the Pi); keep all that stay at the floor, and confirm the combined stack once with the error budget.

| Candidate | Known so far | Saving to measure |
| --- | --- | --- |
| exp: int16 table + cubic (E24a), with its −1.1e-5 bias removed | max error 5.3e-5; KL not yet measured | 2,195 cycles per call on the ATtiny85 (0.15 % of a token) |
| exp: shift-add, 20 steps (E24a) | error 1.1e-6, same as the stack's table | 1,664 cycles per call on the ATtiny85 |
| attention culling at t20 / t16 instead of t12 | KL about 1e-9, near the floor (E17) | fewer exp and value terms skipped, but with no quality cost |
| GELU / SiLU and rsqrt / rcp in int16 fixed point (the same tables) | not tested | soft-float operations on CPUs without an FPU |

## Bits by what a weight is for (E43, from ../mixtape)

The mixtape plato experiments (`../mixtape/sources/plato-2026/BITS-MEMORISED-VS-GENERALISED.md`, `docs/plato-algorithms.md`) found that what a weight is for sets its bits. A memorising part saturates at about 2 to 3.6 bits of information per weight, so it is better built from more, lower-precision weights (trained long at equal file: 1-bit −6.29 dB against 6-bit −5.72). A generalising part (a rule reused by every input) loses from coarse weights, and width does not buy it back. The best precision differs per unit and can be predicted from data before training (AUC 0.94). Two cautions transfer directly: rounding a trained float model loses 1.1 to 1.7 dB against low-bit training (this project's 4-bit results), and wider low-bit models need long training ending at learning rate about 0.

Already in this project's data (E22, Qwen3-1.7B, one matrix type at q4_0 in all 28 layers, the rest q8_0):

| Part | Weights | Extra KL | Extra KL per million weights |
| --- | --- | --- | --- |
| attention q / k / v / o | 352 M | 9.7e-2 | 2.8e-4 (v alone: 1.0e-3) |
| FFN gate / up / down | 1,057 M | 1.1e-1 | 1.0e-4 |

FFN weights (read in the literature as the model's key-value memory) tolerate 4 bits 2.6x better per weight than attention weights; the value projection is the most sensitive matrix, 10x the FFN.

| ID | Test | Prediction |
| --- | --- | --- |
| E43a | The same per-type scan on MiniCPM5-2B ("reasons well, holds few facts") | its FFN is more sensitive per weight than Qwen3-1.7B's (less memory, more rule); attention similar |
| E43b | Predict each matrix's bits from its weights alone (no KL runs): kurtosis, share of block maxima, per-row scale spread, as the mixtape song profiler does | rank correlation ≥ 0.8 with the measured per-matrix KL of E22 |
| E43c | Width at low bits, without retraining: at equal bytes, a larger model at 4 bits against a smaller one at 8 (E23 shows this on the Pi 3B); in cycles, E26 makes a 4-bit weight 3.6x cheaper than an 8-bit one on a multiplier-less CPU | at equal cycles per token on the ATtiny85, Qwen3-1.7B codebook-4-bit beats Qwen3-0.6B Q8 on tasks |
| E43d | Low-bit training instead of rounding: QAT / distillation of the FFN at 2 to 4 bits (GPU; the GPU is shared with mixtape) | FFN at 2 to 3 bits reaches q4_0-level KL or better |

## Voice on very small hardware (E44, from bog.cool)

[bog.cool](https://github.com/mitcr006/bog.cool) runs offline English voice commands on an ESP32-S3 (240 MHz dual core, 8 MB PSRAM, 32 MB flash) with Espressif's quantised MultiNet 7 (esp-sr), plus a 6-voice procedural synth and a spring-physics face. What it does that transfers:

- **A closed set, changed at run time from text.** MultiNet takes its phrase list as text (`esp_mn_commands_add`) and only ever answers with one of those phrases. That is grammar-constrained output (E31) on the recognition side. Its LLM path (`v2/describe_a_fidget`) asks a cloud model for a schema-valid JSON design and repairs it with validator feedback, up to 3 times; the same schema and validator are a ready capability test for a potato model (E31: can Qwen3-0.6B or Gemma 3 270M, constrained to the schema, produce valid designs?).
- **Generate, do not store.** Sound and motion are synthesised from a few parameters, not stored assets: the opposite of the memorising cassette, and the reason it fits.

The neural-voice counterpart is already here: `../model/Soprano-80M` is a text-to-speech model with a standard Qwen3 LM (D 512, 17 layers, 4 heads, 1 KV head, 8,192 audio tokens, untied head) and a Vocos decoder. Its codec runs at about 15 tokens per second of speech, so real time needs 15 LM tokens per second at about 75 M weight MACs each (1.1 G MACs/s).

| ID | Test | Prediction |
| --- | --- | --- |
| E44a | Soprano LM in q3lm and q3pi (qwen3 path, untied head): R1 check, then the potato stack's KL on its audio tokens | audio tokens tolerate the stack like text (KL in the same class as Qwen3-0.6B) |
| E44b | Real-time factor on each machine from bytes and cycles per token: Q8_0 80 MB, codebook 4-bit about 45 MB; 15 tokens/s needs 0.7 to 1.2 GB/s of weight reads | Pi 3 / Pi 400: real time at 4 bits; Pi Zero: 2x to 4x slower than real time; ESP32-S3: not real time (flash and PSRAM bandwidth, and 32 MB flash holds only a ≤ 2.5-bit model) |
| E44c | The Vocos decoder's cost per token (not an LLM; convolution and iSTFT) | under a quarter of the LM's cost per token |

The user's codebook work on Soprano (`../model/Soprano-80M/codebook-lossless*`) is the first thing to read before E44.

## Strategies from the recognizer (E45, esp-sr)

How esp-sr fits speech recognition on an ESP32-S3 ([esp-sr docs](https://github.com/espressif/esp-sr/tree/master/docs/en)):

- **A cascade of gates.** VADNet (voice activity, 7 % of one core, 2.3 ms per 32 ms frame) and WakeNet (wake word, 10 %, 3.3 ms per frame) run all the time; MultiNet runs only after them. bog.cool goes further: push-to-talk, and a trailing-silence flush.
- **The output is a closed set compiled to a search graph.** Up to 300 commands, given as text and converted to phonemes (grapheme-to-phoneme at run time, or ahead of time); the acoustic model's outputs are searched only along those phrases (an FST), and a phrase is accepted above a probability threshold, otherwise rejected.
- **Smoothing before triggering.** WakeNet averages its score over several frames and triggers above a threshold.
- **8-bit models in their own flash partition**, memory-mapped, swappable by language and by OTA.

What each could do for a small LLM:

| ID | Strategy | Test | Prediction |
| --- | --- | --- | --- |
| E45a | Score only the tokens the grammar allows (an exact LM-head cut) | For schema-constrained output (the bog.cool design schema) and for a command list, the share of vocabulary rows the grammar allows at each step; LM-head MACs saved; outputs identical by construction | under 5 % of rows at over half of the steps; the LM head is 62 % of Gemma 3 270M's MACs per token, so 1.5x to 2.5x per structured token |
| E45b | Rank a closed set instead of generating (MultiNet's "one of N phrases, or reject") | Paraphrased commands mapped to bog.cool command IDs: rank all phrases by log-probability after a shared prompt (prefix KV computed once, each phrase a short batched suffix), against free generation + string match | higher accuracy than generation, and fewer forward passes than generating 10+ tokens; a reject threshold keeps false triggers rare |
| E45c | A cascade: a small model answers, the large one only when the small one is unsure | Gemma 3 270M or Qwen3-0.6B first; escalate to Qwen3-1.7B when the top probability is below τ; agreement with the large model alone against the share of tokens escalated (lossy, unlike E19) | 90 % agreement with under 30 % of tokens escalated |
| E45d | Do not run when nothing is asked | The stack's idle and wake costs on the Pi (model mapped, KV allocated, first-token latency from cold and from warm page cache) | first token from a warm cache under 1 s on a Pi 400 for Qwen3-0.6B |

## A kernel and a format per layer (E46, from ../Adaptive-Quantization)

`../Adaptive-Quantization` (the author's SNR-aware GGUF planner) measures every tensor at every GGUF level and assigns each tensor the cheapest level that meets a quality floor (P5-weighted SNR) or a size budget, written as a `--tensor-type-file` for llama-quantize. E46 extends it in two ways: the choice is a **kernel and a format** per matrix (not only a format), and the cost is **cycles per token on the target CPU** plus bytes, not only size. Quality comes from measured KL per part (E22-style scan; E43b showed statistics do not predict it), and KLs add (spec §9).

The menu, with measured costs (simavr cycles per weight; bytes per weight):

| Kernel / format | ATtiny85 | ATmega328P | Bytes | Quality | Cost depends on |
| --- | --- | --- | --- | --- | --- |
| q8, C multiply | 151.3 | 21.0 (MULS) | 1.06 | q8_0 | nothing |
| q8, quarter squares | 50.0 | 50.0 | 1.06 + 1 KB table | q8_0 | nothing |
| **q8, exact lookup** (a 256-entry product table per input, built by additions: 2,588 cycles; one lookup + add per weight) | **25 + 2,588 / rows** | 25 + 2,588 / rows | 1.06 + 512 B RAM per input | q8_0 (exact) | rows per input |
| q8, compiled weights (E24c) | 28.5 | 15.9 | 55 (code) | q8_0 | the histogram (zeros, powers of two are cheaper) |
| 4-bit pairs, lookup (E26; q4_0 / nf4 / codebook) | 12.5 + 9,200 / (2 · rows) | 12.5 + 7,223 / (2 · rows) | 0.56 | 4-bit KL per part | rows per input |

First pass from existing data (`experiments/e46/frontier.py`, Qwen3-1.7B on the ATtiny85, per-layer choice between exact q8 lookup and 4-bit lookup, quality from the E22 per-layer scan):

| Plan | G cycles per token | Predicted KL |
| --- | --- | --- |
| all q8, quarter squares (E11) | 86.0 | 1.6e-3 |
| all q8, compiled weights | 49.0 | 1.6e-3 (and 55 bytes per weight) |
| **all q8, exact lookup** | **43.9** | **1.6e-3** |
| 8 most tolerant layers at 4-bit lookup | 39.1 | 2.1e-2 |
| all layers at 4-bit lookup | 27.0 | 1.8e-1 |

- **The exact 8-bit lookup is a free 2x on the ATtiny85** (86.0 to 43.9 G cycles, same output), and beats compiled weights at 1 byte per weight. It needs one 512-byte table per input element in RAM (3 MB for a 6,144-wide input).
- Per-layer 4-bit adds less: 11 % fewer cycles costs 13x the KL; with today's 4-bit formats the 8-bit lookup is the plan, and 4-bit is for memory, not speed.
- On the ATmega328P the menu reorders (MULS 21 beats the lookup's 25), so the plan is per CPU, as Adaptive-Quantization's is per model.

| ID | Test | Prediction |
| --- | --- | --- |
| E46a | Measure the exact 8-bit lookup dot on the AVRs as a whole kernel (not from its parts), and check it matches q8_0 bit for bit | 25 to 27 cycles per weight on a 2,048-row matrix; identical integers. **Held:** 25.4 per weight + 2,597 per input table (26.7 on 2,048 rows), exact ([details](../experiments/e46/README.md)) |
| E46b | The planner: per matrix (not per layer) kernel and format for each CPU, minimizing cycles per token under a KL budget and the CPU's RAM / flash; output a plan file like Adaptive-Quantization's | on the ATmega328P: MULS for most matrices, compiled weights only where flash allows |
| E46c | Histogram-aware cost for compiled weights: cycles per matrix from its value histogram (zeros, powers of two, sums of two) | predicts the compiled cost of a matrix within 10 % |
| E46d | q3pi runs a mixed plan (per-matrix format and kernel) | confirms the predicted KL within the error budget's 6 % |

## Framebuffer techniques from Pip3D (E47)

Source: [Pip3D](https://github.com/pisppus/Pip3D), a 3D engine for the ESP32-S3 (see [how_others_do_it.md](how_others_do_it.md)). Its band renderer with double buffering is a streaming pattern for work that does not fit in fast memory.

| ID | Test | Prediction |
| --- | --- | --- |
| E47a | Weights larger than RAM: Qwen3-0.6B (639 MB) on the Pi Zero (512 MB). Measure ms/token with the plain mmap first. Then add `madvise(MADV_WILLNEED)` for layer L+1 at the start of layer L (or a readahead thread), so the SD card's DMA overlaps compute, as Pip3D sends one band while it draws the next | the plain mmap is I/O-bound (tens of seconds per token). Readahead gives up to 2x, limited by the SD card's read speed (about 20 to 40 MB/s) |
| E47b | RoPE with binary angles: the phase is `pos × freq` in uint32 fixed point (wrap-around mod 2π is free), the inverse frequencies are precomputed once, and sin/cos comes from a 256-entry table with interpolation or the current polynomial. Tiny test: cycles of `rope()` per token on the Pi Zero, before and after, and KL against the current engine | the `powf` calls are under 1 % of a token on the Pi Zero (about 11,500 per Gemma token). KL change under 1e-5 |
| E47c | ESP32-S3 q8_0 dot product with PIE (`ee.vmulas.s8.accx`, with fused loads as in Pip3D's `Rendering/Simd`). Needs a board | 1 to 2 cycles per weight from SRAM. From flash or PSRAM, memory bandwidth sets the speed |

## A larger model on the Pi Zero (E49)

The Zero's limit is memory: about 380 MB free, so Gemma 3 270M (290 MB at Q8) is the largest model that fits; Qwen3-0.6B is 639 MB at Q8. Sources to reuse: `../Adaptive-Quantization` (per-tensor SNR survey and planner) and `../Codebook-Quantization` (codebooks, Huffman-coded indices, streaming decode). Lossy, so it comes after the exact speed work (exact changes first, lossy ones last).

| ID | Test | Prediction |
| --- | --- | --- |
| E49a | Qwen3-0.6B at about 5 bits per weight on the Zero: a per-tensor 4/8-bit plan from `../Adaptive-Quantization`'s survey (every tensor measured at every level, P5-weighted SNR; the cheapest levels under a 380 MB budget; E43b showed weight statistics alone cannot pick them), against a k-means codebook (E26), against Codebook-Quantization's lossy codebooks. KL, task accuracy, and ms/token on the board (codebook decode costs cycles on a compute-bound CPU) | fits in about 380 MB; quality between NF4 and Q8; slower per weight than Q8 |
| E49b | Qwen3-0.6B at Q8 streamed: the part that does not fit read from the SD card each token, with readahead (E47a) | exact, but SD-bound: several seconds per token |

Note for E30: Codebook-Quantization's `GGUF_LOSSLESS.md` measured Q8_0 codes at 7.63 bits of entropy, about 4 % lossless headroom (Huffman). That predicts E30's 10 % to 20 % fails; it is not enough to fit a larger model.

## The Pi Zero's GPU (E50, branch `e50-qpu`)

The VideoCore IV's 12 QPUs are idle on a headless Zero. Details and resume notes: [experiments/e50](../experiments/e50/README.md).

| ID | Test | Prediction / result |
| --- | --- | --- |
| E50a | QPU compute works on this OS (KMS driver off, py-videocore + rpi-vcsm) | **works**: sgemm 8.0 GFLOPS against 0.0285 on the ARM11; QPU float add not bit-exact |
| E50b | QPU streaming read bandwidth | 1 to 2 GB/s. **Measured: 1.0 to 1.2 GB/s** on 12 QPUs (0.50 on one): a ceiling of about 5x to 6x per token |
| E50c | int8 matrix-vector kernel on the QPUs (uint8 w + 128, `mul24`, int32 block sums), scales on the ARM | bit-identical block integers; 0.3 to 0.5 s per token on Gemma with the full LM head. **Measured: exact** on random and real Gemma matrices; **1.1 GB/s** on a 10 MB matrix (the ceiling), but **1.3 ms per mailbox launch**: 2048x640 takes 2.6 ms against about 7 ms on the ARM. With 127 launches a token, about 0.4 to 0.7 s per token until the launch cost is removed |
| E50d | Weights in contiguous GPU-visible memory (larger CMA pool), ARM and QPUs in parallel, in q3pi | tokens identical to the ARM build. **Step 1, direct V3D launch (GPU_FFT's method): 1.3 ms → 0.09 to 0.24 ms**; 2048x640 in 1.1 ms. **The ARM's scale work measured at 0.36 to 0.48 s per token** (estimate 0.1 to 0.2): it now sets the speed, about 0.5 to 0.7 s per token |
| E50e | The scale step on the QPUs too: IEEE fp32 multiply and add (round to nearest even) from integer operations, fused into the matrix kernel | **Bit-identical** on random and real Gemma matrices with real scales; 2048x640 in **1.46 ms** (ARM about 7 ms); the loop must stay under the QPU instruction cache (about 512 instructions). Estimate: about 0.33 s per token, **about 3 tok/s exact** |
| E50f | The fused kernel in q3pi (`-DQ3_QPU`, `pi/q3qpu.h`): CMA memory through vcsm-cma, V3D launch, flagged rows on the ARM | **Tokens identical** to the ARM build; with `cma=320M` the whole model on the QPUs: **2.74 tok/s exact against 0.63 (4.35x)**, 139 of 139 tokens identical on 5 prompts. (gpu_mem=368 made the Pi unbootable; CMA replaced it) |

## Status at 2026-12-30 (after E61)

- **Exact speed on the Pi Zero is effectively done.** Gemma 3 270M: GPU build **4.47 tok/s** decode, 11 tok/s
  prompts; CPU build 0.65 tok/s; output identical to the x86 reference built without FMA. The GPU kernel is at
  about 80 % of the streaming ceiling (E54); what is left exact is worth 5–10 % or needs a second Zero. Clock
  changes are ruled out (the owner's decision).
- **E60:** `q3pi` is exact by default (`--cull` opt-in); wide inputs (activation scales spreading past the
  kernel's 64-bit window) are exact on the QPUs by exponent ranges (`experiments/e60`).
- **E61:** the Morse model (morsel G2, E59–E60) moved to `../morsel/pi_zero`; its engine work stays. Wide inputs
  are measured in the token models: Qwen3-0.6B (spread up to 15), Qwen3-1.7B (17), MiniCPM5-2B (16); Gemma
  never (10).
- **Open:** lossy options after the exact ones (`docs/lossy_options.md`: culling measured; 4-bit and E49a
  Qwen3-0.6B at ~5 bits not run), E47a / E49b (Qwen3-0.6B streamed, exact but slow), the Pi 3B and Pi 400
  measurements (no boards), and two Zeros (no second board).
- **The how-to** for running a model on a Pi Zero is the `README.md`, with details in `steps/`.

## Order of work

1. E24a, E24b, E24c, E24d: the tiny tests (done).
2. E25: FFN activation skipping (done: fails).
3. E26 with E27: multiply-free low-bit dot products (codebooks first, then cycle counts).
4. E28: error diffusion for 4-bit, then repeat the E22 mixed 4/8-bit allocation.
5. E29 and E30: small kernel and file-size tests.
6. E31: capability tests.
7. The 2000s and 2010s sweep: E38 and E39 first (one measurement each), then E33 and E34 (small engine changes), E32 and E40 with the Pi runs.

E47a and E47b run with the Pi Zero measurements.

Still open from E23: real Raspberry Pi Zero, 3B and 400 measurements (`pi/` is ready). Every board speed figure so far is an estimate.
