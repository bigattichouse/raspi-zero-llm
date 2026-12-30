# Lossy options (opt-in), after the exact routes

Plan as of 2026-12-30, branch `e55-lossy-options`. The exact build stays the default: GPU build 4.43 tok/s decode, 11.1 tok/s prompts; CPU build 0.61 / 1.5 (Pi Zero, Gemma 3 270M, tokens identical between the builds). Every option below would be a command-line or build switch, measured by KL against the fp32 model (`q3lm --dump-logits` + `q3pi --score`, as for E52) and by task accuracy, before it is offered.

## What is already there

| Option | Switch | Speed (GPU build) | Quality |
| --- | --- | --- | --- |
| Vocabulary culling | `--cull 0.6` | 4.43 → 4.87 tok/s | 1 of 40 chat answers changed (E58); no change in E48's 45 prompts; the same tokens as the CPU build's cull |
| | `--cull 0.3` | faster (see below) | 33 of 40 answers identical (E48) |

**L2 measured (2026-12-30, E58, the Pi's arithmetic).** Four levels per option (`tools/lossy_eval.py`): the
fp32 probability mass the culled head keeps (1,792-token text, every 8th position), top-1 against fp32,
answers identical to the exact head (40 chat prompts × 64 tokens), and task accuracy (ARC-Easy and HellaSwag,
500 items each, log-likelihood scoring; paired difference with a 95 % bootstrap interval). x86 build with
`-ffp-contract=off`, which is bit-identical to the Pi (the changed 0.6 answer below was rerun on the Pi's GPU
build: the same tokens). Decode: GPU build on the Pi, 5 prompts × 32.

| `--cull` | fp32 mass kept (min) | top-1 | answers identical | ARC-Easy | HellaSwag | GPU decode | Band |
| --- | --- | --- | --- | --- | --- | --- | --- |
| exact | 100 % | 95.5 % | 40 / 40 | 53.4 % | 37.8 % | 4.43 tok/s | reference |
| 0.6 | 99.98 % (98.3 %) | 95.5 % | **39 / 40** | +0.2 (−0.6 to +1.0) | −0.6 (−1.4 to +0.0) | 4.87 (1.10x) | small |
| 0.5 | 99.95 % (97.5 %) | 95.5 % | 39 / 40 | −0.8 (−2.0 to +0.4) | −0.6 (−1.8 to +0.4) | 5.09 (1.15x) | small |
| 0.4 | 99.42 % (0.03 %) | 95.1 % | 37 / 40 | −1.4 (−3.0 to +0.0) | −1.6 (−3.4 to +0.2) | 5.41 (1.22x) | costly |
| 0.3 | 99.18 % (0.03 %) | 95.1 % | 31 / 40 | −2.0 (−4.0 to +0.0) | **−3.8 (−6.6 to −1.0)** | 5.67 (1.28x) | costly |

Bands: **small** = no task change outside its interval and at most 1 answer of 40 changed; **costly** = a
task loss at or beyond the edge of its interval, or several answers changed. From 0.4 down, some positions
keep almost none of the fp32 mass (minimum 0.03 %): the culled clusters sometimes miss the right token
entirely.

**Correction:** before E58, `--cull 0.6` was reported as changing no answer (85 prompts). With the Pi's
arithmetic it changes 1 of the 40 chat prompts, and the change is a real error: "How do I reverse a string in
Python?" ends in `return input_string[::-1]` with the exact head and in `return input_string.zfill(...` with
`--cull 0.6`. (The earlier 40 of 40 came from an x86 build with FMA contraction, a slightly different
arithmetic.) `--cull 0.6` stays a reasonable opt-in, not a free one.

## Measured, does not work

- **4-bit LM head, plain or certified** (E55a, tiny test, 59 real head inputs): the 4-bit errors reach 8.8 logits (the top-1 / top-2 margin: median 8.4, minimum 0.24). A certified pass (4-bit scores + a per-row error bound, exact rescoring of every row that could win) would still rescore 65 % (L2 bound) to 97 % (max bound) of the 262,144 rows. Dropped.
- **Plain 4-bit layers** (earlier work): Qwen3-1.7B with only the FFN at q4_0 adds KL 0.11 (the whole Q8 stack: about 0.008); "simple 4-bit is too crude for models of 1.7B and smaller (2 to 8 task points)" (`summary.md`); codebooks are no better than NF4 (E26).

## L1 measured: fewer bits per weight, plain rounding (2026-12-30)

`experiments/e50/requant_ffn.py` copies the `.q3pi` with chosen matrix types re-quantized from the HF weights at fewer bits, inside the Q8_0 container (values in [-L, L], d = amax / L; the same rounding as `make_q3pi.py`). Control: at 8 bits it reproduces the original file byte for byte. KL against the fp32 model (`data/eval.ids`, every 8th of 1,792 positions, E52 arithmetic):

| Weights | KL mean | KL p99 | top-1 |
| --- | --- | --- | --- |
| Q8 everywhere (the default) | 7.6e-3 | 0.057 | 93.8 % |
| FFN at 6 bits | 2.6e-2 (3.4x) | 0.19 | 91.5 % |
| every layer matrix at 6 bits | 4.5e-2 (6x) | 0.32 | 89.7 % |
| FFN at 5 bits | 0.104 (14x) | 0.89 | 82.6 % |
| FFN at 4 bits | 0.472 (62x) | 2.86 | 69.2 % |

(These rows come from the x86 build with default FMA contraction; the ratios compare like with like. The Pi's own Q8 number is 8.09e-3: see the E58 correction in `gpu_next_steps.md`.)

Gemma 3 270M does not tolerate plain rounding below 8 bits: even 6-bit FFN weights (about 1.1x faster) triple the KL. Fewer bits are worth building only if a smarter rounding (L3 GPTQ-style, L4 AWQ) brings them much closer to Q8. The first test of each is one KL number with this tool.

## Candidates, smallest loss first

| ID | Option | Where it comes from | Expected speed | Expected loss | First test |
| --- | --- | --- | --- | --- | --- |
| L1 | **6-bit or 5-bit weights for the FFN only** (measured above: too lossy with plain rounding) (Q6_K-like blocks; the head and attention stay Q8) | llama.cpp's Q6_K / Q5_K; E22: the FFN tolerates low bits 2.6x better per weight than attention | FFN is 3 of 7 matrices per layer: about 22 % fewer bytes per token → maybe 1.1x decode | small (Q6 is usually near Q8) | KL with q3lm's mixed levels, per matrix type |
| L2 | **Culling at other fractions with the GPU argmax** | E48, E51j | 0.6 → 0.4: perhaps 4.83 → 5.2 tok/s | measured answers per fraction | answer agreement on the 40 chat prompts |
| L3 | **GPTQ-style error-diffusion rounding for 4-bit FFN** | Floyd–Steinberg (1976); GPTQ (E28, never run) | FFN at 4 bits: about 33 % fewer bytes → maybe 1.2x | unknown: the test is whether it brings 4-bit KL near Q8 | KL on x86 for one layer type |
| L4 | **AWQ-scaled 4-bit FFN** (per-channel scales folded into the preceding norm and up projection) | TinyChatEngine (MIT Han Lab) | as L3 | unknown | as L3 |
| L5 | **int8 keys and values for old context** | level of detail (E-series; KL 2e-4 to 6e-4) | memory, not speed (KV cache is small at these contexts) | small | already measured; only useful for long contexts |

L1 and L2 are cheap to try; L3 and L4 are research steps whose first test is one KL number each.
