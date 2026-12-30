# Lossy options (opt-in), after the exact routes

Plan as of 2026-12-30, branch `e55-lossy-options`. The exact build stays the default: GPU build 4.43 tok/s decode, 11.1 tok/s prompts; CPU build 0.61 / 1.5 (Pi Zero, Gemma 3 270M, tokens identical between the builds). Every option below would be a command-line or build switch, measured by KL against the fp32 model (`q3lm --dump-logits` + `q3pi --score`, as for E52) and by task accuracy, before it is offered.

## What is already there

| Option | Switch | Speed (GPU build) | Quality |
| --- | --- | --- | --- |
| Vocabulary culling | `--cull 0.6` | 4.43 → 4.83 tok/s | no answer changed in 45 prompts (CPU build, E48); the same tokens as the CPU build's cull |
| | `--cull 0.3` | faster (see below) | 33 of 40 answers identical (E48) |

**L2 measured (2026-12-30):** answers identical to the exact head on the 40 chat prompts x 64 tokens (x86, the same arithmetic), and the GPU build's decode on the Pi (5 prompts x 32):

| `--cull` | identical answers (of 40) | GPU decode | vs exact (4.43) |
| --- | --- | --- | --- |
| 0.6 (default when asked) | **40** | 4.87 tok/s | 1.10x |
| 0.5 | 38 | 5.09 tok/s | 1.15x |
| 0.4 | 36 | 5.41 tok/s | 1.22x |
| 0.3 | 31 | 5.67 tok/s | 1.28x |

`--cull 0.6` changed no answer here either (85 prompts without a change so far, with E48's 45). Below 0.6 every step costs answers.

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
