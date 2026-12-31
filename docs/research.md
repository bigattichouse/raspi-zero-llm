# The research behind q3pi: Quake-style math for small LLMs

This was the project's original README. The how-to for running a model on a Pi Zero is now the
[README](../README.md); this page is the research record it came from.

Can deliberately approximate math ("fast and close enough", in the spirit of Quake III's fast inverse square root) run a language model faster on modest hardware without changing what it says? This repository tests that idea on three models with a standalone C inference engine whose every math function is a switch.

**Summary of the final result: [docs/summary.md](summary.md).**

**Short answer:** yes for the transcendental functions (rsqrt, reciprocal, exp, GELU/SiLU, sin/cos): a bundle of approximations is indistinguishable from exact on every model tested, and cuts the time of those functions 2.2x on a CPU without SIMD. For multiplication, the Quake idea (a cheap seed plus correction steps) works numerically, but on real CPUs and GPUs the hardware's own instructions, or an exact table identity, win.

## Findings

| Question | Result | Detail |
| --- | --- | --- |
| Do approximate transcendental functions change the output? | A "free" bundle (hardware-estimate rsqrt/rcp + one Newton step, range-reduced cubic exp, sigmoid-form or table activation, Taylor sin/cos) gives KL 4e-9 to 4e-7 and 5/5 identical generations on all three models. | [math stages](math_stages.md) |
| How fast? | Time in those functions: 500 to 228 µs/token (scalar CPU), 169 to 130 µs/token (AVX2). They are about 14 % of prefill, so total prefill gains 7 % (scalar) and 2 % (AVX2). Decode is memory-bound and does not change. | `experiments/e5/`, CHANGELOG |
| How much error is allowed? | Model damage grows with the square of an operation's error and adds up across operations, over eight decades. The law predicted new results to within 0.66 to 0.83x before they ran. | [error law](../figures/error_law.svg) |
| The raw Quake seed, no Newton step? | Too crude: KL 0.04, top-1 92 %. One Newton step: KL 8e-5; two: at the noise floor. | spec §9 |
| Approximate multiplication? | One-step log multiply (Mitchell, L-Mul): KL 0.07 to 0.09. With 2 to 3 correction steps (iterative log multiplier): KL 1.5e-4 to 3.3e-6, close enough. | spec §10 (E7) |
| Does model size matter? | Not within a family: Qwen3 0.6B and 1.7B lose the same KL to each approximation; bigger models flip fewer top choices. | [scaling](scaling.md) |
| GPU? | Errors carry over unchanged. For speed, native GPU instructions match or beat the bit tricks; software wins only for sin/cos (2.3x at full accuracy). Lookup tables lose. Preliminary (shared GPU). | spec §11 (E9) |
| A CPU with no multiplier? | An exact quarter-square table multiplies int8 2.8x faster than the compiler's software routine; the log-domain approximations are slower in software. | [potato](potato.md) |
| With int8 weights and activations? | Block-32 W8A8 is at llama.cpp Q8_0 CPU quality (top-1 96 to 98 %); the free math bundle adds nothing measurable on top. | [potato](potato.md) |
| Tables plus a short calculation? | Table + polynomial exp and table-seeded rsqrt/rcp reach the noise floor on all three models. Interpolation tables need unbiased knots: removing the one-sided error cut KL 12x to 36x (predicted >= 10x). A ROM of common int8 activation x weight pairs does not pay: block quantization spreads codes over the full range. | [tables](tables.md) |
| Quake-style visibility culling for the LM head? | Scoring the best 20 to 30 % of the vocabulary by cluster makes Gemma decode 1.7x to 1.9x faster, at a cost between Q8_0 and Q4_0 (greedy outputs drift). Exact bounds do not work in 640 dimensions. | [vocab culling](vocab_culling.md) |
| Attention culling and level of detail? | int8 keys and values for context older than 128 tokens cost KL 2e-4 to 6e-4, 6x to 60x less than int8 everywhere; a score threshold drops 22 % to 36 % of attention terms near the noise floor; exact block bounds skip nothing. | [attention LOD](attention_lod.md) |
| Draft and verify (the DLSS idea)? | Qwen3-0.6B drafting for Qwen3-1.7B: acceptance 0.83 on the target's own answers, an estimated 1.5x faster decode on bandwidth-bound hardware. | [speculative](speculative.md) |
| What else could game engines teach? | Twenty-six techniques from mipmapping (1983) to Nanite (2021), each mapped to an LLM analogue and a status; visibility (BSP, PVS, raycasting, cluster culling) points to a vocabulary tree for the LM head and bounded attention. | [engine tricks](engine_tricks.md) |
| What does each small machine gain? | From fp16: a Pi Zero goes from no model to Gemma 3 270M, a Pi 400 from Qwen3-0.6B to 1.7B (+10 ARC, +12 HellaSwag). From 8-bit: same model, less KV memory. 4-bit costs 0 to 8 points but lets a 1 GB Pi run a larger, better model. | [before/after](before_after.md) |
| Does it change task accuracy? | No measurable change: ARC-Easy and HellaSwag (500 questions each) move by 0 to 0.6 points on all three models, every 95 % interval includes zero. On a 4 GB Pi the stack fits Qwen3-1.7B instead of 0.6B: +10 points ARC-Easy, +12 HellaSwag. | [tasks](tasks.md) |
| Does the error budget hold for the whole stack? | Yes: Q8_0 + int8 activations + int8 old KV + attention culling + table math, predicted by adding single-factor results, measured within 6 % on all three models (top-1 96.5 % to 97.8 %). | [potato](potato.md) |
| Ideas dismissed on paper (E24)? | Tested anyway. Compiled weights (each weight a constant in the code) are the fastest arithmetic on a CPU without a multiplier: 28.5 cycles/MAC on the ATtiny85 against 50 for quarter squares, but 55 bytes of flash per weight. CORDIC-family exp is accurate but exp is under 1 % of a token's cycles. Streaming weights from disk: 49x slower. | [E24](../experiments/e24/README.md), [next experiments](next_experiments.md) |
| Fastest arithmetic without a multiplier (E26, E46a)? | Lookup tables built per token: an exact 8-bit product table per input makes each weight one lookup and an add (25.4 cycles on an ATtiny85, bit-identical): 2x fewer cycles per token than quarter squares. 4-bit pairs through a table cost 13.5 cycles per weight, but no 4-bit format tested is good enough below 2B (k-means codebooks are no better than NF4). | [E46](../experiments/e46/README.md), [E26](../experiments/e26/README.md), [figure](../figures/cycles_per_weight.svg) |
| Can cheap statistics say which parts tolerate 4 bits (E43b)? | No: weight statistics rank the layers at Spearman ρ −0.37 at best; activation-weighted error is anti-correlated; depth predicts (ρ −0.87 without the last layer). Measure per part. | [E43](../experiments/e43/README.md) |
| How fast on a real Raspberry Pi Zero (E48)? | Gemma 3 270M runs at 0.25 tokens per second with the plain build (the 0.5–2 prediction failed) and 0.65 after four exact changes, with identical output: an ARMv6 SIMD dot product (SXTB16/SMLAD, from CMSIS-NN), software prefetch (the ARM11 has no hardware prefetcher), fp16 scales by bit operations instead of a 256 KB table, and two weight rows per pass. Culling the LM head to 60 % then gives 0.81 tokens per second with no answer changed in 45 prompts (1.03 at 30 %, where 7 of 40 answers change). The matrix kernel is 97.5 % of a token. | [E48](../experiments/e48/README.md), [pi/](../pi/README.md) |
| A fourth model, from another family (MiniCPM5-2B, E41)? | The stack holds: every level costs about the same KL as on Qwen3-1.7B (geometric mean ratio 0.90), except attention culling (2x). Its KV cache tolerates int8 everywhere (KL 1.4e-4, against 1.4e-2 on Qwen3-1.7B). Damage does not scale with depth across families. | [E41](../experiments/e41/README.md) |
| Skip near-zero FFN activations (E25)? | No: zeroing the smallest 25 % of the down-projection input already costs as much as Q8_0 weights (KL 2.5e-3 to 7.6e-3) for 8 % fewer FFN bytes. | [E25](../experiments/e25/README.md) |
| Does a crude approximation ever help? | It can lower perplexity, but only by acting as a softmax temperature: the exact model at temperature 1.3 lowers perplexity 30 %. Not a capability gain. | spec §9 |

## Layout

| Path | What |
| --- | --- |
| `pi/q3pi.c` | Portable potato engine (gemma3, qwen3, llama): Q8_0 weights memory-mapped, int8 activations |
| `spec/quake-llm.md` | BluePrint specification: requirements, every experiment and decision |
| `src/q3lm.c`, `src/q3math.h` | The engine (gemma3, qwen3) and all math levels, scalar and AVX2 |
| `src/q3bench.c` | Error and speed of each level on its own |
| `gpu/q3gpu.cu` | One-source HIP/CUDA benchmark of the levels and fused kernels |
| `potato/` | Integer multiply methods for CPUs without a multiplier, AVR cycle harness |
| `experiments/` | Designs, results, run scripts (`bake.py` runs robust designs with a cache) |
| `docs/`, `figures/` | Article material: stage-by-stage math, scaling, potato, tables, engine tricks, [how others do it](how_others_do_it.md), [references](references.md); formula and result figures |
| `tools/` | Tokenizing, HF check, figure generation, coefficient fitting |

## Reproduce

```sh
make                                              # q3lm, q3bench (needs OpenBLAS, glibc libmvec)
python3 -m venv --system-site-packages .venv && .venv/bin/pip install transformers safetensors matplotlib
.venv/bin/python tools/make_eval.py               # data/eval.ids, prompts.ids (gemma)
./q3lm --make-ref --threads 16                    # exact reference (1.9 GB, not in git)
Q3_rsqrt=hw1 Q3_exp=poly3 Q3_gelu=f16tab ./q3lm --threads 16 --gen   # any configuration
./q3lm --help                                     # factors and levels
```

Factors are set with `Q3_<factor>=<level>` (or the `ROBUST_`/`MORRIS_`/`SOBOL_`/`TAGUCHI_` prefixes used by the [robust](https://github.com/bigattichouse/robust) design-of-experiments tools). Other models: `tools/make_eval.py ../model/Qwen3-0.6B data/qwen3-0.6b`, then `--model`, `--eval`, `--prompts`, `--ref`. GPU: `make q3gpu-hip` or `make q3gpu-cuda CUDA_ARCH=sm_XX`. AVR: `potato/run_all.sh` (needs avr-gcc, simavr, avr-gdb).

## Limits

Three dense models up to 1.7B in two families; one 1.8k-token evaluation text plus a 1.1k-token held-out check; quality is measured against each model's exact output (KL, top-1, greedy generations), not on task benchmarks. GPU timings are from a shared GPU. Hybrid-attention models (Qwen3.5) are not tested yet.

## Support More of This Nonsense

I publish all sorts of garage-inventor and local model stuff @ https://medium.com/@bigattichouse/  - Come read my articles and help support this sort of silliness.

To support more of these shenanigans, buy me a [coffee](https://ko-fi.com/bigattichouse).
