# Quake-Style Math in an LLM Forward Pass — BluePrint Specification

Status: COMPILED 2026-12-24. R1, R2, R6 pass.
Background: `../quake_style_llm_math_experiments.md` (function candidates and error metrics).

## 1. Purpose

Find out if approximate math functions ("Quake-style" tricks) can replace
exact libm functions in a transformer forward pass. Measure two things:

1. The change in model output (quality).
2. The change in time for each operation class (speed).

The weights do not change. Only the math functions change.

## 2. Glossary

| Term | Meaning |
|---|---|
| engine | The standalone C program `q3lm` that runs the gemma-3-270m-it forward pass. |
| reference run | An engine run with every factor at level `exact`. |
| factor | One math function that the engine can approximate. |
| level | One implementation of a factor (for example `exact`, `quake1`). |
| configuration | One level for each factor. |
| eval text | A fixed token sequence that the engine reads with teacher forcing. |
| chat prompts | Five fixed prompts for greedy generation. |
| op class | A group of operations that the engine times as one: `norm`, `attn_softmax`, `gelu`, `rope`, `matmul`, `other`. |
| NR step | One Newton-Raphson refinement iteration. |

## 3. Model facts (from `model/gemma-3-270M-it/config.json`)

- 18 layers, hidden 640, MLP 2048, 4 query heads, 1 KV head, head_dim 256.
- Layers 5, 11, 17 use full attention with RoPE base 1e6. Other layers use a sliding window of 512 with RoPE base 1e4.
- RMSNorm uses `x * rsqrt(mean(x^2) + 1e-6) * (1 + w)`.
- Each layer has input, post-attention, pre-FFN, and post-FFN norms, and q_norm and k_norm for each head.
- The engine multiplies embeddings by sqrt(640). The attention scale is 256^-0.5.
- MLP: `down(gelu_tanh(gate(x)) * up(x))`. The LM head uses the tied embedding matrix.
- Weights: bf16 safetensors. The engine converts them to fp32 at load. All arithmetic is fp32.

## 4. Factors and levels

| Factor | Used in | Levels |
|---|---|---|
| `rsqrt` | all RMSNorms | `exact` (1/sqrtf), `quake0` (0x5f3759df seed), `quake1`, `quake2` (1 or 2 NR steps), `hw0`, `hw1` (`rsqrtss` + 0 or 1 NR step) |
| `exp` | attention softmax | `exact` (expf), `schraudolph` (bit-linear), `poly3`, `poly5` (range-reduced 2^x) |
| `rcp` | 1/sum in softmax | `exact`, `seed0`, `seed1`, `seed2` (0x7ef311c3 seed + NR steps), `hw0`, `hw1` (`rcpss` + 0 or 1 NR step) |
| `gelu` | MLP activation | `exact` (tanhf), `pade3`, `pade7` (clamped Padé tanh), `sigexp` (x*sigmoid(2u) with the selected `exp`), `f16tab` (fp16 lookup table, the ggml CPU method) |
| `trig` | RoPE sin/cos tables | `exact`, `poly_hi` (Taylor 7/8), `poly_lo` (Taylor 3/4), after Cody-Waite quadrant reduction |
| `simd` | exp, gelu, trig | `scalar`, `avx2`. The AVX2 `exact` level uses glibc libmvec. |

The engine reads each factor from an environment variable: `Q3_<factor>`, else
`ROBUST_<factor>`, `MORRIS_<factor>`, `SOBOL_<factor>`, `TAGUCHI_<factor>`.

Note: the LM-head softmax affects sampling only. The engine always calculates
the metric logits and probabilities with exact math, so that the metric does not
measure itself.

## 5. Response metrics (one row per run)

Quality (teacher-forced eval text, compared with the stored reference run):
- `kl_mean`, `kl_p99`, `kl_max`: KL(reference || candidate) per token, in nats.
- `top1_agree`: fraction of positions where argmax is the same.
- `ppl`, `ppl_ratio`: perplexity of the eval text, and the ratio to the reference.
- `lp_maxabs`: maximum absolute log-probability difference.
- Noise floor: the exact configuration at 1 thread against the 16-thread reference gives `kl_mean` = 2.1e-9 (OpenBLAS summation order). A result below about 1e-8 is not different from exact.

Quality (greedy generation, 5 chat prompts, 64 new tokens each):
- `gen_first_div`: mean index of the first token that is different from the reference (64 = no difference).
- `gen_exact`: number of prompts with a fully identical output.

Speed:
- `ns_<opclass>`: nanoseconds per token for each op class (rdtsc, converted to ns).
- `ns_total`: nanoseconds per token for the full forward pass.
- Microbenchmark (separate program `q3bench`): ns per element and max/RMS/ULP error for each level, on normal(0,1), normal(0,4), and replayed activations.

## 6. Requirements

R1. The engine shall load `model.safetensors` (bf16) and run the gemma-3 forward pass in fp32.
  Verify: The reference run on the eval text gives `top1_agree >= 0.999` and `logit_maxabs <= 1e-2` against HF transformers fp32 logits.
  Result 2026-12-24: PASS. 224 positions, max abs 1.4e-4, KL 1.5e-11, top-1 1.000.

R2. When all factors are `exact`, the engine shall give the same logits in each run.
  Verify: Two reference runs at the same thread count. Expect: `lp_maxabs == 0`.
  Result 2026-12-24: PASS (0, and 5/5 generations identical).

R3. When a factor environment variable has a value that is not a level, the engine shall stop with exit code 2 and print the valid levels.

R4. The engine shall print one number to stdout when `--metric NAME` is given, and a JSON object with all metrics when `--all` is given.

R5. The engine shall time each op class with the CPU time-stamp counter, without changing the order of operations.

R6. The `scalar` and `avx2` paths of a level shall give results within the documented error of that level.
  Verify: `q3bench --check`. Expect: for each element, |avx2 - scalar| <= the larger max error of the two paths + 4 ulp of the value.
  Result 2026-12-24: PASS.

R7. The eval text shall contain prose, code, and a chat-format turn, with 1500 to 2500 tokens. The engine shall read it as token ids from `data/eval.ids`.
  Result: 1792 tokens, made by `tools/make_eval.py` with the HF tokenizer.

R8. The engine shall use one thread for the timed results. (Use `--threads N` only for fast quality sweeps.)

R9. The engine shall run single-token GEMV on one thread, so that greedy generation does not change with `--threads`.

## 7. Experiment plan (robust)

E1. Microbenchmarks: run `q3bench` for each factor and level. Plot error against ns/element.
E2. One factor at a time: each level of each factor, with the other factors `exact`. This gives the "cost" of each approximation alone.
E3. Morris screen (`robust screen`) over all factors, response `kl_mean`. This shows which factors have an effect and which interact (for example `exp` and `rcp` in softmax).
E4. Sobol (`robust funnel`) on the factors that remain after E3.
E5. Taguchi (L9/L27) for "fastest configuration with `top1_agree >= 0.99`". Confirm the result.
E6. Report: error-against-speed frontier for each op class, and a statement that answers the question "does fast-and-close-enough work?"
E7. Potato target: approximate multiply inside the dot products (factor `mul`). See section 10.

## 8. Layout

```
quake3-model/
  spec/quake-llm.md        this file
  src/q3math.h             all factor levels (scalar + AVX2)
  src/q3lm.c               engine (load, forward, metrics, generation)
  src/q3bench.c            microbenchmarks and R6 check
  tools/make_eval.py       eval text -> data/eval.ids (HF tokenizer)
  tools/fit_coeffs.py      exp2 polynomial fit -> src/q3coef.h
  tools/hf_ref.py          HF fp32 reference logits (venv) for R1
  data/                    eval.ids, prompts, reference logits
  experiments/             .space files, run scripts, results, reports
  CHANGELOG.md
  Makefile
```

## 9. Decisions

- E2 and E3 results (2026-12-24): KL is additive over factors. Over 58 Morris configurations, measured KL / sum of single-factor KL has log10 mean +0.004, standard deviation 0.03, worst +0.10. Each single-factor KL follows KL ~ (max error)^2. The Morris "interacting/nonlinear" flags come from the step from the noise floor to the crude levels, not from interaction.
- Thus E4 (Sobol) is not necessary. E5 becomes: choose the fastest level of each factor that fits a KL budget (separable), then confirm the full configuration with one run.
- Held-out check (data/heldout.txt, 1103 tokens): gelu=pade3 gives ppl_ratio 0.927 (eval text: 0.937). Control: the exact model with softmax temperature T gives ppl_ratio 0.900 at T=1.05 and 0.671 at T=1.3 on the same text. The instruction-tuned model is overconfident on plain text, so a perturbation that softens the output lowers perplexity. pade3 acts as a temperature of about 1.04; it is not a capability gain. Use KL and top-1 to judge "close enough", not perplexity alone.
- trig has mu* 0.18 (log10 KL), the smallest effect. Drop it from further screening; use poly_hi or poly_lo.

- The reference log-probabilities are stored in fp32 (`data/ref.lp32`, 1.9 GB, 1791 x 262144). fp16 storage was rejected: its resolution at log-probability -20 is 0.016, which is larger than the effects to measure.
- The eval text is tokenized with the HF tokenizer, not llama-tokenize, because HF is the R1 reference.

## 10. Planned factor: `mul` (logged 2026-12-24)

Goal: run a model on weak hardware ("a potato"): no FPU, soft-float, or no SIMD.
The transcendental factors (sections 4 to 7) can save at most about 14 % of
prefill time, because the dot products and matmuls use about 84 %. This
factor applies the Quake bit trick to the multiply in each dot product.

Principle: the bit pattern of an IEEE float is approximately a scaled and
shifted log2 of its value. Thus `bits(a) + bits(b) - 0x3F800000` is
approximately `bits(a * b)`. One integer add replaces one float multiply.

| Level | Method | Expected error per multiply |
|---|---|---|
| `exact` | fp32 multiply (FMA) | 0.5 ulp |
| `mitchell` | Mitchell (1962): add magnitude bits, XOR the signs | max 11.1 % relative, bias -3.8 % |
| `lmul` | L-Mul (Luo and Sun, 2024): Mitchell plus a constant mantissa correction | near bf16 multiply error |

Requirements (draft):
- R10. When `mul` is not `exact`, the engine shall use the approximate multiply in all dot products: projections, MLP, attention QK and PV, and the LM head.
- R11. The accumulation shall stay fp32 addition. Only the multiply changes.
- R12. The engine shall report the integer and float operation counts for each token, so that the speed on a target without an FPU can be estimated.

Result E7 (2026-12-24, 8 threads, all with --gen):
- The kernel check `mul=custom` (q3 kernel, exact multiply) gives KL 1.6e-9: the noise floor.
- mitchell, all sites: KL 9.0e-2, top-1 86.8 %. lmul, all sites: KL 6.5e-2, top-1 88.9 %.
- Each site alone (mitchell / lmul): proj 4.6e-2 / 3.7e-2, attn 2.6e-2 / 1.7e-2, ffmul 6.9e-3 / 7.8e-3, lmhead 1.3e-2 / 1.3e-2.
- The site KLs add up: mitchell sum 0.0905, measured all-sites 0.0902.
- mitchell in the LM head gives ppl_ratio 0.940: the -3.8 % bias shrinks the logits, which acts as temperature 1.04 (see section 9). lmul removes the bias (ppl_ratio 1.024).
- Conclusion: one-step log multiply is not close enough. It is like quake0 (no Newton step).
- Levels `ilm1`, `ilm2`, `ilm3`: the iterative logarithmic multiplier (Babic et al. 2011). Each step applies the basic block to the residual mantissas; this is the Newton step of the multiply. Per-multiply rms error (tools/mulerr.c): mitchell 5.0 %, lmul 3.2 %, ilm1 1.3 %, ilm2 0.18 %, ilm3 0.025 %.
- Pre-registered prediction from KL ~ rms^2 (anchor: lmul): ilm1 1.1e-2, ilm2 2.1e-4, ilm3 4e-6. Measured: 7.3e-3, 1.5e-4, 3.3e-6 (0.66 to 0.83 of the prediction). Top-1: 96.8 %, 99.4 %, 99.94 %.
- Conclusion: with 2 to 3 correction steps, log-domain multiply is close enough (ilm2 is 18x, ilm3 800x less KL than q8_0 weights).
- Speed: the float-form ILM in this engine models the quality only; it is 12x to 25x slower than FMA on x86. The speed case is for hardware with no multiplier (FPGA, custom low-power logic, minimal cores). Most small CPUs (for example Cortex-M0+) have an integer multiplier, and int8/int16 multiply-accumulate is the usual method there.

Expectation on this x86 CPU: slower than FMA (AVX2 does a fused multiply-add in one instruction). On x86 this experiment measures only quality. The speed claim needs a target without an FPU (for example RP2040 or Cortex-M0) or an operation-count model.

## 11. GPU test (E9, 2026-12-24, preliminary)

`gpu/q3gpu.cu` is one source for HIP and CUDA (`gpu/compat.h`). It measures each
level for error against a double reference, compute-bound throughput (32
evaluations for each thread), memory-bound throughput, and fused RMSNorm,
softmax, and GELU kernels at gemma-270m prefill shapes. `gpu/run_safe.sh` runs it
with nice, a time limit, and a 1 GB free-VRAM check.

First result (MI50, shared with another job at 100 % use; best of 4 runs,
spread up to 20x, so the times are not final):
- Errors on the GPU are the same as on the CPU for every software level.
- rsqrt, rcp: the native instructions (v_rsq_f32, v_rcp_f32) are as fast as the Quake seeds and have full accuracy. The software seeds do not win on this GPU.
- exp: native and poly3 are equal (4.3 ps). Schraudolph is 2x faster but has the quality cost from E2.
- GELU: the sigmoid rewrite with native exp (4.7 ps, error 5e-7) is faster than tanhf (6.8 ps). The fp16 table is 5x slower (32 ps): a gather from memory costs more than arithmetic on a GPU.
- sin/cos: poly_hi (6.3 ps, error 3.8e-7) is 2.3x faster than exact. The native instructions are faster (4.3 ps) but have error 1.7e-4 at angles to 1792 rad.
- Fused kernels are memory-bound: all levels give the same time within noise.
- Open: a clean run on an idle GPU, and a CUDA run (`make q3gpu-cuda CUDA_ARCH=sm_XX`).

## 12. Scaling across models (E10)

Question: do larger models tolerate the approximations (and weight quantization) better?

- The engine reads `config.json` and supports gemma3 and qwen3 (dense). Differences handled: embedding scale, norm weight (1 + w or w), post-norms, GQA (NKV < NH), sliding window, RoPE bases, activation, stop tokens, sharded safetensors, tied or separate LM head.
- New factor `silu` (qwen3 MLP): exact, sigexp (x * rcp(1 + exp(-x)) with the selected exp AND rcp levels), pade7, pade3 (0.5 x (1 + tanh(x/2))), f16tab. The gelu factor has no effect on qwen3; the silu factor has no effect on gemma3.
- Data for each model in `data/<model>/` (`tools/make_eval.py MODEL_DIR OUT_DIR`): the same texts, with the chat turns in the model's own template.
- R1 (2026-12-24): Qwen3-0.6B PASS: 220 positions, max logit difference 5.2e-5, KL 8.7e-12, top-1 1.000. Gemma regression after the change: bit-exact (lp_maxabs 0, 5/5 generations).
- Qwen3-0.6B E2 (32 configurations, 2026-12-24): each level is in the same class (free, close, costly) as on gemma-270m. KL ratio qwen/gemma: about 1 for rsqrt and rcp; 0.3 to 0.55 for exp, weight format, and multiply. The ILM ratio is constant (0.51 to 0.55) over 3 decades: the sensitivity of a model is one constant c_f for each factor. q4_0: KL 0.24 (gemma 0.78), top-1 75 %. The free bundle with silu=sigexp on poly3 exp and hw1 rcp: KL 3.5e-9, 5/5 generations.
- Finding: the rcp magic seed is valid only to about 1.6e38. In silu sigexp, 1 + e^88 is past that and gives NaN. Fix: clamp the exp argument to 80 (silu(-80) is about -1e-33).
- Limit: gemma and qwen differ in family and tokenizer as well as size. Qwen3-1.7B (same family and tokens as 0.6B) separates the size effect.
- Qwen3-1.7B E2 (32 configurations, R1 PASS: KL 5.8e-12): KL ratio 1.7B / 0.6B is 0.65 to 1.4 for every level (most 0.9 to 1.15). Within one family, a 3x larger model has the same KL for each approximation. Top-1 agreement rises with size at the same KL (q4_0: 75.0 % to 80.9 %; lmul: 90.4 % to 92.0 %): a more confident model flips fewer top choices. The 2x difference between gemma-270m and qwen3-0.6b is a family difference, not a size effect.
- The free bundle (hw1 rsqrt, hw1 rcp, poly3 exp, silu sigexp, poly_hi trig): KL 4.8e-9, top-1 100 %, 5/5 generations on Qwen3-1.7B.
- Table: `experiments/scaling_table.csv` (`tools/compare_models.py`).
- Models: gemma-3-270m-it, Qwen3-0.6B, Qwen3-1.7B (done). Qwen3.5 hybrids: not started. Qwen3.5 hybrids (linear attention) need more engine work.

## 13. Potato multiply (E11, 2026-12-24)

Cycles for one int8 x int8 -> int32 MAC, simavr, Timer1 at clk/1, (N=64 - N=32)/32.
The ATtiny85 build (no MUL) runs on the atmega328p core with data and stack moved to 0x100 / 0x8ff.
- ATtiny85: libgcc 144, quarter-square table 52 (exact), log tables 146.5, ILM k=0..3 207.5 to 393.7, shift-add 431.8.
- ATmega328P: MULS 22; the other methods are the same as on the ATtiny85 (no MUL in them), shift-add 132.5.
- Conclusion: without a multiplier, an exact identity with a table wins. The log-domain methods need variable shifts (a loop on AVR) and lose in software; they are hardware methods.
- E12 (factor aq: f32, q8b32, q8row on all matmul and LM-head inputs; attention stays fp32): block-32 int8 activations cost KL 1.5e-3 to 4.9e-3 (like Q8_0 weights); per-row scales cost 3.0e-2 to 7.4e-2. W8A8 (Q8_0 + q8b32): 2.8e-3 to 7.1e-3, about the sum of its parts. The free math bundle on top of W8A8 changes KL within noise. See docs/potato.md.

## 14. Table plus calculation (E13, 2026-12-24)

Levels: exp tab8p3, tab64p2; rsqrt tab1, rcp tab1; gelu/silu lin256, lin1024 (knots at f(x)) and lin256u, lin1024u (knots at f(x) - f''(x) h^2 / 12: zero mean error).
- Predictions (from KL ~ c e^2 with c from earlier levels): exp, rsqrt, rcp hybrids at the floor (held); lin1024 ~7e-11 and lin256 ~2e-8 (failed: measured 4e-8 to 1e-7 and 1e-5 to 2.4e-5, about 1000x more).
- Explanation tested with a second prediction: linear interpolation error is one-sided in each segment, so it does not average out. Unbiased knots would cut KL by >= 10x. Measured 12x to 36x on all three models; lin1024u at the floor (1.2e-9 to 8.8e-9).
- Rule: c in KL ~ c e^2 depends on the kind of error; a biased error has a much larger c than a scattered one.
- Activation-input histograms: GELU (gemma) |x| <= 8 for 99.997 %; SiLU (qwen) |x| <= 16 for 99.96 % to 99.97 %, max 273. Table ranges must be set from each model's histogram.
- int8 code histograms (block-32): nearly uniform; 90 % of MACs need about 30k of 65k pairs; a 64x64 common-pair ROM covers 27 % to 35 %. Same on all three models.
- See docs/tables.md.

## 15. Visibility culling of the LM head (E14, 2026-12-24)

Factor lmcull (off, b05, b10, b20, b30): score the clusters with the best centroid scores (1,024 k-means clusters, tools/vocab_clusters.py) up to the budget share of rows; truncate the other rows. Culled runs report reverse KL, captured mass, target_miss.
- Gemma 3 270M, 1 thread: decode 52.0 ms/token (full) -> 30.2 (b30, 1.72x) and 26.9 (b20, 1.93x). Quality b30: captured 99.63 %, reverse KL 9.3e-3, top-1 99.78 %, 3/5 generations; b20: 99.28 %, 1.4e-2, 99.61 %, 1/5.
- Failed predictions: exact cluster bounds scored 98.5 % of the vocabulary (radius 0.87 of the mean row norm in 640 dimensions); low-rank coarse screening ranked badly (flat spectrum); centroid and Gaussian tail estimates were worse than truncation (bias).
- Conclusion: a speed/quality dial between Q8_0 and Q4_0, not close enough for unchanged greedy output. See docs/vocab_culling.md.

## 16. Per-part precision and the potato engine (E15, E16, 2026-12-24)

E15 (factor Q3_WQ4: q4_0 for selected parts, q8_0 for the rest; Gemma 3 270M):
- Every single part at q4_0 adds KL >= 1.4e-2 (Q8_0 alone: 2.7e-3). Embedding/LM head: 0.145 for 2.5 bits saved (cheapest per bit). v_proj: 0.20 for 0.04 bits (most sensitive). Layers 3-13 are most sensitive, 14-16 least.
- Conclusion: at 270M, q4_0 has no cheap parts; Q8_0 everywhere is the practical floor. Data: experiments/e15/scan_gemma.txt.

E16 (pi/q3pi.c, tools/make_q3pi.py): a portable C99 decode engine with Q8_0 weights (mmap), W8A8, the portable table levels, and optional LM-head culling (vocabulary stored in cluster order, no second copy).
- Gemma 3 270M file: 289.7 MB. x86, 1 thread: 35.2 tok/s decode.
- Quality: generations equal to the exact model on 2-3 of 5 prompts; same class as q3lm with the same configuration (KL 6.9e-3).
- Qwen3-0.6B (639 MB): 15.2 tok/s on 1 x86 core, 4/5 answers identical to exact. Qwen3-1.7B (1,838 MB): 5.7 tok/s, 4/5 identical.
- Pre-registered predictions: Pi Zero v1.1 (Gemma 270M) 0.5-2 tok/s, ~1.5x with cull 0.3; Pi 3 Model B (Gemma 270M) 2-4 tok/s full, 3-6 with cull 0.3; Pi 400 (Qwen3-1.7B) 1.5-2.5 tok/s.

## 17. Attention culling and KV level of detail (E17, E18, 2026-12-24)

Factors attcull (off, t20, t16, t12, t8, t4: drop keys with score < max - T) and kvq (off, q8old, q8all, q4old, q4all; "old" = more than 128 positions before the query). Q3_ATTBOUND=1: exact 64-key block-bound analysis.
- attcull t12: 22 % to 36 % of keys dropped at KL 4e-7 to 1.2e-6; t8: 64 % to 80 % at about 1e-3. Prediction (t12: > 80 % at the floor) failed.
- Exact block bounds: 0 % of keys skippable on all three models (prediction < 20 %).
- kvq q8old: KL 1.7e-4 to 6.0e-4; q8all: 1.1e-3 to 1.4e-2 (6x to 60x more); q4old: 4e-2 to 9e-2; q4all: 0.26 to 2.4.
- Conclusion: precision of recent context matters, precision of old context does not (level of detail). See docs/attention_lod.md.

## 18. Draft and verify (E19, 2026-12-24)

Qwen3-0.6B as draft for Qwen3-1.7B (same tokenizer). Acceptance alpha: 0.674 on the eval text, 0.827 on the target's own greedy answers. Bandwidth-bound speedup estimate E*B_t/(B_t + K*B_d) with Q8_0 sizes: 1.26x (K=2) and 1.51x (K=3). Prompt lookup accepts 1.6 % to 9.7 % of positions on the eval text. Prediction (alpha 0.7-0.8, 1.2x-1.4x): alpha slightly lower on the eval text, speedup inside the range. See docs/speculative.md.
- E19b, implemented in pi/q3pi.c (--draft, --k; matmul_n reads each weight row once for K+1 positions): outputs bit-identical to the model alone (K = 2, 3, 4; 1 and 8 threads); accepted 1.93 per step at K = 3. Decode slower on x86: 5.40 -> 3.70 tok/s (1 thread), 14.73 -> 12.24 (8 threads). The q3pi int8 kernel is compute-bound; the gain needs a SIMD int8 dot product that makes memory the limit.

## 19. The whole potato stack (E20, 2026-12-24)

- Taguchi L27 (experiments/e20/potato.tgu): wq, aq, lmcull, kvq, attcull, math (exact / hybrid / crude) on Gemma 3 270M and Qwen3-0.6B. Quality main effects (log10 top-1 disagreement): wq > math > aq ~ lmcull > kvq ~ attcull on both. Cost main effects are aliased (multiplicative bytes; two-factor interactions alias in L27); cost is computed exactly. Pareto knee: Q8_0 weights.
- Confirmation of the additive error budget on the full stack (q8_0, q8b32, kvq q8old, attcull t12, hybrid math): predicted / measured KL 7.24e-3 / 7.10e-3 (Gemma), 3.44e-3 / 3.43e-3 (Qwen3-0.6B), 3.56e-3 / 3.35e-3 (Qwen3-1.7B): ratio 0.94 to 1.00.
- LM-head culling at 30 % on Qwen3: captured mass 95.4 % to 97.1 %, 0/5 generations; not worth it there.

## 20. Task accuracy (E21, 2026-12-24)

q3lm --score (summed log-likelihood of continuations). 500 ARC-Easy (acc) and 500 HellaSwag (acc_norm) questions, seed 7. Potato stack (q8_0, q8b32, kvq q8old, attcull t12, hybrid math) against exact: changes +0.0 / -0.4 (Gemma 3 270M), -0.4 / -0.6 (Qwen3-0.6B), -0.6 / +0.0 (Qwen3-1.7B) points; every 95 % bootstrap interval includes zero; same answer on 95 % to 98 % of questions. See docs/tasks.md.

## 21. Mixed 4/8-bit from the error budget (E22, 2026-12-24)

Qwen3-1.7B, q8_0 base, one part at q4_0 at a time (embedding, 28 layers, 7 matrix types): every layer adds KL 1.6e-3 to 2.6e-2 (layers 21-26 cheapest; layers 2, 27 and the embedding most expensive per bit). Under a KL budget of 4e-3 only layer 24 fits: 1.014x the parameters of q8_0. Prediction (40-60 % of weights at 4-bit, 1.25-1.4x) failed. The error budget itself held: confirmation KL 3.18e-3 against 3.18e-3 predicted; the additive model predicts 0.201 for all parts at q4_0 (measured 0.218).
Greedy curve (q4_0): 1.2x at KL 0.033, 1.3x at 0.055, 1.5x at 0.106.
Better 4-bit formats, all weights (KL / top-1): q4_0 0.218 / 80.9 %, q4s (searched scale) 0.206 / 82.4 %, q4_1 (asymmetric, 5 bits) 0.350 / 76.4 %, NF4 (QLoRA codebook, Dettmers et al. 2023) 0.158 / 83.0 %. Predictions (q4s 1.5-2x better, q4_1 2-3x better) failed; NF4 (1.3-2x) held at the low end (1.4x).
Conclusion: for models of 1.7B and smaller, simple block 4-bit formats cannot give 1.5x the parameters of q8_0 near the noise floor; importance-weighted methods would be next.

## 22. Before and after by machine and format (E21b, E23, 2026-12-25)

Task accuracy (500 ARC-Easy / 500 HellaSwag) for q8_0, q4_0, nf4 weights on three models: q8_0 within noise everywhere (<= 0.6 points); q4_0 -1.2 to -6.8; nf4 0.0 to -7.8 (better than q4_0 on Qwen3, worse on Gemma ARC). Table by machine (Pi Zero, Pi 3B, Pi 400) and starting format (fp16, q8_0, nf4): docs/before_after.md. Speeds in it are estimates. The Qwen3-1.7B mix run was dropped (its KL, 3.2e-3, is known from E22).

## 23. Tiny tests of dismissed ideas (E24, 2026-12-27)

Metric on the simulated CPUs from here on: cycles per token = measured cycles per operation x operations per token (`experiments/e24/cycles_per_token.py`). Results: `experiments/e24/README.md`. Plan for E24 to E40: `docs/next_experiments.md`.

- E24a exp without multiplies (prediction: equal accuracy at 24 steps, slower than an int16 table): held. Shift-add (20 steps) max rel. error 1.1e-6, 2,151 cycles on the ATtiny85 against 3,815 for the float table and 1,620 for an int16 table (5.3e-5, biased); CORDIC 5,340. All exp versions are 0.1 % to 1 % of a token's cycles: no change to the stack.
- E24b weights streamed from storage (prediction: s/token = bytes / disk speed): held. Qwen3-1.7B, MemoryMax 1 GB: 13,977 ms/token against 282 in RAM. Dropped.
- E24c compiled weights (prediction: 3x to 6x larger, slower): size held (12.4x on x86, 55 bytes per weight on the ATtiny85), speed failed. ATtiny85 -O2: 28.5 cycles/MAC against 50.0 (quarter squares) and 151.3 (libgcc); ATmega328P: 15.9 against 21.0 (MULS); x86: 1.04x. Zero weights 0.8 % to 1.0 %. Follow-up E24d: weights as +-2^a +-2^b in one byte.
- E24d weights as +-2^a +- 2^b (factor wq levels pot1, pot2): pot2 KL 1.1e-2 to 3.0e-2 (10x q8_0), pot1 0.47 to 1.37; 49.4 cycles/MAC on both AVRs, a tie with quarter squares. Fails.

## 24. FFN activation skipping (E25) and MiniCPM5-2B (E41), 2026-12-27

- Factor ffcull (levels dNN, gNN): per token, zero the fraction NN of FFN matmul inputs with the smallest magnitude (oracle selection). d25: KL 2.5e-3 to 7.6e-3; d50: 3.6e-2 to 7.5e-2; g25: 2.4e-2 to 6.2e-2. Prediction (KL <= 1e-4 at d25) failed. Not in the stack. `experiments/e25/`.
- Architecture llama (q3lm, q3pi): the qwen3 path without q/k norm, all layers global, untied LM head; q3pi header flags (bit 0 gemma3, bit 1 no q/k norm, bit 2 untied). MiniCPM5-2B: R1 PASS (logit max diff 6.8e-5, KL 6.8e-12, top-1 1.0). E41 runs the E2 subset, E12 and E17 designs; predictions in `experiments/e41/predictions.txt`.
- E26 codebook weights (wq levels vq2, vq2m, vq4): KL vq2 0.601 / 0.195 / 0.274 (Gemma / Qwen3-0.6B / 1.7B) against nf4 0.555 / 0.189 / 0.158; vq2m 0.563 / 0.192 / 0.249; vq4 6 to 14 (broken). Predictions failed (vq2 0.5x to 0.8x nf4; vq2m 1.3x to 2x below nf4). AVR lookup-table dot: 25 cycles per pair + 9,200 cycles per table (ATtiny85): 13.5 cycles per weight, 3.6x quarter squares, 1.5x MULS. `experiments/e26/`.
- E43b: weight statistics do not predict the E22 per-selector q4_0 KL (layers ρ −0.27 to −0.42, types +0.07 to +0.46); activation-weighted output error is anti-correlated across layers (−0.83 without L27); layer index ρ −0.87. q3lm `Q3_ACTSTAT=FILE` writes per-column E[x²] of each matmul input and of the residual. `experiments/e43/`.
- E46a exact 8-bit lookup matvec (a 256-entry product table per input, built by additions): 25.4 cycles per weight + 2,597 per table on the ATtiny85 and ATmega328P, bit-identical to the C multiply (156.9 / 22.4) and quarter squares (51.3). Qwen3-1.7B on the ATtiny85: 43.9 G cycles per token against 86.0 G. `experiments/e46/`.
- E41 MiniCPM5-2B vs Qwen3-1.7B, same run IDs: KL ratio geometric mean 0.90 (E2 subset, 16 levels, 0.18 to 2.27), 0.47 (E12), 2.3 (E17 attention culling), 0.04 (E17 KV: q8all 1.4e-4 against 1.4e-2; q4all 3.8e-2 against 1.51). Predictions 1 (1.5x by depth) and 2 (no q/k norm costs 2x to 5x more on W8A8 and KV) failed. `experiments/e41/`.
