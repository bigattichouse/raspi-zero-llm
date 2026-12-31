# Changelog

All notable changes to this project are in this file.
The format is [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Specification `spec/quake-llm.md`: factors, levels, metrics, requirements R1-R9, experiment plan E1-E6.
- Engine `q3lm`: gemma-3-270m-it forward pass in fp32 from bf16 safetensors, with runtime factor selection from `Q3_`/`ROBUST_`/`MORRIS_`/`SOBOL_`/`TAGUCHI_`/`OFAT_`/`GRID_` variables.
- Math library `src/q3math.h`: scalar and AVX2 levels for rsqrt, rcp, exp, gelu, and sin/cos.
- Microbenchmark `q3bench`: error and ns/element for each level, R6 check.
- `tools/fit_coeffs.py`: near-minimax fit of the 2^f polynomials (Lawson algorithm).
- `tools/hf_ref.py`: R1 check against HF transformers fp32.
- `experiments/bake.py`: runs robust design CSVs, with a result cache.

- Factor `wq` (weight format: f32, q8_0, q4_0) with ggml block quantization at load, for the E8 comparison.
- E2 (one factor at a time), E3 (Morris screen), and E8 (weight format x math) results in `experiments/`.
- Held-out eval text `data/heldout.txt` (1103 tokens) to check the perplexity changes of E2. Result: the pade3 perplexity drop (7 %) repeats, but softmax temperature 1.04 gives the same drop. It is a calibration effect, not a gain (spec section 9).
- `figures/formulas/*.svg`: one figure for each section of the math, with measured errors (`tools/make_formula_svgs.py`).
- `docs/math_stages.md`: each stage of the forward pass, with one sentence on what its formula does.
- Spec section 9: KL is additive over factors; Sobol (E4) is not necessary.
- Spec section 10 and experiment E7: planned factor `mul` (Mitchell and L-Mul multiply in the dot products) for hardware without an FPU.

- E5 timing (single thread, pinned, interleaved, 2 repetitions): the free bundle cuts the time of the approximated operations from 500 to 228 us/token on the scalar path and from 169 to 130 us/token on AVX2, with KL 4e-7 and 5/5 identical generations. Total prefill changes by -7 % (scalar) and -2 % (AVX2), but background load moves the total by up to 6 %. Decode does not change (memory-bound).
- `gpu/q3gpu.cu`, `gpu/compat.h`, `gpu/run_safe.sh`: one-source HIP/CUDA benchmark of all levels and fused kernels (E9). Make targets `q3gpu-hip`, `q3gpu-cuda`.
- E9 preliminary MI50 results (shared GPU), spec section 11.

- Factor `mul` (exact, custom, mitchell, lmul) with sites proj, attn, ffmul, lmhead (`Q3_MUL_SITES`), q3 AVX2 matmul kernel, and E7 results: KL 0.065 to 0.09 on all sites; site KLs add up. Spec section 10.

- Levels `ilm1`, `ilm2`, `ilm3` (iterative logarithmic multiplier) and `tools/mulerr.c`. Pre-registered KL predictions held to 0.66 to 0.83; ilm3 on every multiply gives KL 3.3e-6, top-1 99.94 %.

- The engine reads `config.json`: gemma3 and qwen3 (GQA, sharded weights, separate LM head). Factor `silu` with the sigexp level on the exp and rcp levels. Qwen3-0.6B passes R1. Spec section 12.
- `tools/make_eval.py`, `tools/hf_ref.py`, `tools/decode.py` take the model directory; `experiments/bake.py --model NAME`.

- Qwen3-0.6B E2 results (`experiments/q06_e2_*`): same classes as gemma-270m; matmul-side factors about 2x more tolerant, norm-side factors equal.

- Qwen3-1.7B E2 results and `tools/compare_models.py`: within one family, KL per approximation does not change with size (0.6B to 1.7B); top-1 agreement rises.
- `potato/`: integer multiply methods for CPUs with no multiplier (shift-and-add, quarter-square table, log/antilog tables, integer ILM), exhaustive int8 test, AVR build (`tools/potato_tables.py`).

- `potato/measure.sh`, `potato/run_all.sh`: cycles per int8 MAC on ATtiny85 (no multiplier) and ATmega328P in simavr. Quarter-square table: 52 cycles, exact, 2.8x faster than libgcc (144); the log-domain methods are slower than libgcc in software. `docs/potato.md`.

- Factor `aq` (f32, q8b32, q8row): int8 activations at every matmul and LM-head input. E12 on three models: block-32 W8A8 is at llama.cpp Q8_0 CPU quality; the free math bundle adds nothing measurable on top; per-row scales are 10x to 30x worse.

- Hybrid levels (E13): exp tab8p3/tab64p2, rsqrt/rcp tab1, gelu/silu lin256/lin1024 and unbiased lin256u/lin1024u. Unbiasing the interpolation knots cut KL 12x to 36x (pre-registered >= 10x). Code and activation histograms (`tools/code_histograms.py`, `tools/act_hit_rates.py`). `docs/tables.md`.

- `docs/engine_tricks.md`: game-engine speedups from mipmapping (1983) to Nanite (2021), including Doom, Quake, Crash Bandicoot, Half-Life 2, CryEngine 1 to 3, Halo 3, Killzone 2, id Tech 5, AC Unity, SVGF, DLSS, with LLM analogues, status, sources, and a raycasting section.

- `docs/references.md`: sources for every method used, with cross-checks (fast inverse square root error matches Lomont's 1.7513e-3).

- Factor `lmcull` (E14): culled LM head by vocabulary clusters. Gemma decode 1.72x (b30) to 1.93x (b20) faster at reverse KL 9.3e-3 to 1.4e-2; greedy outputs drift. Exact bounds and low-rank screening failed. `docs/vocab_culling.md`, `tools/vocab_clusters.py`, `tools/vocab_tree.py`, `tools/vocab_mip.py`.

- Q3_WQ4 per-part q4_0 overrides and `weight_bits` in the report; E15 scan: no part of Gemma 3 270M is cheap at q4_0.
- `pi/q3pi.c`, `pi/README.md`, `tools/make_q3pi.py`: portable potato engine (Q8_0 mmap, W8A8, table math, LM-head culling); 35 tok/s on one x86 core, 290 MB.

- Factors `attcull` and `kvq` and the Q3_ATTBOUND analysis (E17, E18): int8 keys and values for old context cost 6x to 60x less KL than for all context; threshold culling drops 22 % to 36 % of attention terms near the noise floor; exact block bounds skip nothing. `docs/attention_lod.md`.

- E19 speculative-decoding analysis (`tools/spec_decode.py`, `docs/speculative.md`): Qwen3-0.6B drafting for Qwen3-1.7B, alpha 0.83 on the target's own answers, estimated 1.5x bandwidth-bound decode.

- `pi/q3pi.c --draft --k`: lossless draft and verify (two models in one process, batched verify with one read of each weight row). Output identical to the model alone; slower on x86 because the int8 kernel is compute-bound.
- `docs/references.md`: sources for speculative decoding, prompt lookup, KIVI, the Gemma 3 report, quarter squares, AVR MUL timing, Pi bandwidth, and the tools.

- q3pi: SIMD int8 dot product (AVX2, ARM sdot, NEON, scalar; exact) and a batched LM head in the verify step. Static builds: `q3pi-armv6` (Pi Zero), `q3pi-aarch64` (A72: Pi 4 / 400), `q3pi-aarch64-dotprod` (A76: Pi 5).

- E20: Taguchi L27 over the potato settings (`experiments/e20/`), Pareto fronts, and confirmation that the additive error budget predicts the full potato stack within 6 % on three models.

- `q3lm --score`, `tools/make_tasks.py`, `tools/task_eval.py`: task benchmark (E21). The potato stack changes ARC-Easy and HellaSwag accuracy by 0 to 0.6 points on three models; all intervals include zero. `docs/tasks.md`.

- E22: per-part q4_0 scan of Qwen3-1.7B and error-budget allocation (1.014x params over q8_0 at KL 4e-3; prediction exact). Weight formats `q4s`, `q4_1`, `nf4`; NF4 is best (KL 0.158 vs 0.218 for q4_0) but not close enough for 1.5x over q8_0.

- E21b/E23: task accuracy of q8_0, q4_0, nf4 on three models and `docs/before_after.md` (each Pi, each starting format: the model that fits, measured accuracy, estimated speed); `tools/before_after.py`.

- E24 (`experiments/e24/`): tiny tests of three dismissed ideas. Shift-add and CORDIC exp without multiplies (accuracy, x86 ns, AVR cycles); weights streamed from storage under a cgroup memory limit (49x slower); compiled weights on x86 and AVR (28.5 cycles/MAC on the ATtiny85, 55 bytes per weight). Spec section 23.
- `experiments/e24/cycles_per_token.py`: cycles per token for the simulated AVRs from measured per-operation cycles and the .q3pi shapes.
- `docs/next_experiments.md`: plan for E24 to E41 (1970s to 2010s techniques, MiniCPM5-2B).
- Weight formats `pot1`, `pot2` (factor `wq`, E24d) and factor `ffcull` (E25: zero the smallest FFN inputs per token); results in `experiments/e24d/`, `experiments/e25/`.
- Weight formats `vq2`, `vq2m`, `vq4` (E26: k-means codebooks per tensor) and the AVR lookup-table dot products (`experiments/e26/avr_lut.c`, `experiments/e46/avr_lut8.c`): 4-bit pairs at 13.5 cycles per weight, exact 8-bit at 25.4 cycles per weight plus 2,597 per input table, bit-identical.
- `Q3_ACTSTAT=FILE` in `q3lm` (E43b): per-column E[x²] of every matmul input and of the residual stream, per layer.
- `tools/make_cycles_fig.py` → `figures/cycles_per_weight.svg`: cycles per weight of every multiply method on the AVRs.
- `docs/how_others_do_it.md`: how other projects solve very small hardware, credited, with what this project took from each.
- E41 (`experiments/e41/`): MiniCPM5-2B against Qwen3-1.7B on the same designs; plain-language update in `docs/summary.md` and `docs/before_after.md`.
- Architecture `llama` in `q3lm` and `q3pi` (MiniCPM5-2B): no q/k norm, untied LM head; `.q3pi` header flags; data in `data/minicpm5-2b/` (R1 PASS).
- First real-board run (E48, `experiments/e48/`): Raspberry Pi Zero W, Gemma 3 270M, 0.25 tok/s with the plain build; `armv6_dot.c` kernel benchmark (plain, SXTB16/SMLAD, two accumulators, PLD prefetch).
- `pi/flash_sd.sh`: writes a prepared Raspberry Pi OS image to a USB-attached SD card (USB-only, unmounted, typed confirmation, full read-back check). `pi/README.md`: Pi Zero USB Ethernet gadget setup (cloud-init, fixed MACs, host in NetworkManager shared mode).
- `data/chat40.txt`, `data/chat40.ids`: 40 more Gemma chat prompts for answer-change counts (culling sweep, E48).
- E50 (branch `e50-qpu`, `experiments/e50/`): the Pi Zero's VideoCore IV QPUs for compute. py-videocore sgemm 8.0 GFLOPS (ARM11 numpy 0.0285); `qpu_bw.py` streaming read 1.0-1.2 GB/s on 12 QPUs. Notes for resuming the work, including the Pi's GPU configuration.
- `q3pi`: a clear error for a token id outside the vocabulary (ids made for another model used to crash it), and for unknown header flags (E61).
- `README.md` is now the step-by-step guide to running a model on a Pi Zero; `QUICKSTART.md` (shortest path), `HACKS.md` (each trick, its gain and source), `steps/01`–`08` (detail per step). The research README moved to `docs/research.md`. `tools/encode.py`: text prompts to token ids in the model's chat format (the counterpart of `decode.py`).
- E60: `Q3QPU_CODE_RAW2`, two exponent ranges in one pass (two 64-bit sums): G2 7.15 → 7.32 sym/s short context, 5.20 → 5.29 over 5 × 180, symbols identical; `Q3QPU_RAW1=1` for the two-pass form.
- E60 (`experiments/e60/`): wide inputs exact on the Pi Zero's QPUs: a raw kernel (`Q3QPU_CODE_RAW`, the exact 64-bit row sums), run once per exponent range of the input; the ARM adds the ranges in 128 bits and rounds once. Morsel G2: no rows redone on the ARM (774,082 before in 5 × 180 symbols), decode 6.75 → 7.16 sym/s (short context), 4.98 → 5.17 (5 × 180), prompts 10.5 → 11.5; symbols identical. `Q3QPU_WIDECHECK=1` checks every wide call against the ARM.
- `docs/old_school_tricks.md`: running tally of the old techniques used or tested, with origin, status and measured effect.
- E49 plan (a larger model on the Pi Zero, with `../Adaptive-Quantization` and `../Codebook-Quantization`); `../Compiled-Model` and `../Codebook-Quantization` credited.
- `docs/how_others_do_it.md`: Pip3D (3D on an ESP32-S3: band rendering, double buffering, binary angles) and CMSIS-NN (SXTB16/SMLAD) credited; E47 (framebuffer techniques: weight readahead, binary-angle RoPE, ESP32-S3 PIE kernel) in `docs/next_experiments.md`.

### Changed
- `q3pi` on ARMv6 (`__ARM_FEATURE_SIMD32` without NEON): SXTB16/SMLAD dot product with two accumulators, PLD 64 bytes ahead in both matrix loops, fp16 block scales from bit operations (the table only for zero, subnormal, inf and nan), and two weight rows per pass in the decode loop. Pi Zero: 0.25 → 0.65 tok/s, tokens identical; 0.81 tok/s with `--cull 0.6` (no answer changed in 45 prompts). Optional VFP RunFast (`-DQ3_RUNFAST`): 2 %, off by default. Other targets unchanged.
- `q3pi` is exact by default (E60): `--cull` defaults to 0 for every model; culling is opt-in.
- `q3pi`: LM-head culling defaults to 0.6 for Gemma 3 (no answer changed in 45 prompts) and to the full head for the other models (Qwen3-1.7B changes 2 of 5 answers at 0.6); `--cull 0` is exact. A file without vocabulary clusters always uses the full head.
- `q3pi`: RoPE inverse frequencies computed once per base instead of on every call (bit-identical values; no measurable speed change on the Zero).
- The `tanh` factor is now the `gelu` factor. The levels replace the full GELU, so the fp16 table level (the ggml method) can be tested.
- The metric `logit_maxabs` is now `lp_maxabs` (log-probability difference). The reference stores log-probabilities only.
- The reference uses fp32, not fp16. fp16 resolution at log p = -20 is 0.016, which is too coarse.
- Decode GEMV runs on one thread (R9). With 16 threads, thread wake-up made decode 15x slower, and the summation order changed with the thread count.
- Scalar clamps use `minss`/`maxss` and `cvtss2si`. The libm min, max, and lrint functions were library calls, and they made scalar Schraudolph exp slower than libm `expf`.

### Removed
- Morse model support (E61): `q3pi`'s header flag bit 3, `tools/export_morsel.py`, the morsel parts of `make_q3pi.py`, and the G2 scripts and data in `experiments/e59/`. Logged in full in `../morsel/pi_zero/`; the last commit with Morse support is `d186fd2`. The general engine work from E59 and E60 stays.

### Fixed
- AVX2 interpolation table: x near the top of the range was clamped before the fraction (error 1.3e-4); the index is clamped now, not x.
- Quarter-square table: a = b = -128 gives a + b = -256, one entry before the table. The table now covers -256 to 256.
- silu sigexp: clamp the exp argument to 80. The rcp magic seed gave NaN for 1 + e^88 (past its domain, about 1.6e38).
- `experiments/bake.py` did not put the mul and silu factors in the cache key.
- `q3bench` distribution names contained commas, which moved the CSV columns. The names now use `:`.
- OpenMP workers spun after each parallel region and took CPU time from the OpenBLAS threads. The engine now starts again with `OMP_WAIT_POLICY=PASSIVE`.
