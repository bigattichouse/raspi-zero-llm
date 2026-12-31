# Old-school tricks in this project: a running tally

A running list, for an article, of the old techniques this project uses or has tested to run language models on weak hardware. One row per trick: where it comes from, what it does here, its status and the measured effect. Updated as experiments finish.

Status: **on** (in the current Raspberry Pi Zero build of `q3pi`), **off** (available, not used by default), **set aside** (tested; wins only on other hardware or not at all).

Last update: 2026-12-30 (E60: exact by default; wide inputs exact on the QPUs by exponent ranges. E58: the FMA trap and the E52 KL correction; E50–E54: GPU build 4.43 tok/s exact). The CPU and GPU builds side by side: [`tricks_cpu_and_gpu.md`](tricks_cpu_and_gpu.md). Every lever with its source: [`inspirations.md`](inspirations.md).

## Number formats and memory

| Trick | Origin | What it does here | Status | Measured effect |
| --- | --- | --- | --- | --- |
| Block floating point | 1970s DSPs; NICAM digital audio (1980s) | Q8_0: 32 int8 weights share one fp16 scale. The activations get the same treatment, so the inner loop is integer only | on | Model 3.8x smaller than fp32 (Gemma 3 270M: 290 MB); KL 2.7e-3, no measurable task accuracy change |
| Memory-mapped files | 1980s Unix (`mmap`) | The model file is used in place; the OS pages weights in as they are touched | on | Load time 0.00–0.02 s on the Pi Zero |
| Reproducible floating point: no fused multiply-add | the x87 excess-precision trap (1980s: results that change with register spills); FMA in IEEE 754-2008 | x86 reference builds use `-ffp-contract=off`, so they compute what the Pi's VFPv2 computes (it has no fused multiply-add) | on (x86 checks, from E58) | The Pi's logits bit-identical to the x86 build. With GCC's default contraction, one changed rounding line moved the measured KL by 9 % and reversed the E52 comparison |

## Cheap math

| Trick | Origin | What it does here | Status | Measured effect |
| --- | --- | --- | --- | --- |
| Table seed + Newton step | Quake III fast inverse square root (1999) | `1/sqrt(x)` and `1/x` from a small table seed and one Newton–Raphson step | on | At the noise floor on all three models; no speed gain on the Pi Zero, where VFP sqrt/divide are faster (E62) |
| Exponent-bit exp | Schraudolph (1999) | exp built in the float's exponent bits, refined by a short polynomial | on | At the noise floor |
| Minimax polynomial fit | Lawson's algorithm (1961) | Fits the short polynomials used for 2^f | on | Coefficients in `tools/fit_coeffs.py` |
| Lookup table + linear interpolation | sine tables in 1980s demos and games | GELU and SiLU | on | At the noise floor once the interpolation is unbiased |
| Taylor series | 18th century | sin/cos for rotary position encoding | on | — |
| Hoisting loop invariants | compiler technique, 1970s; `../Compiled-Model` builds its RoPE table once per token | RoPE frequencies computed once per base instead of on every call (no `powf` per token) | on | Bit-identical; no measurable speed change on the Pi Zero (under 1 %, as predicted) |

## CPU tricks (Pi Zero, ARM1176 at 1 GHz)

| Trick | Origin | What it does here | Status | Measured effect |
| --- | --- | --- | --- | --- |
| Two multiplies in one instruction (SIMD within a register) | dual-MAC DSPs (1980s, e.g. TMS320); ARMv6 `SXTB16` + `SMLAD` as used by Arm's CMSIS-NN | int8 dot product: 2 multiply-adds per instruction with no NEON | on | With the next two rows: kernel 2.0x, whole token 1.53x, tokens identical |
| Multiple accumulators | pipelining on Cray-era vector machines | Two independent sums so each multiply-add does not wait for the previous one | on | 9.8 → 8.8 ns per weight |
| Software prefetch | 1990s (`PLD`, `prefetch` instructions) | Requests weights 64 bytes ahead; the ARM11 has no hardware prefetcher | on | 8.8 → 5.9 ns per weight in the kernel |
| Bit-twiddling instead of a table | classic float hacks | fp16 → fp32 from shifts and an add; the 256 KB table thrashed the 16 KB cache | on | Whole token 1.29x (0.38 → 0.49 tok/s), tokens identical |
| Unroll-and-jam (register blocking) | 1970s compilers; BLAS; blocked GEMV in `../Compiled-Model` (8 rows per pass, 7.8x int8 on the i7) | Two weight rows per pass, so each activation load serves both | on | Decode 1.32x (2,027 → 1,537 ms, 0.49 → 0.65 tok/s), tokens identical; in the prompt path about 4 % (within noise) |
| VFP RunFast (flush-to-zero) | ARM11 VFP mode (early 2000s) | Denormals become zero instead of trapping to slow kernel code | off (opt-in `-DQ3_RUNFAST`) | 2 % (1,537 → 1,506 ms), tokens identical; within noise, so not the default |
| Short vector mode | ARM VFPv2 / VFP11 vector registers (2002; deprecated in ARMv7, removed in ARMv8) | `FPSCR.LEN = 8` or 4: attention's value accumulation (8 elements per `vmla`) and the 4 query heads' dot products (one 4-wide `vmla` per element); earlier the scale step of an intermediate GPU design (E50d) | on (ARMv6, both builds; E51g) | Tokens identical; GPU build 3.60 → 4.00 tok/s with the next row. Scale step (E50d) 43 → 31 ns per block |
| Magic-number rounding | classic float hack (adding 1.5 · 2^23 rounds to an integer) | `lrintf` in the activation quantization without the library call (exact for \|x\| < 2^22) | on (E51g) | Part of the 3.60 → 4.00 tok/s step on the GPU build; tokens identical |

## The GPU nobody uses

| Trick | Origin | What it does here | Status | Measured effect |
| --- | --- | --- | --- | --- |
| General-purpose computing on the GPU | VideoCore IV QPUs (2012); py-videocore / Idein; GPU_FFT (Andrew Holme) | The Pi Zero's 12-core GPU, idle in a headless board, does the whole Q8_0 matrix-vector product (E50) | on (`q3pi` GPU build, exact by default) | **Gemma 3 270M Q8_0 at 4.47 tok/s exact, no culling (tokens identical to the CPU build) against 0.65 on the ARM11: 6.9x; about 4.9 with opt-in `--cull 0.6`; prompts 11.1 tok/s.** fp32 sgemm 8.0 GFLOPS against 0.0285 on the ARM (280x); streaming read 1.0–1.5 GB/s |

## Visibility and level of detail (from game engines)

| Trick | Origin | What it does here | Status | Measured effect |
| --- | --- | --- | --- | --- |
| Visibility culling | Quake (1996) potentially visible sets | LM head scores only the vocabulary clusters that can win (`--cull`) | off by default (lossy; applied last) | Pi Zero: 1.25x at 60 % (0.65 → 0.81 tok/s) with no answer changed in 45 prompts; 1.58x at 30 % (1.03 tok/s), 33 of 40 answers identical |
| Zero overdraw | Quake span buffer | Skip attention terms below e^-12 of the maximum | tested | 22–36 % of attention exp work skipped at KL about 1e-6 |
| Level of detail | 1970s flight simulators; mipmapping (1983) | int8 keys and values for context older than 128 tokens | tested | KL 2e-4 to 6e-4 |
| Temporal reuse / draft and verify | DLSS, temporal upscaling | A small model drafts, the large one checks | tested | Estimated 1.5x on bandwidth-bound boards; the Pi Zero is compute-bound |

## Tested and set aside

| Trick | Origin | What it does here | Status | Measured effect |
| --- | --- | --- | --- | --- |
| Quarter-square multiplication | Ludolff (1690); 8-bit computers | int8 multiply from two table reads, for CPUs without a multiplier | set aside (AVR only) | 2.8x the software multiply on an ATtiny85 |
| Per-input product tables | table lookup, 1950s–80s | Exact 8-bit product table per input value | set aside (AVR only) | 25.4 cycles per weight on an ATtiny85, 2x quarter squares |
| CORDIC | Volder (1959) | exp with shifts and adds only | set aside | Accurate, but exp is under 1 % of a token |
| Compiled sprites → compiled weights | 1980s PC and Amiga games; `../Compiled-Model` | Each weight a constant in generated code | set aside | 28.5 cycles per weight on an ATtiny85, but 55 bytes of code per weight. On the i7 (Compiled-Model) literal-weight code was 1.8x slower than a loop. On the Pi Zero, Gemma's 268 M weights as code would exceed its 512 MB |
| Lookup-table GEMV ("rom math") | `../Compiled-Model/rom-math`; T-MAC, LUT-GEMM | Precomputed partial sums replace multiplies | set aside | 2.6x to 43x slower on the i7, 2.6x to 102x on the MI50; wins only without a multiplier (E46) |

## From other people's projects

| Trick | Origin | What it does here | Status | Measured effect |
| --- | --- | --- | --- | --- |
| Band rendering with double buffering | Pip3D (ESP32-S3 3D engine); tiled renderers | Overlap reading the next weights with computing the current ones (E47a) | planned | — |
| Binary angles | Pip3D; 1980s games (BAMs) | Angles as integers that wrap for free; RoPE without range reduction (E47b) | planned | — |

| Modular arithmetic to stretch a short multiplier | two's-complement wrap-around; residue tricks in 1960s–70s machines | The QPU's `mul24` uses only 24 bits, so a negative int8 x acts as x + 2^24. A block sum is under 2^23, so its low 24 bits, sign-extended, are exact; unsigned weights (w + 128) are corrected by 128 × sum(x) | on (in the E50c kernel) | Exact block integers on real Gemma matrices; no floats on the GPU |
| Exact dot product (long accumulator) | Ulrich Kulisch (1970s–80s); superaccumulators | The row sum added exactly in a wide integer and rounded once (E52): int64 in the common case, 512 bits in general, on the ARM and (64-bit, carry flag) on the QPUs | on (branch `e52-exact-sum`, both builds) | Each row correctly rounded (worst row 0.5 ulp vs 0.40 relative for the float chain). KL to fp32 is not lower: 8.09e-3 on the Pi vs 6.51e-3 for the float chain without FMA, within noise (E58 correction; the earlier 7.6e-3 vs 8.0e-3 came from x86 FMA builds). GPU build 4.0 → 4.41 tok/s; CPU build 0.64 → 0.61 |
| Multi-pass exact sums by exponent window | multi-precision arithmetic in limbs; splitting a sum into pieces that are each exact in a short format (as the Ozaki scheme does for dot products, 2012) | A wide input's blocks are split into exponent ranges that each fit the QPU's 64-bit exact sum; the QPU returns each range's raw sum, the ARM adds them in 128 bits and rounds once (E60) | on (GPU build, E60) | Needed by Qwen3 and MiniCPM inputs (spread up to 17). Measured on morsel G2 (`../morsel/pi_zero`): 774,082 rows redone on the ARM → 0, decode 6.75 → 7.16 sym/s short context, 4.98 → 5.17 over 5 × 180; symbols identical |
| Software floating point | 1970s–80s micros without an FPU (Apple II and C64 BASIC, `libgcc` soft-float); IEEE 754 (1985) | The QPU's float unit rounds differently from the ARM, so IEEE fp32 multiply and add are built from integer operations (four 12-bit `mul24` partial products, `clz`, guard and sticky bits) | on (E50e kernel, branch `e50-qpu`) | Bit-identical matrix-vector products on real Gemma matrices; 2048x640 in 1.46 ms on the GPU against about 7 ms on the ARM |