# Tricks, their sources, and what they did on the CPU and GPU builds

Gemma 3 270M on a Raspberry Pi Zero W: one ARM1176 core at 1 GHz (VFPv2, no NEON, no hardware prefetcher, 16 KB L1) and a VideoCore IV GPU with 12 QPUs that a headless board never uses. Two builds of the same engine, `pi/q3pi.c`:

- **CPU build:** the ARM does everything (experiment E48; on `main`).
- **GPU build:** `-DQ3_QPU`. The QPUs do every Q8_0 matrix-vector product; the ARM does the rest (norms, attention, sampling). Experiment E50; branch `e50-qpu`.

"Exact" means the generated tokens are identical to the reference build's. Unless a row says otherwise, speeds are decode speeds on 5 prompts x 32 tokens with the full LM head. The per-trick details are in [`old_school_tricks.md`](old_school_tricks.md), the outside sources in [`how_others_do_it.md`](how_others_do_it.md), and the measurements in [`experiments/e48`](../experiments/e48/README.md) and [`experiments/e50`](../experiments/e50/README.md).

Last update: 2026-12-29.

## The model

| | |
| --- | --- |
| Model | **Gemma 3 270M, instruction-tuned** (`google/gemma-3-270m-it`) |
| Shape | 18 layers, hidden size 640, 4 query heads and 1 key/value head of size 256, feed-forward 2,048, vocabulary 262,144 (LM head tied to the embedding) |
| Parameters in the matrices | 268 M: 100 M in the 18 layers, 168 M in the LM head |
| File | `gemma-3-270m-q8.q3pi`: Q8_0 weights (int8 + one fp16 scale per 32), 290 MB, made by `tools/make_q3pi.py` |
| In GPU memory (GPU build) | 291 MB: 1 byte per weight + an fp32 scale per 32 weights |
| Quality of Q8_0 | KL 2.7e-3 against the full-precision model; no measurable task accuracy change |

The same engine also runs Qwen3-0.6B, Qwen3-1.7B and MiniCPM5-2B. On the Pi Zero only Gemma 3 270M fits in the 512 MB of RAM at Q8_0, so all the measurements here are Gemma's.

## The result

For comparison: **llama.cpp** on the same board (master `6790357d4`, Gemma 3 270M Q8_0, 1 thread) gets **0.25 tok/s decode, 0.75 tok/s prompt**: the plain-C starting point below. On this chip it runs its generic scalar Q8_0 loop, a 256 KB fp16 table and the per-block float chain, and it has no backend for this GPU ([`llamacpp_baseline.md`](../experiments/e50/llamacpp_baseline.md)).

| Build | Decode | ms/token | vs plain C | Tokens |
| --- | --- | --- | --- | --- |
| CPU, plain C | 0.25 tok/s | 4,008 | 1.0x | reference |
| CPU, all exact tricks (E48) | 0.65 tok/s | 1,537 | 2.61x | identical |
| CPU, + vocabulary culling 60 % (lossy) | 0.81 tok/s | | 3.2x | no answer changed in 45 prompts; 1 of 40 chat prompts changed (E58) |
| CPU, + culling 30 % (lossy) | 1.03 tok/s | | 4.1x | 33 of 40 answers identical |
| GPU build, exact (E50f) | 2.74 tok/s | 365 | 11x | identical, 139 of 139 tokens |
| GPU build, exact (E50g–k: argmax on the GPU, stacked launches, scheduled loop) | 3.30 tok/s | 303 | 13x | identical |
| GPU build, exact (E51b-d: exact short multiply, 6-instruction word loop) | 3.57 tok/s | 280 | 14x | identical |
| **GPU build, exact (E51f-g: reliable CMA fit, attention and quantization in VFP vectors)** | **4.00 tok/s** | **250** | **16x** | **identical** |
| GPU build, `--cull 0.6` (E51i-j: vector centroid scoring, masked argmax on the GPU) | 4.45 tok/s | 225 | 18x | the same as the CPU build's `--cull 0.6` |
| **GPU build, exact sum (E52: the new reference, both builds)** | **4.41 tok/s** | **227** | **18x** | **identical to the E52 CPU build; correctly rounded rows; KL to fp32 not lower (8.09e-3 on the Pi vs 6.51e-3 float chain without FMA: noise, E58 correction)** |
| GPU build, exact sum, `--cull 0.6` | 4.80 tok/s | 208 | 19x | the same as the E52 CPU build's `--cull 0.6` |

Prompt processing (E53, no LM head before the last prompt token, tokens identical): GPU build 4.5 → **8.3 tok/s**, CPU build 0.6 → **1.3 tok/s**.

In the same session the CPU build measured 0.63 tok/s (1,587 ms), so the GPU build is **5.2x the best exact CPU build**. It is also faster than the CPU build with lossy culling at 30 %.

### How each build got there

| CPU step (E48) | Decode | Step |
| --- | --- | --- |
| Plain C dot product | 0.25 tok/s | |
| Two multiplies per instruction + two accumulators + prefetch | 0.38 tok/s | 1.53x |
| fp16 scales by bit operations instead of a table | 0.49 tok/s | 1.29x |
| Two weight rows per pass | **0.65 tok/s** | 1.32x |

| GPU step (E50) | Measured | What it showed |
| --- | --- | --- |
| E50a: GPU compute on this OS | fp32 sgemm 8.0 GFLOPS against 0.0285 on the ARM (280x) | the GPU works, but its floats round differently from the ARM's |
| E50b: streaming read | 1.0 to 1.2 GB/s on 12 QPUs | a ceiling of about 5x to 6x per token |
| E50c: exact int8 kernel | 1.1 GB/s on a 10 MB matrix, every block integer exact | launching through the firmware costs 1.3 ms per call |
| E50d: direct register launch | 0.09 to 0.24 ms per launch; 2048x640 in 1.1 ms | the ARM's scale step (0.36 s per token) became the limit |
| E50e: IEEE floats built from integer operations | the whole product on the GPU, bit-identical; 2048x640 in 1.46 ms (ARM about 7 ms) | the instruction cache (about 512 instructions) sets the cost |
| E50f, 64 MB of GPU memory | 0.76 tok/s (49 of 127 matrices on the GPU) | exact in q3pi |
| E50f, 320 MB CMA pool | 2.50 tok/s (94 % of the LM head on the GPU), then **2.74 tok/s** (whole model) | exact, 4.35x |

## Tricks used by both builds

| Trick | Source | CPU build | GPU build |
| --- | --- | --- | --- |
| Block floating point (Q8_0: 32 int8 weights share one fp16 scale; activations quantized the same way) | 1970s DSPs; NICAM digital audio (1980s); the Q8_0 format of llama.cpp / GGML | The inner loop is integer only. The model is 3.8x smaller than fp32 (290 MB) at KL 2.7e-3, no measurable task change | The same format, laid out again at load: 1 byte per weight (w + 128) plus an fp32 scale per block. The GPU works only on integers inside a block |
| Memory-mapped model file | 1980s Unix `mmap` | Load in 0.00 to 0.02 s; the OS pages weights in on use | Still mapped, but every matrix is copied once into GPU-visible memory: load takes about 27 s |
| Table seed + one Newton step for 1/sqrt and 1/x | Quake III's fast inverse square root (1999) | On; error at the noise floor; slower than the VFP (53 vs 46 cycles), 0.005 % of a token (E62) | Unchanged: norms stay on the ARM |
| exp from the float's exponent bits + a short polynomial | Schraudolph (1999); polynomial fitted with Lawson's minimax algorithm (1961) | On; at the noise floor | Unchanged: attention stays on the ARM |
| Lookup table + linear interpolation for GELU / SiLU | sine tables in 1980s demos and games | On; at the noise floor once the interpolation is unbiased | Unchanged |
| Taylor series for sin/cos; RoPE frequencies hoisted out of the loop | 18th century; loop-invariant hoisting (1970s compilers), as in `../Compiled-Model` | On; the hoisting made no measurable speed change (under 1 %, as predicted) | Unchanged |
| fp16 → fp32 by bit operations (the 256 KB table thrashed the 16 KB cache) | classic float hacks | **1.29x** on the whole token, exact | Used once, at load: every scale converted to fp32 by q3pi's own `h2f`, so the GPU sees exactly the ARM's values |

## CPU-only tricks

| Trick | Source | CPU build | GPU build |
| --- | --- | --- | --- |
| Two multiplies per instruction (`SXTB16` + `SMLAD`, SIMD within a register) | dual-MAC DSPs (1980s, TMS320); Arm's CMSIS-NN for Cortex-M | Part of the **2.0x** kernel and **1.53x** whole-token step, exact | Not in the matrix path. Still used for the rows the GPU flags (none so far) and for the culling path |
| Two accumulators (no wait on the multiply-add result) | pipelining on Cray-era vector machines | 9.8 → 8.8 ns per weight | Not used. The GPU kernel adds every product in one instruction alongside the next multiply (both pipes) |
| Software prefetch (`PLD` 64 bytes ahead; the ARM11 has no hardware prefetcher) | 1990s prefetch instructions | 8.8 → 5.9 ns per weight | Same idea on the GPU: 4 texture-unit requests in flight per QPU. With `PLD` the ARM reads at most 375 MB/s; 12 QPUs read 1.1 to 1.5 GB/s |
| Two weight rows per pass (unroll-and-jam) | 1970s compilers; BLAS; blocked GEMV in `../Compiled-Model` | **1.32x** decode, exact | Taken further: 16 rows per pass, one per SIMD lane |
| VFP RunFast (flush denormals to zero) | ARM11 VFP mode | 2 %, within noise; opt-in only | Not relevant: denormals are flagged and their rows go to the ARM |
| VFP short vectors (`FPSCR.LEN = 8`: one instruction for eight rows) | ARM VFPv2 / VFP11 (2002; removed in ARMv8) | Not in the CPU build | Tested for an intermediate design (integers on the GPU, scales on the ARM): 43 → 31 ns per block, exact. Then limited by the ARM's 375 MB/s read, and superseded once the GPU did the scales too |

## GPU-only tricks

| Trick | Source | Effect on the GPU build |
| --- | --- | --- |
| General-purpose computing on an idle GPU | VideoCore IV QPUs (Broadcom, 2012); py-videocore (Koichi Nakamura / Idein) and rpi-vcsm (Idein) for the first tests | The whole result: 12 QPUs at 250 MHz do the matrix work |
| Rows interleaved for the texture unit: one 64-byte request brings 4 weights of each of 16 rows | data-oriented design (Acton, 2009); structure of arrays | Every byte fetched is used; streaming at the measured ceiling (1.1 GB/s on 10 MB, up to 1.48 GB/s) |
| Unsigned weights with an exact correction: store w + 128 so the GPU's byte unpack can read it, subtract 128 · sum(x) per block | bias / offset-binary arithmetic | Exact block integers with the GPU's zero-extending unpack |
| A short multiplier stretched by modular arithmetic: `mul24` sees only 24 bits, a negative x acts as x + 2^24, but a block sum is under 2^23, so its low 24 bits, sign-extended, are exact | two's-complement wrap-around; residue tricks of 1960s–70s machines | Exact int8 x int8 block sums with no sign handling in the inner loop |
| IEEE fp32 multiply and add built from integer operations (round to nearest even: four 12-bit `mul24` partial products, `clz`, guard and sticky bits) | software floating point on 1970s–80s micros without an FPU (Apple II and C64 BASIC, `libgcc` soft-float); IEEE 754 (1985) | Needed because the GPU's own fmul and fadd are 1 ulp off in about half the cases. Checked on 12 M cases per operation, then bit-identical on real Gemma matrices. The ARM reads one float per row instead of 67 MB of block integers per token |
| Flag and fall back: a denormal, infinity or NaN sets a per-row flag and that row is recomputed on the ARM | exception handling in hardware FPUs; trap to software | Keeps exactness without handling rare cases on the GPU. 0 rows redone so far |
| Start programs by writing the V3D registers, not through the firmware mailbox | Andrew Holme's GPU_FFT (in the Pi's `hello_fft`) | 1.3 ms → 0.09 to 0.24 ms per launch; a 2048x640 matrix 2.6 → 1.1 ms. 127 launches per token |
| Fit the loop in the instruction cache (about 512 instructions): constants in registers, short-lived values in accumulators, input checks moved to the ARM | classic cache-fitting of inner loops | 592 → 459 instructions; a 16384x640 matrix 19.1 → 9.85 ms |
| Instruction scheduling and register-file assignment (list scheduling around read-after-write delays; temporaries split between the two register files by a small constraint search) | compiler back ends (list scheduling, 1970s–80s; register allocation by colouring, Chaitin 1981) | 459 → 396 instructions (with dual issue on the two ALU pipes); 16384x640 9.85 → 8.52 ms; q3pi 2.99 → 3.30 tok/s exact |
| Argmax on the GPU (each lane keeps its best logit; float order compared as integers) | the sign-magnitude-to-integer key trick for sorting floats | The ARM reads 192 candidates instead of 2 MB per token: 2.75 → 2.90 tok/s exact |
| Stack matrices that read the same input (q+k+v, gate+up) into one launch | batching; kernel fusion | 54 fewer launches per token, all 12 QPUs busy on k and v: 2.90 → 2.99 tok/s exact |
| Memory from Linux's CMA pool through the `vcsm-cma` driver (`cma=320M`) instead of a large `gpu_mem` split; large matrices in 12 MB parts | Raspberry Pi kernel's vc_sm_cma driver, as rpi-vcsm uses it | The whole model (291 MB) in GPU-visible memory; the kernel frees it when q3pi exits. `gpu_mem=368` had left the Pi unbootable |
| Shared DMA setup only inside the hardware mutex | VideoCore IV reference guide (VPM DMA is shared by all QPUs) | A correctness fix: two QPUs writing it at once hung the GPU |

## The exact row sum (E52, both builds)

| Trick | Source | CPU build | GPU build |
| --- | --- | --- | --- |
| Exact dot product: add the products exactly in a wide fixed-point accumulator and round once | Ulrich Kulisch's exact dot product (1970s-80s; the "long accumulator", later superaccumulators) | The new reference: an int64 fast path, a 512-bit general path, one rounding (200,000 rows against exact rationals: 0 differ). More accurate than the per-block float chain (worst relative error 0.5 ulp against 0.40; KL to fp32 7.6e-3 against 8.0e-3). 0.61 tok/s against 0.64 | The float chain's 250 instructions per block become about 40: 345 → 264. 4.0 → 4.41 tok/s, tokens identical to the CPU build |
| 64-bit integers from 32-bit adds with the carry flag | multi-word arithmetic on 8- and 16-bit CPUs (ADC since the 6502 and Z80) | `adds` / `adc` (by the compiler) | The QPU's add and subtract set C (carry / borrow, measured): a 64-bit add is 3 instructions |
| Precomputed exponent bases per row | block floating point bookkeeping | One byte per row at load; one pass per row | The base after each row's scale words; the x stream starts with the vector's base |

## Tested on one build, not used (or not yet) on the other

| Trick | Source | CPU build | GPU build |
| --- | --- | --- | --- |
| Vocabulary culling: score only the clusters that can win | Quake (1996) potentially visible sets | 1.25x at 60 % (no answer changed in 45 prompts); 1.58x at 30 % (lossy) | On the GPU since E50m/E51i-j: the same clusters and the same token as the CPU build's `--cull`, found by a masked argmax on the QPUs; 4.0 → 4.45 tok/s at 60 % |
| Quarter squares, product tables, compiled weights, lookup-table GEMV | Ludolff (1690); 1980s games; T-MAC / LUT-GEMM; `../Compiled-Model` | Set aside: they win only on CPUs without a multiplier (AVR) | Not relevant: the QPU multiplies |
| Weights streamed from storage | — | 49x slower (E24b) | Not relevant |
| 2-bit pass over the whole vocabulary, exact rescoring | Demiurge (Aero-by-AI), `SmallOutput.h` | Not tested | Not tested. The LM head is 168 MB of 268, so it is a candidate for both |
| Bake offline, drop what is never seen (a fixed vocabulary cut for a task) | cinemaESP32 (kyoro): the baker drops every triangle never seen on the camera path | Not tested (the dynamic form is `--cull`) | Not tested |
| Ternary weights + a large hashed n-gram table (a different model, not a trick for Gemma) | ZynqGPT-885K (Rand0m-Unkn0wn), BitNet b1.58 | Not tested. 885 K ternary weights (about 200 KB) would fit the ARM11's caches and need no multiplies | Not tested |

## What decided the speed on each

- **CPU build: compute.** The ARM11 runs at 0.63 instructions per cycle. The tricks that paid were the ones that removed work per weight (two multiplies per instruction, two rows per pass) or removed stalls (prefetch, no table lookups). Bandwidth tricks did little.
- **GPU build: memory, then instructions.** The QPUs stream weights at 1.1 to 1.5 GB/s, 3x to 4x what the ARM can read. Exactness costs instructions, and the cost stays small only while the loop fits the instruction cache. The fixed costs (1.3 ms per firmware launch, Python overhead, polling the whole output) were each larger than the arithmetic until they were removed.
- **Both: exactness first.** Every step above was checked bit for bit before it was kept. Two of the traps were only found because of that: the driver giving thread 1 the wrong uniforms, and timing that read 1.3 MB of uncached output per poll.

## Sources

- Arm, CMSIS-NN: int8 kernels for Cortex-M (`SXTB16` / `SMLAD`).
- Koichi Nakamura / Idein, [py-videocore](https://github.com/nineties/py-videocore): QPU assembler and mailbox driver.
- Idein, [rpi-vcsm](https://github.com/Idein/rpi-vcsm): GPU-shared memory through `/dev/vcsm-cma`.
- Andrew Holme, GPU_FFT (Raspberry Pi `hello_fft`): direct V3D launch.
- Raspberry Pi firmware mailbox property interface (`mem_alloc`, `mem_lock`, `enable_qpu`).
- Broadcom, VideoCore IV 3D Architecture Reference Guide.
- id Software, Quake (1996) and Quake III (1999).
- N. Schraudolph, "A fast, compact approximation of the exponential function" (1999).
- C. L. Lawson, minimax approximation (1961).
- M. Acton, data-oriented design (2009).
- IEEE 754 (1985).
- [Demiurge](https://github.com/Aero-by-AI/demiurge) (Aero-by-AI, MIT).
- [ZynqGPT-885K](https://huggingface.co/Rand0m-Unkn0wn/ZynqGPT-885K) (Rand0m-Unkn0wn, MIT).
- U. Kulisch, the exact dot product (*Computer Arithmetic and Validity*, 2008, and earlier work from the 1970s).
- [cinemaESP32](https://github.com/kyoro/cinemaESP32) (kyoro, MIT).
- Google, Gemma 3 (the model).
- The author's own projects: `../Compiled-Model` (blocked GEMV, compiled weights, rom-math).
