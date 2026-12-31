# Inspirations: every lever, where it came from, what it did

One list of the ideas tried in this project to run Gemma 3 270M on a Raspberry Pi Zero, each with its source and its measured effect. "Exact" means the tokens stayed identical to the reference build. Details are in [`old_school_tricks.md`](old_school_tricks.md) (the article tally), [`tricks_cpu_and_gpu.md`](tricks_cpu_and_gpu.md) (CPU build against GPU build), [`how_others_do_it.md`](how_others_do_it.md) (outside projects, credited) and [`gpu_next_steps.md`](gpu_next_steps.md) (the GPU experiments E50 to E54).

Last update: 2026-12-30.

**For comparison, llama.cpp** (current master, untuned for this chip) gets 0.25 tok/s decode and 0.75 tok/s prompt on the same board ([`llamacpp_baseline.md`](../experiments/e50/llamacpp_baseline.md)).

**Where it stands (Pi Zero W, 5 prompts x 32 tokens):** the CPU build decodes at 0.61 tok/s and reads prompts at 1.5 tok/s. The GPU build (`-DQ3_QPU`) decodes at **4.43 tok/s exact** (4.83 with `--cull 0.6`) and reads prompts at **11.1 tok/s**. Its tokens are identical to the CPU build's. The plain-C starting point was 0.25 tok/s.

## From games and graphics

| Lever | Source | Used for | Result |
| --- | --- | --- | --- |
| Fast inverse square root (table seed + Newton step) | Quake III (1999) | 1/sqrt, 1/x in norms | at the noise floor; on; no speed gain on the Pi Zero, the VFP is faster (E62) |
| Exponent-bit exp | Schraudolph (1999) | softmax | at the noise floor; on |
| Lookup tables with interpolation | 1980s demo sine tables | GELU, SiLU | at the noise floor; on |
| Potentially visible sets | Quake (1996) | culling the vocabulary (`--cull`) | lossy: 1.25x CPU; GPU build 4.43 → 4.87 (0.6, 39 of 40 chat answers identical, E58), 5.09 (0.5, 39), 5.41 (0.4, 36), 5.67 tok/s (0.3, 31) |
| Span buffer (zero overdraw) | Quake | skipping tiny attention terms | tested, KL ~1e-6 |
| Level of detail, mipmapping | flight simulators; Williams (1983) | int8 keys/values for old context | tested |
| Band rendering, double buffering | Pip3D (ESP32-S3) | readahead while computing | planned (E47a) |
| Binary angles | Pip3D; 1980s games | RoPE without range reduction | planned (E47b) |
| Bake offline, drop what is never seen | cinemaESP32 (kyoro) | a fixed vocabulary cut per task | idea |
| Compiled sprites | 1980s PC/Amiga games | compiled weights | set aside (code too big) |

## From DSPs, early CPUs and numerical analysis

| Lever | Source | Used for | Result |
| --- | --- | --- | --- |
| Block floating point | 1970s DSPs; NICAM | Q8_0 weights and activations | 3.8x smaller, KL 2.7e-3; on |
| Two multiplies per instruction (SIMD within a register) | TMS320-era dual-MAC DSPs; Arm CMSIS-NN | ARMv6 `SMLAD` dot product | kernel 2.0x, token 1.53x, exact |
| Multiple accumulators | Cray-era pipelining | the CPU dot product | 9.8 → 8.8 ns per weight, exact |
| Software prefetch | 1990s `PLD`/prefetch | weights 64 bytes ahead (no hardware prefetcher) | 8.8 → 5.9 ns per weight, exact |
| Bit operations instead of a table | float hacks | fp16 → fp32 (the table thrashed the cache) | 1.29x, exact |
| Unroll-and-jam (register blocking) | 1970s compilers; BLAS; `../Compiled-Model` | two weight rows per pass on the CPU; 16 rows per lane group on the GPU | 1.32x, exact |
| Minimax polynomials | Lawson (1961) | short exp polynomials | on |
| Quarter-square multiplication | Ludolff (1690); 8-bit computers | multiplier-less CPUs (AVR) | set aside on the Pi |
| CORDIC | Volder (1959) | shift-add exp | set aside (exp is <1 % of a token) |
| Magic-number rounding | classic float hack (add 1.5 · 2^23) | `lrintf`, `nearbyintf` without library calls | part of the E51g and E54 steps, exact |
| VFP short vectors | ARM VFPv2 (2002) | attention, `rmsnorm`, cluster scores, scale step | GPU build 3.60 → 4.00 tok/s with the next row, exact |
| Modular arithmetic on a short multiplier | two's complement; 1960s–70s residue tricks | the QPU's 24-bit `mul24` gives exact int8 block sums | exact |
| Software floating point | 1970s–80s micros without an FPU; IEEE 754 (1985) | IEEE fp32 multiply/add from integer operations on the QPU (E50e) | the whole product on the GPU, bit-identical |
| Exact dot product (long accumulator) | Ulrich Kulisch (1970s–80s); superaccumulators | each row's sum exact in a wide integer, rounded once (E52, both builds) | correctly rounded rows (KL to fp32 no better: 8.09e-3 on the Pi vs 6.51e-3 for the float chain without FMA, noise; E58 correction; earlier claim 7.6e-3 vs 8.0e-3); GPU 4.0 → 4.41 tok/s; the new reference |
| Multi-word arithmetic with the carry flag | 6502/Z80 `ADC` and later | 64-bit sums on the QPU (its add/sub set C, measured) | a 64-bit add in 3 instructions |

## From compilers and systems

| Lever | Source | Used for | Result |
| --- | --- | --- | --- |
| Memory-mapped files | 1980s Unix | the model file in place | load 0.02 s on the CPU build |
| Hoisting loop invariants | 1970s compilers | RoPE frequencies once per base | exact, <1 % |
| List scheduling, register allocation by colouring | compiler back ends (1970s–80s); Chaitin (1981) | the QPU soft-float code: no hazard nops, operands from both register files, dual issue | 459 → 396 instructions, 2.99 → 3.30 tok/s, exact |
| Fitting the loop in the instruction cache | classic cache fitting | the QPU loop under ~512 instructions | 592 → 459 instructions, 19.1 → 9.85 ms |
| Kernel fusion, batching | GPU practice | q+k+v and gate+up stacked into one launch | 2.90 → 2.99 tok/s, exact |
| Argmax on the device | GPU practice | the LM head's argmax on the QPUs (integer keys of the float bits) | 2.75 → 2.90 tok/s, exact |
| Batched prefill (each weight read once for several tokens) | GEMM over GEMV; llama.cpp's prompt batches | two prompt tokens per QPU pass (E54) | prompt 8.5 → 11.1 tok/s, exact |
| Only the logits that are used | llama.cpp computes logits for the last prompt token only | no LM head before the last prompt token (E53) | prompt ~2x on both builds, exact |
| Reserve memory before reading the file | allocator hygiene | CMA buffers before any weight page is read | the whole model fits on every run |
| Flag and fall back | FPU exception traps | rare denormal/inf/NaN rows recomputed on the ARM | exactness without slow paths on the GPU |
| Data-oriented layout | Acton (2009) | weights interleaved for the GPU's texture unit | every fetched byte used |

## From the Raspberry Pi and GPU community

| Lever | Source | Used for | Result |
| --- | --- | --- | --- |
| General-purpose computing on the VideoCore IV QPUs | Broadcom; py-videocore (Koichi Nakamura / Idein) | the matrix kernel on the Pi Zero's idle GPU | 0.65 → 4.43 tok/s exact |
| GPU-shared memory through `vcsm-cma` | rpi-vcsm (Idein); the Raspberry Pi kernel's vc_sm_cma | the model in a 320 MB CMA pool | the whole model on the GPU; `gpu_mem=368` had made the Pi unbootable |
| Direct V3D register launch | GPU_FFT (Andrew Holme, `hello_fft`) | starting QPU programs without the mailbox | 1.3 ms → 0.09–0.24 ms per launch |

## From other LLM projects (credited in how_others_do_it.md)

| Lever | Source | Status |
| --- | --- | --- |
| Activation-aware 4-bit (AWQ), SmoothQuant, SIMD-friendly 4-bit layouts | TinyChatEngine (MIT Han Lab) | the next lossy step (4-bit weights): KL test first |
| Tensor parallelism across devices with a star all-reduce | TPI-LLM (Li, Feng, Guizani, Yu, 2024) | idea: several Pi Zeros; exact by exchanging the E52 integer accumulators ([`ideas_multi_zero.md`](ideas_multi_zero.md)) |
| Pipeline parallelism (layer stages) | GPipe-style stages | idea: one message per board boundary; makes Qwen3-0.6B / 1.7B fit, not faster |
| Early-middle token states readable across models after a rotation | `../Platonic-Context` (the author's project) | idea: a small-model to large-model hand-off between boards (speculative, lossy) |
| 2-bit pass over the whole vocabulary | Demiurge (Aero-by-AI) | idea: a bounded form of culling |
| Ternary core + hashed n-gram memory | ZynqGPT-885K | idea: capability per byte on a potato |
| BM25 passage selection | Pocket LLM for Android; E31 | planned |
| Prompt-lookup speculative decoding | common practice (llama.cpp `lookup`) | measured offline: 1.03–1.26 tokens per verify step on chat prompts; not built |

## Tried and dropped (measured)

| Idea | Why it did not pay |
| --- | --- |
| VPM DMA for weights (E51a) | 0.67 GB/s, one shared engine; texture units reach 2.3 GB/s |
| More texture requests in flight | float-chain kernel: no change at 6, 8 hangs the GPU; E52 kernel: 7 is slower than 4 |
| fp16 scales on the QPU (E50h) | exact, but 1.5 % slower (the loop neared the instruction cache limit) |
| Rows shared with the ARM while the QPUs run (E51e) | the ARM's memory traffic slowed the QPUs more than its rows helped |
| Narrower multiplies with known widths (E51c, E51h) | 0 to 3 instructions saved |
| Weights streamed from the SD card (E24b) | 49x slower |
| FFN activation skipping (E25) | KL as large as Q8 itself for 8 % of the bytes |
| Fewer bits per weight with plain rounding (llama.cpp's Q6_K / Q5_K / Q4 levels) (E55 L1) | Gemma 3 270M: FFN at 6 bits triples the KL (2.6e-2 vs 7.6e-3), 5 bits 14x, 4 bits 62x |
| QPU two-thread mode to hide texture latency (VideoCore IV `thrsw`) (E56) | only for fragment shaders marked threadable; user programs from the request queue are single-threaded (Broadcom reference guide, p. 21) |
| Huge pages for the 290 MB weight map (Linux THP / hugetlbfs) (E56) | the Pi Zero's 32-bit ARMv6 kernel has no huge-page support |
| A certified 4-bit LM head (4-bit scores + per-row error bounds, exact rescoring of every row that could win; branch and bound, after Demiurge's 2-bit vocabulary pass) (E55a) | the 4-bit errors reach 8.8 logits; 65 % to 97 % of the rows would need rescoring |
| Two rows x two prompt positions per pass on the ARM11 (E54) | exact, but 1.3 against 1.5 tok/s for prompts: four dot chains spill registers, and the shared unpacking saves less than that costs |
