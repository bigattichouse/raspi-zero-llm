# Next steps for the GPU build (E50g onward)

Plan as of 2026-12-29. Where things stand: q3pi built with `-DQ3_QPU` runs Gemma 3 270M (`gemma-3-270m-it`, Q8_0) on the Pi Zero's 12 QPUs at **2.74 tok/s, tokens identical to the CPU build** (0.63 tok/s in the same session: 4.35x). Everything is on branch `e50-qpu`; details in [`experiments/e50/README.md`](../experiments/e50/README.md), and the tricks compared in [`tricks_cpu_and_gpu.md`](tricks_cpu_and_gpu.md).

Order: exact changes first, then lossy (culling) last, as for the CPU build. Each step is a test with a prediction, and is kept only if the tokens stay identical (or, for lossy steps, if the answers hold).

## Where a token's 365 ms go now (measured, 5 prompts x 32 tokens)

| Part | ms per token | Source |
| --- | --- | --- |
| QPUs running (127 launches) | about 254 | `run 65.4 s` over the run's tokens |
| Reading results back (2 MB of floats and flags for the LM head, uncached) | about 25 | `read-back 6.5 s` |
| Building the x stream | about 2 | `x 0.5 s` |
| Everything else on the ARM (norms, attention, activations, argmax over 262,144 logits) | about 85 | the remainder |

## Steps

### E50g: the GPU build's default when the LM head is on the QPUs: **done**

Gemma's default is `--cull 0.6`, and the culled head ran on the ARM, reading its rows from the model file. With 291 MB held in CMA, Linux has about 130 MB left, so those pages no longer stay cached. The default-setting run **thrashed**: the SD card read about 10 MB/s nonstop, swap was in use, and only 1 of 5 prompts finished in 25 minutes. It was stopped.

- Change (`q3pi.c`, `-DQ3_QPU` only): when the whole LM head is in GPU memory and no `--cull` was given, score the full head (exact). An explicit `--cull F` still works, with a warning.
- **Result: default run 2.75 tok/s (364 ms/token), tokens identical to the exact CPU build** (5 prompts x 32).
- Lesson: in the GPU build, nothing on the ARM may read the weights from the file every token. That also makes culling on the QPUs (E50m) the only useful way to cull.

### E50h: fp16 scales on the QPU (exact; 25 MB less memory, about 6 % fewer bytes)

The scales are stored as fp32 (4 bytes per 32 weights). As fp16 (2 bytes) the model needs 266 MB instead of 291, so the whole LM head always fits in the 320 MB CMA pool (one 2-prompt run left the last 16,384 rows on the ARM). The conversion on the QPU is exact for normal fp16 and zero (sign, exponent + 112, mantissa << 13). Subnormal fp16 scales are flagged and their rows go to the ARM; check at load how many there are.

- Layout: two blocks' scales in one 32-bit word per lane (the texture unit reads whole words), one TMU1 request per two blocks.
- Prediction: 2 % to 5 % faster (fewer bytes, but the loop grows by about 8 instructions, close to the instruction cache's limit); the whole head fits on every run.

### E50i: read back less: **done (argmax on the QPUs)**

Measured first (`perf`, GPU build): the ARM's own work is about 64 ms per token (`step_multi` 6 %, the argmax 2 %), the QPUs about 274 ms, the read-back about 30 ms. At about 302 MB per token the QPUs stream at about 1.2 GB/s, so they are mostly bandwidth-bound: fewer bytes and fewer fixed costs pay, and a shorter loop (E50j) pays less than predicted.

- Change: a second kernel for the LM head (`fused(argmax=True)`, 471 instructions): each lane keeps its best logit and row; each QPU writes 3 rows (best keys, rows, the OR of all flags). Float order is compared as integers (u ^ ((u >> 31) & 0x7fffffff), -0 taken as +0); ties go to the first row, as in q3pi's `>` loop. A flag anywhere means the whole head is recomputed with the normal kernel.
- Trap: comparing keys by `best - key` overflows (keys span all of int32; the start value is -2^31), and the first test chose wrong tokens. `imax`, then an equality test, fixed it.
- **Result: 2.75 → 2.90 tok/s (344 ms/token), tokens identical** (5 prompts x 32); read-back 6.5 → 2.1 s over the run.

### E50j: a shorter kernel loop (exact)

The loop is 459 instructions; the QPU instruction cache holds about 512, and E50e showed the float steps get expensive near that limit. Remove the hazard nops by ordering instructions, use both ALU pipes (dual issue) in the soft-float code, and share one multiply routine between the two multiplies (branch and link).

- Prediction: under 350 instructions; the large-matrix time drops from 9.85 ms toward the integer kernel's 6.5 to 7 ms, about 10 % to 20 % per token.

### E50k: overlap the ARM and the QPUs (exact)

Today the ARM waits while the QPUs run. Matrices that read the same input can go out together (q, k, v; gate, up), and the ARM can do its own work (the next norm, part of attention) where no dependency stops it.

- Prediction: q+k+v and gate+up fused save 54 launches (about 10 ms); real overlap is limited by the model's dependencies, perhaps 10 % to 20 % of the ARM's 85 ms.

### E50l: faster load

The load copies 291 MB into uncached memory (about 27 s). Write whole 64-byte lines in order, check whether a write-combining mapping is available, or save the converted layout as a file once and copy it in with large `read()`s.

- Prediction: under 10 s.

### E50m: culling on the QPUs (lossy, last)

The CPU build's `--cull 0.6` gave 1.25x with no answer changed in 45 prompts. On the GPU build the head is 168 MB of the 268 MB per token, so culling there should give more. The cluster ranges are not aligned to 16 rows, so launch the aligned cover of each chosen cluster (or one launch with a row list) and ignore the extra rows.

- Prediction: about 1.4x at 60 % (about 3.8 tok/s), the same answers as the CPU build's `--cull 0.6`.

### Also worth a test later

- Demiurge's 2-bit pass over the whole vocabulary with exact rescoring of the best candidates ([how_others_do_it.md](how_others_do_it.md)): a bounded alternative to culling.
- ZynqGPT-885K (ternary core, hashed n-gram table read at 704 bytes per token) on the Pi Zero's CPU: a separate test of capability per byte.
- Whether the cut-down firmware (`gpu_mem=16`) still runs QPU programs, now that the memory comes from CMA. It would give Linux 48 MB more. Test carefully: a bad boot setting needs the SD card in the PC (`pi/restore_gpu64.sh`).

## Before merging into main

- The GPU build compiles only with `-DQ3_QPU`; the CPU build's code and tokens are unchanged.
- Document the Pi setup the GPU build needs (KMS off, `gpu_mem=64`, `cma=320M`, root) in `pi/README.md`, with the restore files (`config.txt.pre-qpu`, `cmdline.txt.pre-cma`).
- Decide whether the QPU kernel's Python sources (`experiments/e50/qpu_fused.py`, `qpu_softfloat.py`) move next to `pi/q3qpu_code.h`, since that header is generated from them.
