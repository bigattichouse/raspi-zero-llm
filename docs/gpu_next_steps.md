# Next steps for the GPU build (E50g onward)

Plan as of 2026-12-29. Where things stand: q3pi built with `-DQ3_QPU` runs Gemma 3 270M (`gemma-3-270m-it`, Q8_0) on the Pi Zero's 12 QPUs at **3.30 tok/s, tokens identical to the CPU build** (0.63 tok/s: 5.2x; 2.74 at the start of this plan). Everything is on branch `e50-qpu`; details in [`experiments/e50/README.md`](../experiments/e50/README.md), and the tricks compared in [`tricks_cpu_and_gpu.md`](tricks_cpu_and_gpu.md).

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

### E50h: fp16 scales on the QPU: **measured, not kept**

The 8,376,320 Gemma scales include 490 subnormal fp16 values (no zeros, infinities or NaNs), so the decode had to handle subnormals exactly too: `itof` of the mantissa with 24 off the exponent. Two blocks' scales per word; the block counter's parity picks the half. Exact on random, edge-case (subnormal, zero, -0) and real matrices, and in q3pi (tokens identical).

- **Result: 2.86 tok/s against 2.90 with fp32 scales (1.5 % slower)**, 16 MB less GPU memory (275.6 against 291.5 MB). The decode adds 22 instructions and the loop (481) nears the instruction cache's ~512, which costs more than the 17 MB per token saves. Reverted; the code is in commit `ac7f34d` for when memory is short.

### E50i: read back less: **done (argmax on the QPUs)**

Measured first (`perf`, GPU build): the ARM's own work is about 64 ms per token (`step_multi` 6 %, the argmax 2 %), the QPUs about 274 ms, the read-back about 30 ms. At about 302 MB per token the QPUs stream at about 1.2 GB/s, so they are mostly bandwidth-bound: fewer bytes and fewer fixed costs pay, and a shorter loop (E50j) pays less than predicted.

- Change: a second kernel for the LM head (`fused(argmax=True)`, 471 instructions): each lane keeps its best logit and row; each QPU writes 3 rows (best keys, rows, the OR of all flags). Float order is compared as integers (u ^ ((u >> 31) & 0x7fffffff), -0 taken as +0); ties go to the first row, as in q3pi's `>` loop. A flag anywhere means the whole head is recomputed with the normal kernel.
- Trap: comparing keys by `best - key` overflows (keys span all of int32; the start value is -2^31), and the first test chose wrong tokens. `imax`, then an equality test, fixed it.
- **Result: 2.75 → 2.90 tok/s (344 ms/token), tokens identical** (5 prompts x 32); read-back 6.5 → 2.1 s over the run.

### E50j: a shorter kernel loop: **done (459 → 396 instructions)**

Of fmul's 97 instructions, 15 were hazard nops and 14 moves through `r3` to avoid two operands from one register file (fadd: 14 and 11). The `Ops` wrapper now records the soft-float operations between `begin()` and `end()` and:

1. **schedules** them: list scheduling over register, flag and conditional-write dependencies, at each step the earliest ready operation that does not read the register written by the previous instruction (459 → 419);
2. **reassigns the scratch registers between the A and B files**: constraints from every two-operand instruction (temp vs temp, temp vs a fixed register or a one-file constant, temp vs a small immediate), a local search with single moves and A-B swaps within each file's free registers, and a one-to-one renaming (asserted) (419 → 403). A first version gave 404, but only because a duplicated register pool allowed two temps the same register; the assertion now catches that.

- Exact: the soft-float test (results and flags), random and real matrices, all bit-identical.
- 2048x640: 1.46 → 1.28 ms; 16384x640: 9.85 → 8.69 ms.
- **In q3pi: 2.99 → 3.25 tok/s (307 ms/token), tokens identical** (5 prompts x 32). QPU run time over the test 64.6 → 57.8 s.
3. **dual issue**: a ready `imul24` or plain move goes on the multiply pipe of an add-pipe instruction when the two are independent, read at most one A and one B register (a small immediate counts as B) and write different files (403 → 396). Few soft-float operations fit the multiply pipe, so the gain is small: 16384x640 8.69 → 8.52 ms; **q3pi 3.30 tok/s (303 ms/token), tokens identical**.

### E50k: stack the matrices that read the same input: **done**

q, k and v (1,536 rows) and gate and up (4,096 rows) are each one GPU matrix and one launch. k and v alone are 16 row groups each, which left most of the 12 QPUs idle. The first call runs the stack and keeps all outputs; the others copy their slice if their input is byte-identical (the QPUs are deterministic, so this is exact).

- **Result: 2.90 → 2.99 tok/s (334 ms/token), tokens identical**; QPU calls 31,496 → 18,104 for the same run.
- **CMA fit is not guaranteed.** One run got only part of the LM head into CMA. With Gemma's default (`--cull 0.6` on the ARM) it then thrashed again (SD reads 10 MB/s). Fixes: (1) after each matrix is copied, `madvise(MADV_DONTNEED)` lets go of its file pages; (2) if a CMA allocation fails, drop the page cache once and retry (it was needed on the next run, and then everything fit); (3) the GPU build never defaults to ARM culling. Head rows that do not fit are computed on the ARM.

### E50l: faster load

The load copies 291 MB into uncached memory (about 27 s). Write whole 64-byte lines in order, check whether a write-combining mapping is available, or save the converted layout as a file once and copy it in with large `read()`s.

- Prediction: under 10 s.

### E50m: culling on the QPUs (lossy): **works, no gain yet**

A third kernel (`fused(glist=True)`, 397 instructions) takes its 16-row groups from a list in memory (the group number, read by every lane through the idle TMU0) and writes each group to its own output slot. q3pi picks the clusters exactly as the CPU build does, the QPUs compute the groups those clusters touch (about 7 % extra rows at the cluster edges, ignored), and the ARM runs the CPU build's comparison loop on the same (bit-identical) logits.

- **Result: the same tokens as the CPU build's `--cull 0.6`** on 5 prompts x 32; **3.32 tok/s, against 3.30 for the exact full head: no gain.** Per token the QPUs save about 49 ms, but the read-back costs about 10 ms more (157 k logits instead of 192 argmax candidates), and the ARM's cluster scoring (1,024 fp32 centroids x 640, 2.6 MB read per token) and selection cost about 39 ms.
- CPU build for reference: `--cull 0.6` 0.80 tok/s in the same session.
- To make it pay: score the centroids with VFP short vectors over a transposed copy (the same arithmetic per cluster, so the same clusters; bounded by the 2.6 MB read, about 7 ms), select clusters with a partial sort, and use an argmax kernel with a per-lane mask instead of reading the logits back. Estimate: about 3.7 to 3.9 tok/s.

### Also worth a test later

- Demiurge's 2-bit pass over the whole vocabulary with exact rescoring of the best candidates ([how_others_do_it.md](how_others_do_it.md)): a bounded alternative to culling.
- ZynqGPT-885K (ternary core, hashed n-gram table read at 704 bytes per token) on the Pi Zero's CPU: a separate test of capability per byte.
- Whether the cut-down firmware (`gpu_mem=16`) still runs QPU programs, now that the memory comes from CMA. It would give Linux 48 MB more. Test carefully: a bad boot setting needs the SD card in the PC (`pi/restore_gpu64.sh`).

## E51 (branch `e51-gpu-levers`): instruction count is the limit

- **E51a: the bandwidth ceiling, measured again.** Bulk VPM DMA streams only 0.67 GB/s (one engine shared by all QPUs, the same with 1 or 12). But texture-unit streaming with the direct launch reaches **2.30 GB/s on 12 QPUs**: E50b's 1.0 to 1.2 GB/s included the firmware launch and polling. The fused kernel ran at about 1.39 GB/s, so it is **instruction-bound**: a QPU instruction takes 4 clock cycles (16 lanes on a 4-wide ALU), 75 M instructions per second per QPU at 300 MHz. More requests in flight do not help (6: no change; 8: the GPU hangs).
- **E51b: scale x xd exact in one `mul24`.** The fp16 scale and q3pi's activation scale (rounded to fp16 precision) have at most 11 significant bits each, so their product fits fp32 exactly: no rounding (the host checks that `xd`'s low 13 bits are zero, or the call goes to the ARM). 396 → 364 instructions; **3.47 tok/s, tokens identical**.
- **E51c: the second multiply on the integer directly**: measured longer (371 instructions: the absolute value, the 41-bit product and the extra sticky cost more than `itof` saves). Not kept.
- **E51d: 6 instructions per weight word instead of 8**: the TMU load signal rides on the previous word's last instruction, and each word's last add shares an instruction with the next word's first multiply. 364 → 350; 16384x640 7.87 → 7.53 ms; **3.57 tok/s (280 ms/token), tokens identical**.
- **E51e: the ARM takes a share of the rows while the QPUs run: no gain.** Exact (tokens identical), but share 0.05 gave 3.57 tok/s (the same as none), 0.10 gave 3.41 and 0.15 gave 2.89. The QPUs' run time grows with the share (52.7 → 71 s): the ARM's own memory reads and page faults slow the QPUs more than its rows help. Kept as `Q3QPU_ARM_SHARE`, default 0.
- **E51f: the CMA fit made reliable.** Every part's buffer is now reserved before any weight is read (after one drop of the page cache and a compaction), and the upload takes them in the same order. Retries are per allocation (up to 3). 4 of 4 load runs fit the whole model, then the full test: **3.60 tok/s (278 ms/token), tokens identical**.
- **E51g: the ARM's own work in VFP short vectors, and no library calls in `quant_act`** (both builds, ARMv6 only). Profile first: with the QPUs doing the matrices, the ARM waits 68 % of the time; of its own work, attention is most (the value accumulation `o += p * v` 46 % of `step_multi`, the query-key dots 32 %), then `quant_act` (`lrintf` and `fmaxf` as library calls, about 4 % of the token).
  - `o += p * v`: 8 elements per `vmla` (`FPSCR.LEN = 8`, scalar `p`), the same multiply-then-add per element.
  - The query-key dots: Gemma's 4 query heads share one key head, so their 4 sums run as one 4-wide `vmla` per element (the queries transposed once per token), each lane in the original order.
  - `quant_act`: `lrintf(x)` for |x| < 2^22 as the bits of x + 1.5 * 2^23 (round to nearest even, the same integer), and `fmaxf` as a compare (no NaNs).
  - **Tokens identical on both builds** (5 prompts x 32). **GPU build: 3.60 → 3.84 → 4.00 tok/s (250 ms/token).** CPU build: 0.65 → 0.64 tok/s (unchanged within noise: its matrices are 97 % of a token).
- **E51h: the second multiply with known operand widths** (22 x 19 bits, 2 `mul24`s, a 1-bit normalization): 265 → 262 instructions only; the general multiply is already tight after scheduling. Not kept.
- **E51i: culling pays now.** The cluster scores in VFP short vectors (8 clusters per `vmla` over a transposed copy of the centroids, each sum in the original order; both builds), and in the GPU build the cluster selection as one sort by (score descending, index ascending), the order the scan produces. **GPU build `--cull 0.6`: 3.32 → 4.15 tok/s (241 ms/token), the same tokens as the CPU build's `--cull 0.6`** (the default stays the exact full head, 4.00 tok/s). CPU build `--cull 0.6`: tokens unchanged, 0.75 tok/s (0.80 in an earlier run: noise, or the 2.6 MB copy costing page cache; to recheck). Still to do: an argmax kernel with a per-row mask and a tie check, instead of reading back about 19 ms of logits per token.
- **E51j: the culled head's argmax on the QPUs.** A fourth kernel (`fused(argmax=True, glist=True)`, 376 instructions): each list word is the group number and a 16-bit mask of the rows inside chosen clusters; masked lanes take part as the smallest key; an exact tie with a lane's best sets bit 30 of its row. The host takes the result only if the maximum is unique (one lane at the top key, no tie inside it), which is then the CPU build's choice; otherwise it reads the logits and runs the CPU build's loop. **`--cull 0.6`: 4.15 → 4.45 tok/s (225 ms/token), the same tokens as the CPU build's `--cull 0.6`**; the exact default stays 4.0 tok/s, tokens identical.
  - **A bug found on the way:** the list kernel's setup did `mov(ra8, ra2)` then `isub(ra8, ra8, r1)`, which reads a register-file value right after writing it (undefined on the QPU). It had read the right value by luck; a one-constant change in the code layout exposed it (wrong scales, 326 k rows flagged). Fixed to `isub(ra8, ra2, r1)`; the rest of the hand-written code was checked for the same pattern. (The scheduled soft-float code cannot have it: `Ops` inserts a nop or reorders.)
- **E51k: a 3-instruction range check** (`(E - 1) | (E + 1)` has bits above 7 exactly when E <= 0 or E >= 255; no flags or conditional moves; a row's flag is now "bits above 7"). 349 → 345 instructions; exact (soft-float test with flags, real matrices, both q3pi modes); speed unchanged within noise (3.99 tok/s exact, 4.42 with `--cull 0.6`).
- **Load time is at the SD card's limit.** About 30 s, warm or cold (the reservation drops the page cache, and the GPU copy leaves no room to cache the file anyway). The card reads 11.5 to 11.7 MB/s, buffered or direct, near the Pi Zero's default SD bus limit (12.5 MB/s), so reading 290 MB takes about 25 s by itself. Faster needs the SD bus overclock (`dtparam=sd_overclock`), a boot change: deferred with the clocks.
- **The CPU build's `--cull 0.6` timing (E51i) was noise:** 0.85 tok/s on a third run, tokens unchanged.
- **Earlier: the CMA fit was fragile.** One run left the last 16,384 head rows out (2.88 tok/s), then three separate allocations needed a retry. Now, on a failed allocation, q3pi drops the page cache and compacts memory (`/proc/sys/vm/compact_memory`) before trying again, up to 3 retries in total. A sturdier fix: allocate every buffer before reading the model file, or fewer, larger buffers in the right order.

## Proposal E52 (needs a decision): an exact wide accumulator instead of the float chain

**Why.** Per 32-weight block the GPU spends about 48 instructions on the integer dot product and about 250 on the three IEEE fp32 steps (scale x xd, x the integer, + the row sum). The float work is about 6x the integer work. The current reference (q3pi's `acc += (scale * xd) * (float)s`) rounds after every step, so the GPU has to reproduce each rounding.

**The change.** Accumulate each row exactly in a wide fixed-point integer and round once at the end:

- `scale * xd` is already exact (both have at most 11 significant bits, E51b); times the block integer (|s| < 2^19) it is an exact product of at most 41 bits.
- Add the products into a two's-complement accumulator of 3 words (96 bits), aligned to a per-input exponent base (the largest exponent among the blocks). The measured exponent spread of the weight scales within a row is at most 4 (Gemma, 5 matrices); the activation scales add their own spread. A row whose spread does not fit sets the flag and is redone on the ARM, so it stays exact.
- Per block: 2 `mul24`s, a variable shift across words and a 3-word add with carry: an estimated 25 to 35 instructions instead of about 250. The QPU time per token falls perhaps 2.5x to 3x: **an estimated 6 to 8 tok/s**.

**Measured accumulator width (2026-12-29).** The exponent spread of the activation scales `xd` within one input vector, over every QPU call of a 5 prompts x 32 run (34,104 vectors): 0: 5, 1: 162, 2: 1,973, 3: 5,885, 4: 5,814, 5: 3,037, 6: 961, 7: 200, 8: 37, 9: 20, 10: 10; none above 10. With the weight scales' spread (at most 4 within a row), a 41-bit product and a sum of up to 64 blocks (6 bits), the exact sum needs about 41 + 14 + 6 = **61 bits: a two-word (64-bit) accumulator** covers every vector seen. A row that does not fit is flagged and redone on the ARM. Two words make the per-block cost smaller still (a 64-bit add with carry).

**Agreement and accuracy, measured (2026-12-29, x86, `-DQ3_EXACTSUM`, a test-only build option in `pi/q3pi.c`).** 40 chat prompts x 64 tokens, full LM head, against the current build: 16 of 40 identical; the others diverge at tokens 0, 0, 1, 3, 7, 10, 17 ... 62 (1,246 of 1,934 tokens before the first difference). Against a `long double` sum of the same products (2 prompts, 16 M rows): **the exact sum's largest relative error is 5.96e-8 (half an ulp: correctly rounded); the current float chain's is 0.40**, on rows whose blocks cancel. The divergences come from the current reference's error, not from the new one. **KL against the exact fp32 model** (`q3lm --dump-logits`, `data/eval.ids`, 1,792 tokens, every 8th position; q3pi's new `--score IDS --dump-logits FILE STRIDE`, x86 builds):

| Arithmetic | KL mean | KL p99 | KL max | top-1 |
| --- | --- | --- | --- | --- |
| current float chain | 8.04e-3 | 8.55e-2 | 0.180 | 92.4 % |
| **exact sum** | **7.59e-3** | **5.75e-2** | **0.104** | **93.8 %** |

**Correction (2026-12-30, E58).** These KL numbers came from x86 builds with GCC's default floating-point contraction (fused multiply-add). With `-ffp-contract=off` (no FMA), which is the arithmetic the Pi computes (the Pi GPU build's logits are bit-identical to that x86 build, all 224 x 262,144 values), the order reverses: float chain 6.51e-3 (p99 3.8e-2, max 0.062, top-1 94.2 %), exact sum **8.09e-3** (p99 7.3e-2, max 0.105, top-1 95.5 %). At this size (224 scored positions) the KL difference between the two arithmetics is noise, and its sign depends on compiler flags. **E52 is not more accurate by KL.** What E52 does give stands: every row sum correctly rounded (0.5 ulp against the float chain's worst case of 0.40 relative) and identical tokens from the CPU and GPU builds. The cause of the earlier 6.95e-3 vs 7.59e-3 puzzle: E54's RoPE rounding line was fused differently by GCC on x86; without FMA the E52 and E54 builds are bit-identical.

Original text: the exact sum is closer to the real model, most of all in the tails. The two arithmetics' logits differ by 0.23 on average (up to 4.4): the per-block rounding chain costs real accuracy. (x86 runs here use `OMP_NUM_THREADS=6`: this machine is shared, load ~29, and 16 threads collapse to 1.8 s per token.)

**Decision (2026-12-29): the user prefers "exact without error": E52 goes ahead on branch `e52-exact-sum`.**

**E52 built (branch `e52-exact-sum`).**

- **The reference** (`exact_row` in `pi/q3pi.c`, both builds): each term m_f x m_x x s is an exact integer of at most 41 bits times a power of two. The terms are added in an int64 when their exponents spread by at most 15, else in a 512-bit integer, then rounded once to fp32 (nearest even, with subnormals and overflow). Checked on 200,000 generated rows (subnormal scales, zero blocks, full-precision and subnormal xd, huge spreads) against exact rationals: **0 differ** (`experiments/e50/exact_row_test.c`, `exact_row_check.py`). `-DQ3_FLOATCHAIN` keeps the old float chain (CPU builds only).
- **The QPU kernel**: per block, one `mul24` for m_f x m_x, two for x |s| (10-bit and 9-bit halves), the 41-bit product shifted by the exponent offset into a 64-bit two's-complement sum. **The QPU's add and subtract set the C flag** (carry / borrow, checked on 16 pairs), so a 64-bit add is 3 instructions. Once per row: one 64-bit → fp32 rounding. A running maximum of the offset flags a row that needs more than 15 (the ARM redoes it). The scale stream holds m_f << 21 | sign << 20 | offset << 12 per block, plus the row's exponent base. The x stream starts with the vector's base and holds m_x << 21 | offset per block. **345 → 264 instructions.**
- **Results**: bit-identical to the exact reference on random and real Gemma matrices. 16384x640 7.5 → 6.9 ms. The kernel is no longer instruction-bound (its instructions alone would take about 2.3 ms); it runs at about 1.7 GB/s against 2.3 GB/s for pure streaming. More requests in flight (4 to 7) and the L2 alias for the x stream did not help. **q3pi: 4.44 tok/s exact (225 ms/token), tokens identical to the E52 CPU build** (5 prompts x 32), against 4.0 with the float chain.
- Note: the x86 and ARM CPU builds do not give identical tokens (gcc contracts multiply-adds into FMA on x86, `-march=native`), with either arithmetic. The comparison that counts is the ARM CPU build against the GPU build.
- **The CPU build's fast form** (each row's exponent base precomputed at load, the activation scales split once per call, one pass with two rows and PLD, the term added branch-free): **0.31 → 0.61 tok/s** (the float chain: 0.64), the same tokens as the two-pass form on x86 and ARM.
- **Both modes, 5 prompts x 32:**

| Build | exact | `--cull 0.6` |
| --- | --- | --- |
| CPU (E52) | 0.54 to 0.61 tok/s | 0.76 tok/s |
| **GPU (E52)** | **4.41 tok/s**, the CPU build's tokens | **4.80 tok/s**, the CPU build's tokens |

(Side finding: the x86 OpenMP build took 69 minutes, 570 CPU-minutes, for the 40 prompts that the single-threaded exact-sum build ran in 4: the per-row OpenMP loops thrash on these small matrices. Worth fixing for the x86 build.)

**The catch.** It is more accurate than the current float chain (one rounding of the exact sum instead of 3 per block), but it is a *different reference*. The tokens would differ from the current CPU build's after some point, so **both builds would switch** (on the ARM: `smull`/`umull` 64-bit products and a 3-word add; possibly faster than the VFP chain there too). The bar would be: tokens identical between the two new builds, and KL against the fp32 model at least as good as today's (to measure on x86).

## E53 (branch `e53-multipos`, from main after the E52 merge)

- **Prompt-lookup speculative decoding: does not pay here (tiny test, offline).** Greedy output is deterministic, so drafting can be simulated on outputs already made: propose the k tokens after the latest earlier match of the last n tokens, count how many the model produced. On the 5 prompts x 32: 1.11 to 1.26 tokens per verification step; on the 40 chat prompts x 64: 1.03 to 1.12. Verifying 2 to 4 positions costs more than that. It would pay only for repetitive output (editing, code). Not built.
- **Where the decode kernel's time goes** (16384x640, timing variants with parts removed, `E53_DROP`): full kernel 6.9 to 7.4 ms; no scale loads 6.9 to 7.15; no activation uniforms 6.65 to 6.75; no E52 arithmetic 6.6 to 6.7; all three removed 5.7 ms, against about 4.6 ms for pure streaming (10.5 MB at 2.3 GB/s). The kernel is at about 80 % of the streaming ceiling; each part costs about 5 %, and the rest is the integer loop's own structure. No single big lever is left inside it.
- **No LM head for prompt tokens before the last.** q3pi ran the full head (168 of 268 MB) for every prompt token and used only the last one's result. Now `step_multi` with no output skips the final norm and the head (also for the draft model's prompt and catch-up steps). **Tokens identical** (x86; GPU build exact and `--cull 0.6`; CPU build). **Prompt speed: GPU build 4.5 → 8.3 tok/s, CPU build 0.6 → 1.3 tok/s.** Decode unchanged (GPU 4.45 exact, 4.83 culled).

## E54 (branch `e54-exact-routes`): the remaining exact routes

- **RoPE rounding without `nearbyintf`, `rmsnorm`'s output in VFP short vectors** (both builds; the same values): GPU decode 4.45 → 4.49 tok/s, CPU prompt 1.3 → 1.5 tok/s, tokens identical.
- **Two prompt tokens per QPU pass** (`fused(npos=2)`, 418 instructions). Each texture load serves both vectors (8 multiply-adds per word, alternating into two sums), the exact sum runs twice per block into two 64-bit accumulators, and each group writes 3 rows. Bit-identical for both positions on random and real matrices. One pass costs about 0.55x two single passes (2048x640: 1.16 against 2.17 ms). In q3pi the prompt is cached two tokens at a time (`step_multi(n = 2)`, the same arithmetic per position), the last token alone with the head. Layer matrices get the 2-position areas; the head does not (294 MB in CMA). **Prompt 8.5 → 11.1 tok/s, tokens identical.** Inspiration: batched prefill (GEMM instead of GEMV; llama.cpp's prompt batches).
- **The CPU build's prompts two at a time** (a 2x2 SMLAD kernel: two weight rows x two positions, each unpacked word used twice): exact, but **slower**, 1.3 against 1.5 tok/s (5 prompts, repeated). The four interleaved dot chains spill registers on the ARM11. Not kept; the CPU build processes prompts one token at a time.
- **TMU requests in flight, with the E52 kernel**: 4 against 7, three runs each: 6.60 to 6.75 ms against 6.78 to 6.93. 4 stays.
- **Where the exact routes end.** Decode: the GPU kernel is at about 80 % of the streaming ceiling, and removing any one component (scale stream, activation uniforms, the exact-sum arithmetic) saves about 5 %. The ARM's own work is about 30 ms per token, spread over attention, norms and quantization (already in VFP vectors where exact). Prompts: two tokens per pass on the GPU; on the CPU one at a time (2x2 was slower). What is left needs a different trade: lossy formats (fewer bytes per weight), clocks, or more hardware.
- **Exact levers not yet tried** (2026-12-30):
  - **QPU thread mode: not available to our programs (E56, checked 2026-12-30).** The VideoCore IV 3D Architecture Reference Guide (Broadcom, 2013), page 21: "For 3D fragment shader use, each QPU can execute two separate program threads if both the fragment shader programs are marked as threadable", and "the QPU can only run two threads for programs that are marked as threadable". General-purpose programs enter through the `V3DPRQPC` / `V3DPRQUA` request queue (our direct launch), which has no threadable marking, so they always run single-threaded. The only route would be to run the kernel as a fragment shader through the 3D pipeline (binning and rendering control lists, the tile buffer, a full-screen quad): a large detour for at most about 1.2x. Not pursued.
  - **Huge pages for the CPU build: not available (E56).** The Pi Zero's ARMv6 kernel has no transparent huge pages (no `/sys/kernel/mm/transparent_hugepage`, no huge-page lines in `/proc/meminfo`): 32-bit ARM without LPAE cannot map them. Closed.
  - **Overlapping ARM work with the QPUs: analysed, not built (E56).** In a decode step every ARM stage needs the result of the QPU call before it: RoPE and attention need q, k, v; the residual and norm need the output projection; the activation needs gate and up; the next token's embedding needs the head's argmax. What could overlap (building the next x stream, merging argmax candidates between head parts) is a few milliseconds per token at most.
  - **3 or 4 prompt positions per pass**: the 2-position kernel is 418 instructions, and 4 would exceed the ~512-instruction cache and the registers. Needs thread-mode-style leanness too.
  - Deferred, also exact: clocks (`sdram_freq`, `core_freq`, `v3d_freq`; heat), the SD bus overclock (load time), the cut-down firmware (memory, not speed), a second Pi Zero (tensor parallel).
- The inspirations, with sources, are gathered in [`inspirations.md`](inspirations.md).

## E60 (2026-12-30): exact by default, wide inputs exact on the QPUs

- `--cull` defaults to 0 for every model (lossy options opt-in).
- Wide inputs: raw kernels return exact 64-bit row sums per exponent range (`Q3QPU_CODE_RAW`, one range a
  pass; `Q3QPU_CODE_RAW2`, two ranges a pass with two sums); the ARM adds them in 128 bits and rounds once.
  No rows redone on the ARM; checked bit for bit (`Q3QPU_WIDECHECK=1`). Gemma never has wide inputs (speed
  unchanged, 4.47 tok/s, tokens identical); Qwen3 and MiniCPM do. Details: `experiments/e60/README.md`.
- **Exact speed on the Zero is considered done** (see the status in `next_experiments.md`); no clock changes.

## Levers left (as of 2026-12-29, at 3.30 tok/s exact; see E51 above for what changed)

Exact (tokens identical):

1. **A multi-position kernel + speculative decoding.** Read the weights once for 2 to 4 positions. Faster prompts (now about 3.5 tok/s: estimate 2x to 3x), and exact draft-and-verify with prompt lookup (the continuation of an earlier matching n-gram, no draft model). The CPU build could not use it (compute-bound); the GPU build is bandwidth-bound. Estimate 1.3x to 2x on decode, depending on how repetitive the text is.
2. **Bulk VPM DMA instead of texture-unit reads.** The QPUs stream at 1.1 to 1.5 GB/s; the LPDDR2 peak is about 3.6 GB/s. A small bandwidth test first, then decide.
3. **The ARM's ~60 ms per token in VFP short vectors** (attention dot products, norms, quantization), keeping each value's operation order: 20 to 30 ms.
4. **Tensor parallelism across two Pi Zeros** (TPI-LLM's star all-reduce, [how_others_do_it.md](how_others_do_it.md)). Perhaps 1.3x to 1.5x, and a model too large for one board (Qwen3-0.6B) would fit on two. Needs a second Zero.
5. Overlap of ARM and QPU work, and lossless compression of the weights: probably small; tiny tests only.

Lossy (after the exact ones; KL and task checks):

6. **4-bit weights where they are tolerated, with AWQ scaling** (TinyChatEngine) and the nibble-interleaved layout for the QPU unpack. First a KL test on x86 (`q3lm`): plain Q4, AWQ Q4, and a mixed 4/8 plan from the per-matrix tolerances already measured. Up to about 1.5x on the converted matrices.
7. **Make culling pay** (E50m): about 3.7 to 3.9 tok/s.

## Deferred: clocks and the OS image (noted 2026-12-29)

**Clocks (deferred: no extra heat for now).** The Pi Zero runs at stock: ARM 1,000 MHz, GPU core 400 MHz, V3D (the QPUs) 300 MHz, SDRAM 450 MHz (`vcgencmd`); 39 °C idle, 53 °C under the GPU build, never throttled. The GPU build is mostly bound by memory bandwidth, so `sdram_freq`, `core_freq` and `v3d_freq` in `config.txt` are the largest untried lever. Overclocking changes speed only, so the tokens must stay identical, and the exactness tests would confirm that. If it is tried later, raise one clock at a time (e.g. `sdram_freq=500` first), and check temperature, `vcgencmd get_throttled` and identical tokens at each step. It is a boot-config change: keep `pi/restore_gpu64.sh` (SD card in the PC) ready.

**Trimming the OS image: little to gain for speed.** Raspberry Pi OS Lite is already small here: about 80 MB used and 346 MB available before q3pi loads, 13 services running (ssh, NetworkManager, wpa_supplicant, bluetooth, avahi, cron, the systemd basics), all idle during a run, and 2.5 GB of 6.8 GB on disk. Removing bluetooth, avahi, Wi-Fi and cron would free perhaps 10 to 20 MB and a few wake-ups. That is worth it for a dedicated appliance image, but tokens/s is set by GPU bandwidth and q3pi's own ARM work. The one memory win would be the cut-down firmware (`gpu_mem=16`, 48 MB more for Linux), if the QPUs still run under it. That is untested, and also a boot change.

## Before merging into main

- The GPU build compiles only with `-DQ3_QPU`; the CPU build's code and tokens are unchanged.
- Document the Pi setup the GPU build needs (KMS off, `gpu_mem=64`, `cma=320M`, root) in `pi/README.md`, with the restore files (`config.txt.pre-qpu`, `cmdline.txt.pre-cma`).
- Decide whether the QPU kernel's Python sources (`experiments/e50/qpu_fused.py`, `qpu_softfloat.py`) move next to `pi/q3qpu_code.h`, since that header is generated from them.
