# E48: q8_0 dot product on the Raspberry Pi Zero (ARMv6)

First measurements on a real board (2026-12-28). Raspberry Pi Zero W (revision 9000c1): ARM1176JZF-S at 1 GHz (`perf`: 1.000 GHz under load), 16 KB L1 data cache, VFPv2, no NEON, no hardware prefetcher, 512 MB. Raspberry Pi OS Lite 32-bit (Trixie), gcc 14.2, `-O3 -mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard`.

## Question

The Zero baseline (`q3pi-armv6`, plain C dot product) decodes Gemma 3 270M at 0.25 tok/s (4,008 ms/token), 2x to 8x below the 0.5–2 tok/s prediction: about 15 cycles per weight. Where do the cycles go, and what exact (output-identical) kernel change helps?

## Kernels (`armv6_dot.c`)

All give the same int32 per block (checked on every block: 0 mismatches).

- `plain`: `s += a[i] * b[i]` over 32 int8 pairs (what the engine had).
- `smlad`: ARMv6 SIMD32. `SXTB16` unpacks bytes 0 and 2 of a word (or 1 and 3 with `ROR #8`) into two int16 lanes; `SMLAD` adds both 16 × 16 products to an accumulator in one instruction. The pattern is CMSIS-NN's for int8 on Cortex-M4/M7.
- `smlad_x`: as `smlad`, with the activations unpacked to int16 pairs once per vector.
- `smlad2`: `smlad` with two accumulators, so `SMLAD`'s result latency does not serialize the chain.
- `+bits` / `+none`: the block scale from bit operations instead of the 256 KB fp16 table, or no scale (cost check only).
- `PF=n`: `PLD` (`__builtin_prefetch`) n bytes ahead in the weight row.

## Results (ns per weight; 1 ns = 1 cycle)

Matrix size sweep, no prefetch:

| Rows × 640 | Bytes | plain | smlad | smlad_x | smlad, no scale |
| --- | --- | --- | --- | --- | --- |
| 16 | 10 KB (in L1) | 7.81 | 5.57 | 5.47 | 5.47 |
| 64 | 42 KB | 9.13 | 7.06 | 6.76 | 6.84 |
| 512 | 340 KB | 11.74 | 9.72 | 9.36 | 9.54 |
| 2,048 | 1.4 MB | 11.82 | 9.81 | 9.44 | 9.62 |
| 8,192 | 5.4 MB | 11.85 | 9.84 | 9.47 | 9.63 |

Two accumulators, then prefetch (2,048 rows):

| Kernel | PF = 0 | 64 | 128 | 256 | 512 |
| --- | --- | --- | --- | --- | --- |
| plain | 11.86 | 8.64 | 8.66 | 8.67 | 8.83 |
| smlad2 | 8.80 | **5.93** | 5.94 | 6.09 | 6.16 |

- **In this test the fp16 scale table is not the cost**: removing the scale entirely saves under 0.2 ns. But only 1,024 scale values occur here, so the table stays cached; in the real model it is the cost (see "In the engine").
- **Compute, not bandwidth, sets most of it**: 5.5 ns/weight with the matrix in L1. `perf`: 0.63 instructions per cycle.
- **The ARM11 has no hardware prefetcher**, so every new cache line of weights stalls: DRAM adds about 4 ns/weight. `PLD` 64 bytes ahead removes most of it (8.80 → 5.93).
- **smlad2 + PLD is 2.0x the plain loop** (11.86 → 5.93), exact.

## In the engine

`pi/q3pi.c`: the `__ARM_FEATURE_SIMD32` path of `dot32_i8` is `smlad2`, and both matrix loops prefetch 64 bytes ahead on ARMv6-class targets (`PREFETCH_W`). Other targets are unchanged (x86 tokens identical).

| Pi Zero, Gemma 3 270M, 5 prompts × 32 tokens, full LM head | Decode | Tokens |
| --- | --- | --- |
| plain C (zig static build) | 0.25 tok/s, 4,008 ms/token | baseline |
| smlad2 + PLD (gcc native) | 0.38 tok/s, 2,612 ms/token (1.53x) | identical to baseline |
| + RoPE inverse frequencies cached (no `powf` per call) | about 2,638 ms/token on one prompt: no measurable change (E47b predicted under 1 %) | identical |
| + fp16 scale from bit operations, table only for zero/subnormal/inf | **0.49 tok/s, 2,027 ms/token (1.98x)** | identical to baseline |

**Profile** (`perf record -e cpu-clock`; the BCM2835 has no PMU interrupt, so hardware sampling fails): `matvec_rows` 60.8 %, `matmul_n` 36.7 %, everything else 2.5 %. The matrix kernel is the whole token.

**The scale table was the cost in the real model**, though not in the microbenchmark: the 256 KB table fits neither the 16 KB L1 nor (for the ARM) the L2, and real scales spread over many exponents and mantissas, so lookups miss. (A count of distinct scales was not reliable: the file slice used was not aligned to blocks. The measured 1.29x is the evidence.) The bit conversion is exact for normal numbers and is checked against the table for all 65,536 values at start-up. The earlier "not the cost" result came from a test with only 1,024 distinct scales: a microbenchmark has to use the real data distribution.

The engine was then at about 7.6 ns per weight (2,027 ms / 268 M), against 5.9 in the microbenchmark.

### Further steps (same 5 prompts × 32 tokens)

| Step | Decode | vs baseline | Tokens |
| --- | --- | --- | --- |
| + two rows per pass in the decode loop (`dot32x2_i8`: one activation load and unpack for two weight rows; blocked GEMV from `../Compiled-Model`) | **0.65 tok/s, 1,537 ms/token** (1.32x on the step) | **2.61x** | identical |
| + VFP RunFast (flush-to-zero, default NaN; `-DQ3_RUNFAST`) | 0.66 tok/s, 1,506 ms/token (2 %) | 2.66x | identical |

Two rows per pass in the prompt path too (`matmul_n`): tokens identical, whole run 381 → 366 s (about 4 %, within what one run can show). Prompts already reuse each weight block across up to 9 positions, so there is less to gain.

RunFast's 2 % is within what one run can show (run-to-run spread not measured); it stays an opt-in flag. The model rarely produces denormals, so the VFP11 rarely traps.

The engine is now at about 5.7 ns per weight (1,537 ms / 268 M), the microbenchmark's single-row figure.

### Culling last (lossy)

On the best exact build (two rows, no RunFast), compared with the exact Pi output:

| `--cull` | Decode | vs exact best | vs baseline | Same answer, Pi (of 5) | Same answer, x86 (of 40 new prompts) |
| --- | --- | --- | --- | --- | --- |
| off | 0.65 tok/s, 1,537 ms | 1.00x | 2.61x | 5 | 40 |
| **0.6** | **0.81 tok/s, 1,234 ms** | **1.25x** | **3.25x** | **5** | **40** |
| 0.5 | 0.86 tok/s, 1,166 ms | 1.32x | 3.44x | 4 (prompt 2 diverges at token 8) | 39 |
| 0.4 | 0.95 tok/s, 1,057 ms | 1.45x | 3.79x | 3 (tokens 8 and 30) | 38 |
| 0.3 | 1.03 tok/s, 973 ms | 1.58x | 4.12x | 3 (tokens 8 and 30) | 33; top-1 99.78 %, reverse KL 9.3e-3 ([vocab_culling.md](../../docs/vocab_culling.md)) |
| 0.2 | 1.13 tok/s, 883 ms | 1.74x | 4.54x | 1 (tokens 1, 7, 12, 30) | 27; top-1 99.61 %, reverse KL 1.4e-2 |

The 40 x86 prompts (`data/chat40.txt`, `data/chat40.ids`: facts, how-to, code, lists, translation, arithmetic, short poems) use the same chat template as the 5 originals (checked token for token). **`--cull 0.6` is now q3pi's default for Gemma 3**: no answer changed in 45 prompts, 1.25x on the Pi. The other models default to the full LM head: at 0.6 Qwen3-0.6B kept 5 of 5 answers but Qwen3-1.7B only 3 of 5. `--cull 0` gives the exact output. That is evidence, not a guarantee: one prompt in 40 already changes at 0.5. The Pi and x86 agree on which of the 5 original prompts change at 0.2 and 0.3. The LM head is 63 % of the weights, so culling gains more on the Zero (1.58x at 30 %) than the matrix tricks did one by one.

## Side finding: x86 tokens depend on FMA contraction

Caching RoPE's inverse frequencies (the same expression, computed once per base instead of on every call) changed the x86 tokens. With `-ffp-contract=off` the old and new code give identical tokens: GCC's default contraction of `a*c - b*s` into an FMA depends on the code around it, so a pure refactor changes the rounding. The ARMv6 VFP has no fused multiply-add. For exactness checks on x86, build with `-ffp-contract=off`.
