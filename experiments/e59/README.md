# E59: morsel G2 (Morse in, Morse out) on the Pi Zero

2026-12-30. Branch `e59-morsel-g2`. The model is `../morsel`'s G2: the Gemma 3 270M body
trained with a 4-symbol Morse interface (`vocab_size = 4`, sym4: word gap, letter gap, dot, dash;
2.98 symbols a character), 100.3 M parameters, no token table. Plan and context:
`../morsel/spec/pi_target.md`.

## What changed in q3pi

- `tools/export_morsel.py CONVERTED_DIR runs/g2/checkpoint.pt OUT [HEAD_SCALE]`: the training
  checkpoint as a model folder (+ `morse.json`). `tools/make_q3pi.py OUT - g2.q3pi`: **106.8 MB**
  (stock Gemma 3 270M: 289.7 MB). `-` = one cluster (nothing to cull in a 4-way head).
- Header flag bit 3 (`MORSE`): no √D embedding scale (morsel feeds `inputs_embeds`), the second
  norm's weights (`model.unit_norm.weight`), then the vector to unit length before the head. The head
  scale (×8) is folded into the head weights: a power of two changes only the fp16 block scales.
- **Converter bug found:** newer transformers configs keep the RoPE bases in `rope_parameters`;
  `make_q3pi.py` read only `rope_theta` / `rope_local_base_freq`, so both bases became 1e6 (local
  layers wrong). The first G2 run wrote near-Morse ("anb sappl"); logits matched PyTorch at position 0
  and drifted with context. Fixed. The existing models' configs have no `rope_parameters`: their files
  are unchanged.

## Exactness

| Check | Result |
| --- | --- |
| x86 q3pi vs PyTorch fp32 (morsel's `Interface`), 223 positions | logits within 0.065, top symbol identical at 223 of 223 |
| Greedy, 5 prompts × 180 symbols, x86 q3pi vs PyTorch | **identical** (e.g. "once upon a time " → "there was a little girl named lily. she loved to play") |
| Pi Zero GPU build vs x86 q3pi | identical (900 symbols) |
| Pi Zero CPU build vs x86 q3pi | identical (900 symbols) |

## Speed on the Pi Zero W (stock clocks, GPU mode: cma=320M, gpu_mem=64)

| Build | Run | Decode | Prediction (`spec/pi_target.md`) |
| --- | --- | --- | --- |
| CPU (`gcc -O3 -mcpu=native`) | 5 prompts × 180 symbols | **1.38 sym/s** (726 ms) | ~1.7 |
| GPU (`-DQ3_QPU`) | 5 prompts × 180 symbols | **4.45 sym/s** (225 ms) | ~10 |
| GPU | 31-symbol prompt + 16 | 6.42 sym/s (156 ms) | |
| GPU | 31-symbol prompt + 64 | 5.77 sym/s | |
| GPU | 31-symbol prompt + 400 | 3.64 sym/s (275 ms) | |

Prompts: 8.0 sym/s (GPU), 1.5 (CPU). 39.5 °C after the runs.

**The GPU prediction failed** (10 predicted, 6.4 at the shortest context). It assumed speed follows
weight bytes (107 MB at ~1 GB/s). With the LM head gone, the step is no longer bandwidth-bound: at
short context about 78 ms of QPU run time, 59 ms of read-back and about 9 ms of flagged rows on the
ARM per symbol. Then it slows with context (attention on the ARM: 4 query heads × 256 per layer, and
Morse contexts are ~12× longer than token contexts for the same text).

## Why rows are redone on the ARM

About 720 to 750 rows per symbol (one `down_proj`, 640 rows, plus some). Measured in PyTorch
(`g2_xd.py`, 223 positions): the input of `down_proj` (gelu(gate) × up) spreads over up to **23
octaves** of block scale within one vector (p99 23, mean 7.6), against at most 10 for stock Gemma
(E52); the other matrices' inputs spread 5 to 6. Some blocks are near zero after GELU. A vector whose
spread does not fit the 64-bit exact sum is flagged, and every row of that product is redone on the
ARM (exact, slower). The weights are not the cause (row scale spread ≤ 5, as stock).

## Where a G2 step goes (GPU build, 31-symbol prompt + 64)

Stock Gemma 3 270M with the same build and settings, for comparison (19-token prompt + 64):

| Per decode step | Stock Gemma | G2 |
| --- | --- | --- |
| decode | 226 ms (4.42 tok/s) | 173 ms (5.79 sym/s) |
| QPU run | ~122 ms (includes the 262k-row head) | ~78 ms |
| read-back **including flagged rows redone on the ARM** | ~7 ms (0 rows redone) | **~50 ms** (~750 rows) |

So about 43 ms of a G2 step is the flagged `down_proj` rows. Without them: about 130 ms, **~7.7 sym/s**
at short context (an estimate). That makes the flagged rows the first lever, then attention for long
contexts.

**An exact route for the wide vectors (proposal):** split the input blocks of a wide vector into two
exponent ranges, each inside the 64-bit window; run the kernel once per range with the other range's
blocks set to zero, and have it return the raw 64-bit accumulators (not the rounded float) for these
calls; add the two on the ARM in 128 bits, aligned, and round once. The result is the same correctly
rounded sum as `exact_row`, so tokens stay identical. Cost: two passes over `down_proj` for about 6 %
of its calls, against about 43 ms of ARM work per step now.

**First step, exact (2026-12-30):** `exact_row_big` (the general 512-bit path the flagged rows take)
stops each carry or borrow once it is gone, and takes the top 64 bits with word operations. Bit-identical
to the old function on 3,000,000 random cases (wide spreads, cancellation, subnormal and overflowing
results; x86 test harness linking both versions); G2 symbols identical on x86 and on the Pi. Pi GPU build:
31-symbol prompt + 64: 5.87 → **6.20 sym/s**; 5 prompts × 180: 4.45 → **4.66 sym/s**. The flagged rows
still cost about 37 ms a step: they are redone one row at a time (about 45 µs a row). The two-range
kernel (above) is the real fix.

**Second step, exact (2026-12-30): a 128-bit path for wide inputs.** When an input's activation scales
spread by more than 10 octaves, `matvec_rows` sums every row in a two-word (128-bit) accumulator in one
pass, with the dot products computed once (before: a failed int64 pass, then `exact_row` from scratch with
the 512-bit path). `round_f128` rounds once, like `round_f32`. Tests: 1,280,000 random rows (12,867 wide
calls, spreads up to 30 octaves, cancelling rows) bit-identical to `exact_row`; G2 symbols identical on x86
and on the Pi; x86 speed unchanged (72 vs 73 tok/s back to back). Pi GPU build:

| Run | before E59 | step 1 | step 2 |
| --- | --- | --- | --- |
| 31-symbol prompt + 64 | 5.87 sym/s | 6.20 | **6.74** |
| 5 prompts × 180 | 4.45 sym/s | 4.66 | **4.99** |

The flagged rows now cost about 23 µs each (about 11 ns a weight, one row at a time); read-back with
them is 1.9 s against 4.0 s. The two-range kernel would remove most of the rest.

## Context length (after both exact steps)

Pi GPU build, 31-symbol prompt, decode averaged over n symbols:

| n | average position | decode | ms per symbol |
| --- | --- | --- | --- |
| 16 | ~39 | 7.42 sym/s | 135 |
| 200 | ~131 | 5.23 | 191 |
| 400 | ~231 | 3.95 | 253 |
| 800 | ~431 | 2.95 | 339 |

About **0.55 to 0.6 ms per context position** per symbol. Per position G2 reads 18 layers × (256 K + 256 V)
floats and does about 37,000 multiply-adds (4 query heads share the one KV head): about 16 ns each with
the exp, on the ARM. That path already has the E54 VFP short vectors and the shared-K loop, so few exact
levers are left. Beyond about 250 symbols, attention costs more than the rest of the step. What would
change it is lossy (int8 K/V for old positions, E18; dropping keys below max − T, E17), or a different
model shape (fewer or smaller heads, or a shorter context: a design question for morsel).

## Next (not done)

1. Profile one step (QPU run, read-back, ARM attention, flagged rows) at short and long context.
2. **Done in E60** (exponent ranges, `experiments/e60/`). Flagged `down_proj` vectors: a wider (96-bit) accumulator for that matrix only, or exclude the
   near-zero blocks exactly (a block whose scale is below the row's rounding threshold cannot change
   the rounded sum: needs a proof per row, not a guess).
3. Attention (measured above: ~0.58 ms per position): the E17/E18 levers (zero overdraw exact-enough; int8 for old
   context) for long Morse contexts.
4. ~~Read-back cost~~: explained above (the flagged rows are inside the read-back timer).
