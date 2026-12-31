# E60: exact by default, and wide inputs exact on the QPUs (two-range kernel)

2026-12-30. Branch `e60-exact-default`. Policy from the user: exact first; lossy options only after
the exact paths are used up.

## 1. q3pi is exact by default

`--cull` used to default to 0.6 for Gemma 3 (lossy: 1 of 40 chat answers changed in E58). The default
is now 0 (the full LM head) for every model; `--cull F` is opt-in (`docs/lossy_options.md`). The GPU
build already scored the full head unless `--cull` was given. x86 check: the default output is
byte-identical to `--cull 0`.

## 2. Wide inputs on the QPUs, exact (the E59 proposal)

Morsel G2's `down_proj` input (gelu(gate) × up) spreads its block scales over up to 23 octaves. The
QPU kernel adds each row's terms exactly in 64 bits, shifted by at most 15, so before E60 every row of
such a product was flagged and computed again on the ARM (about 750 rows a symbol, E59).

Now (`pi/q3qpu.h`, `qpu_matvec_wide`):

1. The host finds the input's block exponent offsets er (as `qpu_put_x` forms them) and the matrix's
   largest scale offset efmax (recorded at upload). The range width is w = 15 − efmax, so every term
   in a range is shifted by at most 15.
2. Ranges are chosen greedily: each starts at the smallest offset not yet covered (gaps in the
   offsets cost nothing). G2 needs 2 ranges per wide input in every call measured.
3. For each range, the x stream holds only that range's blocks (the others' X word is 0: no term and
   no shift) with the base raised by the range's start. A new kernel, `Q3QPU_CODE_RAW` (205
   instructions; `qpu_fused.py` with `raw=True`), skips the rounding and writes each row's exact
   64-bit sum (low words, then high words). If a shift went past 15 it writes the high word
   0x7fffffff (a valid sum is below 2^62), and the ARM computes that row.
4. The ARM adds the range sums, aligned, in 128 bits and rounds once (`round_f128`, the E59
   function). This is the same correctly rounded value as `matvec_rows`.

The prompt path (two positions per pass, E54) sends a pair with a wide input through two single
calls, so the wide one takes the ranges.

The five existing kernels assemble byte-identical. `Q3QPU_WIDECHECK=1` compares every wide call with
`matvec_rows` on the ARM, bit for bit.

## Results (Pi Zero W, stock clocks, GPU mode, G2, back to back with the pre-E60 build)

| Run | before | E60 | symbols |
| --- | --- | --- | --- |
| 31-symbol prompt + 64, decode | 6.75 sym/s (148.2 ms) | **7.16 sym/s** (139.6 ms) | identical |
| same, prompt | 10.5 sym/s | **11.5 sym/s** | |
| 5 prompts × 180, decode | 4.98 sym/s (200.6 ms) | **5.17 sym/s** (193.4 ms) | identical (900 of 900) |
| rows redone on the ARM (5 × 180) | 774,082 | **0** | |
| read-back incl. those rows (5 × 180) | 23.8 s | 10.0 s | |
| QPU run time (5 × 180) | 80.0 s | 84.6 s (5,752 raw runs) | |

With `Q3QPU_WIDECHECK=1`: 224 wide inputs (prompt + 64) and 35 (prompt + 16), all rows identical to the
ARM. 45.5 °C after the long runs, not throttled.

The gain (about 8 ms a symbol) is less than the E59 estimate (about 43 ms of flagged rows, ~7.7 sym/s).
Part of that was already removed by E59's two exact steps, and the raw runs cost QPU time. At long
context the ARM attention (~0.58 ms per position) dominates, so the gain is smaller there.

## Where a G2 step goes now (E60 build)

From the difference of two runs (31-symbol prompt + 16 and + 80: 64 decode steps, positions ~47 to ~111):

| Per decode step | ms |
| --- | --- |
| QPU run (100 M body weights, including the second raw run of wide inputs) | ~80 |
| read-back and the ARM's 128-bit joins | ~9 |
| x streams | ~2 |
| ARM: attention (~0.58 ms per position, E59) and everything else | ~61 |
| total | ~152 (6.6 sym/s at these positions) |

The QPU run is about 0.8 ms per million body weights at Q8 (~1.3 GB/s). This is the number that scales
with a bigger body.

## One pass for two ranges (`Q3QPU_CODE_RAW2`)

The second raw run read `down_proj` again. `fused(raw=2)` (218 instructions) keeps two 64-bit sums;
bit 8 of a block's X word sends its term to the second (a mask and two 64-bit adds, about 10
instructions a block), and each group writes 4 rows. `qpu_matvec_wide` takes ranges in pairs (more
than two: further passes). Every part of at most 4,096 rows gets the 4-row output area (113.1 MB in GPU
memory instead of 111.0). `Q3QPU_RAW1=1` restores one range per pass, for comparison.

Back to back on the Pi (same binary, `Q3QPU_RAW1` 1 then 0):

| Run | two passes | one pass | symbols |
| --- | --- | --- | --- |
| 31-symbol prompt + 64, decode | 7.15 sym/s | **7.32** | identical |
| same, prompt | 11.5 sym/s | **11.9** | |
| 5 prompts × 180, decode | 5.20 sym/s | **5.29** | identical (and to the pre-E60 build) |
| QPU run time (5 × 180) | 84.5 s | 80.9 s | |

`Q3QPU_WIDECHECK=1` (prompt + 16): 105 wide inputs in 105 passes, every row identical to the ARM.
Over the whole of E60: 6.75 → 7.32 sym/s at short context, 4.98 → 5.29 over 5 × 180.

## Next (exact)

1. ~~Profile one step again~~: done (above).
2. ~~One raw run per wide input instead of two~~: done (above).
3. Attention on the ARM for long Morse contexts (the exact levers left there are few, E59).
