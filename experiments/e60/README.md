# E60: exact by default, and wide inputs exact on the QPUs

2026-12-30. Policy from the owner: exact first; lossy options only after the exact paths are used up.
The work was measured on morsel's G2 (its `down_proj` input spreads up to 23 octaves); that model and
every G2 number are now in **`../morsel/pi_zero/README.md`**. The engine changes below are general.

## 1. q3pi is exact by default

`--cull` used to default to 0.6 for Gemma 3 (lossy: 1 of 40 chat answers changed in E58). The default
is now 0 (the full LM head) for every model; `--cull F` is opt-in (`docs/lossy_options.md`). The GPU
build already scored the full head unless `--cull` was given. x86 check: the default output is
byte-identical to `--cull 0`.

## 2. Wide inputs on the QPUs, exact

The QPU kernel adds each row's terms exactly in 64 bits, shifted by at most 15. An input whose block
scales spread further used to have every row of its product flagged and computed again on the ARM.
Now (`pi/q3qpu.h`, `qpu_matvec_wide`):

1. The host finds the input's block exponent offsets er (as `qpu_put_x` forms them) and the matrix's
   largest scale offset efmax (recorded at upload). The range width is w = 15 − efmax, so every term
   in a range is shifted by at most 15.
2. Ranges are chosen greedily: each starts at the smallest offset not yet covered.
3. The raw kernels skip the rounding and write each row's exact 64-bit sum (high word 0x7fffffff if a
   shift went past 15: a valid sum is below 2^62; the ARM then computes that row).
   - `Q3QPU_CODE_RAW` (205 instructions, `qpu_fused.py` `raw=True`): one range per pass; the x stream
     holds only that range's blocks (the others' X word is 0) with the base raised by its start.
   - `Q3QPU_CODE_RAW2` (218 instructions, `raw=2`): two ranges per pass, two 64-bit sums; bit 8 of a
     block's X word sends its term to the second (a mask and two 64-bit adds). 4 rows per group: every
     part of at most 4,096 rows gets that output area (about 2 MB more GPU memory for Gemma-sized
     models). `Q3QPU_RAW1=1` forces one range per pass.
4. The ARM adds the range sums, aligned, in 128 bits and rounds once (`round_f128`): the same correctly
   rounded value as `matvec_rows`.

The prompt path (two positions per pass, E54) sends a pair with a wide input through two single calls.
The five older kernels assemble byte-identical. `Q3QPU_WIDECHECK=1` compares every wide call with
`matvec_rows` on the ARM, bit for bit. This is the Ozaki scheme's idea on a small scale
(`docs/how_others_do_it.md`).

## Results (G2 on the Pi Zero; details in `../morsel/pi_zero`)

| | before E60 | RAW | RAW2 |
| --- | --- | --- | --- |
| rows redone on the ARM, 5 × 180 steps | 774,082 | 0 | 0 |
| decode, short context | 6.75 steps/s | 7.16 | **7.32** |
| decode, 5 × 180 | 4.98 steps/s | 5.17 | **5.29** |

Outputs identical in every run; every wide call checked identical with `Q3QPU_WIDECHECK=1`.

## Who needs it

Stock Gemma 3 270M never sends a wide input (widest spread 10): its speed is unchanged. Qwen3-0.6B
(spread up to 15), Qwen3-1.7B (17) and MiniCPM5-2B (16) do (E61, `experiments/e59/README.md`), so the
path matters for them on the GPU build (they do not fit the Zero at Q8 today: E47a / E49).
