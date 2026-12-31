# E59: engine work from a Morse model, kept for every model

2026-12-30. E59 ran morsel's G2 (a Gemma 3 270M body with a 4-symbol Morse interface, from
`../morsel`) on the Pi Zero. The Morse model, its scripts, data and results are now logged in
**`../morsel/pi_zero/README.md`**; this repo removed its Morse support after E60 (it runs with commit
`d186fd2`). What stays here is the engine work, which is general:

## Kept

- **Converter fix (`tools/make_q3pi.py`):** newer transformers configs keep the RoPE bases in
  `rope_parameters`; the converter read only `rope_theta` / `rope_local_base_freq`, so both bases
  became 1e6 (Gemma 3's local layers wrong). Fixed. The existing model files had no
  `rope_parameters`: unchanged.
- **`exact_row_big` faster (exact):** each carry or borrow stops once it is gone; the top 64 bits are
  taken with word operations. Bit-identical to the old function on 3,000,000 random cases (wide
  spreads, cancellation, subnormal and overflowing results).
- **A 128-bit path for wide inputs (exact):** when an input's activation scales spread by more than
  10 octaves, `matvec_rows` sums every row in a two-word (128-bit) accumulator in one pass, with the
  dot products computed once (before: a failed int64 pass, then `exact_row` from scratch with the
  512-bit path). `round_f128` rounds once, like `round_f32`. Bit-identical to `exact_row` on 1,280,000
  random rows (12,867 wide calls, spreads up to 30 octaves, cancelling rows). x86 speed unchanged.
- **`tools/fit_pi.py`** (plan / convert / check / deploy): tested on Gemma 3 270M, Qwen3-0.6B, and a
  mixture-of-experts model (rejected, as it should be).

## Who gets wide inputs

E61 (x86, 32 tokens from each model's own prompts): calls with a spread above 10 octaves: Gemma 3 270M
none (widest 10); Qwen3-0.6B 20 (widest 15); Qwen3-1.7B 67 (17); MiniCPM5-2B 60 (16). So the wide paths
matter for the tokenized models other than Gemma.

## A measured point kept in `fit_pi.py`

The speed line in `fit_pi.py` goes through two measured Pi Zero points: stock Gemma 3 270M (289.7 MB,
226 ms a step on the GPU) and G2 (106.8 MB, 148 ms).
