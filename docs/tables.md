# Tables plus a short calculation

A small table that gives a coarse value or a seed, plus a short calculation that refines it, is as accurate as the exact function on all three models, and the bias of an approximation matters more than its size.

## Hybrid levels (E13)

KL against the exact model, one level at a time; 5/5 greedy generations identical unless noted. Values within about ±1e-9 (including small negative values from fp32 rounding of the stored reference) are the noise floor.

| Level | Method | Table | Gemma 3 270M | Qwen3 0.6B | Qwen3 1.7B |
| --- | --- | --- | --- | --- | --- |
| exp tab8p3 | T[top 3 bits of the fraction] × cubic; the table is one AVX2 register | 8 floats | 1.1e-9 | 5.8e-10 | floor |
| exp tab64p2 | T[top 6 bits] × quadratic | 64 floats | 2.1e-10 | floor | floor |
| rsqrt tab1 | 256-entry seed (exponent parity, 7 mantissa bits) + 1 Newton step | 1 KB | 1.5e-9 | 7.8e-10 | 6.2e-11 |
| rcp tab1 | 256-entry seed + 1 Newton step | 1 KB | 1.9e-9 | 5.2e-10 | 9.7e-10 |
| act lin256 | linear interpolation, knots at f(x) | 1 KB | 2.4e-5 (4/5) | 9.8e-6 | 1.1e-5 |
| act lin1024 | linear interpolation, knots at f(x) | 4 KB | 1.0e-7 | 4.0e-8 | 4.2e-8 |
| **act lin256u** | linear interpolation, **unbiased knots** | 1 KB | **1.9e-6** | **5.0e-7** | **6.2e-7** |
| **act lin1024u** | linear interpolation, **unbiased knots** | 4 KB | **8.8e-9** | **2.7e-9** | **1.2e-9** |

The activation tables return the table value inside the range and the asymptote outside it (0 below, x above): GELU on [−8, 8], SiLU on [−16, 16].

## Bias matters more than size

Linear interpolation of a curved function errs to one side inside each segment (mean error −f″h²/12). Unlike rounding, a one-sided error does not average out in the next matmul. Prediction before the run: shifting each knot by −f″(x)h²/12, which makes the mean error zero at the same table size and cost, would cut KL by at least 10x. Measured: 12x to 36x on all three models. The same effect appeared twice before: Mitchell's −3.8 % multiply bias (L-Mul removes it), and the Padé-3 GELU, which shrinks activations and acts as a softmax temperature.

The error law KL ≈ c·ε² holds within one kind of error; a biased error has a much larger c.

## "In the table, return the result; otherwise compute it"

Share of real activation-function inputs inside the table range (first 512 eval tokens):

| | Gemma 3 270M (GELU) | Qwen3 0.6B (SiLU) | Qwen3 1.7B (SiLU) |
| --- | --- | --- | --- |
| median \|x\| | 0.32 | 1.20 | 1.63 |
| \|x\| ≤ 8 | 99.997 % | 99.76 % | 97.8 % |
| \|x\| ≤ 16 | 99.9999 % | 99.97 % | 99.96 % |
| max \|x\| | 43 | 273 | 154 |

A table for the common inputs with a cheap fallback works, but the range must come from each model's histogram: Qwen3 activations are 4 to 5 times wider than Gemma's and grow with model size.

## A product ROM for the most common activation × weight pairs

With block-32 int8 weights and activations, the codes are close to uniform over the 255 values, on all three models (each block is scaled to use the full range):

| | Gemma 3 270M | Qwen3 0.6B | Qwen3 1.7B |
| --- | --- | --- | --- |
| activation codes for 99 % of MACs | 229 of 255 | 236 | 229 |
| weight codes for 99 % of MACs | 238 | 240 | 240 |
| distinct pairs for 90 % of MACs | 28,722 of 65,536 | 34,238 | 29,826 |
| coverage of a 64 × 64 ROM of the most common codes | 35 % | 27 % | 32 % |

So for int8 there are no dominant pairs to store. The complete 65,536-entry product table, or its exact 1 KB quarter-square form, is the useful ROM. A partial ROM of common pairs pays when the code alphabet is small (4-bit and lower weights), which is the idea behind LUT-based low-bit inference ([LUT-GEMM](https://arxiv.org/abs/2206.09557), [T-MAC](https://arxiv.org/abs/2407.00088)). The code histograms are almost the same on all three models, so a design for one model carries over.

## Speed (CPU, microbenchmark on a loaded machine)

- exp tab8p3 on AVX2: 0.55 ns/element, the same as poly5 and glibc's vector expf (0.50); no gain on this CPU.
- GELU lin1024: 1.4 ns scalar (exact tanhf: 7.9), 0.85 ns AVX2; the 256 KB fp16 table is a little faster on this CPU (1.05 / 0.61) but 5x slower on the GPU. A 1–4 KB table fits in L1 and in GPU shared memory: the GPU test is open.
- rsqrt / rcp table seeds are slower than the x86 hardware estimate instructions; they are for hardware without them. The same holds on the Pi Zero's VFP (E62: 53 vs 46 cycles for rsqrt, 34 vs 24 for 1/x).

Data: `experiments/e13*`, `experiments/code_histograms.jsonl`, `experiments/act_hit_rates.jsonl`; tools: `tools/code_histograms.py`, `tools/act_hit_rates.py`.
