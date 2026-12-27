# E26: codebook weights and the lookup-table dot product (2026-12-27)

Per 32-weight block an fp16 absmax scale; the scaled weights in groups of g, each group one byte = index into a 256-entry codebook per tensor (k-means, 10 Lloyd iterations on a 262,144-group sample). `vq2` (g = 2, 4.5 bits per weight, the same as nf4), `vq2m` (vq2 with each block's largest weight kept exact: +6 bits per block, 4.69 bits per weight), `vq4` (g = 4, 2.5 bits per weight). Code: `vq_quant` in `src/q3lm.c`. Raw: `results.txt`, `table.txt`; predictions: `predictions.txt`.

## Speed (simavr, measured)

`avr_lut.c`, `avr_lut_results.txt`, `cycles_per_token.py` → `cycles_per_token.txt`. A lookup and an add cost 25 cycles per weight pair on both AVRs; building one 256-entry table costs 9,200 cycles (ATtiny85) or 7,223 (ATmega328P), one table per input pair per token, shared by every matrix that reads the same input (q/k/v; gate/up).

| Gemma 3 270M | ATtiny85, G cycles/token | ATmega328P |
| --- | --- | --- |
| C multiply | 40.6 | 5.6 (MULS) |
| Quarter squares | 13.4 | 13.4 |
| Compiled weights (E24c) | 7.6 | 4.3 |
| **Codebook, 2 weights per byte** | **3.7** (13.9 cycles/weight) | **3.6** (13.6) |

The same ratios hold on all four models (`cycles_per_token.txt`). The speed belongs to any format with 2 weights per byte (nf4 and q4_0 read as pairs too), not to the codebook. Figure: `figures/cycles_per_weight.svg`. Caveat: the table for one input needs 256 × 2 bytes per input pair (512 KB for Qwen3-1.7B's 2,048-wide inputs, 3 MB for its 6,144-wide down input), so this is for a potato with RAM, not the 512-byte ATtiny85 itself.

## Quality (KL against the exact model)

| Model | nf4 (E24d run) | vq2 | vq2m | vq4 |
| --- | --- | --- | --- | --- |
| Gemma 3 270M | 0.555 | 0.601 | 0.563 | 14.3 (top-1 3 %) |
| Qwen3-0.6B | 0.189 | 0.195 | 0.192 | 6.09 |
| Qwen3-1.7B | 0.158 | 0.274 | 0.249 | 9.35 |

- Prediction (vq2 KL 0.5x to 0.8x of nf4) **failed**: 1.0x to 1.7x of nf4, worst on the largest model.
- On one Gemma tensor vq2 has *lower* weight MSE than nf4 (1.50e-6 against 1.55e-6, lower on large weights too) but does not keep the block maximum exact (nf4 does: ±1 is one of its levels). Keeping it (vq2m, predicted 1.3x to 2x below nf4) helps only 1 % to 9 %: **failed**. Squared weight error is not what the model's output cares about.
- vq4 (2.5 bits) breaks every model.
- Next for quality: weight the codebook fit by each input's importance (activation second moments, as GPTQ does), or the error-diffusion rounding of E28; or learn the codes (mixtape: rounding a trained model loses against low-bit training, E43d).

## Verdict

The lookup-table dot product is the fastest arithmetic measured on a CPU without a multiplier (and beats MULS), at half the bytes of Q8_0, but it needs a 4-bit format, and no 4-bit format tested here is good enough below 2B parameters. It is usable now as one level of the error budget (E22), on the matrices that tolerate 4 bits (FFN, E43).
