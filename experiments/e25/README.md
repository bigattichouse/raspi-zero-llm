# E25: skip near-zero FFN activations (2026-12-27)

Per token, the fraction s of FFN matmul inputs with the smallest magnitude is zeroed (same as skipping those weight columns; per-token oracle selection, the upper bound for a calibrated threshold). `dNN`: down-projection input; `gNN`: gate/up input too. Weights fp32. Raw: `results.txt`, `table.txt`; predictions: `predictions.txt`.

| Model | d25 KL / top-1 | d40 | d50 | g25 |
| --- | --- | --- | --- | --- |
| Gemma 3 270M | 4.6e-3 / 97.0 % | 2.6e-2 / 94.1 % | 7.5e-2 / 89.6 % | 6.2e-2 / 90.1 % |
| Qwen3-0.6B | 2.5e-3 / 97.7 % | 1.5e-2 / 94.3 % | 3.6e-2 / 90.9 % | 2.4e-2 / 90.9 % |
| Qwen3-1.7B | 7.6e-3 / 96.9 % | 2.1e-2 / 94.8 % | 4.6e-2 / 92.0 % | 3.0e-2 / 92.8 % |

Prediction (KL ≤ 1e-4 at 25 %) failed by 25x to 75x. Even 25 % of the down input costs about as much as Q8_0 weights (KL 1.1e-3 to 2.7e-3), and saves only 8 % of FFN bytes (down is 1 of 3 FFN matrices). The perplexity cost (+0.4 % to +5 % at 25 % to 50 %) is in line with TEAL's published numbers; by this project's KL standard it is large. Gate/up sparsity is 4x to 13x worse than down at the same s. Qwen3 is not consistently sparser than Gemma. Verdict: **not in the stack**; a 10 % to 20 % level might fit an error budget, for 3 % to 7 % fewer FFN bytes.
