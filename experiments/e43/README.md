# E43b: can the weights (or the activations) predict which parts tolerate 4 bits? (2026-12-27)

Measured target: the E22 scan on Qwen3-1.7B (`experiments/e22/scan.txt`): the extra KL when one selector (a layer L0..L27, or one matrix type in all layers) is q4_0 and the rest q8_0. The idea comes from the mixtape song profiler (`../mixtape/docs/plato-algorithms.md` §10), which predicts each song's bits from data before training (AUC 0.94). Prediction (`predictions_b.txt`): the q4_0 rounding error ranks the layers with Spearman ρ ≥ 0.8; weights alone rank the types worse (ρ ≤ 0.6).

| Statistic | Layers (28) | Layers without L27 | Types (7) |
| --- | --- | --- | --- |
| q4_0 squared rounding error (weights only) | −0.37 | | +0.18 |
| relative rounding error (weights only) | −0.27 | | +0.46 |
| mean row excess kurtosis (weights only) | −0.42 | | +0.07 |
| output error weighted by E[x²] per input column (AWQ/GPTQ idea) | −0.65 | −0.83 | +0.00 |
| the same, relative to the matrix's own output energy | −0.68 | −0.85 | +0.46 |
| the same, relative to the residual stream's energy | −0.51 | −0.52 | +0.00 |
| **layer index (depth)** | **−0.69** | **−0.87** | — |

Raw: `weight_stats.txt`, `act_weighted.txt`, `*.json`. Activation statistics: `Q3_ACTSTAT=FILE` in `q3lm` (sums of x² per input column of the four matmul inputs and of the residual stream, per layer; KL unchanged), captured on the 1,761-token eval text.

- **Prediction failed.** No statistic of the weights predicts the layers; the activation-weighted ones correlate *negatively*: later layers have larger absolute (and relative) rounding error and are less sensitive.
- **Depth is the predictor:** early and middle layers are sensitive, late layers tolerant (ρ −0.87 without the last layer); the last layer (L27, 1.2e-2) and L2 (2.6e-2) are exceptions, as the first and last layers often are.
- **The residual stream is dominated by a few channels from layer 3 on** (E|x|² 499 at layer 2, 112,331 at layer 3, 9.98 M at layer 27): the known massive-activation effect. Normalizing by its total energy therefore misleads.
- **Matrix types are not predicted by anything tried** (measured: v > down > up > gate > o > k > q). For types, measure (7 runs) rather than predict.

What transfers from mixtape and what does not: a cheap profile works there because each song's precision need is local to its own weights; here a matrix's damage depends on what the rest of the network does with its error (later layers, the softmax over values), which per-matrix statistics do not see. The E22 scan (one KL run per selector) stays the method; a depth prior (more bits early, fewer late) is a cheap starting allocation.
