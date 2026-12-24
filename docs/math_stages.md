# The math in a small LLM, stage by stage

One token's trip through gemma-3-270m-it uses about a dozen distinct pieces of math, and only five of them are transcendental functions we can approximate: rsqrt, reciprocal, exp, GELU and sin/cos. The rest are multiply-adds. Each entry below names the stage, says in one sentence what its formula does there, and points to the figure in `figures/formulas/`. The model has 18 layers, hidden size 640, 4 query heads with 1 key/value head of size 256, and a 262,144-token vocabulary.

## Stages of the forward pass

The stages run in this order for every token; stages 2 to 14 repeat in each of the 18 layers. The last two columns say whether we approximate the math there, and which figure shows it.

| # | Stage | What its formula does there | Approximated? | Figure |
| --- | --- | --- | --- | --- |
| 1 | Embedding lookup | Picks the token's 640-number row from the embedding table and multiplies it by √640, so it starts at the scale the layers expect. | No | — |
| 2 | RMSNorm (input) | Divides the vector by its root-mean-square, using one rsqrt for each row, so every layer sees inputs of the same size. | Yes: rsqrt | [01_rsqrt](../figures/formulas/01_rsqrt.svg), [02_rmsnorm](../figures/formulas/02_rmsnorm.svg) |
| 3 | Q, K, V projections (matmul) | Multiplies the normalized vector by three learned matrices to make the query, key and value vectors that attention compares and mixes. | Yes: mul with 2 to 3 correction steps (ilm2/ilm3) | [09_mul_planned](../figures/formulas/09_mul_planned.svg) |
| 4 | Q-norm and K-norm | Normalizes each query and key head with its own rsqrt, which keeps attention scores in a stable range. | Yes: rsqrt | [01_rsqrt](../figures/formulas/01_rsqrt.svg) |
| 5 | RoPE (sin/cos) | Rotates pairs of query and key numbers by an angle proportional to the token's position, so the dot product in stage 6 encodes how far apart two tokens are. | Yes: trig | [07_rope_trig](../figures/formulas/07_rope_trig.svg) |
| 6 | Attention scores (dot product) | Multiplies the query with every earlier key (the last 512 in local layers) and scales by 1/16, giving one relevance score for each earlier token. | Yes: mul with 2 to 3 correction steps (ilm2/ilm3) | [05_softmax](../figures/formulas/05_softmax.svg) |
| 7 | Softmax: exp | Turns each score into a positive weight that grows exponentially with relevance, after the maximum score is subtracted for safety. | Yes: exp | [04_exp](../figures/formulas/04_exp.svg), [05_softmax](../figures/formulas/05_softmax.svg) |
| 8 | Softmax: 1/sum | Divides every weight by their total, using one reciprocal for each query row, so the weights add up to 1. | Yes: rcp | [03_rcp](../figures/formulas/03_rcp.svg), [05_softmax](../figures/formulas/05_softmax.svg) |
| 9 | Weighted sum of values | Mixes the value vectors of earlier tokens in proportion to their weights; this is where information moves between tokens. | Yes: mul with 2 to 3 correction steps (ilm2/ilm3) | [05_softmax](../figures/formulas/05_softmax.svg) |
| 10 | Output projection + post-attention norm | Maps the four heads back to 640 numbers, normalizes them with rsqrt, and adds them to the running residual vector. | Yes: rsqrt | [01_rsqrt](../figures/formulas/01_rsqrt.svg) |
| 11 | MLP gate and up projections (matmul) | Expands the vector from 640 to two vectors of 2048 numbers: one becomes a gate, the other carries the content. | Yes: mul with 2 to 3 correction steps (ilm2/ilm3) | [09_mul_planned](../figures/formulas/09_mul_planned.svg) |
| 12 | GELU | Bends the gate vector smoothly so negative values fall to near zero and positive values pass, which lets the MLP select features. | Yes: gelu | [06_gelu](../figures/formulas/06_gelu.svg) |
| 13 | Gate × up, down projection | Multiplies the gate into the content element by element, then compresses the 2048 numbers back to 640. | Yes: mul with 2 to 3 correction steps (ilm2/ilm3) | [09_mul_planned](../figures/formulas/09_mul_planned.svg) |
| 14 | Post-FFN norm + residual add | Normalizes the MLP output with rsqrt and adds it to the residual vector, which carries the result into the next layer. | Yes: rsqrt | [01_rsqrt](../figures/formulas/01_rsqrt.svg) |
| 15 | Final norm | One last RMSNorm puts the residual vector on a fixed scale before the vocabulary scores are computed. | Yes: rsqrt | [01_rsqrt](../figures/formulas/01_rsqrt.svg) |
| 16 | LM head (matmul) | Takes the dot product of the vector with all 262,144 embedding rows, giving one score (logit) for each possible next token. | Yes: mul with 2 to 3 correction steps (ilm2/ilm3) | [09_mul_planned](../figures/formulas/09_mul_planned.svg) |
| 17 | Output softmax | Turns the logits into probabilities; we keep this exact because the quality metrics are computed from it. | No (kept exact) | [10_error_budget](../figures/formulas/10_error_budget.svg) |

In measured single-thread prefill time, stages 3, 6, 9, 11, 13 and 16 (the multiply-adds) take about 84% of each token, and the five approximated functions take about 14%. Weight storage ([08_weight_quant](../figures/formulas/08_weight_quant.svg)) is not a stage: it changes the matrices that the matmul stages read.

## The approximation tricks

Each trick below replaces an exact function with something cheaper; the level names match the engine's settings.

| Trick | Levels | What it does |
| --- | --- | --- |
| Magic-constant seed | quake0, seed0 | Treats the float's bits as an integer, where they act like a rough logarithm, so one integer subtraction gives a first guess at 1/√x or 1/x. |
| Newton step | quake1, quake2, seed1, seed2, hw1 | Refines a guess with two or three multiplies; each step roughly squares the error (3% becomes 0.1%, then 0.0005%). |
| Hardware estimate | hw0, hw1 | Uses the CPU's built-in 12-bit estimate instructions (rsqrtss, rcpss), which are faster than a full division or square root. |
| Bit-linear exponential | schraudolph | Writes a linear function of x straight into the float's bits, because the exponent field is already a power of two; this is the exp form of the Quake idea. |
| Range-reduced polynomial | poly3, poly5, poly_hi, poly_lo | Splits the input into a part the bits can handle exactly (a power of 2, or a quarter turn) and a small remainder, which a short polynomial approximates well. |
| Padé rational | pade3, pade7 | Approximates tanh as a ratio of two polynomials, which follows its flattening tails better than a plain polynomial of the same cost. |
| Identity rewrite | sigexp | Rewrites GELU's tanh as a sigmoid, so it needs only one exp and one division, using whichever exp level is selected. |
| Lookup table | f16tab | Rounds the input to 16-bit float and reads the answer from a 65,536-entry table; this is what llama.cpp's CPU backend does today. |
| Weight quantization | q8_0, q4_0 | Stores each block of 32 weights as small integers with one shared scale (for comparison; this changes the weights, not the math). |
| Logarithmic multiply | mitchell, lmul | Adds two floats' bit patterns as integers, which approximately multiplies them, so the matmul's multiplies become integer adds. On every multiply this gives KL 0.065 to 0.09 (top-1 87 to 89 %): not close enough alone. |
| Iterative log multiply | ilm1, ilm2, ilm3 | Applies the same bit-add block to the leftover mantissa parts, the multiply's version of a Newton step; each step cuts the error 4x, and 2 to 3 steps give KL 1.5e-4 to 3.3e-6 on every multiply in the model. |

## Measuring "close enough"

Every approximated run is compared token by token with an exact run of the same model on the same 1,792-token text ([10_error_budget](../figures/formulas/10_error_budget.svg)).

- **KL divergence:** measures, in nats, how much information is lost when the approximate next-token probabilities stand in for the exact ones, summed over all 262,144 tokens at each position.
- **Top-1 agreement:** the share of positions where the approximate run picks the same most-likely next token as the exact run.
- **Perplexity ratio:** how much more (or less) surprised the approximate model is by the real text than the exact model is; 1.0 means no change.
- **Generation divergence:** the first position where greedy generation from five chat prompts stops matching the exact output (64 means it never diverges).
- **Noise floor:** running the exact math with a different thread count already gives a KL of 2×10⁻⁹, so any result below about 10⁻⁸ is indistinguishable from exact.
- **Error budget:** KL grows with the square of a function's error, and the KLs of different functions add up (within 7% over 58 tested combinations), so each function's share of a quality budget can be chosen on its own.

Sources for the methods named here: [references.md](references.md).
