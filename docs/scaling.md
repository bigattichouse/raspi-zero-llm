# Does model size change what is "close enough"?

Within one model family, no: a 3x larger Qwen3 model loses the same amount of information (KL) to each approximation. Across families, sensitivity differs by up to 2x, and the ranking of the approximations stays the same on all three models.

![KL of each approximation on three models](../figures/scaling_kl.svg)

## Results

| Model | Parameters | Free bundle KL | Free bundle generations | Q8_0 weights KL | Q4_0 weights top-1 |
| --- | --- | --- | --- | --- | --- |
| Gemma 3 270M | 0.27 B | 4.1e-7 (with fp16 GELU table) | 5/5 identical | 2.7e-3 | 64.6 % |
| Qwen3 0.6B | 0.6 B | 3.5e-9 | 5/5 identical | 1.1e-3 | 75.0 % |
| Qwen3 1.7B | 1.7 B | 4.8e-9 | 5/5 identical | 1.6e-3 | 80.9 % |

The free bundle is hardware-estimate rsqrt and reciprocal (one Newton step), range-reduced cubic exp, the activation through the sigmoid identity on those exp and reciprocal levels (Qwen3) or the fp16 table (Gemma), and the long Taylor sin/cos. The full per-level table is `experiments/scaling_table.csv`.

## What the data shows

- **Same family, 3x the size, same KL.** From Qwen3 0.6B to 1.7B the KL of every level changes by a factor of 0.65 to 1.4, most by 0.9 to 1.15.
- **Top-1 agreement rises with size at the same KL.** A larger model is more decisive, so the same damage to the distribution flips fewer top choices (Q4_0: 75.0 % to 80.9 %; L-Mul: 90.4 % to 92.0 %).
- **Families differ by about 2x, mostly on the matmul side.** Qwen3 tolerates exp, weight-format and multiply approximations about 2x better than Gemma 3; normalization (rsqrt, reciprocal) costs the same on both.
- **The ranking does not change.** Every level falls in the same class (free, close, costly) on all three models.

## The error budget

![KL against the error of one operation](../figures/error_law.svg)

The KL of an approximation grows with the square of its error, KL ≈ c·ε², over eight decades. The constant c depends on the operation and the model, and the KLs of different operations add up (within 7 % over 58 combinations on Gemma). Before the iterative-multiply runs, this law predicted their KL to within a factor of 0.66 to 0.83.

So one measurement of an operation on a new model gives its constant, and the rest of that operation's levels can be predicted.

## A fourth model (E41)

MiniCPM5-2B (Llama, 42 layers, no q/k norm) costs 0.90x Qwen3-1.7B's KL per level on average (0.18x to 2.27x), not the 1.5x its depth predicted; int8 KV costs it 10x to 100x less, attention culling 2x more. Every level stays in its class. Details: [experiments/e41](../experiments/e41/README.md).

## Limits

- Three models, two families, all dense transformers up to 1.7B; hybrid attention (Qwen3.5) is not tested.
- One 1.8k-token evaluation text (a 1.1k-token held-out text agrees for the levels checked).
- KL and top-1 are measured against each model's own exact output, not against a task benchmark.

Sources for the methods named here: [references.md](references.md).
