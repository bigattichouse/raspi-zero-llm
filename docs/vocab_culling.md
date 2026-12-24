# Visibility culling for the LM head

Scoring only the most promising 20 to 30 % of the vocabulary, chosen by cluster centroids, makes single-thread decode of Gemma 3 270M 1.7 to 1.9 times faster, but it is a real approximation, not a free one: greedy outputs drift on 2 to 4 of 5 prompts.

## Why the LM head

The LM head scores every vocabulary token for every generated token. In Gemma 3 270M it holds 168M of the 268M parameters read per token (262,144 rows × 640), so decode on memory-bound hardware is mostly the LM head. This is the PVS question of Quake: can we skip the rows that cannot win?

## Method (the "BSP compile" and the visibility test)

- **Compile, once:** k-means with 1,024 clusters over the LM-head rows (`tools/vocab_clusters.py`). The engine stores the rows in cluster order, so each cluster is one contiguous read.
- **Per token:** score the 1,024 centroids, take clusters in order of centroid score until the budget share of rows is reached, score those rows exactly, and truncate the rest (as in top-k sampling).
- **Metrics:** a truncated distribution has infinite KL against the full one, so culled runs report the reference probability mass inside the scored set, the reverse KL of the renormalized set, top-1 agreement, and greedy generations.

## Results (Gemma 3 270M, E14)

| LM head | Decode ms/token (1 thread) | Speedup | Mass captured | Reverse KL | Top-1 | Generations identical |
| --- | --- | --- | --- | --- | --- | --- |
| full | 52.0 (LM head 32.1) | 1.0x | 1 | 0 | 100 % | 5/5 |
| best 30 % | 30.2 (LM head 10.4) | 1.72x | 99.63 % | 9.3e-3 | 99.78 % | 3/5 |
| best 20 % | 26.9 (LM head 7.1) | 1.93x | 99.28 % | 1.4e-2 | 99.61 % | 1/5 |
| best 10 % | — | — | 98.14 % | 3.3e-2 | 98.72 % | 0/5 |

For scale: Q8_0 weights cost KL 2.7e-3 and Q4_0 0.78 on the same model.

## What did not work (all three predictions failed)

- **Exact bounds.** A cluster bound μ·h + r·‖h‖ guarantees the exact top token, but in 640 dimensions the cluster radius is 0.87 of the mean row norm, so no cluster can be excluded: the exact search scored 98.5 % of the vocabulary. Prediction: "more than half".
- **A low-rank "mipmap".** Coarse logits from the top 32 to 128 singular directions of the LM head ranked badly (top-1 57 % at 10 % cost): the spectrum of the LM head is flat, so no small set of directions carries the ranking. Prediction: "better than clusters".
- **A tail estimate instead of truncation.** Giving unscored rows their centroid score, or a variance-calibrated Gaussian cluster mass, was worse than truncation: the estimates are biased, and some unscored rows then outrank the true top token. Prediction: KL at Q8_0 level at 5 to 10 % of rows.
- More clusters (4,096) and spherical k-means ranked worse than 1,024 Euclidean clusters.

## Where this leaves visibility culling

- The ranking is useful (the top token is in the best 20 % of rows 99.6 % of the time), and the bandwidth saving is real (LM head 32.1 → 7.1 ms).
- It is a speed/quality dial with a cost between Q8_0 and Q4_0, not a "close enough" approximation like the transcendental bundle.
- A greedy generation needs the top token every time, so a 0.4 % miss rate per token compounds: the outputs drift within about 20 to 30 tokens.

Data: `experiments/e14/`; prototypes `tools/vocab_tree.py` (clusters, bounds), `tools/vocab_mip.py` (low rank).

Sources for the methods named here: [references.md](references.md).
