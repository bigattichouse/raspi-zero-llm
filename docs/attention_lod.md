# Attention: zero overdraw and level of detail

Full precision matters for recent context and not for distant context: int8 keys and values for tokens older than 128 positions cost KL 1.7e-4 to 6.0e-4 on all three models, 6 to 60 times less than int8 for every token. Dropping attention terms below e^-12 of the maximum skips 22 to 36 % of the exp and value work at KL about 1e-6, and exact block bounds cannot skip any score computation.

## Zero overdraw (E17)

Quake drew no pixel that would end up hidden. The attention version: after the scores, drop every key with score < max − T; its weight is below e^−T of the largest one, so no exp and no value accumulation is done for it.

| T (nats) | Gemma 3 270M | Qwen3 0.6B | Qwen3 1.7B |
| --- | --- | --- | --- |
| 20 | KL 1.4e-9, 2.5 % dropped | 1.4e-10, 1.5 % | floor, 0.8 % |
| 16 | 1.5e-9, 6.4 % | 1.3e-9, 8.0 % | floor, 5.8 % |
| 12 | 4.2e-7, 22.3 % | 1.2e-6, 36.4 % | 8.8e-7, 32.0 % |
| 8 | 7.5e-4, 63.5 % | 1.2e-3, 79.9 % | 9.8e-4, 77.9 % |
| 4 | 1.2e-1, 93.7 % (2/5 generations) | 7.7e-2, 97.2 % (1/5) | 7.7e-2, 96.9 % (1/5) |

KL against the exact model on the 1.8k-token eval text; 5/5 generations identical unless noted. "Dropped" is the share of (query, key) pairs.

Prediction before the run: T = 12 at the noise floor with more than 80 % dropped. Measured: 22 to 36 % dropped at KL about 1e-6. Attention in these models is less peaky than predicted.

## Hierarchical-Z for attention: exact block bounds

For each block of 64 consecutive keys, the score of every key is at most centroid·q + radius·|q|. A block whose bound is below max − 12 could be skipped before its scores are computed. Measured share of keys in such blocks: **0 %** on all three models (prediction: below 20 %). With head dimensions of 128 to 256, the radius term is always larger than the gap, as with the vocabulary clusters (docs/vocab_culling.md). So the Q·K scores must be computed; only the exp and the value sum can be culled.

## Level of detail for old context (E18)

Keys and values in block-32 int8 or int4 (one scale for each 32 values of a head row), for every position or only for positions more than 128 tokens before the query.

| Keys and values | Gemma 3 270M | Qwen3 0.6B | Qwen3 1.7B |
| --- | --- | --- | --- |
| int8, older than 128 | 1.7e-4 | 6.0e-4 | 2.4e-4 |
| int8, all | 1.1e-3 | 1.1e-2 | 1.4e-2 |
| int4, older than 128 | 4.2e-2 | 9.0e-2 | 4.5e-2 |
| int4, all | 2.6e-1 | 2.4 | 1.5 |

Prediction: int8 1e-4 to 1e-3 (held for old context), int4 about 1e-2 (failed: 4e-2 to 9e-2).

The same int8 format costs 6 to 60 times more when it also covers the most recent 128 tokens: the precision of near context matters, the precision of distant context does not. This is the attention version of Quake's cheaper rendering for distant models. KV-cache quantization itself is established ([KIVI](https://arxiv.org/abs/2402.02750) quantizes the cache to 2 bits with per-channel keys and per-token values); the measurement here is the difference between old and recent context. It cuts the memory of the old part of the KV cache 4x (int8 against fp32) for long contexts.

Note: the chat prompts plus 64 generated tokens are shorter than 128 tokens, so the generation check does not reach the "older than 128" region; the KL from the 1.8k-token text does.

Data: `experiments/e17_*`.
