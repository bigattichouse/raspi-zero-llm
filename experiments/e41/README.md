# E41: MiniCPM5-2B against Qwen3-1.7B (2026-12-27)

MiniCPM5-2B (`openbmb/MiniCPM5-2B`, Apache-2.0) is a plain Llama: the same width as Qwen3-1.7B (D 2048, FF 6144, 16 heads of 128) but 42 layers instead of 28, 2 KV heads instead of 8, no q/k norm, and an untied 130,560-token LM head. R1 check against HF fp32: PASS (top-1 1.0, KL 6.8e-12). The Qwen3-1.7B designs were rerun with the same run IDs (`run.sh`; E2 subset, the first 3 rows of E12, E17). Raw: `*_results.csv`; comparison: `compare.py` → `compare.txt`; predictions: `predictions.txt`.

## Results

| Design | KL ratio MiniCPM5 / Qwen3-1.7B, geometric mean | Range |
| --- | --- | --- |
| E2 subset: math functions, weight formats, approximate multiply (16 levels) | 0.90 | 0.18 (Padé-3 SiLU) to 2.27 (short sin/cos) |
| E12 int8 activations (3 levels) | 0.47 | 0.33 to 0.58 |
| E17 attention culling (3 levels) | 2.3 | 1.9 to 2.7 |
| E17 int8 / int4 KV (4 levels) | 0.04 | 0.01 to 0.11 |

Selected levels (KL / top-1):

| Level | MiniCPM5-2B | Qwen3-1.7B |
| --- | --- | --- |
| q8_0 weights | 8.5e-4 / 99.0 % | 1.6e-3 / 98.6 % |
| q4_0 weights | 2.1e-1 / 78.9 % | 2.2e-1 / 80.9 % |
| int8 activations (block 32) | 8.9e-4 / 98.5 % | 1.5e-3 / 98.1 % |
| int8 KV, all positions | 1.4e-4 / 99.9 % | 1.4e-2 / 96.7 % |
| int4 KV, all positions | 3.8e-2 / 91.9 % | 1.51 / 52.1 % |
| attention culling at max − 12 (the stack's level) | 2.0e-6 / 99.9 % | 8.8e-7 / 99.9 % |

## Against the predictions

1. **Damage adds up per layer, so 1.5x Qwen3-1.7B's KL (1.2x to 2x): failed.** Geometric mean 0.90, spread over 12x. Within a family (Qwen3 0.6B to 1.7B, docs/scaling.md) the KL per level was nearly constant; across families the constants differ by more than depth explains.
2. **No q/k norm makes int8 activations and int8 KV costlier (2x to 5x): failed, the other way.** int8 activations cost half as much and int8 KV 10x to 100x less. Qwen3's KV cache is the fragile one (int4 KV breaks it: KL 1.51), so its q/k norm seems to produce outlying key values rather than prevent them. Attention culling, which depends on how peaked attention is, costs MiniCPM5 about 2x more.
3. **Math functions only by depth: mixed.** rsqrt costs MiniCPM5 less (0.4x to 0.6x), exp and reciprocal more (1.2x to 1.8x); every level stays in the same class (free, close, costly) as on the other three models.
4. **q8_0 KL 1.5x Qwen3's: failed** (0.54x); **q4_0 top-1 near 80 %: held** (78.9 %).

## What it means for the potato stack

- Every stack level stays at or below its Qwen3-1.7B cost except attention culling (still 2.0e-6 at the stack's max − 12).
- On MiniCPM5-2B, int8 KV for *all* positions is affordable (1.4e-4), so the "full precision for the last 128 tokens" rule can be dropped there; with only 2 KV heads the KV cache is small anyway.
- Size: the Q8_0 q3pi file is 2,684 MB, 2.25 G weight MACs per token (1.3x Qwen3-1.7B): a 4 GB Pi 400 candidate. Task accuracy not yet measured.
