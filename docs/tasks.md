# Task accuracy: exact against the potato stack

On 500 ARC-Easy and 500 HellaSwag questions, the full potato stack changes accuracy by 0 to 0.6 points on all three models, and every 95 % interval includes zero.

The potato stack: Q8_0 weights, block-32 int8 activations, int8 keys and values for context older than 128 tokens, attention culling at max − 12, and the hybrid table math (table-seed rsqrt and reciprocal, register-table exp, unbiased interpolation GELU/SiLU, Taylor sin/cos). Full LM head.

## Results (E21)

| Model | Task | Exact | Potato stack | Change | 95 % interval | Same answer |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma 3 270M | ARC-Easy | 53.4 % | 53.4 % | +0.0 | [−1.4, +1.4] | 95.2 % |
| Gemma 3 270M | HellaSwag | 38.0 % | 37.6 % | −0.4 | [−1.6, +0.8] | 96.6 % |
| Qwen3-0.6B | ARC-Easy | 61.6 % | 61.2 % | −0.4 | [−1.6, +0.6] | 97.8 % |
| Qwen3-0.6B | HellaSwag | 49.2 % | 48.6 % | −0.6 | [−1.6, +0.4] | 98.2 % |
| Qwen3-1.7B | ARC-Easy | 72.2 % | 71.6 % | −0.6 | [−2.0, +0.8] | 97.0 % |
| Qwen3-1.7B | HellaSwag | 61.6 % | 61.6 % | +0.0 | [−1.2, +1.0] | 98.0 % |

Method: 500 questions per task, sampled with seed 7 from the ARC-Easy test set and the HellaSwag validation set (`data/tasks.json`). Each choice is scored by the summed log-likelihood of its continuation (`q3lm --score`); HellaSwag uses the length-normalised score (divided by the byte length of the ending). Changes are paired by question; the interval is a 2,000-sample bootstrap over questions (`tools/task_eval.py`).

## What it means for a small machine

The stack stores about 1 byte per weight instead of 2 (fp16), so the same RAM holds a model about 1.9 times larger, at no measurable accuracy cost. On a Pi 400 (4 GB), the fp16 choice is Qwen3-0.6B and the potato choice is Qwen3-1.7B (exact accuracy, same tests):

| | ARC-Easy | HellaSwag |
| --- | --- | --- |
| Qwen3-0.6B (fits at fp16) | 61.6 % | 49.2 % |
| Qwen3-1.7B (fits with the potato stack) | 71.6 % | 61.6 % |
| Gain | +10.0 points | +12.4 points |

(Potato-stack accuracy for 1.7B; exact accuracy for 0.6B.) Sources for ARC and HellaSwag: [ARC (allenai/ai2_arc)](https://huggingface.co/datasets/allenai/ai2_arc), [HellaSwag (Rowan/hellaswag)](https://huggingface.co/datasets/Rowan/hellaswag).
