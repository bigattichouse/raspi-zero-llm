# Before and after: what each small machine can run

With the potato stack, a 4 GB machine runs Qwen3-1.7B instead of Qwen3-0.6B (+10 points ARC-Easy, +12 HellaSwag) at no measurable accuracy cost; against an existing 8-bit setup the model does not grow, and 4-bit lets a 1 GB machine run a larger model at a measured accuracy cost.

## Accuracy cost of each weight format (measured, E21)

500 ARC-Easy and 500 HellaSwag questions; change against the exact (fp32) model, with the 95 % bootstrap interval.

| Model | Q8_0 weights | Potato stack (Q8_0 + int8 activations + int8 old KV + culling + table math) | NF4 | q4_0 |
| --- | --- | --- | --- | --- |
| Gemma 3 270M, ARC-Easy | +0.4 [−0.6, +1.4] | +0.0 [−1.4, +1.4] | −7.8 [−11.8, −3.8] | −5.8 [−10.0, −1.8] |
| Gemma 3 270M, HellaSwag | −0.6 [−1.6, +0.2] | −0.4 [−1.6, +0.8] | −3.6 [−6.4, −0.8] | −2.6 [−6.0, +0.6] |
| Qwen3-0.6B, ARC-Easy | +0.0 [−0.6, +0.6] | −0.4 [−1.6, +0.6] | −4.0 [−7.6, −0.2] | −6.8 [−10.2, −3.2] |
| Qwen3-0.6B, HellaSwag | −0.2 [−1.0, +0.6] | −0.6 [−1.6, +0.4] | −3.2 [−5.6, −0.8] | −2.8 [−5.2, −0.2] |
| Qwen3-1.7B, ARC-Easy | −0.2 [−1.4, +1.0] | −0.6 [−2.0, +0.8] | −2.2 [−5.0, +0.6] | −3.4 [−6.8, +0.0] |
| Qwen3-1.7B, HellaSwag | +0.2 [−0.6, +1.0] | +0.0 [−1.2, +1.0] | +0.0 [−2.2, +2.2] | −1.2 [−4.0, +1.6] |

8-bit (alone or as the full stack) is within noise everywhere. Simple 4-bit costs 2 to 8 points on the two small models and 0 to 3.4 points on Qwen3-1.7B; NF4 is better than q4_0 on the Qwen3 models.

## Each machine, each starting format

"Before" is the largest of the three models that fits in that format; "after" is the largest that fits with this project's stack (Q8_0 + int8 activations + int8 KV beyond 128 tokens + table math; for an NF4 start, the same NF4 model with the int8 KV). Memory: weights, a 2,048-token KV cache (fp16 before; int8 beyond the last 128 tokens after), and 10 % for buffers, against RAM left after the OS. Accuracy: measured (ARC-Easy / HellaSwag, %). Speed: **estimated** decode tokens per second, not measured on the boards (bandwidth 1x to 2x the measured memcpy rate; the Pi Zero is near compute-bound, so its estimate comes from the compute model in `pi/README.md`).

| Machine | Start | Before | Before: ARC / HS | After | After: ARC / HS | Est. tok/s before → after |
| --- | --- | --- | --- | --- | --- | --- |
| Pi Zero (512 MB) | fp16 | nothing fits | — | Gemma 3 270M, Q8 (337 MB) | 53.4 / 37.6 | — → 0.5–1 |
| Pi Zero | Q8 | Gemma 3 270M, Q8 | 53.8 / 37.4 | same model | 53.4 / 37.6 | 0.5–1 → 0.5–1 |
| Pi Zero | NF4 | Gemma 3 270M, NF4 (207 MB) | 45.6 / 34.4 | same | 45.6 / 34.4 | ~0.5–1 (compute-bound) |
| Pi 3 Model B (1 GB) | fp16 | Gemma 3 270M, fp16 (631 MB) | 53.4 / 38.0 | Gemma 3 270M, Q8 (337 MB) | 53.4 / 37.6 | 2.4–4.8 → 4.6–9.1 |
| Pi 3 Model B | Q8 | Gemma 3 270M, Q8 | 53.8 / 37.4 | same model | 53.4 / 37.6 | 4.6–9.1 → 4.6–9.1 |
| Pi 3 Model B | NF4 | **Qwen3-0.6B, NF4 (627 MB)** | **57.6 / 46.0** | same | 57.6 / 46.0 | 3.9–7.7 |
| Pi 400 (4 GB) | fp16 | Qwen3-0.6B, fp16 (1,570 MB) | 61.6 / 49.2 | **Qwen3-1.7B, Q8 (2,155 MB)** | **71.6 / 61.6** | 2.3–4.5 → 1.5–3.0 |
| Pi 400 | Q8 | Qwen3-1.7B, Q8 | 72.0 / 61.8 | same model | 71.6 / 61.6 | 1.5–3.0 → 1.5–3.0 |
| Pi 400 | NF4 | Qwen3-1.7B, NF4 (1,323 MB) | 70.0 / 61.6 | same | 70.0 / 61.6 | 2.8–5.6 |

Notes:
- With a 2,048-token context, Qwen3-0.6B at Q8 needs about 838 MB and does not fit the 1 GB Pi 3B; with a shorter context it does.
- On the Pi 3B, the 4-bit larger model (Qwen3-0.6B NF4: 57.6 / 46.0) scores higher than the 8-bit smaller one (Gemma 3 270M Q8: 53.8 / 37.4): when memory is the limit, a larger model at 4 bits can beat a smaller one at 8 bits, even though 4-bit costs that model 3 to 4 points.
- Against an 8-bit start, the stack does not make the model larger; it saves KV memory (about half against fp16 KV for long contexts) and gives the table-math speed-up on weak CPUs.

Data: `experiments/e21/`, `experiments/e23_before_after.md`; tools `tools/task_eval.py`, `tools/before_after.py`.
