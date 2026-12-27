# E24d: weights as ±2^a ± 2^b (2026-12-27)

`q3lm` weight formats `pot2` (44 levels, |code| ≤ 127, searched scale, 1 byte) and `pot1` (±2^a). Raw: `results.txt` (Qwen3-1.7B pot2/pot1/nf4 were still running at commit), `avr_pot2_results.txt`; predictions: `predictions.txt`.

| Model | q8_0 KL | pot2 KL | pot1 KL | nf4 KL |
| --- | --- | --- | --- | --- |
| Gemma 3 270M | 2.7e-3 | 3.0e-2 | 1.37 | 0.55 |
| Qwen3-0.6B | 1.1e-3 | 1.1e-2 | 0.47 | 0.19 |

AVR (`avr_pot2.c`; code byte decoded, x<<k table built once per activation): 49.4 cycles/MAC on ATtiny85 and ATmega328P, against 50.0 for quarter squares (exact) and 28.5 for compiled weights. Verdict: **fails** — no faster than exact quarter squares, 10x the KL of Q8_0. The compiled-weights speed comes from having no decode step.
