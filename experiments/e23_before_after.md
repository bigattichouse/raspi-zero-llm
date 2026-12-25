| Machine | Baseline format | Before: model | RAM | ARC / HellaSwag % | tok/s (est.) | After: model | RAM | ARC / HellaSwag % | tok/s (est.) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pi Zero (512 MB) | fp16 | — |  |  |  | Gemma 3 270M (q8_0) | 337 MB | 53.4 / 37.6 | 1.0–2.0 |
| Pi Zero (512 MB) | q8_0 | Gemma 3 270M (q8_0) | 355 MB | 53.8 / 37.4 | 1.0–2.0 | Gemma 3 270M (q8_0) | 337 MB | 53.4 / 37.6 | 1.0–2.0 |
| Pi Zero (512 MB) | nf4 | Gemma 3 270M (nf4) | 207 MB | 45.6 / 34.4 | 1.9–3.9 | Gemma 3 270M (nf4) | 189 MB | 45.6 / 34.4 | 1.9–3.9 |
| Pi 3 Model B (1 GB) | fp16 | Gemma 3 270M (fp16) | 631 MB | 53.4 / 38.0 | 2.4–4.8 | Gemma 3 270M (q8_0) | 337 MB | 53.4 / 37.6 | 4.6–9.1 |
| Pi 3 Model B (1 GB) | q8_0 | Gemma 3 270M (q8_0) | 355 MB | 53.8 / 37.4 | 4.6–9.1 | Gemma 3 270M (q8_0) | 337 MB | 53.4 / 37.6 | 4.6–9.1 |
| Pi 3 Model B (1 GB) | nf4 | Qwen3-0.6B (nf4) | 627 MB | 57.6 / 46.0 | 3.9–7.7 | Qwen3-0.6B (nf4) | 514 MB | 57.6 / 46.0 | 3.9–7.7 |
| Pi 400 (4 GB) | fp16 | Qwen3-0.6B (fp16) | 1570 MB | 61.6 / 49.2 | 2.3–4.5 | Qwen3-1.7B (q8_0) | 2155 MB | 71.6 / 61.6 | 1.5–3.0 |
| Pi 400 (4 GB) | q8_0 | Qwen3-1.7B (q8_0) | 2269 MB | 72.0 / 61.8 | 1.5–3.0 | Qwen3-1.7B (q8_0) | 2155 MB | 71.6 / 61.6 | 1.5–3.0 |
| Pi 400 (4 GB) | nf4 | Qwen3-1.7B (nf4) | 1323 MB | 70.0 / 61.6 | 2.8–5.6 | Qwen3-1.7B (nf4) | 1209 MB | 70.0 / 61.6 | 2.8–5.6 |
