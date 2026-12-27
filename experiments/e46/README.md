# E46: a kernel and a format per layer (2026-12-27)

The idea (from `../Adaptive-Quantization`, the author's SNR-aware GGUF planner): choose per matrix, and per CPU, the kernel and format with the fewest cycles per token that keep the predicted KL within a budget. Plan and menu: `docs/next_experiments.md` (E46).

## E46a: the exact 8-bit lookup kernel, measured whole

`avr_lut8.c`, `measure_avr_lut8.sh` → `avr_lut8_results.txt`. Per token, each input x_j gets a 256-entry table T_j[w + 128] = w · x_j, built by additions only; each row is then one lookup and one 32-bit add per weight. With a real table per input (2 inputs fit the simulated core's 2 KB), every row equals the C multiply's result (exact = 1). Timing uses 16 inputs through one shared table (same instructions), rows 8 and 16, every run under 65,536 cycles.

| Kernel | ATtiny85, cycles per weight | ATmega328P | Extra |
| --- | --- | --- | --- |
| C multiply (libgcc / MULS) | 156.9 | 22.4 | |
| Quarter squares | 51.3 | 51.3 | 1 KB table in flash |
| **Exact 8-bit lookup** | **25.4** | 25.4 | 2,597 cycles per input per token; 512 B RAM per input |

Prediction (25 to 27 cycles per weight on a 2,048-row matrix, identical integers): **held**, 25.4 + 2,597 / 2,048 = 26.7, exact. With the lookup kernel, a Qwen3-1.7B token costs 43.9 G cycles on the ATtiny85 against 86.0 G with quarter squares (`frontier.py`, `frontier.txt`), for the same output.

On the ATmega328P the hardware multiplier stays faster (22.4 against 25.4), so the plan differs per CPU.

## First frontier (computed from measured parts, Qwen3-1.7B, ATtiny85)

`frontier.py`: each layer exact 8-bit lookup or 4-bit lookup, quality from the E22 per-layer scan (KLs add). All-8-bit lookup 43.9 G cycles per token (KL 1.6e-3); 8 most tolerant layers at 4 bits 39.1 G (2.1e-2); all 4-bit 27.0 G (1.8e-1). With today's 4-bit formats the speed gain of 4 bits is small for its KL.

## A measurement trap found on the way

The first E46a timing runs overflowed the 16-bit Timer1 (for example 81,014 cycles read as 15,478) and showed the C multiply at "31 cycles per weight". Every run is now sized under 65,536 cycles; the earlier E24 and E26 runs were all below that limit (largest 55,332).
