# Multiplying on a potato

On a CPU with no hardware multiplier, the fastest int8 multiply we measured is exact: a quarter-square table, 2.8x faster than the compiler's software routine. The log-domain approximations, including the iterative log multiplier that is close enough for the model, are slower than the software routine on this kind of CPU.

## Cycles for one int8 x int8 multiply-accumulate

Measured in simavr with the 16-bit Timer1 at the CPU clock; cycles per MAC = (cycles for 64 MACs - cycles for 32 MACs) / 32. All methods are plain C (avr-gcc 14.3, -Os). Raw data: `experiments/potato/avr_cycles.csv`.

| Method | Exact? | ATtiny85 (no multiplier) | ATmega328P (2-cycle MULS) |
| --- | --- | --- | --- |
| C multiply (libgcc software routine / MULS) | yes | 144 | 22 |
| Quarter-square table, Q[a+b] - Q[a-b] | yes | 52 | 52 |
| Log/antilog tables | no (rms 1.4e-3) | 146.5 | 146.5 |
| Iterative log multiplier, 0 corrections | no (rms 1.1e-1) | 207.5 | 207.5 |
| Iterative log multiplier, 1 correction | no (rms 1.3e-2) | 334.5 | 334.5 |
| Iterative log multiplier, 2 corrections | no (rms 1.5e-3) | 383.0 | 383.0 |
| Iterative log multiplier, 3 corrections | no (rms 1.5e-4) | 393.7 | 393.7 |
| Shift-and-add loop | yes | 431.8 | 132.5 |

Errors are exhaustive over all 65,536 int8 pairs (`potato/host_test.c`). The quarter-square table is 1,026 bytes of flash; the ATtiny85 has 8 KB.

## Why

- **Quarter squares are an exact identity:** a·b = ⌊(a+b)²/4⌋ − ⌊(a−b)²/4⌋, so two table reads and two subtractions replace the multiply. Tables of quarter squares were published by Ludolff (1690), Voisin (1817) and Leslie (1820) as an alternative to logarithms ([Wikipedia](https://en.wikipedia.org/wiki/Multiplication_table)), and the method was used again on 8-bit microcomputers.
- **The log-domain methods need shifts by a variable amount.** AVR shifts one bit per instruction, so `1 << k` is a loop. In hardware, a barrel shifter is cheap and a multiplier array is not, so the iterative log multiplier is a hardware method.
- **A hardware multiplier beats every trick.** With MULS (8 × 8 bits in 2 cycles, [AVR instruction set](https://en.wikipedia.org/wiki/Atmel_AVR_instruction_set)), the C multiply is the fastest method.

## What this means for "Quake math" on weak hardware

- Use the hardware's own fast instruction where one exists (MULS on an ATmega, native rsqrt/rcp/exp on a GPU).
- Where it does not exist, an exact identity with a small table (quarter squares; the fp16 GELU table on a CPU) beats approximate arithmetic.
- The approximations pay where they replace an expensive operation: transcendental functions on a CPU (the free bundle, 500 to 228 us/token on the scalar path).

## The whole stack: int8 weights and activations

The quarter-square method needs int8 activations as well as int8 weights (W8A8). Measured on the three models (E12; KL / top-1 against the exact model):

| | Gemma 3 270M | Qwen3 0.6B | Qwen3 1.7B |
| --- | --- | --- | --- |
| Q8_0 weights only | 2.7e-3 / 97.7 % | 1.1e-3 / 97.8 % | 1.6e-3 / 98.6 % |
| int8 activations, blocks of 32 | 4.9e-3 / 96.9 % | 1.6e-3 / 98.0 % | 1.5e-3 / 98.1 % |
| int8 activations, one scale per row | 7.4e-2 / 89.6 % | 3.0e-2 / 92.1 % | 4.9e-2 / 91.1 % |
| W8A8 (Q8_0 weights + block-32 activations) | 7.1e-3 / 96.5 % | 2.8e-3 / 96.4 % | 3.3e-3 / 97.8 % |
| W8A8 + the free math bundle | 7.4e-3 / 96.4 % | 2.8e-3 / 97.6 % | 3.0e-3 / 98.1 % |

- **The block scale is necessary.** One scale for each row is 10x to 30x worse: a few outlier activations set the scale, and the other values lose their resolution.
- **The KL of W8A8 is about the sum of its parts**, as for the math approximations.
- **The free math bundle adds nothing measurable on top of W8A8.**
- Block-32 W8A8 is what the ggml CPU backend does for Q8_0 weights. So a multiplier-less CPU can run W8A8 with exact quarter-square block dot products (one scale multiply for each 32 MACs) and the free math bundle, at the quality of llama.cpp Q8_0 on a CPU.
