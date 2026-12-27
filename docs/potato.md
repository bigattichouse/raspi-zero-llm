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
| Compiled weights, -O2 (E24c: each weight an immediate; the compiler makes shifts and adds) | yes | 28.5 | 15.9 |
| Exact 8-bit lookup, -O2 (E46a: a 256-entry product table per input, built by additions, 2,597 cycles per input per token) | yes | 25.4 | 25.4 |
| 4-bit pairs through a lookup table (E26; quality of a 4-bit format) | 4-bit | 12.5 + table builds (13.5 on Gemma) | 12.5 (13.6) |

Errors are exhaustive over all 65,536 int8 pairs (`potato/host_test.c`). The quarter-square table is 1,026 bytes of flash; the ATtiny85 has 8 KB. Compiled weights (E24c, 64 real Gemma weights, [experiments/e24](../experiments/e24/README.md)) take 55 bytes of flash per weight on the ATtiny85 and 26 on the ATmega328P, and gain nothing at -Os.

In cycles per token (arithmetic only, Gemma 3 270M, 273 M MACs): 41.3 G with the C multiply, 13.6 G with quarter squares, 7.8 G with compiled weights on the ATtiny85; 5.7 G with MULS and 4.3 G compiled on the ATmega328P. The exact 8-bit lookup (E46a) gives Qwen3-1.7B 43.9 G cycles per token on the ATtiny85 against 86.0 G with quarter squares, for the same output; it needs 512 bytes of RAM per input element for its tables. Every exp version tested in E24a is 0.1 % to 0.4 % of a token.

## Why

- **Quarter squares are an exact identity:** a·b = ⌊(a+b)²/4⌋ − ⌊(a−b)²/4⌋, so two table reads and two subtractions replace the multiply. Tables of quarter squares were published by Ludolff (1690), Voisin (1817) and Leslie (1820) as an alternative to logarithms ([Wikipedia](https://en.wikipedia.org/wiki/Multiplication_table)), and the method was used again on 8-bit microcomputers.
- **The log-domain methods need shifts by a variable amount.** AVR shifts one bit per instruction, so `1 << k` is a loop. In hardware, a barrel shifter is cheap and a multiplier array is not, so the iterative log multiplier is a hardware method.
- **A hardware multiplier beats every trick that keeps weights as data.** With MULS (8 × 8 bits in 2 cycles, [AVR instruction set](https://en.wikipedia.org/wiki/Atmel_AVR_instruction_set)), the C multiply is the fastest such method. Only weights compiled into the code are faster (15.9 against 21 cycles), at 26x the bytes.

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

## The whole potato stack (E20)

**The error budget predicts the full stack.** The potato configuration is Q8_0 weights, block-32 int8 activations, int8 keys and values for context older than 128 tokens, attention culling at max − 12, and the hybrid table math, with the full LM head. Its KL, predicted by adding the single-factor results (E12, E13, E17, E18) before the run, and measured:

| Model | Predicted KL | Measured KL | Measured / predicted | Top-1 | Generations identical |
| --- | --- | --- | --- | --- | --- |
| Gemma 3 270M | 7.24e-3 | 7.10e-3 | 0.98 | 96.5 % | 3/5 |
| Qwen3-0.6B | 3.44e-3 | 3.43e-3 | 1.00 | 96.7 % | 3/5 |
| Qwen3-1.7B | 3.56e-3 | 3.35e-3 | 0.94 | 97.8 % | 4/5 |

With LM-head culling at 30 % added, top-1 is 96.3 % (Gemma), 94.5 % (Qwen3-0.6B), 95.9 % (Qwen3-1.7B), and the scored set holds 99.6 %, 95.4 %, 97.1 % of the probability mass. Culling pays on Gemma (its LM head is 62 % of the weights) but not on Qwen3 (24 % to 28 %, and its clusters rank worse); greedy outputs diverge on most prompts.

### Taguchi L27 over the potato settings

Six factors (weights f32 / q8_0 / q4_0; activations f32 / q8b32 / q8row; LM-head culling off / 30 % / 20 %; KV off / int8 old / int8 all; attention culling off / T = 12 / T = 8; math exact / hybrid / crude) in 27 runs on Gemma 3 270M and Qwen3-0.6B (`experiments/e20/`). Quality: log10 of the top-1 disagreement rate. Cost: bytes read per decode token at the end of the 1.8k-token text, from the configuration and the measured attention-drop share.

- Main effects on quality, largest first: weights (q4_0), math (crude level), activations (per-row scale), LM-head culling, KV format, attention culling; the same order on both models.
- The main effects on cost are not reliable: bytes are multiplicative (weight format × culled share), and in an L27 two-factor interactions alias onto other columns, which gives the `math` column a false cost effect. Cost is computed exactly instead.
- Pareto front (bytes against top-1): the knee is Q8_0 weights on both models. q4_0 falls to 64 % to 74 % top-1; f32 costs 2x to 4x the bytes for the last 2 % of top-1.

| Model | Bytes / token | Top-1 | Configuration on the front |
| --- | --- | --- | --- |
| Gemma 3 270M | 151 MB | 96.9 % | q8_0, cull 20 %, KV int8, attention T = 12 |
| Gemma 3 270M | 312 MB | 97.7 % (4/5) | q8_0, hybrid math |
| Qwen3-0.6B | 740 MB | 96.7 % (3/5) | q8_0, q8b32, KV int8 old, attention T = 12, hybrid math |
| Qwen3-0.6B | 1,044 MB | 97.8 % (5/5) | q8_0, hybrid math |
