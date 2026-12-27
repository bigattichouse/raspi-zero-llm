# E24: tiny tests of three dismissed ideas (2026-12-27)

Three ideas from the 1960s to 80s were dismissed on paper. Each got a short test. On the simulated CPUs the metric is **cycles per token** = measured cycles per operation × operations per token (`cycles_per_token.py`, context 128). The cycle counts cover arithmetic only: weight fetch and the per-block scale multiply are not counted.

| Test | Prediction | Result | Verdict |
| --- | --- | --- | --- |
| E24a CORDIC / shift-add exp | equal accuracy at 24 steps; slower than the int16 table | shift-add equals the float table at 20 steps and is 1.8x faster on the ATtiny85; the int16 table is faster still; CORDIC is the slowest. All exp versions are 0.1 % to 1 % of a token's cycles | held; **irrelevant at the token level** |
| E24b weights streamed from storage | s/token = bytes streamed / disk speed | 14.0 s/token against 0.29 s in RAM (49x), Qwen3-1.7B with 1 GB of memory | held; **dropped** |
| E24c compiled weights | code 3x to 6x larger; slower; zeros under 2 % | x86: 1.04x faster, 12.4x larger. ATtiny85 -O2: **28.5 cycles/MAC, 1.75x faster than quarter squares**, at 55 bytes of flash per weight | size held (worse), speed failed: **fastest arithmetic on a CPU without a multiplier, unusable for size** |

## E24a: exp without multiplies

`exp_shift.h` (tables from `gen_tables.py`). Input x ≤ 0 in Q24, the softmax domain. Range reduction by repeated subtraction of ln 2 (no multiply); output packed into float bits.

Accuracy on x in [−12, 0] (`host_test.c`, 2 million points; `host_results.txt`):

| Method | Steps | Max rel. error | Bias | x86 scalar ns/call |
| --- | --- | --- | --- | --- |
| float 8-entry table + cubic (the stack) | — | 1.4e-6 | +1.0e-7 | 9.3 |
| int16 table + cubic | — | 5.3e-5 | −1.1e-5 | 7.3 |
| shift-add (Meggitt pseudo-multiplication, HP-35 family) | 20 | 1.1e-6 | −5.0e-7 | 64 |
| shift-add | 24 | 1.8e-7 | −5.7e-8 | 72 |
| hyperbolic CORDIC (Volder, Walther) | 20 | 3.9e-6 | −2.4e-8 | 57 |
| hyperbolic CORDIC | 24 | 3.5e-7 | −2.4e-8 | 68 |

Cycles per call in simavr (`avr_exp.c`, `measure_avr.sh`, 8 calls minus overhead, `avr_results.txt`):

| Method | ATtiny85 (no MUL) | ATmega328P (MUL) | Gemma 3 270M, ATtiny85, M cycles/token |
| --- | --- | --- | --- |
| float table + cubic (the stack, soft float) | 3,815 | 2,459 | 35.2 |
| int16 table + cubic | 1,620 | 834 | 14.9 |
| shift-add, 20 steps | 2,151 | 2,155 | 19.8 |
| hyperbolic CORDIC, 20 steps | 5,340 | 4,732 | 49.2 |
| avr-libc expf | 4,129 | 2,444 | — |

A Gemma token costs 13.6 G cycles of quarter-square MACs, so the best exp saves 0.15 % of a token. Of the stack's math functions, exp is not worth changing on these CPUs. Shift-add is the fallback only if the int16 table's biased 5e-5 error proves too large at the model level (not tested).

## E24b: weights streamed from storage

Qwen3-1.7B (1,838 MB) run by `pi/q3pi`, one thread, in a `systemd-run --user --scope` with MemoryMax 1 GB and no swap, from an uncached copy of the file (written with O_DIRECT). The disk is a 7,200 rpm HDD: 154 MB/s sequential O_DIRECT reads.

| Memory | Decode | Major faults |
| --- | --- | --- |
| unlimited (in page cache) | 282 ms/token | 0 |
| 1 GB | 13,977 ms/token | 488 (plus readahead) |

13.98 s/token × 131 MB/s ≈ the whole file every token: a decode is a cyclic scan, the worst case for LRU, so the cache keeps almost nothing useful. Pinning part of the model would stream only the excess, but even 10 % excess at SD-card speed (about 40 MB/s) costs seconds per token. Dropped.

## E24c: compiled weights ("compiled sprites")

x86 (`gen_compiled.py`, `bench_compiled.c`): Gemma layer 3 `wq`, 1024 × 640, every weight and scale an immediate, zeros left out. Output bit-identical to the Q8_0 scalar loop.

| | Q8_0 data + scalar loop | Compiled |
| --- | --- | --- |
| Bytes | 696,320 | 8,666,269 code (12.4x) |
| Time, best of 30 | 0.406 ms | 0.389 ms (1.04x) |
| Compile time | — | 3 min 48 s for one matrix |

Zero weights: 0.83 % (`wq`), 0.99 % (`wd`); |w| ≤ 1: 2.4 % to 3.0 %; powers of two: 10 % to 11 %. Skipping zeros saves nothing.

AVR (`avr_compiled.c`, `measure_avr_compiled.sh`): 64 real Gemma weights (layer 3 `wq`, row 5) as immediates; cycles per MAC = (64-MAC run − 32-MAC run) / 32; `avr_compiled_results.txt`.

| Method | ATtiny85 -Os | ATtiny85 -O2 | ATmega328P -O2 | Flash per weight, ATtiny85 -O2 |
| --- | --- | --- | --- | --- |
| C multiply loop | 151.3 | 151.3 | 21.0 | 1 byte (data) |
| Quarter-square table | 50.0 | 50.0 | 50.0 | 1 byte + 1 KB table |
| Compiled weights | 144.3 | **28.5** | **15.9** | 55 bytes |

At -O2 avr-gcc turns each constant multiply into shifts and adds. At -Os it calls the libgcc routine with a constant, so it gains nothing. Cycles per token, Gemma 3 270M on the ATtiny85: 41.3 G (C multiply), 13.6 G (quarter squares), 7.8 G (compiled). But 268 M weights × 55 bytes is 14.7 GB of code. Bytes read per weight go up 55x, which is the wrong direction on every machine that is bandwidth-bound.

Follow-up worth a test: the speed comes from cheap constant multiplies, not from the code itself. Weights restricted to ±2^a ± 2^b (two shifts and an add, stored in one byte) could keep most of the 28.5-cycle speed at 1 byte per weight; the quality cost needs the KL method.

## Files

- `exp_shift.h`, `gen_tables.py` → `exp_tables.h`, `host_test.c`, `avr_exp.c`, `measure_avr.sh`
- `extract_q8.py` (one Q8_0 matrix from a .q3pi), `gen_compiled.py`, `bench_compiled.c`
- `avr_compiled.c`, `avr_compiled_w.h` (generated weights), `measure_avr_compiled.sh`, `m_Os.sh`, `m_O2.sh`
- `cycles_per_token.py` → `cycles_per_token.txt`; `stream_results.txt` (E24b raw output), `qwen_prompts2.ids`
- Not in git (regenerate): `gemma_l3_*.bin`, `compiled_wq.c`, the benchmark binaries
