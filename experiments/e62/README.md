# E62: table rsqrt / rcp against the VFP on the Pi Zero

Question (from a reader): does the Quake-style table seed + Newton step for 1/√x and 1/x speed up the Pi Zero, which has VFP square root and divide?

Pi Zero v1.1 (ARM1176JZF-S, 1 GHz, stock clocks), gcc 14.2 `-O2 -march=armv6zk -mfpu=vfp -mfloat-abi=hard -fno-math-errno`, 4,096 inputs × 500, 2026-12-30. Source: `rsq_bench.c` (the same `rsqrt_tab` / `rcp_tab` as `pi/q3pi.c`).

| | ns per call (≈ cycles) |
| --- | --- |
| loop only | 8 |
| `1/sqrtf` (VFP) | **46** |
| `rsqrt_tab` | 53 |
| `1/x` (VFP divide) | **24** |
| `rcp_tab` | 34 |

The tables are 15–40 % slower than the VFP. Per Gemma 3 270M token there are about 160 rsqrt calls (norms) and 70 reciprocals (softmax): about 11 µs of a 224 ms token (0.005 %). The VFP would save about 2 µs per token (0.001 %), below run-to-run noise.

## Whole engine on the Pi (GPU build)

`q3pi_hwmath.c` is `pi/q3pi.c` with `-DHWMATH` returning `1.0f / sqrtf(x)` and `1.0f / x` from `rsqrt_tab` / `rcp_tab`. Both built `-O3 -mcpu=native -DQ3_QPU` (the hardware one also `-fno-math-errno`), Gemma 3 270M Q8_0, `data/prompts.ids`, `--n 32`, clean boot, all matrices and LM-head rows in GPU memory, runs alternated:

| Run | Decode | ms/token | Prompt |
| --- | --- | --- | --- |
| table | 4.46 tok/s | 224.4 | 10.9 tok/s |
| hardware | 4.46 tok/s | 224.2 | 11.2 tok/s |
| table | 4.46 tok/s | 224.3 | 11.1 tok/s |
| hardware | 4.47 tok/s | 223.8 | 11.1 tok/s |

Tokens: identical between the two builds (all 5 prompts x 32). The ±0.3 ms spread is run-to-run noise; the predicted gain was 0.002 ms.

Side finding: a first try ran at 3.01 tok/s with "16384 LM-head rows on the ARM". Compiling and running the microbenchmark on the Pi after boot had left unmovable pages scattered through the CMA pool (kernel: `cma: __cma_alloc ... ret: -16`). A reboot, then the run with nothing before it, gave 4.46 again.

Result: no speed effect on the Pi either way. The tables stay because their accuracy cost is at the noise floor and changing them would change the engine's reference bits for no measurable gain. They pay only on hardware without these instructions (AVR, Cortex-M0). Note: the ARM1176 has no integer divide instruction, but it does have VFP divide and square root.
