# 4. The CPU build

```sh
gcc -O3 -mcpu=native -o q3pi q3pi.c -lm          # on the Pi (gcc 14 tested)
./q3pi gemma.q3pi --prompts my_prompts.ids --n 64 --out answers.ids
```

Options: `--n` tokens per answer, `--ctx` context length (default 1024), `--out` answer ids (one line per
prompt; without it they go to stdout), `--cull F` lossy ([07_options.md](07_options.md)). The last line
printed is the speed. A stop token ends an answer early.

On a multi-core Pi add `-fopenmp` (matrix rows split over cores).

## Why it is 2.6× a plain build (0.25 → 0.65 tokens/s)

The Pi Zero's ARM11 is compute-bound: about 15 cycles per weight in plain C. Each change below removes
work or a stall per weight; the code picks them when the compiler sees ARMv6 SIMD (`__ARM_FEATURE_SIMD32`).

| Change | Tokens/s |
|---|---|
| plain C dot product | 0.25 |
| `SXTB16` + `SMLAD`: two 8×8 multiplies per instruction; two accumulators; `PLD` prefetch 64 bytes ahead (no hardware prefetcher) | 0.38 |
| fp16 scales by bit operations (a 256 KB table thrashed the 16 KB cache) | 0.49 |
| two weight rows per pass (each activation word used twice) | **0.65** |

Then the row sums are exact (integer terms, one rounding: [06_exactness.md](06_exactness.md)), so the
answers do not depend on how the sum is ordered. Measurements: [experiments/e48](../experiments/e48/README.md).

## Memory

The model file is memory-mapped: loading is instant and Linux pages weights in as they are read. Gemma
needs ~290 MB of the Zero's ~380 MB free. In GPU mode Linux has ~298 MB, which slows the CPU build;
restore the normal boot files for CPU-only use ([05_gpu_build.md](05_gpu_build.md)).
