# Hacks and their sources

The tricks `q3pi` uses on a Pi Zero, what each gained, and where it came from. All are exact (identical
tokens) unless marked lossy. Full tables: [docs/tricks_cpu_and_gpu.md](docs/tricks_cpu_and_gpu.md),
[docs/old_school_tricks.md](docs/old_school_tricks.md); outside work: [docs/how_others_do_it.md](docs/how_others_do_it.md).

## Format and math (both builds)

| Hack | Gain | Source |
|---|---|---|
| Q8_0 weights: 32 int8 values share one fp16 scale; activations quantized the same way | 3.8× smaller than fp32, integer inner loop | block floating point (1970s DSPs, NICAM); llama.cpp / GGML Q8_0 |
| Memory-mapped model file | instant load (CPU build) | Unix `mmap` |
| 1/√x and 1/x from a table seed + one Newton step | no accuracy cost; **no speed gain on the Pi** (VFP is faster: 46 vs 53 cycles, 24 vs 34; either way 0.005 % of a token, [E62](experiments/e62/README.md)). Pays only on chips without hardware sqrt/divide | Quake III fast inverse square root (1999) |
| exp from the float's exponent bits + a short polynomial | no accuracy cost; speed not measured on the Pi (a small part of a token) | Schraudolph (1999); Lawson minimax fit (1961) |
| GELU by table + unbiased linear interpolation | no accuracy cost; speed not measured on the Pi (a small part of a token) | sine tables in 1980s games and demos |
| fp16 → fp32 by bit operations, not a 256 KB table | 1.29× (the table thrashed the 16 KB cache) | classic float bit hacks |
| Exact row sums: integer terms in a wide accumulator, one rounding | correctly rounded; CPU and GPU agree bit for bit | Kulisch's exact dot product (1970s–80s) |
| 64-bit sums from 32-bit adds with carry | 3 instructions per 64-bit add on the GPU | multi-word arithmetic (6502 / Z80 `ADC`) |
| No LM head for prompt tokens before the last | prompts 4.5 → 8.3 tokens/s (GPU) | — (only the last prompt token's output is used) |

## CPU build (ARM11)

| Hack | Gain | Source |
|---|---|---|
| Two multiplies per instruction (`SXTB16` + `SMLAD`) | part of 1.53× | dual-MAC DSPs (TMS320); Arm CMSIS-NN |
| Two accumulators | 9.8 → 8.8 ns per weight | pipelining on vector machines |
| Software prefetch (`PLD`; the ARM11 has no hardware prefetcher) | 8.8 → 5.9 ns per weight | 1990s prefetch instructions |
| Two weight rows per pass | 1.32× | unroll-and-jam (1970s compilers), BLAS |
| Result: 0.25 → 0.65 tokens/s | 2.6× | |

## GPU build (VideoCore IV, 12 QPUs)

| Hack | Gain | Source |
|---|---|---|
| Matrix work on the idle GPU | the whole 7× | QPUs (Broadcom 2012); py-videocore and rpi-vcsm (Idein) |
| Launch by writing V3D registers, not the firmware mailbox | 1.3 → 0.1–0.24 ms per launch | Andrew Holme's GPU_FFT |
| GPU memory from Linux's CMA pool (`cma=320M`) | the whole model in GPU memory | the Pi kernel's vc_sm_cma driver |
| Rows interleaved for the texture unit: 16 rows, one per lane | streaming at 1.1–1.5 GB/s (ARM: 0.375) | data-oriented design (Acton, 2009) |
| Weights stored as w + 128, corrected by 128·Σx | exact with the GPU's unsigned unpack | offset-binary arithmetic |
| 24-bit multiplier stretched by modular arithmetic | exact int8 block sums, no sign handling | two's-complement wrap-around |
| IEEE rounding built from integer ops (the GPU's own floats are 1 ulp off) | bit-identical to the ARM | software floating point (1970s–80s micros) |
| Flag rare rows (denormal, inf, NaN) and redo them on the ARM | exact without special cases on the GPU | FPU trap-to-software |
| Loop fit to the ~512-instruction cache; scheduling, dual issue | 592 → 396 instructions; 2.99 → 3.30 tokens/s | compiler back ends (list scheduling, Chaitin 1981) |
| Argmax on the GPU (floats compared as integers) | reads 192 values, not 2 MB, per token | the sign-magnitude key trick for sorting floats |
| Matrices with the same input stacked in one launch (q+k+v, gate+up) | 54 fewer launches per token | kernel fusion |
| Two prompt tokens per pass | faster prompts (~11 tokens/s) | batching |
| Wide inputs in exponent ranges, each summed exactly, joined on the ARM | no rows redone on the ARM (Qwen, MiniCPM) | Ozaki scheme (Ozaki, Ogita, Oishi, Rump, 2012) |
| Result: 0.65 (CPU) → 4.47 tokens/s | 6.9× | |

## Lossy, opt-in

| Hack | Gain | Cost | Source |
|---|---|---|---|
| `--cull 0.6`: score only the likeliest 60 % of the vocabulary, by cluster | 4.47 → ~4.9 tokens/s | 1 of 40 chat answers changed | Quake's potentially visible sets (1996) |
