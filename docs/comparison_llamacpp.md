# q3pi against llama.cpp on a Raspberry Pi Zero W

A comparison for reviewers: the same model on the same board, run by llama.cpp (an established, general engine) and by q3pi (this project's engine, tuned for this board). Measured 2026-12-30.

## Summary

| Engine | Decode | Prompt | vs llama.cpp (decode) |
| --- | --- | --- | --- |
| llama.cpp (master `6790357d4`, static ARMv6 build) | 0.25 tok/s | 0.75 tok/s | 1.0x |
| q3pi, CPU build (ARM only) | 0.61 tok/s | 1.5 tok/s | 2.4x |
| **q3pi, GPU build** (`-DQ3_QPU`, ARM + VideoCore IV) | **4.43 tok/s** | **11.1 tok/s** | **18x** |
| q3pi, GPU build, `--cull 0.6` (lossy, see below) | 4.87 tok/s | 11.0 tok/s | 19x |

The q3pi CPU and GPU builds produce **identical tokens**. Both use the same arithmetic, an exact row sum rounded once (see Accuracy).

## Setup

| | |
| --- | --- |
| Board | Raspberry Pi Zero W: one ARM1176JZF-S core at 1 GHz (ARMv6, VFPv2, no NEON), 512 MB, VideoCore IV GPU (12 QPUs at 300 MHz) |
| OS | Raspberry Pi OS Lite 32-bit (Trixie), kernel 6.18 |
| Clocks | stock (ARM 1,000 MHz, GPU core 400, V3D 300, SDRAM 450); 36–53 °C, never throttled |
| Model | Gemma 3 270M, instruction-tuned (`google/gemma-3-270m-it`) |
| Weights | Q8_0 in both engines (int8 with one fp16 scale per 32). llama.cpp: 291.5 MB GGUF from its own converter (`--outtype q8_0`). q3pi: 289.7 MB `.q3pi` from `tools/make_q3pi.py` |
| Threads | 1 (the board has one core) |
| Boot settings for the GPU build | KMS display driver off, `gpu_mem=64`, `cma=320M` on the kernel command line; run as root |

## Method and caveats

- **Workloads differ slightly.** llama.cpp: `llama-bench -p 16 -n 32 -t 1 -r 1` (a synthetic 16-token prompt, 32 generated tokens). q3pi: 5 real prompts (`data/prompts.ids`, 7 to 20 tokens), up to 32 tokens each, greedy decoding. At these context lengths both runs are dominated by the weight matrices, so the difference in workload is small next to the gaps measured.
- **Prompt speed**: llama.cpp processes the prompt as a batch. q3pi's GPU build reads each weight once for 2 prompt tokens; its CPU build processes the prompt one token at a time. Both skip the LM head for all but the last prompt token.
- **llama.cpp was built without tuning for this board**, as most users would build it (`GGML_NATIVE=OFF`; generic ARMv6). Nothing in its source would speed up this CPU with other flags: its fast ARM paths require NEON.
- The q3pi GPU build needs the boot settings above and root access. It is not a drop-in change.
- **Not measured:** llama.cpp with more threads (the board has one core), llama.cpp's own KL against fp32, and other quantization formats in llama.cpp (Q4_0 and similar). On this model plain 4-bit rounding is very lossy in q3pi's measurements (FFN alone at 4 bits: KL 0.47).

## Accuracy

Both engines use the same Q8_0 weights. They differ in how a row's sum is formed:

- **llama.cpp** (and q3pi before E52): per block, `sum += int_dot * (d_w * d_x)` in fp32, one rounding per block.
- **q3pi now** (E52): the row's exact sum (every term an exact integer times a power of two, added in a 64-bit or 512-bit integer), rounded once to fp32. This is Ulrich Kulisch's exact dot product.

Measured in q3pi, against the exact fp32 model (`q3lm`) on 1,792 tokens of `data/eval.ids`, every 8th position:

| Row-sum arithmetic | KL mean | KL p99 | KL max | top-1 agreement |
| --- | --- | --- | --- | --- |
| per-block float chain (llama.cpp's form), x86 without FMA | 6.51e-3 | 3.77e-2 | 0.062 | 94.2 % |
| exact sum, one rounding (q3pi now), **measured on the Pi Zero** (GPU build) | **8.09e-3** | **7.27e-2** | **0.105** | **95.5 %** |

The two rows differ by less than this measurement resolves: with x86's default FMA contraction the order was the reverse (8.04e-3 and 7.59e-3). q3pi uses the exact sum because each row is correctly rounded and the CPU and GPU builds give identical tokens, not because its KL is lower. The Pi's logits are bit-identical to an x86 build with `-ffp-contract=off`.

The float-chain row measures the arithmetic llama.cpp uses, inside q3pi. llama.cpp itself was not scored. Most of the remaining KL comes from Q8_0 quantization of weights and activations, which both engines share.

**`--cull 0.6`** (q3pi, opt-in) scores only the most likely 60 % of the vocabulary, by cluster. With the Pi's arithmetic it changed 1 of 40 chat prompts (x 64 tokens; the changed answer is wrong) and none of 45 earlier prompts; task scores moved by +0.2 (ARC-Easy) and −0.6 (HellaSwag) points, inside their 95 % intervals (E58). Lower fractions change answers (0.3: 31 of 40 identical).

## Why the gap

On this board, llama.cpp runs code that is reasonable for a generic CPU, and q3pi was tuned for this one. From llama.cpp's source (`ggml/src/ggml-cpu/`):

| | llama.cpp on ARMv6 | q3pi |
| --- | --- | --- |
| Q8_0 dot product | `ggml_vec_dot_q8_0_q8_0_generic`, a scalar loop (NEON paths not available) | ARMv6 `SMLAD` (two multiply-adds per instruction), two accumulators, software prefetch, two rows per pass: 2.6x the plain loop |
| fp16 → fp32 scales | `ggml_table_f32_f16`, a 256 KB table: it does not fit the 16 KB L1 | bit operations: 1.29x on the whole token |
| Row sum | per-block float chain | exact sum, one rounding |
| GPU | no backend for the VideoCore IV (no Vulkan driver exists for it) | the 12 QPUs do every matrix product, bit-identical to the ARM: int8 dot products, IEEE-exact integer arithmetic, direct V3D register launch, weights in a CMA pool |
| Logits | only where needed | the same (added in E53) |
| Prompt | batched | 2 tokens per GPU pass (E54) |

Where q3pi's GPU build spends a decode token (225 ms): about 175 ms on the QPUs (streaming 268 MB of weights at about 80 % of the GPU's measured 2.3 GB/s read ceiling) and about 30 ms of ARM work (attention, norms, quantization).

## Reproduce

- llama.cpp: build recipe and commands in [`experiments/e50/llamacpp_baseline.md`](../experiments/e50/llamacpp_baseline.md).
- q3pi CPU build: `gcc -O3 -mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard -o q3pi pi/q3pi.c -lm`, then `./q3pi gemma-3-270m-q8.q3pi --prompts data/prompts.ids --n 32 --cull 0`.
- q3pi GPU build: the same with `-DQ3_QPU`, run with `sudo`, on a Pi set up as in Setup; `pi/q3qpu.h` and `pi/q3qpu_code.h` are next to `q3pi.c`.
- Token identity between the builds: `cmp` of the two `--out` files. KL: `q3lm --dump-logits FILE 8`, `q3pi --score data/eval.ids --dump-logits FILE 8 --ctx 2048`, and the KL script in [`gpu_next_steps.md`](gpu_next_steps.md) (E52).

Every q3pi lever and its source: [`inspirations.md`](inspirations.md). The GPU experiments: [`gpu_next_steps.md`](gpu_next_steps.md) and [`experiments/e50/README.md`](../experiments/e50/README.md).
