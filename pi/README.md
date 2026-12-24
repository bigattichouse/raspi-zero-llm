# q3pi: the potato engine

A small portable C99 engine (decode, greedy) built from the measured results of this project: Q8_0 weights memory-mapped, block-32 int8 activations with int32 dot products, the portable "free" math levels (table-seed rsqrt/rcp, register-table exp, unbiased interpolation GELU/SiLU, Taylor sin/cos), and optional LM-head culling with the vocabulary stored in cluster order.

## Files

- `q3pi.c`: the engine (no intrinsics, no BLAS; OpenMP optional).
- `../tools/make_q3pi.py MODEL_DIR CLUSTERS OUT`: writes the deployment file. Gemma 3 270M: 289.7 MB.

## Build and run

```sh
# on the Pi (Raspberry Pi OS 64-bit): sudo apt install build-essential
gcc -O3 -mcpu=native -fopenmp -o q3pi q3pi.c -lm
./q3pi gemma-3-270m-q8.q3pi --prompts prompts.ids --n 64               # full LM head
./q3pi gemma-3-270m-q8.q3pi --prompts prompts.ids --n 64 --cull 0.3    # best 30 % of the vocabulary
```

Decode the output ids with `tools/decode.py` on a machine with the tokenizer.

## Measured

| Machine | Threads | Decode | Notes |
| --- | --- | --- | --- |
| i7-10700 (x86, AVX2 auto-vectorized), Gemma 3 270M (290 MB) | 1 | 35.2 tok/s | full LM head |
| i7-10700, Qwen3-0.6B (639 MB) | 1 | 15.2 tok/s | full LM head |
| i7-10700, Qwen3-1.7B (1,838 MB) | 1 | 5.7 tok/s | full LM head |
| Raspberry Pi Zero v1.1 (ARMv6, 1 core, 512 MB), Gemma 3 270M | 1 | pending | prediction: 0.5–2 tok/s; about 1.5x with --cull 0.3 |
| Raspberry Pi 3 Model B (4x A53, 1 GB), Gemma 3 270M | 4 | pending | prediction: 2–4 tok/s; 3–6 tok/s with --cull 0.3 |
| Raspberry Pi 400 (4x A72, 4 GB), Qwen3-1.7B | 4 | pending | prediction: 1.5–2.5 tok/s |

Quality on x86 (5 chat prompts, up to 64 tokens), word for word against the exact fp32 model:

| Model | Identical answers | First difference in the others |
| --- | --- | --- |
| Gemma 3 270M | 2 to 3 of 5 | tokens 5, 11, 26 |
| Qwen3-0.6B | 4 of 5 | token 53 |
| Qwen3-1.7B | 4 of 5 | token 27 |

Gemma is in the same class as the q3lm engine in the same configuration (KL 6.9e-3, top-1 96.4 %); the larger models tolerate W8A8 better.

## Performance model (before any Pi run)

Decode time per token is about max(bytes read / memory bandwidth, multiply-adds / int8 throughput). Bandwidth from measured tinymembench memcpy rates ([Digi-Key forum](https://forum.digikey.com/t/raspberry-pi-5-vs-other-models-memory-tests/53453)): Pi Zero 291 MB/s, Pi 3B 1,297 MB/s, Pi 4 / 400 about 2,600–2,700 MB/s. A memcpy reads and writes each byte, so streaming read bandwidth is taken as 1x to 2x these rates.

| Pi, model | Bytes / token | Bandwidth bound | Compute bound | Modelled decode |
| --- | --- | --- | --- | --- |
| Zero, Gemma 3 270M | 290 MB | 0.5–1.0 s | 0.8–1.1 s (ARM11 scalar, 3–4 cycles per int8 MAC) | 0.5–1 tok/s |
| Zero, Gemma 3 270M, --cull 0.3 | 166 MB | 0.3–0.6 s | 0.5–0.6 s | 1–1.7 tok/s |
| 3B, Gemma 3 270M, 4 cores | 290 MB | 0.11–0.22 s | 15–30 ms (NEON) | 4.5–9 tok/s |
| 400, Qwen3-1.7B, 4 cores | 1.84 GB | 0.34–0.68 s | about 0.1 s | 1.5–3 tok/s |

The Zero is near compute-bound (the cheap-arithmetic work matters there); the 3B and 400 are bandwidth-bound (bytes per token decide). The static zig builds have no OpenMP; on the 3B and 400 time a native `gcc -fopenmp` build.

## Raspberry Pi Zero over USB

The Zero's micro-USB port marked "USB" (not "PWR") is OTG, so one cable gives power and a network link:

1. Flash Raspberry Pi OS Lite (32-bit) with Raspberry Pi Imager; in its settings set a hostname, a user and password, and enable SSH.
2. On the card's boot partition, add `dtoverlay=dwc2` at the end of `config.txt`, and add ` modules-load=dwc2,g_ether` after `rootwait` in `cmdline.txt` (one line).
3. Plug the "USB" port into the PC. A new network interface appears; the Zero answers at `<hostname>.local`.
4. The Zero v1.1 has no Wi-Fi, so build a static ARMv6 binary on the PC (`zig cc -target arm-linux-musleabihf -mcpu=arm1176jzf_s -O3 -static`) and copy it with the model file.
