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
| i7-10700 (x86, AVX2 auto-vectorized) | 1 | 35.2 tok/s (28.4 ms/token) | full LM head |
| Raspberry Pi 3 Model B | 4 | pending | prediction: 2–4 tok/s full, 3–6 tok/s with --cull 0.3 |

Quality on x86 (5 chat prompts, 64 tokens): word-for-word the same as the exact fp32 model on 2 to 3 of 5 prompts; the same class as the q3lm engine in the same configuration (KL 6.9e-3, top-1 96.4 %).
