# llama.cpp on the Pi Zero: the baseline (2026-12-30)

What an untuned engine gets on this board, for comparison with q3pi.

| Engine (Pi Zero W, Gemma 3 270M Q8_0, 1 thread) | Decode | Prompt |
| --- | --- | --- |
| llama.cpp `6790357d4` (`llama-bench -p 16 -n 32 -t 1`) | **0.25 tok/s** | 0.75 tok/s (batched prefill) |
| q3pi, plain C (the start of this project) | 0.25 tok/s | |
| q3pi, CPU build (E48 + E52 + E53 + E54) | 0.61 tok/s | 1.5 tok/s |
| q3pi, GPU build (`-DQ3_QPU`, exact) | **4.43 tok/s** | **11.1 tok/s** |

38.5 °C, not throttled. The q3pi figures are 5 prompts x 32 tokens; the llama.cpp figures are llama-bench's synthetic prompt of 16 and generation of 32.

## Why llama.cpp is at the plain-C figure on this chip

Read in its source (`ggml/src/ggml-cpu/`):

- The Q8_0 dot product on ARM uses NEON or dot-product instructions when present; the Pi Zero's ARM1176 has neither, so it runs `ggml_vec_dot_q8_0_q8_0_generic`, a scalar loop (no ARMv6 `SMLAD`).
- fp16 scales go through `ggml_table_f32_f16`, a 256 KB lookup table (no F16C or NEON fp16 here). That is the table that thrashed the ARM11's 16 KB cache in E48; replacing it with bit operations gave q3pi 1.29x.
- The row sum is the per-block float chain `sumf += sumi * (d_x * d_y)`, the arithmetic E52 replaced with an exact sum.
- There is no backend for the VideoCore IV GPU (its Vulkan backend needs a Vulkan driver, which this GPU does not have).
- What llama.cpp has that q3pi only added late: logits only for the tokens that need them (E53), and batched prefill (q3pi's 2-position GPU kernel, E54, is a small version of it).

## How it was built (reproducible)

On an x86 Linux PC, with the zig toolchain the project already uses for static ARMv6 builds:

```sh
cat > zcc <<'S'
#!/bin/sh
exec zig cc -target arm-linux-musleabihf -mcpu=arm1176jzf_s "$@"
S
cat > zcxx <<'S'
#!/bin/sh
exec zig c++ -target arm-linux-musleabihf -mcpu=arm1176jzf_s "$@"
S
chmod +x zcc zcxx
cmake -S llama.cpp -B build-armv6 -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=armv6l \
  -DCMAKE_C_COMPILER=$PWD/zcc -DCMAKE_CXX_COMPILER=$PWD/zcxx -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_BACKEND_DL=OFF
cmake --build build-armv6 -j 6 --target llama-bench        # a static 32-bit ARM binary
# the model: llama.cpp's converter, straight to Q8_0 (needs sentencepiece)
python convert_hf_to_gguf.py gemma-3-270M-it --outtype q8_0 --outfile gemma-3-270m-it-q8_0.gguf
# on the Pi:
./llama-bench -m gemma-3-270m-it-q8_0.gguf -p 16 -n 32 -t 1 -r 1
```

(`zig objcopy --strip-all` reported "unimplemented" and wrote an empty file; the unstripped 116 MB binary was copied instead.)
