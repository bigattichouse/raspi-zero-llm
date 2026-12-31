# How others make models work on very small hardware

Other people have already solved parts of the "potato" problem, often on hardware far weaker than a Raspberry Pi. This page credits each one, says what problem it solves and how, and records what this project took from it, plans to test, or found does not transfer. Game-engine techniques have their own page ([engine_tricks.md](engine_tricks.md)); sources for every method this project implements are in [references.md](references.md).

As of 2026-12-28. "Status" refers to this project: **used** (in the potato stack or the engines), **tested** (measured here, with the result), **planned** (an experiment in [next_experiments.md](next_experiments.md)).

## Microcontrollers: voice on an ESP32-S3

### bog.cool: an expressive companion on a 240 MHz microcontroller

[bog.cool](https://github.com/mitcr006/bog.cool) by mitcr006 (GPLv3) is a fidget companion on a Waveshare ESP32-S3 board (240 MHz dual core, 8 MB PSRAM, 32 MB flash, 466 × 466 AMOLED). It has offline English voice commands, a 6-voice synthesiser, a spring-physics face with 13 expressions, and 32 fidgets.

| What it does | How | What this project takes | Status |
| --- | --- | --- | --- |
| Voice commands with no cloud | Espressif's MultiNet 7 (8-bit) from esp-sr, in its own 6 MB flash partition; push-to-talk; a trailing-silence flush | the closed-set and gating strategies below (E45) | planned |
| New commands from text | Phrases added at run time (`esp_mn_commands_add`), several phrases per command ID ("make a campfire", "campfire") | rank a closed set instead of generating (E45b) | planned |
| LLM-designed fidgets | `v2/describe_a_fidget`: a cloud LLM writes a JSON design against a strict schema; a validator returns actionable errors and the model repairs up to 3 times | the schema and validator as a capability test for a small local model under grammar constraints (E31, E45a) | planned |
| Sound and motion from parameters | Procedural synthesis (oscillators, ADSR, filter) and physics, not stored assets | the principle: generate, do not store | noted |

### esp-sr: Espressif's speech recognition for microcontrollers

[esp-sr](https://github.com/espressif/esp-sr) by Espressif ([documentation](https://github.com/espressif/esp-sr/tree/master/docs/en)).

| What it does | How (from its documentation) | What this project takes | Status |
| --- | --- | --- | --- |
| Always-on listening at low power | A cascade: VADNet (voice activity, 7 % of one ESP32-S3 core, 2.3 ms per 32 ms frame), then WakeNet (wake word, 10 %, 3.3 ms per frame); the command model runs only after them | a cascade for LLMs: a small model answers and the large one runs only when it is unsure (E45c); do not run when nothing is asked (E45d) | planned |
| Up to 300 commands, editable at run time | MultiNet 7 maps text commands to phonemes (grapheme-to-phoneme, ahead of time or at run time) and searches its output only along those phrases (an FST); a phrase is accepted above a probability threshold, otherwise rejected | compute logits only for the tokens a grammar allows, an exact LM-head cut (E45a); rank the allowed answers with a reject threshold (E45b) | planned |
| Robust triggering | WakeNet averages its score over several frames before it triggers | smoothing and hysteresis for any gate in E45c | noted |
| Small, swappable models | 8-bit ("Q8") models in a separate flash partition, memory-mapped, replaceable by language or OTA | the same layout as q3pi's memory-mapped .q3pi file | used (independently) |
| Small, fast networks | WakeNet 9 uses dilated convolutions; WakeNet 9s uses depthwise-separable convolutions | needs training a new architecture; out of scope for pretrained LLMs | does not transfer |

## Microcontrollers: 3D on an ESP32-S3

### Pip3D: a full 3D engine on two 240 MHz cores with no GPU

[Pip3D](https://github.com/pisppus/Pip3D) by Pisppus (MIT; checked out at `../Pip3D`, commit c5fba16, 2026-12-28) renders textured, lit 3D scenes on an ESP32-S3 at 240 MHz with no PSRAM, at 480 × 320. Its README reports about 400,000 flat-shaded triangles per second (13,000 per frame at 30 FPS), 240,000 Gouraud, 165,000 Phong, and 280,000 textured with 128 × 128 textures. It has baked lighting from a desktop path tracer, deferred lights, shadows, water, particles, MLAA, physics and sound. The core is about 20,000 lines of C++ and 25 files of hand-written Xtensa PIE assembly (`Pip3D/Rendering/Simd/`).

The problem it solves is ours in a different form: a large job (a frame) on a CPU with too little fast memory to hold the whole result. Its answers:

| What it does | How (from its source and docs) | What this project takes | Status |
| --- | --- | --- | --- |
| A full frame without a full framebuffer | **Band rendering**: the frame is cut into horizontal bands. Each band has its own Z-buffer and runs every stage (sky, meshes, shadows, lights, effects, UI) before it goes to the panel. Only a band lives in internal SRAM (`Rendering/Band.cpp`, `Buffers/FrameBuffer.hpp`) | the same idea as tiling a matrix-vector product so its working set stays in L1/L2. q3pi already streams each weight row once, and the activation vector (1 to 2 KB of int8) fits in the Pi Zero's 16 KB L1. It changes nothing for us until a model is larger than RAM (next row) | noted |
| Draw while the previous band is sent | **Double buffering**: two band slots. The display DMA sends one while the CPU draws the other, with a semaphore per slot (`flushDone_`) | **prefetch the next layer's weights while the current layer computes.** On the Pi Zero (512 MB) Qwen3-0.6B (639 MB) does not fit, so every token reads part of the model from the SD card. A readahead thread or `madvise(WILLNEED)` one layer ahead overlaps the SD card's DMA with compute (E47a) | planned |
| Skip what cannot be seen | Frustum, back-face and occlusion culling, and portals between rooms (`Camera/Culling.hpp`) | the same principle as LM-head culling (`--cull`) and attention culling | used (independently) |
| Compute in advance what does not change | Baked lighting from a Vulkan path tracer, light probes for moving objects, prebuilt LODs | the same as this project's tables (rsqrt seeds, exp registers, the lookup dot of E46) | used (independently) |
| Cheap angles | **Binary angles**: an angle is a `uint16_t`, so wrap-around mod 2π costs nothing; sin/cos is a 256-entry table plus linear interpolation (`Math/FastMath.hpp`) | RoPE phase as a fixed-point binary angle (`pos × freq` in uint32), so there is no range reduction and no `powf`. q3pi's `rope()` calls `powf` for every element on every token, which is cheap on x86 and expensive on the ARMv6 VFP (E47b) | planned (tiny test) |
| Fast reciprocal | `recip0.s` (a hardware seed) plus one Newton step | the same as q3pi's table-seed rcp | used (independently) |
| Quantise with no visible bias | 4 × 4 ordered dithering (a Bayer matrix) before rounding to RGB565 (`Math/Dither.hpp`) | the same aim as E28 (error diffusion for 4-bit weights). Ordered dithering is the deterministic, position-only variant and needs no extra state | noted (E28 covers it) |
| Use both cores | Each band is split between the two cores, and the split point adapts to the load. Physics runs on one core while the other renders. The second core turns off in light scenes | the Pi Zero has one core. On the Pi 3 and 400, q3pi's OpenMP split is by rows, so this is already the case | does not transfer to the Zero |
| SIMD on a microcontroller | ESP32-S3 PIE: 128-bit loads (`ee.vld.128.ip`), 16-bit multiplies (`ee.vmul.s16`), multiply-accumulate into wide accumulators (`ee.vmulas.s16.qacc`, `ee.vmulas.s8.accx`), with the load fused into the MAC (`...ld.ip`, `...ldbc.incp`) | a worked, readable example of the int8 MAC pipeline that an ESP32-S3 q8_0 dot product needs: `ee.vmulas.s8.accx` is 16 int8 MACs into a 40-bit accumulator. If the project adds an ESP32-S3 target, its inner loop starts from this pattern (E47c) | planned (needs a board) |

**Do framebuffer techniques help?** Two help. The others are things we already do under another name. Bands with double buffering are a streaming pattern, so they pay off only where data does not fit in fast memory. For us that is a model larger than RAM (the Pi Zero with Qwen3-0.6B or 1.7B) or a microcontroller with weights in flash. Binary angles are a small, exact saving in RoPE. Culling, baking and table-seeded reciprocals are in the stack already.

### cinemaESP32: real-time 3D landscapes on an ESP32-S3

[cinemaESP32](https://github.com/kyoro/cinemaESP32) (kyoro, MIT; README read on 2026-12-29, not yet tested here) renders terrain, water with reflections, forests, buildings, sky and weather at 320 x 240 and 14 to 23 frames per second on an ESP32-S3 (Freenove FNK0104B: 16 MB flash, 8 MB PSRAM, ILI9341). Every frame is computed on the chip; the same code runs in a browser editor (WebAssembly). Its methods, and where they meet this project:

- **Bake everything that can be computed before.** "The baker flies the camera's whole path, drops every triangle, tree and tuft that is never seen." For a model, the offline form is dropping what is never used for a task: vocabulary rows a domain never emits (a fixed, offline version of our LM-head culling and of E45a's grammar cut), or tables computed once (RoPE, our activation tables).
- **The renderer written for this chip.** 40 strips on two cores, vector instructions, hot loops in internal RAM: the same as Pip3D's bands and PIE (E47a, E47c). On the Pi Zero's QPUs the same lesson held: the loop has to fit the instruction cache (E50e: 592 → 459 instructions, 19.1 → 9.85 ms).
- **Half the columns per frame** (temporal interlacing; lossy). The model form is reusing last token's work (E38, delta networks), which the plan predicted gives too little reuse; not tested.

## Neural voice from a small language model

### Soprano: text-to-speech from an 80M Qwen3 model

[Soprano](https://github.com/ekwek1/soprano) by ekwek1 (Apache-2.0; weights at `../model/Soprano-80M`). An 80M-parameter Qwen3 language model produces audio tokens at about 15 tokens per second of speech (0.2 kbps), and a Vocos decoder turns its hidden states into 32 kHz audio. It reports a real-time factor of about 2000x on a GPU, and streams sentence by sentence.

| What it does | How | What this project takes | Status |
| --- | --- | --- | --- |
| Speech from a tiny LM | A very low token rate (15 per second) keeps the LM's work small; a standard Qwen3 architecture | runs on this project's engines as is; real time needs about 1.1 G MACs/s; test the potato stack on audio tokens and estimate real time per machine (E44) | planned |

## CPU inference for LLMs

| Work | What it solves | How | What this project takes | Status |
| --- | --- | --- | --- | --- |
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp), Georgi Gerganov and contributors (MIT) | LLMs on ordinary CPUs | Block quantization formats (Q8_0: 32 int8 weights + an fp16 scale; Q4_0), int8 activations for integer dot products | the Q8_0 and Q4_0 formats and block-32 W8A8 are this project's baseline and storage format | used |
| T-MAC, Wei, Cao, Cao et al. ([arXiv 2407.00088](https://arxiv.org/abs/2407.00088)) | low-bit LLMs on edge CPUs without dequantizing | table lookup replaces multiplication for 1 to 4-bit weights | the codebook dot product (E26): 13.5 cycles per weight on the ATtiny85, 3.6x faster than quarter squares | tested: fastest arithmetic here; needs a 4-bit format |
| LUT-GEMM, Park et al. ([arXiv 2206.09557](https://arxiv.org/abs/2206.09557)) | quantized matrix multiplication without multiplies | lookup tables of partial sums per activation group | the same family as E26 and E27 (distributed arithmetic) | tested (E26); E27 planned |
| TEAL, Liu, Ponnusamy, Cai et al. ([arXiv 2408.14690](https://arxiv.org/abs/2408.14690)) | faster decode by reading fewer weights | training-free activation sparsity: skip weight columns for small activations | E25 | tested: 25 % costs as much as Q8_0 weights (KL 2.5e-3 to 7.6e-3); not in the stack |
| Prompt lookup decoding, Saxena ([repository](https://github.com/apoorvumang/prompt-lookup-decoding)) | draft tokens with no draft model | copy n-grams from the context | E19 | tested: helps little on prose |

### py-videocore and rpi-vcsm: GPGPU on the Pi Zero's VideoCore IV

[py-videocore](https://github.com/nineties/py-videocore) by Koichi Nakamura (nineties) / Idein (MIT) is a QPU assembler written as a Python DSL plus a mailbox driver; [rpi-vcsm](https://github.com/Idein/rpi-vcsm) by Idein gives GPU-shared memory. Idein used the Pi's QPUs to run neural networks on Pi Zero-class boards.

| What it does | How | What this project takes | Status |
| --- | --- | --- | --- |
| General computation on the GPU of a Pi 1/Zero | QPU programs sent through the firmware mailbox, data by VPM DMA and TMU, the KMS driver off | the tools for E50: on this Pi Zero, `sgemm` runs at 8.0 GFLOPS against 0.0285 for numpy on the ARM11 (280x); the QPU float add is not bit-exact, so the plan keeps int8 × int8 on the QPUs and the scaling on the ARM | testing |

### GPU_FFT: direct QPU launch on the Pi 1 / Zero

Andrew Holme's GPU_FFT (in the Raspberry Pi's `hello_fft`) runs FFTs on the VideoCore IV QPUs. Besides the firmware mailbox, it can start programs by writing the V3D user-program registers (`SRQUA`, `SRQPC`) and polling the completed count in `SRQCS`, after turning off the QPU interrupts to the firmware and clearing the caches. E50d uses the same sequence: an empty launch went from 1.3 ms (mailbox) to 91 to 241 us, and a 2048x640 int8 matrix from 2.6 ms to 1.1 ms.

### Demiurge: a 35B mixture-of-experts on a CPU with the weights on the SSD

[Demiurge](https://github.com/Aero-by-AI/demiurge) (Aero-by-AI, MIT) runs Qwen4-35B-A3B (Q8_0 GGUF, about 48 GB) on AVX2 desktops and notebooks: about 24 tok/s on a Ryzen AI Max, 7.5 tok/s on an i5 notebook with 7.6 GB. Desktop hardware, not a potato, but four of its ideas apply here (from its README, 2026-12-29; not yet tested here):

- **Bit-identical to the reference, proved.** "Every product of a row is exact in a double, so the vector sum can be proved equal to the strict order of the reference"; checked as "63,326,236 values, 0 different". The same goal as E50e's integer-built IEEE floats.
- **The whole vocabulary in 2 bits** (`SmallOutput.h`): the best token "without reading the whole output matrix". The README does not say whether the result is guaranteed identical. For q3pi the LM head is 168 MB of 268 on Gemma; a 2-bit candidate pass with exact rescoring would be a bounded form of our cluster culling.
- **Only the experts the router asks for, read once from the SSD.** For mixture-of-experts models only; E24b showed dense streaming from an SD card is 49x slower.
- **Prefix reuse** (`Reading.h`): text already read is kept on disk, compressed, and a new question that starts the same way goes on from it.

### ZynqGPT-885K: a ternary core with a large lookup memory

[ZynqGPT-885K](https://huggingface.co/Rand0m-Unkn0wn/ZynqGPT-885K) (Rand0m-Unkn0wn, MIT; model card read on 2026-12-29, not yet tested here) takes the other route: train a very small model for the hardware instead of shrinking a large one. It has 884,736 ternary weights ({-1, 0, +1}, BitNet b1.58, about 200 KB), d = 128, ffn 448, 4 query heads and 1 KV head, a 384-token context, and a "looped core" (blocks 1 to 3 reused). It also has a 240 MiB int8 table of hashed 2-gram and skip-gram entries, of which it reads **704 bytes per token** (11 heads x 64 B). It was trained from scratch in about 8.5 A100-hours. The card gives no speeds and no FPGA details, although the name points to a Xilinx Zynq.

For this project: a ternary core needs only additions (good for the AVRs and the QPUs) and would fit the ARM11's caches. 704 bytes per token from a table is cheap even from an SD card (E24b's streaming failed because the whole model was read every token). The limit is quality: it is about 300x smaller than Gemma 3 270M. It would be a separate test of capability per byte, not a speedup for the current models.

### TPI-LLM: tensor parallelism across edge devices

Li, Feng, Guizani and Yu, "TPI-LLM: Serving 70B-scale LLMs Efficiently on Low-resource Edge Devices" (2024, [arXiv 2410.00531](https://huggingface.co/papers/2410.00531); abstract and summary read on 2026-12-29, not yet tested here). A 70B model on several CPU-only laptops and phones (4 to 16 GB RAM), exact fp32 output: 3.1 GB per device on 8 devices, 26.1 s per token for Llama 2-70B.

- **Tensor parallelism with a star all-reduce.** On edge networks link latency, not bandwidth, sets the cost, so the workers talk straight to a master: 8 link latencies per all-reduce instead of 56 for a ring.
- **A sliding-window memory scheduler.** A daemon thread loads the next layers' weights from disk while the current ones compute (our E47a readahead).

For this project: split every matrix's rows across **two Pi Zeros**, each streaming half the weights on its own QPUs (exact). Per token the QPU time (~240 ms) roughly halves, against two all-reduces per layer over USB networking (perhaps 1 ms each, 36 to 70 ms per token): perhaps 1.3x to 1.5x. More important, a model too large for one Zero fits on two (Qwen3-0.6B, 639 MB, about 320 MB each). Needs a second board. The sliding window helps only when weights stream from storage, and the SD card is too slow for that (E24b).

### Pocket LLM for Android

[local-llms-on-android](https://github.com/dineshsoudagar/local-llms-on-android) (dineshsoudagar; README read on 2026-12-29): an Android app for offline chat over ONNX Runtime (Qwen2.5, Qwen3 in Q4F16) and LiteRT (Gemma 4, Qwen3, DeepSeek R1 Distill), with GPU / NPU acceleration where available. No speeds published. It picks the document passages that fit the context with BM25, as planned in E31. Nothing for our kernels.

### TinyChatEngine: AWQ, SmoothQuant and SIMD-friendly 4-bit layouts

[TinyChatEngine](https://github.com/mit-han-lab/TinyChatEngine) (MIT Han Lab, MIT; README read on 2026-12-29, not yet tested here): a from-scratch C/C++ engine for x86, ARM (Apple M1/M2, Raspberry Pi 4 with 8 GB) and CUDA, with INT4, INT8 and FP32 weights.

- **AWQ** (activation-aware weight quantization): protects the salient weight channels, found from activation magnitudes, by scaling them before rounding to 4 bits. Our plain 4-bit results had large KL (NF4: 0.158), and AWQ is the known fix. On the GPU build, which is bandwidth-bound, half the bytes should approach 1.5x on the matrices converted.
- **SmoothQuant**: moves activation outliers into the weights by a mathematically equal rescaling. It could lower the KL of our int8 activations; a smaller lever, since activations are already a small part of the error budget.
- **Weight layouts per instruction set** (QM_ARM for 128-bit SIMD, QM_x86 for 256-bit): low and high 4-bit halves interleaved so one AND and one shift unpack a whole register. On the QPU: `and 0x0f0f0f0f`, `shr 4`, then the 8a to 8d byte unpack the int8 kernel already uses.

### Kulisch's exact dot product

Ulrich Kulisch (Karlsruhe, from the 1970s; *Computer Arithmetic and Validity*, 2008) proposed computing dot products exactly: every product added without rounding into a fixed-point "long accumulator" wide enough for the whole exponent range, and one rounding at the end. Later work calls these superaccumulators. E52 uses this idea for q3pi's row sums. Because the Q8_0 scales and q3pi's activation scales have 11-bit significands and the block integers 19 bits, the products are 41-bit integers, and a row's exponents spread so little (at most 14 measured) that an int64 suffices almost always (a 512-bit accumulator covers the rest). The result is correctly rounded, closer to the fp32 model than the per-block float chain, and cheaper on the Pi Zero's GPU (264 instructions instead of 345).

### The Ozaki scheme: exact products in pieces

Katsuhisa Ozaki, Takeshi Ogita, Shin'ichi Oishi and Siegfried Rump ("Error-free transformations of
matrix multiplication by using fast routines of matrix multiplication and its applications",
*Numerical Algorithms*, 2012) split each input by exponent into slices short enough that every
partial product is computed exactly by an ordinary fast routine, then add the pieces. Recent work
uses the same scheme to get fp64-accurate results from int8 tensor cores. E60 does the same thing on
a small scale. The Pi Zero's QPU kernel sums exactly only within a 64-bit window, so a wide input
is cut into exponent ranges that each fit. The QPU sums each range exactly, and the ARM adds the
range sums in 128 bits and rounds once. We came to it from our own E59 proposal; the Ozaki scheme
is the established form of the idea.

### Broadcom: VideoCore IV 3D Architecture Reference Guide

The public reference (VideoCoreIV-AG100-R, 2013) documents the QPU instruction set, the texture units, the VPM and the V3D registers used throughout E50 to E56. Page 21 settles the thread question: two threads per QPU exist "for 3D fragment shader use ... if both the fragment shader programs are marked as threadable", and general-purpose programs submitted through `V3DPRQPC` / `V3DPRQUA` (as py-videocore, GPU_FFT and q3pi do) run single-threaded.

### llama.cpp on the Pi Zero (measured)

llama.cpp (ggml-org; master `6790357d4`, built static for ARMv6 with zig) runs Gemma 3 270M Q8_0 on the Pi Zero W at **0.25 tok/s decode and 0.75 tok/s prompt** (1 thread). On this CPU its Q8_0 dot product is the generic scalar loop (the fast ARM paths need NEON), fp16 scales go through a 256 KB table, and there is no VideoCore IV backend. It already had two things q3pi added late: logits only where needed, and batched prefill. Details and build recipe: [`experiments/e50/llamacpp_baseline.md`](../experiments/e50/llamacpp_baseline.md).

### pi-llm and Gilzone's guide: stock engines on the Pi Zero 2 W

[pi-llm](https://github.com/ravijo/pi-llm) by Ravi Joshi and [Installing-a-LLM-on-Raspberry-Pi-Zero-2-W](https://github.com/Gilzone/Installing-a-LLM-on-Raspberry-Pi-Zero-2-W) by Gilzone run SmolLM2-135M at 4 bits on the Zero 2 W (four Cortex-A53 cores with NEON, about 4x to 8x the Zero W's ARM11 for this work). pi-llm: llama.cpp built on the board, Q4_K_M, 2 GB swap, 9–11 tok/s generation, stock clocks. Gilzone: Ollama, Q4_K_S, swap and `vm.swappiness=80`, 3.2–5.5 tok/s, about 4.5 with an overclock to 1.1 GHz.

| What it does | How | What this project takes | Status |
| --- | --- | --- | --- |
| a usable chat model on a 512 MB Pi | a 135M model at 4 bits (about 90 MB), a stock engine, swap | nothing new: q3pi fits in RAM without swap, 4-bit rounding on Gemma 3 270M is lossy here (FFN at 4 bits: KL 0.47), and overclocking is out. A smaller model is the one real lever they show | noted |

### CMSIS-NN: int8 kernels for Cortex-M without a vector unit

[CMSIS-NN](https://github.com/ARM-software/CMSIS-NN) by Arm (Apache-2.0) runs int8 networks on Cortex-M4/M7 cores, which have only the 32-bit "DSP" SIMD instructions of ARMv6/ARMv7E-M. Its inner loops read four int8 values as one word, widen them with `SXTB16` (bytes 0 and 2, then 1 and 3 with a rotate) and multiply-accumulate two int16 pairs at once with `SMLAD`.

| What it does | How | What this project takes | Status |
| --- | --- | --- | --- |
| int8 dot products with no NEON | `SXTB16` + `SMLAD`, 4 MACs in about 6 instructions | the ARMv6 path of q3pi's `dot32_i8` (Pi Zero, Pi 1), with two accumulators and `PLD` added: 2.0x the plain loop, 1.53x the whole engine, exact (E48) | used |

## Compression of the weights

| Work | What it solves | How | What this project takes | Status |
| --- | --- | --- | --- | --- |
| QLoRA / NF4, Dettmers, Pagnoni, Holtzman, Zettlemoyer ([arXiv 2305.14314](https://arxiv.org/abs/2305.14314)) | good 4-bit weights | 16 levels at normal quantiles, one scale per block | the `nf4` weight format (E22, E23) | tested: best simple 4-bit here, still 0 to 8 points below 8-bit |
| GPTQ, Frantar, Ashkboos, Hoefler, Alistarh ([arXiv 2210.17323](https://arxiv.org/abs/2210.17323)) | accurate post-training quantization | rounding error pushed onto the not-yet-quantized weights, weighted by the activations' second moments | error-diffusion rounding for 4-bit (E28) | planned |
| Deep Compression, Han, Mao, Dally ([arXiv 1510.00149](https://arxiv.org/abs/1510.00149)) | networks small enough for mobile | prune, share weights by k-means clustering, then Huffman-code | codebooks (E26) followed by entropy coding (E30, E36) | E26 tested; E30, E36 planned |
| Product quantization, Jégou, Douze, Schmid (IEEE TPAMI, 2011) | fast search with compressed vectors | split vectors into sub-vectors, quantize each with its own codebook, compare through lookup tables | E26 is its weight-matrix form (E35) | tested (E26): k-means codebooks at 4.5 bits are no better than nf4 |

## Low-bit training and memorisation (the author's own projects)

| Work | Finding | What this project takes | Status |
| --- | --- | --- | --- |
| `../Adaptive-Quantization` (SNR-aware mixed-precision GGUF planner) | measure every tensor at every level; give each tensor the cheapest level that meets a quality floor (P5-weighted SNR) or a size budget; write a llama-quantize tensor-type file | E46: the same planner over kernels and formats, costed in cycles per token per CPU, with quality from measured KL; the per-tensor plan for fitting Qwen3-0.6B on the Pi Zero (E49a) | planned (first pass computed) |
| `../Compiled-Model` (weights compiled into C; rom-math LUT GEMV; MI50 persistent kernel) | Compiling weights into code was not the win: on the i7, literal-weight code was 1.8x *slower* than a loop, and the speedup came from **blocked GEMV** (8 output rows per pass, each input load reused by 8 accumulators: 1.9x fp32, 7.8x int8 over the plain loop). The rom-math lookup GEMV lost 2.6x to 43x on the i7 and 2.6x to 102x on the MI50 ("direction dies"). Its GPU runner builds the RoPE table once per token | blocked GEMV cut to ARMv6's registers: two rows per pass in q3pi's decode loop (E48); RoPE hoisting (E48, frequencies only; sin/cos per token is the next step); compiled weights and lookup GEMV agree with E24c and E26/E46: they win only without a multiplier | used (blocked GEMV, RoPE); compiled weights and LUT set aside |
| `../Codebook-Quantization` (adaptive codebooks, Huffman-coded indices, weights decoded per matmul) | Lossless recompression of already-quantized weights gains little: Q8_0 codes have 7.63 bits of entropy, about 4 % saved by Huffman (`GGUF_LOSSLESS.md`; 1.8 % over a whole Q4 model) | predicts that E30 (lossless Q8 coding, 10 % to 20 %) fails; its lossy codebooks are a candidate for fitting Qwen3-0.6B on the Pi Zero (E49a) | planned |
| `../mixtape` plato experiments (`sources/plato-2026/BITS-MEMORISED-VS-GENERALISED.md`, `docs/plato-algorithms.md`) | What a weight is for sets its bits: memorising parts saturate at about 2 to 3.6 bits per weight and are better built from more, lower-precision weights (1-bit −6.29 dB against 6-bit −5.72 at equal file); rule-like parts are not. The best precision per unit can be predicted before training (AUC 0.94). Rounding a trained float model loses 1.1 to 1.7 dB against low-bit training | E43: per-part bits; the E22 data already shows FFN weights tolerating 4 bits 2.6x better per weight than attention | E43 planned; first evidence in E22 |
| `../morsel`, `../bitshift` (cited in the mixtape note) | 1-bit weights fail for a language skill at every size; 4 bits (16 levels) comes within 0.18 bits per character of float; 1-bit activations cause most of the loss | supports keeping attention and activations at 8 bits | noted |

## Older hardware: arithmetic without a multiplier

| Work | What it solves | What this project took | Status |
| --- | --- | --- | --- |
| Quarter-square multiplication tables (Ludolff 1690, Voisin 1817, Leslie 1820; used again on 8-bit computers) | multiply with two table reads | exact int8 multiply on the ATtiny85, 2.8x the software routine (E11) | tested |
| CORDIC (Volder 1959; Walther 1971) and pseudo-multiplication (Meggitt 1962; the HP-35 calculator, 1972) | functions with shifts and adds only | E24a | tested: accurate, but exp is under 1 % of a token's cycles |
| Compiled sprites (1980s PC and Amiga games) | fast blits by turning each image into code | compiled weights (E24c): 28.5 cycles/MAC on the ATtiny85 | tested: fast, but 55 bytes of code per weight |

## What the list shows so far

- **The systems that work on microcontrollers narrow the task first** (a closed command set, a gate before the expensive model, push-to-talk), and only then shrink the model. Every LLM technique tested here shrinks the model; none yet narrows the task. E45 tests that side.
- **A renderer with no GPU has the same constraint as a potato LLM**: too little fast memory for the job. Pip3D answers it by streaming (bands, double-buffered DMA) and by not computing (culling, baking). The streaming half is new to this project and matters only when the model is larger than RAM (E47a).
- **The arithmetic tricks that win are lookups**, from 1690 quarter squares to T-MAC; this project's measurements agree (E11, E26).
- **Low precision works best where it was trained in**, not rounded afterwards (mixtape, QLoRA's own fine-tuning setup); this project's 4-bit results by rounding are the evidence for the other side.
