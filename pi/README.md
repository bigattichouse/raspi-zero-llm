# q3pi: the potato engine

The step-by-step guide is the [README](../README.md) and [steps/](../steps/); this page is the engine's reference notes.

A small portable C99 engine (decode, greedy) built from the measured results of this project: Q8_0 weights memory-mapped, block-32 int8 activations with int32 dot products, the portable "free" math levels (table-seed rsqrt/rcp, register-table exp, unbiased interpolation GELU/SiLU, Taylor sin/cos), and optional LM-head culling with the vocabulary stored in cluster order.

## Files

- `q3pi.c`: the engine (no intrinsics, no BLAS; OpenMP optional).
- `../tools/make_q3pi.py MODEL_DIR CLUSTERS OUT`: writes the deployment file. Gemma 3 270M: 289.7 MB.

## Build and run

```sh
# on the Pi (Raspberry Pi OS 64-bit): sudo apt install build-essential
gcc -O3 -mcpu=native -fopenmp -o q3pi q3pi.c -lm
# Pi Zero / Pi 1 (ARMv6): gcc -O3 -mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard -o q3pi q3pi.c -lm
./q3pi gemma-3-270m-q8.q3pi --prompts prompts.ids --n 64               # exact (the default: full LM head)
./q3pi gemma-3-270m-q8.q3pi --prompts prompts.ids --n 64 --cull 0.6    # lossy: best 60 % of the vocabulary, 1 of 40 answers change
./q3pi gemma-3-270m-q8.q3pi --prompts prompts.ids --n 64 --cull 0.3    # lossy: best 30 %, 7 of 40 answers change
```

Decode the output ids with `tools/decode.py` on a machine with the tokenizer.

## Fit a model on the Pi Zero (`tools/fit_pi.py`)

```sh
.venv/bin/python tools/fit_pi.py plan    ../model/NAME                       # supported? fits? rough speed
.venv/bin/python tools/fit_pi.py convert ../model/NAME pi/name-q8.q3pi --clusters 1024   # clusters: for --cull
.venv/bin/python tools/fit_pi.py check   ../model/NAME pi/name-q8.q3pi data/eval.ids     # KL, top-1 vs HF fp32
.venv/bin/python tools/fit_pi.py deploy  pi/name-q8.q3pi data/prompts.ids --gpu         # copy, build, run, compare
```

- `plan` checks the architecture (Gemma 3, Qwen3, llama-shaped; no mixture of experts, no linear or hybrid
  attention), estimates the file size (within 0.1 % on Gemma 3 270M and Qwen3-0.6B) and the KV cache,
  and compares them with the target: GPU mode puts the weights in the 320 MB CMA pool and the KV cache in
  the ARM's memory. The speed estimate is a line through two measured models (stock Gemma, and morsel G2: a 107 MB file, logged in `../morsel/pi_zero`).
- `check` and `deploy` build the x86 engine with `-ffp-contract=off`: then the x86 build computes what the
  Pi computes, and `deploy` can require identical tokens.

## Raspberry Pi Zero (v1.1) SD card

The test board is a Zero W (revision 9000c1), but it runs as a USB Ethernet gadget, with no Wi-Fi setup needed: one cable from its inner USB port (data) to the host. The image is Raspberry Pi OS Lite 32-bit (Trixie, 2026-12-25, armhf). On its boot partition:

- `config.txt`: `dtoverlay=dwc2` and `gpu_mem=16` (the most RAM for the CPU).
- `cmdline.txt`: `modules-load=dwc2,g_ether` with fixed MACs (`g_ether.host_addr=02:00:00:00:00:01`, `dev_addr=02:00:00:00:00:02`), so the host interface name stays the same from boot to boot.
- `user-data` (cloud-init): hostname `q3pi`, user `pi` with an SSH key, password login over SSH off.
- `network-config`: `usb0` with DHCP, a static 192.168.7.2/24, and link-local addresses.

Write it with `sudo pi/flash_sd.sh IMAGE.img /dev/sdX`. The script writes only to an unmounted USB disk, asks for the device name, and reads back what it wrote. On the host, give the gadget interface 192.168.7.1/24, or share a connection with it in NetworkManager. Then run `ssh pi@192.168.7.2` (or `pi@q3pi.local`).

## GPU mode (E50)

For the QPU experiments the Pi runs without the KMS display driver and with `gpu_mem=64` (backup of the normal configuration: `/boot/firmware/config.txt.pre-qpu`). In GPU mode Linux has about 298 MB instead of 380, which can slow CPU-only runs of Gemma. To go back: `sudo cp /boot/firmware/config.txt.pre-qpu /boot/firmware/config.txt && sudo reboot`. See [experiments/e50](../experiments/e50/README.md).

## Measured

| Machine | Threads | Decode | Notes |
| --- | --- | --- | --- |
| i7-10700 (x86, AVX2 auto-vectorized), Gemma 3 270M (290 MB) | 1 | 35.2 tok/s | full LM head |
| i7-10700, Qwen3-0.6B (639 MB) | 1 | 15.2 tok/s | full LM head |
| i7-10700, Qwen3-1.7B (1,838 MB) | 1 | 5.7 tok/s | full LM head |
| Raspberry Pi Zero W (ARMv6 1 GHz, 1 core, 512 MB, revision 9000c1), Gemma 3 270M, `q3pi-armv6` (zig static, plain C dot) | 1 | **0.25 tok/s** (4,008 ms/token; prompt 0.3 tok/s) | measured 2026-12-28, 5 prompts × 32 tokens, 43–45 °C, not throttled. Prediction 0.5–2 tok/s **failed** (2x to 8x too optimistic): about 15 cycles per weight. Tokens: 3 of 5 prompts identical to the x86 build, the others diverge at tokens 5 and 17 (float rounding) |
| Raspberry Pi Zero W, Gemma 3 270M, `q3pi.c` with the ARMv6 SMLAD dot, PLD, table-free fp16 scales and two rows per pass (gcc 14 native, E48) | 1 | **0.65 tok/s** (1,537 ms/token) | 2.61x the plain build, tokens identical: SMLAD dot + PLD (0.38), table-free fp16 scales (0.49), two rows per pass (0.65). With `--cull 0.6` (opt-in, lossy; the default is exact since E60): **0.81 tok/s**, no answer changed in 45 prompts, 1 of 40 changed in E58; `--cull 0.3`: 1.03 tok/s, 3 of 5 identical ([E48](../experiments/e48/README.md)) |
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
