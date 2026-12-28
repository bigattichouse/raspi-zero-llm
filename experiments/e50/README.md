# E50: the Pi Zero's GPU (VideoCore IV QPUs) for the matrix kernel

Branch `e50-qpu`. Question: can the 12 QPUs of the Pi Zero's VideoCore IV do q3pi's int8 matrix-vector product faster than the ARM11 (97.5 % of a token, E48), with bit-identical output?

## Setup (2026-12-28)

Raspberry Pi Zero W, Raspberry Pi OS Lite 32-bit (Trixie), kernel 6.18.65+rpt-rpi-v6.

- `config.txt` (backup in `/boot/firmware/config.txt.pre-qpu`): `dtoverlay=vc4-kms-v3d` commented out (the KMS driver owns the V3D block and has no compute interface; GPU compute on the Pi 1/Zero goes through the firmware mailbox instead) and `gpu_mem=64` (was 16, which loads the cut-down firmware `start_cd.elf` with no room for GPU buffers). After reboot: `gpu=64M`, full firmware (`start`), no `vc4` module, 298 MB available to Linux (was 380).
- [py-videocore](https://github.com/nineties/py-videocore) (Koichi Nakamura / Idein; QPU assembler as a Python DSL, mailbox driver) and [rpi-vcsm](https://github.com/Idein/rpi-vcsm) (Idein; GPU-shared memory through `/dev/vcsm-cma`), installed from source in a venv. One fix for NumPy 2: `videocore/driver.py` line 207, `np.array(*args, copy = False, **kwargs)` → `np.asarray(*args, **kwargs)`.

## Results

| Test | Result |
| --- | --- |
| `examples/hello_world.py` (16-wide float add on one QPU, DMA in and out) | **runs**. The QPU float add is not bit-exact: 6 of 16 results differ from the CPU by up to 1.2e-7 (about 1 ulp) |
| `examples/sgemm.py` (96 × 363 by 363 × 3,072, fp32, 12 QPUs) | **GPU 7.996 GFLOPS (0.0269 s); numpy on the ARM11 0.0285 GFLOPS (7.54 s): 280x** |

## What it means

- **The GPU works on this OS** with the KMS driver off. It roughly matches Idein's published figure for the chip.
- **Exactness**: QPU floats round differently from the CPU, so for identical tokens the QPUs must do only integer work: int8 × int8 with the 24-bit integer multiply (`mul24`), int32 sums (exact). The per-block fp16 × fp32 scaling stays on the ARM, in the current order.
- **sgemm reuses each value many times; a token's matrix-vector product reads each weight once.** The speed will be set by how fast the QPUs stream SDRAM, not by GFLOPS. Next tiny test: a QPU kernel that only reads a large buffer (TMU and VPM DMA), to measure that ceiling. Ceiling estimate before measuring: 1 to 2 GB/s, so 268 M one-byte weights in 0.15 to 0.3 s per token, against 1.54 s on the ARM.

## Plan

1. QPU read bandwidth (tiny test; decides whether to go on).
2. int8 GEMV kernel on the QPUs: weights stored as uint8 (w + 128) so the QPU's 8-bit unpack can read them, corrected exactly by 128 × sum(x); per-block int32 dot products written back; the ARM applies the scales. Check bit for bit against `dot32_i8`.
3. In q3pi: weights in GPU-visible memory (the model is larger than `gpu_mem`; the QPU can read any SDRAM bus address, so the question is pinning or copying the weights to physically contiguous memory), the ARM and QPUs working in parallel.
