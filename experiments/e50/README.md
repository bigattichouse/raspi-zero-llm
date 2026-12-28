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

### QPU read bandwidth (`qpu_bw.py`, `qpu_bw_poll.py`)

Each QPU streams its slice of a 16 MB buffer through its texture unit (64 bytes per request, 4 in flight) and sums the words; the host checks every QPU's sum against numpy.

| QPUs | Time until all sums are correct (16 MB) | Bandwidth |
| --- | --- | --- |
| 1 | 31.0 ms | 0.50 GB/s |
| 6 | about 16 ms | about 0.98 GB/s |
| 12 | 12.6 to 17 ms | **about 1.0 to 1.2 GB/s** (saturated) |

Two traps, both found because the sums are checked:

- **`execute` can return before the QPUs finish.** The first run of a program returns when it is done; repeated runs returned after about 2 ms with the sums still wrong (apparently leftover completion interrupts). Timing `execute` alone gave 6 to 8 GB/s, above the LPDDR2's peak, so those figures were discarded. The table times from the start until every sum is correct (polling the output; the poll adds 1 to 3 ms, so the bandwidth is slightly pessimistic).
- **Set `tmu_noswap`** (as `sgemm.py` does). Without it, repeated runs read through the wrong texture unit and the sums were wrong.

## What it means

- **The GPU works on this OS** with the KMS driver off. It roughly matches Idein's published figure for the chip.
- **Exactness**: QPU floats round differently from the CPU, so for identical tokens the QPUs must do only integer work: int8 × int8 with the 24-bit integer multiply (`mul24`), int32 sums (exact). The per-block fp16 × fp32 scaling stays on the ARM, in the current order.
- **sgemm reuses each value many times; a token's matrix-vector product reads each weight once**, so the QPUs' streaming bandwidth sets the speed. Measured: about 1.0 to 1.2 GB/s (estimate before measuring: 1 to 2 GB/s). Gemma's 268 M weights are 285 MB in Q8_0, so **the ceiling is about 0.25 to 0.3 s per token with the full LM head, against 1.54 s on the ARM: up to about 5x to 6x**, if the QPU arithmetic keeps up and the ARM applies the 8.4 M block scales (about 0.1 to 0.2 s) while the QPUs stream.
- **Memory is the next obstacle.** The QPUs need the weights in physically contiguous memory; the CMA pool is 64 MB and the model is 290 MB. Options: a larger CMA pool (`cma=` on the kernel command line) with the weights copied in at start-up, leaving about 150 MB for Linux.

## Plan

1. QPU read bandwidth: **done**, about 1.0 to 1.2 GB/s; worth going on.
2. int8 GEMV kernel on the QPUs: weights stored as uint8 (w + 128) so the QPU's 8-bit unpack can read them, corrected exactly by 128 × sum(x); per-block int32 dot products written back; the ARM applies the scales. Check bit for bit against `dot32_i8`.
3. In q3pi: weights in GPU-visible memory (the model is larger than `gpu_mem`; the QPU can read any SDRAM bus address, so the question is pinning or copying the weights to physically contiguous memory), the ARM and QPUs working in parallel.

## Resume here (state on 2026-12-28)

**Done:** E50a (QPU compute works), E50b (bandwidth 1.0 to 1.2 GB/s). **Next:** E50c, the int8 matrix-vector kernel.

The Pi (Zero W, `pi@192.168.7.2` over the USB gadget; the host's `q3pi-usb` NetworkManager profile is in shared mode):

- **Left in GPU mode**: `vc4-kms-v3d` commented out, `gpu_mem=64`; normal configuration in `/boot/firmware/config.txt.pre-qpu`. Linux has about 298 MB in this mode.
- Python venv `~/qv` (system NumPy 2.2.4) with py-videocore (`~/py-videocore`, from source) and rpi-vcsm (`~/rpi-vcsm`, from source). Patched in the venv: `~/qv/lib/python3.13/site-packages/videocore/driver.py` line 207 (`np.asarray`). QPU programs run as root: `sudo ~/qv/bin/python script.py`.
- Scripts in `~/q3`: `qpu_bw.py` (kernel; its own timing is not reliable for repeated runs, see above) and `probe3.py` = `qpu_bw_poll.py` here (times until every sum is correct). `~/q3` also holds the ARM engine builds (`q3pi` = current main with the Gemma cull default) and the earlier run logs.
- CMA pool: 64 MB total, about 30 MB free after boot.

**For E50c**, in order:

1. A QPU kernel for one weight matrix: each QPU takes a block of rows; per 32-weight block, unpack 4 uint8 per word (regfile A unpack modes 8a to 8d), `mul24` by the activations (int8, also offset or sign-handled), accumulate int32, write one int32 per block. Correct the offset exactly: sum((w + 128) x) = sum(w x) + 128 sum(x).
2. Check every block integer against `dot32_i8` on the ARM, bit for bit, on random data and on one real Gemma matrix.
3. Time it with the polling method; compare with 1.0 to 1.2 GB/s.
4. Only then: the memory layout for the whole model (larger CMA via `cma=` in `cmdline.txt`, weights copied in at start-up) and the integration in q3pi (ARM applies the scales while the QPUs stream the next matrix).

Open questions: whether the cut-down firmware (`gpu_mem=16`, `start_cd.elf`) can still run QPU programs (it would give Linux the most RAM); why repeated `execute` calls return early (leftover interrupts?), which matters once the kernel runs per matrix, 100+ times per token.
