# 5. The GPU build (Pi Zero, Pi 1)

The VideoCore IV has 12 QPUs (16-lane SIMD processors at 250 MHz) that a headless board never uses. The
GPU build gives them every matrix-vector product; the ARM does norms, attention and sampling.

## Boot setup

Back up `/boot/firmware/config.txt` and `cmdline.txt`, then:

| File | Change | Why |
|---|---|---|
| `config.txt` | `#dtoverlay=vc4-kms-v3d` | the KMS display driver owns the GPU; q3pi drives it directly |
| `config.txt` | `disable_fw_kms_setup=1`, `gpu_mem=64` | firmware memory stays small |
| `cmdline.txt` | ` cma=320M` at the end | a 320 MB Linux pool the GPU can read; q3pi allocates the model there (`/dev/vcsm-cma`) |

Reboot. Linux then has ~298 MB instead of ~380. **Do not set `gpu_mem` to 368** (tried for the whole model:
the Pi did not boot; fix with the SD card in a PC, `pi/restore_gpu64.sh`). To undo, copy the backups back
and reboot.

## Build and run

```sh
gcc -O3 -mcpu=native -DQ3_QPU -o q3pi_gpu q3pi.c -lm    # needs q3qpu.h and q3qpu_code.h beside q3pi.c
sudo ./q3pi_gpu gemma.q3pi --prompts my_prompts.ids --n 64 --out answers.ids
```

Root is needed for `/dev/mem` (the GPU registers). Loading takes ~30 s (the model is copied into GPU
memory; the SD card reads ~11.5 MB/s). Then 4.47 tokens/s decode, ~11 tokens/s prompts, the same tokens as
the CPU build. The last line also reports QPU time and rows redone on the ARM (normally 0).

## How it works

- **Launch:** q3pi writes the GPU's V3D registers directly (Andrew Holme's GPU_FFT method): ~0.1–0.24 ms
  per launch against 1.3 ms through the firmware.
- **Layout:** at load each matrix is re-laid out for the texture unit: 16 rows interleaved, one per SIMD
  lane, weights stored as w + 128 (the unpack is unsigned; corrected by 128·Σx per block).
- **Exact arithmetic:** the GPU's float multiply and add round differently from the ARM's, so the kernel
  uses none. Block sums use the 24-bit integer multiply (exact by modular arithmetic); each row is summed
  exactly in 64-bit integers with the carry flag and rounded once to fp32 with integer operations. Rows that
  hit a denormal, infinity or NaN are flagged and recomputed on the ARM.
- **Wide inputs:** if an input's scales spread past the 64-bit window (Qwen3, MiniCPM), its blocks are
  split into exponent ranges, each summed exactly on the GPU, and joined on the ARM in 128 bits.
- **Fewer launches:** q+k+v and gate+up run as one launch each; the LM head's argmax runs on the GPU
  (192 candidates read back, not 2 MB); prompt tokens go two per pass.
- **Instruction cache:** the kernel loop fits the ~512-instruction cache (scheduled for both ALU pipes).

The kernel source is Python (`experiments/e50/qpu_fused.py`, `qpu_softfloat.py`), assembled with
py-videocore into `pi/q3qpu_code.h` by `experiments/e50/make_qpu_header.py`. Full history:
[docs/gpu_next_steps.md](../docs/gpu_next_steps.md), [experiments/e50](../experiments/e50/README.md),
[experiments/e60](../experiments/e60/README.md).

## Safety

A bad kernel can hang the GPU; then the Pi needs unplugging (no damage seen). q3pi exits after 2 s with
"QPU timeout" if the GPU does not finish. Temperatures seen: 36–53 °C, never throttled.
