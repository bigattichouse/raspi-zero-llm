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

### int8 matrix-vector kernel (E50c, `qpu_gemv.py`, `qpu_gemv_real.py`)

One row per SIMD lane, 16 rows per group, groups spread over the 12 QPUs. The weights are stored once as uint8 (w + 128) and interleaved so that one 64-byte texture request brings 4 weights of each of the 16 rows. Each weight byte comes from the regfile-A unpack (8a to 8d, zero-extended); x arrives as a uniform (the same value in all lanes). `imul24` uses only the low 24 bits, so a negative x acts as x + 2^24. But |sum(x w')| < 32 x 128 x 255 < 2^23, so the block sum's low 24 bits, sign-extended, are exactly sum(x w'); then sum(w x) = sum(x w') - 128 sum(x), with 128 sum(x) as one more uniform per block. No floats, so the result can be exact. The output is one int32 per row and block (what `dot32_i8` gives); the ARM applies the scales.

| Test | Result |
| --- | --- |
| Random int8, 16x128 to 16384x640, including all -128 / all 127 weight rows and all -128 activations | **every block integer exact** |
| Real Gemma 3 270M matrices (layer 0 gate 2048x640, layer 0 and 17 down 640x2048, layer 5 q 1024x640), activations quantized per 32-block as q3pi does | **exact**, 143,360 blocks x 3 activation sets |
| Speed, 16384x640 (10.5 MB), timed until every QPU has written its done row | **9.3 ms, 1.1 GB/s**: the streaming ceiling of E50b. Removing the uniform stream (x = 3, wrong sums) does not change it: memory bound |
| Speed, Gemma-sized matrices | 2048x640: 2.6 ms; 1024x640: 2.4 ms; 640x2048: 3.0 to 3.6 ms. The ARM: about 7 ms for 2048x640 (1.54 s per 285 MB token) |
| Fixed cost per launch | **1.3 ms** through the firmware mailbox (empty program, 1 or 12 QPUs). The Python host work (x stream, copy, sentinel fill) was another 1.3 ms; it would be microseconds in C |
| Reading the block integers back | 2.5 ms for 2048x640 from Python (uncached memory). For a whole token the block integers are 34 MB (4 bytes per 32 weights) |

Four traps, all found because every output is checked:

- **The driver splits the uniform array into `n_threads` equal parts** (`uniforms.addresses().reshape(n_threads, -1)`). With a 12-row array and 2 threads, thread 1 got row 6 (zeros) and read address 0. The array must have exactly one row per thread.
- **`setup_dma_store_stride` from several QPUs at once, outside the mutex, hangs the GPU** (one QPU is fine). The VPM DMA setup is shared: write it only inside the mutex. With a variable stride it also uses `r0` as scratch.
- **Timing by polling the whole output was 5x pessimistic** (0.22 GB/s): every poll read 1.3 MB of uncached memory and competed with the QPUs for the bus. Each QPU now writes a 64-byte done row with the run number at the end, and the host polls only that.
- A hung QPU program leaves the firmware mailbox dead (the clock driver times out in `dmesg`): only a reboot recovers.

### Launch and the ARM's share (E50d, `qpu_direct.py`, `scales.c`)

**Direct launch** (GPU_FFT's method, Andrew Holme): QPU interrupts to the firmware off, L2 and slice caches cleared, request counters reset, then each thread's `SRQUA` and `SRQPC` written; done when the completed count in `SRQCS` equals the thread count. The V3D registers read `0xdeadbeef` until the Driver has powered the block (`enable_qpu`); then IDENT0 is `0x02443356`.

| Test | Mailbox | Direct |
| --- | --- | --- |
| Empty program, 1 / 12 QPUs | 1.3 ms | **91 us / 241 us** (from Python; part of it is numpy register writes) |
| 2048x640 (gate, up) | 2.6 ms | **1.11 ms**, exact (ARM alone: about 7 ms) |
| 640x2048 (down) | 3.0 to 3.6 ms | **1.23 ms**, exact |
| 1024x640 (q) | 2.4 ms | 0.70 ms, exact |
| 256x640 (k, v) | | 0.33 ms, exact |
| 16384x640 | 9.3 ms | 7.1 ms, **1.48 GB/s** |

Per token, the QPU side is now about 0.1 s for the 18 layers plus about 0.12 s for the full LM head.

**The ARM's share is larger than estimated.** Applying the scales, `acc += h2f(scale) * xd[b] * (float)s` per block in q3pi's order, on the Pi Zero (`scales.c`, 2048x640, outputs compared bit for bit):

| Version | ns per block | Per token (8.4 M blocks) |
| --- | --- | --- |
| As q3pi writes it, integers in cached memory | 69 | 0.58 s |
| fp32 scales in the kernel's interleaved order | 64 | 0.54 s |
| + four rows per pass, sums in registers (same additions, same order) | **43** | **0.36 s** |
| The same, integers read from the uncached GPU buffer | 57 | 0.48 s |

The estimate before measuring was 0.1 to 0.2 s. gcc kept the 16 sums in memory, and the in-order ARM11 waits on the VFP's latency (about 8 cycles) at each step.

**VFP short vectors** (`run4` in `scales.c`): `FPSCR.LEN = 8`, so one `vmul` (by the scalar x) and one `vmla` handle eight rows. The integers are converted with eight scalar `vcvt`s (conversions are never vector operations). LEN is set back to 1 before returning. **Outputs identical.**

| Version | Cached | Uncached GPU buffer |
| --- | --- | --- |
| Four rows in registers (above) | 43 ns, 0.36 s/token | 57 ns, 0.48 s |
| VFP vectors, LEN = 8 | **31 ns, 0.26 s/token** | 42 ns, 0.36 s |
| + `pld` 128 to 512 bytes ahead | 34 to 37 ns (not better) | **35 ns, 0.30 s** |

**The floor is the ARM's memory read.** `rdbw.c`: 232 MB/s with `ldm`, **375 MB/s** with `pld`, whatever the distance. The scale step reads 8 bytes per block (int32 + fp32 scale), 67 MB per token: at least 0.18 s. The ARM alone reads 34 bytes per block, so the GPU path already reads about 4x fewer bytes on the ARM side. Going lower means reading fewer bytes, not faster VFP code.

**QPU floats are not correctly rounded** (`fmul_test.py`, 1,024 values per range): `fmul` differs from IEEE in about half the cases, and `fadd` in 35 to 48 %, always by 1 ulp (truncation, apparently). `itof` of block integers (|n| < 2^22) is exact. So moving the scale work to the QPUs exactly means IEEE round-to-nearest-even multiply and add emulated with integer operations (`mul24` on 12-bit mantissa halves, `clz`, shifts). About 80 operations per block per lane: 8.4 M blocks / (16 lanes x 12 QPUs) x 80 is about 3.5 M cycles, **about 14 ms per token at 250 MHz**. The ARM would read one float per row instead of 67 MB. Any denormal, infinity or NaN would set a flag, and the ARM would redo that row.

**Per token now (estimate):** QPU about 0.22 s; ARM scale work 0.30 s with VFP vectors (from the uncached buffer), partly overlapped: about 0.35 to 0.5 s (2 to 2.8 tok/s), against 1.54 s (0.65 tok/s) on the ARM alone. With the scale work on the QPUs (soft float): about 0.25 s (about 4 tok/s), still exact.

### The whole matrix-vector product on the QPUs, bit-identical (E50e, `softfloat.py`, `qpu_softfloat.py`, `qpu_fused.py`)

Since the QPU's fmul and fadd are not IEEE, the scale step is done with **IEEE fp32 multiply and add built from integer operations** (round to nearest even): the 48-bit mantissa product from four `mul24`s on 12-bit halves, `clz` to normalize the sum, guard and sticky bits. Domain: zeros and normal numbers. A denormal, infinity or NaN, in or out, sets a per-row flag, and the ARM redoes that row. In the fused kernel the inputs are checked on the ARM instead (scales once at load, `xd` once per call), and every intermediate result is range-checked on the QPU.

| Test | Result |
| --- | --- |
| `softfloat.py` (numpy, QPU operations only) against numpy float32: random bits over all exponents, wide range, cancellation, near-ties, the scale step's range, zeros / signed zeros / edges | **exact**, 12 M cases per operation; every out-of-domain case flagged (extra flags only for products that underflow) |
| `qpu_softfloat.py` on one QPU against `softfloat.py` | **exact**, results and flags, about 1 M pairs |
| `qpu_fused.py`: y[r] = sum over b of (scale x xd) x (float)int, on random matrices and on real Gemma matrices (layer 0 gate and down, layer 17 down, layer 5 q, layer 9 k) with their real scales | **bit-identical** to IEEE fp32 in q3pi's order, 10 inputs each; no row flagged |

Speed (12 QPUs, direct launch):

| Matrix | Integer kernel only (E50d) | **Fused, exact floats** | ARM alone |
| --- | --- | --- | --- |
| 2048x640 (gate, up) | 1.11 ms + ARM scale step | **1.46 ms** | about 7 ms |
| 640x2048 (down) | 1.23 ms + ARM | **1.63 to 1.69 ms** | |
| 1024x640 (q) | 0.70 ms + ARM | **0.85 ms** | |
| 256x640 (k, v) | 0.33 ms + ARM | **0.41 ms** | |
| 16384x640 | 7.1 ms | **9.85 ms** (1.07 GB/s) | |

**The instruction cache sets the cost of the float steps.** Timing variants with 0 to 3 of the float steps (`fused_time.py`, 16384x640): a 292-instruction loop costs about the same as the integer kernel alone (hidden under memory), 434 instructions add 3 ms, and 592 add 11 ms. The cache appears to hold about 512 instructions. Constants in registers (in both register files, the wrapper picks the copy that does not clash), short-lived temporaries in accumulators, and no input checks brought the kernel from 592 to 459 instructions and the large matrix from 19.1 to 9.85 ms. Before that, 2 ms per call was host overhead: py-videocore's `addresses()` inside the timed section.

**Per token (estimate, exact):** layers about 7.2 ms each (0.13 s for 18), full LM head about 0.16 s, the ARM's other work about 0.04 s: **about 0.33 s, about 3 tok/s**, against 1.54 s (0.65 tok/s). The ARM reads one float per row, not 67 MB.

### In q3pi (E50f, `pi/q3qpu.h`, `pi/q3qpu_code.h`, `make_qpu_header.py`)

`q3pi.c` built with `-DQ3_QPU` (ARMv6 flags as before) includes `q3qpu.h`, a C host with no Python:

- GPU memory through the firmware mailbox (`/dev/vcio`: `mem_alloc` with the uncached alias 0xC, `mem_lock`, mapped through `/dev/mem`), freed on every exit path. The firmware does not free it when the process ends.
- Each matrix copied once at load: weights interleaved for the kernel (w ^ 0x80 = w + 128), scales converted with q3pi's own `h2f` to fp32. A matrix that does not fit, or has a non-finite scale, stays on the ARM.
- Launch through the V3D registers; `matmul_n` (one position) and `matvec` call the QPUs first. Rows flagged by the kernel are recomputed with `matvec_rows`. A non-normal `xd` sends the whole call to the ARM.
- The kernel comes from `qpu_fused.py`, assembled on the PC into `q3qpu_code.h` (`make_qpu_header.py`).
- Trap: `<sys/ioctl.h>` defines `CSTART` (the terminal's ^Q), which is also a q3pi variable: `#undef` after the include.

| Test (Pi Zero W, Gemma 3 270M, `--cull 0`, 2 prompts x 16 tokens) | Result |
| --- | --- |
| `gpu_mem=64`: 49 of 127 matrices in GPU memory (42.4 MB), LM head on the ARM | **tokens identical** to the ARM build; 3,528 QPU calls, 0 rows redone on the ARM |
| Speed | 0.76 tok/s against 0.67 for the ARM build in the same run (1,496 ms/token) |
| `gpu_mem=368`, for the whole model (302 MB) | **the Pi did not boot** (no USB gadget after 9 minutes); restored from `config.txt.gpu64` with the SD card in the PC (`pi/restore_gpu64.sh`). Do not raise `gpu_mem` that far |

The whole model needs about 302 MB of GPU memory (268 MB of weights, 34 MB of fp32 scales).

**Through CMA instead of `gpu_mem`.** `cma=320M` on the kernel command line (`cmdline.txt`, backup `cmdline.txt.pre-cma`; `gpu_mem` stays 64). Linux keeps the pool for movable pages until something allocates it. `q3qpu.h` allocates through `/dev/vcsm-cma` (one ioctl, `'J'` 0x5a, as Idein's rpi-vcsm does: a dma-buf fd and the bus address). The kernel frees it when the process ends, even on a crash. The mailbox is the fallback. A single 200 MB buffer for the LM head did not allocate, so large matrices are uploaded in parts of 16,384 rows (about 12 MB), and rows that do not fit are computed on the ARM in the same call.

| Test (Pi Zero W, Gemma 3 270M, `--cull 0 --ctx 256`, 2 prompts x 16 tokens) | Result |
| --- | --- |
| All 126 layer matrices + 245,760 of 262,144 LM-head rows in CMA (279.6 MB) | **tokens identical** to the ARM build; 9,144 QPU calls, 0 rows redone |
| Speed | **2.50 tok/s (401 ms/token)** against 0.67 tok/s (1,497 ms) for the ARM build: **3.7x, exact**. Per token: QPUs about 254 ms, read-back 25 ms (2 MB of uncached outputs and flags for the head), the last head part on the ARM about 60 ms |
| Load | 27 s (copying 280 MB into uncached memory) |
| Default setting (no `--cull`; Gemma's default 0.6 ran the culled head on the ARM from the file) | **thrashed** (SD reads 10 MB/s, swap; 1 of 5 prompts in 25 min). Fixed (E50g): with the whole head on the QPUs the default is the full exact head: 2.75 tok/s, tokens identical |
| **All 5 prompts x 32 tokens** (`data/prompts.ids`): all 126 layer matrices and **all 262,144 LM-head rows** in CMA (291 MB; this run the whole head fit) | **tokens identical**, 139 of 139; 31,496 QPU calls, 0 rows redone. **2.74 tok/s (365 ms/token) against 0.63 tok/s (1,587 ms) for the ARM build: 4.35x, exact.** 53 °C, not throttled |

## What it means

- **The GPU works on this OS** with the KMS driver off. It roughly matches Idein's published figure for the chip.
- **Exactness**: QPU floats round differently from the CPU, so for identical tokens the QPUs must do only integer work: int8 × int8 with the 24-bit integer multiply (`mul24`), int32 sums (exact). The per-block fp16 × fp32 scaling stays on the ARM, in the current order.
- **sgemm reuses each value many times; a token's matrix-vector product reads each weight once**, so the QPUs' streaming bandwidth sets the speed. Measured: about 1.0 to 1.2 GB/s (estimate before measuring: 1 to 2 GB/s). Gemma's 268 M weights are 285 MB in Q8_0, so **the ceiling is about 0.25 to 0.3 s per token with the full LM head, against 1.54 s on the ARM: up to about 5x to 6x**, if the QPU arithmetic keeps up and the ARM applies the 8.4 M block scales (about 0.1 to 0.2 s) while the QPUs stream.
- **Memory is the next obstacle.** The QPUs need the weights in physically contiguous memory; the CMA pool is 64 MB and the model is 290 MB. Options: a larger CMA pool (`cma=` on the kernel command line) with the weights copied in at start-up, leaving about 150 MB for Linux.

## Plan

1. QPU read bandwidth: **done**, about 1.0 to 1.2 GB/s; worth going on.
2. int8 GEMV kernel on the QPUs: **done**, exact, 1.1 GB/s on large matrices, 1.3 ms per launch. weights stored as uint8 (w + 128) so the QPU's 8-bit unpack can read them, corrected exactly by 128 × sum(x); per-block int32 dot products written back; the ARM applies the scales. Check bit for bit against `dot32_i8`.
3. In q3pi: weights in GPU-visible memory (the model is larger than `gpu_mem`; the QPU can read any SDRAM bus address, so the question is pinning or copying the weights to physically contiguous memory), the ARM and QPUs working in parallel.

## Resume here (state on 2026-12-29)

**Done:** E50a (QPU compute works), E50b (bandwidth 1.0 to 1.2 GB/s), E50c (exact int8 kernel at the bandwidth ceiling), E50d (direct launch; ARM scale step measured), **E50e (the whole matrix-vector product on the QPUs, bit-identical, 2048x640 in 1.46 ms)**. **E50f:** q3pi with `-DQ3_QPU` gives **2.74 tok/s exact** (tokens identical, 5 prompts x 32) on the Pi Zero, 4.35x the ARM build, with the model in a 320 MB CMA pool. `gpu_mem=368` made the Pi unbootable; it was restored with `pi/restore_gpu64.sh` (`config.txt.gpu64`), and the CMA route replaced it. **Next:** the last LM-head part (fp16 scales on the QPU save 25 MB), a cheaper read-back of the head's flags, fewer instructions in the loop (459, under the cache's ~512), a faster load. The table below is the estimate from before E50d.

Per token on Gemma (18 layers x 7 matrices + the LM head = 127 launches), from the E50c numbers:

| Part | Estimate |
| --- | --- |
| Streaming the weights at 1.1 GB/s | 0.09 s for the layers (100 MB) + 0.15 s for the full LM head (168 MB); less with `--cull` |
| Mailbox launches, 127 x 1.3 ms | **0.17 s**: as large as the layers' streaming. The first thing to remove |
| ARM: read 34 MB of block integers and apply 8.4 M scales | 0.1 to 0.3 s; it can overlap the QPUs only if the next matrix does not depend on this one (q, k, v together; gate and up together) |
| Against the ARM alone | 1.54 s (0.65 tok/s); `--cull 0.6`: 1.23 s |

**For E50d**, in order:

1. **Done (91 to 241 us).** Launch without the mailbox: write the V3D user-program registers (`SRQPC`, `SRQUA`, `SRQCS`) directly through `/dev/mem` (the V3D block at bus 0x7ec00000, ARM 0x20c00000 on the Pi Zero; possible because the KMS driver is off). VC4CL can do this too. Measure the cost of an empty launch, aiming for microseconds.
2. Fuse matrices that read the same input into one launch (q+k+v, gate+up): 127 launches become 72.
3. **Measured: the scale work, not the read-back, is the cost** (0.36 s cached, 0.48 s uncached, best version so far). Two exact ways down: hand-scheduled VFP code (ARM11 VFP short-vector mode, LEN = 4 or 8) toward about 10 ns per block; or bit-exact IEEE fp32 multiply and add emulated with integer operations on the QPUs (round to nearest even), so the ARM reads one float per row instead of 34 MB of block integers. Before that: read back cheaper: check whether a cached buffer plus an invalidate beats the 34 MB of uncached reads; or have the ARM apply the scales block by block as each QPU's done row arrives.
4. Then the q3pi integration: a C host (mailbox ioctl or register launch, `/dev/vcsm-cma` buffers), the weights copied once into a large CMA area (`cma=` in `cmdline.txt`), and tokens checked as identical to the ARM build.

The Pi (Zero W, `pi@192.168.7.2` over the USB gadget; the host's `q3pi-usb` NetworkManager profile is in shared mode):

- **Left in GPU mode**: `vc4-kms-v3d` commented out, `gpu_mem=64`; normal configuration in `/boot/firmware/config.txt.pre-qpu`. Linux has about 298 MB in this mode.
- Python venv `~/qv` (system NumPy 2.2.4) with py-videocore (`~/py-videocore`, from source) and rpi-vcsm (`~/rpi-vcsm`, from source). Patched in the venv: `~/qv/lib/python3.13/site-packages/videocore/driver.py` line 207 (`np.asarray`). QPU programs run as root: `sudo ~/qv/bin/python script.py`.
- Scripts in `~/q3`: `qpu_bw.py`, `probe3.py` (= `qpu_bw_poll.py`), `qpu_gemv.py`, `qpu_gemv_real.py` (`sudo ~/qv/bin/python qpu_gemv_real.py gemma-3-270m-q8.q3pi`), `launch.py` (launch and host costs). The ARM engine builds and the model are there too.
- The Driver's buffer pool holds about 20 MB: 24576x640 did not fit. The CMA pool is 64 MB, about 30 MB free after boot.

Open questions: whether the cut-down firmware (`gpu_mem=16`, `start_cd.elf`) can still run QPU programs (it would give Linux the most RAM). The early return of repeated `execute` calls (E50b) did not come back with the done-row timing; its cause is not known.
