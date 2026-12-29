"""E51a: can VPM DMA stream SDRAM faster than the texture units (1.1 to 1.5 GB/s, E50b/E50j)?

Each QPU loads its slice of a buffer into the VPM with DMA, 16 rows x 64 bytes (1 KB) per load,
back to back. With several QPUs the loads go under the mutex (the VPM DMA setup is shared; E50c
showed that writing it from two QPUs at once hangs the GPU). After the loop each QPU reads its last
1 KB from the VPM and writes it back, and the host checks it, so the loads did happen. Timing: direct
V3D launch, until the completed count reaches the thread count (qpu_direct.py).
Run as root: sudo ~/qv/bin/python qpu_dma_bw.py
"""
import time

import numpy as np

from videocore.assembler import qpu
from videocore.driver import Driver

from qpu_direct import V3D


@qpu
def dma_stream(asm, mutex):
    mov(r0, uniform)                    # this QPU's slice
    mov(ra1, uniform)                   # loads (1 KB each)
    mov(ra2, uniform)                   # check output (16 rows)
    ldi(rb1, 1024)
    L.loop
    if mutex:
        mutex_acquire()
    setup_dma_load(mode='32bit horizontal', Y=0, nrows=16, mpitch=3)
    start_dma_load(r0)
    wait_dma_load()
    if mutex:
        mutex_release()
    iadd(r0, r0, rb1, set_flags=False)
    isub(ra1, ra1, 1)
    jzc(L.loop)
    nop()
    nop()
    nop()
    mutex_acquire()                     # the last 1 KB back out, to check it was loaded
    setup_dma_load(mode='32bit horizontal', Y=0, nrows=16, mpitch=3)
    isub(r0, r0, rb1, set_flags=False)
    start_dma_load(r0)
    wait_dma_load()
    setup_vpm_read(mode='32bit horizontal', Y=0, nrows=16)
    setup_vpm_write(mode='32bit horizontal', Y=16)
    for _ in range(16):
        mov(r1, vpm)
        mov(vpm, r1)
    setup_dma_store(mode='32bit horizontal', Y=16, nrows=16)
    start_dma_store(ra2)
    wait_dma_store()
    mutex_release()
    exit()


def main():
    nbytes = 12 << 20
    with Driver() as drv:
        v3d = V3D()
        buf = drv.alloc(nbytes // 4, 'uint32')
        buf[:] = np.random.default_rng(3).integers(0, 2**32, size=nbytes // 4, dtype=np.uint64).astype(np.uint32)
        for nth, mutex in [(1, False), (1, True), (2, True), (4, True), (12, True)]:
            per = nbytes // nth // 1024 * 1024
            loads = per // 1024
            out = drv.alloc((nth, 16, 16), 'uint32')
            unif = drv.alloc((nth, 3), 'uint32')
            for q in range(nth):
                unif[q] = [buf.addresses()[q * per // 4], loads, out.addresses()[q, 0, 0]]
            code = drv.program(dma_stream, mutex)
            addrs = [int(a) for a in unif.addresses()[:, 0]]
            ts = []
            for _ in range(5):
                out[:] = 0
                t0 = time.perf_counter()
                v3d.launch(code.address, addrs)
                v3d.wait()
                ts.append(time.perf_counter() - t0)
            ok = all(np.array_equal(np.array(out[q]).reshape(-1),
                                    buf[(q * per + per - 1024) // 4:(q * per + per) // 4]) for q in range(nth))
            best = min(ts)
            print(f"{nth:2d} QPU(s), mutex {'on ' if mutex else 'off'}: {nth * per / 2**20:.0f} MB in "
                  f"{best * 1e3:.2f} ms, {nth * per / best / 1e9:.2f} GB/s, last loads {'OK' if ok else 'WRONG'}")


if __name__ == '__main__':
    main()
