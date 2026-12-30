"""E50 step 1: how fast can the Pi Zero's 12 QPUs stream SDRAM?

Each QPU reads its slice of a buffer through its texture unit (TMU), 16 lanes x
4 bytes = 64 bytes per request, with 4 requests in flight, and adds every 32-bit
word into its lane sum. The sums are written back and checked against numpy, so
the bytes were really read. Run as root: sudo ~/qv/bin/python qpu_bw.py [MB] [threads]
"""
import sys
import time

import numpy as np

from videocore.assembler import qpu
from videocore.driver import Driver

INFLIGHT = 4


@qpu
def stream_sum(asm):
    mov(tmu_noswap, 1)                  # always TMU0 (as sgemm.py); without it repeated runs read wrong data
    mov(r0, uniform)                    # slice base address
    mov(r2, uniform)                    # loop count = requests - INFLIGHT
    mov(ra1, uniform)                   # output row address
    imul24(r1, element_number, 4)
    iadd(r0, r0, r1, set_flags=False)   # this lane's first word
    mov(r3, 0)
    ldi(rb1, 64)                        # stride (64 is not a small immediate)
    for _ in range(INFLIGHT):           # fill the TMU queue
        mov(tmu0_s, r0)
        iadd(r0, r0, rb1, set_flags=False)
    L.loop
    isub(r2, r2, 1)                     # sets Z when the count reaches 0
    nop(sig='load tmu0')                # r4 = oldest request's data
    iadd(r3, r3, r4, set_flags=False)
    mov(tmu0_s, r0)                     # next request
    jzc(L.loop)
    iadd(r0, r0, rb1, set_flags=False)   # delay slot
    nop()                               # delay slot
    nop()                               # delay slot
    for _ in range(INFLIGHT):           # drain
        nop(sig='load tmu0')
        iadd(r3, r3, r4, set_flags=False)
    mutex_acquire()
    setup_vpm_write()
    mov(vpm, r3)
    setup_dma_store(nrows=1)
    start_dma_store(ra1)
    wait_dma_store()
    mutex_release()
    exit()


def main():
    mb = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    nth = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    nbytes = mb << 20
    per = nbytes // nth // 64 * 64
    reqs = per // 64
    with Driver() as drv:
        buf = drv.alloc(nbytes // 4, 'uint32')
        rng = np.random.default_rng(1)
        buf[:] = rng.integers(0, 2**32, size=nbytes // 4, dtype=np.uint32)
        out = drv.alloc((nth, 16), 'uint32')
        unif = drv.alloc((nth, 3), 'uint32')
        for t in range(nth):
            unif[t, 0] = buf.addresses()[t * per // 4]
            unif[t, 1] = reqs - INFLIGHT
            unif[t, 2] = out.addresses()[t, 0]
        code = drv.program(stream_sum)
        used = buf[: nth * per // 4]
        want = int(used.astype(np.uint64).sum()) % 2**32   # before timing
        best, ok = 1e9, True
        for _ in range(5):
            out[:] = 0
            t0 = time.time()
            drv.execute(n_threads=nth, program=code, uniforms=unif)
            dt = time.time() - t0
            got = int(np.array(out).astype(np.uint64).sum()) % 2**32   # read at once
            ok = ok and got == want
            best = min(best, dt)
        print(f"{nth} QPUs, {nth * per / 2**20:.1f} MB: {best * 1e3:.2f} ms, "
              f"{nth * per / best / 1e9:.3f} GB/s, sum read at once {'OK' if ok else 'WRONG'}")


if __name__ == '__main__':
    main()
