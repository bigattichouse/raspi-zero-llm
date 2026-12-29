"""E50c: int8 matrix-vector product on the Pi Zero's 12 QPUs, exact block integers.

Output: for every row r and 32-wide block b, the int32 sum(w[r, 32b:32b+32] * x[32b:32b+32]),
the integer dot32_i8 gives in q3pi. The ARM applies the fp16 x fp32 scales afterwards.

Layout (made once, at load time): rows in groups of 16, one row per SIMD lane. The weights are
stored as uint8 (w + 128) and interleaved so that word k of each of the group's 16 rows sits in
one 64-byte line: one texture-unit request brings word k of all 16 rows, fully used.

Arithmetic, all integer:
- each weight byte is unpacked (regfile A unpack 8a..8d, zero-extended: w' = w + 128, 0..255);
- x arrives as a uniform (the same value in every lane), sign-extended int32;
- imul24 multiplies the low 24 bits, so a negative x acts as x + 2^24. The block sum is then
  sum(x w') + 2^24 * (something), and |sum(x w')| < 32 * 128 * 255 < 2^23, so its low 24 bits,
  sign-extended, are exactly sum(x w');
- sum(w x) = sum(x w') - 128 * sum(x): the second term is one more uniform per block.

Uniforms per QPU: a header, then the x stream (per block: 32 x values, then 128 * sum(x)),
reread for each row group by resetting uniforms_address.
Run as root: sudo ~/qv/bin/python qpu_gemv.py
"""
import os
import sys
import time

import numpy as np

from videocore.assembler import qpu
from videocore.driver import Driver

NQPU = 12
INFLIGHT = int(os.environ.get('E50_INFLIGHT', 4))
CH = int(os.environ.get('E50_CH', 4))     # blocks per output DMA (must divide K / 32)
NOUNIF = os.environ.get('E50_NOUNIF')     # timing only: x = 3 instead of the uniform stream (wrong sums)


@qpu
def gemv(asm):
    outs = [rb10, rb11, rb12, rb13, rb14, rb15, rb16, rb17, rb18, rb19]   # one block integer each
    mov(tmu_noswap, 1)
    mov(r0, uniform)                    # this QPU's first group (byte address)
    mov(ra1, uniform)                   # groups for this QPU
    mov(rb2, uniform)                   # bytes to skip after a group (other QPUs' groups)
    mov(ra3, uniform)                   # output address of the first group
    mov(rb4, uniform)                   # output bytes to skip after a group
    mov(ra5, uniform)                   # x stream address
    mov(ra6, uniform)                   # chunks per group (K / 32 / CH)
    mov(ra7, uniform)                   # this QPU's done row
    mov(ra8, uniform)                   # run number, written to the done row at the end
    imul24(r1, element_number, 4)
    iadd(r0, r0, r1, set_flags=False)   # lane l reads word l of each 64-byte line
    ldi(rb1, 64)
    L.group
    mov(uniforms_address, ra5)
    for _ in range(INFLIGHT):
        mov(tmu0_s, r0)
        iadd(r0, r0, rb1, set_flags=False)
    mov(r3, ra6)
    L.chunk
    for b in range(CH):
        mov(r2, 0)
        for j in range(8):
            t = ra10 if j % 2 == 0 else ra11
            nop(sig='load tmu0')
            mov(t, r4).mov(tmu0_s, r0)
            iadd(r0, r0, rb1, set_flags=False)            # gap before reading t
            xs = 3 if NOUNIF else uniform
            imul24(r1, t.unpack('8a'), xs)
            iadd(r2, r2, r1, set_flags=False).imul24(r1, t.unpack('8b'), xs)
            iadd(r2, r2, r1, set_flags=False).imul24(r1, t.unpack('8c'), xs)
            iadd(r2, r2, r1, set_flags=False).imul24(r1, t.unpack('8d'), xs)
            iadd(r2, r2, r1, set_flags=False)
        shl(r2, r2, 8, set_flags=False)
        asr(r2, r2, 8, set_flags=False)
        isub(outs[b], r2, 3 if NOUNIF else uniform, set_flags=False)
    mutex_acquire()
    setup_dma_store_stride(0)           # shared DMA setup: written by two QPUs at once, it hangs the GPU
    setup_vpm_write()
    for b in range(CH):
        mov(vpm, outs[b])
    setup_dma_store(nrows=CH)
    start_dma_store(ra3)
    wait_dma_store()
    mutex_release()
    ldi(r1, CH * 64)
    iadd(ra3, ra3, r1, set_flags=False)
    isub(r3, r3, 1)                     # sets Z at the group's last chunk
    jzc(L.chunk)
    nop()
    nop()
    nop()
    for _ in range(INFLIGHT):           # the extra requests past the group's end
        nop(sig='load tmu0')
    isub(r0, r0, rb1, set_flags=False)  # back to the group's end ...
    isub(r0, r0, rb1, set_flags=False)
    isub(r0, r0, rb1, set_flags=False)
    isub(r0, r0, rb1, set_flags=False)
    iadd(r0, r0, rb2, set_flags=False)  # ... then on to this QPU's next group
    iadd(ra3, ra3, rb4, set_flags=False)
    isub(ra1, ra1, 1)
    jzc(L.group)
    nop()
    nop()
    nop()
    mutex_acquire()                     # done row: the host polls 64 bytes, not the whole output
    setup_vpm_write()
    mov(vpm, ra8)
    setup_dma_store(nrows=1)
    start_dma_store(ra7)
    wait_dma_store()
    mutex_release()
    exit()


def interleave(wq):
    """int8 (R, K) -> uint32 words, (R/16, K/4, 16): word k of the group's 16 rows per line."""
    R, K = wq.shape
    u = (wq.astype(np.int16) + 128).astype(np.uint8)
    words = u.reshape(R, K // 4, 4).view('<u4').reshape(R // 16, 16, K // 4)
    return np.ascontiguousarray(words.transpose(0, 2, 1))


def x_stream(xq):
    K = xq.shape[0]
    xb = xq.astype(np.int32).reshape(K // 32, 32)
    corr = 128 * xb.sum(axis=1, keepdims=True)
    return np.concatenate([xb, corr], axis=1).reshape(-1).view(np.uint32)


class QpuGemv:
    def __init__(self, drv, wq):
        self.drv = drv
        self.R, self.K = wq.shape
        assert self.R % 16 == 0 and self.K % (32 * CH) == 0
        self.groups = self.R // 16
        w = interleave(wq)
        self.w = drv.alloc(w.size + 16 * INFLIGHT * 2, 'uint32')   # padding for reads past the end
        self.w[:w.size] = w.reshape(-1)
        self.x = drv.alloc(self.K // 32 * 33, 'uint32')
        self.out = drv.alloc((self.groups, self.K // 32, 16), 'int32')
        self.code = drv.program(gemv)
        self.nth = min(NQPU, self.groups)
        self.unif = drv.alloc((self.nth, 9), 'uint32')
        self.done = drv.alloc((self.nth, 16), 'uint32')
        self.done[:] = 0
        self.runs = 0   # execute() splits it into n_threads rows
        gbytes = 16 * self.K
        obytes = self.K // 32 * 64
        for q in range(self.nth):
            n = len(range(q, self.groups, self.nth))
            self.unif[q] = [self.w.address + q * gbytes, n, (self.nth - 1) * gbytes,
                            self.out.address + q * obytes, (self.nth - 1) * obytes,
                            self.x.address, self.K // 32 // CH, self.done.addresses()[q, 0], 0]

    def run(self, xq):
        """Block integers as (R, K/32), and the time until every QPU has written its done row."""
        self.x[:] = x_stream(xq)
        self.out[:] = 0x7fffffff
        self.runs += 1
        self.unif[:, 8] = self.runs
        t0 = time.time()
        self.drv.execute(n_threads=self.nth, program=self.code, uniforms=self.unif)
        while (np.array(self.done[:, 0]) != self.runs).any() and time.time() - t0 < 2:
            pass
        dt = time.time() - t0
        return self.result(), dt

    def result(self):
        return np.array(self.out).transpose(0, 2, 1).reshape(self.R, self.K // 32)


def reference(wq, xq):
    R, K = wq.shape
    return (wq.astype(np.int32).reshape(R, K // 32, 32) * xq.astype(np.int32).reshape(K // 32, 32)).sum(-1)


def main():
    rng = np.random.default_rng(1)
    shapes = [(16, 128), (192, 640), (640, 2048), (2048, 640), (1024, 640)]
    if len(sys.argv) > 1:
        shapes = [tuple(int(v) for v in a.split('x')) for a in sys.argv[1:]]
    with Driver() as drv:
        for R, K in shapes:
            wq = rng.integers(-128, 128, size=(R, K), dtype=np.int8)
            if R >= 64:   # the extremes too
                wq[0] = -128
                wq[1] = 127
            m = QpuGemv(drv, wq)
            for trial in range(3):
                xq = rng.integers(-128, 128, size=K, dtype=np.int8)
                if trial == 1:
                    xq[:] = -128
                want = reference(wq, xq)
                got, dt = m.run(xq)
                bad = int((got != want).sum())
                print(f"{R}x{K} trial {trial}: {'exact' if bad == 0 else f'{bad} blocks WRONG'}, "
                      f"{dt * 1e3:.2f} ms, {R * K / dt / 1e9:.3f} GB/s")


if __name__ == '__main__':
    main()
