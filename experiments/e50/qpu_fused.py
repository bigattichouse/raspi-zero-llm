"""E50e: the whole Q8_0 matrix-vector product on the QPUs, bit-identical to the ARM.

y[r] = sum over blocks b, in order, of (scale[r, b] * xd[b]) * (float)dot32(w[r, b], x[b]),
each multiply and add rounded as IEEE fp32 (round to nearest even), as q3pi's matvec_rows does on
the VFP. The block integers come from qpu_gemv.py's method; the float steps from
qpu_softfloat.py's integer emulation (the QPU's own fmul/fadd are not correctly rounded).

Per row group (16 rows, one per lane) the kernel writes two rows: the 16 sums and 16 flags. A flag
means a denormal, infinity or NaN appeared somewhere in that row; the ARM recomputes the row.
The fp32 scales are stored once, interleaved as (group, block, lane), and read through TMU1.
Run as root: sudo ~/qv/bin/python qpu_fused.py
"""
import os
import sys
import time

import numpy as np

from videocore.assembler import assemble, qpu
from videocore.driver import Driver

from qpu_direct import V3D
from qpu_gemv import interleave, reference as int_reference
from qpu_softfloat import Ops, emit_fadd, emit_fmul, emit_fmul_short, fast_temps, load_consts

NQPU = 12
SF = int(os.environ.get('E50_SF', 3))
SHORT1 = os.environ.get('E51_SHORT1', '1') == '1'   # scale * xd exact in one mul24 (E51b)   # timing only: how many of the 3 float steps to emit
INFLIGHT = int(os.environ.get("E50_INFLIGHT", 4))   # weight requests in flight per QPU


@qpu
def fused(asm, argmax=False, glist=False):
    """argmax=True (for the LM head): no per-row output; each lane keeps its best logit and row
    (ties: the first, as q3pi's `>` loop), and each QPU writes 3 rows at the end: best keys, best rows,
    the OR of every row's flags. Two more uniforms: this QPU's first row (q * 16), rows per step (nth * 16).
    glist=True (the culled LM head, E50m): the groups come from a list in memory (one word each, the
    group number); each group's 16 outputs and flags go to its own slot. Uniforms then mean: -, groups,
    weight base, output base, bytes per weight group, x stream, blocks, scale base, bytes per scale
    group, list address, -.
    argmax + glist (the culled LM head without reading logits back, E51j): the list word is the group
    number | (16-bit lane mask << 16); masked lanes take part as the smallest key; an exact tie with a
    lane's best sets bit 30 of its best row (the host then falls back to reading the logits).
    ra31 holds the list word (it is not a constant register any more)."""
    consts = load_consts(globals(), [ra0, ra23, ra24, ra30],
                         [rb0, rb5, rb6, rb7, rb8, rb9, rb23, rb24, rb30])
    o = Ops(globals(), consts)
    fm, fa = fast_temps(globals())
    mov(tmu_noswap, 1)
    mov(r0, uniform)                    # this QPU's first weight group
    mov(ra1, uniform)                   # groups for this QPU
    mov(rb2, uniform)                   # weight bytes to skip after a group
    mov(ra3, uniform)                   # output address (2 rows of 16 per group)
    mov(rb4, uniform)                   # output bytes to advance per group
    mov(ra5, uniform)                   # x stream address
    mov(ra6, uniform)                   # blocks per row
    mov(ra2, uniform)                   # this QPU's first scale group
    mov(rb3, uniform)                   # scale bytes to skip after a group
    mov(ra7, uniform)                   # done row
    mov(ra8, uniform)                   # run number
    imul24(r1, element_number, 4)
    iadd(r0, r0, r1, set_flags=False)
    iadd(ra2, ra2, r1, set_flags=False)
    ldi(rb1, 64)
    if glist:
        mov(rb31, r1)                              # 4 * lane
        isub(ra8, ra2, r1, set_flags=False)        # scale base (ra2 has + 4 * lane). Not mov then isub:
                                                   # ra8 read right after its write is undefined (E51j bug)
    if argmax and not glist:
        mov(r1, element_number)
        iadd(ra7, r1, uniform, set_flags=False)   # this lane's first row
        mov(rb31, uniform)                         # rows to this QPU's next group
    if argmax:
        ldi(rb10, -2**31)                          # best key (below every float's key)
        ldi(rb11, -1)                              # its row
        mov(ra4 if glist else ra8, 0)              # the flags of all rows
    L.group
    if glist:                                      # the next group from the list (TMU0 is idle here)
        mov(tmu0_s, ra7)
        nop(sig='load tmu0')
        if argmax:
            mov(ra31, r4)                          # group | lane mask << 16 (the same in every lane)
            iadd(ra7, ra7, 4, set_flags=False)
            shl(r2, ra31, -16, set_flags=False)    # (shift amounts use the low 5 bits: -16 = 16)
            shr(r2, r2, -16, set_flags=False)      # the group number
        else:
            mov(r2, r4)                            # the group number (the same in every lane)
            iadd(ra7, ra7, 4, set_flags=False)
        imul24(r1, r2, rb4)                        # * bytes per weight group
        iadd(r1, r1, rb2, set_flags=False)
        iadd(r0, r1, rb31, set_flags=False)        # this lane's weights
        imul24(r1, r2, rb3)                        # * bytes per scale group
        iadd(r1, r1, ra8, set_flags=False)
        iadd(ra2, r1, rb31, set_flags=False)       # this lane's scales
        if not argmax:                             # (argmax: rb10 is the best key)
            shl(r1, r2, 7, set_flags=False)        # * 128: the group's output slot
            iadd(rb10, r1, ra3, set_flags=False)
    mov(uniforms_address, ra5)
    for _ in range(INFLIGHT):
        mov(tmu0_s, r0)
        iadd(r0, r0, rb1, set_flags=False)
    mov(ra9, ra6)                       # block counter
    mov(rb27, 0)                        # the row sums, +0
    mov(ra28, 0)                        # the rows' flags
    L.block
    mov(tmu1_s, ra2)                    # this block's 16 scales
    iadd(ra2, ra2, rb1, set_flags=False)
    mov(r2, 0).mov(r1, 0)
    nop(sig='load tmu0')
    for j in range(8):                       # 6 instructions per word (E51d)
        w = ra10 if j % 2 == 0 else ra11
        mov(w, r4).mov(tmu0_s, r0)
        iadd(r0, r0, rb1, set_flags=False)   # also the gap before reading w
        iadd(r2, r2, r1, set_flags=False).imul24(r1, w.unpack('8a'), uniform)   # + the last word's last product
        iadd(r2, r2, r1, set_flags=False).imul24(r1, w.unpack('8b'), uniform)
        iadd(r2, r2, r1, set_flags=False).imul24(r1, w.unpack('8c'), uniform)
        if j < 7:
            iadd(r2, r2, r1, set_flags=False, sig='load tmu0').imul24(r1, w.unpack('8d'), uniform)
        else:
            iadd(r2, r2, r1, set_flags=False).imul24(r1, w.unpack('8d'), uniform)
    iadd(r2, r2, r1, set_flags=False)
    shl(r2, r2, 8, set_flags=False)
    asr(r2, r2, 8, set_flags=False)
    isub(r2, r2, uniform, set_flags=False)   # the exact block integer
    itof(rb26, r2, set_flags=False)          # exact: |integer| < 2^22
    mov(rb25, uniform)                       # xd[b]
    nop(sig='load tmu1')
    mov(ra25, r4)                            # scale[r, b]
    o.last_w = 'ra25'
    o.begin(pool=[r for r in fm + fa if r.name not in ('r1', 'r2')])
    if SF >= 1:
        if SHORT1:
            emit_fmul_short(o, ra25, rb25, ra26, rb28, fm)              # scale * xd: exact, no rounding
        else:
            emit_fmul(o, ra25, rb25, ra26, rb28, fm, check_inputs=False)  # scale * xd (inputs checked on the ARM)
    if SF >= 2:
        emit_fmul(o, ra26, rb26, ra27, ra29, fm, check_inputs=False)  # * the integer
    if SF >= 3:
        emit_fadd(o, rb27, ra27, rb27, rb29, fa, check_inputs=False)  # sum += product
    o('bor', ra28, ra28, rb28)
    o('bor', ra28, ra28, ra29)
    o('bor', ra28, ra28, rb29)
    o.end()
    if o.last_w:
        nop()
    isub(ra9, ra9, 1)
    jzc(L.block)
    nop()
    nop()
    nop()
    for _ in range(INFLIGHT):           # the extra weight requests past the group's end
        nop(sig='load tmu0')
    if not glist:
        for _ in range(INFLIGHT):
            isub(r0, r0, rb1, set_flags=False)
        iadd(r0, r0, rb2, set_flags=False)
        iadd(ra2, ra2, rb3, set_flags=False)
    if argmax and glist:
        o.last_w = None
        o.mov(r1, rb27)
        o.test(r1, 0x80000000)
        o.mov(r1, 0, cond='zs')
        o('asr', r2, r1, 31)
        o('band', r2, r2, 0x7fffffff)
        o('bxor', r1, r1, r2)                   # the key
        o('shr', r2, ra31, 16)
        o('shr', r2, r2, element_number)
        o('band', r2, r2, 1)                    # this lane's row is in a chosen cluster
        o.test(r2, 0)
        o.mov(r1, 0x80000000, cond='zs')        # masked: the smallest key
        o.test(r1, rb10)                        # Z: an exact tie with this lane's best
        o('bor', rb11, rb11, 0x40000000, cond='zs')
        o('shl', r2, ra31, 16)
        o('shr', r2, r2, 12)                    # group * 16
        o('iadd', r2, r2, element_number)       # this lane's row
        o('imax', r3, rb10, r1)
        o.test(r3, rb10)                        # Z clear: a larger key (clears the tie bit)
        o.mov(rb11, r2, cond='zc')
        o.mov(rb10, r3)
        o.mov(r1, ra28)
        o('bor', ra4, ra4, r1)
    elif argmax:
        # float order as integers: key = u ^ ((u >> 31) & 0x7fffffff), with -0 as +0 (they compare equal)
        o.last_w = None
        o.mov(r1, rb27)
        o.test(r1, 0x80000000)
        o.mov(r1, 0, cond='zs')
        o('asr', r2, r1, 31)
        o('band', r2, r2, 0x7fffffff)
        o('bxor', r1, r1, r2)
        # best < key, strictly (the first row wins ties). Not by best - key: that overflows over the
        # full int32 range of keys. imax, then compare for equality only.
        o('imax', r2, rb10, r1)
        o.test(r2, rb10)                        # Z clear: the key is larger
        o.mov(rb11, ra7, cond='zc')
        o.mov(rb10, r2)
        o.mov(r1, ra28)
        o('bor', ra8, ra8, r1)
        o('iadd', ra7, ra7, rb31)
    else:
        mutex_acquire()
        setup_dma_store_stride(0)
        setup_vpm_write()
        mov(vpm, rb27)
        mov(vpm, ra28)
        setup_dma_store(nrows=2)
        start_dma_store(rb10 if glist else ra3)
        wait_dma_store()
        mutex_release()
        if not glist:
            iadd(ra3, ra3, rb4, set_flags=False)
    nop()
    isub(ra1, ra1, 1)
    jzc(L.group)
    nop()
    nop()
    nop()
    if argmax:
        mutex_acquire()
        setup_dma_store_stride(0)
        setup_vpm_write()
        mov(vpm, rb10)
        mov(vpm, rb11)
        mov(vpm, ra4 if glist else ra8)
        setup_dma_store(nrows=3)
        start_dma_store(ra3)
        wait_dma_store()
        mutex_release()
    elif not glist:                                # (glist: ra7 is the list pointer; no done row)
        mutex_acquire()
        setup_vpm_write()
        mov(vpm, ra8)
        setup_dma_store(nrows=1)
        start_dma_store(ra7)
        wait_dma_store()
        mutex_release()
    exit()


def x_stream(xq, xd):
    K = xq.shape[0]
    xb = xq.astype(np.int32).reshape(K // 32, 32)
    corr = 128 * xb.sum(axis=1, keepdims=True)
    xdb = xd.astype(np.float32).view(np.int32).reshape(K // 32, 1)
    return np.concatenate([xb, corr, xdb], axis=1).reshape(-1).view(np.uint32)


class QpuFused:
    def __init__(self, drv, wq, scales, v3d=None):
        self.drv, self.v3d = drv, v3d
        self.R, self.K = wq.shape
        nb = self.K // 32
        assert self.R % 16 == 0 and self.K % 32 == 0
        self.groups = self.R // 16
        w = interleave(wq)
        self.w = drv.alloc(w.size + 16 * INFLIGHT * 2, 'uint32')
        self.w[:w.size] = w.reshape(-1)
        f = scales.astype(np.float32).reshape(self.groups, 16, nb).transpose(0, 2, 1)
        self.f = drv.alloc(f.size, 'float32')
        self.f[:] = f.reshape(-1)
        self.x = drv.alloc(nb * 34, 'uint32')
        self.out = drv.alloc((self.groups, 2, 16), 'uint32')
        self.code = drv.program(fused)
        self.nth = min(NQPU, self.groups)
        self.unif = drv.alloc((self.nth, 11), 'uint32')
        self.done = drv.alloc((self.nth, 16), 'uint32')
        self.done[:] = 0
        self.runs = 0
        gb, fb = 16 * self.K, nb * 64
        for q in range(self.nth):
            n = len(range(q, self.groups, self.nth))
            self.unif[q] = [self.w.address + q * gb, n, (self.nth - 1) * gb,
                            self.out.address + q * 128, self.nth * 128, self.x.address, nb,
                            self.f.address + q * fb, (self.nth - 1) * fb, self.done.addresses()[q, 0], 0]
        self.unif_addrs = [int(a) for a in self.unif.addresses()[:, 0]]   # once: addresses() is slow

    def run(self, xq, xd):
        self.x[:] = x_stream(xq, xd)
        self.runs += 1
        self.unif[:, 10] = self.runs
        t0 = time.perf_counter()
        if self.v3d:
            self.v3d.launch(self.code.address, self.unif_addrs)
            self.v3d.wait()
        else:
            self.drv.execute(n_threads=self.nth, program=self.code, uniforms=self.unif)
            while (np.array(self.done[:, 0]) != self.runs).any() and time.perf_counter() - t0 < 2:
                pass
        dt = time.perf_counter() - t0
        o = np.array(self.out)
        y = o[:, 0, :].reshape(-1).view(np.float32)
        flag = (o[:, 1, :].reshape(-1) >> 8) != 0   # a flag: bits above 7 (E51k)
        return y, flag, dt


def reference(wq, scales, xq, xd):
    """q3pi's order on IEEE fp32: acc += (scale * xd) * (float)s, block by block."""
    S = int_reference(wq, xq).astype(np.float32)
    acc = np.zeros(wq.shape[0], np.float32)
    for b in range(S.shape[1]):
        acc = (acc + (scales[:, b] * xd[b]) * S[:, b]).astype(np.float32)
    return acc


def quantize(x):
    """As q3pi's quant_act: d = amax / 127 rounded to fp16 precision (10 mantissa bits)."""
    xb = x.reshape(-1, 32)
    d = (np.abs(xb).max(axis=1) / 127).astype(np.float32)
    d = ((d.view(np.uint32) + 0x1000) & 0xffffe000).view(np.float32)
    q = np.round(xb / np.where(d == 0, 1, d)[:, None]).astype(np.int8).reshape(-1)
    return q, d


def main():
    print(f"kernel: {len(assemble(fused)) // 8} instructions")
    rng = np.random.default_rng(13)
    mats = []
    if len(sys.argv) > 1:   # real Gemma matrices with their scales
        from qpu_gemv_real import load_with_scales
        mats = load_with_scales(sys.argv[1], [(0, 'wg'), (0, 'wd'), (17, 'wd'), (5, 'wq'), (9, 'wk')])
    else:
        for R, K in [(16, 64), (192, 640), (2048, 640), (640, 2048)]:
            wq = rng.integers(-128, 128, size=(R, K), dtype=np.int8)
            sc = (rng.random((R, K // 32)) * 0.02 + 1e-4).astype(np.float16).astype(np.float32)
            mats.append(((R, K), wq, sc))
    with Driver() as drv:
        v3d = V3D()
        with np.errstate(all='ignore'):
            for key, wq, sc in mats:
                m = QpuFused(drv, wq, sc, v3d)
                ts, bad, nflag = [], 0, 0
                for trial in range(10):
                    xq, xd = quantize(rng.standard_normal(wq.shape[1]).astype(np.float32) * (1 + 20 * (trial % 3 == 2)))
                    y, flag, dt = m.run(xq, xd)
                    ts.append(dt)
                    want = reference(wq, sc, xq, xd)
                    bad += int(((y.view(np.uint32) != want.view(np.uint32)) & ~flag).sum())
                    nflag += int(flag.sum())
                print(f"{key} {wq.shape[0]}x{wq.shape[1]}: {'BIT-IDENTICAL' if bad == 0 else f'{bad} rows DIFFER'} "
                      f"(10 inputs), {nflag} rows flagged, median {np.median(ts) * 1e3:.3f} ms")
                del m


if __name__ == '__main__':
    main()
