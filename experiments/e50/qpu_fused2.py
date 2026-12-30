"""E54: the 2-position kernel (fused(npos=2)) on random and real matrices, against the exact reference.
Run as root: sudo ~/qv/bin/python qpu_fused2.py [model.q3pi]
"""
import sys
import time

import numpy as np

from videocore.driver import Driver

import qpu_fused as F
from qpu_direct import V3D


def x_stream2(xa, da, xb, db):
    """Both vectors' bases, then per block: x_1[0], x_2[0], x_1[1], ... (64), corr_1, corr_2, X_1, X_2."""
    sa, sb = F.x_stream(xa, da), F.x_stream(xb, db)    # each: base, then per block 32 x, corr, X
    nb = xa.shape[0] // 32
    ba, bb = sa[1:].reshape(nb, 34), sb[1:].reshape(nb, 34)
    blocks = np.empty((nb, 68), np.uint32)
    blocks[:, 0:64:2], blocks[:, 1:64:2] = ba[:, :32], bb[:, :32]
    blocks[:, 64], blocks[:, 65], blocks[:, 66], blocks[:, 67] = ba[:, 32], bb[:, 32], ba[:, 33], bb[:, 33]
    return np.concatenate([sa[:1], sb[:1], blocks.reshape(-1)])


class QpuFused2(F.QpuFused):
    def __init__(self, drv, wq, scales, v3d):
        super().__init__(drv, wq, scales, v3d)
        nb = self.K // 32
        self.code = drv.program(F.fused, False, False, 2)
        self.x = drv.alloc(nb * 68 + 2, 'uint32')
        self.out = drv.alloc((self.groups, 3, 16), 'uint32')
        for q in range(self.nth):
            self.unif[q, 3] = self.out.address + q * 192
            self.unif[q, 4] = self.nth * 192
            self.unif[q, 5] = self.x.address

    def run2(self, xa, da, xb, db):
        self.x[:] = x_stream2(xa, da, xb, db)
        t0 = time.perf_counter()
        self.v3d.launch(self.code.address, self.unif_addrs)
        self.v3d.wait()
        dt = time.perf_counter() - t0
        o = np.array(self.out)
        return (o[:, 0, :].reshape(-1).view(np.float32), o[:, 1, :].reshape(-1).view(np.float32),
                (o[:, 2, :].reshape(-1) >> 8) != 0, dt)


def main():
    rng = np.random.default_rng(21)
    mats = []
    if len(sys.argv) > 1:
        from qpu_gemv_real import load_with_scales
        mats = load_with_scales(sys.argv[1], [(0, 'wg'), (0, 'wd'), (5, 'wq'), (9, 'wk')])
    else:
        for R, K in [(16, 64), (192, 640), (2048, 640), (640, 2048)]:
            wq = rng.integers(-128, 128, size=(R, K), dtype=np.int8)
            sc = (rng.random((R, K // 32)) * 0.02 + 1e-4).astype(np.float16).astype(np.float32)
            mats.append(((R, K), wq, sc))
    with Driver() as drv:
        v3d = V3D()
        for key, wq, sc in mats:
            m = QpuFused2(drv, wq, sc, v3d)
            m1 = F.QpuFused(drv, wq, sc, v3d)
            bad, nflag, t2, t1 = 0, 0, [], []
            for trial in range(6):
                xa, da = F.quantize(rng.standard_normal(wq.shape[1]).astype(np.float32))
                xb, db = F.quantize(rng.standard_normal(wq.shape[1]).astype(np.float32) * 3)
                ya, yb, fl, dt = m.run2(xa, da, xb, db)
                t2.append(dt)
                t1.append(m1.run(xa, da)[2] + m1.run(xb, db)[2])
                for y, xq, xd in ((ya, xa, da), (yb, xb, db)):
                    want = F.reference(wq, sc, xq, xd)
                    bad += int(((y.view(np.uint32) != want.view(np.uint32)) & ~fl).sum())
                nflag += int(fl.sum())
            print(f"{key} {wq.shape[0]}x{wq.shape[1]}: {'BIT-IDENTICAL' if bad == 0 else f'{bad} rows DIFFER'} "
                  f"(6 x 2 inputs), {nflag} flagged; 2 positions in one pass {np.median(t2) * 1e3:.3f} ms, "
                  f"two single passes {np.median(t1) * 1e3:.3f} ms")


if __name__ == '__main__':
    main()
