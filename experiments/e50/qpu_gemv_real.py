"""E50c step 2: the QPU kernel on real Gemma 3 270M matrices from the .q3pi file.

Walks the file as q3pi.c's loader does (every section 64-byte aligned), takes the int8 weights
of a few Q8_0 matrices (blocks of 34 bytes: fp16 scale, 32 int8), and checks every QPU block
integer against the exact integer dot product (what dot32_i8 returns). The activations are
quantized as q3pi does it: per 32-block absmax scale to int8.
Run as root: sudo ~/qv/bin/python qpu_gemv_real.py ~/q3/gemma-3-270m-q8.q3pi
"""
import sys

import numpy as np

from videocore.driver import Driver

from qpu_gemv import QpuGemv, reference


class Cursor:
    def __init__(self, buf, off):
        self.buf, self.off = buf, off

    def take(self, n):
        a = (self.off + 63) & ~63
        self.off = a + n
        return a

    def q(self, rows, cols, scales=False):
        a = self.take(rows * (cols // 32) * 34)
        blocks = self.buf[a:a + rows * (cols // 32) * 34].reshape(rows, cols // 32, 34)
        w = blocks[:, :, 2:].view(np.int8).reshape(rows, cols)
        if scales:
            return w, np.ascontiguousarray(blocks[:, :, :2]).view('<f2').reshape(rows, cols // 32).astype(np.float32)
        return w


def load(path, want, scales=False):
    buf = np.memmap(path, dtype=np.uint8, mode='r')
    assert bytes(buf[:4]) == b'Q3PI'
    h = buf[4:52].view('<i4')
    gemma, noqkn, untied = h[1] & 1, (h[1] >> 1) & 1, (h[1] >> 2) & 1
    D, NL, NH, NKV, HD, FF, V = (int(v) for v in h[2:9])
    QD, KVD = NH * HD, NKV * HD
    c = Cursor(buf, 4 + 48 + 12)
    c.take(V * 4)
    c.take(V * 4)
    a = c.take(4)
    nclu = int(buf[a:a + 4].view('<i4')[0])
    c.off = a + 4 + (nclu + 1) * 4
    c.take(nclu * D * 4)
    c.q(V, D)
    if untied:
        c.q(V, D)
    c.take(D * 4)
    out = {}
    for l in range(NL):
        for _ in range(4 if gemma else 2):
            c.take(D * 4)
        if not noqkn:
            c.take(HD * 4)
            c.take(HD * 4)
        for name, (r, k) in [('wq', (QD, D)), ('wk', (KVD, D)), ('wv', (KVD, D)), ('wo', (D, QD)),
                             ('wg', (FF, D)), ('wu', (FF, D)), ('wd', (D, FF))]:
            if (l, name) in want:
                m = c.q(r, k, scales)
                out[(l, name)] = (np.array(m[0]), m[1]) if scales else np.array(m)
            else:
                c.q(r, k)
    return out


def load_with_scales(path, want):
    """[(key, int8 weights, fp32 scales)] for the fused kernel (qpu_fused.py)."""
    got = load(path, want, scales=True)
    return [(key, got[key][0], got[key][1]) for key in want]


def quantize(x):
    xb = x.reshape(-1, 32)
    s = np.abs(xb).max(axis=1, keepdims=True) / 127
    return np.round(xb / np.where(s == 0, 1, s)).astype(np.int8).reshape(-1)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'gemma-3-270m-q8.q3pi'
    want = [(0, 'wg'), (0, 'wd'), (17, 'wd'), (5, 'wq')]
    mats = load(path, want)
    rng = np.random.default_rng(2)
    with Driver() as drv:
        for key in want:
            wq = mats[key]
            m = QpuGemv(drv, wq)
            for trial in range(3):
                xq = quantize(rng.standard_normal(wq.shape[1]).astype(np.float32) * (1 + 10 * (trial == 2)))
                want_i = reference(wq, xq)
                got, dt = m.run(xq)
                bad = int((got != want_i).sum())
                print(f"layer {key[0]} {key[1]} {wq.shape[0]}x{wq.shape[1]} trial {trial}: "
                      f"{'exact' if bad == 0 else f'{bad} blocks WRONG'} ({got.size} blocks), {dt * 1e3:.2f} ms")
            del m


if __name__ == '__main__':
    main()
