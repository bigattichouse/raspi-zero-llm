"""E51a: texture-unit streaming on n QPUs alone, and with one more QPU streaming by VPM DMA at the
same time (different programs in one direct launch). Does DMA add bandwidth, or share it?
Run as root: sudo ~/qv/bin/python qpu_mixed_bw.py
"""
import sys
import time

import numpy as np

sys.argv = sys.argv[:1]
import qpu_bw
from qpu_dma_bw import dma_stream
from qpu_direct import V3D
from videocore.driver import Driver


def main():
    tmu_bytes, dma_bytes = 16 << 20, 4 << 20
    with Driver() as drv:
        v3d = V3D()
        buf = drv.alloc((tmu_bytes + dma_bytes) // 4, 'uint32')
        buf[:] = 1
        tcode = drv.program(qpu_bw.stream_sum)
        dcode = drv.program(dma_stream, False)
        for ntmu, dma in [(11, False), (11, True), (12, False), (8, False), (8, True)]:
            per = tmu_bytes // ntmu // 64 * 64
            tun = drv.alloc((ntmu, 3), 'uint32')
            tout = drv.alloc((ntmu, 16), 'uint32')
            for q in range(ntmu):
                tun[q] = [buf.addresses()[q * per // 4], per // 64 - qpu_bw.INFLIGHT, tout.addresses()[q, 0]]
            dun = drv.alloc((1, 3), 'uint32')
            dout = drv.alloc((1, 16, 16), 'uint32')
            dun[0] = [buf.addresses()[tmu_bytes // 4], dma_bytes // 1024, dout.addresses()[0, 0, 0]]
            progs = [(tcode.address, int(a)) for a in tun.addresses()[:, 0]]
            if dma:
                progs.append((dcode.address, int(dun.addresses()[0, 0])))
            ts = []
            for _ in range(5):
                r = v3d.r
                r[0x020 // 4] = 1 << 2
                r[0x024 // 4] = 0xffffffff
                r[0x43c // 4] = (1 << 7) | (1 << 8) | (1 << 16)
                t0 = time.perf_counter()
                for pc, ua in progs:
                    r[0x434 // 4] = ua
                    r[0x430 // 4] = pc
                v3d.n = len(progs)
                v3d.wait()
                ts.append(time.perf_counter() - t0)
            total = ntmu * per + (dma_bytes if dma else 0)
            ok = int(np.array(tout).astype(np.uint64).sum()) == ntmu * per // 4
            best = min(ts)
            print(f"{ntmu:2d} TMU QPUs{' + 1 DMA QPU' if dma else '            '}: {total / 2**20:.0f} MB in "
                  f"{best * 1e3:.2f} ms, {total / best / 1e9:.2f} GB/s (TMU sums {'OK' if ok else 'WRONG'})")


if __name__ == '__main__':
    main()
