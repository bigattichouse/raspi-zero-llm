"""E50d step 1: start QPU programs by writing the V3D registers, not through the firmware mailbox.

The method is GPU_FFT's (Andrew Holme, `gpu_fft_base_exec_direct` in the Pi's hello_fft):
disable the QPU interrupts to the firmware, clear the caches, reset the request counters, then
write each thread's uniforms address (SRQUA) and program address (SRQPC); the program has run
when the completed count in SRQCS reaches the number of threads. The V3D block must be powered
(the Driver does that with the mailbox's enable_qpu), and the KMS driver must be off.
Run as root: sudo ~/qv/bin/python qpu_direct.py
"""
import mmap
import os
import sys
import time

import numpy as np

from videocore.assembler import qpu
from videocore.driver import Driver

V3D_ARM = 0x20c00000            # BCM2835 (Pi 1 / Zero); bus 0x7ec00000
IDENT0, L2CACTL, SLCACTL = 0x000, 0x020, 0x024
SRQPC, SRQUA, SRQCS = 0x430, 0x434, 0x43c
DBCFG, DBQITE, DBQITC = 0xe00, 0xe2c, 0xe30


class V3D:
    def __init__(self):
        fd = os.open('/dev/mem', os.O_RDWR | os.O_SYNC)
        self.m = mmap.mmap(fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=V3D_ARM)
        os.close(fd)
        self.r = np.frombuffer(self.m, dtype=np.uint32)
        assert self.r[IDENT0 // 4] == 0x02443356, hex(self.r[IDENT0 // 4])   # 'V3D', version 2
        self.r[DBCFG // 4] = 0              # no QPU debug
        self.r[DBQITE // 4] = 0             # QPU interrupts off: the firmware must not see them
        self.r[DBQITC // 4] = 0xffffffff    # clear pending ones

    def launch(self, code_addr, unif_addrs):
        r = self.r
        r[L2CACTL // 4] = 1 << 2            # clear the L2 cache
        r[SLCACTL // 4] = 0xffffffff        # clear the slice caches (uniforms, instructions, TMU)
        r[SRQCS // 4] = (1 << 7) | (1 << 8) | (1 << 16)   # reset the error bit and both counters
        for a in unif_addrs:
            r[SRQUA // 4] = a
            r[SRQPC // 4] = code_addr        # this write queues the request
        self.n = len(unif_addrs)

    def wait(self, timeout=2.0):
        t0 = time.perf_counter()
        while (int(self.r[SRQCS // 4]) >> 16) & 0xff != self.n:
            if time.perf_counter() - t0 > timeout:
                raise TimeoutError(f'QPUs: SRQCS {int(self.r[SRQCS // 4]):#x}')
        self.r[DBQITC // 4] = 0xffffffff     # the program's exit interrupts


@qpu
def empty(asm):
    exit()


def main():
    from qpu_gemv import QpuGemv, reference
    rng = np.random.default_rng(3)
    with Driver() as drv:
        v3d = V3D()
        code = drv.program(empty)
        unif = drv.alloc((12, 1), 'uint32')
        for n in (1, 12):
            addrs = [int(unif.addresses()[q, 0]) for q in range(n)]
            ts = []
            for _ in range(200):
                t0 = time.perf_counter()
                v3d.launch(code.address, addrs)
                v3d.wait()
                ts.append(time.perf_counter() - t0)
            print(f"empty program, {n} threads, direct: median {np.median(ts) * 1e6:.0f} us, min {min(ts) * 1e6:.0f} us")
        shapes = [(2048, 640), (640, 2048), (1024, 640), (256, 640), (16384, 640)]
        if len(sys.argv) > 1:
            shapes = [tuple(int(v) for v in a.split('x')) for a in sys.argv[1:]]
        for R, K in shapes:
            wq = rng.integers(-128, 128, size=(R, K), dtype=np.int8)
            m = QpuGemv(drv, wq)
            addrs = [int(m.unif.addresses()[q, 0]) for q in range(m.nth)]
            ts, bad = [], 0
            for trial in range(20):
                xq = rng.integers(-128, 128, size=K, dtype=np.int8)
                from qpu_gemv import x_stream
                m.x[:] = x_stream(xq)
                m.out[:] = 0x7fffffff
                t0 = time.perf_counter()
                v3d.launch(m.code.address, addrs)
                v3d.wait()
                ts.append(time.perf_counter() - t0)
                if trial < 5:
                    bad += int((m.result() != reference(wq, xq)).sum())
            print(f"{R}x{K} direct: {'exact' if bad == 0 else f'{bad} blocks WRONG'} (5 checked), "
                  f"median {np.median(ts) * 1e3:.3f} ms, {R * K / np.median(ts) / 1e9:.3f} GB/s")
            del m


if __name__ == '__main__':
    main()
