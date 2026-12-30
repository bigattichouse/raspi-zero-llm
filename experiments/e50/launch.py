"""E50c: the fixed costs. An empty QPU program through the mailbox, and the Python host steps of QpuGemv.run."""
import time, numpy as np
from videocore.assembler import qpu
from videocore.driver import Driver
from qpu_gemv import QpuGemv, x_stream

@qpu
def empty(asm):
    exit()

with Driver() as drv:
    code = drv.program(empty)
    for n in (1, 12):
        ts = []
        for _ in range(50):
            t0 = time.perf_counter(); drv.execute(n_threads=n, program=code); ts.append(time.perf_counter() - t0)
        print(f"empty program, {n} threads: median {np.median(ts)*1e3:.3f} ms, min {min(ts)*1e3:.3f} ms")
    rng = np.random.default_rng(0)
    m = QpuGemv(drv, rng.integers(-128, 128, size=(2048, 640), dtype=np.int8))
    xq = rng.integers(-128, 128, size=640, dtype=np.int8)
    for name, f in [("x_stream", lambda: x_stream(xq)), ("x copy", lambda: m.x.__setitem__(slice(None), x_stream(xq))),
                    ("out fill", lambda: m.out.__setitem__(slice(None), 0x7fffffff)), ("result()", m.result),
                    ("execute", lambda: drv.execute(n_threads=m.nth, program=m.code, uniforms=m.unif))]:
        ts = []
        for _ in range(30):
            t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
        print(f"{name}: median {np.median(ts)*1e3:.3f} ms")
