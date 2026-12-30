"""E50e timing: the fused kernel on 2048x640 and 16384x640 with E50_SF=0..3 float steps (only 3 is correct)."""
import numpy as np
from videocore.assembler import assemble
from videocore.driver import Driver
import qpu_fused as F
from qpu_direct import V3D
rng = np.random.default_rng(1)
with Driver() as drv:
    v3d = V3D()
    for R, K in [(2048, 640), (16384, 640)]:
        wq = rng.integers(-128, 128, size=(R, K), dtype=np.int8)
        sc = (rng.random((R, K // 32)) * 0.02 + 1e-4).astype(np.float32)
        m = F.QpuFused(drv, wq, sc, v3d)
        ts = []
        for _ in range(10):
            xq, xd = F.quantize(rng.standard_normal(K).astype(np.float32))
            ts.append(m.run(xq, xd)[2])
        print(f"SF={F.SF} ({len(assemble(F.fused)) // 8} instr) {R}x{K}: {np.median(ts) * 1e3:.3f} ms")
        del m
