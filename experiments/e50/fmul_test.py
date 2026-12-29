"""E50d tiny test: are the QPU's fmul, fadd and itof correctly rounded (as the ARM's VFP)?"""
import numpy as np
from videocore.assembler import qpu
from videocore.driver import Driver

N = 16 * 64   # 64 vectors

@qpu
def ops(asm):
    mov(r0, uniform)   # a
    mov(r1, uniform)   # b
    mov(r2, uniform)   # out
    mov(r3, uniform)   # count
    imul24(ra1, element_number, 4)
    nop()
    iadd(r0, r0, ra1, set_flags=False)
    iadd(r1, r1, ra1, set_flags=False)
    L.loop
    mov(tmu0_s, r0)
    nop(sig='load tmu0')
    mov(ra2, r4)
    mov(tmu0_s, r1)
    nop(sig='load tmu0')
    mov(rb2, r4)
    nop()
    fmul(ra3, ra2, rb2)          # a * b
    fadd(ra4, ra2, rb2)          # a + b
    itof(ra5, ra2)               # a's bits as an integer -> float
    mutex_acquire()
    setup_vpm_write()
    mov(vpm, ra3)
    mov(vpm, ra4)
    mov(vpm, ra5)
    setup_dma_store(nrows=3)
    start_dma_store(r2)
    wait_dma_store()
    mutex_release()
    ldi(rb5, 64)
    ldi(rb6, 192)
    iadd(r0, r0, rb5, set_flags=False)
    iadd(r1, r1, rb5, set_flags=False)
    iadd(r2, r2, rb6, set_flags=False)
    isub(r3, r3, 1)
    jzc(L.loop)
    nop()
    nop()
    nop()
    exit()

rng = np.random.default_rng(5)
with Driver() as drv:
    code = drv.program(ops)
    for name, a, b, ia in [
        ("scale-like x act-scale-like", (rng.random(N) * 0.05 + 1e-4).astype(np.float32), (rng.random(N) * 0.1 + 1e-3).astype(np.float32), None),
        ("wide range, mixed sign", (rng.standard_normal(N) * 10.0 ** rng.integers(-6, 6, N)).astype(np.float32),
         (rng.standard_normal(N) * 10.0 ** rng.integers(-6, 6, N)).astype(np.float32), None),
        ("product x block-integer", (rng.random(N) * 1e-3).astype(np.float32), rng.integers(-2**21, 2**21, N).astype(np.float32), None),
        ("itof of block integers", rng.integers(-2**22, 2**22, N).astype(np.int32).view(np.float32), np.ones(N, np.float32), True)]:
        A = drv.copy(a); B = drv.copy(b); out = drv.alloc((N // 16, 3, 16), 'float32')
        drv.execute(n_threads=1, program=code, uniforms=[A.address, B.address, out.address, N // 16])
        o = np.array(out)
        if ia:
            want = a.view(np.int32).astype(np.float32)
            got = o[:, 2, :].reshape(-1)
            print(f"{name}: itof {int((got != want).sum())}/{N} differ")
            continue
        mul = o[:, 0, :].reshape(-1); add = o[:, 1, :].reshape(-1)
        wm, wa = a * b, a + b
        dm = np.abs(mul.view(np.int32).astype(np.int64) - wm.view(np.int32).astype(np.int64))
        da = np.abs(add.view(np.int32).astype(np.int64) - wa.view(np.int32).astype(np.int64))
        print(f"{name}: fmul {int((mul != wm).sum())}/{N} differ (max {dm.max()} ulp); "
              f"fadd {int((add != wa).sum())}/{N} differ (max {da.max()} ulp)")
