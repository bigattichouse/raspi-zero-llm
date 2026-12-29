"""E50e: IEEE fp32 multiply and add (round to nearest even) on the QPUs, from integer operations.

The same sequence as softfloat.py, emitted as QPU code through a small wrapper (`Ops`) that keeps
the encoding rules: large constants go through r3 (ldi), shift amounts 16..31 become the small
immediates n - 32 (shifts use the low 5 bits), two operands from the same register file are split
through r3, and a register-file write is never read by the next instruction. Correct first; no
dual issue yet.

The test kernel streams pairs (a, b), computes fmul, fadd and their flags, and the host compares
every lane with numpy float32 (and with softfloat.py's flags).
Run as root: sudo ~/qv/bin/python qpu_softfloat.py [vectors]
"""
import sys
import time

import numpy as np

from videocore.assembler import assemble, qpu
from videocore.driver import Driver

import softfloat as ref

SIGN, MANT = 0x80000000, 0x7fffff


class Ops:
    """Emit one ALU instruction per call, keeping the QPU's operand rules."""

    def __init__(self, g=None, consts=None):
        self.g = g if g is not None else globals()   # the kernel module's names (py-videocore injects them there)
        self.last_w = None    # register-file register written by the previous instruction
        self.consts = consts or {'A': {}, 'B': {}}   # value -> register holding it, per register file

    @staticmethod
    def kind(x):
        if isinstance(x, int):
            return 'imm' if -16 <= x <= 15 else 'lit'
        n = x.name
        if n.startswith('ra'):
            return 'A'
        if n.startswith('rb'):
            return 'B'
        return 'acc'

    def _note(self, dst):
        self.last_w = dst.name if self.kind(dst) in ('A', 'B') else None

    def __call__(self, name, dst, a, b=None, cond='always', sf=False):
        if name in ('shl', 'shr', 'asr') and isinstance(b, int) and 16 <= b <= 31:
            b = b - 32
        ops = [a] if b is None else [a, b]
        for i, x in enumerate(ops):               # a literal kept in a register: the file that does not clash
            if self.kind(x) == 'lit':
                other = self.kind(ops[1 - i]) if len(ops) == 2 else None
                for f in (('A', 'B') if other == 'B' or other == 'imm' else ('B', 'A')):
                    if x in self.consts[f]:
                        ops[i] = self.consts[f][x]
                        break
        lits = [i for i, x in enumerate(ops) if self.kind(x) == 'lit']
        assert len(lits) <= 1, (name, ops)
        if lits:
            i = lits[0]
            self.g['ldi'](self.g['r3'], ops[i] if ops[i] < 2**31 else ops[i] - 2**32)
            self.last_w = None
            ops[i] = self.g['r3']
        if len(ops) == 2:
            ka, kb = self.kind(ops[0]), self.kind(ops[1])
            clash = (ka == kb and ka in ('A', 'B') and ops[0].name != ops[1].name) or \
                    ('B' in (ka, kb) and 'imm' in (ka, kb))
            if clash:
                assert not lits, (name, ops)
                j = 1 if kb in ('A', 'B') else 0
                self.mov(self.g['r3'], ops[j])
                ops[j] = self.g['r3']
        if self.last_w and any(not isinstance(x, int) and x.name == self.last_w for x in ops):
            self.g['nop']()
        fn = self.g[name]
        if name == 'imul24':
            fn(dst, *ops, cond=cond)
        elif len(ops) == 1:
            fn(dst, ops[0], cond=cond, set_flags=sf)
        else:
            fn(dst, ops[0], ops[1], cond=cond, set_flags=sf)
        self._note(dst)

    def mov(self, dst, src, cond='always', sf=False):
        if self.kind(src) == 'lit':
            self.g['ldi'](dst, src if src < 2**31 else src - 2**32, cond=cond)
            self._note(dst)
            return
        if self.last_w and not isinstance(src, int) and src.name == self.last_w:
            self.g['nop']()
        self.g['mov'](dst, src, cond=cond, set_flags=sf)
        self._note(dst)

    def test(self, a, b=0):
        """Set the flags from a - b (Z: equal, N: a < b, values under 2^31)."""
        self('isub', self.g['null'], a, b, sf=True)


def flag_special(o, e, x, mant_src, FLAG, T):
    """FLAG = 1 where exponent e is 255, or e is 0 with a nonzero mantissa (denormal)."""
    o.test(e, 255)
    o.mov(FLAG, 1, cond='zs')
    o.mov(T, 0)
    o.test(e, 0)
    o('band', T, mant_src, MANT, cond='zs')
    o.test(T, 0)
    o.mov(FLAG, 1, cond='zc')


def flag_range(o, E, RF):
    """RF = 1 where the exponent E (signed) is <= 0 or >= 255."""
    o.mov(RF, 0)
    o.test(E, 1)
    o.mov(RF, 1, cond='ns')
    o.test(E, 255)
    o.mov(RF, 1, cond='nc')


def emit_fmul(o, A, B, OUT, FLAG, t, check_inputs=True):
    s, ea, eb, ma, mb, ah, al, bh, bl, hi, mid, x, L, H, top, sh, m, r_, stb, E, RF = t[:21]
    o.mov(FLAG, 0)
    o('bxor', s, A, B)
    o('band', s, s, SIGN)
    o('shr', ea, A, 23)
    o('band', ea, ea, 255)
    o('shr', eb, B, 23)
    o('band', eb, eb, 255)
    if check_inputs:
        flag_special(o, ea, x, A, FLAG, x)
        flag_special(o, eb, x, B, FLAG, x)
    o('band', ma, A, MANT)
    o('bor', ma, ma, 0x800000)
    o('band', mb, B, MANT)
    o('bor', mb, mb, 0x800000)
    o('shr', ah, ma, 12)
    o('band', al, ma, 0xfff)
    o('shr', bh, mb, 12)
    o('band', bl, mb, 0xfff)
    o('imul24', hi, ah, bh)
    o('imul24', mid, ah, bl)
    o('imul24', x, al, bh)
    o('iadd', mid, mid, x)
    o('imul24', x, al, bl)                 # lo
    o('band', L, mid, 0xfff)
    o('shl', L, L, 12)
    o('iadd', L, L, x)
    o('shr', H, mid, 12)
    o('iadd', H, H, hi)
    o('shr', x, L, 24)
    o('iadd', H, H, x)
    o('band', L, L, 0xffffff)              # L24
    o('shr', top, H, 23)
    o('isub', sh, 1, top)
    o('shl', m, H, sh)
    o('isub', x, -8, sh)                   # (-8 - sh) & 31 = 24 - sh
    o('shr', x, L, x)
    o('bor', m, m, x)
    o('isub', x, -9, sh)                   # 23 - sh
    o('shr', r_, L, x)
    o('band', r_, r_, 1)
    o('iadd', x, sh, 9)
    o('shl', x, L, x)
    o.mov(stb, 0)
    o.test(x, 0)
    o.mov(stb, 1, cond='zc')
    o('iadd', E, ea, eb)
    o('iadd', E, E, top)
    o('isub', E, E, 127)
    o('band', x, m, 1)                     # round to nearest even
    o('bor', x, x, stb)
    o('band', x, x, r_)
    o('iadd', m, m, x)
    o('shr', x, m, 24)
    o('shr', m, m, x)
    o('iadd', E, E, x)
    flag_range(o, E, RF)
    o('shl', OUT, E, 23)
    o('band', x, m, MANT)
    o('bor', OUT, OUT, x)
    o('bor', OUT, OUT, s)
    for e in (ea, eb):                     # a zero operand: a signed zero, no range flag
        o.test(e, 0)
        o.mov(OUT, s, cond='zs')
        o.mov(RF, 0, cond='zs')
    o('bor', FLAG, FLAG, RF)


def emit_fadd(o, A, B, OUT, FLAG, t, check_inputs=True):
    a, b, absa, absb, ea, eb, MA, MB, d, x, stk, S, E, lz, m, RF, y = t[:17]
    o.mov(FLAG, 0)
    o.mov(a, A)
    o.mov(b, B)
    o('band', absa, A, 0x7fffffff)
    o('band', absb, B, 0x7fffffff)
    o.test(absa, absb)                     # a = the larger magnitude
    o.mov(a, B, cond='ns')
    o.mov(b, A, cond='ns')
    o('band', absa, a, 0x7fffffff)
    o('band', absb, b, 0x7fffffff)
    o('shr', ea, a, 23)
    o('band', ea, ea, 255)
    o('shr', eb, b, 23)
    o('band', eb, eb, 255)
    if check_inputs:
        flag_special(o, ea, x, a, FLAG, x)
        flag_special(o, eb, x, b, FLAG, x)
    o('band', MA, a, MANT)
    o('bor', MA, MA, 0x800000)
    o('shl', MA, MA, 5)
    o('band', MB, b, MANT)
    o('bor', MB, MB, 0x800000)
    o('shl', MB, MB, 5)
    o('isub', d, ea, eb)
    o('imin', d, d, 31)
    o('shl', x, 1, d)                      # sticky: the bits of MB shifted out
    o('isub', x, x, 1)
    o('band', x, x, MB)
    o.mov(stk, 0)
    o.test(x, 0)
    o.mov(stk, 1, cond='zc')
    o('shr', MB, MB, d)
    o('bor', MB, MB, stk)
    o('bxor', x, a, b)
    o('band', x, x, SIGN)
    o.test(x, 0)                           # Z: same sign
    o('iadd', S, MA, MB, cond='zs')
    o('isub', S, MA, MB, cond='zc')
    o.mov(E, ea)
    o('shr', x, S, 29)                     # carry out of a same-sign sum
    o('iadd', E, E, x)
    o.test(x, 0)
    o('band', y, S, 1, cond='zc')
    o('shr', S, S, 1, cond='zc')
    o('bor', S, S, y, cond='zc')
    o('clz', lz, S)
    o('isub', lz, lz, 3)
    o.test(S, 0)
    o.mov(lz, 0, cond='zs')
    o('shl', S, S, lz)
    o('isub', E, E, lz)
    o('shr', m, S, 5)
    o('band', x, S, 31)                    # round: up when low + (m & 1) >= 17
    o('band', y, m, 1)
    o('iadd', x, x, y)
    o('iadd', x, x, 15)
    o('shr', x, x, 5)
    o('iadd', m, m, x)
    o('shr', x, m, 24)
    o('shr', m, m, x)
    o('iadd', E, E, x)
    flag_range(o, E, RF)
    o('shl', OUT, E, 23)
    o('band', x, m, MANT)
    o('bor', OUT, OUT, x)
    o('band', x, a, SIGN)
    o('bor', OUT, OUT, x)
    o.test(S, 0)                           # x + (-x) = +0
    o.mov(OUT, 0, cond='zs')
    o.mov(RF, 0, cond='zs')
    o.test(absb, 0)                        # a + 0 = a
    o.mov(OUT, a, cond='zs')
    o.mov(RF, 0, cond='zs')
    o('band', x, a, b)                     # both zero: +0 unless both are -0
    o.test(absa, 0)
    o.mov(OUT, x, cond='zs')
    o('bor', FLAG, FLAG, RF)


def temps():
    """Scratch registers for the two sequences: alternate files so pairs rarely clash."""
    return [ra10, rb10, ra11, rb11, ra12, rb12, ra13, rb13, ra14, rb14, ra15, rb15,
            ra16, rb16, ra17, rb17, ra18, rb18, ra19, rb19, ra20, rb20, ra21, rb21]


CONST_B = [0x80000000, MANT, 0x800000, 0xfff, 0xffffff, 0x7fffffff, 255, 127, 31]
CONST_A = [MANT, 0x800000, 0xfff, 255, 0x80000000]


def load_consts(g, regs_a, regs_b):
    """ldi the constants once; returns the map for Ops(consts=...)."""
    m = {'A': {}, 'B': {}}
    for f, vals, regs in (('A', CONST_A, regs_a), ('B', CONST_B, regs_b)):
        for v, r in zip(vals, regs):
            g['ldi'](r, v if v < 2**31 else v - 2**32)
            m[f][v] = r
    return m


def fast_temps(g):
    """For the fused kernel: x (and fadd's y) in accumulators r1, r2; the rest in ra12-22 / rb12-22."""
    fm = [g[n] for n in ('ra12 rb12 ra13 rb13 ra14 rb14 ra15 rb15 ra16 rb16 ra17').split()] + [g['r1']] + \
         [g[n] for n in ('rb17 ra18 rb18 ra19 rb19 ra20 rb20 ra21 rb21').split()]
    fa = [g[n] for n in ('ra12 rb12 ra13 rb13 ra14 rb14 ra15 rb15 ra16').split()] + [g['r1']] + \
         [g[n] for n in ('rb16 ra17 rb17 ra18 rb18 ra19').split()] + [g['r2']]
    return fm, fa


@qpu
def test_kernel(asm):
    consts = load_consts(globals(), [ra0, ra23, ra24, ra30, ra31],
                         [rb0, rb2, rb3, rb8, rb9, rb23, rb24, rb30, rb31])
    o = Ops(globals(), consts)
    fm, fa = fast_temps(globals())
    mov(tmu_noswap, 1)
    mov(ra1, uniform)       # a
    mov(ra2, uniform)       # b
    mov(ra3, uniform)       # out (4 rows of 16 per vector: fmul, flag, fadd, flag)
    mov(ra4, uniform)       # vectors
    imul24(r1, element_number, 4)
    iadd(ra1, ra1, r1, set_flags=False)
    iadd(ra2, ra2, r1, set_flags=False)
    L.loop
    mov(tmu0_s, ra1)
    nop(sig='load tmu0')
    mov(ra5, r4)
    mov(tmu0_s, ra2)
    nop(sig='load tmu0')
    mov(rb5, r4)
    o.last_w = 'rb5'
    emit_fmul(o, ra5, rb5, ra6, rb6, fm)
    emit_fadd(o, ra5, rb5, ra7, rb7, fa)
    mutex_acquire()
    setup_vpm_write()
    mov(vpm, ra6)
    mov(vpm, rb6)
    mov(vpm, ra7)
    mov(vpm, rb7)
    setup_dma_store(nrows=4)
    start_dma_store(ra3)
    wait_dma_store()
    mutex_release()
    ldi(r1, 64)
    iadd(ra1, ra1, r1, set_flags=False)
    iadd(ra2, ra2, r1, set_flags=False)
    ldi(r1, 256)
    iadd(ra3, ra3, r1, set_flags=False)
    nop()
    isub(ra4, ra4, 1)
    jzc(L.loop)
    nop()
    nop()
    nop()
    exit()


def main():
    nvec = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
    n = nvec * 16
    rng = np.random.default_rng(11)
    with Driver() as drv:
        code = drv.program(test_kernel)
        print(f"kernel: {len(assemble(test_kernel)) // 8} instructions")
        bad = 0
        with np.errstate(all='ignore'):
            for label, (a, b) in ref.cases(rng, n).items():
                pad = -a.size % 16                     # whole vectors
                a, b = np.r_[a, a[:pad]], np.r_[b, b[:pad]]
                A = drv.copy(a.view(np.uint32))
                B = drv.copy(b.view(np.uint32))
                out = drv.alloc((a.size // 16, 4, 16), 'uint32')
                t0 = time.time()
                drv.execute(n_threads=1, program=code, uniforms=[A.address, B.address, out.address, a.size // 16])
                dt = time.time() - t0
                o = np.array(out)
                for k, (op, fn) in enumerate([('fmul', ref.fmul), ('fadd', ref.fadd)]):
                    got = o[:, 2 * k, :].reshape(-1)
                    gflag = o[:, 2 * k + 1, :].reshape(-1) != 0
                    want, wflag = fn(a.view(np.uint32), b.view(np.uint32))
                    wrong = int(((got != want) & ~wflag).sum())
                    fl = int((gflag != wflag).sum())
                    bad += wrong + fl
                    msg = f"{op} {label:36s} {a.size:8d}: {wrong} differ from softfloat.py, {fl} flags differ"
                    if wrong:
                        i = np.flatnonzero((got != want) & ~wflag)[0]
                        msg += f"; e.g. {a[i]!r} {b[i]!r}: got {got[i]:#010x} want {want[i]:#010x}"
                    print(msg)
                print(f"   ({dt * 1e3:.1f} ms for {a.size} pairs, one QPU)")
        print('QPU SOFT FLOAT EXACT' if bad == 0 else f'{bad} MISMATCHES')


if __name__ == '__main__':
    main()
