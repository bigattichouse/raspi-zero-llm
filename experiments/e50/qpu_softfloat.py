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
    """Emit ALU instructions keeping the QPU's operand rules. Between begin() and end() the
    operations are recorded, then emitted in an order that respects every dependency (registers,
    flags, conditional writes) and avoids reading a register-file value in the instruction right
    after the one that wrote it, so that a nop is needed only when nothing else is ready (E50j)."""

    def __init__(self, g=None, consts=None):
        self.g = g if g is not None else globals()   # the kernel module's names (py-videocore injects them there)
        self._lw = set()      # register-file registers written by the previous instruction
        self.consts = consts or {'A': {}, 'B': {}}   # value -> register holding it, per register file
        self.buf = None
        self.nops = 0
        self.pairs = 0

    @property
    def last_w(self):
        return self._lw

    @last_w.setter
    def last_w(self, v):
        self._lw = set() if v is None else ({v} if isinstance(v, str) else set(v))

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

    def _hazard(self, xs):
        return any(not isinstance(x, int) and x is not None and x.name in self._lw for x in xs)

    def _prep(self, name, a, b):
        """Operands after the constant-register substitution: (ops, literal index, clash index)."""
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
        lit = lits[0] if lits else None
        clash = None
        if len(ops) == 2 and lit is None:
            ka, kb = self.kind(ops[0]), self.kind(ops[1])
            if (ka == kb and ka in ('A', 'B') and ops[0].name != ops[1].name) or \
                    ('B' in (ka, kb) and 'imm' in (ka, kb)):
                clash = 1 if kb in ('A', 'B') else 0
        return ops, lit, clash

    @staticmethod
    def _regs(xs):
        return {x.name for x in xs if not isinstance(x, int) and x.name != 'null'}

    def _info(self, op):
        """(reads, writes, first-instruction reads, sets flags, reads flags) of a recorded op."""
        if op[0] == 'alu':
            _, name, dst, a, b, cond, sf = op
            ops, lit, clash = self._prep(name, a, b)
            reads = self._regs(ops)
            first = set() if lit is not None else (self._regs([ops[clash]]) if clash is not None else reads)
        else:
            _, dst, src, cond, sf = op
            reads = self._regs([src])
            first = set() if self.kind(src) == 'lit' else reads
        writes = self._regs([dst])
        if cond != 'always':
            reads = reads | writes                # a conditional write keeps the old value
        return reads, writes, first, sf, cond != 'always'

    def __call__(self, name, dst, a, b=None, cond='always', sf=False):
        if self.buf is not None:
            self.buf.append(('alu', name, dst, a, b, cond, sf))
            return
        ops, lit, clash = self._prep(name, a, b)
        if lit is not None:
            i = lit
            self.g['ldi'](self.g['r3'], ops[i] if ops[i] < 2**31 else ops[i] - 2**32)
            self.last_w = None
            ops[i] = self.g['r3']
        if clash is not None:
            self._mov_now(self.g['r3'], ops[clash])
            ops[clash] = self.g['r3']
        if self._hazard(ops):
            self.g['nop']()
            self.nops += 1
        fn = self.g[name]
        if name == 'imul24':
            fn(dst, *ops, cond=cond)
        elif len(ops) == 1:
            fn(dst, ops[0], cond=cond, set_flags=sf)
        else:
            fn(dst, ops[0], ops[1], cond=cond, set_flags=sf)
        self._note(dst)

    def _mov_now(self, dst, src, cond='always', sf=False):
        if self.kind(src) == 'lit':
            self.g['ldi'](dst, src if src < 2**31 else src - 2**32, cond=cond)
            self._note(dst)
            return
        if self._hazard([src]):
            self.g['nop']()
            self.nops += 1
        self.g['mov'](dst, src, cond=cond, set_flags=sf)
        self._note(dst)

    def mov(self, dst, src, cond='always', sf=False):
        if self.buf is not None:
            self.buf.append(('mov', dst, src, cond, sf))
            return
        self._mov_now(dst, src, cond, sf)

    def test(self, a, b=0):
        """Set the flags from a - b (Z: equal, N: a < b, values under 2^31)."""
        self('isub', self.g['null'], a, b, sf=True)

    # ---- dual issue: an add-pipe op and a mul-pipe op (imul24, or a plain move) in one instruction ----
    @staticmethod
    def _is_add(op):
        return not (op[0] == 'alu' and op[1] == 'imul24')

    def _simple(self, op):
        """The op's operands if it needs no extra instruction (no literal load, no clash move)."""
        if op[0] == 'alu':
            _, name, dst, a, b, cond, sf = op
            ops, lit, clash = self._prep(name, a, b)
            return None if lit is not None or clash is not None else ops
        _, dst, src, cond, sf = op
        return None if self.kind(src) == 'lit' else [src]

    def _mul_ok(self, op):
        if op[0] == 'alu':
            return op[1] == 'imul24' and op[6] is False
        return op[4] is False and op[1].name != 'null'

    def _mate(self, ops, info, pick, ready):
        a_op = ops[pick]
        cands = [j for j in ready if j != pick]
        for j in cands:
            m_op = ops[j]
            if self._is_add(a_op):
                if not self._mul_ok(m_op):
                    continue
                add, mul = a_op, m_op
            else:
                if not self._is_add(m_op) or m_op[0] == 'alu' and m_op[1] == 'imul24':
                    continue
                add, mul = m_op, a_op
                if not self._mul_ok(mul):
                    continue
            oa, om = self._simple(add), self._simple(mul)
            if oa is None or om is None:
                continue
            if self._hazard(oa) or self._hazard(om):
                continue
            ra, wa = info[pick][0], info[pick][1]
            rm, wm = info[j][0], info[j][1]
            if (wa & wm) or (wa & rm) or (wm & ra):   # independent, so either order is right
                continue
            regs = [x for x in oa + om if not isinstance(x, int)]
            A = {x.name for x in regs if self.kind(x) == 'A'}
            B = {x.name for x in regs if self.kind(x) == 'B'}
            imms = {x for x in oa + om if isinstance(x, int)}
            if len(A) > 1 or len(B) + len(imms) > 1:
                continue
            dadd = add[2] if add[0] == 'alu' else add[1]
            dmul = mul[2] if mul[0] == 'alu' else mul[1]
            if dadd.name == dmul.name or (self.kind(dadd) in ('A', 'B') and self.kind(dadd) == self.kind(dmul)):
                continue
            return j
        return None

    def _emit_pair(self, add, mul):
        g = self.g
        if add[0] == 'alu':
            _, name, dst, a, b, cond, sf = add
            ops, _, _ = self._prep(name, a, b)
            if len(ops) == 1:
                ins = g[name](dst, ops[0], cond=cond, set_flags=sf)
            else:
                ins = g[name](dst, ops[0], ops[1], cond=cond, set_flags=sf)
            dadd = dst
        else:
            _, dst, src, cond, sf = add
            ins = g['mov'](dst, src, cond=cond, set_flags=sf)
            dadd = dst
        if mul[0] == 'alu':
            _, name, dst, a, b, cond, sf = mul
            ops, _, _ = self._prep(name, a, b)
            ins.imul24(dst, ops[0], ops[1], cond=cond)
        else:
            _, dst, src, cond, sf = mul
            ins.mov(dst, src, cond=cond)
        self.pairs += 1
        self.last_w = [d.name for d in (dadd, dst) if self.kind(d) in ('A', 'B')]

    def begin(self, pool=None):
        """pool: scratch registers end() may rename (each to another of the pool), so that two
        operands of one instruction come from different register files (no move through r3)."""
        self.buf = []
        self.pool = list({r.name: r for r in (pool or [])}.values())   # each register once

    def _assign_files(self, ops):
        pool = {r.name: r for r in self.pool}
        temps = sorted({x.name for op in ops for x in (op[2:5] if op[0] == 'alu' else op[1:3])
                        if not isinstance(x, int) and x is not None and x.name in pool})
        if not temps:
            return ops
        cons = []   # (temp, temp or None, file the temp must not be in (when the other is fixed))
        for op in ops:
            if op[0] != 'alu' or op[4] is None:
                continue
            _, name, dst, a, b, cond, sf = op
            if name in ('shl', 'shr', 'asr') and isinstance(b, int) and 16 <= b <= 31:
                b = b - 32
            xs = [a, b]
            for i in (0, 1):
                x, y = xs[i], xs[1 - i]
                if isinstance(x, int) or x.name not in pool:
                    continue
                if isinstance(y, int):
                    if -16 <= y <= 15:
                        cons.append((x.name, None, 'B'))          # a small immediate takes the B port
                    else:
                        inA, inB = y in self.consts['A'], y in self.consts['B']
                        if inA != inB:
                            cons.append((x.name, None, 'A' if inA else 'B'))
                elif y.name in pool:
                    if i == 0 and y.name != x.name:
                        cons.append((x.name, y.name, None))
                elif self.kind(y) in ('A', 'B'):
                    cons.append((x.name, None, self.kind(y)))
        capA = sum(1 for r in self.pool if r.name.startswith('ra'))
        capB = len(self.pool) - capA
        side = {t: ('A' if pool[t].name.startswith('ra') else 'B') for t in temps}

        def cost():
            n = 0
            for x, y, nf in cons:
                n += (side[x] == nf) if y is None else (side[x] == side[y])
            return n
        best = cost()
        for _ in range(30):                       # local search: move one temp, or swap an A and a B
            improved = False
            for t in temps:
                other = 'B' if side[t] == 'A' else 'A'
                if sum(1 for v in side.values() if v == other) < (capB if other == 'B' else capA):
                    side[t] = other
                    c = cost()
                    if c < best:
                        best, improved = c, True
                    else:
                        side[t] = 'B' if other == 'A' else 'A'
            for t in temps:
                for u in temps:
                    if side[t] == 'A' and side[u] == 'B':
                        side[t], side[u] = 'B', 'A'
                        c = cost()
                        if c < best:
                            best, improved = c, True
                        else:
                            side[t], side[u] = 'A', 'B'
            if not improved:
                break
        self.clashes_left = best
        freeA = [r for r in self.pool if r.name.startswith('ra')]
        freeB = [r for r in self.pool if r.name.startswith('rb')]
        ren = {t: (freeA if side[t] == 'A' else freeB).pop(0) for t in temps}
        assert len({r.name for r in ren.values()}) == len(ren), 'register renaming is not one-to-one'

        def rn(x):
            return ren.get(x.name, x) if x is not None and not isinstance(x, int) else x
        out = []
        for op in ops:
            if op[0] == 'alu':
                _, name, dst, a, b, cond, sf = op
                out.append(('alu', name, rn(dst), rn(a), rn(b), cond, sf))
            else:
                _, dst, src, cond, sf = op
                out.append(('mov', rn(dst), rn(src), cond, sf))
        return out

    def end(self):
        ops, self.buf = self.buf, None
        ops = self._assign_files(ops)
        info = [self._info(op) for op in ops]
        n = len(ops)
        deps = [set() for _ in range(n)]
        for j in range(n):
            rj, wj, _, sfj, cj = info[j]
            for i in range(j):
                ri, wi, _, sfi, ci = info[i]
                if (rj & wi) or (wj & ri) or (wj & wi) or (sfi and (cj or sfj)) or (sfj and ci):
                    deps[j].add(i)
        done = set()
        while len(done) < n:
            ready = [j for j in range(n) if j not in done and deps[j] <= done]
            pick = next((j for j in ready if not (self._lw & info[j][2])), ready[0])
            op = ops[pick]
            mate = self._mate(ops, info, pick, ready)
            if mate is not None:
                self._emit_pair(ops[pick], ops[mate]) if self._is_add(ops[pick]) else self._emit_pair(ops[mate], ops[pick])
                done.add(pick)
                done.add(mate)
                continue
            if op[0] == 'alu':
                _, name, dst, a, b, cond, sf = op
                self(name, dst, a, b, cond, sf)
            else:
                _, dst, src, cond, sf = op
                self._mov_now(dst, src, cond, sf)
            done.add(pick)


def flag_special(o, e, x, mant_src, FLAG, T):
    """FLAG = 1 where exponent e is 255, or e is 0 with a nonzero mantissa (denormal)."""
    o.test(e, 255)
    o.mov(FLAG, 256, cond='zs')
    o.mov(T, 0)
    o.test(e, 0)
    o('band', T, mant_src, MANT, cond='zs')
    o.test(T, 0)
    o.mov(FLAG, 256, cond='zc')


def flag_range(o, E, RF, x):
    """RF >> 8 nonzero where the exponent E (signed) is <= 0 or >= 255: (E - 1) | (E + 1) has a bit
    at 8 or above exactly then (for E in [1, 254] both are in [0, 255]). 3 instructions, no flags
    (E51k). A row's flag is "bits above 7 set"; x is a scratch register."""
    o('isub', x, E, 1)
    o('iadd', RF, E, 1)
    o('bor', RF, RF, x)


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
    flag_range(o, E, RF, x)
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
    flag_range(o, E, RF, x)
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


def emit_fmul_short(o, A, B, OUT, FLAG, t):
    """A * B when both have at most 11 significant bits (the low 13 mantissa bits zero): an fp16
    scale times q3pi's activation scale (rounded to fp16 precision). Their 22-bit product fits fp32's
    24 bits, so it is exact: one mul24, an exponent add and a 1-bit normalization, no rounding (E51b).
    Zero gives a signed zero; an out-of-range exponent sets FLAG. Inputs zero or normal (checked)."""
    s, ea, eb, ma, mb, P, top, E, RF = t[:9]
    o('bxor', s, A, B)
    o('band', s, s, SIGN)
    o('shr', ea, A, 23)
    o('band', ea, ea, 255)
    o('shr', eb, B, 23)
    o('band', eb, eb, 255)
    o('band', ma, A, MANT)
    o('bor', ma, ma, 0x800000)
    o('shr', ma, ma, 13)                   # 11 bits, [2^10, 2^11)
    o('band', mb, B, MANT)
    o('bor', mb, mb, 0x800000)
    o('shr', mb, mb, 13)
    o('imul24', P, ma, mb)                 # [2^20, 2^22), exact
    o('shr', top, P, 21)                   # 1 when the product is in [2^21, 2^22)
    o('iadd', E, ea, eb)
    o('iadd', E, E, top)
    o('isub', E, E, 127)
    o('isub', ma, 3, top)                  # shift to bit 23: 3, or 2 when top
    o('shl', P, P, ma)
    flag_range(o, E, RF, ma)
    o('shl', OUT, E, 23)
    o('band', P, P, MANT)
    o('bor', OUT, OUT, P)
    o('bor', OUT, OUT, s)
    for e in (ea, eb):                     # a zero operand: a signed zero, no range flag
        o.test(e, 0)
        o.mov(OUT, s, cond='zs')
        o.mov(RF, 0, cond='zs')
    o.mov(FLAG, RF)


def emit_e52_block(o, F, X, S, accL, accH, dmax, t, split=None):
    """E52: add one block's exact term to a 64-bit two's-complement row sum.
    F = m_f << 21 | sign_f << 20 | ef << 12 (the scale's 11-bit integer and exponent offset),
    X = m_x << 21 | ex (xd's 11-bit integer and exponent offset; xd >= 0), S = the block integer
    (|S| < 2^19). term = (-1)^(sign) * m_f * m_x * |S| * 2^(ef + ex): an integer of at most 41 bits
    shifted by d = ef + ex <= 15 (a larger d is caught by dmax at the row's end). The QPU's add and
    subtract set C (carry / borrow), so 64-bit arithmetic is a few instructions."""
    mf, mx, P, ef, d, sf_, sx, sa, sn, sl, sh, A, B, lo, hi, x, y = t[:17]
    o('shr', mf, F, 21)
    o('shr', mx, X, 21)
    o('imul24', P, mf, mx)                 # < 2^22, exact
    o('shr', ef, F, 12)
    o('band', ef, ef, 255)
    o('band', d, X, 255)
    o('iadd', d, d, ef)                    # the term's exponent offset
    o('imax', dmax, dmax, d)
    o('shr', sf_, F, 20)
    o('band', sf_, sf_, 1)                 # the scale's sign
    o('asr', sx, S, 31)
    o('bxor', sa, S, sx)
    o('isub', sa, sa, sx)                  # |S|
    o('band', sn, sx, 1)
    o('bxor', sn, sn, sf_)                 # 1: a negative term
    o('shl', sl, sa, 22)
    o('shr', sl, sl, 22)                   # |S| & 1023
    o('shr', sh, sa, 10)
    o('imul24', A, P, sh)                  # < 2^31
    o('imul24', B, P, sl)                  # < 2^32
    o('shl', x, A, 10)
    o('iadd', lo, B, x, sf=True)           # Q = A * 2^10 + B: the low word, C = carry
    o('shr', hi, A, 22)
    o('iadd', hi, hi, 1, cond='cs')
    o('shl', x, hi, d)                     # Q << d (d <= 15): (hi, lo) shifted left
    o('shr', y, lo, 1)
    o('isub', sh, 31, d)
    o('shr', y, y, sh)                     # (lo >> 1) >> (31 - d): the bits that move into hi
    o('bor', hi, x, y)
    o('shl', lo, lo, d)
    o('isub', x, 0, lo, sf=True)           # the negated term: 0 - (hi, lo)
    o('isub', y, 0, hi)
    o('isub', y, y, 1, cond='cs')
    o.test(sn, 0)
    o.mov(lo, x, cond='zc')
    o.mov(hi, y, cond='zc')
    if split is not None:                  # E60: bit 8 of X puts the term in the second sum
        acc2L, acc2H = split
        o('shr', mf, X, 8)
        o('band', mf, mf, 1)
        o('isub', mx, 0, mf)               # all ones: the second sum
        o('band', A, lo, mx)
        o('band', B, hi, mx)
        o('bxor', lo, lo, A)               # what is left for the first sum (0 or the term)
        o('bxor', hi, hi, B)
        o('iadd', acc2L, acc2L, A, sf=True)
        o('iadd', acc2H, acc2H, B)
        o('iadd', acc2H, acc2H, 1, cond='cs')
    o('iadd', accL, accL, lo, sf=True)     # the row sum += term (64 bits)
    o('iadd', accH, accH, hi)
    o('iadd', accH, accH, 1, cond='cs')


def emit_e52_round(o, accL, accH, dmax, BR, BX, t):
    """E52: the row's 64-bit exact sum times 2^(BR + BX), rounded once to fp32 (nearest, ties to
    even) into accL; dmax becomes the row's flag word (bits above 7: redo the row on the ARM): a
    term shifted by more than 15, or a result that is not a normal number (or zero)."""
    neg, nl, nh, lz, lzl, W, W1, R1, x, u, rest, m, rb, E, RF, base, y = t[:17]
    o('shr', neg, accH, 31)
    o('isub', nl, 0, accL, sf=True)        # |sum|
    o('isub', nh, 0, accH)
    o('isub', nh, nh, 1, cond='cs')
    o.test(neg, 0)
    o.mov(accL, nl, cond='zc')
    o.mov(accH, nh, cond='zc')
    o('clz', lz, accH)
    o('clz', lzl, accL)
    o('iadd', lzl, lzl, 32)
    o.test(accH, 0)
    o.mov(lz, lzl, cond='zs')              # leading zeros of the 64-bit magnitude (64: zero)
    o('shl', W1, accH, lz)
    o('shr', x, accL, 1)
    o('isub', u, 31, lz)
    o('shr', x, x, u)
    o('bor', W1, W1, x)
    o('shl', R1, accL, lz)                 # (for lz >= 32 this is accL << (lz - 32): shifts use 5 bits)
    o.mov(W, R1)
    o.mov(rest, 0)
    o.test(lz, 32)
    o.mov(W, W1, cond='ns')                # the top 32 bits of the normalized magnitude
    o.mov(rest, R1, cond='ns')             # and the bits below them
    o('shr', m, W, 8)                      # 24-bit mantissa
    o('shr', rb, W, 7)
    o('band', rb, rb, 1)                   # round bit
    o('band', x, W, 0x7f)
    o('bor', x, x, rest)                   # sticky (nonzero)
    o.mov(y, 0)
    o.test(x, 0)
    o.mov(y, 1, cond='zc')
    o('band', x, m, 1)
    o('bor', x, x, y)
    o('band', x, x, rb)
    o('iadd', m, m, x)                     # round to nearest, ties to even
    o('shr', x, m, 24)
    o('shr', m, m, x)
    o('iadd', base, BR, BX)
    o('isub', E, base, lz)
    o('iadd', E, E, 190)                   # 63 + 127: the top bit is 2^(63 - lz + base)
    o('iadd', E, E, x)
    flag_range(o, E, RF, y)
    o('shl', accL, E, 23)
    o('band', m, m, MANT)
    o('bor', accL, accL, m)
    o('shl', x, neg, 31)
    o('bor', accL, accL, x)
    o.test(lz, 64)                         # an exact zero: +0, no flag from the exponent
    o.mov(accL, 0, cond='zs')
    o.mov(RF, 0, cond='zs')
    o('shl', dmax, dmax, 4)                # an offset >= 16 sets bits above 7
    o('bor', dmax, dmax, RF)


def temps():
    """Scratch registers for the two sequences: alternate files so pairs rarely clash."""
    return [ra10, rb10, ra11, rb11, ra12, rb12, ra13, rb13, ra14, rb14, ra15, rb15,
            ra16, rb16, ra17, rb17, ra18, rb18, ra19, rb19, ra20, rb20, ra21, rb21]


CONST_B = [0x80000000, MANT, 0x800000, 0xfff, 0xffffff, 0x7fffffff, 255, 127, 31]
CONST_A = [MANT, 0x800000, 255, 0x80000000]   # (0xfff in A cost nothing to drop: ra31 is free for the kernel)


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
    o.begin(pool=[r for r in fm + fa if r.name not in ('r1', 'r2')])
    emit_fmul(o, ra5, rb5, ra6, rb6, fm)
    emit_fadd(o, ra5, rb5, ra7, rb7, fa)
    o.end()
    if o.last_w:
        nop()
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
                    gflag = (o[:, 2 * k + 1, :].reshape(-1) >> 8) != 0   # a flag: bits above 7 (E51k)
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
