"""E50e: IEEE fp32 multiply and add, round to nearest even, from 32-bit integer operations only.

The QPU's own fmul and fadd are not correctly rounded (fmul_test.py: 1 ulp off in about half the
cases), so to keep tokens identical to the ARM's VFP the scale step must be emulated. This file is
the reference: written with operations the QPU has (add, sub, and, or, xor, shifts by 0..31, clz,
mul24 on operands under 2^24, per-lane select by flags), vectorized with numpy uint32 so it checks
millions of cases. qpu_softfloat.py is the same sequence in QPU assembly.

Domain: zeros and normal numbers, in and out. Any denormal, infinity or NaN input, and any result
that would be denormal or overflow, sets the lane's flag; the ARM then recomputes that row.
Run: python3 softfloat.py   (checks against numpy float32)
"""
import numpy as np

U = np.uint32
SIGN, MANT = U(0x80000000), U(0x7fffff)


def shr(a, n):   # QPU shifts use the low 5 bits of the amount
    return (a >> (n & U(31))).astype(U)


def shl(a, n):
    return (a << (n & U(31))).astype(U)


def clz(a):
    out = np.full(a.shape, 32, dtype=U)
    nz = a != 0
    out[nz] = U(31) - np.floor(np.log2(a[nz].astype(np.float64))).astype(U)
    return out


def special(e, m):
    """Inputs outside the domain: exponent 255 (inf, NaN) or a denormal."""
    return (e == 255) | ((e == 0) & (m != 0))


def fmul(A, B):
    A, B = A.astype(U), B.astype(U)
    s = (A ^ B) & SIGN
    ea, eb = (A >> 23) & U(0xff), (B >> 23) & U(0xff)
    flag = special(ea, A & MANT) | special(eb, B & MANT)
    zero = (ea == 0) | (eb == 0)
    ma, mb = (A & MANT) | U(0x800000), (B & MANT) | U(0x800000)
    ah, al, bh, bl = ma >> 12, ma & U(0xfff), mb >> 12, mb & U(0xfff)
    hi = ah * bh                                  # mul24: every operand under 2^12
    mid = ah * bl + al * bh                       # < 2^25
    lo = al * bl
    L = lo + ((mid & U(0xfff)) << 12)             # < 2^25
    L24 = L & U(0xffffff)
    H = hi + (mid >> 12) + (L >> 24)              # the product is H * 2^24 + L24, H < 2^24
    top = H >> 23                                 # 1 when the product is in [2^47, 2^48)
    sh = U(1) - top
    m = shl(H, sh) | shr(L24, U(24) - sh)         # 24-bit mantissa
    r = shr(L24, U(23) - sh) & U(1)               # round bit
    st = shl(L24, U(9) + sh) != 0                 # sticky: the bits below it
    E = (ea + eb + top).astype(np.int64) - 127
    m = m + (r & (st | (m & U(1))).astype(U))     # round to nearest, ties to even
    ovf = m >> 24
    m = m >> ovf
    E = E + ovf
    flag |= ~zero & ((E <= 0) | (E >= 255))
    Ec = np.clip(E, 0, 255).astype(U)
    out = np.where(zero, s, s | (Ec << 23) | (m & MANT)).astype(U)
    return out, flag


G = 5   # guard bits below the 24-bit mantissa (3 are enough; 5 keep the sum under 2^30)


def fadd(A, B):
    A, B = A.astype(U), B.astype(U)
    swap = (B & ~SIGN) > (A & ~SIGN)              # a = the larger magnitude
    A, B = np.where(swap, B, A), np.where(swap, A, B)
    ea, eb = (A >> 23) & U(0xff), (B >> 23) & U(0xff)
    flag = special(ea, A & MANT) | special(eb, B & MANT)
    azero, bzero = (A & ~SIGN) == 0, (B & ~SIGN) == 0
    MA = ((A & MANT) | U(0x800000)) << G          # [2^28, 2^29)
    MB = ((B & MANT) | U(0x800000)) << G
    d = np.minimum(ea - eb, U(31))
    MBs = shr(MB, d) | ((MB & (shl(U(1), d) - U(1))) != 0).astype(U)   # aligned, with sticky
    same = ((A ^ B) & SIGN) == 0
    S = np.where(same, MA + MBs, MA - MBs).astype(U)
    E = ea.astype(np.int64)
    big = S >> (24 + G)                           # carry out of the same-sign sum
    S = np.where(big != 0, (S >> 1) | (S & U(1)), S).astype(U)
    E = E + big
    lz = clz(S)
    nzS = S != 0
    shift = np.where(nzS, lz - U(31 - 23 - G), U(0)).astype(U)   # >= 0 here; the top bit to bit 28
    S = shl(S, shift)
    E = E - shift.astype(np.int64)
    m = S >> G
    low = S & U((1 << G) - 1)
    half = U(1 << (G - 1))
    m = m + ((low > half) | ((low == half) & ((m & U(1)) == 1))).astype(U)
    ovf = m >> 24
    m = m >> ovf
    E = E + ovf
    res_zero = ~nzS                               # x + (-x) = +0
    Ec = np.clip(E, 0, 255).astype(U)
    out = (A & SIGN) | (Ec << 23) | (m & MANT)
    out = np.where(res_zero, U(0), out)
    out = np.where(bzero, A, out)                 # a + 0 = a
    out = np.where(azero & bzero, A & B, out)     # +0 + -0 = +0, -0 + -0 = -0
    flag |= ~bzero & ~res_zero & ((E <= 0) | (E >= 255))
    return out.astype(U), flag


def check(name, op, a, b, ref):
    got, flag = op(a.view(U), b.view(U))
    want = ref(a, b).view(U)
    with np.errstate(all='ignore'):
        wf = ref(a, b)
    # cases outside the domain must be flagged; all others must match bit for bit
    outside = ~np.isfinite(wf) | ((wf != 0) & (np.abs(wf) < np.finfo(np.float32).tiny)) | \
        ~np.isfinite(a) | ~np.isfinite(b) | ((a != 0) & (np.abs(a) < np.finfo(np.float32).tiny)) | \
        ((b != 0) & (np.abs(b) < np.finfo(np.float32).tiny))
    wrong = (~flag) & (got != want)
    missed = outside & ~flag
    extra = flag & ~outside
    print(f"{name:42s} {a.size:9d} cases: wrong {int(wrong.sum())}, unflagged outside {int(missed.sum())}, "
          f"flagged inside {int(extra.sum())}")
    if wrong.any():
        i = np.flatnonzero(wrong)[0]
        print(f"   e.g. {a[i]!r} {b[i]!r}: got {got[i]:#010x}, want {want[i]:#010x}")
    return int(wrong.sum() + missed.sum())


def cases(rng, n):
    f32 = np.float32
    sets = {}
    sets['random bits (all exponents)'] = (rng.integers(0, 2**32, n, dtype=np.uint64).astype(U).view(f32),
                                           rng.integers(0, 2**32, n, dtype=np.uint64).astype(U).view(f32))
    sets['normal, wide range'] = ((rng.standard_normal(n) * 10.0 ** rng.integers(-30, 30, n)).astype(f32),
                                  (rng.standard_normal(n) * 10.0 ** rng.integers(-30, 30, n)).astype(f32))
    sets['close magnitudes (cancellation)'] = ((a := rng.standard_normal(n).astype(f32)),
                                               (-a * (1 + rng.integers(-64, 64, n) * f32(2 ** -23))).astype(f32))
    sets['scale step: f*x then *i, acc + p'] = ((rng.random(n) * 1e-3).astype(f32),
                                               rng.integers(-2**21, 2**21, n).astype(f32))
    mant = rng.integers(0, 1 << 23, n)
    sets['near ties (small mantissas)'] = ((((rng.integers(1, 254, n) << 23) | (mant & 0xfff)).astype(U)).view(f32),
                                           (((rng.integers(1, 254, n) << 23) | (mant & 0xfff000)).astype(U)).view(f32))
    z = np.array([0.0, -0.0, 1.0, -1.0, 2.0 ** -126, -(2.0 ** -126), 3.4e38, -3.4e38, 1e-45, np.inf, np.nan], dtype=f32)
    za, zb = np.meshgrid(z, z)
    sets['zeros, signs, edges'] = (za.reshape(-1), zb.reshape(-1))
    return sets


def main():
    rng = np.random.default_rng(7)
    bad = 0
    with np.errstate(all='ignore'):
        for label, (a, b) in cases(rng, 2_000_000).items():
            bad += check('fmul ' + label, fmul, a, b, lambda x, y: (x * y).astype(np.float32))
            bad += check('fadd ' + label, fadd, a, b, lambda x, y: (x + y).astype(np.float32))
    print('ALL EXACT' if bad == 0 else f'{bad} FAILURES')


if __name__ == '__main__':
    main()
