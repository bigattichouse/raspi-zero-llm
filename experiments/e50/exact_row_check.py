"""E52: check exact_row_test's output against exact rational sums rounded to fp32 (ties to even).
usage: gcc -O2 -Ipi -o t experiments/e50/exact_row_test.c -lm && OUT=cases.bin ./t && python3 exact_row_check.py cases.bin
"""
import struct
import sys
from fractions import Fraction

import numpy as np


def f16(h):
    s = -1 if h >> 15 else 1
    e, m = (h >> 10) & 31, h & 1023
    return Fraction(s * m, 2**24) if e == 0 else Fraction(s * (m | 1024)) * Fraction(2) ** (e - 25)


def f32frac(u):
    s = -1 if u >> 31 else 1
    e, m = (u >> 23) & 255, u & 0x7fffff
    return Fraction(s * m) * Fraction(2) ** -149 if e == 0 else Fraction(s * (m | 0x800000)) * Fraction(2) ** (e - 150)


def rne(x):
    q, r = divmod(x.numerator, x.denominator)
    return q + (2 * r > x.denominator or (2 * r == x.denominator and q % 2))


def to_f32_bits(x):
    if x == 0:
        return 0
    neg, a = x < 0, abs(x)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    if Fraction(2) ** (e + 1) <= a:
        e += 1
    if e >= -126:
        m = rne(a / Fraction(2) ** (e - 23))
        if m == 2**24:
            m //= 2
            e += 1
        bits = 0x7f800000 if e > 127 else ((e + 127) << 23) | (m & 0x7fffff)
    else:
        bits = rne(a / Fraction(2) ** -149)
    return bits | (0x80000000 if neg else 0)


def main():
    data = open(sys.argv[1], 'rb').read()
    p = n = bad = 0
    while p < len(data):
        nb = struct.unpack_from('<i', data, p)[0]; p += 4
        row = data[p:p + 34 * nb]; p += 34 * nb
        xq = np.frombuffer(data, dtype=np.int8, count=32 * nb, offset=p).astype(np.int64); p += 32 * nb
        xd = struct.unpack_from('<%dI' % nb, data, p); p += 4 * nb
        y = struct.unpack_from('<I', data, p)[0]; p += 4
        tot = Fraction(0)
        for b in range(nb):
            h = row[b * 34] | (row[b * 34 + 1] << 8)
            w = np.frombuffer(row[b * 34 + 2:b * 34 + 34], dtype=np.int8).astype(np.int64)
            tot += f16(h) * f32frac(xd[b]) * int((w * xq[b * 32:b * 32 + 32]).sum())
        n += 1
        bad += to_f32_bits(tot) != y
    print(f"{n} rows: {bad} differ from the exact rational sum rounded to fp32")


if __name__ == '__main__':
    main()
