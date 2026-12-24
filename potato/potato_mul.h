/* potato_mul.h - Integer multiply methods for CPUs with no multiplier.
 *
 * Operands: int8 weights (w) and int8 activations (x), as in W8A8 inference.
 * Each dot product accumulates in int32. Only add, subtract, shift, compare,
 * and table loads are used, except in the reference method (C '*', which the
 * compiler turns into a library call on a CPU with no multiplier).
 *
 * Methods (POTATO_METHOD):
 *   0 ref     C multiply (libgcc __mulhi3 on AVR ATtiny, MUL on ATmega)
 *   1 shadd   shift-and-add loop, exact
 *   2 qsq     quarter-square table: a b = Q[a+b] - Q[a-b], Q[n] = floor(n^2/4), exact
 *   3 logtab  log/antilog tables (Mitchell form, 8.8 fixed log2), approximate
 *   4 ilm0..  integer iterative log multiplier with K correction steps (ILM_K), approximate
 */
#ifndef POTATO_MUL_H
#define POTATO_MUL_H
#include <stdint.h>

#ifdef __AVR__
#include <avr/pgmspace.h>
#define TAB_U16(t, i) pgm_read_word(&(t)[i])
#define TAB_U8(t, i) pgm_read_byte(&(t)[i])
#define ROM PROGMEM
#else
#define TAB_U16(t, i) ((t)[i])
#define TAB_U8(t, i) ((t)[i])
#define ROM
#endif

#include "potato_tables.h"   /* QSQ[513], LOG2_88[256], EXP2F[256], CLZ8[256]: tools/potato_tables.py */

/* ---------- 0: reference ---------- */
/* With a hardware multiplier (ATmega): one MULS (2 cycles), written in asm so
 * the compiler cannot widen it to a 16x16->32 library call. Without one
 * (ATtiny class): the C multiply, which calls libgcc's software routine. */
static inline int16_t mul_ref(int8_t a, int8_t b) {
#if defined(__AVR_HAVE_MUL__)
    int16_t r;
    __asm__("muls %1, %2\n\tmovw %0, r0\n\tclr r1" : "=r"(r) : "d"(a), "d"(b) : "r0", "r1");
    return r;
#else
    return (int16_t)((int16_t)a * (int16_t)b);
#endif
}

/* ---------- 1: shift and add (exact) ---------- */
static inline int16_t mul_shadd(int8_t a, int8_t b) {
    uint8_t ua = a < 0 ? (uint8_t)-a : (uint8_t)a, ub = b < 0 ? (uint8_t)-b : (uint8_t)b;
    uint16_t r = 0, sa = ua;
    while (ub) {
        if (ub & 1) r += sa;
        sa <<= 1;
        ub >>= 1;
    }
    return ((a ^ b) < 0) ? -(int16_t)r : (int16_t)r;
}

/* ---------- 2: quarter squares (exact) ---------- */
/* a b = ((a+b)^2 - (a-b)^2) / 4 = Q[a+b] - Q[a-b] with Q[n] = floor(n^2 / 4);
 * the floors cancel because a+b and a-b have the same parity. */
static inline int16_t mul_qsq(int8_t a, int8_t b) {
    int16_t s = (int16_t)a + b, d = (int16_t)a - b;
    return (int16_t)(TAB_U16(QSQ, s + 256) - TAB_U16(QSQ, d + 256));
}

/* ---------- 3: log / antilog tables (approximate) ---------- */
/* |a b| = 2^(log2|a| + log2|b|). LOG2_88 holds log2(n) in 8.8 fixed point
 * (rounded). 2^l = 2^(l >> 8) * 2^((l & 255) / 256): a shift for the integer
 * part and EXP2F[f] = round(256 * 2^(f/256)) for the fraction. One add of
 * two table values replaces the multiply. */
static inline int16_t mul_logtab(int8_t a, int8_t b) {
    if (!a || !b) return 0;
    uint8_t ua = a < 0 ? (uint8_t)-a : (uint8_t)a, ub = b < 0 ? (uint8_t)-b : (uint8_t)b;
    uint16_t l = TAB_U16(LOG2_88, ua) + TAB_U16(LOG2_88, ub);   /* < 14.0 in 8.8 */
    uint16_t r = (uint16_t)(((uint32_t)TAB_U16(EXP2F, l & 255) << (l >> 8)) >> 8);
    return ((a ^ b) < 0) ? -(int16_t)r : (int16_t)r;
}

/* ---------- 4: integer ILM (approximate, K correction steps) ---------- */
/* For n1 = 2^k1 + r1, n2 = 2^k2 + r2 (k = position of the leading one):
 * n1 n2 = 2^(k1+k2) + r1 2^k2 + r2 2^k1 + r1 r2. The basic block keeps the
 * first three terms (shifts and adds); each correction step applies the block
 * to (r1, r2). The leading-one position comes from a 256-entry table. */
#ifndef ILM_K
#define ILM_K 2
#endif
static inline uint16_t ilm_u8(uint8_t n1, uint8_t n2) {
    uint16_t p = 0;
    for (uint8_t step = 0; step <= ILM_K; step++) {
        if (!n1 || !n2) break;
        uint8_t k1 = TAB_U8(CLZ8, n1), k2 = TAB_U8(CLZ8, n2);   /* floor(log2 n) */
        uint8_t r1 = n1 ^ (uint8_t)(1u << k1), r2 = n2 ^ (uint8_t)(1u << k2);
        p += ((uint16_t)1 << (k1 + k2)) + ((uint16_t)r1 << k2) + ((uint16_t)r2 << k1);
        n1 = r1;
        n2 = r2;
    }
    return p;
}
static inline int16_t mul_ilm(int8_t a, int8_t b) {
    uint8_t ua = a < 0 ? (uint8_t)-a : (uint8_t)a, ub = b < 0 ? (uint8_t)-b : (uint8_t)b;
    uint16_t r = ilm_u8(ua, ub);
    return ((a ^ b) < 0) ? -(int16_t)r : (int16_t)r;
}

/* ---------- dot products ---------- */
/* The product is kept in int16 before the int32 add, so that the compiler
 * uses an 8x8 multiply (MULS on an ATmega), not a widening 16x16->32 call. */
#define DOT_FN(name, MUL)                                                    \
    static int32_t name(const int8_t *x, const int8_t *w, uint16_t n) {      \
        int32_t acc = 0;                                                     \
        for (uint16_t i = 0; i < n; i++) { int16_t p_ = MUL; acc += p_; }    \
        return acc;                                                          \
    }
DOT_FN(dot_ref, mul_ref(x[i], w[i]))
DOT_FN(dot_shadd, mul_shadd(x[i], w[i]))
DOT_FN(dot_qsq, mul_qsq(x[i], w[i]))
DOT_FN(dot_logtab, mul_logtab(x[i], w[i]))
DOT_FN(dot_ilm, mul_ilm(x[i], w[i]))

#endif
