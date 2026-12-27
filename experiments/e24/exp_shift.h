/* exp_shift.h - E24a: exp(x) for x <= 0 (the softmax domain, x - max) with no
 * multiplies, against table methods. Input x in Q24 (int32), output a float
 * built from mantissa and exponent bits (no float arithmetic in the int paths).
 *   M1 float table + cubic (the potato stack's exp, exp_tab_s with 8 entries)
 *   M2 int16 table + cubic (16x16->32 multiplies, what an 8-bit CPU would use)
 *   M3 shift-add exp (Meggitt pseudo-multiplication, the HP-35 / CORDIC family)
 *   M4 hyperbolic CORDIC (Volder/Walther): x, y = cosh, sinh; exp = x + y
 * All int paths share a multiply-free range reduction: x = r - n*ln2, r in [0, ln2). */
#ifndef EXP_SHIFT_H
#define EXP_SHIFT_H
#include <stdint.h>
#include <string.h>

#include "exp_tables.h"
#ifndef KIT
#define KIT 24   /* shift-add / CORDIC steps */
#endif
#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define CORDIC_INV_K CAT(CORDIC_INV_K_, KIT)

static inline float pack_f(uint32_t m_q30, int n) {   /* m near [1,2) Q30, value m * 2^-n */
    if (m_q30 >= (1UL << 31)) { m_q30 >>= 1; n--; }
    else if (m_q30 < (1UL << 30)) { m_q30 <<= 1; n++; }
    if (n > 126) return 0.0f;
    uint32_t b = ((uint32_t)(127 - n) << 23) | ((m_q30 >> 7) & 0x7FFFFFUL);
    float f; memcpy(&f, &b, 4); return f;
}

static inline int32_t reduce(int32_t x, int *n) {   /* x <= 0, Q24; returns r in [0, ln2) Q24 */
    int k = 0;
    while (x < 0) { x += LN2_Q24; k++; }   /* at most 18 steps for x >= -12 */
    if (x >= LN2_Q24) { x -= LN2_Q24; k--; }
    *n = k; return x;
}

static inline float exp_shiftadd(int32_t xq24) {
    int n; uint32_t z = (uint32_t)reduce(xq24, &n) << 6;   /* Q30 */
    uint32_t x = 1UL << 30;
    for (uint8_t i = 1; i <= KIT; i++)
        while (z >= LN1P[i]) { z -= LN1P[i]; x += x >> i; }
    return pack_f(x, n);
}

static inline float exp_cordic(int32_t xq24) {
    int n; int32_t z = reduce(xq24, &n) << 6;   /* Q30, r in [0, ln2) */
    int32_t x = CORDIC_INV_K, y = 0;
    uint8_t i = 1, rep = 4;
    for (uint8_t k = 0; k < KIT; k++) {
        int32_t xs = x >> i, ys = y >> i;
        if (z >= 0) { x += ys; y += xs; z -= ATANH[i]; }
        else        { x -= ys; y -= xs; z += ATANH[i]; }
        if (i == rep) rep = (uint8_t)(3 * rep + 1);   /* repeat step i once */
        else i++;
    }
    return pack_f((uint32_t)x + (uint32_t)y, n);
}

/* int16 table + cubic: T[j] = e^(j/16), Taylor cubic on s in [0, 1/16) */
static inline float exp_int16tab(int32_t xq24) {
    int n; int32_t r = reduce(xq24, &n);
    uint8_t j = (uint8_t)(r >> 20);                 /* 1/16 segments */
    uint16_t s = (uint16_t)((r & 0xFFFFF) >> 8);    /* Q16, < 4096 */
    uint32_t p = 10923;                              /* 1/6 Q16 */
    p = 32768 + (((uint32_t)p * s) >> 16);           /* 1/2 + s/6 */
    p = 65536 + ((p * s) >> 16);                     /* 1 + s/2 + s^2/6 */
    p = 65536 + ((p * s) >> 16);                     /* Q16 */
    uint32_t m = (uint32_t)ETAB16[j] * p;            /* Q30 */
    return pack_f(m, n);
}
/* M1: the potato stack's exp (exp_tab_s, 8 entries + cubic), float, no fmaf */
static const float EXP_T8F[8] = {1.0f, 1.09050773266525766f, 1.18920711500272107f, 1.29683955465100967f,
                                 1.41421356237309505f, 1.54221082540794082f, 1.68179283050742909f, 1.83400808640934246f};
static const float EXP2_T8P3F[4] = {1.000000000e+00f, 6.931519508e-01f, 2.400347143e-01f, 5.795604363e-02f};
static inline float exp_tab8(float x) {
    if (x < -87.0f) x = -87.0f;
    float t = x * 1.44269504088896341f;
    int n = (int)t; if ((float)n > t) n--;          /* floor */
    float f = t - (float)n;
    int j = (int)(f * 8.0f);
    float r = f - (float)j * 0.125f;
    float p = ((EXP2_T8P3F[3] * r + EXP2_T8P3F[2]) * r + EXP2_T8P3F[1]) * r + EXP2_T8P3F[0];
    uint32_t b; float s = EXP_T8F[j] * p; memcpy(&b, &s, 4);
    b += (uint32_t)((int32_t)n << 23);               /* times 2^n */
    memcpy(&s, &b, 4); return s;
}
#endif
