/* E26 on AVR: cycles of the codebook dot product.
 *  METHOD 0: per weight pair, acc += T_j[code_j] (int16 table of 256 entries per input pair).
 *            The simulated core has 2 KB of RAM, so every pair uses the same 512-byte table
 *            through a pointer that advances by a run-time stride of 0 (same instructions as
 *            a stride of 256 entries).
 *  METHOD 1: build one table: T[k] = c0[k] * x0 + c1[k] * x1 for 256 codewords (C multiply).
 *  METHOD 2: the same build with quarter squares (potato_mul.h).
 *  METHOD 3: an exact 8-bit product table for one activation x, T[w + 128] = w * x for all 256 int8 w,
 *            built with additions only (T[k + 1] = T[k] + x).
 * -DN: number of pairs (METHOD 0) or tables (METHOD 1, 2). */
#include <stdint.h>
#include "potato_mul.h"
#undef TCCR1A
#undef TCCR1B
#undef TCNT1
#define TCCR1A (*(volatile uint8_t *)0x80)
#define TCCR1B (*(volatile uint8_t *)0x81)
#define TCNT1 (*(volatile uint16_t *)0x84)
volatile int32_t sink; volatile uint16_t cycles, cycles0;
volatile uint16_t vstride = 0;
int16_t T[256];
int8_t C0[256], C1[256];
uint8_t codes[64];
__attribute__((noinline)) int32_t lut_dot(const int16_t *t, uint16_t stride, const uint8_t *c, uint8_t n) {
    int32_t acc = 0;
    for (uint8_t j = 0; j < n; j++) { acc += t[c[j]]; t += stride; }
    return acc;
}
__attribute__((noinline)) void build(int16_t *t, int8_t x0, int8_t x1) {
    for (uint16_t k = 0; k < 256; k++) {
#if METHOD == 2
        t[k] = mul_qsq(C0[k], x0) + mul_qsq(C1[k], x1);
#else
        t[k] = (int16_t)C0[k] * x0 + (int16_t)C1[k] * x1;
#endif
    }
}
__attribute__((noinline)) void build8(int16_t *t, int8_t x) {
    int16_t v = (int16_t)(-128 * (int16_t)x);
    for (uint16_t k = 0; k < 256; k++) { t[k] = v; v += x; }
}
__attribute__((noinline)) int32_t run(uint8_t n) {
#if METHOD == 3
    for (uint8_t i = 0; i < n; i++) build8(T, (int8_t)(37 + i));
    return T[7];
#elif METHOD == 0
    return lut_dot(T, vstride, codes, n);
#else
    for (uint8_t i = 0; i < n; i++) build(T, (int8_t)(37 + i), (int8_t)(-90 + i));
    return T[7];
#endif
}
__attribute__((noinline)) void done(void) { __asm__ volatile("" ::: "memory"); }
int main(void) {
    uint16_t s = 12345;
    for (uint16_t i = 0; i < 256; i++) { s = s * 25173u + 13849u; C0[i] = (int8_t)(s >> 8); s = s * 25173u + 13849u; C1[i] = (int8_t)(s >> 8); T[i] = (int16_t)s; }
    for (uint8_t i = 0; i < 64; i++) { s = s * 25173u + 13849u; codes[i] = (uint8_t)(s >> 8); }
    TCCR1A = 0; TCCR1B = 1;
    TCNT1 = 0; sink = run(0); cycles0 = TCNT1;
    TCNT1 = 0; sink = run(N); cycles = TCNT1;
    done();
    for (;;) {}
}
