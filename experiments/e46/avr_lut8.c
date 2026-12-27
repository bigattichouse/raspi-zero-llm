/* E46a on AVR: the exact 8-bit lookup matrix-vector product as one kernel.
 * Per token, for each input j: T_j[w + 128] = w * x_j for all 256 int8 w (built by additions).
 * Per row r: y_r = sum_j T_j[W[r][j] + 128]  (one lookup and one 32-bit add per weight).
 * METHOD 0: lookup kernel; 1: C multiply; 2: quarter squares (potato_mul.h). R rows x N inputs.
 * REAL=1: every input has its own table (N <= 2 fits the 2 KB core), and the result is compared with
 *         the C multiply (cycles0 = 1 when every row matches).
 * REAL=0: all inputs share one 512-byte table through a run-time stride of 0 (same instructions as
 *         separate tables), so N can be 64 for timing. */
#include <stdint.h>
#include "potato_mul.h"
#undef TCCR1A
#undef TCCR1B
#undef TCNT1
#define TCCR1A (*(volatile uint8_t *)0x80)
#define TCCR1B (*(volatile uint8_t *)0x81)
#define TCNT1 (*(volatile uint16_t *)0x84)
#ifndef R
#define R 16
#endif
#ifndef N
#define N 64
#endif
volatile int32_t sink; volatile uint16_t cycles, cycles0;
volatile uint16_t vstride = 0;
int8_t W[R][N], X[N];
int32_t Y[R], Yref[R];
#if REAL
int16_t T[N][256];
#else
int16_t T[1][256];
#endif
__attribute__((noinline)) void build8(int16_t *t, int8_t x) {
    int16_t v = (int16_t)(-128 * (int16_t)x);
    for (uint16_t k = 0; k < 256; k++) { t[k] = v; v += x; }
}
__attribute__((noinline)) void matvec_lut8(void) {
    uint16_t stride = REAL ? 256 : vstride;
    for (uint8_t j = 0; j < N; j++) build8(&T[0][0] + (uint16_t)j * stride, X[j]);
    for (uint8_t r = 0; r < R; r++) {
        const int16_t *t = &T[0][128];
        const int8_t *w = W[r];
        int32_t acc = 0;
        for (uint8_t j = 0; j < N; j++) { acc += t[w[j]]; t += stride; }
        Y[r] = acc;
    }
}
__attribute__((noinline)) void matvec_ref(int32_t *y) {
    for (uint8_t r = 0; r < R; r++) y[r] = dot_ref(X, W[r], N);
}
__attribute__((noinline)) void matvec_qsq(int32_t *y) {
    for (uint8_t r = 0; r < R; r++) y[r] = dot_qsq(X, W[r], N);
}
__attribute__((noinline)) void done(void) { __asm__ volatile("" ::: "memory"); }
int main(void) {
    uint16_t s = 12345;
    for (uint8_t j = 0; j < N; j++) { s = s * 25173u + 13849u; X[j] = (int8_t)(s >> 8); }
    for (uint8_t r = 0; r < R; r++)
        for (uint8_t j = 0; j < N; j++) { s = s * 25173u + 13849u; W[r][j] = (int8_t)(s >> 8); }
    TCCR1A = 0; TCCR1B = 1;
    TCNT1 = 0;
#if METHOD == 0
    matvec_lut8();
#elif METHOD == 1
    matvec_ref(Y);
#else
    matvec_qsq(Y);
#endif
    cycles = TCNT1;
    matvec_ref(Yref);
    uint8_t ok = 1;
    for (uint8_t r = 0; r < R; r++) if (Y[r] != Yref[r]) ok = 0;
    cycles0 = ok;
    done();
    for (;;) {}
}
