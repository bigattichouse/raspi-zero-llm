/* E24d on AVR: cycles per MAC with weights stored as one code byte,
 * +-((1<<a) +- (1<<b)), against the C multiply and quarter squares on the same
 * weight values. S[j][k] = x_j << k is built once per activation per token and
 * reused by every output row (not counted: 8 shifts per activation, against
 * 640 or more rows). -DMETHOD: 0 pot2 code, 1 C multiply, 2 quarter squares. -DN: 32 or 64. */
#include <stdint.h>
#include "potato_mul.h"
#include "avr_pot2_w.h"
#undef TCCR1A
#undef TCCR1B
#undef TCNT1
#define TCCR1A (*(volatile uint8_t *)0x80)
#define TCCR1B (*(volatile uint8_t *)0x81)
#define TCNT1 (*(volatile uint16_t *)0x84)
volatile int32_t sink; volatile uint16_t cycles, cycles0;
int8_t xs[64], ws[64];
int16_t S[64][8];
__attribute__((noinline)) int32_t dot_pot2(const int16_t (*s)[8], const uint8_t *c, uint8_t n) {
    int32_t acc = 0;
    for (uint8_t j = 0; j < n; j++) {
        uint8_t k = c[j];
        const int16_t *sj = s[j];
        int16_t p = sj[(k >> 4) & 7];
        int16_t q = sj[k & 7];
        p = (k & 8) ? p - q : p + q;
        acc += (k & 0x80) ? -(int32_t)p : (int32_t)p;
    }
    return acc;
}
__attribute__((noinline)) int32_t run(void) {
#if METHOD == 0
    return dot_pot2((const int16_t (*)[8])S, WCODE, N);
#elif METHOD == 1
    return dot_ref(xs, ws, N);
#else
    return dot_qsq(xs, ws, N);
#endif
}
__attribute__((noinline)) void done(void) { __asm__ volatile("" ::: "memory"); }
int main(void) {
    uint16_t s = 12345;
    for (uint8_t i = 0; i < 64; i++) {
        s = s * 25173u + 13849u; xs[i] = (int8_t)(s >> 8); ws[i] = WVAL[i];
        for (uint8_t k = 0; k < 8; k++) S[i][k] = (int16_t)((int16_t)xs[i] * (int16_t)(1 << k));
    }
    TCCR1A = 0; TCCR1B = 1;
    TCNT1 = 0; sink = run(); cycles = TCNT1;
    cycles0 = (uint16_t)(sink == dot_ref(xs, ws, N));   /* 1 = pot2 gives the exact product of the rounded weights */
    done();
    for (;;) {}
}
