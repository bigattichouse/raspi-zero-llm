/* E24c on AVR: cycles per MAC of a dot product with the weights compiled in as
 * immediates (the compiler strength-reduces each constant multiply), against the
 * C multiply loop and the quarter-square table (potato_mul.h), same 64 real weights.
 * -DMETHOD: 0 compiled, 1 C multiply loop, 2 quarter squares. -DN: 32 or 64. */
#include <stdint.h>
#include "potato_mul.h"
#include "avr_compiled_w.h"
#undef TCCR1A
#undef TCCR1B
#undef TCNT1
#define TCCR1A (*(volatile uint8_t *)0x80)
#define TCCR1B (*(volatile uint8_t *)0x81)
#define TCNT1 (*(volatile uint16_t *)0x84)
volatile int32_t sink; volatile uint16_t cycles, cycles0;
int8_t xs[64], ws[64];
__attribute__((noinline)) int32_t run(void) {
#if METHOD == 0 && !defined(NO_QSQ)
#if N == 32
    return dot32(xs);
#else
    return dot64(xs);
#endif
#elif METHOD == 1
    return dot_ref(xs, ws, N);
#else
    return dot_qsq(xs, ws, N);
#endif
}
__attribute__((noinline)) void done(void) { __asm__ volatile("" ::: "memory"); }
int main(void) {
    uint16_t s = 12345;
    for (uint8_t i = 0; i < 64; i++) { s = s * 25173u + 13849u; xs[i] = (int8_t)(s >> 8); ws[i] = WREAL[i]; }
    TCCR1A = 0; TCCR1B = 1;
    TCNT1 = 0; sink = run(); cycles = TCNT1;
    cycles0 = 0;
    done();
    for (;;) {}
}
