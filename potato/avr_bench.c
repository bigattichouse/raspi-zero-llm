/* avr_bench.c - Cycles for one dot product of each method, measured with the
 * 16-bit Timer1 of an ATmega328P at clk/1 (no overflow, no interrupts).
 * Build without a multiplier: -mmcu=attiny85 (no MUL; C multiply calls libgcc);
 * with one: -mmcu=atmega328p. Both run on the simavr atmega328p core.
 * Result: global 'cycles' (read with avr-gdb at the symbol 'done').
 * The method is chosen at build time: -DMETHOD=0..4, see potato_mul.h. */
#include <stdint.h>
#include "potato_mul.h"
#ifndef METHOD
#define METHOD 0
#endif
#ifndef N
#define N 64
#endif
/* ATmega328P Timer1 registers (memory-mapped; written directly so the
 * avr25 build, which has no device header, can use them too). */
#undef TCCR1A
#undef TCCR1B
#undef TCNT1
#define TCCR1A (*(volatile uint8_t *)0x80)
#define TCCR1B (*(volatile uint8_t *)0x81)
#define TCNT1 (*(volatile uint16_t *)0x84)

volatile int32_t sink;
volatile uint16_t cycles, cycles0;
int8_t xs[N], ws[N];

__attribute__((noinline)) int32_t run(uint16_t n) {
#if METHOD == 0
    return dot_ref(xs, ws, n);
#elif METHOD == 1
    return dot_shadd(xs, ws, n);
#elif METHOD == 2
    return dot_qsq(xs, ws, n);
#elif METHOD == 3
    return dot_logtab(xs, ws, n);
#else
    return dot_ilm(xs, ws, n);
#endif
}

__attribute__((noinline)) void done(void) { __asm__ volatile("" ::: "memory"); }

int main(void) {
    /* Activations wide, weights narrower, both int8 (as in W8A8). */
    uint16_t s = 12345;
    for (uint8_t i = 0; i < N; i++) {
        s = s * 25173u + 13849u; xs[i] = (int8_t)(s >> 8);
        s = s * 25173u + 13849u; ws[i] = (int8_t)((int8_t)(s >> 8) / 3);
    }
    TCCR1A = 0;
    TCCR1B = 1;                       /* clk/1 */
    TCNT1 = 0; sink = run(0); cycles0 = TCNT1;   /* call overhead */
    TCNT1 = 0; sink = run(N); cycles = TCNT1;
    done();
    for (;;) {}
}
