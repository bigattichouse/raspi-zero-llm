/* E24a on AVR: cycles for 8 exp calls (x from -0.3 to -11) of one method,
 * Timer1 at clk/1 on the simavr atmega328p core (as potato/avr_bench.c).
 * -DMETHOD: 1 float table8+cubic, 2 int16 table+cubic, 3 shift-add, 4 CORDIC, 5 avr-libc expf. */
#include <stdint.h>
#include <math.h>
#include "exp_shift.h"
#define TCCR1A (*(volatile uint8_t *)0x80)
#define TCCR1B (*(volatile uint8_t *)0x81)
#define TCNT1 (*(volatile uint16_t *)0x84)
volatile uint16_t cycles, cycles0;
volatile float sink;
volatile int32_t xq[8] = {-5033165L, -20132659L, -33554432L, -58720256L, -83886080L, -117440512L, -150994944L, -184549376L};
volatile float xf[8] = {-0.3f, -1.2f, -2.0f, -3.5f, -5.0f, -7.0f, -9.0f, -11.0f};
__attribute__((noinline)) float run(uint8_t n) {
    float a = 0;
    for (uint8_t i = 0; i < n; i++) {
#if METHOD == 1
        a += exp_tab8(xf[i]);
#elif METHOD == 2
        a += exp_int16tab(xq[i]);
#elif METHOD == 3
        a += exp_shiftadd(xq[i]);
#elif METHOD == 4
        a += exp_cordic(xq[i]);
#else
        a += expf(xf[i]);
#endif
    }
    return a;
}
__attribute__((noinline)) void done(void) { __asm__ volatile("" ::: "memory"); }
int main(void) {
    TCCR1A = 0; TCCR1B = 1;
    TCNT1 = 0; sink = run(0); cycles0 = TCNT1;
    TCNT1 = 0; sink = run(8); cycles = TCNT1;
    done();
    for (;;) {}
}
