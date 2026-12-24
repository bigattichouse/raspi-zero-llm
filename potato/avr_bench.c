/* avr_bench.c - One dot product (n = 64) for each method, for cycle counts in simavr.
 * The method is chosen at build time (-DMETHOD=0..4); see potato_mul.h. */
#include <stdint.h>
#include "potato_mul.h"
#ifndef METHOD
#define METHOD 0
#endif
#define N 64
volatile int32_t sink;
int8_t xs[N], ws[N];

__attribute__((noinline)) int32_t run(void) {
#if METHOD == 0
    return dot_ref(xs, ws, N);
#elif METHOD == 1
    return dot_shadd(xs, ws, N);
#elif METHOD == 2
    return dot_qsq(xs, ws, N);
#elif METHOD == 3
    return dot_logtab(xs, ws, N);
#else
    return dot_ilm(xs, ws, N);
#endif
}

int main(void) {
    for (uint8_t i = 0; i < N; i++) { xs[i] = (int8_t)(i * 37 - 100); ws[i] = (int8_t)(i * 11 - 50); }
    sink = run();
    for (;;) {}
}
