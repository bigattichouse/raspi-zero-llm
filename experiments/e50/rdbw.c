/* E50d: the ARM11's raw read bandwidth (ldm, with and without pld) on a 32 MB buffer. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(void) {
    size_t n = 32 << 20; uint32_t *a = malloc(n); for (size_t i = 0; i < n / 4; i++) a[i] = i;
    for (int pld = 0; pld <= 512; pld += 128) {
        double best = 1e9; uint32_t sum = 0;
        for (int k = 0; k < 3; k++) {
            double t = now(); const uint32_t *p = a, *e = a + n / 4; uint32_t s0 = 0, s1 = 0;
            while (p < e) {
                uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
                if (pld) __asm__ volatile("pld [%0, %1]" :: "r"(p), "r"(pld));
                __asm__ volatile("ldmia %8!, {%0,%1,%2,%3,%4,%5,%6,%7}" : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3),"=r"(r4),"=r"(r5),"=r"(r6),"=r"(r7), "+r"(p));
                s0 += r0 + r2 + r4 + r6; s1 += r1 + r3 + r5 + r7;
            }
            t = now() - t; if (t < best) best = t; sum += s0 + s1;
        }
        printf("ldm read, pld %3d: %.0f MB/s (%u)\n", pld, n / best / 1e6, sum);
    }
    return 0;
}
