/* host_test.c - Exhaustive error of each potato multiply over all int8 x int8
 * pairs, and dot-product error on random length-640 vectors. Build for each ILM_K:
 *   gcc -O2 -DILM_K=k -o host_test potato/host_test.c -lm */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "potato_mul.h"

typedef int16_t (*mulf)(int8_t, int8_t);
static int16_t m_ref(int8_t a, int8_t b) { return (int16_t)a * b; }

int main(void) {
    struct { const char *n; mulf f; } M[] = {{"shadd", mul_shadd}, {"qsq", mul_qsq}, {"logtab", mul_logtab}, {"ilm", mul_ilm}};
    for (int m = 0; m < 4; m++) {
        double maxa = 0, maxr = 0, sr = 0, bias = 0;
        long n = 0, wrong = 0;
        for (int a = -128; a < 128; a++)
            for (int b = -128; b < 128; b++) {
                int e = m_ref(a, b), g = M[m].f(a, b);
                if (g != e) wrong++;
                double d = g - e;
                if (fabs(d) > maxa) maxa = fabs(d);
                if (e) { double r = d / e; if (fabs(r) > maxr) maxr = fabs(r); sr += r * r; bias += r; n++; }
            }
        /* Dot products: x ~ activations (wide), w ~ weights (narrow), both int8. */
        srand(7);
        double dsq = 0, dref = 0;
        for (int t = 0; t < 2000; t++) {
            int8_t x[640], w[640];
            for (int i = 0; i < 640; i++) {
                x[i] = (int8_t)(rand() % 255 - 127);
                double g = 0; for (int k = 0; k < 6; k++) g += rand() / (double)RAND_MAX;   /* approx normal */
                int v = (int)lround((g - 3.0) * 40.0); w[i] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
            }
            double e = 0, g = 0;
            for (int i = 0; i < 640; i++) { e += m_ref(x[i], w[i]); g += M[m].f(x[i], w[i]); }
            dsq += (g - e) * (g - e); dref += e * e;
        }
        printf("%-7s K=%d  wrong %5.1f%%  max_abs %6.0f  max_rel %.3e  rms_rel %.3e  bias %+.3e  dot_rel_rms %.3e\n",
               M[m].n, ILM_K, 100.0 * wrong / 65536, maxa, maxr, sqrt(sr / n), bias / n, sqrt(dsq / dref));
    }
    return 0;
}
