/* E24a host test: max and mean relative error of each exp on x in [-12, 0]
 * (the culled softmax domain) and [-20, 0], and scalar ns per call. */
#include <stdio.h>
#include <math.h>
#include <time.h>
#include "exp_shift.h"
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#define NX 2000000
static float xs[NX]; static int32_t xq[NX];
volatile float sink;
int main(void) {
    for (int i = 0; i < NX; i++) { double x = -20.0 * i / (NX - 1); xq[i] = (int32_t)llround(x * 16777216.0); xs[i] = (float)(xq[i] / 16777216.0); }
    const char *nm[4] = {"float table8+cubic", "int16 table+cubic", "shift-add", "hyperbolic CORDIC"};
    for (int m = 0; m < 4; m++) {
        double mx12 = 0, mx20 = 0, sum = 0, sb = 0; int n12 = 0;
        for (int i = 0; i < NX; i++) {
            float y = m == 0 ? exp_tab8(xs[i]) : m == 1 ? exp_int16tab(xq[i]) : m == 2 ? exp_shiftadd(xq[i]) : exp_cordic(xq[i]);
            double ex = exp(xq[i] / 16777216.0), e = (y - ex) / ex;
            if (fabs(e) > mx20) mx20 = fabs(e);
            if (xs[i] >= -12.0f) { if (fabs(e) > mx12) mx12 = fabs(e); sum += fabs(e); sb += e; n12++; }
        }
        double t0 = now(); float acc = 0;
        for (int r = 0; r < 5; r++) for (int i = 0; i < NX; i += 3)
            acc += m == 0 ? exp_tab8(xs[i] * 0.6f) : m == 1 ? exp_int16tab(xq[i] / 2) : m == 2 ? exp_shiftadd(xq[i] / 2) : exp_cordic(xq[i] / 2);
        double dt = (now() - t0) / (5.0 * (NX / 3 + 1)) * 1e9; sink = acc;
        printf("KIT=%d  %-20s max_rel[-12,0] %.2e  mean_rel %.2e  bias %+.1e  max_rel[-20,0] %.2e  %.1f ns/call\n",
               KIT, nm[m], mx12, sum / n12, sb / n12, mx20, dt);
    }
}
