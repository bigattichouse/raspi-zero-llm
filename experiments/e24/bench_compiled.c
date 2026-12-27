/* E24c: compiled weights against the Q8_0 scalar loop, same matrix, same input.
 * Both compute y[r] = sum_b (d[r][b] * xd[b]) * (float)(int dot of 32 int8 pairs). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
void mv_compiled(float *y, const int8_t *x, const float *xd);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static float h2f(uint16_t h) {   /* normal and zero fp16 only (Q8_0 scales) */
    uint32_t e = (h >> 10) & 31, m = h & 1023, u;
    u = e ? ((uint32_t)(h & 0x8000) << 16) | ((e + 112) << 23) | (m << 13) : ((uint32_t)(h & 0x8000) << 16);
    float f; memcpy(&f, &u, 4); return f;
}
__attribute__((noinline)) static void mv_loop(float *y, const uint8_t *W, int R, int C, const int8_t *x, const float *xd) {
    int nb = C / 32;
    for (int r = 0; r < R; r++) {
        const uint8_t *row = W + (size_t)r * nb * 34;
        float acc = 0;
        for (int b = 0; b < nb; b++) {
            const uint8_t *q = row + b * 34;
            const int8_t *w = (const int8_t *)(q + 2);
            int32_t s = 0;
            for (int k = 0; k < 32; k++) s += (int32_t)w[k] * x[b * 32 + k];
            acc += (h2f((uint16_t)(q[0] | q[1] << 8)) * xd[b]) * (float)s;
        }
        y[r] = acc;
    }
}
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb"); int R, C;
    if (!f || fread(&R, 4, 1, f) != 1 || fread(&C, 4, 1, f) != 1) return 1;
    size_t n = (size_t)R * (C / 32) * 34; uint8_t *W = malloc(n);
    if (fread(W, 1, n, f) != n) return 1;
    int8_t *x = malloc(C); float *xd = malloc(C / 32 * 4), *y0 = malloc(R * 4), *y1 = malloc(R * 4);
    srand(1);
    for (int i = 0; i < C; i++) x[i] = (int8_t)(rand() % 255 - 127);
    for (int i = 0; i < C / 32; i++) xd[i] = 0.01f + (rand() % 1000) * 1e-5f;
    mv_loop(y0, W, R, C, x, xd); mv_compiled(y1, x, xd);
    int same = memcmp(y0, y1, R * 4) == 0;
    for (int t = 0; t < 2; t++) {
        double best[2] = {1e9, 1e9};
        for (int rep = 0; rep < 30; rep++) {
            double t0 = now(); mv_loop(y0, W, R, C, x, xd); double t1 = now(); mv_compiled(y1, x, xd); double t2 = now();
            if (t1 - t0 < best[0]) best[0] = t1 - t0;
            if (t2 - t1 < best[1]) best[1] = t2 - t1;
        }
        if (t) printf("%dx%d: Q8_0 loop %.3f ms, compiled %.3f ms (%.2fx), identical output: %s\n",
                      R, C, best[0] * 1e3, best[1] * 1e3, best[0] / best[1], same ? "yes" : "no");
    }
}
