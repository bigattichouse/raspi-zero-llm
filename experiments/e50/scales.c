/* E50d step 3: the ARM's share once the QPUs give block integers. For nb blocks per row:
 * acc += h2f(scale) * xd[b] * (float)s, as q3pi's matvec_rows, with s read from
 * (a) normal cached memory, (b) the GPU buffer mapped uncached through /dev/mem.
 * usage: scales <phys address of a >= 16 MB GPU buffer, hex> */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

static inline float h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, f;
    if (e == 0) { f = s; if (m) { float v = m * (1.0f / 16777216.0f); memcpy(&f, &v, 4); f |= s; } }
    else if (e == 31) f = s | 0x7f800000 | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float v; memcpy(&v, &f, 4); return v;
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* rows x nb: integers in (R/16, nb, 16) order as the QPU kernel writes them */
static float run(const int32_t *S, const uint16_t *sc, const float *xd, int R, int nb, float *y) {
    for (int g = 0; g < R / 16; g++) {
        float acc[16] = {0};
        const int32_t *sg = S + (size_t)g * nb * 16;
        for (int b = 0; b < nb; b++)
            for (int l = 0; l < 16; l++)
                acc[l] += h2f(sc[(size_t)(g * 16 + l) * nb + b]) * xd[b] * (float)sg[b * 16 + l];
        memcpy(y + g * 16, acc, sizeof acc);
    }
    return y[0];
}

/* scales as fp32, in the kernel's (group, block, lane) order; the same arithmetic, same order */
static float run2(const int32_t *S, const float *sf, const float *xd, int R, int nb, float *y) {
    for (int g = 0; g < R / 16; g++) {
        float acc[16] = {0};
        const int32_t *sg = S + (size_t)g * nb * 16;
        const float *fg = sf + (size_t)g * nb * 16;
        for (int b = 0; b < nb; b++) {
            float x = xd[b];
            for (int l = 0; l < 16; l++)
                acc[l] += fg[b * 16 + l] * x * (float)sg[b * 16 + l];
        }
        memcpy(y + g * 16, acc, sizeof acc);
    }
    return y[0];
}

/* four rows per pass, each row's sum in a register, blocks in order: the same additions as run */
static float run3(const int32_t *S, const float *sf, const float *xd, int R, int nb, float *y) {
    for (int g = 0; g < R / 16; g++) {
        const int32_t *sg = S + (size_t)g * nb * 16;
        const float *fg = sf + (size_t)g * nb * 16;
        for (int l = 0; l < 16; l += 4) {
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (int b = 0; b < nb; b++) {
                float x = xd[b];
                const int32_t *s = sg + b * 16 + l;
                const float *f = fg + b * 16 + l;
                float i0 = (float)s[0], i1 = (float)s[1], i2 = (float)s[2], i3 = (float)s[3];
                a0 += f[0] * x * i0; a1 += f[1] * x * i1; a2 += f[2] * x * i2; a3 += f[3] * x * i3;
            }
            y[g * 16 + l] = a0; y[g * 16 + l + 1] = a1; y[g * 16 + l + 2] = a2; y[g * 16 + l + 3] = a3;
        }
    }
    return y[0];
}

/* VFP short vectors (FPSCR.LEN = 8, ARM11 / VFPv2): eight rows per pass. Banks of eight:
 * s0 = x (scalar operand), s8-s15 = the eight row sums, s16-s23 = scales then scale * x,
 * s24-s31 = block integers then floats. Per block: two loads, eight scalar converts (conversions
 * are always scalar), one vector vmul (by the scalar x) and one vector vmla (product rounded, then
 * added: the same two roundings as acc += f * x * i). LEN is restored before returning. */
#ifndef PLD_AHEAD
#define PLD_AHEAD "256"   /* bytes: four blocks ahead (the ARM11 has no hardware prefetcher) */
#endif
static float run4(const int32_t *S, const float *sf, const float *xd, int R, int nb, float *y) {
    for (int g = 0; g < R / 16; g++)
        for (int h = 0; h < 16; h += 8) {
            const int32_t *s = S + (size_t)g * nb * 16 + h;
            const float *f = sf + (size_t)g * nb * 16 + h;
            const float *x = xd;
            float *yo = y + g * 16 + h;
            int n = nb;
            uint32_t old, tmp, zero = 0;
            __asm__ volatile(
                "vmov s8, %[z]\n\tvmov s9, %[z]\n\tvmov s10, %[z]\n\tvmov s11, %[z]\n\t"
                "vmov s12, %[z]\n\tvmov s13, %[z]\n\tvmov s14, %[z]\n\tvmov s15, %[z]\n\t"
                "vmrs %[old], fpscr\n\t"
                "bic %[tmp], %[old], #0x370000\n\t"
                "orr %[tmp], %[tmp], #0x70000\n\t"
                "vmsr fpscr, %[tmp]\n"
                "1:\n\t"
                "pld [%[s], #" PLD_AHEAD "]\n\t"
                "pld [%[f], #" PLD_AHEAD "]\n\t"
                "vldmia %[s], {s24-s31}\n\t"
                "vldmia %[f], {s16-s23}\n\t"
                "vldmia %[x]!, {s0}\n\t"
                "add %[s], %[s], #64\n\t"
                "add %[f], %[f], #64\n\t"
                "vmul.f32 s16, s16, s0\n\t"
                "vcvt.f32.s32 s24, s24\n\tvcvt.f32.s32 s25, s25\n\tvcvt.f32.s32 s26, s26\n\tvcvt.f32.s32 s27, s27\n\t"
                "vcvt.f32.s32 s28, s28\n\tvcvt.f32.s32 s29, s29\n\tvcvt.f32.s32 s30, s30\n\tvcvt.f32.s32 s31, s31\n\t"
                "subs %[n], %[n], #1\n\t"
                "vmla.f32 s8, s16, s24\n\t"
                "bne 1b\n\t"
                "vmsr fpscr, %[old]\n\t"
                "vstmia %[y], {s8-s15}\n\t"
                : [s] "+r"(s), [f] "+r"(f), [x] "+r"(x), [n] "+r"(n), [old] "=&r"(old), [tmp] "=&r"(tmp)
                : [z] "r"(zero), [y] "r"(yo)
                : "cc", "memory", "s0", "s8", "s9", "s10", "s11", "s12", "s13", "s14", "s15",
                  "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23",
                  "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31");
        }
    return y[0];
}

int main(int argc, char **argv) {
    int R = 2048, nb = 20;   /* 2048 x 640: 40,960 blocks, 160 KB of integers */
    size_t n = (size_t)R * nb;
    int32_t *S = malloc(n * 4); uint16_t *sc = malloc(n * 2); float *xd = malloc(nb * 4), *y = malloc(R * 4);
    for (size_t i = 0; i < n; i++) { S[i] = (int32_t)(rand() % 200000) - 100000; sc[i] = 0x2000 + rand() % 0x1000; }
    for (int b = 0; b < nb; b++) xd[b] = 0.01f * (b + 1);
    double best = 1e9; volatile float sink = 0;
    for (int k = 0; k < 20; k++) { double t = now(); sink += run(S, sc, xd, R, nb, y); t = now() - t; if (t < best) best = t; }
    printf("cached:   %.3f ms per 2048x640 (%.1f ns per block) -> %.0f ms per token (8.4 M blocks)\n",
           best * 1e3, best / n * 1e9, best / n * 8.4e6 * 1e3);
    float *sf = malloc(n * 4), *y2 = malloc(R * 4);
    for (int g = 0; g < R / 16; g++) for (int b = 0; b < nb; b++) for (int l = 0; l < 16; l++)
        sf[((size_t)g * nb + b) * 16 + l] = h2f(sc[(size_t)(g * 16 + l) * nb + b]);
    best = 1e9;
    for (int k = 0; k < 20; k++) { double t = now(); sink += run2(S, sf, xd, R, nb, y2); t = now() - t; if (t < best) best = t; }
    run(S, sc, xd, R, nb, y);
    printf("cached, fp32 interleaved scales: %.3f ms (%.1f ns per block) -> %.0f ms per token; outputs %s\n",
           best * 1e3, best / n * 1e9, best / n * 8.4e6 * 1e3, memcmp(y, y2, R * 4) ? "DIFFER" : "identical");
    best = 1e9;
    for (int k = 0; k < 20; k++) { double t = now(); sink += run3(S, sf, xd, R, nb, y2); t = now() - t; if (t < best) best = t; }
    printf("cached, 4 rows in registers: %.3f ms (%.1f ns per block) -> %.0f ms per token; outputs %s\n",
           best * 1e3, best / n * 1e9, best / n * 8.4e6 * 1e3, memcmp(y, y2, R * 4) ? "DIFFER" : "identical");
    best = 1e9; memset(y2, 0, R * 4);
    for (int k = 0; k < 20; k++) { double t = now(); sink += run4(S, sf, xd, R, nb, y2); t = now() - t; if (t < best) best = t; }
    printf("cached, VFP vectors LEN=8: %.3f ms (%.1f ns per block) -> %.0f ms per token; outputs %s\n",
           best * 1e3, best / n * 1e9, best / n * 8.4e6 * 1e3, memcmp(y, y2, R * 4) ? "DIFFER" : "identical");
    if (argc > 1) {
        off_t phys = strtoull(argv[1], 0, 16) & 0x3fffffff;
        int fd = open("/dev/mem", O_RDWR | O_SYNC);
        int32_t *U = mmap(0, n * 4, PROT_READ | PROT_WRITE, MAP_SHARED, fd, phys);
        if (U == MAP_FAILED) { perror("mmap"); return 1; }
        memcpy(U, S, n * 4);
        best = 1e9;
        for (int k = 0; k < 20; k++) { double t = now(); sink += run(U, sc, xd, R, nb, y); t = now() - t; if (t < best) best = t; }
        printf("uncached: %.3f ms per 2048x640 (%.1f ns per block) -> %.0f ms per token\n",
               best * 1e3, best / n * 1e9, best / n * 8.4e6 * 1e3);
        best = 1e9;
        for (int k = 0; k < 20; k++) { double t = now(); sink += run2(U, sf, xd, R, nb, y2); t = now() - t; if (t < best) best = t; }
        printf("uncached, fp32 interleaved scales: %.3f ms (%.1f ns per block) -> %.0f ms per token\n",
               best * 1e3, best / n * 1e9, best / n * 8.4e6 * 1e3);
        best = 1e9;
        for (int k = 0; k < 20; k++) { double t = now(); sink += run3(U, sf, xd, R, nb, y2); t = now() - t; if (t < best) best = t; }
        printf("uncached, 4 rows in registers: %.3f ms (%.1f ns per block) -> %.0f ms per token\n",
               best * 1e3, best / n * 1e9, best / n * 8.4e6 * 1e3);
        best = 1e9;
        for (int k = 0; k < 20; k++) { double t = now(); sink += run4(U, sf, xd, R, nb, y2); t = now() - t; if (t < best) best = t; }
        printf("uncached, VFP vectors LEN=8: %.3f ms (%.1f ns per block) -> %.0f ms per token\n",
               best * 1e3, best / n * 1e9, best / n * 8.4e6 * 1e3);
    }
    return 0;
}
