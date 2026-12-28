/* E48: q8_0 matrix-vector product on ARMv6 (Raspberry Pi Zero), three inner kernels.
 *
 *   plain   : the C loop q3pi-armv6 uses now (32 x ldrsb, ldrsb, mla per block)
 *   smlad   : ARMv6 SIMD32: SXTB16 unpacks bytes 0,2 (or 1,3 with ROR #8) of a word
 *             into two int16 lanes, SMLAD adds both 16x16 products in one instruction
 *   smlad_x : as smlad, but the activations are unpacked to int16 pairs once per
 *             vector, so the inner loop unpacks only the weights
 *
 * All three must give the same int32 per block (checked). The matrix has the q3pi
 * layout: per block a 2-byte fp16 scale and 32 int8 weights (34 bytes).
 *
 * Build on the Pi:  gcc -O3 -mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard -o armv6_dot armv6_dot.c
 * Run:              ./armv6_dot [rows] [cols] [reps]
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef PF
#define PF 0   /* prefetch distance in bytes, 0 = off */
#endif

#if !defined(__ARM_ARCH) || __ARM_ARCH < 6
#error "needs ARMv6 or later"
#endif

static inline uint32_t ld32(const void *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint32_t sxtb16(uint32_t x) { uint32_t r; __asm__("sxtb16 %0, %1" : "=r"(r) : "r"(x)); return r; }
static inline uint32_t sxtb16_r8(uint32_t x) { uint32_t r; __asm__("sxtb16 %0, %1, ror #8" : "=r"(r) : "r"(x)); return r; }
static inline int32_t smlad(uint32_t a, uint32_t b, int32_t acc) {
    int32_t r; __asm__("smlad %0, %1, %2, %3" : "=r"(r) : "r"(a), "r"(b), "r"(acc)); return r;
}

static int32_t dot_plain(const int8_t *a, const int8_t *b) {
    int32_t s = 0;
    for (int i = 0; i < 32; i++) s += (int32_t)a[i] * b[i];
    return s;
}

static int32_t dot_smlad(const int8_t *a, const int8_t *b) {
    int32_t s = 0;
    for (int i = 0; i < 32; i += 4) {
        uint32_t wa = ld32(a + i), wb = ld32(b + i);
        s = smlad(sxtb16(wa), sxtb16(wb), s);
        s = smlad(sxtb16_r8(wa), sxtb16_r8(wb), s);
    }
    return s;
}

/* two accumulators: SMLAD's result latency no longer serializes the chain */
static int32_t dot_smlad2(const int8_t *a, const int8_t *b) {
    int32_t s0 = 0, s1 = 0;
    for (int i = 0; i < 32; i += 4) {
        uint32_t wa = ld32(a + i), wb = ld32(b + i);
        s0 = smlad(sxtb16(wa), sxtb16(wb), s0);
        s1 = smlad(sxtb16_r8(wa), sxtb16_r8(wb), s1);
    }
    return s0 + s1;
}

/* xe holds, per 4 activations a0..a3, the words (a0,a2) and (a1,a3) as int16 pairs. */
static void expand(const int8_t *x, uint32_t *xe, int n) {
    for (int i = 0; i < n; i += 4) {
        uint32_t w = ld32(x + i);
        xe[i / 2] = sxtb16(w);
        xe[i / 2 + 1] = sxtb16_r8(w);
    }
}
static int32_t dot_smlad_x(const int8_t *a, const uint32_t *xe) {
    int32_t s = 0;
    for (int i = 0; i < 32; i += 4) {
        uint32_t wa = ld32(a + i);
        s = smlad(sxtb16(wa), xe[i / 2], s);
        s = smlad(sxtb16_r8(wa), xe[i / 2 + 1], s);
    }
    return s;
}

static float H2F[65536];
static float h2f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) { float v = (float)m / 1024.0f / 16384.0f; return s ? -v : v; }
    if (e == 31) f = (s << 31) | 0x7f800000u | (m << 13);
    else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float v; memcpy(&v, &f, 4); return v;
}

/* fp16 -> fp32 by bit operations, no table (normal numbers only, as q8_0 scales are) */
static inline float h2f_bits(uint16_t h) {
    uint32_t f = ((uint32_t)(h & 0x8000) << 16) | (((uint32_t)(h & 0x7fff) << 13) + 0x38000000u);
    float v; memcpy(&v, &f, 4); return v;
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    int rows = argc > 1 ? atoi(argv[1]) : 2048, cols = argc > 2 ? atoi(argv[2]) : 640, reps = argc > 3 ? atoi(argv[3]) : 5;
    int nb = cols / 32;
    for (int i = 0; i < 65536; i++) H2F[i] = h2f((uint16_t)i);
    uint8_t *W = malloc((size_t)rows * nb * 34);
    int8_t *xq = malloc(cols);
    uint32_t *xe = malloc(cols * 2);
    float *xd = malloc(nb * sizeof(float)), *y = malloc(rows * sizeof(float));
    srand(1);
    for (size_t i = 0; i < (size_t)rows * nb; i++) {
        uint16_t hs = 0x2000 + (rand() & 0x3ff);   /* small positive fp16 scales */
        memcpy(W + i * 34, &hs, 2);
        for (int k = 0; k < 32; k++) W[i * 34 + 2 + k] = (uint8_t)(rand() % 255 - 127);
    }
    for (int i = 0; i < cols; i++) xq[i] = (int8_t)(rand() % 255 - 127);
    for (int b = 0; b < nb; b++) xd[b] = 0.01f;

    /* exactness: every block, every kernel */
    expand(xq, xe, cols);
    long bad = 0;
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < nb; b++) {
            const int8_t *q = (const int8_t *)(W + ((size_t)r * nb + b) * 34 + 2);
            int32_t p = dot_plain(q, xq + b * 32);
            if (dot_smlad(q, xq + b * 32) != p || dot_smlad_x(q, xe + b * 16) != p || dot_smlad2(q, xq + b * 32) != p) bad++;
        }
    printf("rows %d cols %d (%.1f MB): mismatched blocks %ld of %ld\n", rows, cols, rows * nb * 34 / 1e6, bad, (long)rows * nb);

    for (int i = 0x0400; i < 0x7c00; i++)   /* the bit conversion must match the table */
        if (h2f_bits((uint16_t)i) != H2F[i] || h2f_bits((uint16_t)(i | 0x8000)) != H2F[i | 0x8000]) { printf("h2f_bits wrong at %04x\n", i); return 1; }
    const char *names[6] = {"plain", "smlad", "smlad_x", "smlad+bits", "smlad+none", "smlad2"};
    for (int k = 0; k < 6; k++) {
        double best = 1e9, sum = 0;
        for (int rep = 0; rep < reps; rep++) {
            double t0 = now();
            if (k == 2) expand(xq, xe, cols);
            for (int r = 0; r < rows; r++) {
                const uint8_t *row = W + (size_t)r * nb * 34;
                float acc = 0;
                for (int b = 0; b < nb; b++) {
                    const uint8_t *blk = row + b * 34;
                    if (PF) __builtin_prefetch(blk + PF);   /* PLD: ARM11 has no hardware prefetcher */
                    uint16_t hs; memcpy(&hs, blk, 2);
                    const int8_t *q = (const int8_t *)(blk + 2);
                    int32_t s = k == 0 ? dot_plain(q, xq + b * 32) : k == 2 ? dot_smlad_x(q, xe + b * 16) : k == 5 ? dot_smlad2(q, xq + b * 32) : dot_smlad(q, xq + b * 32);
                    float dw = (k <= 2 || k == 5) ? H2F[hs] : k == 3 ? h2f_bits(hs) : 1.0f;
                    acc += dw * xd[b] * (float)s;
                }
                y[r] = acc;
            }
            double t = now() - t0;
            if (t < best) best = t;
            sum += y[rep % rows];
        }
        printf("%-8s %7.2f ms  %6.2f ns/weight  (check %.3f)\n", names[k], best * 1e3, best * 1e9 / ((double)rows * cols), sum);
    }
    return 0;
}
