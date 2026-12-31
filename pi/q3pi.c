/* q3pi.c - Small portable inference engine for gemma3 / qwen3 (decode, greedy).
 *
 * Built from the measured results of this project (spec/quake-llm.md):
 *   - Q8_0 weights, memory-mapped (W8A8: block-32 int8 activations, int32 dot products)
 *   - the portable "free" math levels (all measured at or near the noise floor):
 *       rsqrt, rcp : 256-entry table seed + 1 Newton step   (tab1)
 *       exp        : 8-entry table x cubic                   (tab8p3)
 *       GELU, SiLU : unbiased 1024-segment interpolation table (lin1024u)
 *       sin, cos   : quadrant reduction + Taylor 7/8         (poly_hi)
 *   - optional LM-head culling: the vocabulary is stored in cluster order, so the
 *     best clusters are one contiguous read each (E14)
 *   - optional draft and verify (E19): a small draft model proposes K tokens, the
 *     model checks K + 1 positions with one read of each weight row; greedy output
 *     is the same as the model alone
 * Plain C99. -fopenmp spreads the matrix-vector products over cores.
 *
 * usage: q3pi MODEL.q3pi [--prompts FILE] [--n N] [--cull F] [--ctx N] [--out FILE]
 *             [--draft DRAFT.q3pi --k K]
 *   --prompts: token ids, one prompt per line (default: data/prompts.ids)
 *   --cull F : score only the best clusters up to share F of the vocabulary
 *              (default 0 = all = exact; lossy, opt-in: docs/lossy_options.md)
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define KMAX 9   /* most positions in one batched step (draft K + 1) */

/* ---------- model ---------- */
typedef struct { const uint8_t *p; int rows, cols; const int8_t *br; } qmat_t;   /* Q8_0: rows x cols/32 blocks of 34 bytes;
                                                                         * br: each row's exponent base (E52) */
typedef struct {
    const float *ln_in, *ln_pa, *ln_pf, *ln_ff, *qn, *kn;
    qmat_t wq, wk, wv, wo, wg, wu, wd;
} layer_t;

static int GEMMA, NOQKN, UNTIED, MORSE, D, NL, NH, NKV, HD, FF, V, WINDOW, STOP0, STOP1, QD, KVD, NCLU;
static float ROPE_L, ROPE_G, ASCALE;
static const int32_t *TOK_OF, *POS_OF, *CSTART;
static const float *CENT, *LN_FINAL, *LN_UNIT;
static qmat_t EMB, LMH;
static layer_t *L;

static const uint8_t *g_p;   /* file cursor */
static const uint8_t *take(size_t n) {
    uintptr_t a = (uintptr_t)g_p;
    a = (a + 63) & ~(uintptr_t)63;
    g_p = (const uint8_t *)a + n;
    return (const uint8_t *)a;
}
static qmat_t take_q(int rows, int cols) { qmat_t m = {take((size_t)rows * (cols / 32) * 34), rows, cols, NULL}; return m; }
static const float *take_f(int n) { return (const float *)take((size_t)n * 4); }

static const int8_t *row_bases(const uint8_t *p, int rows, int nb);   /* E52, below */
static void load(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    struct stat st;
    fstat(fd, &st);
    const uint8_t *base = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { perror("mmap"); exit(1); }
    close(fd);
    if (memcmp(base, "Q3PI", 4)) { fprintf(stderr, "error: not a q3pi file\n"); exit(1); }
    int32_t h[12];
    memcpy(h, base + 4, sizeof h);
    GEMMA = h[1] & 1; NOQKN = (h[1] >> 1) & 1; UNTIED = (h[1] >> 2) & 1; MORSE = (h[1] >> 3) & 1;   /* header flags */
    D = h[2]; NL = h[3]; NH = h[4]; NKV = h[5]; HD = h[6]; FF = h[7]; V = h[8];
    WINDOW = h[9]; STOP0 = h[10]; STOP1 = h[11];
    float fl[3];
    memcpy(fl, base + 4 + sizeof h, sizeof fl);
    ROPE_L = fl[0]; ROPE_G = fl[1]; ASCALE = fl[2];
    QD = NH * HD; KVD = NKV * HD;
    g_p = base + 4 + sizeof h + sizeof fl;
    TOK_OF = (const int32_t *)take((size_t)V * 4);
    POS_OF = (const int32_t *)take((size_t)V * 4);
    const int32_t *cs = (const int32_t *)take(4 * 1);
    NCLU = cs[0];
    g_p = (const uint8_t *)(cs + 1);   /* cstart follows the count directly */
    CSTART = (const int32_t *)g_p;
    g_p += (size_t)(NCLU + 1) * 4;
    CENT = take_f(NCLU * D);
    EMB = take_q(V, D);
    LMH = UNTIED ? take_q(V, D) : EMB;   /* the converter writes a separate head only when it is not tied */
    LN_FINAL = take_f(D);
    if (MORSE) LN_UNIT = take_f(D);   /* morsel: a second norm's weights, then the vector to unit length */
    L = calloc(NL, sizeof(layer_t));
    for (int l = 0; l < NL; l++) {
        layer_t *y = &L[l];
        y->ln_in = take_f(D); y->ln_pa = take_f(D);
        if (GEMMA) { y->ln_pf = take_f(D); y->ln_ff = take_f(D); }
        if (!NOQKN) { y->qn = take_f(HD); y->kn = take_f(HD); }
        y->wq = take_q(QD, D); y->wk = take_q(KVD, D); y->wv = take_q(KVD, D); y->wo = take_q(D, QD);
        y->wg = take_q(FF, D); y->wu = take_q(FF, D); y->wd = take_q(D, FF);
    }
    if ((size_t)(g_p - base) > (size_t)st.st_size) { fprintf(stderr, "error: file is short\n"); exit(1); }
#ifndef Q3_FLOATCHAIN
    /* E52: each row's exponent base, for the exact row sum's fast form (about 1 byte per row) */
    EMB.br = row_bases(EMB.p, EMB.rows, EMB.cols / 32);
    LMH.br = UNTIED ? row_bases(LMH.p, LMH.rows, LMH.cols / 32) : EMB.br;
    for (int l = 0; l < NL; l++) {
        qmat_t *ms[7] = {&L[l].wq, &L[l].wk, &L[l].wv, &L[l].wo, &L[l].wg, &L[l].wu, &L[l].wd};
        for (int i = 0; i < 7; i++) ms[i]->br = row_bases(ms[i]->p, ms[i]->rows, ms[i]->cols / 32);
    }
#endif
}

/* ---------- fp16 ---------- */
static float H2F[65536];
/* The same value as H2F[h], from bit operations for normal numbers: the 256 KB table
 * does not fit the Pi Zero's caches (E48: 1.29x on the whole token). */
static inline float h2f(uint16_t h) {
    uint32_t e = (h >> 10) & 31;
    if (e - 1u >= 30u) return H2F[h];   /* zero, subnormal, inf, nan */
    uint32_t f = ((uint32_t)(h & 0x8000) << 16) | (((uint32_t)(h & 0x7fff) << 13) + 0x38000000u);
    float v;
    memcpy(&v, &f, 4);
    return v;
}
static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static void h2f_init(void) {
    for (int i = 0; i < 65536; i++) {
        uint32_t s = (i >> 15) & 1, e = (i >> 10) & 31, m = i & 1023, f;
        float v;
        if (e == 0) { v = ldexpf((float)m, -24); H2F[i] = s ? -v : v; continue; }
        f = (e == 31) ? ((s << 31) | 0x7f800000u | (m << 13)) : ((s << 31) | ((e + 112) << 23) | (m << 13));
        memcpy(&v, &f, 4);
        H2F[i] = v;
    }
    for (int i = 0; i < 65536; i++)
        if (f2u(h2f((uint16_t)i)) != f2u(H2F[i]) && H2F[i] == H2F[i]) { fprintf(stderr, "error: h2f %04x\n", i); exit(1); }
}
/* Round a positive normal float to fp16 precision (10 mantissa bits). */
static inline float to_half_prec(float x) { return u2f((f2u(x) + 0x1000u) & 0xffffe000u); }

/* ---------- the free math levels (portable scalar forms of src/q3math.h) ---------- */
static float RSQ_T[256], RCP_T[256], EXP_T8[8];
static const float EXP2_T8P3[4] = {1.000000000e+00f, 6.931519508e-01f, 2.400347143e-01f, 5.795604363e-02f};
#define ACT_N 1024
static float ACT_T[ACT_N + 1], ACT_S[ACT_N], ACT_LO, ACT_HI, ACT_SCALE;

static double gelu_d(double x) { return 0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))); }
static double silu_d(double x) { return x / (1.0 + exp(-x)); }

static void math_init(void) {
    for (int i = 0; i < 256; i++) {
        double sc = (i >> 7) ? 2.0 : 1.0, lo = sc * (1.0 + (i & 127) / 128.0), hi = sc * (1.0 + ((i & 127) + 1) / 128.0);
        RSQ_T[i] = (float)(1.0 / sqrt(sqrt(lo * hi)));
        RCP_T[i] = (float)(1.0 / sqrt((1.0 + i / 256.0) * (1.0 + (i + 1) / 256.0)));
    }
    for (int j = 0; j < 8; j++) EXP_T8[j] = (float)exp2(j / 8.0);
    /* unbiased knots: f(x) - f''(x) h^2 / 12 (zero mean error in each segment) */
    double (*f)(double) = GEMMA ? gelu_d : silu_d;
    ACT_LO = GEMMA ? -8.0f : -16.0f;
    ACT_HI = -ACT_LO;
    ACT_SCALE = ACT_N / (ACT_HI - ACT_LO);
    double h = (double)(ACT_HI - ACT_LO) / ACT_N, d = 1e-3;
    for (int k = 0; k <= ACT_N; k++) {
        double x = ACT_LO + k * h, v = f(x);
        v -= (f(x + d) - 2 * v + f(x - d)) / (d * d) * h * h / 12.0;
        ACT_T[k] = (float)v;
    }
    for (int k = 0; k < ACT_N; k++) ACT_S[k] = ACT_T[k + 1] - ACT_T[k];
}

static inline float rsqrt_tab(float x) {
    uint32_t b = f2u(x);
    int e = (int)((b >> 23) & 255) - 127, odd = e & 1, k = (e - odd) / 2;
    float y = u2f(f2u(RSQ_T[(odd << 7) | ((b >> 16) & 127)]) - ((uint32_t)k << 23));
    return y * (1.5f - 0.5f * x * y * y);
}
static inline float rcp_tab(float x) {
    uint32_t b = f2u(x);
    int e = (int)((b >> 23) & 255) - 127;
    float y = u2f(f2u(RCP_T[(b >> 15) & 255]) - ((uint32_t)e << 23));
    return y * (2.0f - x * y);
}
static inline float exp_tab(float x) {
    x = x < -87.0f ? -87.0f : (x > 88.0f ? 88.0f : x);
    float t = x * 1.44269504f, n = floorf(t), fr = t - n;
    int j = (int)(fr * 8.0f);
    float r = fr - (float)j * 0.125f;
    float p = EXP_T8[j] * (((EXP2_T8P3[3] * r + EXP2_T8P3[2]) * r + EXP2_T8P3[1]) * r + EXP2_T8P3[0]);
    return p * u2f((uint32_t)((int32_t)n + 127) << 23);
}
static inline float act_tab(float x) {
    if (x <= ACT_LO) return 0.0f;
    if (x >= ACT_HI) return x;
    float u = (x - ACT_LO) * ACT_SCALE;
    int k = (int)u;
    if (k >= ACT_N) k = ACT_N - 1;
    return ACT_T[k] + (u - (float)k) * ACT_S[k];
}
static void sincos_poly(float x, float *s, float *c) {
    float y = x * 0.636619772367581343f;
    /* nearbyintf without the library call (E54): for |y| < 2^22, adding and taking away 1.5 * 2^23
     * rounds to the nearest integer, ties to even (a -0 for +0 changes nothing below) */
    volatile float big = 12582912.0f;
    float q = fabsf(y) < 4194304.0f ? (y + big) - big : nearbyintf(y);
    float r = x - q * 1.5703125f;
    r -= q * 4.837512969970703125e-4f;
    r -= q * 7.54978995489188216e-8f;
    float r2 = r * r;
    float sp = r * (1.0f + r2 * (-1.0f / 6.0f + r2 * (1.0f / 120.0f + r2 * (-1.0f / 5040.0f))));
    float cp = 1.0f + r2 * (-0.5f + r2 * (1.0f / 24.0f + r2 * (-1.0f / 720.0f + r2 * (1.0f / 40320.0f))));
    int qi = (int)q & 3;
    float ss = (qi & 1) ? cp : sp, cc = (qi & 1) ? sp : cp;
    if (qi == 1 || qi == 2) cc = -cc;
    if (qi >= 2) ss = -ss;
    *s = ss; *c = cc;
}

/* ---------- kernels ---------- */
static void rmsnorm(float *o, const float *x, const float *w, int n) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = rsqrt_tab(ss / n + 1e-6f);
#if defined(__ARM_FEATURE_SIMD32) && !defined(__ARM_NEON) && defined(__ARM_FP) && !defined(__aarch64__)
    if (n % 8 == 0 && n > 0) {   /* (x * r) * w, 8 elements per vmul (FPSCR.LEN = 8): the same roundings (E54) */
        uint32_t old, tmp;
        int k = n;
        const float *xp = x, *wp = w;
        float *op = o;
        __asm__ volatile(
            "vmov s0, %[r]\n\t"
            "vmrs %[old], fpscr\n\t"
            "bic %[tmp], %[old], #0x370000\n\t"
            "orr %[tmp], %[tmp], #0x70000\n\t"
            "vmsr fpscr, %[tmp]\n"
            "1:\n\t"
            "vldmia %[x]!, {s8-s15}\n\t"
            "vldmia %[w]!, {s16-s23}\n\t"
            "vmul.f32 s8, s8, s0\n\t"
            "vmul.f32 s8, s8, s16\n\t"
            "subs %[k], %[k], #8\n\t"
            "vstmia %[o]!, {s8-s15}\n\t"
            "bne 1b\n\t"
            "vmsr fpscr, %[old]\n\t"
            : [x] "+r"(xp), [w] "+r"(wp), [o] "+r"(op), [k] "+r"(k), [old] "=&r"(old), [tmp] "=&r"(tmp)
            : [r] "r"(r)
            : "cc", "memory", "s0", "s8", "s9", "s10", "s11", "s12", "s13", "s14", "s15",
              "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23");
        return;
    }
#endif
    for (int i = 0; i < n; i++) o[i] = (x[i] * r) * w[i];
}

/* morsel (G2): the head reads F.normalize(norm2(h)): times the second norm's weights (its 1/rms
 * cancels in the unit vector), then to unit length (torch: x / max(|x|, 1e-12)). The head scale
 * (x8) is folded into the head weights by the converter. */
static void unit_head_input(float *x) {
    float ss = 0.0f;
    for (int i = 0; i < D; i++) { x[i] *= LN_UNIT[i]; ss += x[i] * x[i]; }
    float r = 1.0f / fmaxf(sqrtf(ss), 1e-12f);
    for (int i = 0; i < D; i++) x[i] *= r;
}

/* Block-32 int8 activation: q = round(x / d), d = amax / 127 at fp16 precision. */
/* lrintf for |x| < 2^22 in round-to-nearest mode: adding 1.5 * 2^23 rounds to an integer (ties to
 * even) and leaves it in the low mantissa bits. The same integer as lrintf, without the library call. */
static inline int32_t rint_small(float x) {
    float y = x + 12582912.0f;
    uint32_t u;
    memcpy(&u, &y, 4);
    return (int32_t)(u - 0x4b400000u);
}
static void quant_act(const float *x, int n, int8_t *q, float *d) {
    for (int b = 0; b < n / 32; b++) {
        const float *xb = x + b * 32;
        float amax = 0;
        for (int i = 0; i < 32; i++) { float a = fabsf(xb[i]); if (a > amax) amax = a; }   /* = fmaxf: no NaNs */
        float db = amax / 127.0f, id = db > 0 ? 1.0f / db : 0.0f;
        d[b] = to_half_prec(db);
        for (int i = 0; i < 32; i++) q[b * 32 + i] = (int8_t)rint_small(xb[i] * id);
    }
}

/* Exact int32 dot product of 32 int8 pairs (values in -127..127), with the best
 * instructions the target has. All versions give the same integer. */
static inline int32_t dot32_i8(const int8_t *a, const int8_t *b) {
#if defined(__AVX2__)
    __m256i va = _mm256_loadu_si256((const __m256i *)a), vb = _mm256_loadu_si256((const __m256i *)b);
    /* maddubs multiplies unsigned by signed: use |a| and b with the sign of a */
    __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(va, va), _mm256_sign_epi8(vb, va));
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return _mm_cvtsi128_si32(s);
#elif defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), vld1q_s8(a), vld1q_s8(b));
    acc = vdotq_s32(acc, vld1q_s8(a + 16), vld1q_s8(b + 16));
    return vaddvq_s32(acc);
#elif defined(__ARM_NEON)
    int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16), b0 = vld1q_s8(b), b1 = vld1q_s8(b + 16);
    int16x8_t p0 = vmlal_s8(vmull_s8(vget_low_s8(a0), vget_low_s8(b0)), vget_high_s8(a0), vget_high_s8(b0));
    int16x8_t p1 = vmlal_s8(vmull_s8(vget_low_s8(a1), vget_low_s8(b1)), vget_high_s8(a1), vget_high_s8(b1));
    int32x4_t s4 = vpadalq_s16(vpaddlq_s16(p0), p1);   /* each int16 lane is at most 2 * 127 * 127 */
#if defined(__aarch64__)
    return vaddvq_s32(s4);
#else
    int32x2_t s2 = vadd_s32(vget_low_s32(s4), vget_high_s32(s4));
    return vget_lane_s32(vpadd_s32(s2, s2), 0);
#endif
#elif defined(__ARM_FEATURE_SIMD32)
    /* ARMv6 (Pi Zero, Pi 1): SXTB16 unpacks bytes 0,2 (or 1,3 with ROR #8) into two
     * int16 lanes, SMLAD adds both products; two accumulators hide SMLAD's latency.
     * 2.0x the plain loop with PLD in the callers (E48). */
    int32_t s0 = 0, s1 = 0;
    for (int i = 0; i < 32; i += 4) {
        uint32_t wa, wb, ua, ub, va, vb;
        memcpy(&wa, a + i, 4);
        memcpy(&wb, b + i, 4);
        __asm__("sxtb16 %0, %2\n\tsxtb16 %1, %2, ror #8" : "=&r"(ua), "=r"(va) : "r"(wa));
        __asm__("sxtb16 %0, %2\n\tsxtb16 %1, %2, ror #8" : "=&r"(ub), "=r"(vb) : "r"(wb));
        __asm__("smlad %0, %1, %2, %0" : "+r"(s0) : "r"(ua), "r"(ub));
        __asm__("smlad %0, %1, %2, %0" : "+r"(s1) : "r"(va), "r"(vb));
    }
    return s0 + s1;
#else
    int32_t s = 0;
    for (int i = 0; i < 32; i++) s += (int32_t)a[i] * b[i];
    return s;
#endif
}

/* ARM11 has no hardware prefetcher: ask for the weights 64 bytes ahead (E48). */
#if defined(__ARM_FEATURE_SIMD32) && !defined(__ARM_NEON)
#define PREFETCH_W(p) __builtin_prefetch((const char *)(p) + 64)
#else
#define PREFETCH_W(p) ((void)0)
#endif

#if defined(__ARM_FEATURE_SIMD32) && !defined(__ARM_NEON)
/* Two weight rows against one activation block: the activations are loaded and
 * unpacked once for both rows. Each row's integer is the same as dot32_i8's. */
static inline void dot32x2_i8(const int8_t *a0, const int8_t *a1, const int8_t *b, int32_t *o0, int32_t *o1) {
    int32_t p0 = 0, p1 = 0, q0 = 0, q1 = 0;
    for (int i = 0; i < 32; i += 4) {
        uint32_t wb, w0, w1, ub, vb, u0, v0, u1, v1;
        memcpy(&wb, b + i, 4);
        memcpy(&w0, a0 + i, 4);
        memcpy(&w1, a1 + i, 4);
        __asm__("sxtb16 %0, %2\n\tsxtb16 %1, %2, ror #8" : "=&r"(ub), "=r"(vb) : "r"(wb));
        __asm__("sxtb16 %0, %2\n\tsxtb16 %1, %2, ror #8" : "=&r"(u0), "=r"(v0) : "r"(w0));
        __asm__("sxtb16 %0, %2\n\tsxtb16 %1, %2, ror #8" : "=&r"(u1), "=r"(v1) : "r"(w1));
        __asm__("smlad %0, %1, %2, %0" : "+r"(p0) : "r"(u0), "r"(ub));
        __asm__("smlad %0, %1, %2, %0" : "+r"(p1) : "r"(v0), "r"(vb));
        __asm__("smlad %0, %1, %2, %0" : "+r"(q0) : "r"(u1), "r"(ub));
        __asm__("smlad %0, %1, %2, %0" : "+r"(q1) : "r"(v1), "r"(vb));
    }
    *o0 = p0 + p1;
    *o1 = q0 + q1;
}
#define MATVEC_TWO_ROWS 1
#endif

/* ---------- E52: the exact row sum (the reference arithmetic, both builds) ----------
 * y = sum over blocks b of scale_b * xd_b * s_b, computed exactly and rounded once to fp32 (round to
 * nearest even, subnormals and overflow included). scale_b is fp16 (an 11-bit integer m_f times a
 * power of two), xd_b is q3pi's activation scale (fp16 precision: 11 bits), s_b the block's int32
 * dot product (|s| < 2^19). Each term is an integer of at most 41 bits times 2^e; the terms are added
 * exactly: in an int64 when their exponents spread by at most 15 (the common case), else in a 512-bit
 * integer. -DQ3_FLOATCHAIN restores the old per-block float chain. */

/* mag >> sh, rounded to nearest, ties to even (sh may be <= 0: then exact, mag << -sh). */
static inline uint64_t rne_shr(uint64_t mag, int sh) {
    if (sh <= 0) return mag << -sh;
    if (sh > 64) return 0;
    if (sh == 64) return mag > 0x8000000000000000ull ? 1 : 0;   /* the half is 2^63; q = 0 is even */
    uint64_t q = mag >> sh, rem = mag & ((1ull << sh) - 1), half = 1ull << (sh - 1);
    return q + (rem > half || (rem == half && (q & 1)));
}

/* Round (-1)^neg * mag * 2^e2 (mag < 2^64) to the nearest fp32, ties to even, with subnormals and
 * overflow to infinity: the one rounding of the exact row sum. */
static float round_f32(int neg, uint64_t mag, int e2) {
    uint32_t bits = 0;
    if (mag) {
        int top = 63 - __builtin_clzll(mag);
        int E = top + e2 + 127;                     /* biased exponent, if the result is normal */
        if (E >= 1) {
            uint64_t m = rne_shr(mag, top - 23);    /* 24 bits (or 2^24 after a carry) */
            if (m >> 24) { m >>= 1; E++; }
            bits = E >= 255 ? 0x7f800000u : ((uint32_t)E << 23) | ((uint32_t)m & 0x7fffffu);
        } else {
            uint64_t m = rne_shr(mag, -(e2 + 149)); /* in units of 2^-149; 2^23 is the smallest normal */
            bits = (uint32_t)m;
        }
    }
    if (neg) bits |= 0x80000000u;
    return u2f(bits);
}

/* scale (fp16) as m * 2^e, m an integer < 2^11 */
static inline int f16_split(uint16_t h, int *e) {
    int ex = (h >> 10) & 31, m = h & 1023;
    if (ex == 0) { *e = 1 - 25; return m; }         /* subnormal (or zero) */
    *e = ex - 25;
    return m | 1024;
}

/* the general case: a 512-bit two's-complement integer, least significant bit 2^ebase */
static float exact_row_big(const int64_t *q, const int *e, int n) {
    uint32_t acc[16] = {0};
    int ebase = 1 << 30;
    for (int i = 0; i < n; i++) if (q[i] && e[i] < ebase) ebase = e[i];
    if (ebase == 1 << 30) return 0.0f;
    for (int i = 0; i < n; i++) {
        if (!q[i]) continue;
        int d = e[i] - ebase;                       /* 0 .. ~290 for fp16 x fp32 exponents: < 512 - 128 */
        uint64_t mag = q[i] < 0 ? (uint64_t)(-q[i]) : (uint64_t)q[i];
        uint32_t limb[4] = {(uint32_t)mag, (uint32_t)(mag >> 32), 0, 0};
        int w = d / 32, b = d % 32;
        uint32_t sh[4];
        sh[0] = limb[0] << b;
        sh[1] = (limb[1] << b) | (b ? limb[0] >> (32 - b) : 0);
        sh[2] = b ? limb[1] >> (32 - b) : 0;
        sh[3] = 0;
        uint64_t c = 0;
        if (q[i] > 0) {   /* E59: stop once the carry is gone past the term's own words (the same sum) */
            for (int k = 0; k < 16 - w; k++) {
                c += (uint64_t)acc[w + k] + (k < 4 ? sh[k] : 0);
                acc[w + k] = (uint32_t)c; c >>= 32;
                if (k >= 2 && !c) break;
            }
        } else {
            int64_t br = 0;
            for (int k = 0; k < 16 - w; k++) {
                int64_t t = (int64_t)acc[w + k] - (k < 4 ? sh[k] : 0) + br;
                acc[w + k] = (uint32_t)t; br = t < 0 ? -1 : 0;
                if (k >= 2 && !br) break;
            }
        }
    }
    int neg = acc[15] >> 31;
    if (neg) {                                      /* magnitude of a negative value */
        uint64_t c = 1;
        for (int k = 0; k < 16; k++) { c += (uint32_t)~acc[k]; acc[k] = (uint32_t)c; c >>= 32; }
    }
    int topw = 15;
    while (topw >= 0 && !acc[topw]) topw--;
    if (topw < 0) return 0.0f;
    /* the top 64 bits, the rest as a sticky bit in bit 0 */
    int tb = 31 - __builtin_clz(acc[topw]) + 32 * topw;     /* top bit index */
    int lo = tb - 62;                                        /* keep bits lo .. tb (63 bits) */
    /* bits lo .. tb with word operations (E59; the same bits as one at a time) */
    int l0 = lo > 0 ? lo : 0, wl = l0 / 32, bl = l0 % 32;
    uint64_t w0 = acc[wl], w1 = wl + 1 < 16 ? acc[wl + 1] : 0, w2 = wl + 2 < 16 ? acc[wl + 2] : 0;
    uint64_t mag = (w0 >> bl) | (w1 << (32 - bl)) | (bl ? w2 << (64 - bl) : 0);
    if (tb - l0 < 63) mag &= (2ull << (tb - l0)) - 1;
    int sticky = bl ? (acc[wl] & ((1u << bl) - 1)) != 0 : 0;
    for (int k = 0; k < wl && !sticky; k++) sticky = acc[k] != 0;
    int e2 = ebase + (lo > 0 ? lo : 0);
    if (sticky) { mag = (mag << 1) | 1; e2--; }             /* below every rounding position */
    return round_f32(neg, mag, e2);
}

static float exact_row(const uint8_t *row, int nb, const int8_t *xq, const float *xd) {
    int64_t q[256];
    int e[256], emin = 1 << 30, emax = -(1 << 30), fast = nb <= 256;
    for (int b = 0; b < nb && b < 256; b++) {
        uint16_t hs;
        memcpy(&hs, row + b * 34, 2);
        int ef, mf = f16_split(hs, &ef);
        int32_t s = dot32_i8((const int8_t *)(row + b * 34 + 2), xq + b * 32);
        uint32_t d = f2u(xd[b]);
        int ex = (d >> 23) & 255;
        int64_t mx;
        int ed;
        if (ex == 0) { mx = d & 0x7fffff; ed = 1 - 150; }   /* subnormal xd (or zero) */
        else { mx = (d & 0x7fffff) | 0x800000; ed = ex - 150; }
        if (mx && !(mx & 0x1fff)) { mx >>= 13; ed += 13; }  /* fp16 precision: an 11-bit integer */
        else if (mx) fast = 0;
        int64_t v = (int64_t)mf * mx * s;                   /* exact: < 2^(11 + 24 + 19) */
        if (hs & 0x8000) v = -v;
        if (d >> 31) v = -v;
        q[b] = v;
        e[b] = ef + ed;
        if (v) { if (e[b] < emin) emin = e[b]; if (e[b] > emax) emax = e[b]; }
    }
    if (emin == 1 << 30) return 0.0f;
    if (fast && emax - emin <= 15) {                         /* |terms| < 2^41, x 2^15, x 64 < 2^63 */
        int64_t acc = 0;
        for (int b = 0; b < nb; b++) if (q[b]) acc += q[b] * ((int64_t)1 << (e[b] - emin));
        return round_f32(acc < 0, acc < 0 ? (uint64_t)(-acc) : (uint64_t)acc, emin);
    }
    return exact_row_big(q, e, nb);
}

/* The fast form of exact_row (the same value): each row's exponent base precomputed (br, the smallest
 * exponent of its scales), each input's xd split once (xprep), one pass per row: the terms shifted by
 * at most 15 into an int64. A row that needs more, or an input outside the fp16-precision domain, goes
 * to exact_row. */
static const int8_t *row_bases(const uint8_t *p, int rows, int nb) {
    int8_t *br = malloc((size_t)rows);
    for (int r = 0; r < rows; r++) {
        int m = 127;
        for (int b = 0; b < nb; b++) {
            uint16_t h;
            memcpy(&h, p + ((size_t)r * nb + b) * 34, 2);
            int ef, mf = f16_split(h, &ef);
            if (mf && ef < m) m = ef;
        }
        br[r] = (int8_t)(m == 127 ? 0 : m);
    }
    return br;
}

typedef struct { int ok, bx, ermax; int32_t mx[256]; int16_t er[256]; } xprep_t;
static void xprep(xprep_t *P, const float *xd, int nb) {
    int ex[256], bx = 1 << 30;
    P->ok = nb <= 256;
    for (int b = 0; b < nb && P->ok; b++) {
        uint32_t d = f2u(xd[b]);
        int e = (d >> 23) & 255;
        if (!d) { P->mx[b] = 0; ex[b] = 0; continue; }
        if ((d >> 31) || e == 0 || e == 255 || (d & 0x1fffu)) { P->ok = 0; break; }
        P->mx[b] = (int32_t)(((d & 0x7fffffu) | 0x800000u) >> 13);
        ex[b] = e - 137;
        if (ex[b] < bx) bx = ex[b];
    }
    if (!P->ok) return;
    if (bx == 1 << 30) bx = 0;
    P->bx = bx;
    P->ermax = 0;
    for (int b = 0; b < nb; b++) {
        P->er[b] = (int16_t)(P->mx[b] ? ex[b] - bx : 0);
        if (P->er[b] > P->ermax) P->ermax = P->er[b];
    }
}

/* E59: the same terms in a 128-bit two's-complement accumulator (hi:lo), for inputs whose scales
 * spread too far for the int64 form (morsel G2's down_proj input: up to 23 octaves). Shifts up to 62:
 * |t| < 2^41, so each shifted term is < 2^103 and 64 of them < 2^109. Returns 0 if a shift is larger
 * (the caller then uses exact_row). The sum is exact; round_f128 rounds it once, as round_f32. */
static inline int e52_add_wide(uint64_t *lo, int64_t *hi, uint16_t h, int32_t s, int br, const xprep_t *P, int b) {
    int e16 = (h >> 10) & 31, m = h & 1023;
    int mf = e16 ? m | 1024 : m, ef = e16 ? e16 - 25 : -24;
    int64_t t = (int64_t)(mf * P->mx[b]) * s;
    if (h >> 15) t = -t;
    if (!t) return 1;
    int d = ef - br + P->er[b];
    if (d < 0 || d > 62) return 0;
    uint64_t tl = (uint64_t)t << d;                     /* the low word of t * 2^d */
    int64_t th = d ? t >> (64 - d) : (t < 0 ? -1 : 0);  /* the high word (arithmetic shift) */
    uint64_t nl = *lo + tl;
    *hi += th + (nl < tl);
    *lo = nl;
    return 1;
}
static float round_f128(uint64_t lo, int64_t hi, int e2) {
    int neg = hi < 0;
    if (neg) { lo = ~lo + 1; hi = (int64_t)(~(uint64_t)hi + (lo == 0)); }   /* the magnitude */
    uint64_t uh = (uint64_t)hi;
    if (!uh) return round_f32(neg, lo, e2);
    int top = 63 - __builtin_clzll(uh), sh = top + 2;   /* keep the top 63 of 65 + top bits (2 <= sh <= 65) */
    uint64_t mag;
    int sticky;
    if (sh < 64) { mag = (uh << (64 - sh)) | (lo >> sh); sticky = (lo & ((1ull << sh) - 1)) != 0; }
    else if (sh == 64) { mag = uh; sticky = lo != 0; }
    else { mag = uh >> 1; sticky = lo != 0 || (uh & 1); }
    e2 += sh;
    if (sticky) { mag = (mag << 1) | 1; e2--; }           /* below every rounding position */
    return round_f32(neg, mag, e2);
}

/* term of one block, added to acc; returns 0 if its shift would exceed 15 */
static inline int e52_add(int64_t *acc, uint16_t h, int32_t s, int br, const xprep_t *P, int b) {
    int e16 = (h >> 10) & 31, m = h & 1023;
    int mf = e16 ? m | 1024 : m, ef = e16 ? e16 - 25 : -24;
    int64_t t = (int64_t)(mf * P->mx[b]) * s;          /* < 2^41; 0 if any factor is 0 */
    int64_t sg = -(int64_t)(h >> 15);                   /* 0 or -1 */
    t = (t ^ sg) - sg;                                  /* the scale's sign */
    int d = ef - br + P->er[b];                         /* >= 0 whenever t != 0 */
    *acc += (int64_t)((uint64_t)t << (d & 15));
    return !(t && d > 15);
}

#ifdef Q3_FLOATCHAIN
#define Q3_ROWSUM_CHAIN 1
#endif

/* y[r] = sum over blocks of dw * dx * (int32 dot of 32 int8 pairs), rows [r0, r1). */
static void matvec_rows(float *y, const qmat_t *W, int r0, int r1, const int8_t *xq, const float *xd) {
    int nb = W->cols / 32;
#ifndef Q3_ROWSUM_CHAIN
    {
        xprep_t P;
        xprep(&P, xd, nb);
        int r = r0;
        if (!P.ok || !W->br) {
            for (; r < r1; r++) y[r - r0] = exact_row(W->p + (size_t)r * nb * 34, nb, xq, xd);
            return;
        }
        if (P.ermax > 10) {   /* E59: a wide input: every row in 128 bits, the dots computed once */
#pragma omp parallel for schedule(static) if (r1 - r >= 256)
            for (int rr = r; rr < r1; rr++) {
                const uint8_t *row = W->p + (size_t)rr * nb * 34;
                uint64_t lo = 0;
                int64_t hi = 0;
                int ok = 1, br = W->br[rr];
                for (int b = 0; b < nb; b++) {
                    const uint8_t *blk = row + b * 34;
                    PREFETCH_W(blk);
                    uint16_t h;
                    memcpy(&h, blk, 2);
                    ok &= e52_add_wide(&lo, &hi, h, dot32_i8((const int8_t *)(blk + 2), xq + b * 32), br, &P, b);
                }
                y[rr - r0] = ok ? round_f128(lo, hi, br + P.bx) : exact_row(row, nb, xq, xd);
            }
            return;
        }
#ifdef MATVEC_TWO_ROWS
        for (; r + 1 < r1; r += 2) {   /* two rows per pass (E48), the activations unpacked once */
            const uint8_t *row0 = W->p + (size_t)r * nb * 34, *row1 = row0 + (size_t)nb * 34;
            int64_t a0 = 0, a1 = 0;
            int ok0 = 1, ok1 = 1, br0 = W->br[r], br1 = W->br[r + 1];
            for (int b = 0; b < nb; b++) {
                const uint8_t *blk0 = row0 + b * 34, *blk1 = row1 + b * 34;
                PREFETCH_W(blk0);
                PREFETCH_W(blk1);
                uint16_t h0, h1;
                memcpy(&h0, blk0, 2);
                memcpy(&h1, blk1, 2);
                int32_t s0, s1;
                dot32x2_i8((const int8_t *)(blk0 + 2), (const int8_t *)(blk1 + 2), xq + b * 32, &s0, &s1);
                ok0 &= e52_add(&a0, h0, s0, br0, &P, b);
                ok1 &= e52_add(&a1, h1, s1, br1, &P, b);
            }
            y[r - r0] = ok0 ? round_f32(a0 < 0, a0 < 0 ? (uint64_t)(-a0) : (uint64_t)a0, br0 + P.bx)
                            : exact_row(row0, nb, xq, xd);
            y[r + 1 - r0] = ok1 ? round_f32(a1 < 0, a1 < 0 ? (uint64_t)(-a1) : (uint64_t)a1, br1 + P.bx)
                                : exact_row(row1, nb, xq, xd);
        }
#endif
#pragma omp parallel for schedule(static) if (r1 - r >= 256)
        for (int rr = r; rr < r1; rr++) {
            const uint8_t *row = W->p + (size_t)rr * nb * 34;
            int64_t a = 0;
            int ok = 1, br = W->br[rr];
            for (int b = 0; b < nb; b++) {
                const uint8_t *blk = row + b * 34;
                PREFETCH_W(blk);
                uint16_t h;
                memcpy(&h, blk, 2);
                ok &= e52_add(&a, h, dot32_i8((const int8_t *)(blk + 2), xq + b * 32), br, &P, b);
            }
            y[rr - r0] = ok ? round_f32(a < 0, a < 0 ? (uint64_t)(-a) : (uint64_t)a, br + P.bx)
                            : exact_row(row, nb, xq, xd);
        }
        return;
    }
#endif
#ifdef MATVEC_TWO_ROWS
    /* ARMv6: two rows per pass (E48). Each row's sum is formed in the same order as
     * below, so the results are identical. */
    for (; r0 + 1 < r1; r0 += 2) {
        const uint8_t *row0 = W->p + (size_t)r0 * nb * 34, *row1 = row0 + (size_t)nb * 34;
        float acc0 = 0, acc1 = 0;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk0 = row0 + b * 34, *blk1 = row1 + b * 34;
            PREFETCH_W(blk0);
            PREFETCH_W(blk1);
            uint16_t h0, h1;
            memcpy(&h0, blk0, 2);
            memcpy(&h1, blk1, 2);
            int32_t s0, s1;
            dot32x2_i8((const int8_t *)(blk0 + 2), (const int8_t *)(blk1 + 2), xq + b * 32, &s0, &s1);
            acc0 += h2f(h0) * xd[b] * (float)s0;
            acc1 += h2f(h1) * xd[b] * (float)s1;
        }
        *y++ = acc0;
        *y++ = acc1;
    }
#endif
#pragma omp parallel for schedule(static) if (r1 - r0 >= 256)
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = W->p + (size_t)r * nb * 34;
        float acc = 0;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = row + b * 34;
            PREFETCH_W(blk);
            uint16_t hs;
            memcpy(&hs, blk, 2);
            const int8_t *q = (const int8_t *)(blk + 2), *xb = xq + b * 32;
            int32_t s = dot32_i8(q, xb);
            acc += h2f(hs) * xd[b] * (float)s;
        }
        y[r - r0] = acc;
    }
}
#ifdef Q3_QPU
#ifdef Q3_ROWSUM_CHAIN
#error "the QPU kernels implement the exact row sum (E52); -DQ3_FLOATCHAIN is for CPU builds only"
#endif
#include "q3qpu.h"
#endif
static void matvec(float *y, const qmat_t *W, const int8_t *xq, const float *xd) {
#ifdef Q3_QPU
    if (qpu_matvec(y, W, xq, xd, matvec_rows)) return;
#endif
    matvec_rows(y, W, 0, W->rows, xq, xd);
}

/* Y[t][r] for n positions: each weight row is read once and used for all n
 * activation vectors (xq[t] has W->cols values, xd[t] W->cols/32 scales). The
 * arithmetic for each (t, r) is the same as matvec_rows, so results are identical. */
static void matmul_n(float *Y, const qmat_t *W, const int8_t *xq, const float *xd, int n) {
#ifdef Q3_QPU
    if (n == 1 && qpu_matvec(Y, W, xq, xd, matvec_rows)) return;   /* bit-identical to the ARM (E50, E52) */
    if (n == 2 && qpu_matvec2(Y, W, xq, xd, matvec_rows)) return;  /* two positions, one pass (E54) */
#endif
#ifndef Q3_ROWSUM_CHAIN
    for (int t = 0; t < n; t++)   /* E52: each position through the exact row sum */
        matvec_rows(Y + (size_t)t * W->rows, W, 0, W->rows, xq + (size_t)t * W->cols, xd + (size_t)t * (W->cols / 32));
    return;
#endif
    int nb = W->cols / 32, rows = W->rows, r0 = 0;
#ifdef MATVEC_TWO_ROWS
    /* ARMv6: two rows per pass, as in matvec_rows; same order per (t, r) (E48). */
    for (; r0 + 1 < rows; r0 += 2) {
        const uint8_t *row0 = W->p + (size_t)r0 * nb * 34, *row1 = row0 + (size_t)nb * 34;
        float acc0[KMAX] = {0}, acc1[KMAX] = {0};
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk0 = row0 + b * 34, *blk1 = row1 + b * 34;
            PREFETCH_W(blk0);
            PREFETCH_W(blk1);
            uint16_t h0, h1;
            memcpy(&h0, blk0, 2);
            memcpy(&h1, blk1, 2);
            float dw0 = h2f(h0), dw1 = h2f(h1);
            for (int t = 0; t < n; t++) {
                const int8_t *xb = xq + (size_t)t * W->cols + b * 32;
                int32_t s0, s1;
                dot32x2_i8((const int8_t *)(blk0 + 2), (const int8_t *)(blk1 + 2), xb, &s0, &s1);
                float dx = xd[(size_t)t * nb + b];
                acc0[t] += dw0 * dx * (float)s0;
                acc1[t] += dw1 * dx * (float)s1;
            }
        }
        for (int t = 0; t < n; t++) {
            Y[(size_t)t * rows + r0] = acc0[t];
            Y[(size_t)t * rows + r0 + 1] = acc1[t];
        }
    }
#endif
#pragma omp parallel for schedule(static) if (rows - r0 >= 256)
    for (int r = r0; r < rows; r++) {
        const uint8_t *row = W->p + (size_t)r * nb * 34;
        float acc[KMAX] = {0};
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = row + b * 34;
            PREFETCH_W(blk);
            uint16_t hs;
            memcpy(&hs, blk, 2);
            const int8_t *q = (const int8_t *)(blk + 2);
            float dw = h2f(hs);
            for (int t = 0; t < n; t++) {
                const int8_t *xb = xq + (size_t)t * W->cols + b * 32;
                int32_t s = dot32_i8(q, xb);
                acc[t] += dw * xd[(size_t)t * nb + b] * (float)s;
            }
        }
        for (int t = 0; t < n; t++) Y[(size_t)t * rows + r] = acc[t];
    }
}

/* o[i] += p * v[i], i < n (n a multiple of 8). On the ARM11's VFP: short vectors (FPSCR.LEN = 8),
 * one vmla for eight elements, each the same multiply-then-add (two roundings) as the scalar loop. */
static inline void axpy(float *o, const float *v, float p, int n) {
#if defined(__ARM_FEATURE_SIMD32) && !defined(__ARM_NEON) && defined(__ARM_FP) && !defined(__aarch64__)
    if ((n & 7) == 0 && n > 0) {
        uint32_t old, tmp;
        __asm__ volatile(
            "vmov s0, %[p]\n\t"
            "vmrs %[old], fpscr\n\t"
            "bic %[tmp], %[old], #0x370000\n\t"
            "orr %[tmp], %[tmp], #0x70000\n\t"
            "vmsr fpscr, %[tmp]\n"
            "1:\n\t"
            "vldmia %[o], {s8-s15}\n\t"
            "vldmia %[v]!, {s16-s23}\n\t"
            "vmla.f32 s8, s16, s0\n\t"
            "subs %[n], %[n], #8\n\t"
            "vstmia %[o]!, {s8-s15}\n\t"
            "bne 1b\n\t"
            "vmsr fpscr, %[old]\n\t"
            : [o] "+r"(o), [v] "+r"(v), [n] "+r"(n), [old] "=&r"(old), [tmp] "=&r"(tmp)
            : [p] "r"(p)
            : "cc", "memory", "s0", "s8", "s9", "s10", "s11", "s12", "s13", "s14", "s15",
              "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23");
        return;
    }
#endif
    for (int i = 0; i < n; i++) o[i] += p * v[i];
}

/* The 4 scores of 4 query heads (sharing one key head) against key k: s[h] = sum over i of
 * q4[i * 4 + h] * k[i], in i order, as the scalar loop does for each head. VFP short vectors
 * (FPSCR.LEN = 4): one vmla per i for the 4 heads. Returns 0 where the asm path is not built. */
static inline int dot4heads(float *s, const float *q4, const float *k, int n) {
#if defined(__ARM_FEATURE_SIMD32) && !defined(__ARM_NEON) && defined(__ARM_FP) && !defined(__aarch64__)
    uint32_t old, tmp, zero = 0;
    __asm__ volatile(
        "vmov s8, %[z]\n\tvmov s9, %[z]\n\tvmov s10, %[z]\n\tvmov s11, %[z]\n\t"
        "vmrs %[old], fpscr\n\t"
        "bic %[tmp], %[old], #0x370000\n\t"
        "orr %[tmp], %[tmp], #0x30000\n\t"
        "vmsr fpscr, %[tmp]\n"
        "1:\n\t"
        "vldmia %[q]!, {s16-s23}\n\t"
        "vldmia %[k]!, {s0-s1}\n\t"
        "vmla.f32 s8, s16, s0\n\t"
        "subs %[n], %[n], #2\n\t"
        "vmla.f32 s8, s20, s1\n\t"
        "bne 1b\n\t"
        "vmsr fpscr, %[old]\n\t"
        "vstmia %[s], {s8-s11}\n\t"
        : [q] "+r"(q4), [k] "+r"(k), [n] "+r"(n), [old] "=&r"(old), [tmp] "=&r"(tmp)
        : [z] "r"(zero), [s] "r"(s)
        : "cc", "memory", "s0", "s1", "s8", "s9", "s10", "s11",
          "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23");
    return 1;
#else
    (void)s; (void)q4; (void)k; (void)n;
    return 0;
#endif
}

/* ---------- state (buffers hold up to KMAX positions) ---------- */
static int CTX = 1024;
static float *X, *Hb, *Q, *K, *Vv, *ATT, *O, *G, *U, *SC, *Kc, *Vc, *LOG, *CS;
static int8_t *XQ;
static float *XD;

static void state_alloc(void) {
    int m = FF > QD ? FF : QD;
    X = malloc(4 * D * KMAX); Hb = malloc(4 * D * KMAX); O = malloc(4 * D * KMAX);
    Q = malloc(4 * QD * KMAX); ATT = malloc(4 * QD * KMAX); K = malloc(4 * KVD * KMAX); Vv = malloc(4 * KVD * KMAX);
    G = malloc(4 * FF * KMAX); U = malloc(4 * FF * KMAX); SC = malloc(4 * CTX);
    XQ = malloc((size_t)m * KMAX); XD = malloc(4 * (m / 32) * KMAX);
    Kc = malloc((size_t)NL * CTX * KVD * 4); Vc = malloc((size_t)NL * CTX * KVD * 4);
    LOG = malloc((size_t)4 * V * KMAX); CS = malloc((size_t)4 * NCLU);
}

/* ---------- two models in one process: the globals are swapped ---------- */
#define MODEL_FIELDS(F) F(int, GEMMA) F(int, NOQKN) F(int, UNTIED) F(int, MORSE) F(int, D) F(int, NL) F(int, NH) F(int, NKV) F(int, HD) F(int, FF) F(int, V) \
    F(int, WINDOW) F(int, STOP0) F(int, STOP1) F(int, QD) F(int, KVD) F(int, NCLU) F(float, ROPE_L) F(float, ROPE_G) \
    F(float, ASCALE) F(const int32_t *, TOK_OF) F(const int32_t *, POS_OF) F(const int32_t *, CSTART) \
    F(const float *, CENT) F(const float *, LN_FINAL) F(const float *, LN_UNIT) F(qmat_t, EMB) F(qmat_t, LMH) F(layer_t *, L) \
    F(float *, X) F(float *, Hb) F(float *, Q) F(float *, K) F(float *, Vv) F(float *, ATT) F(float *, O) \
    F(float *, G) F(float *, U) F(float *, SC) F(float *, Kc) F(float *, Vc) F(float *, LOG) F(float *, CS) \
    F(int8_t *, XQ) F(float *, XD)
#define DECL_F(t, n) t n;
typedef struct { MODEL_FIELDS(DECL_F) } model_t;
#define SAVE_F(t, n) m->n = n;
#define LOAD_F(t, n) n = m->n;
static void model_save(model_t *m) { MODEL_FIELDS(SAVE_F) }
static void model_use(const model_t *m) { MODEL_FIELDS(LOAD_F) }

/* The inverse frequencies depend only on the base (one local, one global): compute
 * each table once, with the same expression, so the values are bit-identical. */
static const float *rope_inv(float base) {
    static float bases[2], tab[2][256];
    static int n;
    for (int k = 0; k < n; k++)
        if (bases[k] == base) return tab[k];
    if (n == 2 || HD / 2 > 256) { fprintf(stderr, "error: rope table\n"); exit(1); }
    bases[n] = base;
    for (int i = 0; i < HD / 2; i++) tab[n][i] = 1.0f / powf(base, (float)(2 * i) / (float)HD);
    return tab[n++];
}

static void rope(float *v, int pos, float base) {
    int h = HD / 2;
    const float *invt = rope_inv(base);
    for (int i = 0; i < h; i++) {
        float inv = invt[i];
        float s, c;
        sincos_poly((float)pos * inv, &s, &c);
        float a = v[i], b = v[i + h];
        v[i] = a * c - b * s;
        v[i + h] = b * c + a * s;
    }
}

/* share of the vocabulary to score; 0 = all (exact). Default: 0.6 for Gemma 3
 * (no answer changed in 45 prompts, 1.25x on the Pi Zero, E48), 0 for the other
 * models (Qwen3-1.7B changes 2 of 5 answers at 0.6). -1 = not set on the command line. */
static float g_cull = -1;

/* Cluster scores CS[c] = sum over i of CENT[c][i] * hn[i], in i order, 8 clusters per VFP short-vector
 * vmla (FPSCR.LEN = 8) over a transposed copy of the centroids (made once). The same sums as the
 * scalar loop. Returns 0 where the asm path is not built or the shape does not fit. */
static int dot8_centroids(float *cs, const float *hn) {
#if defined(__ARM_FEATURE_SIMD32) && !defined(__ARM_NEON) && defined(__ARM_FP) && !defined(__aarch64__)
    static float *c8;
    static const float *c8_of;
    if (NCLU % 8 || D % 2) return 0;
    if (c8_of != CENT) {
        free(c8);
        c8 = malloc((size_t)NCLU * D * sizeof(float));
        if (!c8) return 0;
        for (int g = 0; g < NCLU / 8; g++)
            for (int i = 0; i < D; i++)
                for (int k = 0; k < 8; k++) c8[((size_t)g * D + i) * 8 + k] = CENT[(size_t)(g * 8 + k) * D + i];
        c8_of = CENT;
    }
    for (int g = 0; g < NCLU / 8; g++) {
        const float *a = c8 + (size_t)g * D * 8, *h = hn;
        int n = D;
        uint32_t old, tmp, zero = 0;
        float *out = cs + g * 8;
        __asm__ volatile(
            "vmov s8, %[z]\n\tvmov s9, %[z]\n\tvmov s10, %[z]\n\tvmov s11, %[z]\n\t"
            "vmov s12, %[z]\n\tvmov s13, %[z]\n\tvmov s14, %[z]\n\tvmov s15, %[z]\n\t"
            "vmrs %[old], fpscr\n\t"
            "bic %[tmp], %[old], #0x370000\n\t"
            "orr %[tmp], %[tmp], #0x70000\n\t"
            "vmsr fpscr, %[tmp]\n"
            "1:\n\t"
            "vldmia %[a]!, {s16-s31}\n\t"
            "vldmia %[h]!, {s0-s1}\n\t"
            "vmla.f32 s8, s16, s0\n\t"
            "subs %[n], %[n], #2\n\t"
            "vmla.f32 s8, s24, s1\n\t"
            "bne 1b\n\t"
            "vmsr fpscr, %[old]\n\t"
            "vstmia %[out], {s8-s15}\n\t"
            : [a] "+r"(a), [h] "+r"(h), [n] "+r"(n), [old] "=&r"(old), [tmp] "=&r"(tmp)
            : [z] "r"(zero), [out] "r"(out)
            : "cc", "memory", "s0", "s1", "s8", "s9", "s10", "s11", "s12", "s13", "s14", "s15",
              "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23",
              "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31");
    }
    return 1;
#else
    (void)cs; (void)hn;
    return 0;
#endif
}

static const float *g_sort_cs;
static int cmp_cluster(const void *a, const void *b) {
    int i = *(const int *)a, j = *(const int *)b;
    float x = g_sort_cs[i], y = g_sort_cs[j];
    if (x > y) return -1;
    if (x < y) return 1;
    return (i > j) - (i < j);
}

/* Greedy argmax of the LM head for the normed hidden state already quantized in
 * xq, xd (one position). Returns the vocabulary-sorted index. */
/* Scoring (--score, --tasks): LOG holds the whole distribution the configuration decodes from. With
 * --cull F the rows outside the chosen clusters are -inf (the culled model's distribution); the
 * cluster choice is the decoding one (scores descending, the lower index first on ties). */
static int g_scoring;
static const float *g_sort_cs2;
static int cmp_cluster2(const void *a, const void *b) {
    int i = *(const int *)a, j = *(const int *)b;
    float x = g_sort_cs2[i], y = g_sort_cs2[j];
    if (x > y) return -1;
    if (x < y) return 1;
    return (i > j) - (i < j);
}
static int lm_scoring(const float *hn, const int8_t *xq, const float *xd) {
    matvec(LOG, &LMH, xq, xd);
    if (g_cull > 0) {
        static int ord[4096];
        static uint8_t keep[1 << 20];
        if (NCLU > 4096 || V > (1 << 20)) { fprintf(stderr, "error: scoring with culling: shape\n"); exit(1); }
        if (!dot8_centroids(CS, hn))
            for (int c = 0; c < NCLU; c++) {
                float sc = 0;
                const float *ce = CENT + (size_t)c * D;
                for (int i = 0; i < D; i++) sc += ce[i] * hn[i];
                CS[c] = sc;
            }
        for (int k = 0; k < NCLU; k++) ord[k] = k;
        g_sort_cs2 = CS;
        qsort(ord, (size_t)NCLU, sizeof ord[0], cmp_cluster2);
        memset(keep, 0, (size_t)V);
        int want = (int)(g_cull * V), got = 0;
        for (int k = 0; k < NCLU && got < want; k++) {
            int c = ord[k];
            memset(keep + CSTART[c], 1, (size_t)(CSTART[c + 1] - CSTART[c]));
            got += CSTART[c + 1] - CSTART[c];
        }
        for (int i = 0; i < V; i++) if (!keep[i]) LOG[i] = -INFINITY;
    }
    int best = 0;
    for (int i = 1; i < V; i++) if (LOG[i] > LOG[best]) best = i;
    return best;
}

static int lm_argmax(const float *hn, const int8_t *xq, const float *xd) {
    int best = 0;
    float bv = -INFINITY;
    if (g_scoring) return lm_scoring(hn, xq, xd);
    if (g_cull <= 0) {
#ifdef Q3_QPU
        if (!getenv("Q3QPU_NOARGMAX") && qpu_argmax(&LMH, xq, xd, &best)) return best;   /* E50i */
#endif
        matvec(LOG, &LMH, xq, xd);
        for (int i = 0; i < V; i++) if (LOG[i] > bv) { bv = LOG[i]; best = i; }
    } else {
        int want = (int)(g_cull * V), got = 0;
        if (!dot8_centroids(CS, hn))
            for (int c = 0; c < NCLU; c++) {
                float s = 0;
                const float *ce = CENT + (size_t)c * D;
                for (int i = 0; i < D; i++) s += ce[i] * hn[i];
                CS[c] = s;
            }
#ifdef Q3_QPU
        {   /* E50m: the same clusters in the same order, their rows from the QPUs (the same values as
             * matvec_rows), then the same comparisons: the same token as the ARM's culled head */
            static int cr0[4096], cr1[4096];
            static float cs2[4096];
            static int ord[4096];
            int nsel = 0, got2 = 0;
            (void)cs2;
            /* the scan below picks the largest score, the lowest index among equal ones: the order
             * of a sort by (score descending, index ascending) (no NaN, no -inf scores) */
            for (int k = 0; k < NCLU && NCLU <= 4096; k++) ord[k] = k;
            g_sort_cs = CS;
            if (NCLU <= 4096) qsort(ord, (size_t)NCLU, sizeof ord[0], cmp_cluster);
            for (int k = 0; got2 < want && k < NCLU; k++) {
                int c = ord[k];
                cr0[nsel] = CSTART[c]; cr1[nsel] = CSTART[c + 1]; nsel++;
                got2 += CSTART[c + 1] - CSTART[c];
            }
            if (NCLU <= 4096 && !getenv("Q3QPU_NOGLAM") && qpu_argmax_lists(&LMH, cr0, cr1, nsel, xq, xd, &best))
                return best;   /* E51j: a unique maximum, found on the QPUs */
            if (NCLU <= 4096 && qpu_rows_lists(LOG, &LMH, cr0, cr1, nsel, xq, xd, matvec_rows)) {
                for (int k = 0; k < nsel; k++)
                    for (int i = cr0[k]; i < cr1[k]; i++) if (LOG[i] > bv) { bv = LOG[i]; best = i; }
                return best;
            }
        }
#endif
        while (got < want) {
            int c = 0;
            for (int k = 1; k < NCLU; k++) if (CS[k] > CS[c]) c = k;
            CS[c] = -INFINITY;
            int r0 = CSTART[c], r1 = CSTART[c + 1];
            if (r1 > r0) {
                matvec_rows(LOG, &LMH, r0, r1, xq, xd);
                for (int i = 0; i < r1 - r0; i++) if (LOG[i] > bv) { bv = LOG[i]; best = r0 + i; }
            }
            got += r1 - r0;
        }
    }
    return best;
}

/* n tokens at positions pos0 .. pos0+n-1 (n <= KMAX), causal. out[t] = the greedy
 * token after position pos0+t. Each weight row is read once for all n positions. */
static void step_multi(const int *toks, int n, int pos0, int *out) {
    float sc_emb = GEMMA && !MORSE ? sqrtf((float)D) : 1.0f;   /* morsel feeds inputs_embeds: no scale */
    for (int t = 0; t < n; t++) {
        const uint8_t *row = EMB.p + (size_t)POS_OF[toks[t]] * (D / 32) * 34;
        for (int b = 0; b < D / 32; b++) {
            uint16_t hs;
            memcpy(&hs, row + b * 34, 2);
            const int8_t *q = (const int8_t *)(row + b * 34 + 2);
            for (int i = 0; i < 32; i++) X[(size_t)t * D + b * 32 + i] = (float)q[i] * H2F[hs] * sc_emb;
        }
    }
#define QA(src, len) for (int t = 0; t < n; t++) quant_act((src) + (size_t)t * (len), len, XQ + (size_t)t * (len), XD + (size_t)t * ((len) / 32))
    for (int l = 0; l < NL; l++) {
        layer_t *y = &L[l];
        int glob = !GEMMA || l % 6 == 5;
        for (int t = 0; t < n; t++) rmsnorm(Hb + (size_t)t * D, X + (size_t)t * D, y->ln_in, D);
        QA(Hb, D);
        matmul_n(Q, &y->wq, XQ, XD, n); matmul_n(K, &y->wk, XQ, XD, n); matmul_n(Vv, &y->wv, XQ, XD, n);
        float base = glob ? ROPE_G : ROPE_L;
        float *kc = Kc + (size_t)l * CTX * KVD, *vc = Vc + (size_t)l * CTX * KVD;
        for (int t = 0; t < n; t++) {
            float *qt = Q + (size_t)t * QD, *kt = K + (size_t)t * KVD;
            if (!NOQKN) {
                for (int h = 0; h < NH; h++) rmsnorm(qt + h * HD, qt + h * HD, y->qn, HD);
                for (int h = 0; h < NKV; h++) rmsnorm(kt + h * HD, kt + h * HD, y->kn, HD);
            }
            for (int h = 0; h < NH; h++) rope(qt + h * HD, pos0 + t, base);
            for (int h = 0; h < NKV; h++) rope(kt + h * HD, pos0 + t, base);
            memcpy(kc + (size_t)(pos0 + t) * KVD, kt, 4 * KVD);
            memcpy(vc + (size_t)(pos0 + t) * KVD, Vv + (size_t)t * KVD, 4 * KVD);
        }
        for (int t = 0; t < n; t++) {
            int pos = pos0 + t;
            int lo = (!glob && WINDOW && pos - WINDOW + 1 > 0) ? pos - WINDOW + 1 : 0, nk = pos - lo + 1;
            /* 4 heads per key head: their scores together (the same sums, E51g) */
            static float q4[4 * 512], sc4[4 * 4096];
            int four = NH / NKV == 4 && HD % 2 == 0 && HD <= 512 && nk <= 4096;
            if (four) {
                for (int g = 0; g < NKV && four; g++) {
                    for (int hh = 0; hh < 4; hh++)
                        for (int i = 0; i < HD; i++) q4[i * 4 + hh] = Q[(size_t)t * QD + (g * 4 + hh) * HD + i];
                    for (int j = 0; j < nk && four; j++) {
                        float s4[4];
                        four = dot4heads(s4, q4, kc + (size_t)(lo + j) * KVD + g * HD, HD);
                        for (int hh = 0; hh < 4; hh++) sc4[(size_t)(g * 4 + hh) * nk + j] = s4[hh];
                    }
                }
            }
            for (int h = 0; h < NH; h++) {
                const float *q = Q + (size_t)t * QD + h * HD;
                int kvh = h / (NH / NKV);
                float m = -INFINITY;
                for (int j = 0; j < nk; j++) {
                    float s;
                    if (four) s = sc4[(size_t)h * nk + j];
                    else {
                        const float *kr = kc + (size_t)(lo + j) * KVD + kvh * HD;
                        s = 0;
                        for (int i = 0; i < HD; i++) s += q[i] * kr[i];
                    }
                    SC[j] = s * ASCALE;
                    if (SC[j] > m) m = SC[j];
                }
                float sum = 0;
                for (int j = 0; j < nk; j++) { SC[j] = exp_tab(SC[j] - m); sum += SC[j]; }
                float inv = rcp_tab(sum);
                float *o = ATT + (size_t)t * QD + h * HD;
                for (int i = 0; i < HD; i++) o[i] = 0;
                for (int j = 0; j < nk; j++) {
                    const float *vr = vc + (size_t)(lo + j) * KVD + kvh * HD;
                    float p = SC[j] * inv;
                    axpy(o, vr, p, HD);
                }
            }
        }
        QA(ATT, QD);
        matmul_n(O, &y->wo, XQ, XD, n);
        for (int t = 0; t < n; t++) {
            float *ot = O + (size_t)t * D, *xt = X + (size_t)t * D;
            if (GEMMA) rmsnorm(ot, ot, y->ln_pa, D);
            for (int i = 0; i < D; i++) xt[i] += ot[i];
            rmsnorm(Hb + (size_t)t * D, xt, GEMMA ? y->ln_pf : y->ln_pa, D);
        }
        QA(Hb, D);
        matmul_n(G, &y->wg, XQ, XD, n); matmul_n(U, &y->wu, XQ, XD, n);
        for (size_t i = 0; i < (size_t)n * FF; i++) G[i] = act_tab(G[i]) * U[i];
        QA(G, FF);
        matmul_n(O, &y->wd, XQ, XD, n);
        for (int t = 0; t < n; t++) {
            float *ot = O + (size_t)t * D, *xt = X + (size_t)t * D;
            if (GEMMA) rmsnorm(ot, ot, y->ln_ff, D);
            for (int i = 0; i < D; i++) xt[i] += ot[i];
        }
    }
    if (!out) return;   /* the caller does not need the next tokens: no LM head (E53) */
    for (int t = 0; t < n; t++) rmsnorm(Hb + (size_t)t * D, X + (size_t)t * D, LN_FINAL, D);
    if (MORSE) for (int t = 0; t < n; t++) unit_head_input(Hb + (size_t)t * D);
    if (n > 1 && g_cull <= 0) {
        /* batched LM head: one read of the head for all n positions */
        QA(Hb, D);
        matmul_n(LOG, &LMH, XQ, XD, n);
        for (int t = 0; t < n; t++) {
            const float *lg = LOG + (size_t)t * V;
            int best = 0;
            for (int i = 1; i < V; i++) if (lg[i] > lg[best]) best = i;
            out[t] = TOK_OF[best];
        }
    } else
        for (int t = 0; t < n; t++) {
            quant_act(Hb + (size_t)t * D, D, XQ, XD);
            out[t] = TOK_OF[lm_argmax(Hb + (size_t)t * D, XQ, XD)];
        }
#undef QA
}

static int step(int tok, int pos) { int o; step_multi(&tok, 1, pos, &o); return o; }
/* the KV cache for one more token, without the LM head (prompt tokens before the last; E53) */
static void step_cache(int tok, int pos) { step_multi(&tok, 1, pos, NULL); }

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static int read_line(FILE *f, int *ids, int max) {
    int n = 0, c, in = 0;
    long v = 0;
    while ((c = fgetc(f)) != EOF) {
        if (c >= '0' && c <= '9') { v = v * 10 + (c - '0'); in = 1; continue; }
        if (in && n < max) ids[n++] = (int)v;
        v = 0; in = 0;
        if (c == '\n' && n > 0) return n;
    }
    if (in && n < max) ids[n++] = (int)v;
    return n;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: q3pi MODEL.q3pi [--prompts FILE] [--n N] [--cull F] [--ctx N] [--out FILE]\n"); return 2; }
    const char *prompts = "data/prompts.ids", *outp = NULL, *draftp = NULL, *scorep = NULL, *dumpp = NULL, *tasksp = NULL;
    int dstride = 8;
    int ngen = 64, kdraft = 3;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--prompts") && i + 1 < argc) prompts = argv[++i];
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) ngen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cull") && i + 1 < argc) g_cull = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) CTX = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) outp = argv[++i];
        else if (!strcmp(argv[i], "--draft") && i + 1 < argc) draftp = argv[++i];
        else if (!strcmp(argv[i], "--k") && i + 1 < argc) kdraft = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--score") && i + 1 < argc) scorep = argv[++i];
        else if (!strcmp(argv[i], "--tasks") && i + 1 < argc) tasksp = argv[++i];
        else if (!strcmp(argv[i], "--dump-logits") && i + 2 < argc) { dumpp = argv[++i]; dstride = atoi(argv[++i]); }
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    double t0 = now();
#if defined(Q3_RUNFAST) && defined(__ARM_FP) && !defined(__aarch64__)
    {   /* VFP RunFast: flush-to-zero and default NaN, so the VFP11 never traps to
         * the kernel's support code on denormals (E48; kept only if tokens match) */
        uint32_t f;
        __asm__ volatile("vmrs %0, fpscr" : "=r"(f));
        f |= (1u << 24) | (1u << 25);
        __asm__ volatile("vmsr fpscr, %0" : : "r"(f));
    }
#endif
    h2f_init();
    static model_t mt, md;
    if (kdraft < 1) kdraft = 1;
    if (kdraft > KMAX - 1) kdraft = KMAX - 1;
    if (draftp) {   /* the draft and the model must share the vocabulary and the architecture family */
        load(draftp); state_alloc(); model_save(&md);
    }
    load(argv[1]);
    int cull_given = g_cull >= 0;
    if (g_cull < 0) g_cull = 0;   /* exact by default (E60); --cull is opt-in */
    if (NCLU == 0) g_cull = 0;   /* no vocabulary clusters in the file: full LM head */
    math_init();
    state_alloc();
#ifdef Q3_QPU
    if (qpu_init(FF > QD ? (FF > D ? FF : D) : (QD > D ? QD : D))) {
        /* Score the whole head (exact) unless --cull was asked for: culling runs on the ARM and reads
         * the head from the file, which the GPU memory leaves no room to cache (it thrashed, E50g).
         * Head rows that did not fit in GPU memory are computed on the ARM. */
        int head = qpu_load_model();
        if (!cull_given) g_cull = 0;
        else if (g_cull > 0 && head < LMH.rows)
            fprintf(stderr, "q3qpu: --cull %.2f with the head not wholly in GPU memory runs on the ARM (slow)\n", g_cull);
        if (head < LMH.rows) fprintf(stderr, "q3qpu: %d LM-head rows on the ARM\n", LMH.rows - head);
    }
#endif
    model_save(&mt);
    fprintf(stderr, "loaded %s: %s D=%d layers=%d V=%d in %.2f s%s\n", argv[1], GEMMA ? "gemma3" : NOQKN ? "llama" : "qwen3", D, NL, V,
            now() - t0, draftp ? " (with draft)" : "");
    if (scorep) {   /* teacher-forced: the full head's logits (token order) every dstride-th position */
        FILE *sf = fopen(scorep, "r"), *df = dumpp ? fopen(dumpp, "wb") : NULL;
        if (!sf || (dumpp && !df)) { perror(sf ? dumpp : scorep); return 1; }
        static int sids[1 << 16];
        int ns = 0;
        while (ns < (int)(sizeof sids / sizeof sids[0]) && fscanf(sf, "%d", &sids[ns]) == 1) ns++;
        fclose(sf);
        if (ns > CTX) { fprintf(stderr, "error: %d tokens, --ctx %d\n", ns, CTX); return 1; }
        if (g_cull < 0 || !cull_given) g_cull = 0;   /* --cull F: the culled model's distribution */
        g_scoring = 1;
        model_use(&mt);
        float *tok = malloc((size_t)V * 4);
        double ts = now();
        for (int p = 0; p < ns; p++) {
            step(sids[p], p);
            if (df && p % dstride == 0) {
                for (int i = 0; i < V; i++) tok[TOK_OF[i]] = LOG[i];
                fwrite(tok, 4, (size_t)V, df);
            }
        }
        if (df) fclose(df);
        fprintf(stderr, "scored %d tokens in %.1f s\n", ns, now() - ts);
        return 0;
    }
    if (tasksp) {   /* lines "context ids | continuation ids": print "sum_logprob n_tokens" (as q3lm --score) */
        FILE *tf = fopen(tasksp, "r");
        FILE *of = outp ? fopen(outp, "w") : stdout;
        if (!tf || !of) { perror(tasksp); return 1; }
        if (!cull_given) g_cull = 0;
        g_scoring = 1;
        model_use(&mt);
        static char line[1 << 16];
        static int tok[4096], prev[4096];
        int nprev = 0;
        double ts = now();
        long nl = 0;
        while (fgets(line, sizeof line, tf)) {
            char *bar = strchr(line, '|');
            if (!bar) continue;
            *bar = 0;
            int nc = 0, nt = 0;
            for (char *q = strtok(line, " \n"); q; q = strtok(NULL, " \n")) if (nc < 4096) tok[nc++] = atoi(q);
            nt = nc;
            for (char *q = strtok(bar + 1, " \n"); q; q = strtok(NULL, " \n")) if (nt < 4096) tok[nt++] = atoi(q);
            if (nc < 1 || nt <= nc || nt > CTX) { fprintf(of, "nan 0\n"); continue; }
            /* the KV cache already holds the previous line's tokens: keep the shared context prefix */
            int keep = 0;
            while (keep < nprev && keep < nc - 1 && prev[keep] == tok[keep]) keep++;
            for (int p = keep; p < nc - 1; p++) step_cache(tok[p], p);
            double sum = 0;
            for (int p = nc - 1; p < nt - 1; p++) {
                step(tok[p], p);
                float m = -INFINITY;
                for (int i = 0; i < V; i++) if (LOG[i] > m) m = LOG[i];
                double z = 0;
                for (int i = 0; i < V; i++) if (LOG[i] > -INFINITY) z += exp((double)LOG[i] - m);
                sum += (double)LOG[POS_OF[tok[p + 1]]] - m - log(z);
            }
            fprintf(of, "%.6f %d\n", sum, nt - nc);
            memcpy(prev, tok, sizeof(int) * (size_t)(nc - 1));
            nprev = nc - 1;
            nl++;
        }
        fclose(tf);
        if (outp) fclose(of);
        fprintf(stderr, "scored %ld task lines in %.1f s\n", nl, now() - ts);
        return 0;
    }
    FILE *pf = fopen(prompts, "r");
    if (!pf) { perror(prompts); return 1; }
    FILE *of = outp ? fopen(outp, "w") : stdout;
    static int ids[4096];
    int n, np = 0;
    double tp = 0, td = 0;
    long npre = 0, ndec = 0, nsteps = 0, nacc = 0;
    while ((n = read_line(pf, ids, 4096 - ngen - KMAX)) > 0) {
        double a = now();
        int nx = 0;
        model_use(&mt);
        {   /* prompt: only the last token's head is used; before it, tokens two at a time (E54) */
            int i = 0;
#ifdef Q3_QPU
            for (; i + 1 < n - 1 && !getenv("Q3QPU_NOP2"); i += 2) step_multi(ids + i, 2, i, NULL);
#endif
            for (; i < n - 1; i++) step_cache(ids[i], i);
        }
        nx = step(ids[n - 1], n - 1);
        if (draftp) { model_use(&md); for (int i = 0; i < n; i++) step_cache(ids[i], i); }
        double b = now();
        tp += b - a; npre += n;
        int pos = n, g = 0, done = 0;
        if (!draftp) {
            for (g = 0; g < ngen; g++) {
                fprintf(of, "%d ", nx);
                if (nx == STOP0 || nx == STOP1 || g == ngen - 1) break;
                nx = step(nx, pos++);
                ndec++;
            }
        } else {
            /* nx: the next token (decided, not yet in either cache), at position pos */
            while (!done) {
                fprintf(of, "%d ", nx);
                g++;
                if (nx == STOP0 || nx == STOP1 || g >= ngen) break;
                int d[KMAX], seq[KMAX], pr[KMAX];
                model_use(&md);
                d[0] = step(nx, pos);
                for (int k = 1; k < kdraft; k++) d[k] = step(d[k - 1], pos + k);
                seq[0] = nx;
                for (int k = 0; k < kdraft; k++) seq[k + 1] = d[k];
                model_use(&mt);
                step_multi(seq, kdraft + 1, pos, pr);   /* pr[k] = the model's token after seq[k] */
                int acc = 0;
                while (acc < kdraft && d[acc] == pr[acc]) acc++;
                nsteps++; nacc += acc;
                for (int k = 0; k < acc && !done; k++) {
                    fprintf(of, "%d ", d[k]);
                    g++;
                    if (d[k] == STOP0 || d[k] == STOP1 || g >= ngen) done = 1;
                }
                if (done) break;
                if (acc == kdraft) { model_use(&md); step_cache(d[kdraft - 1], pos + kdraft); }   /* the draft catches up */
                pos += acc + 1;
                nx = pr[acc];
                ndec += acc + 1;
            }
        }
        td += now() - b;
        fprintf(of, "\n");
        fflush(of);
        np++;
    }
    fprintf(stderr, "prompts %d: prompt %.1f tok/s, decode %.2f tok/s (%.1f ms/token), cull %.2f",
            np, npre / tp, ndec / td, 1000.0 * td / (ndec ? ndec : 1), g_cull);
    if (draftp) fprintf(stderr, ", draft k=%d accepted %.2f per step", kdraft, nsteps ? (double)nacc / nsteps : 0);
#ifdef Q3_QPU
    fprintf(stderr, ", QPU calls %ld, rows redone on the ARM %ld; QPU time: x %.1f s, run %.1f s, read-back %.1f s",
            qpu_calls, qpu_flagged, qpu_t_prep, qpu_t_run, qpu_t_read);
    if (qpu_wide) fprintf(stderr, ", wide inputs %ld (%ld raw runs%s)", qpu_wide, qpu_wide_runs,
                          qpu_wide_check ? (qpu_wide_bad ? ", CHECK FAILED" : ", checked: identical") : "");
#endif
    fprintf(stderr, "\n");
    return 0;
}
