/* q3math.h - Exact and approximate math functions for the q3lm engine.
 *
 * Each factor has levels. The global configuration Q3 selects one level
 * for each factor. The "simd" factor selects the scalar or the AVX2 path
 * of the vector functions (exp, gelu, sincos). The scalar functions
 * (rsqrt, rcp) operate on one value for each row and have no vector path.
 *
 * Only the function evaluation changes. Reductions (sums, dot products,
 * matmul) use the same code for all configurations.
 *
 * Compile with -mavx2 -mfma -ffp-contract=off -fno-tree-vectorize, so that
 * the scalar path stays scalar and the compiler adds no FMA by itself.
 */
#ifndef Q3MATH_H
#define Q3MATH_H

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include "q3coef.h"

/* ---------- factors and levels ---------- */

enum { F_RSQRT, F_RCP, F_EXP, F_GELU, F_TRIG, F_SIMD, F_WQ, F_MUL, F_SILU, F_AQ, F_LMCULL, F_ATTCULL, F_KVQ, F_FFCULL, F_COUNT };

static const char *const Q3_FACTOR_NAMES[F_COUNT] = {
    "rsqrt", "rcp", "exp", "gelu", "trig", "simd", "wq", "mul", "silu", "aq", "lmcull", "attcull", "kvq", "ffcull"};

enum { RSQ_EXACT, RSQ_QUAKE0, RSQ_QUAKE1, RSQ_QUAKE2, RSQ_HW0, RSQ_HW1, RSQ_TAB1 };
enum { RCP_EXACT, RCP_SEED0, RCP_SEED1, RCP_SEED2, RCP_HW0, RCP_HW1, RCP_TAB1 };
enum { EXP_EXACT, EXP_SCHRAUDOLPH, EXP_POLY3, EXP_POLY5, EXP_TAB8P3, EXP_TAB64P2 };
enum { GELU_EXACT, GELU_PADE3, GELU_PADE7, GELU_SIGEXP, GELU_F16TAB, GELU_LIN256, GELU_LIN1024, GELU_LIN256U, GELU_LIN1024U };
enum { TRIG_EXACT, TRIG_POLY_HI, TRIG_POLY_LO };
enum { SIMD_SCALAR, SIMD_AVX2 };
enum { WQ_F32, WQ_Q8_0, WQ_Q4_0, WQ_Q4S, WQ_Q4_1, WQ_NF4, WQ_POT1, WQ_POT2, WQ_VQ2, WQ_VQ4, WQ_VQ2M };   /* weight format; not a math function */
/* mul: exact = OpenBLAS (reference); custom = the q3 kernel with exact multiply
 * (checks the kernel); mitchell, lmul = approximate multiply in the q3 kernel. */
enum { MUL_EXACT, MUL_CUSTOM, MUL_MITCHELL, MUL_LMUL, MUL_ILM1, MUL_ILM2, MUL_ILM3 };
/* silu (Qwen MLP activation): sigexp = x * rcp(1 + exp(-x)) with the selected
 * exp AND rcp levels; pade7, pade3 = 0.5 x (1 + tanh(x/2)) with the Pade tanh;
 * f16tab = fp16 lookup table. */
enum { SILU_EXACT, SILU_SIGEXP, SILU_PADE7, SILU_F16TAB, SILU_PADE3, SILU_LIN256, SILU_LIN1024, SILU_LIN256U, SILU_LIN1024U };
/* aq (activation quantization, the input of each matmul and of the LM head):
 * q8b32 = int8 in blocks of 32 with an fp16 scale (what ggml does to the
 * activations for Q8_0/Q4_0 weights); q8row = int8 with one fp32 scale for
 * each token row. Attention (QK, PV) stays fp32. */
enum { AQ_F32, AQ_Q8B32, AQ_Q8ROW };
/* lmcull (E14): score only the vocabulary clusters with the best centroid
 * scores, up to 5/10/20/30 % of the rows; the other rows are truncated (-inf). */
enum { LMC_OFF, LMC_B05, LMC_B10, LMC_B20, LMC_B30 };
/* attcull (E17): drop keys with score < max - T (T = 20, 16, 12, 8, 4 nats):
 * no exp and no value accumulation for them. */
enum { ATC_OFF, ATC_T20, ATC_T16, ATC_T12, ATC_T8, ATC_T4 };
/* ffcull (E25): per token, zero the fraction s of matmul inputs with the smallest
 * magnitude, which equals skipping those weight columns. dNN: the down-projection
 * input (after act(gate) * up); gNN: the gate/up input as well (TEAL-style). */
enum { FFC_OFF, FFC_D25, FFC_D40, FFC_D50, FFC_D60, FFC_D70, FFC_G25, FFC_G40, FFC_G50 };
/* kvq (E18): keys and values in int8 or int4 (block-32 per head row), for all
 * positions or only for positions older than 128 tokens ("level of detail"). */
enum { KVQ_OFF, KVQ_Q8OLD, KVQ_Q8ALL, KVQ_Q4OLD, KVQ_Q4ALL };

static const char *const Q3_LEVELS[F_COUNT][12] = {
    {"exact", "quake0", "quake1", "quake2", "hw0", "hw1", "tab1", NULL},
    {"exact", "seed0", "seed1", "seed2", "hw0", "hw1", "tab1", NULL},
    {"exact", "schraudolph", "poly3", "poly5", "tab8p3", "tab64p2", NULL},
    {"exact", "pade3", "pade7", "sigexp", "f16tab", "lin256", "lin1024", "lin256u", "lin1024u", NULL},
    {"exact", "poly_hi", "poly_lo", NULL},
    {"scalar", "avx2", NULL},
    {"f32", "q8_0", "q4_0", "q4s", "q4_1", "nf4", "pot1", "pot2", "vq2", "vq4", "vq2m", NULL},
    {"exact", "custom", "mitchell", "lmul", "ilm1", "ilm2", "ilm3", NULL},
    {"exact", "sigexp", "pade7", "f16tab", "pade3", "lin256", "lin1024", "lin256u", "lin1024u", NULL},
    {"f32", "q8b32", "q8row", NULL},
    {"off", "b05", "b10", "b20", "b30", NULL},
    {"off", "t20", "t16", "t12", "t8", "t4", NULL},
    {"off", "q8old", "q8all", "q4old", "q4all", NULL},
    {"off", "d25", "d40", "d50", "d60", "d70", "g25", "g40", "g50", NULL},
};

typedef struct { int lv[F_COUNT]; } q3cfg;
static q3cfg Q3;
static void q3_tables_init_all(void);   /* defined at the end of this file */

static int q3_level_count(int f) {
    int n = 0;
    while (Q3_LEVELS[f][n]) n++;
    return n;
}

/* Parse one level name. A numeric value selects the level by index
 * (robust can give levels as numbers). Returns -1 if not valid. */
static int q3_parse_level(int f, const char *s) {
    int n = q3_level_count(f);
    for (int i = 0; i < n; i++)
        if (strcmp(s, Q3_LEVELS[f][i]) == 0) return i;
    char *end;
    double d = strtod(s, &end);
    if (end != s && *end == 0) {
        int i = (int)floor(d);   /* continuous [0,n) or integer index */
        if (i == n && d == n) i = n - 1;
        if (i >= 0 && i < n) return i;
    }
    return -1;
}

/* Read the configuration from the environment. Exit code 2 on a bad value (R3). */
static void q3_cfg_from_env(void) {
    static const char *const prefixes[] = {"Q3_", "ROBUST_", "MORRIS_", "SOBOL_",
                                           "TAGUCHI_", "OFAT_", "GRID_"};
    for (int f = 0; f < F_COUNT; f++) {
        Q3.lv[f] = 0;
        for (size_t p = 0; p < sizeof prefixes / sizeof *prefixes; p++) {
            char name[64];
            snprintf(name, sizeof name, "%s%s", prefixes[p], Q3_FACTOR_NAMES[f]);
            const char *v = getenv(name);
            if (!v) continue;
            int lv = q3_parse_level(f, v);
            if (lv < 0) {
                fprintf(stderr, "error: %s=%s is not a level. Valid levels:", name, v);
                for (int i = 0; Q3_LEVELS[f][i]; i++) fprintf(stderr, " %s", Q3_LEVELS[f][i]);
                fprintf(stderr, "\n");
                exit(2);
            }
            Q3.lv[f] = lv;
            break;
        }
    }
    q3_tables_init_all();
}

/* ---------- scalar helpers ---------- */
/* The libm min/max functions are library calls (NaN rules). This compiles to minss/maxss. */
static inline float clampf(float x, float lo, float hi) {
    return _mm_cvtss_f32(_mm_min_ss(_mm_max_ss(_mm_set_ss(x), _mm_set_ss(lo)), _mm_set_ss(hi)));
}

/* ---------- bit casts ---------- */

static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* ---------- rsqrt (scalar, once for each norm row) ---------- */

static inline float rsqrt_quake(float x, int steps) {
    /* Valid for positive, finite, normal x. */
    float y = u2f(0x5f3759dfu - (f2u(x) >> 1));
    for (int i = 0; i < steps; i++) y = y * (1.5f - 0.5f * x * y * y);
    return y;
}

static inline float rsqrt_hw(float x, int steps) {
    float y = _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(x)));   /* 12-bit estimate */
    for (int i = 0; i < steps; i++) y = y * (1.5f - 0.5f * x * y * y);
    return y;
}

/* Hybrid: table seed + one Newton step. x = 2^(2k) u, u in [1, 4): the index is
 * the exponent parity and the top 7 mantissa bits; the table holds u^(-1/2) at
 * the geometric middle of each bucket, and 2^(-k) is an exponent subtract. */
static float RSQ_T[256];
static int rsq_t_ready;
static void rsq_t_init(void) {
    for (int i = 0; i < 256; i++) {
        double sc = (i >> 7) ? 2.0 : 1.0, lo = sc * (1.0 + (i & 127) / 128.0), hi = sc * (1.0 + ((i & 127) + 1) / 128.0);
        RSQ_T[i] = (float)(1.0 / sqrt(sqrt(lo * hi)));
    }
    rsq_t_ready = 1;
}
static inline float rsqrt_tab(float x) {   /* positive, normal x */
    uint32_t b = f2u(x);
    int e = (int)((b >> 23) & 255) - 127, odd = e & 1, k = (e - odd) / 2;
    float y = u2f(f2u(RSQ_T[(odd << 7) | ((b >> 16) & 127)]) - ((uint32_t)k << 23));
    return y * (1.5f - 0.5f * x * y * y);
}

static inline float rsqrt_lv(int lv, float x) {
    switch (lv) {
    case RSQ_QUAKE0: return rsqrt_quake(x, 0);
    case RSQ_QUAKE1: return rsqrt_quake(x, 1);
    case RSQ_QUAKE2: return rsqrt_quake(x, 2);
    case RSQ_HW0:    return rsqrt_hw(x, 0);
    case RSQ_HW1:    return rsqrt_hw(x, 1);
    case RSQ_TAB1:   return rsqrt_tab(x);
    default:         return 1.0f / sqrtf(x);
    }
}
static inline float q3_rsqrt(float x) { return rsqrt_lv(Q3.lv[F_RSQRT], x); }

/* ---------- rcp (scalar, once for each softmax row) ---------- */

static inline float rcp_seed(float x, int steps) {
    /* Valid for positive, finite, normal x. */
    float y = u2f(0x7ef311c3u - f2u(x));
    for (int i = 0; i < steps; i++) y = y * (2.0f - x * y);
    return y;
}

static inline float rcp_hw(float x, int steps) {
    float y = _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(x)));      /* 12-bit estimate */
    for (int i = 0; i < steps; i++) y = y * (2.0f - x * y);
    return y;
}

/* Hybrid: 256-entry seed on the top 8 mantissa bits + one Newton step. */
static float RCP_T[256];
static int rcp_t_ready;
static void rcp_t_init(void) {
    for (int i = 0; i < 256; i++) RCP_T[i] = (float)(1.0 / sqrt((1.0 + i / 256.0) * (1.0 + (i + 1) / 256.0)));
    rcp_t_ready = 1;
}
static inline float rcp_tab(float x) {   /* positive, normal x */
    uint32_t b = f2u(x);
    int e = (int)((b >> 23) & 255) - 127;
    float y = u2f(f2u(RCP_T[(b >> 15) & 255]) - ((uint32_t)e << 23));
    return y * (2.0f - x * y);
}

static inline float rcp_lv(int lv, float x) {
    switch (lv) {
    case RCP_SEED0: return rcp_seed(x, 0);
    case RCP_SEED1: return rcp_seed(x, 1);
    case RCP_SEED2: return rcp_seed(x, 2);
    case RCP_HW0:   return rcp_hw(x, 0);
    case RCP_HW1:   return rcp_hw(x, 1);
    case RCP_TAB1:  return rcp_tab(x);
    default:        return 1.0f / x;
    }
}
static inline float q3_rcp(float x) { return rcp_lv(Q3.lv[F_RCP], x); }

/* ---------- approximate multiply (factor mul) ---------- */
/* The bits of a positive float are about 2^23 (log2 x + 127), so adding the
 * bits of |a| and |b| and taking away the bits of 1.0 gives about the bits
 * of |a b| (Mitchell 1962). L-Mul (Luo and Sun 2024) adds 2^-4 to the mantissa
 * sum, which removes most of the negative bias. A negative result (|a b| under
 * about 1e-38, or a zero operand) is set to 0. */
#define MUL_BIAS_MITCHELL 0x3F800000
#define MUL_BIAS_LMUL (0x3F800000 - 0x00080000)

static inline float mul_approx_s(float a, float b, int32_t bias) {
    uint32_t ua = f2u(a), ub = f2u(b);
    int32_t m = (int32_t)(ua & 0x7fffffffu) + (int32_t)(ub & 0x7fffffffu) - bias;
    if (m < 0) m = 0;
    return u2f((uint32_t)m | ((ua ^ ub) & 0x80000000u));
}

static inline __m256 mul_approx_v(__m256 a, __m256 b, __m256i bias) {
    const __m256i absm = _mm256_set1_epi32(0x7fffffff), sgn = _mm256_set1_epi32((int)0x80000000);
    __m256i ia = _mm256_castps_si256(a), ib = _mm256_castps_si256(b);
    __m256i m = _mm256_sub_epi32(_mm256_add_epi32(_mm256_and_si256(ia, absm), _mm256_and_si256(ib, absm)), bias);
    m = _mm256_max_epi32(m, _mm256_setzero_si256());
    return _mm256_castsi256_ps(_mm256_or_si256(m, _mm256_and_si256(_mm256_xor_si256(ia, ib), sgn)));
}

static inline int32_t mul_bias(int lv) { return lv == MUL_LMUL ? MUL_BIAS_LMUL : MUL_BIAS_MITCHELL; }

/* Iterative logarithmic multiplier (Babic, Avramovic, Bulic 2011), float form.
 * For x = 2^ex (1 + mx), y = 2^ey (1 + my), x, y >= 0:
 *   x y = 2^(ex+ey) (1 + mx + my) + (2^ex mx)(2^ey my).
 * The basic block keeps the first term. Its error is the second term, which is
 * a product of the two residuals x - 2^ex and y - 2^ey; each correction step
 * applies the basic block to those residuals. Max relative error: 25 % with no
 * correction, then about 1/4 of the last value for each step. The scaling by
 * 2^(ex+ey) is an exponent add; the other operations are adds and bit masks. */
static inline __m256 ilm_block_v(__m256 x, __m256 y, __m256 *rx, __m256 *ry) {
    const __m256i em = _mm256_set1_epi32(0x7f800000), mm = _mm256_set1_epi32(0x007fffff),
                  one = _mm256_set1_epi32(0x3f800000);
    __m256i bx = _mm256_castps_si256(x), by = _mm256_castps_si256(y);
    __m256i ex = _mm256_and_si256(bx, em), ey = _mm256_and_si256(by, em);
    __m256 px = _mm256_castsi256_ps(ex), py = _mm256_castsi256_ps(ey);   /* 2^ex, 2^ey (0 for 0) */
    __m256 mx = _mm256_sub_ps(_mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(bx, mm), one)), _mm256_set1_ps(1.0f));
    __m256 my = _mm256_sub_ps(_mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(by, mm), one)), _mm256_set1_ps(1.0f));
    __m256 v = _mm256_add_ps(_mm256_add_ps(_mm256_set1_ps(1.0f), mx), my);     /* in [1, 3) */
    /* v * 2^(ex+ey): add (ex - bias) + (ey - bias) to the exponent of v. */
    __m256i sh = _mm256_sub_epi32(_mm256_add_epi32(ex, ey), _mm256_slli_epi32(one, 1));
    __m256i r = _mm256_add_epi32(_mm256_castps_si256(v), sh);
    /* Zero when an operand is 0 or the result is under the normal range. */
    __m256i ok = _mm256_and_si256(_mm256_cmpgt_epi32(ex, _mm256_setzero_si256()), _mm256_cmpgt_epi32(ey, _mm256_setzero_si256()));
    ok = _mm256_and_si256(ok, _mm256_cmpgt_epi32(r, _mm256_set1_epi32(0x007fffff)));
    *rx = _mm256_sub_ps(x, px);   /* exact: 2^ex <= x < 2^(ex+1) */
    *ry = _mm256_sub_ps(y, py);
    return _mm256_castsi256_ps(_mm256_and_si256(r, ok));
}

static inline __m256 mul_ilm_v(__m256 a, __m256 b, int steps) {
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 sgn = _mm256_andnot_ps(absm, _mm256_xor_ps(a, b));
    __m256 x = _mm256_and_ps(a, absm), y = _mm256_and_ps(b, absm), rx, ry;
    __m256 p = ilm_block_v(x, y, &rx, &ry);
    for (int k = 0; k < steps; k++) p = _mm256_add_ps(p, ilm_block_v(rx, ry, &rx, &ry));
    return _mm256_or_ps(p, sgn);
}

/* One entry point for the approximate levels. lv >= MUL_MITCHELL. */
static inline __m256 mul_lv_v(int lv, __m256 a, __m256 b) {
    switch (lv) {
    case MUL_ILM1: return mul_ilm_v(a, b, 1);
    case MUL_ILM2: return mul_ilm_v(a, b, 2);
    case MUL_ILM3: return mul_ilm_v(a, b, 3);
    default: return mul_approx_v(a, b, _mm256_set1_epi32(mul_bias(lv)));
    }
}

/* ---------- libmvec (glibc AVX2 vector libm) ---------- */

__m256 _ZGVdN8v_expf(__m256);
__m256 _ZGVdN8v_tanhf(__m256);
__m256 _ZGVdN8v_sinf(__m256);
__m256 _ZGVdN8v_cosf(__m256);

/* ---------- exp ---------- */

#define EXP_LO (-87.0f)
#define EXP_HI (88.0f)
#define LOG2E 1.44269504088896341f
/* Schraudolph (1999), single-precision form: a = 2^23/ln2,
 * b = 127*2^23 - 486411 (shift for low RMS relative error). */
#define SCH_A 12102203.0f
#define SCH_B 1064866805.0f

static inline float exp_schraudolph_s(float x) {
    x = clampf(x, EXP_LO, EXP_HI);
    return u2f((uint32_t)_mm_cvtss_si32(_mm_set_ss(fmaf(x, SCH_A, SCH_B))));
}

static inline float exp_poly_s(float x, const float *c, int deg) {
    x = clampf(x, EXP_LO, EXP_HI);
    float t = x * LOG2E;
    float n = floorf(t);
    float f = t - n;
    float p = c[deg];
    for (int i = deg - 1; i >= 0; i--) p = fmaf(p, f, c[i]);
    return p * u2f((uint32_t)((int32_t)n + 127) << 23);
}

/* Hybrid exp: 2^f = T[j] 2^r, j = top bits of f, r in [0, 1/N), 2^r by a short
 * minimax polynomial (EXP2_T8P3, EXP2_T64P2). T8 fits in one AVX2 register. */
static float EXP_T8[8], EXP_T64[64];
static int exp_t_ready;
static void exp_t_init(void) {
    for (int j = 0; j < 8; j++) EXP_T8[j] = (float)exp2(j / 8.0);
    for (int j = 0; j < 64; j++) EXP_T64[j] = (float)exp2(j / 64.0);
    exp_t_ready = 1;
}
static inline float exp_tab_s(float x, int n64) {
    x = clampf(x, EXP_LO, EXP_HI);
    float t = x * LOG2E, n = floorf(t), f = t - n, p;
    if (n64) {
        int j = (int)(f * 64.0f);
        float r = f - (float)j * 0.015625f;
        p = EXP_T64[j] * fmaf(fmaf(EXP2_T64P2[2], r, EXP2_T64P2[1]), r, EXP2_T64P2[0]);
    } else {
        int j = (int)(f * 8.0f);
        float r = f - (float)j * 0.125f;
        p = EXP_T8[j] * fmaf(fmaf(fmaf(EXP2_T8P3[3], r, EXP2_T8P3[2]), r, EXP2_T8P3[1]), r, EXP2_T8P3[0]);
    }
    return p * u2f((uint32_t)((int32_t)n + 127) << 23);
}

static inline float exp_lv_s(int lv, float x) {
    switch (lv) {
    case EXP_SCHRAUDOLPH: return exp_schraudolph_s(x);
    case EXP_POLY3:       return exp_poly_s(x, EXP2_P3, 3);
    case EXP_POLY5:       return exp_poly_s(x, EXP2_P5, 5);
    case EXP_TAB8P3:      return exp_tab_s(x, 0);
    case EXP_TAB64P2:     return exp_tab_s(x, 1);
    default:              return expf(x);
    }
}

static inline __m256 exp_schraudolph_v(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(EXP_LO)), _mm256_set1_ps(EXP_HI));
    __m256 y = _mm256_fmadd_ps(x, _mm256_set1_ps(SCH_A), _mm256_set1_ps(SCH_B));
    return _mm256_castsi256_ps(_mm256_cvtps_epi32(y));
}

static inline __m256 exp_poly_v(__m256 x, const float *c, int deg) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(EXP_LO)), _mm256_set1_ps(EXP_HI));
    __m256 t = _mm256_mul_ps(x, _mm256_set1_ps(LOG2E));
    __m256 n = _mm256_floor_ps(t);
    __m256 f = _mm256_sub_ps(t, n);
    __m256 p = _mm256_set1_ps(c[deg]);
    for (int i = deg - 1; i >= 0; i--) p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(c[i]));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

static inline __m256 exp_tab_v(__m256 x, int n64) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(EXP_LO)), _mm256_set1_ps(EXP_HI));
    __m256 t = _mm256_mul_ps(x, _mm256_set1_ps(LOG2E));
    __m256 n = _mm256_floor_ps(t), f = _mm256_sub_ps(t, n), p;
    if (n64) {
        __m256i j = _mm256_cvttps_epi32(_mm256_mul_ps(f, _mm256_set1_ps(64.0f)));
        __m256 r = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(j), _mm256_set1_ps(0.015625f), f);
        p = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(EXP2_T64P2[2]), r, _mm256_set1_ps(EXP2_T64P2[1])), r, _mm256_set1_ps(EXP2_T64P2[0]));
        p = _mm256_mul_ps(p, _mm256_i32gather_ps(EXP_T64, j, 4));
    } else {
        __m256i j = _mm256_cvttps_epi32(_mm256_mul_ps(f, _mm256_set1_ps(8.0f)));
        __m256 r = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(j), _mm256_set1_ps(0.125f), f);
        p = _mm256_fmadd_ps(_mm256_set1_ps(EXP2_T8P3[3]), r, _mm256_set1_ps(EXP2_T8P3[2]));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP2_T8P3[1]));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(EXP2_T8P3[0]));
        p = _mm256_mul_ps(p, _mm256_permutevar8x32_ps(_mm256_loadu_ps(EXP_T8), j));   /* table in a register */
    }
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

static inline __m256 exp_lv_v(int lv, __m256 x) {
    switch (lv) {
    case EXP_SCHRAUDOLPH: return exp_schraudolph_v(x);
    case EXP_POLY3:       return exp_poly_v(x, EXP2_P3, 3);
    case EXP_POLY5:       return exp_poly_v(x, EXP2_P5, 5);
    case EXP_TAB8P3:      return exp_tab_v(x, 0);
    case EXP_TAB64P2:     return exp_tab_v(x, 1);
    default:              return _ZGVdN8v_expf(x);
    }
}

/* In place: x[i] = exp(x[i]). */
static void exp_lv(int lv, int simd, float *x, int n) {
    if ((lv == EXP_TAB8P3 || lv == EXP_TAB64P2) && !exp_t_ready) exp_t_init();
    int i = 0;
    if (simd == SIMD_AVX2) {
        for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, exp_lv_v(lv, _mm256_loadu_ps(x + i)));
        if (i < n) {   /* tail: use the same vector math */
            float b[8] = {0};
            memcpy(b, x + i, (n - i) * 4);
            _mm256_storeu_ps(b, exp_lv_v(lv, _mm256_loadu_ps(b)));
            memcpy(x + i, b, (n - i) * 4);
        }
        return;
    }
    for (; i < n; i++) x[i] = exp_lv_s(lv, x[i]);
}
static inline void q3_exp(float *x, int n) { exp_lv(Q3.lv[F_EXP], Q3.lv[F_SIMD], x, n); }

/* ---------- GELU (tanh form) ---------- */
/* gelu(x) = 0.5 x (1 + tanh(u)),  u = sqrt(2/pi) (x + 0.044715 x^3)
 * Note: 0.5 (1 + tanh(u)) = sigmoid(2u). The sigexp level uses this, with
 * the exp level that the "exp" factor selects. */

#define GELU_K0 0.7978845608028654f
#define GELU_K1 (0.7978845608028654f * 0.044715f)

static float GELU_TAB[65536];
static int gelu_tab_ready;

static inline float gelu_u(float x) { return x * (GELU_K0 + GELU_K1 * x * x); }

static inline float tanh_pade3(float u) {
    u = clampf(u, -3.0f, 3.0f);
    float u2 = u * u;
    return u * (27.0f + u2) / (27.0f + 9.0f * u2);
}

static inline float tanh_pade7(float u) {
    u = clampf(u, -4.97f, 4.97f);
    float u2 = u * u;
    float num = u * (135135.0f + u2 * (17325.0f + u2 * (378.0f + u2)));
    float den = 135135.0f + u2 * (62370.0f + u2 * (3150.0f + 28.0f * u2));
    return clampf(num / den, -1.0f, 1.0f);
}

static inline float fp16_to_f32(uint16_t h) { return _cvtsh_ss(h); }

/* Linear interpolation table on [lo, hi] with n segments. Outside the range the
 * function takes its asymptote: 0 below lo, x above hi (GELU and SiLU). */
typedef struct { float lo, hi, scale; int n; float *t, *s; } lintab_t;
/* unbias = 1: each knot is f(x) - f''(x) h^2 / 12. Linear interpolation of a
 * curved function errs to one side in each segment (mean error -f'' h^2 / 12);
 * the shift makes the mean error zero. Same cost at run time. */
static void lintab_init(lintab_t *L, float lo, float hi, int n, double (*f)(double), int unbias) {
    L->lo = lo; L->hi = hi; L->n = n; L->scale = n / (hi - lo);
    L->t = (float *)malloc(sizeof(float) * (n + 1));
    L->s = (float *)malloc(sizeof(float) * n);
    double h = (double)(hi - lo) / n, d = 1e-3;
    for (int k = 0; k <= n; k++) {
        double x = lo + k * h, v = f(x);
        if (unbias) v -= (f(x + d) - 2 * v + f(x - d)) / (d * d) * h * h / 12.0;
        L->t[k] = (float)v;
    }
    for (int k = 0; k < n; k++) L->s[k] = L->t[k + 1] - L->t[k];
}
static inline float lintab_s(const lintab_t *L, float x) {
    if (x <= L->lo) return 0.0f;
    if (x >= L->hi) return x;
    float u = (x - L->lo) * L->scale;
    int k = (int)u;
    return fmaf(u - (float)k, L->s[k], L->t[k]);
}
static inline __m256 lintab_v(const lintab_t *L, __m256 x) {
    __m256 lo = _mm256_set1_ps(L->lo), hi = _mm256_set1_ps(L->hi);
    __m256 xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    __m256 u = _mm256_mul_ps(_mm256_sub_ps(xc, lo), _mm256_set1_ps(L->scale));
    __m256i k = _mm256_min_epi32(_mm256_cvttps_epi32(u), _mm256_set1_epi32(L->n - 1));   /* u = n gives frac 1 on the last segment */
    __m256 y = _mm256_fmadd_ps(_mm256_sub_ps(u, _mm256_cvtepi32_ps(k)), _mm256_i32gather_ps(L->s, k, 4), _mm256_i32gather_ps(L->t, k, 4));
    y = _mm256_blendv_ps(y, _mm256_setzero_ps(), _mm256_cmp_ps(x, lo, _CMP_LE_OQ));
    return _mm256_blendv_ps(y, x, _mm256_cmp_ps(x, hi, _CMP_GE_OQ));
}
static double gelu_d(double x) { return 0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))); }
static double silu_d(double x) { return x / (1.0 + exp(-x)); }
/* GELU: [-8, 8] (gelu(-8) is about -1e-14). SiLU: [-16, 16] (silu(-8) = -2.7e-3, silu(-16) = -1.8e-6). */
static lintab_t GELU_L256, GELU_L1024, SILU_L256, SILU_L1024, GELU_L256U, GELU_L1024U, SILU_L256U, SILU_L1024U;
static int lintab_ready;
static void lintabs_init(void) {
    if (lintab_ready) return;
    lintab_init(&GELU_L256, -8, 8, 256, gelu_d, 0);
    lintab_init(&GELU_L1024, -8, 8, 1024, gelu_d, 0);
    lintab_init(&SILU_L256, -16, 16, 256, silu_d, 0);
    lintab_init(&SILU_L1024, -16, 16, 1024, silu_d, 0);
    lintab_init(&GELU_L256U, -8, 8, 256, gelu_d, 1);
    lintab_init(&GELU_L1024U, -8, 8, 1024, gelu_d, 1);
    lintab_init(&SILU_L256U, -16, 16, 256, silu_d, 1);
    lintab_init(&SILU_L1024U, -16, 16, 1024, silu_d, 1);
    lintab_ready = 1;
}
static inline uint16_t f32_to_fp16(float x) { return _cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT); }

/* Table of gelu at every fp16 value. This is the method of the ggml CPU
 * backend (GGML_GELU_FP16): the input is rounded to fp16 and looked up. */
static void gelu_tab_init(void) {
    if (gelu_tab_ready) return;
    for (int i = 0; i < 65536; i++) {
        float x = fp16_to_f32((uint16_t)i);
        GELU_TAB[i] = 0.5f * x * (1.0f + tanhf(gelu_u(x)));
    }
    gelu_tab_ready = 1;
}

static inline float gelu_lv_s(int lv, int exp_lv_, float x) {
    switch (lv) {
    case GELU_PADE3: return 0.5f * x * (1.0f + tanh_pade3(gelu_u(x)));
    case GELU_PADE7: return 0.5f * x * (1.0f + tanh_pade7(gelu_u(x)));
    case GELU_SIGEXP: return x / (1.0f + exp_lv_s(exp_lv_, -2.0f * gelu_u(x)));
    case GELU_LIN256: return lintab_s(&GELU_L256, x);
    case GELU_LIN1024: return lintab_s(&GELU_L1024, x);
    case GELU_LIN256U: return lintab_s(&GELU_L256U, x);
    case GELU_LIN1024U: return lintab_s(&GELU_L1024U, x);
    case GELU_F16TAB:
        if (x <= -10.0f) return 0.0f;
        if (x >= 10.0f) return x;
        return GELU_TAB[f32_to_fp16(x)];
    default: return 0.5f * x * (1.0f + tanhf(gelu_u(x)));
    }
}

static inline __m256 v_clamp(__m256 x, float lo, float hi) {
    return _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(lo)), _mm256_set1_ps(hi));
}

static inline __m256 gelu_lv_v(int lv, int exp_lv_, __m256 x) {
    const __m256 half = _mm256_set1_ps(0.5f), one = _mm256_set1_ps(1.0f);
    __m256 x2 = _mm256_mul_ps(x, x);
    __m256 u = _mm256_mul_ps(x, _mm256_add_ps(_mm256_set1_ps(GELU_K0), _mm256_mul_ps(_mm256_set1_ps(GELU_K1), x2)));
    __m256 t, u2;
    switch (lv) {
    case GELU_PADE3:
        u = v_clamp(u, -3.0f, 3.0f);
        u2 = _mm256_mul_ps(u, u);
        t = _mm256_div_ps(_mm256_mul_ps(u, _mm256_add_ps(_mm256_set1_ps(27.0f), u2)),
                          _mm256_add_ps(_mm256_set1_ps(27.0f), _mm256_mul_ps(_mm256_set1_ps(9.0f), u2)));
        break;
    case GELU_PADE7: {
        u = v_clamp(u, -4.97f, 4.97f);
        u2 = _mm256_mul_ps(u, u);
        __m256 num = _mm256_add_ps(_mm256_set1_ps(378.0f), u2);
        num = _mm256_add_ps(_mm256_set1_ps(17325.0f), _mm256_mul_ps(u2, num));
        num = _mm256_add_ps(_mm256_set1_ps(135135.0f), _mm256_mul_ps(u2, num));
        num = _mm256_mul_ps(u, num);
        __m256 den = _mm256_add_ps(_mm256_set1_ps(3150.0f), _mm256_mul_ps(_mm256_set1_ps(28.0f), u2));
        den = _mm256_add_ps(_mm256_set1_ps(62370.0f), _mm256_mul_ps(u2, den));
        den = _mm256_add_ps(_mm256_set1_ps(135135.0f), _mm256_mul_ps(u2, den));
        t = v_clamp(_mm256_div_ps(num, den), -1.0f, 1.0f);
        break;
    }
    case GELU_SIGEXP: {
        __m256 e = exp_lv_v(exp_lv_, _mm256_mul_ps(_mm256_set1_ps(-2.0f), u));
        return _mm256_div_ps(x, _mm256_add_ps(one, e));
    }
    case GELU_LIN256: return lintab_v(&GELU_L256, x);
    case GELU_LIN1024: return lintab_v(&GELU_L1024, x);
    case GELU_LIN256U: return lintab_v(&GELU_L256U, x);
    case GELU_LIN1024U: return lintab_v(&GELU_L1024U, x);
    case GELU_F16TAB: {
        __m128i h = _mm256_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT);
        __m256i idx = _mm256_cvtepu16_epi32(h);
        __m256 g = _mm256_i32gather_ps(GELU_TAB, idx, 4);
        __m256 lo = _mm256_cmp_ps(x, _mm256_set1_ps(-10.0f), _CMP_LE_OQ);
        __m256 hi = _mm256_cmp_ps(x, _mm256_set1_ps(10.0f), _CMP_GE_OQ);
        g = _mm256_blendv_ps(g, _mm256_setzero_ps(), lo);
        return _mm256_blendv_ps(g, x, hi);
    }
    default:
        t = _ZGVdN8v_tanhf(u);
        break;
    }
    return _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, t));
}

/* In place: x[i] = gelu(x[i]). */
static void gelu_lv(int lv, int exp_lv_, int simd, float *x, int n) {
    if (lv == GELU_F16TAB) gelu_tab_init();
    if (lv >= GELU_LIN256) lintabs_init();
    if (lv == GELU_SIGEXP && (exp_lv_ == EXP_TAB8P3 || exp_lv_ == EXP_TAB64P2) && !exp_t_ready) exp_t_init();
    int i = 0;
    if (simd == SIMD_AVX2) {
        for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, gelu_lv_v(lv, exp_lv_, _mm256_loadu_ps(x + i)));
        if (i < n) {
            float b[8] = {0};
            memcpy(b, x + i, (n - i) * 4);
            _mm256_storeu_ps(b, gelu_lv_v(lv, exp_lv_, _mm256_loadu_ps(b)));
            memcpy(x + i, b, (n - i) * 4);
        }
        return;
    }
    for (; i < n; i++) x[i] = gelu_lv_s(lv, exp_lv_, x[i]);
}
static inline void q3_gelu(float *x, int n) { gelu_lv(Q3.lv[F_GELU], Q3.lv[F_EXP], Q3.lv[F_SIMD], x, n); }

/* ---------- sin/cos for RoPE ---------- */
/* Quadrant reduction r = x - q*pi/2 with a three-part (Cody-Waite) pi/2,
 * then Taylor polynomials on [-pi/4, pi/4].
 * poly_hi: sin degree 7, cos degree 8 (truncation error < 3.2e-7).
 * poly_lo: sin degree 3, cos degree 4 (truncation error < 2.5e-3). */

#define PIO2_1 1.5703125f
#define PIO2_2 4.837512969970703125e-4f
#define PIO2_3 7.54978995489188216e-8f
#define TWO_OVER_PI 0.636619772367581343f

static inline void sincos_poly_s(float x, int hi, float *s, float *c) {
    float q = nearbyintf(x * TWO_OVER_PI);
    float r = fmaf(-q, PIO2_1, x);
    r = fmaf(-q, PIO2_2, r);
    r = fmaf(-q, PIO2_3, r);
    float r2 = r * r, sp, cp;
    if (hi) {
        sp = r * fmaf(r2, fmaf(r2, fmaf(r2, -1.0f / 5040.0f, 1.0f / 120.0f), -1.0f / 6.0f), 1.0f);
        cp = fmaf(r2, fmaf(r2, fmaf(r2, fmaf(r2, 1.0f / 40320.0f, -1.0f / 720.0f), 1.0f / 24.0f), -0.5f), 1.0f);
    } else {
        sp = r * fmaf(r2, -1.0f / 6.0f, 1.0f);
        cp = fmaf(r2, fmaf(r2, 1.0f / 24.0f, -0.5f), 1.0f);
    }
    int qi = (int)q & 3;
    float ss = (qi & 1) ? cp : sp, cc = (qi & 1) ? sp : cp;
    if (qi == 1 || qi == 2) cc = -cc;
    if (qi >= 2) ss = -ss;
    *s = ss;
    *c = cc;
}

static inline void sincos_poly_v(__m256 x, int hi, __m256 *s, __m256 *c) {
    __m256 q = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(TWO_OVER_PI)),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(q, _mm256_set1_ps(PIO2_1), x);
    r = _mm256_fnmadd_ps(q, _mm256_set1_ps(PIO2_2), r);
    r = _mm256_fnmadd_ps(q, _mm256_set1_ps(PIO2_3), r);
    __m256 r2 = _mm256_mul_ps(r, r), sp, cp;
#define S1(v) _mm256_set1_ps(v)
    if (hi) {
        sp = _mm256_fmadd_ps(r2, S1(-1.0f / 5040.0f), S1(1.0f / 120.0f));
        sp = _mm256_fmadd_ps(r2, sp, S1(-1.0f / 6.0f));
        sp = _mm256_mul_ps(r, _mm256_fmadd_ps(r2, sp, S1(1.0f)));
        cp = _mm256_fmadd_ps(r2, S1(1.0f / 40320.0f), S1(-1.0f / 720.0f));
        cp = _mm256_fmadd_ps(r2, cp, S1(1.0f / 24.0f));
        cp = _mm256_fmadd_ps(r2, cp, S1(-0.5f));
        cp = _mm256_fmadd_ps(r2, cp, S1(1.0f));
    } else {
        sp = _mm256_mul_ps(r, _mm256_fmadd_ps(r2, S1(-1.0f / 6.0f), S1(1.0f)));
        cp = _mm256_fmadd_ps(r2, _mm256_fmadd_ps(r2, S1(1.0f / 24.0f), S1(-0.5f)), S1(1.0f));
    }
#undef S1
    __m256i qi = _mm256_and_si256(_mm256_cvtps_epi32(q), _mm256_set1_epi32(3));
    __m256 odd = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(qi, _mm256_set1_epi32(1)), _mm256_set1_epi32(1)));
    __m256 ss = _mm256_blendv_ps(sp, cp, odd), cc = _mm256_blendv_ps(cp, sp, odd);
    /* cos sign: negative for q = 1, 2. sin sign: negative for q = 2, 3. */
    __m256i csgn = _mm256_slli_epi32(_mm256_and_si256(_mm256_add_epi32(qi, _mm256_set1_epi32(1)), _mm256_set1_epi32(2)), 30);
    __m256i ssgn = _mm256_slli_epi32(_mm256_and_si256(qi, _mm256_set1_epi32(2)), 30);
    *s = _mm256_xor_ps(ss, _mm256_castsi256_ps(ssgn));
    *c = _mm256_xor_ps(cc, _mm256_castsi256_ps(csgn));
}

static void sincos_lv(int lv, int simd, const float *x, float *s, float *c, int n) {
    int i = 0;
    if (simd == SIMD_AVX2) {
        for (; i < n; i += 8) {
            float b[8] = {0}, bs[8], bc[8];
            int m = n - i < 8 ? n - i : 8;
            memcpy(b, x + i, m * 4);
            __m256 v = _mm256_loadu_ps(b), vs, vc;
            if (lv == TRIG_EXACT) { vs = _ZGVdN8v_sinf(v); vc = _ZGVdN8v_cosf(v); }
            else sincos_poly_v(v, lv == TRIG_POLY_HI, &vs, &vc);
            _mm256_storeu_ps(bs, vs);
            _mm256_storeu_ps(bc, vc);
            memcpy(s + i, bs, m * 4);
            memcpy(c + i, bc, m * 4);
        }
        return;
    }
    for (; i < n; i++) {
        if (lv == TRIG_EXACT) { s[i] = sinf(x[i]); c[i] = cosf(x[i]); }
        else sincos_poly_s(x[i], lv == TRIG_POLY_HI, s + i, c + i);
    }
}
static inline void q3_sincos(const float *x, float *s, float *c, int n) {
    sincos_lv(Q3.lv[F_TRIG], Q3.lv[F_SIMD], x, s, c, n);
}


#ifndef Q3MATH_SILU
#define Q3MATH_SILU
/* ---------- vector rcp levels (for silu sigexp) ---------- */
static inline __m256 rcp_lv_v(int lv, __m256 x) {
    __m256 y;
    int steps = 0;
    switch (lv) {
    case RCP_SEED0: case RCP_SEED1: case RCP_SEED2:
        y = _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_set1_epi32(0x7ef311c3), _mm256_castps_si256(x)));
        steps = lv - RCP_SEED0;
        break;
    case RCP_HW0: case RCP_HW1:
        y = _mm256_rcp_ps(x);
        steps = lv - RCP_HW0;
        break;
    case RCP_TAB1: {
        float b[8];
        _mm256_storeu_ps(b, x);
        for (int i = 0; i < 8; i++) b[i] = rcp_tab(b[i]);
        return _mm256_loadu_ps(b);
    }
    default: return _mm256_div_ps(_mm256_set1_ps(1.0f), x);
    }
    for (int i = 0; i < steps; i++) y = _mm256_mul_ps(y, _mm256_sub_ps(_mm256_set1_ps(2.0f), _mm256_mul_ps(x, y)));
    return y;
}

/* ---------- SiLU ---------- */
static float SILU_TAB[65536];
static int silu_tab_ready;
static void silu_tab_init(void) {
    if (silu_tab_ready) return;
    for (int i = 0; i < 65536; i++) {
        float x = fp16_to_f32((uint16_t)i);
        SILU_TAB[i] = x / (1.0f + expf(-x));
    }
    silu_tab_ready = 1;
}

static inline float silu_lv_s(int lv, int elv, int rlv, float x) {
    switch (lv) {
    /* The exp argument is clamped to 80: 1 + e^88 is past the domain of the
     * rcp magic seed (about 1.6e38), and silu(-80) is about -1e-33 anyway. */
    case SILU_SIGEXP: return x * rcp_lv(rlv, 1.0f + exp_lv_s(elv, clampf(-x, -88.0f, 80.0f)));
    case SILU_PADE7: return 0.5f * x * (1.0f + tanh_pade7(0.5f * x));
    case SILU_PADE3: return 0.5f * x * (1.0f + tanh_pade3(0.5f * x));
    case SILU_LIN256: return lintab_s(&SILU_L256, x);
    case SILU_LIN1024: return lintab_s(&SILU_L1024, x);
    case SILU_LIN256U: return lintab_s(&SILU_L256U, x);
    case SILU_LIN1024U: return lintab_s(&SILU_L1024U, x);
    case SILU_F16TAB:
        if (x <= -20.0f) return 0.0f;
        if (x >= 20.0f) return x;
        return SILU_TAB[f32_to_fp16(x)];
    default: return x / (1.0f + expf(-x));
    }
}

static inline __m256 silu_lv_v(int lv, int elv, int rlv, __m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f), half = _mm256_set1_ps(0.5f);
    switch (lv) {
    case SILU_SIGEXP:
        return _mm256_mul_ps(x, rcp_lv_v(rlv, _mm256_add_ps(one, exp_lv_v(elv, v_clamp(_mm256_sub_ps(_mm256_setzero_ps(), x), -88.0f, 80.0f)))));
    case SILU_PADE7: case SILU_PADE3: {
        float b[8], o[8];
        _mm256_storeu_ps(b, x);
        for (int i = 0; i < 8; i++) o[i] = silu_lv_s(lv, elv, rlv, b[i]);   /* scalar inside; quality only */
        return _mm256_loadu_ps(o);
    }
    case SILU_LIN256: return lintab_v(&SILU_L256, x);
    case SILU_LIN1024: return lintab_v(&SILU_L1024, x);
    case SILU_LIN256U: return lintab_v(&SILU_L256U, x);
    case SILU_LIN1024U: return lintab_v(&SILU_L1024U, x);
    case SILU_F16TAB: {
        __m128i h = _mm256_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT);
        __m256 g = _mm256_i32gather_ps(SILU_TAB, _mm256_cvtepu16_epi32(h), 4);
        g = _mm256_blendv_ps(g, _mm256_setzero_ps(), _mm256_cmp_ps(x, _mm256_set1_ps(-20.0f), _CMP_LE_OQ));
        return _mm256_blendv_ps(g, x, _mm256_cmp_ps(x, _mm256_set1_ps(20.0f), _CMP_GE_OQ));
    }
    default:
        (void)half;
        return _mm256_div_ps(x, _mm256_add_ps(one, _ZGVdN8v_expf(_mm256_sub_ps(_mm256_setzero_ps(), x))));
    }
}

static void silu_lv(int lv, int elv, int rlv, int simd, float *x, int n) {
    if (lv == SILU_F16TAB) silu_tab_init();
    if (lv >= SILU_LIN256) lintabs_init();
    if ((elv == EXP_TAB8P3 || elv == EXP_TAB64P2) && !exp_t_ready) exp_t_init();
    if (rlv == RCP_TAB1 && !rcp_t_ready) rcp_t_init();
    int i = 0;
    if (simd == SIMD_AVX2) {
        for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, silu_lv_v(lv, elv, rlv, _mm256_loadu_ps(x + i)));
        for (; i < n; i++) x[i] = silu_lv_s(lv, elv, rlv, x[i]);
        return;
    }
    for (; i < n; i++) x[i] = silu_lv_s(lv, elv, rlv, x[i]);
}
static inline void q3_silu(float *x, int n) {
    silu_lv(Q3.lv[F_SILU], Q3.lv[F_EXP], Q3.lv[F_RCP], Q3.lv[F_SIMD], x, n);
}
#endif
/* All hybrid tables, built once (they are small; building them costs < 1 ms). */
static void q3_tables_init_all(void) {
    if (!rsq_t_ready) rsq_t_init();
    if (!rcp_t_ready) rcp_t_init();
    if (!exp_t_ready) exp_t_init();
    lintabs_init();
}
#endif
