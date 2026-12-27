/* q3lm.c - LLM forward pass (gemma-3, qwen3) with selectable math approximations.
 *
 * The engine loads the bf16 safetensors, converts the weights to fp32, and
 * runs the forward pass in fp32. The q3math.h factors select the
 * implementation of rsqrt, rcp, exp, gelu and sin/cos. See spec/quake-llm.md.
 *
 * Modes:
 *   --make-ref     run the eval text and the chat prompts, and write the reference files.
 *   (default)      run the eval text, compare with the reference, print metrics.
 *   --gen          also run greedy generation on the chat prompts and compare.
 */
#define _GNU_SOURCE
#include "q3math.h"
#include <fcntl.h>
#include <float.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <dirent.h>
#include <unistd.h>
#include <x86intrin.h>

/* ---------- OpenBLAS (no header installed) ---------- */
enum { CblasRowMajor = 101, CblasNoTrans = 111, CblasTrans = 112 };
void cblas_sgemm(int, int, int, int, int, int, float, const float *, int,
                 const float *, int, float, float *, int);
void cblas_sgemv(int, int, int, int, float, const float *, int, const float *, int,
                 float, float *, int);
void openblas_set_num_threads(int);

/* ---------- model shape (from config.json) ---------- */
enum { ARCH_GEMMA3, ARCH_QWEN3, ARCH_LLAMA };   /* llama: qwen3 without q/k norm (MiniCPM5) */
static int ARCH;
static int D, NL, NH, NKV, HD, FF, V, QD, KVD, TIED;
static float ROPE_LOCAL, ROPE_GLOBAL, ATTN_SCALE;
#define WINDOW 512
#define EPS 1e-6f
#define MAXCTX 4096
#define MAXTHR 64
#define MAXL 64
#define MAXHD 256

/* gemma3: 5 sliding-window layers, then 1 global. qwen3: all global. */
static int is_global(int l) { return ARCH != ARCH_GEMMA3 || l % 6 == 5; }

typedef struct {
    float *ln_in, *ln_pa, *ln_pf, *ln_ff, *qn, *kn;   /* gemma3: (1 + w); qwen3: w */
    float *wq, *wk, *wv, *wo, *wg, *wu, *wd;
} layer_t;

typedef struct {
    float *embed, *lmhead, *ln_final;
    layer_t L[MAXL];
    float *kc[MAXL], *vc[MAXL];                      /* KV cache [MAXCTX x KVD] */
    float *kq[MAXL], *vq[MAXL];                      /* kvq: quantized copies of the cache */
    float inv_freq_local[MAXHD / 2], inv_freq_global[MAXHD / 2];
    int stop[2];                                     /* generation stop tokens */
    /* lmcull: vocabulary clusters (tools/vocab_clusters.py) */
    int nclu;
    float *cent;                                     /* [nclu x D] centroids */
    float *lm_sorted;                                /* LM-head rows in cluster order [V x D] */
    int *row_of;                                     /* sorted position -> vocabulary id */
    int *cstart;                                     /* [nclu + 1] first sorted row of each cluster */
} model_t;

static model_t M;

/* ---------- timing ---------- */
enum { TC_MATMUL, TC_NORM, TC_TRIG, TC_ROPE, TC_ATTN_DOT, TC_SOFTMAX, TC_GELU,
       TC_OTHER, TC_LMHEAD, NTC };
static const char *const TC_NAMES[NTC] = {"matmul", "norm", "trig", "rope", "attn_dot",
                                          "softmax", "gelu", "other", "lmhead"};
static uint64_t g_cyc[MAXTHR][16];
static int g_threads = 1;

/* Decode GEMV runs on one thread: thread wake-up costs more than the work,
 * and a fixed thread count makes the summation order (and so greedy
 * generation) the same for every --threads value. */
static void gemv1(int rows, int cols, const float *A, const float *x, float *y) {
    if (g_threads > 1) openblas_set_num_threads(1);
    cblas_sgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1.0f, A, cols, x, 1, 0.0f, y, 1);
    if (g_threads > 1) openblas_set_num_threads(g_threads);
}
static double g_tsc_ghz;
#define TB() uint64_t _t0 = __rdtsc()
#define TE(c) (g_cyc[omp_get_thread_num()][c] += __rdtsc() - _t0)

static void tc_sum(uint64_t out[NTC]) {
    for (int c = 0; c < NTC; c++) {
        out[c] = 0;
        for (int t = 0; t < MAXTHR; t++) out[c] += g_cyc[t][c];
    }
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void tsc_calibrate(void) {
    double t0 = now_s();
    uint64_t c0 = __rdtsc();
    while (now_s() - t0 < 0.05) {}
    g_tsc_ghz = (double)(__rdtsc() - c0) / ((now_s() - t0) * 1e9);
}

/* ---------- capture of op inputs (for q3bench replay) ---------- */
enum { CAP_RSQRT, CAP_RCP, CAP_EXP, CAP_GELU, CAP_TRIG, NCAP };
static const char *const CAP_NAMES[NCAP] = {"rsqrt", "rcp", "exp", "gelu", "trig"};
static const int CAP_STRIDE[NCAP] = {1, 1, 61, 31, 1};
static FILE *g_cap[NCAP];
static uint64_t g_cap_n[NCAP];

static void cap_push(int k, const float *x, int n) {
    if (!g_cap[k]) return;
    for (int i = 0; i < n; i++)
        if (g_cap_n[k]++ % CAP_STRIDE[k] == 0) fwrite(x + i, 4, 1, g_cap[k]);
}

/* ---------- safetensors loader ---------- */
#define MAXSHARD 16
static int g_nshard;
static char *g_hdr[MAXSHARD];
static const uint8_t *g_base[MAXSHARD], *g_data_s[MAXSHARD];
static size_t g_size[MAXSHARD];

static int st_has(const char *name) {
    char key[256];
    snprintf(key, sizeof key, "\"%s\"", name);
    for (int k = 0; k < g_nshard; k++) if (strstr(g_hdr[k], key)) return 1;
    return 0;
}

static const uint16_t *st_find(const char *name, size_t nelem) {
    char key[256];
    snprintf(key, sizeof key, "\"%s\"", name);
    const char *p = NULL;
    const uint8_t *g_data = NULL;
    for (int k = 0; k < g_nshard && !p; k++)
        if ((p = strstr(g_hdr[k], key))) g_data = g_data_s[k];
    if (!p) { fprintf(stderr, "error: tensor %s not found\n", name); exit(1); }
    const char *o = strstr(p, "\"data_offsets\"");
    size_t a, b;
    if (!o || sscanf(strchr(o, '[') + 1, "%zu , %zu", &a, &b) != 2) {
        fprintf(stderr, "error: bad header for %s\n", name); exit(1);
    }
    if (b - a != nelem * 2) {
        fprintf(stderr, "error: %s has %zu bytes, expected %zu\n", name, b - a, nelem * 2); exit(1);
    }
    return (const uint16_t *)(g_data + a);
}

/* Quantize and dequantize in place with the ggml block formats (32 weights,
 * fp16 scale). This gives the quality of a quantized model; the arithmetic
 * stays fp32. Q8_0: d = amax/127, q = round(x/d). Q4_0: d = max/-8 (max is
 * the signed value with the largest magnitude), q = min(15, (int)(x/d + 8.5)). */
static void fake_quant(float *w, size_t n, int fmt) {
    for (size_t b = 0; b + 32 <= n; b += 32) {
        float *x = w + b, amax = 0, mx = 0;
        for (int i = 0; i < 32; i++)
            if (fabsf(x[i]) > amax) { amax = fabsf(x[i]); mx = x[i]; }
        if (fmt == WQ_Q8_0) {
            float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
            float dh = fp16_to_f32(f32_to_fp16(d));
            for (int i = 0; i < 32; i++) x[i] = (float)(int)roundf(x[i] * id) * dh;
        } else if (fmt == WQ_Q4_0) {
            float d = mx / -8.0f, id = d ? 1.0f / d : 0.0f;
            float dh = fp16_to_f32(f32_to_fp16(d));
            for (int i = 0; i < 32; i++) {
                int q = (int)(x[i] * id + 8.5f);
                q = q > 15 ? 15 : q;
                x[i] = (float)(q - 8) * dh;
            }
        } else if (fmt == WQ_Q4S) {
            /* q4_0 storage (signed 4-bit codes -8..7, one fp16 scale), but the scale is
             * searched: d = amax / k for k in 6.0 .. 9.0, keep the least squared error. */
            float best_d = 0, best_e = INFINITY;
            for (int ks = 0; ks <= 30; ks++) {
                float k = 6.0f + 0.1f * ks, d = amax / k;
                if (d == 0) break;
                float dh = fp16_to_f32(f32_to_fp16(d)), e = 0;
                for (int i = 0; i < 32; i++) {
                    int q = (int)lrintf(x[i] / dh);
                    q = q < -8 ? -8 : (q > 7 ? 7 : q);
                    float r = x[i] - q * dh;
                    e += r * r;
                }
                if (e < best_e) { best_e = e; best_d = dh; }
            }
            for (int i = 0; i < 32; i++) {
                int q = best_d ? (int)lrintf(x[i] / best_d) : 0;
                q = q < -8 ? -8 : (q > 7 ? 7 : q);
                x[i] = q * best_d;
            }
        } else if (fmt == WQ_POT1 || fmt == WQ_POT2) {
            /* E24d: Q8_0 grid, each code restricted to +-2^a (pot1) or +-2^a +- 2^b (pot2),
             * |code| <= 127, so a multiply is one or two shifts and an add. The scale is
             * searched (amax / k, k = 64 .. 127) for the least squared error; one byte per code. */
            static float near[2][128 * 16 + 1];   /* nearest allowed |code| for |x|/d, at 1/16 steps */
            static int ready;
            if (!ready) {
                int lv[2][129], nlv[2] = {0, 0};
                for (int v = 0; v <= 127; v++) {
                    int u = v, nz = 0;   /* non-zero digits of the canonical signed-digit form */
                    while (u) { if (u & 1) { nz++; u -= 2 - (u & 3); } u >>= 1; }
                    if (nz <= 1) lv[0][nlv[0]++] = v;
                    if (nz <= 2) lv[1][nlv[1]++] = v;
                }
                for (int t = 0; t < 2; t++)
                    for (int i = 0; i <= 128 * 16; i++) {
                        float a = i / 16.0f, bv = 0;
                        for (int j = 0; j < nlv[t]; j++) if (fabsf(lv[t][j] - a) < fabsf(bv - a)) bv = (float)lv[t][j];
                        near[t][i] = bv;
                    }
                ready = 1;
            }
            const float *NT = near[fmt == WQ_POT2];
#define POT_NEAR(a) NT[(int)fminf((a) * 16.0f + 0.5f, 128.0f * 16.0f)]
            float best_d = 0, best_e = INFINITY;
            for (int k = 64; k <= 127; k++) {
                float d = amax / (float)k;
                if (d == 0) break;
                float dh = fp16_to_f32(f32_to_fp16(d)), e = 0;
                for (int i = 0; i < 32; i++) {
                    float bv = POT_NEAR(fabsf(x[i]) / dh);
                    float r = fabsf(x[i]) - bv * dh;
                    e += r * r;
                }
                if (e < best_e) { best_e = e; best_d = dh; }
            }
            for (int i = 0; i < 32; i++) {
                float bv = best_d ? POT_NEAR(fabsf(x[i]) / best_d) : 0.0f;
                x[i] = copysignf(bv * best_d, x[i]);
            }
#undef POT_NEAR
        } else if (fmt == WQ_NF4) {
            /* NF4 (QLoRA): 16 levels at normal quantiles (bitsandbytes get_4bit_type("nf4")),
             * one fp16 absmax scale per 32 weights: 4.5 bits per weight. */
            static const float NF4[16] = {-1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
                -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f, 0.07958029955625534f,
                0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f, 0.44070982933044434f,
                0.5626170039176941f, 0.7229568362236023f, 1.0f};
            float dh = fp16_to_f32(f32_to_fp16(amax));
            for (int i = 0; i < 32; i++) {
                float v = dh ? x[i] / dh : 0.0f;
                int b = 0;
                for (int k = 1; k < 16; k++) if (fabsf(NF4[k] - v) < fabsf(NF4[b] - v)) b = k;
                x[i] = NF4[b] * dh;
            }
        } else {
            /* q4_1: asymmetric, codes 0..15, one fp16 scale and one fp16 minimum (5 bits/weight) */
            float lo = x[0], hi = x[0];
            for (int i = 1; i < 32; i++) { lo = fminf(lo, x[i]); hi = fmaxf(hi, x[i]); }
            float d = (hi - lo) / 15.0f, dh = fp16_to_f32(f32_to_fp16(d)), mh = fp16_to_f32(f32_to_fp16(lo));
            for (int i = 0; i < 32; i++) {
                int q = dh ? (int)lrintf((x[i] - mh) / dh) : 0;
                q = q < 0 ? 0 : (q > 15 ? 15 : q);
                x[i] = mh + q * dh;
            }
        }
    }
}

/* E26 vector quantization: per 32-weight block an fp16 absmax scale; the scaled
 * weights (in [-1, 1]) in groups of g = 2 or 4, each group one byte = index into a
 * 256-entry codebook per tensor. Codebook: k-means (10 Lloyd iterations) on a sample
 * of 262,144 groups, seeded with sample points; every group then takes its nearest
 * codeword. Storage: 8/g + 0.5 bits per weight (vq2 4.5, vq4 2.5). */
#define VQ_K 256
static void vq_quant(float *w, size_t n, int g, int keep_max) {
    size_t nb = n / 32, ng = n / g;
    float *sc = malloc(sizeof(float) * nb);
    int *imax = malloc(sizeof(int) * nb);
    uint8_t *w0sign = malloc(nb);
    for (size_t b = 0; b < nb; b++) {
        float amax = 0;
        imax[b] = 0;
        for (int i = 0; i < 32; i++) if (fabsf(w[b * 32 + i]) > amax) { amax = fabsf(w[b * 32 + i]); imax[b] = i; }
        sc[b] = fp16_to_f32(f32_to_fp16(amax));
        w0sign[b] = w[b * 32 + imax[b]] < 0;
        float id = sc[b] ? 1.0f / sc[b] : 0.0f;
        for (int i = 0; i < 32; i++) w[b * 32 + i] *= id;
    }
    size_t ns = ng < 262144 ? ng : 262144;
    float *smp = malloc(sizeof(float) * ns * g), cb[VQ_K * 4], acc[VQ_K * 4];
    uint64_t r = 0x9E3779B97F4A7C15ull;
    for (size_t s = 0; s < ns; s++) {
        r ^= r << 13; r ^= r >> 7; r ^= r << 17;
        size_t gi = ns == ng ? s : (size_t)(r % ng);
        memcpy(smp + s * g, w + gi * g, sizeof(float) * g);
    }
    for (int k = 0; k < VQ_K; k++) memcpy(cb + k * g, smp + (size_t)((k * 1021u) % ns) * g, sizeof(float) * g);
    int *asg = malloc(sizeof(int) * ns);
    for (int it = 0; it < 10; it++) {
#pragma omp parallel for schedule(static)
        for (size_t s = 0; s < ns; s++) {
            int bk = 0; float bd = INFINITY;
            for (int k = 0; k < VQ_K; k++) {
                float d = 0;
                for (int j = 0; j < g; j++) { float e = smp[s * g + j] - cb[k * g + j]; d += e * e; }
                if (d < bd) { bd = d; bk = k; }
            }
            asg[s] = bk;
        }
        int cnt[VQ_K] = {0};
        memset(acc, 0, sizeof acc);
        for (size_t s = 0; s < ns; s++) {
            cnt[asg[s]]++;
            for (int j = 0; j < g; j++) acc[asg[s] * g + j] += smp[s * g + j];
        }
        for (int k = 0; k < VQ_K; k++)
            if (cnt[k]) for (int j = 0; j < g; j++) cb[k * g + j] = acc[k * g + j] / cnt[k];
    }
#pragma omp parallel for schedule(static)
    for (size_t gi = 0; gi < ng; gi++) {
        float *x = w + gi * g;
        int bk = 0; float bd = INFINITY;
        for (int k = 0; k < VQ_K; k++) {
            float d = 0;
            for (int j = 0; j < g; j++) { float e = x[j] - cb[k * g + j]; d += e * e; }
            if (d < bd) { bd = d; bk = k; }
        }
        memcpy(x, cb + bk * g, sizeof(float) * g);
    }
    for (size_t b = 0; b < nb; b++)
        for (int i = 0; i < 32; i++) w[b * 32 + i] *= sc[b];
    /* vq2m: the block maximum is stored exactly: its position (5 bits) and sign (1 bit), |value| = scale */
    if (keep_max)
        for (size_t b = 0; b < nb; b++) w[b * 32 + imax[b]] = copysignf(sc[b], w0sign[b] ? -1.0f : 1.0f);
    free(sc); free(smp); free(asg); free(imax); free(w0sign);
}

/* Per-tensor weight format (E15, Nanite-style precision): Q3_WQ4 is a comma list
 * of selectors whose matrices use q4_0 while the others use the wq level.
 * Selectors: "L<n>" (all matrices of layer n), "T<type>" (one matrix type in all
 * layers: q k v o gate up down), "L<n>.<type>", "embed" (embedding and tied LM head). */
static const char *const WTYPES[] = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"};
static const char *const WSHORT[] = {"q", "k", "v", "o", "gate", "up", "down"};
static int wq_for(const char *name) {
    const char *sel = getenv("Q3_WQ4");
    if (!sel || !*sel) return Q3.lv[F_WQ];
    int layer = -1, type = -1;
    const char *p = strstr(name, "layers.");
    if (p) layer = atoi(p + 7);
    for (int i = 0; i < 7; i++) if (strstr(name, WTYPES[i])) type = i;
    int is_embed = strstr(name, "embed_tokens") || strstr(name, "lm_head");
    char buf[512];
    snprintf(buf, sizeof buf, "%s", sel);
    for (char *tk = strtok(buf, ","); tk; tk = strtok(NULL, ",")) {
        if (!strcmp(tk, "embed") && is_embed) return WQ_Q4_0;
        if (tk[0] == 'T' && type >= 0 && !strcmp(tk + 1, WSHORT[type])) return WQ_Q4_0;
        if (tk[0] == 'L' && layer >= 0) {
            char *dot = strchr(tk, '.');
            if (atoi(tk + 1) != layer) continue;
            if (!dot) return WQ_Q4_0;
            if (type >= 0 && !strcmp(dot + 1, WSHORT[type])) return WQ_Q4_0;
        }
    }
    return Q3.lv[F_WQ];
}
static double g_wbits, g_wcount;   /* storage bits of the matrices, for the report */

static float *load_f32(const char *name, size_t n, int plus_one) {
    const uint16_t *src = st_find(name, n);
    float *dst = aligned_alloc(64, ((n * 4 + 63) / 64) * 64);
    for (size_t i = 0; i < n; i++) {
        float f = u2f((uint32_t)src[i] << 16);
        dst[i] = plus_one ? 1.0f + f : f;
    }
    /* Quantize the matrices only. Norm vectors stay fp32, as in ggml. */
    if (n >= (size_t)D * HD) {
        int fmt = wq_for(name);
        if (fmt == WQ_VQ2 || fmt == WQ_VQ4 || fmt == WQ_VQ2M) vq_quant(dst, n, fmt == WQ_VQ4 ? 4 : 2, fmt == WQ_VQ2M);
        else if (fmt != WQ_F32) fake_quant(dst, n, fmt);
        /* ggml storage: q8_0 34 bytes and q4_0 18 bytes for each 32 weights; f32 32 bits */
        g_wbits += (double)n * (fmt == WQ_Q8_0 || fmt == WQ_POT1 || fmt == WQ_POT2 ? 8.5 : fmt == WQ_VQ2 ? 4.5 : fmt == WQ_VQ4 ? 2.5 : fmt == WQ_VQ2M ? 4.6875 : (fmt == WQ_Q4_0 || fmt == WQ_Q4S || fmt == WQ_NF4) ? 4.5 : fmt == WQ_Q4_1 ? 5.0 : 32.0);
        g_wcount += (double)n;
    }
    return dst;
}

/* Minimal config.json reader: the number after "key": (first match). */
static double cfg_num(const char *js, const char *key, double dflt) {
    char k[128];
    snprintf(k, sizeof k, "\"%s\"", key);
    const char *p = strstr(js, k);
    if (!p) return dflt;
    p = strchr(p + strlen(k), ':');
    if (!p) return dflt;
    while (*++p == ' ') {}
    if (!strncmp(p, "true", 4)) return 1;
    if (!strncmp(p, "false", 5) || !strncmp(p, "null", 4)) return 0;
    return strtod(p, NULL);
}

static void load_config(const char *dir) {
    char path[1024];
    snprintf(path, sizeof path, "%s/config.json", dir);
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    static char js[1 << 16];
    js[fread(js, 1, sizeof js - 1, f)] = 0;
    fclose(f);
    if (strstr(js, "\"gemma3")) ARCH = ARCH_GEMMA3;
    else if (strstr(js, "\"qwen3\"")) ARCH = ARCH_QWEN3;
    else if (strstr(js, "\"llama\"")) ARCH = ARCH_LLAMA;
    else { fprintf(stderr, "error: %s: model_type not supported (gemma3, qwen3, llama)\n", path); exit(1); }
    D = (int)cfg_num(js, "hidden_size", 0);
    NL = (int)cfg_num(js, "num_hidden_layers", 0);
    NH = (int)cfg_num(js, "num_attention_heads", 0);
    NKV = (int)cfg_num(js, "num_key_value_heads", 0);
    HD = (int)cfg_num(js, "head_dim", 0);
    FF = (int)cfg_num(js, "intermediate_size", 0);
    V = (int)cfg_num(js, "vocab_size", 0);
    TIED = (int)cfg_num(js, "tie_word_embeddings", 1);
    QD = NH * HD;
    KVD = NKV * HD;
    if (ARCH == ARCH_GEMMA3) {
        ROPE_LOCAL = (float)cfg_num(js, "rope_local_base_freq", 10000);
        ROPE_GLOBAL = (float)cfg_num(js, "rope_theta", 1000000);
        ATTN_SCALE = 1.0f / sqrtf((float)cfg_num(js, "query_pre_attn_scalar", HD));
        M.stop[0] = 1; M.stop[1] = 106;               /* <eos>, <end_of_turn> */
    } else {
        ROPE_LOCAL = ROPE_GLOBAL = (float)cfg_num(js, "rope_theta", 1000000);
        ATTN_SCALE = 1.0f / sqrtf((float)HD);
        M.stop[0] = 151645; M.stop[1] = 151643;       /* <|im_end|>, <|endoftext|> */
        if (ARCH == ARCH_LLAMA) {                     /* eos_token_id: a number or a list of up to two */
            const char *e = strstr(js, "\"eos_token_id\"");
            if (e) {
                e = strchr(e, ':') + 1;
                while (*e == ' ' || *e == '[') e++;
                char *end;
                M.stop[0] = M.stop[1] = (int)strtol(e, &end, 10);
                while (*end == ' ' || *end == ',') end++;
                if (*end >= '0' && *end <= '9') M.stop[1] = (int)strtol(end, NULL, 10);
            }
        }
    }
    if (NL > MAXL || HD > MAXHD || D % 8 || HD % 8 || FF % 8 || NH % NKV) {
        fprintf(stderr, "error: model shape not supported\n"); exit(1);
    }
}

static void open_shards(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) { perror(dir); exit(1); }
    struct dirent *e;
    while ((e = readdir(d)) && g_nshard < MAXSHARD) {
        size_t n = strlen(e->d_name);
        if (n < 12 || strcmp(e->d_name + n - 12, ".safetensors")) continue;
        char path[1024];
        snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
        int fd = open(path, O_RDONLY);
        if (fd < 0) { perror(path); exit(1); }
        struct stat st;
        fstat(fd, &st);
        const uint8_t *base = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        uint64_t hl;
        memcpy(&hl, base, 8);
        char *hdr = malloc(hl + 1);
        memcpy(hdr, base + 8, hl);
        hdr[hl] = 0;
        g_hdr[g_nshard] = hdr;
        g_base[g_nshard] = base;
        g_size[g_nshard] = st.st_size;
        g_data_s[g_nshard] = base + 8 + hl;
        g_nshard++;
    }
    closedir(d);
    if (!g_nshard) { fprintf(stderr, "error: no .safetensors in %s\n", dir); exit(1); }
}

static void load_model(const char *dir) {
    load_config(dir);
    open_shards(dir);
    int p1 = ARCH == ARCH_GEMMA3;   /* gemma3 norms multiply by (1 + w) */
    M.embed = load_f32("model.embed_tokens.weight", (size_t)V * D, 0);
    M.lmhead = (!TIED && st_has("lm_head.weight")) ? load_f32("lm_head.weight", (size_t)V * D, 0) : M.embed;
    M.ln_final = load_f32("model.norm.weight", D, p1);
    for (int l = 0; l < NL; l++) {
        char n[128];
        layer_t *L = &M.L[l];
#define LD(field, suffix, cnt, pp) \
        snprintf(n, sizeof n, "model.layers.%d.%s", l, suffix); L->field = load_f32(n, cnt, pp);
        LD(ln_in, "input_layernorm.weight", D, p1)
        LD(ln_pa, "post_attention_layernorm.weight", D, p1)
        if (ARCH == ARCH_GEMMA3) {
            LD(ln_pf, "pre_feedforward_layernorm.weight", D, p1)
            LD(ln_ff, "post_feedforward_layernorm.weight", D, p1)
        }
        if (ARCH != ARCH_LLAMA) {
            LD(qn, "self_attn.q_norm.weight", HD, p1)
            LD(kn, "self_attn.k_norm.weight", HD, p1)
        }
        LD(wq, "self_attn.q_proj.weight", (size_t)QD * D, 0)
        LD(wk, "self_attn.k_proj.weight", (size_t)KVD * D, 0)
        LD(wv, "self_attn.v_proj.weight", (size_t)KVD * D, 0)
        LD(wo, "self_attn.o_proj.weight", (size_t)D * QD, 0)
        LD(wg, "mlp.gate_proj.weight", (size_t)FF * D, 0)
        LD(wu, "mlp.up_proj.weight", (size_t)FF * D, 0)
        LD(wd, "mlp.down_proj.weight", (size_t)D * FF, 0)
#undef LD
        M.kc[l] = aligned_alloc(64, (size_t)MAXCTX * KVD * 4);
        M.vc[l] = aligned_alloc(64, (size_t)MAXCTX * KVD * 4);
        if (Q3.lv[F_KVQ] != KVQ_OFF) {
            M.kq[l] = aligned_alloc(64, (size_t)MAXCTX * KVD * 4);
            M.vq[l] = aligned_alloc(64, (size_t)MAXCTX * KVD * 4);
        }
    }
    for (int k = 0; k < g_nshard; k++) { munmap((void *)g_base[k], g_size[k]); free(g_hdr[k]); }
    /* Same as HF: 1 / base^(arange(0, dim, 2) / dim) in fp32. */
    for (int i = 0; i < HD / 2; i++) {
        M.inv_freq_local[i] = 1.0f / powf(ROPE_LOCAL, (float)(2 * i) / (float)HD);
        M.inv_freq_global[i] = 1.0f / powf(ROPE_GLOBAL, (float)(2 * i) / (float)HD);
    }
}

static void load_clusters(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); fprintf(stderr, "hint: tools/vocab_clusters.py MODEL_DIR %s 1024\n", path); exit(1); }
    int hd[3];
    if (fread(hd, 4, 3, f) != 3 || hd[1] != V || hd[2] != D) { fprintf(stderr, "error: %s does not match the model\n", path); exit(1); }
    int C = hd[0];
    M.nclu = C;
    M.cent = aligned_alloc(64, (size_t)C * D * 4);
    int *assign = malloc(sizeof(int) * V);
    if (fread(M.cent, 4, (size_t)C * D, f) != (size_t)C * D || fread(assign, 4, V, f) != (size_t)V) {
        fprintf(stderr, "error: %s is short\n", path); exit(1);
    }
    fclose(f);
    M.cstart = calloc(C + 1, sizeof(int));
    for (int i = 0; i < V; i++) M.cstart[assign[i] + 1]++;
    for (int c = 0; c < C; c++) M.cstart[c + 1] += M.cstart[c];
    int *fill = malloc(sizeof(int) * C);
    memcpy(fill, M.cstart, sizeof(int) * C);
    M.row_of = malloc(sizeof(int) * V);
    M.lm_sorted = aligned_alloc(64, (size_t)V * D * 4);
    for (int i = 0; i < V; i++) {
        int pos = fill[assign[i]]++;
        M.row_of[pos] = i;
        memcpy(M.lm_sorted + (size_t)pos * D, M.lmhead + (size_t)i * D, (size_t)D * 4);
    }
    free(fill);
    free(assign);
}

/* ---------- kernels with fixed code (same for all configurations) ---------- */

static inline float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

static float *falloc_aq(size_t n) { return aligned_alloc(64, ((n * 4 + 63) / 64) * 64); }

/* ---------- factor mul: sites and the q3 matmul kernel ---------- */
enum { SITE_PROJ, SITE_ATTN, SITE_FFMUL, SITE_LMHEAD, NSITE };
static const char *const SITE_NAMES[NSITE] = {"proj", "attn", "ffmul", "lmhead"};
static int g_site[NSITE] = {1, 1, 1, 1};

/* Q3_MUL_SITES: comma list of proj, attn, ffmul, lmhead (default: all). */
static void sites_from_env(void) {
    const char *v = getenv("Q3_MUL_SITES");
    if (!v || !*v) return;
    for (int k = 0; k < NSITE; k++) g_site[k] = strstr(v, SITE_NAMES[k]) != NULL;
}

static inline int mul_on(int site) { return Q3.lv[F_MUL] != MUL_EXACT && g_site[site]; }

/* Y[T x out] = X[T x in] * W[out x in]^T with the q3 kernel. Tiles of 16
 * tokens x 16 outputs; each W row is used for 4 tokens at a time. The
 * multiply is exact (custom) or approximate (mitchell, lmul). The sum is
 * fp32 addition in all cases (R11). Requires in % 8 == 0. */
#define QT 16
#define QO 16
static void qmatmul(float *Y, const float *X, const float *W, int T, int in, int out, int lv) {
    const int approx = lv >= MUL_MITCHELL;
    int ntb = (T + QT - 1) / QT, nob = (out + QO - 1) / QO;
#pragma omp parallel for schedule(dynamic, 4)
    for (long task = 0; task < (long)ntb * nob; task++) {
        int t_lo = (int)(task % ntb) * QT, o_lo = (int)(task / ntb) * QO;
        int t_hi = t_lo + QT < T ? t_lo + QT : T, o_hi = o_lo + QO < out ? o_lo + QO : out;
        for (int o = o_lo; o < o_hi; o++) {
            const float *w = W + (size_t)o * in;
            for (int t = t_lo; t < t_hi; t += 4) {
                int nt = t_hi - t < 4 ? t_hi - t : 4;
                const float *x0 = X + (size_t)t * in;
                __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
                if (approx) {
                    for (int i = 0; i < in; i += 8) {
                        __m256 wv = _mm256_loadu_ps(w + i);
                        a0 = _mm256_add_ps(a0, mul_lv_v(lv, _mm256_loadu_ps(x0 + i), wv));
                        if (nt > 1) a1 = _mm256_add_ps(a1, mul_lv_v(lv, _mm256_loadu_ps(x0 + in + i), wv));
                        if (nt > 2) a2 = _mm256_add_ps(a2, mul_lv_v(lv, _mm256_loadu_ps(x0 + 2 * in + i), wv));
                        if (nt > 3) a3 = _mm256_add_ps(a3, mul_lv_v(lv, _mm256_loadu_ps(x0 + 3 * in + i), wv));
                    }
                } else {
                    for (int i = 0; i < in; i += 8) {
                        __m256 wv = _mm256_loadu_ps(w + i);
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + i), wv, a0);
                        if (nt > 1) a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + in + i), wv, a1);
                        if (nt > 2) a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + 2 * in + i), wv, a2);
                        if (nt > 3) a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + 3 * in + i), wv, a3);
                    }
                }
                Y[(size_t)t * out + o] = hsum256(a0);
                if (nt > 1) Y[(size_t)(t + 1) * out + o] = hsum256(a1);
                if (nt > 2) Y[(size_t)(t + 2) * out + o] = hsum256(a2);
                if (nt > 3) Y[(size_t)(t + 3) * out + o] = hsum256(a3);
            }
        }
    }
}

/* Factor aq: a quantized copy of the matmul input X (T rows of length in). */
static float *g_aqbuf;
static size_t g_aqcap;
static const float *aq_input(const float *X, int T, int in) {
    if (Q3.lv[F_AQ] == AQ_F32) return X;
    size_t n = (size_t)T * in;
    if (n > g_aqcap) { free(g_aqbuf); g_aqbuf = falloc_aq(n); g_aqcap = n; }
    memcpy(g_aqbuf, X, n * 4);
    if (Q3.lv[F_AQ] == AQ_Q8B32) {
        fake_quant(g_aqbuf, n, WQ_Q8_0);   /* in % 32 == 0: blocks do not cross rows */
    } else {
        for (int t = 0; t < T; t++) {
            float *x = g_aqbuf + (size_t)t * in, amax = 0;
            for (int i = 0; i < in; i++) if (fabsf(x[i]) > amax) amax = fabsf(x[i]);
            float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
            for (int i = 0; i < in; i++) x[i] = (float)(int)roundf(x[i] * id) * d;
        }
    }
    return g_aqbuf;
}

/* Y[T x out] = X[T x in] * W[out x in]^T */
static void matmul(float *Y, const float *X, const float *W, int T, int in, int out) {
    TB();
    X = aq_input(X, T, in);
    if (mul_on(SITE_PROJ)) {
        qmatmul(Y, X, W, T, in, out, Q3.lv[F_MUL]);
        TE(TC_MATMUL);
        return;
    }
    if (T == 1)   /* decode: sgemm with M = 1 does not use the GEMV kernel */
        gemv1(out, in, W, X, Y);
    else
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, out, in, 1.0f, X, in, W, in, 0.0f, Y, out);
    TE(TC_MATMUL);
}

static inline float dot(const float *a, const float *b, int n) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    return hsum256(acc);
}

static inline float sum(const float *a, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) acc = _mm256_add_ps(acc, _mm256_loadu_ps(a + i));
    float s = hsum256(acc);
    for (; i < n; i++) s += a[i];
    return s;
}

/* out = in * rsqrt(mean(in^2) + eps) * w1  (w1 = 1 + weight). The rsqrt is the factor. */
static void rmsnorm(float *out, const float *in, const float *w1, int n) {
    float ss = dot(in, in, n);
    float a = ss / (float)n + EPS;
    cap_push(CAP_RSQRT, &a, 1);
    float r = q3_rsqrt(a);
    for (int i = 0; i < n; i++) out[i] = (in[i] * r) * w1[i];
}

static void rmsnorm_rows(float *out, const float *in, const float *w1, int rows, int n) {
    TB();
    for (int r = 0; r < rows; r++) rmsnorm(out + (size_t)r * n, in + (size_t)r * n, w1, n);
    TE(TC_NORM);
}

/* ---------- forward ---------- */

typedef struct {
    float *x, *h, *q, *k, *v, *att, *o, *g, *u;
    float *sin_l, *cos_l, *sin_g, *cos_g, *ang;
    float *score[MAXTHR];
    int cap;   /* rows */
} work_t;

static work_t W;

static float *falloc(size_t n) { return aligned_alloc(64, ((n * 4 + 63) / 64) * 64); }

static void work_alloc(int T) {
    W.cap = T;
    W.x = falloc((size_t)T * D); W.h = falloc((size_t)T * D); W.o = falloc((size_t)T * D);
    W.q = falloc((size_t)T * QD); W.att = falloc((size_t)T * QD);
    W.k = falloc((size_t)T * KVD); W.v = falloc((size_t)T * KVD);
    W.g = falloc((size_t)T * FF); W.u = falloc((size_t)T * FF);
    W.sin_l = falloc((size_t)T * HD / 2); W.cos_l = falloc((size_t)T * HD / 2);
    W.sin_g = falloc((size_t)T * HD / 2); W.cos_g = falloc((size_t)T * HD / 2);
    W.ang = falloc((size_t)T * HD / 2);
    for (int i = 0; i < MAXTHR; i++) W.score[i] = falloc(MAXCTX);
}

/* HF rotate_half form, h = HD/2: out[i] = x[i] c[i] - x[i+h] s[i]; out[i+h] = x[i+h] c[i] + x[i] s[i]. */
static void rope_apply(float *x, const float *s, const float *c) {
    for (int i = 0; i < HD / 2; i++) {
        float a = x[i], b = x[i + HD / 2];
        x[i] = a * c[i] - b * s[i];
        x[i + HD / 2] = b * c[i] + a * s[i];
    }
}

static void trig_tables(int T, int pos0, const float *inv, float *s, float *c) {
    TB();
    for (int t = 0; t < T; t++)
        for (int i = 0; i < HD / 2; i++) W.ang[(size_t)t * HD / 2 + i] = (float)(pos0 + t) * inv[i];
    cap_push(CAP_TRIG, W.ang, T * HD / 2);
    q3_sincos(W.ang, s, c, T * HD / 2);
    TE(TC_TRIG);
}

/* E17 counters, one row for each thread: keys seen, keys dropped by the threshold,
 * keys in 64-key blocks that an exact bound would skip (Q3_ATTBOUND=1). */
static uint64_t g_att[MAXTHR][8];

/* kvq: the cache row used for position j when the query is at position p. */
#define KV_OLD 128
static inline int kv_quant_at(int j, int p) {
    int lv = Q3.lv[F_KVQ];
    if (lv == KVQ_Q8ALL || lv == KVQ_Q4ALL) return 1;
    if (lv == KVQ_Q8OLD || lv == KVQ_Q4OLD) return j < p - KV_OLD;
    return 0;
}

/* Attention for one query row of one head. Uses cache rows [lo, p] of KV head kvh. */
static void attend(float *out, const float *q, int l, int lo, int p, int kvh) {
    float *sc = W.score[omp_get_thread_num()];
    int n = p - lo + 1;
    const float *kc = M.kc[l] + (size_t)lo * KVD + kvh * HD, *vc = M.vc[l] + (size_t)lo * KVD + kvh * HD;
    const float *kcq = NULL, *vcq = NULL;
    if (Q3.lv[F_KVQ] != KVQ_OFF) {
        kcq = M.kq[l] + (size_t)lo * KVD + kvh * HD;
        vcq = M.vq[l] + (size_t)lo * KVD + kvh * HD;
    }
#define KROW(j) ((kcq && kv_quant_at(lo + (j), p)) ? kcq + (size_t)(j) * KVD : kc + (size_t)(j) * KVD)
#define VROW(j) ((vcq && kv_quant_at(lo + (j), p)) ? vcq + (size_t)(j) * KVD : vc + (size_t)(j) * KVD)
    {
        TB();
        if (mul_on(SITE_ATTN) && Q3.lv[F_MUL] >= MUL_MITCHELL) {
            for (int j = 0; j < n; j++) {
                const float *kr = KROW(j);
                __m256 acc = _mm256_setzero_ps();
                for (int i = 0; i < HD; i += 8)
                    acc = _mm256_add_ps(acc, mul_lv_v(Q3.lv[F_MUL], _mm256_loadu_ps(q + i), _mm256_loadu_ps(kr + i)));
                sc[j] = hsum256(acc) * ATTN_SCALE;
            }
        } else
            for (int j = 0; j < n; j++) sc[j] = dot(q, KROW(j), HD) * ATTN_SCALE;
        TE(TC_ATTN_DOT);
    }
    {
        TB();
        float m = -FLT_MAX;
        for (int j = 0; j < n; j++) m = sc[j] > m ? sc[j] : m;
        for (int j = 0; j < n; j++) sc[j] -= m;
        cap_push(CAP_EXP, sc, n);
        uint64_t *cnt = g_att[omp_get_thread_num()];
        cnt[0] += n;
        if (getenv("Q3_ATTBOUND") && atoi(getenv("Q3_ATTBOUND")) > 0) {
            /* Exact block bound: for each 64-key block, score <= c.q + r |q| (scaled);
             * count the keys of blocks whose bound is below max - 12. */
            float qn = sqrtf(dot(q, q, HD));
            for (int b0 = 0; b0 < n; b0 += 64) {
                int b1 = b0 + 64 < n ? b0 + 64 : n;
                float cen[MAXHD] = {0}, r2 = 0;
                for (int j = b0; j < b1; j++) { const float *kr = KROW(j); for (int i = 0; i < HD; i++) cen[i] += kr[i]; }
                for (int i = 0; i < HD; i++) cen[i] /= (float)(b1 - b0);
                for (int j = b0; j < b1; j++) {
                    const float *kr = KROW(j);
                    float d2 = 0;
                    for (int i = 0; i < HD; i++) d2 += (kr[i] - cen[i]) * (kr[i] - cen[i]);
                    if (d2 > r2) r2 = d2;
                }
                float ub = (dot(q, cen, HD) + sqrtf(r2) * qn) * ATTN_SCALE - m;   /* relative to the max */
                if (ub < -12.0f) cnt[2] += b1 - b0;
            }
        }
        if (Q3.lv[F_ATTCULL] != ATC_OFF) {
            static const float T[] = {0, 20, 16, 12, 8, 4};
            float thr = -T[Q3.lv[F_ATTCULL]];
            for (int j = 0; j < n; j++) if (sc[j] < thr) { sc[j] = -INFINITY; cnt[1]++; }
        }
        q3_exp(sc, n);
        float s = sum(sc, n);
        cap_push(CAP_RCP, &s, 1);
        float inv = q3_rcp(s);
        for (int j = 0; j < n; j++) sc[j] *= inv;
        TE(TC_SOFTMAX);
    }
    {
        TB();
        __m256 acc[MAXHD / 8];
        for (int i = 0; i < HD / 8; i++) acc[i] = _mm256_setzero_ps();
        if (mul_on(SITE_ATTN) && Q3.lv[F_MUL] >= MUL_MITCHELL) {
            for (int j = 0; j < n; j++) {
                __m256 pj = _mm256_set1_ps(sc[j]);
                const float *vr = VROW(j);
                for (int i = 0; i < HD / 8; i++)
                    acc[i] = _mm256_add_ps(acc[i], mul_lv_v(Q3.lv[F_MUL], pj, _mm256_loadu_ps(vr + 8 * i)));
            }
        } else
            for (int j = 0; j < n; j++) {
                if (sc[j] == 0.0f) continue;   /* attcull: a dropped key adds nothing */
                __m256 pj = _mm256_set1_ps(sc[j]);
                const float *vr = VROW(j);
                for (int i = 0; i < HD / 8; i++) acc[i] = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vr + 8 * i), acc[i]);
            }
        for (int i = 0; i < HD / 8; i++) _mm256_storeu_ps(out + 8 * i, acc[i]);
        TE(TC_ATTN_DOT);
    }
#undef KROW
#undef VROW
}

static int g_capture_serial;

/* Run T tokens at positions pos0..pos0+T-1. Output: final-normed hidden in W.h. */
static void sparsify_rows(float *x, int T, int n, int lv);
/* E43: Q3_ACTSTAT=FILE sums x^2 of every input column of the four matmul inputs of each
 * layer (attention input, o input, FFN input, down input) and of the residual stream at the
 * layer's input, and writes them at exit: per layer D, QD, D, FF, D doubles, then the token count. */
static double *g_act[MAXL][5], g_act_n;
static int g_act_on = -1;
static void act_acc(int l, int k, const float *x, int T, int n) {
    if (g_act_on < 0) g_act_on = getenv("Q3_ACTSTAT") != NULL;
    if (!g_act_on) return;
    if (!g_act[l][k]) g_act[l][k] = calloc(n, sizeof(double));
    double *a = g_act[l][k];
    for (int t = 0; t < T; t++)
        for (int i = 0; i < n; i++) { double v = x[(size_t)t * n + i]; a[i] += v * v; }
    if (l == 0 && k == 0) g_act_n += T;
}
static void act_write(void) {
    const char *f = getenv("Q3_ACTSTAT");
    if (!f) return;
    FILE *o = fopen(f, "wb");
    if (!o) { perror(f); return; }
    int dims[5] = {D, QD, D, FF, D};
    for (int l = 0; l < NL; l++)
        for (int k = 0; k < 5; k++) {
            if (g_act[l][k]) fwrite(g_act[l][k], sizeof(double), dims[k], o);
            else { double z = 0; for (int i = 0; i < dims[k]; i++) fwrite(&z, sizeof z, 1, o); }
        }
    fwrite(&g_act_n, sizeof g_act_n, 1, o);
    fclose(o);
}
static double g_ffc_drop, g_ffc_all;
static void forward(const int *tok, int T, int pos0) {
    if (T > W.cap || pos0 + T > MAXCTX) { fprintf(stderr, "error: context too long\n"); exit(1); }
    {
        TB();
        const float scale = ARCH == ARCH_GEMMA3 ? sqrtf((float)D) : 1.0f;
        for (int t = 0; t < T; t++)
            for (int i = 0; i < D; i++) W.x[(size_t)t * D + i] = M.embed[(size_t)tok[t] * D + i] * scale;
        TE(TC_OTHER);
    }
    trig_tables(T, pos0, M.inv_freq_local, W.sin_l, W.cos_l);
    trig_tables(T, pos0, M.inv_freq_global, W.sin_g, W.cos_g);

    for (int l = 0; l < NL; l++) {
        layer_t *L = &M.L[l];
        int glob = is_global(l);
        const float *S = glob ? W.sin_g : W.sin_l, *C = glob ? W.cos_g : W.cos_l;

        rmsnorm_rows(W.h, W.x, L->ln_in, T, D);
        act_acc(l, 0, W.h, T, D);
        act_acc(l, 4, W.x, T, D);
        matmul(W.q, W.h, L->wq, T, D, QD);
        matmul(W.k, W.h, L->wk, T, D, KVD);
        matmul(W.v, W.h, L->wv, T, D, KVD);
        if (ARCH != ARCH_LLAMA) {
            rmsnorm_rows(W.q, W.q, L->qn, T * NH, HD);
            rmsnorm_rows(W.k, W.k, L->kn, T * NKV, HD);
        }
        {
            TB();
            for (int t = 0; t < T; t++) {
                const float *s = S + (size_t)t * HD / 2, *c = C + (size_t)t * HD / 2;
                for (int h = 0; h < NH; h++) rope_apply(W.q + (size_t)t * QD + h * HD, s, c);
                for (int h = 0; h < NKV; h++) rope_apply(W.k + (size_t)t * KVD + h * HD, s, c);
            }
            TE(TC_ROPE);
        }
        {
            TB();
            memcpy(M.kc[l] + (size_t)pos0 * KVD, W.k, (size_t)T * KVD * 4);
            memcpy(M.vc[l] + (size_t)pos0 * KVD, W.v, (size_t)T * KVD * 4);
            if (Q3.lv[F_KVQ] != KVQ_OFF) {
                int fmt = (Q3.lv[F_KVQ] == KVQ_Q4OLD || Q3.lv[F_KVQ] == KVQ_Q4ALL) ? WQ_Q4_0 : WQ_Q8_0;
                float *kq = M.kq[l] + (size_t)pos0 * KVD, *vq = M.vq[l] + (size_t)pos0 * KVD;
                memcpy(kq, W.k, (size_t)T * KVD * 4);
                memcpy(vq, W.v, (size_t)T * KVD * 4);
                fake_quant(kq, (size_t)T * KVD, fmt);   /* HD % 32 == 0: blocks stay inside a head row */
                fake_quant(vq, (size_t)T * KVD, fmt);
            }
            TE(TC_OTHER);
        }
#pragma omp parallel for schedule(dynamic, 8) if (!g_capture_serial)
        for (int th = 0; th < T * NH; th++) {
            int t = th / NH, h = th % NH, p = pos0 + t;
            int lo = glob ? 0 : (p - WINDOW + 1 > 0 ? p - WINDOW + 1 : 0);
            attend(W.att + (size_t)t * QD + h * HD, W.q + (size_t)t * QD + h * HD, l, lo, p, h / (NH / NKV));
        }
        act_acc(l, 1, W.att, T, QD);
        matmul(W.o, W.att, L->wo, T, QD, D);
        if (ARCH == ARCH_GEMMA3) rmsnorm_rows(W.o, W.o, L->ln_pa, T, D);
        {
            TB();
            for (size_t i = 0; i < (size_t)T * D; i++) W.x[i] += W.o[i];
            TE(TC_OTHER);
        }
        /* Pre-FFN norm: gemma3 pre_feedforward_layernorm; qwen3 post_attention_layernorm. */
        rmsnorm_rows(W.h, W.x, ARCH == ARCH_GEMMA3 ? L->ln_pf : L->ln_pa, T, D);
        if (Q3.lv[F_FFCULL] >= FFC_G25) sparsify_rows(W.h, T, D, Q3.lv[F_FFCULL]);
        act_acc(l, 2, W.h, T, D);
        matmul(W.g, W.h, L->wg, T, D, FF);
        matmul(W.u, W.h, L->wu, T, D, FF);
        {
            TB();
            cap_push(CAP_GELU, W.g, T * FF);
            if (ARCH == ARCH_GEMMA3) q3_gelu(W.g, T * FF);
            else q3_silu(W.g, T * FF);
            TE(TC_GELU);
        }
        {
            TB();
            if (mul_on(SITE_FFMUL) && Q3.lv[F_MUL] >= MUL_MITCHELL) {
                    for (size_t i = 0; i < (size_t)T * FF; i += 8)   /* FF % 8 == 0 */
                    _mm256_storeu_ps(W.g + i, mul_lv_v(Q3.lv[F_MUL], _mm256_loadu_ps(W.g + i), _mm256_loadu_ps(W.u + i)));
            } else
                for (size_t i = 0; i < (size_t)T * FF; i++) W.g[i] *= W.u[i];
            TE(TC_OTHER);
        }
        if (Q3.lv[F_FFCULL] != FFC_OFF) sparsify_rows(W.g, T, FF, Q3.lv[F_FFCULL]);
        act_acc(l, 3, W.g, T, FF);
        matmul(W.o, W.g, L->wd, T, FF, D);
        if (ARCH == ARCH_GEMMA3) rmsnorm_rows(W.o, W.o, L->ln_ff, T, D);
        {
            TB();
            for (size_t i = 0; i < (size_t)T * D; i++) W.x[i] += W.o[i];
            TE(TC_OTHER);
        }
    }
    rmsnorm_rows(W.h, W.x, M.ln_final, T, D);
}

/* ffcull (E25): zero the n_drop smallest |x| of each row (quickselect on |x|). */
static void sparsify_rows(float *x, int T, int n, int lv) {
    static const float S[] = {0, 0.25f, 0.40f, 0.50f, 0.60f, 0.70f, 0.25f, 0.40f, 0.50f};
    int nd = (int)(S[lv] * n);
    if (nd <= 0) return;
#pragma omp parallel for schedule(static)
    for (int t = 0; t < T; t++) {
        float *r = x + (size_t)t * n, *a = malloc(sizeof(float) * n);
        for (int i = 0; i < n; i++) a[i] = fabsf(r[i]);
        int lo = 0, hi = n - 1, k = nd - 1;   /* k-th smallest of a */
        while (lo < hi) {
            float p = a[(lo + hi) / 2];
            int i = lo, j = hi;
            while (i <= j) {
                while (a[i] < p) i++;
                while (a[j] > p) j--;
                if (i <= j) { float s = a[i]; a[i] = a[j]; a[j] = s; i++; j--; }
            }
            if (k <= j) hi = j; else if (k >= i) lo = i; else break;
        }
        float thr = a[k];
        int dropped = 0;
        for (int i = 0; i < n && dropped < nd; i++) if (fabsf(r[i]) <= thr) { r[i] = 0; dropped++; }
        free(a);
    }
    g_ffc_drop += (double)nd * T; g_ffc_all += (double)n * T;
}

/* ---------- token files ---------- */

static int read_ids_line(FILE *f, int *ids, int max) {
    int n = 0, c;
    long v = 0;
    int in = 0;
    while ((c = fgetc(f)) != EOF) {
        if (c >= '0' && c <= '9') { v = v * 10 + (c - '0'); in = 1; continue; }
        if (in && n < max) ids[n++] = (int)v;
        v = 0; in = 0;
        if (c == '\n' && n > 0) return n;
    }
    if (in && n < max) ids[n++] = (int)v;
    return n;
}

/* ---------- metrics ---------- */

typedef struct {
    double kl_mean, kl_p99, kl_max, top1_agree, ppl, ppl_ref, lp_maxabs, captured, target_miss;
    double gen_first_div, gen_exact;
    int gen_ran;
    double ns_prefill[NTC], ns_decode[NTC], ns_prefill_total, ns_decode_total;
    double wall_s;
} metrics_t;

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

#define LM_CHUNK 32

/* Log-softmax with exact math (double accumulation). This is not a factor. */
static void log_softmax(const float *z, float *lp, int *argmax) {
    float m = -FLT_MAX;
    int am = 0;
    for (int i = 0; i < V; i++) if (z[i] > m) { m = z[i]; am = i; }
    double s = 0;
    for (int i = 0; i < V; i++) s += exp((double)z[i] - m);
    double lse = m + log(s);
    for (int i = 0; i < V; i++) lp[i] = (float)((double)z[i] - lse);
    *argmax = am;
}

/* lmcull: for each row, score the centroids, take the best clusters until the
 * budget share of the vocabulary is reached, score their rows (one contiguous
 * block each), and set every other logit to -inf. */
static void lm_head_culled(float *logits, const float *h, int T) {
    static const float budget[] = {0, 0.05f, 0.10f, 0.20f, 0.30f};
    int C = M.nclu, want = (int)(budget[Q3.lv[F_LMCULL]] * V);
    float *cs = malloc(sizeof(float) * C);
    int *idx = malloc(sizeof(int) * C);
    float *blk = falloc_aq(V);
    for (int t = 0; t < T; t++) {
        const float *ht = h + (size_t)t * D;
        float *lt = logits + (size_t)t * V;
        gemv1(C, D, M.cent, ht, cs);
        for (int c = 0; c < C; c++) idx[c] = c;
        /* partial selection: the best clusters first, until the budget is met */
        int got = 0, nsel = 0;
        while (got < want && nsel < C) {
            int b = nsel;
            for (int c = nsel + 1; c < C; c++) if (cs[idx[c]] > cs[idx[b]]) b = c;
            int tmp = idx[nsel]; idx[nsel] = idx[b]; idx[b] = tmp;
            int c = idx[nsel++];
            got += M.cstart[c + 1] - M.cstart[c];
        }
        for (int i = 0; i < V; i++) lt[i] = -INFINITY;
        for (int k = 0; k < nsel; k++) {
            int c = idx[k], r0 = M.cstart[c], n = M.cstart[c + 1] - r0;
            if (!n) continue;
            gemv1(n, D, M.lm_sorted + (size_t)r0 * D, ht, blk);
            for (int j = 0; j < n; j++) lt[M.row_of[r0 + j]] = blk[j];
        }
    }
    free(cs); free(idx); free(blk);
}

static void lm_head(float *logits, const float *h, int T) {
    TB();
    h = aq_input(h, T, D);
    if (Q3.lv[F_LMCULL] != LMC_OFF) {
        lm_head_culled(logits, h, T);
        TE(TC_LMHEAD);
        return;
    }
    if (mul_on(SITE_LMHEAD)) {
        qmatmul(logits, h, M.lmhead, T, D, V, Q3.lv[F_MUL]);
        TE(TC_LMHEAD);
        return;
    }
    if (T == 1)
        gemv1(V, D, M.lmhead, h, logits);
    else
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, V, D, 1.0f, h, D, M.lmhead, D, 0.0f, logits, V);
    TE(TC_LMHEAD);
}

/* Teacher-forced eval. make_ref: write lp to ref file. Else: compare with ref. */
static void eval_text(const int *tok, int T, const char *ref_path, int make_ref,
                      const char *dump_path, int dump_stride, metrics_t *mt) {
    uint64_t c0[NTC], c1[NTC];
    tc_sum(c0);
    forward(tok, T, 0);
    tc_sum(c1);
    double tot = 0;
    for (int c = 0; c < NTC; c++) {
        mt->ns_prefill[c] = (c1[c] - c0[c]) / g_tsc_ghz / T;
        if (c != TC_LMHEAD) tot += mt->ns_prefill[c];
    }
    mt->ns_prefill_total = tot;

    int P = T - 1;   /* predicted positions */
    size_t bytes = (size_t)P * V * 4;
    float *ref = NULL;
    FILE *rf = NULL;
    if (make_ref) {
        rf = fopen(ref_path, "wb");
        if (!rf) { perror(ref_path); exit(1); }
    } else {
        int fd = open(ref_path, O_RDONLY);
        if (fd < 0) { perror(ref_path); fprintf(stderr, "hint: run --make-ref first\n"); exit(1); }
        struct stat st;
        fstat(fd, &st);
        if ((size_t)st.st_size != bytes) {
            fprintf(stderr, "error: %s has %zu bytes, expected %zu (different eval length?)\n",
                    ref_path, (size_t)st.st_size, bytes);
            exit(1);
        }
        ref = mmap(NULL, bytes, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
    }
    FILE *df = dump_path ? fopen(dump_path, "wb") : NULL;

    float *logits = falloc((size_t)LM_CHUNK * V), *lp = falloc((size_t)LM_CHUNK * V);
    double *kl = malloc(sizeof(double) * P), *nll = malloc(sizeof(double) * P), *nll_ref = malloc(sizeof(double) * P);
    int *agree = malloc(sizeof(int) * P);
    double *captured = calloc(P, sizeof(double));
    int *miss = calloc(P, sizeof(int));
    double lpmax = 0;

    for (int t0 = 0; t0 < P; t0 += LM_CHUNK) {
        int n = P - t0 < LM_CHUNK ? P - t0 : LM_CHUNK;
        lm_head(logits, W.h + (size_t)t0 * D, n);
        if (df)
            for (int i = 0; i < n; i++)
                if ((t0 + i) % dump_stride == 0) fwrite(logits + (size_t)i * V, 4, V, df);
#pragma omp parallel for schedule(dynamic, 1) reduction(max : lpmax)
        for (int i = 0; i < n; i++) {
            int t = t0 + i, am;
            float *z = logits + (size_t)i * V, *l = lp + (size_t)i * V;
            log_softmax(z, l, &am);
            nll[t] = -l[tok[t + 1]];
            if (make_ref) { kl[t] = 0; agree[t] = 1; nll_ref[t] = nll[t]; continue; }
            const float *r = ref + (size_t)t * V;
            double k = 0, mx = 0, capt = 0;
            float rm = -FLT_MAX;
            int ram = 0;
            if (Q3.lv[F_LMCULL] != LMC_OFF) {
                /* Truncated distribution: reverse KL of the renormalized scored set,
                 * and the reference mass inside the set. */
                for (int j = 0; j < V; j++) {
                    if (r[j] > rm) { rm = r[j]; ram = j; }
                    if (isinf(l[j])) continue;
                    k += exp((double)l[j]) * ((double)l[j] - r[j]);
                    capt += exp((double)r[j]);
                    double d = fabs((double)r[j] - l[j]);
                    if (d > mx) mx = d;
                }
                captured[t] = capt;
                if (isinf(l[tok[t + 1]])) { nll[t] = -r[tok[t + 1]]; miss[t] = 1; }
            } else
                for (int j = 0; j < V; j++) {
                    double d = (double)r[j] - l[j];
                    k += exp((double)r[j]) * d;
                    if (fabs(d) > mx) mx = fabs(d);
                    if (r[j] > rm) { rm = r[j]; ram = j; }
                }
            kl[t] = k;
            agree[t] = (ram == am);
            nll_ref[t] = -r[tok[t + 1]];
            if (mx > lpmax) lpmax = mx;
        }
        if (rf) fwrite(lp, 4, (size_t)n * V, rf);
    }
    if (rf) fclose(rf);
    if (df) fclose(df);
    if (ref) munmap(ref, bytes);

    double ks = 0, ns = 0, nrs = 0, cs_ = 0;
    int ag = 0, ms = 0;
    for (int t = 0; t < P; t++) { ks += kl[t]; ns += nll[t]; nrs += nll_ref[t]; ag += agree[t]; cs_ += captured[t]; ms += miss[t]; }
    mt->captured = cs_ / P;
    mt->target_miss = (double)ms / P;
    mt->kl_mean = ks / P;
    mt->ppl = exp(ns / P);
    mt->ppl_ref = exp(nrs / P);
    mt->top1_agree = (double)ag / P;
    mt->lp_maxabs = lpmax;
    qsort(kl, P, sizeof(double), cmp_d);
    mt->kl_p99 = kl[(int)(0.99 * (P - 1))];
    mt->kl_max = kl[P - 1];
    free(logits); free(lp); free(kl); free(nll); free(nll_ref); free(agree); free(captured); free(miss);
}

/* ---------- greedy generation ---------- */
#define GEN_N 64
#define MAXPROMPTS 16

static int greedy_next(float *logits) {
    lm_head(logits, W.h, 1);
    int am = 0;
    for (int i = 1; i < V; i++) if (logits[i] > logits[am]) am = i;
    return am;
}

/* Returns the number of generated tokens. Stops at the model's stop tokens. */
static int generate(const int *prompt, int n, int *out, int *ntok_decoded) {
    static float *logits;
    if (!logits) logits = falloc(V);
    forward(prompt, n, 0);
    /* Use only the last row: copy it to row 0. */
    memmove(W.h, W.h + (size_t)(n - 1) * D, D * 4);
    int g = 0, pos = n;
    int nx = greedy_next(logits);
    while (1) {
        out[g++] = nx;
        if (nx == M.stop[0] || nx == M.stop[1] || g >= GEN_N) break;
        forward(&nx, 1, pos++);
        (*ntok_decoded)++;
        nx = greedy_next(logits);
    }
    return g;
}

static void run_gen(const char *prompts_path, const char *ref_gen_path, int make_ref,
                    const char *gen_out, metrics_t *mt) {
    FILE *pf = fopen(prompts_path, "r");
    if (!pf) { perror(prompts_path); exit(1); }
    FILE *rg = fopen(ref_gen_path, make_ref ? "w" : "r");
    if (!rg) { perror(ref_gen_path); exit(1); }
    FILE *go = gen_out ? fopen(gen_out, "w") : NULL;
    static int prompt[MAXCTX], out[GEN_N], refo[GEN_N];
    int np = 0, n, ndec = 0;
    double fd = 0;
    int exact = 0;
    uint64_t c0[NTC], c1[NTC];
    tc_sum(c0);
    while ((n = read_ids_line(pf, prompt, MAXCTX)) > 0 && np < MAXPROMPTS) {
        int g = generate(prompt, n, out, &ndec);
        if (go) { for (int i = 0; i < g; i++) fprintf(go, "%d ", out[i]); fprintf(go, "\n"); }
        if (make_ref) {
            for (int i = 0; i < g; i++) fprintf(rg, "%d ", out[i]);
            fprintf(rg, "\n");
        } else {
            int rn = read_ids_line(rg, refo, GEN_N), d = 0;
            while (d < g && d < rn && out[d] == refo[d]) d++;
            fd += d;
            if (d == g && d == rn) exact++;
        }
        np++;
    }
    tc_sum(c1);
    /* Decode timing covers only the single-token forward calls. Prompt
     * prefill is also included in c1-c0, so this is an upper bound. */
    double tot = 0;
    for (int c = 0; c < NTC; c++) {
        mt->ns_decode[c] = ndec ? (c1[c] - c0[c]) / g_tsc_ghz / ndec : 0;
        if (c != TC_LMHEAD) tot += mt->ns_decode[c];
    }
    mt->ns_decode_total = tot;
    mt->gen_first_div = np ? fd / np : 0;
    mt->gen_exact = exact;
    mt->gen_ran = 1;
    fclose(pf); fclose(rg);
    if (go) fclose(go);
}

/* ---------- --score: log-likelihood of continuations (task benchmarks) ---------- */
/* Each line: context ids, "|", continuation ids. Prints "sum_logprob n_tokens"
 * for each line. The log-softmax is exact; every factor applies to the forward. */
static void run_score(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(1); }
    static char line[1 << 16];
    static int tok[MAXCTX];
    float *logits = falloc((size_t)LM_CHUNK * V), *lp = falloc(V);
    while (fgets(line, sizeof line, f)) {
        char *bar = strchr(line, '|');
        if (!bar) continue;
        *bar = 0;
        int nc = 0, nt = 0;
        for (char *p = strtok(line, " \n"); p; p = strtok(NULL, " \n")) if (nc < MAXCTX) tok[nc++] = atoi(p);
        nt = nc;
        for (char *p = strtok(bar + 1, " \n"); p; p = strtok(NULL, " \n")) if (nt < MAXCTX) tok[nt++] = atoi(p);
        if (nc < 1 || nt <= nc || nt > W.cap) { printf("nan 0\n"); continue; }
        forward(tok, nt, 0);
        double sum = 0;
        for (int t0 = nc - 1; t0 < nt - 1; t0 += LM_CHUNK) {
            int n = nt - 1 - t0 < LM_CHUNK ? nt - 1 - t0 : LM_CHUNK;
            lm_head(logits, W.h + (size_t)t0 * D, n);
            for (int i = 0; i < n; i++) {
                int am;
                log_softmax(logits + (size_t)i * V, lp, &am);
                sum += lp[tok[t0 + i + 1]];
            }
        }
        printf("%.6f %d\n", sum, nt - nc);
        fflush(stdout);
    }
    fclose(f);
}

/* ---------- output ---------- */

static void print_json(const metrics_t *m, int T, int threads) {
    printf("{\"config\":{");
    for (int f = 0; f < F_COUNT; f++)
        printf("%s\"%s\":\"%s\"", f ? "," : "", Q3_FACTOR_NAMES[f], Q3_LEVELS[f][Q3.lv[f]]);
    printf("},\"mul_sites\":\"");
    for (int k = 0, first = 1; k < NSITE; k++)
        if (g_site[k]) { printf("%s%s", first ? "" : ",", SITE_NAMES[k]); first = 0; }
    printf("\",\"tokens\":%d,\"threads\":%d,", T, threads);
    printf("\"kl_mean\":%.6e,\"kl_p99\":%.6e,\"kl_max\":%.6e,\"top1_agree\":%.6f,"
           "\"ppl\":%.6f,\"ppl_ref\":%.6f,\"ppl_ratio\":%.8f,\"lp_maxabs\":%.6e,",
           m->kl_mean, m->kl_p99, m->kl_max, m->top1_agree, m->ppl, m->ppl_ref,
           m->ppl / m->ppl_ref, m->lp_maxabs);
    if (m->gen_ran) printf("\"gen_first_div\":%.3f,\"gen_exact\":%.0f,", m->gen_first_div, m->gen_exact);
    if (Q3.lv[F_LMCULL] != LMC_OFF)
        printf("\"kl_is_reverse_truncated\":1,\"captured\":%.6f,\"target_miss\":%.6f,", m->captured, m->target_miss);
    for (int c = 0; c < NTC; c++) printf("\"ns_%s\":%.1f,", TC_NAMES[c], m->ns_prefill[c]);
    printf("\"ns_total\":%.1f,", m->ns_prefill_total);
    if (m->gen_ran) {
        for (int c = 0; c < NTC; c++) printf("\"ns_dec_%s\":%.1f,", TC_NAMES[c], m->ns_decode[c]);
        printf("\"ns_dec_total\":%.1f,", m->ns_decode_total);
    }
    printf("\"weight_bits\":%.4f,", g_wcount ? g_wbits / g_wcount : 0);
    {
        uint64_t a[8] = {0};
        for (int t = 0; t < MAXTHR; t++) for (int k = 0; k < 8; k++) a[k] += g_att[t][k];
        if (a[0]) printf("\"att_keys\":%llu,\"att_drop_frac\":%.6f,\"att_bound_skip_frac\":%.6f,",
                         (unsigned long long)a[0], (double)a[1] / a[0], (double)a[2] / a[0]);
    }
    if (g_ffc_all > 0) printf("\"ffc_drop_frac\":%.6f,", g_ffc_drop / g_ffc_all);
    printf("\"wall_s\":%.2f}\n", m->wall_s);
}

static int print_metric(const metrics_t *m, const char *name) {
    struct { const char *n; double v; } tab[] = {
        {"kl_mean", m->kl_mean}, {"kl_p99", m->kl_p99}, {"kl_max", m->kl_max},
        {"top1_agree", m->top1_agree}, {"ppl", m->ppl}, {"ppl_ratio", m->ppl / m->ppl_ref},
        {"lp_maxabs", m->lp_maxabs}, {"gen_first_div", m->gen_first_div}, {"gen_exact", m->gen_exact},
        {"ns_total", m->ns_prefill_total}, {"ns_dec_total", m->ns_decode_total},
        {"log10_kl", log10(m->kl_mean > 1e-10 ? m->kl_mean : 1e-10)},   /* floor below the 2e-9 thread-order noise */
    };
    for (size_t i = 0; i < sizeof tab / sizeof *tab; i++)
        if (!strcmp(tab[i].n, name)) { printf("%.9g\n", tab[i].v); return 0; }
    for (int c = 0; c < NTC; c++) {
        char n[64];
        snprintf(n, sizeof n, "ns_%s", TC_NAMES[c]);
        if (!strcmp(n, name)) { printf("%.9g\n", m->ns_prefill[c]); return 0; }
        snprintf(n, sizeof n, "ns_dec_%s", TC_NAMES[c]);
        if (!strcmp(n, name)) { printf("%.9g\n", m->ns_decode[c]); return 0; }
    }
    fprintf(stderr, "error: unknown metric %s\n", name);
    return 2;
}

static void usage(void) {
    fprintf(stderr,
        "usage: q3lm [options]\n"
        "  --model DIR        model directory (default ../model/gemma-3-270M-it)\n"
        "  --eval FILE        eval token ids (default data/eval.ids)\n"
        "  --prompts FILE     chat prompt ids, one line each (default data/prompts.ids)\n"
        "  --ref PREFIX       reference file prefix (default data/ref)\n"
        "  --make-ref         write the reference (all factors must be exact/scalar)\n"
        "  --gen              also run greedy generation and compare\n"
        "  --gen-out FILE     write generated ids\n"
        "  --threads N        threads (default 1; timing is valid for 1 only)\n"
        "  --max-tokens N     use only the first N eval tokens\n"
        "  --metric NAME      print one metric (for robust)\n"
        "  --all              print all metrics as JSON (default)\n"
        "  --dump-logits FILE STRIDE   write raw logits of every STRIDE-th position\n"
        "  --capture DIR      write sampled op inputs for q3bench replay\n"
        "Factors (env Q3_/ROBUST_/MORRIS_/SOBOL_/TAGUCHI_/OFAT_/GRID_<name>):\n");
    for (int f = 0; f < F_COUNT; f++) {
        fprintf(stderr, "  %-6s", Q3_FACTOR_NAMES[f]);
        for (int i = 0; Q3_LEVELS[f][i]; i++) fprintf(stderr, " %s", Q3_LEVELS[f][i]);
        fprintf(stderr, "\n");
    }
}

int main(int argc, char **argv) {
    /* OpenMP workers that spin after a parallel region compete with the
     * OpenBLAS threads. libgomp reads the policy at load time, so set it and
     * run the program again. */
    if (!getenv("OMP_WAIT_POLICY")) {
        setenv("OMP_WAIT_POLICY", "PASSIVE", 1);
        execv("/proc/self/exe", argv);
    }
    const char *model = "../model/gemma-3-270M-it", *eval = "data/eval.ids",
               *prompts = "data/prompts.ids", *refp = "data/ref", *metric = NULL,
               *dump = NULL, *capdir = NULL, *gen_out = NULL, *score = NULL;
    int make_ref = 0, gen = 0, threads = 1, maxtok = 0, dump_stride = 1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define NEXT (i + 1 < argc ? argv[++i] : (usage(), exit(2), ""))
        if (!strcmp(a, "--model")) model = NEXT;
        else if (!strcmp(a, "--eval")) eval = NEXT;
        else if (!strcmp(a, "--prompts")) prompts = NEXT;
        else if (!strcmp(a, "--ref")) refp = NEXT;
        else if (!strcmp(a, "--make-ref")) make_ref = 1;
        else if (!strcmp(a, "--gen")) gen = 1;
        else if (!strcmp(a, "--gen-out")) gen_out = NEXT;
        else if (!strcmp(a, "--threads")) threads = atoi(NEXT);
        else if (!strcmp(a, "--max-tokens")) maxtok = atoi(NEXT);
        else if (!strcmp(a, "--metric")) metric = NEXT;
        else if (!strcmp(a, "--all")) metric = NULL;
        else if (!strcmp(a, "--dump-logits")) { dump = NEXT; dump_stride = atoi(NEXT); }
        else if (!strcmp(a, "--capture")) capdir = NEXT;
        else if (!strcmp(a, "--score")) score = NEXT;
        else { usage(); return 2; }
#undef NEXT
    }
    q3_cfg_from_env();
    sites_from_env();
    if (make_ref)
        for (int f = 0; f < F_COUNT; f++)   /* level 0 of every factor, aq included */
            if (Q3.lv[f] != 0) { fprintf(stderr, "error: --make-ref needs all factors at level 0\n"); return 2; }
    if (threads < 1 || threads > MAXTHR) threads = 1;
    g_threads = threads;
    omp_set_num_threads(threads);
    openblas_set_num_threads(threads);
    tsc_calibrate();

    static int tok[MAXCTX];
    FILE *ef = fopen(eval, "r");
    if (!ef) { perror(eval); return 1; }
    int T = read_ids_line(ef, tok, MAXCTX);
    fclose(ef);
    if (maxtok > 0 && maxtok < T) T = maxtok;
    if (T < 2) { fprintf(stderr, "error: eval text too short\n"); return 1; }

    if (capdir) {
        g_capture_serial = 1;
        mkdir(capdir, 0755);
        for (int k = 0; k < NCAP; k++) {
            char p[1024];
            snprintf(p, sizeof p, "%s/%s.f32", capdir, CAP_NAMES[k]);
            g_cap[k] = fopen(p, "wb");
        }
    }

    double t0 = now_s();
    load_model(model);
    fprintf(stderr, "loaded model in %.1f s; tsc %.3f GHz; %d eval tokens\n", now_s() - t0, g_tsc_ghz, T);
    work_alloc(T > 512 ? T : 512);
    if (Q3.lv[F_LMCULL] != LMC_OFF) {
        char cp[1024];
        const char *slash = strrchr(refp, '/');
        snprintf(cp, sizeof cp, "%.*svocab_c1024.bin", slash ? (int)(slash - refp + 1) : 0, refp);
        const char *ev = getenv("Q3_VOCAB_CLUSTERS");
        load_clusters(ev ? ev : cp);
    }

    if (score) {
        work_alloc(1024);
        run_score(score);
        return 0;
    }
    metrics_t mt = {0};
    char path[1024], gpath[1024];
    snprintf(path, sizeof path, "%s.lp32", refp);
    snprintf(gpath, sizeof gpath, "%s_gen.ids", refp);
    t0 = now_s();
    eval_text(tok, T, path, make_ref, dump, dump_stride > 0 ? dump_stride : 1, &mt);
    if (capdir)
        for (int k = 0; k < NCAP; k++) fclose(g_cap[k]), g_cap[k] = NULL;
    if (gen || make_ref) run_gen(prompts, gpath, make_ref, gen_out, &mt);
    mt.wall_s = now_s() - t0;
    if (metric) return print_metric(&mt, metric);
    act_write();
    print_json(&mt, T, threads);
    return 0;
}
