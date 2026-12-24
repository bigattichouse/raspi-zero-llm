/* q3gpu.cu - GPU test of the q3math levels (HIP and CUDA from one source).
 *
 * For each function and level the program measures:
 *   - error against a double-precision host reference (one evaluation for each element),
 *   - compute-bound throughput: each thread evaluates the function 32 times on
 *     nearby inputs, so the time is arithmetic, not memory,
 *   - memory-bound throughput: one read, one evaluation, one write.
 * Then three fused kernels: RMSNorm rows, softmax rows (exp + rcp), GELU.
 *
 * Build: hipcc -O3 --offload-arch=gfx906 -o q3gpu gpu/q3gpu.cu
 *        nvcc  -O3 -arch=sm_86 -o q3gpu gpu/q3gpu.cu
 * usage: q3gpu [--csv FILE] [--small]
 */
#include "compat.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "../src/q3coef.h"

enum { F_RSQRT, F_RCP, F_EXP, F_GELU, F_SIN, NF };
static const char *FNAME[NF] = {"rsqrt", "rcp", "exp", "gelu", "sincos"};
static const char *LNAME[NF][7] = {
    {"exact", "native", "quake0", "quake1", "quake2", "native+nr1", NULL},
    {"exact", "native", "seed0", "seed1", "seed2", NULL},
    {"exact", "native", "schraudolph", "poly3", "poly5", NULL},
    {"exact", "native_sigexp", "pade3", "pade7", "sigexp_poly3", "f16tab", NULL},
    {"exact", "native", "poly_hi", "poly_lo", NULL},
};

struct Coef { float p3[4], p5[6]; };

/* ---------- device levels (same formulas as src/q3math.h) ---------- */

__device__ __forceinline__ float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

__device__ __forceinline__ float d_rsqrt(int L, float x) {
    float y;
    switch (L) {
    case 0: return 1.0f / sqrtf(x);
    case 1: return native_rsqrt(x);
    case 5: y = native_rsqrt(x); return y * (1.5f - 0.5f * x * y * y);
    default:
        y = __uint_as_float(0x5f3759dfu - (__float_as_uint(x) >> 1));
        for (int i = 0; i < L - 2; i++) y = y * (1.5f - 0.5f * x * y * y);
        return y;
    }
}

__device__ __forceinline__ float d_rcp(int L, float x) {
    if (L == 0) return 1.0f / x;
    if (L == 1) return native_rcp(x);
    float y = __uint_as_float(0x7ef311c3u - __float_as_uint(x));
    for (int i = 0; i < L - 2; i++) y = y * (2.0f - x * y);
    return y;
}

__device__ __forceinline__ float d_exp(int L, float x, const Coef &c) {
    if (L == 0) return expf(x);
    if (L == 1) return native_exp(x);
    x = clampf(x, -87.0f, 88.0f);
    if (L == 2) return __uint_as_float((uint32_t)__float2int_rn(fmaf(x, 12102203.0f, 1064866805.0f)));
    float t = x * 1.44269504f, n = floorf(t), f = t - n, p;
    if (L == 3) p = fmaf(fmaf(fmaf(c.p3[3], f, c.p3[2]), f, c.p3[1]), f, c.p3[0]);
    else p = fmaf(fmaf(fmaf(fmaf(fmaf(c.p5[5], f, c.p5[4]), f, c.p5[3]), f, c.p5[2]), f, c.p5[1]), f, c.p5[0]);
    return p * __uint_as_float((uint32_t)((int)n + 127) << 23);
}

__device__ __forceinline__ float d_gelu(int L, float x, const Coef &c, const float *tab) {
    float u = x * (0.7978845608f + 0.0356774081f * x * x), t, u2;
    switch (L) {
    case 0: return 0.5f * x * (1.0f + tanhf(u));
    case 1: return x * native_rcp(1.0f + native_exp(-2.0f * u));
    case 2: u = clampf(u, -3.0f, 3.0f); u2 = u * u;
        t = u * (27.0f + u2) / (27.0f + 9.0f * u2); return 0.5f * x * (1.0f + t);
    case 3: u = clampf(u, -4.97f, 4.97f); u2 = u * u;
        t = u * (135135.0f + u2 * (17325.0f + u2 * (378.0f + u2))) /
            (135135.0f + u2 * (62370.0f + u2 * (3150.0f + 28.0f * u2)));
        return 0.5f * x * (1.0f + clampf(t, -1.0f, 1.0f));
    case 4: return x / (1.0f + d_exp(3, -2.0f * u, c));
    default:
        if (x <= -10.0f) return 0.0f;
        if (x >= 10.0f) return x;
        return tab[__half_as_ushort(__float2half_rn(x))];
    }
}

/* Returns sin(x) + cos(x), so both outputs are used. */
__device__ __forceinline__ float d_sincos(int L, float x, float *s_out, float *c_out) {
    float s, c;
    if (L == 0) { s = sinf(x); c = cosf(x); }
    else if (L == 1) { s = native_sin(x); c = native_cos(x); }
    else {
        float q = rintf(x * 0.636619772f);
        float r = fmaf(-q, 1.5703125f, x);
        r = fmaf(-q, 4.837512969970703125e-4f, r);
        r = fmaf(-q, 7.54978995489188216e-8f, r);
        float r2 = r * r, sp, cp;
        if (L == 2) {
            sp = r * fmaf(r2, fmaf(r2, fmaf(r2, -1.0f / 5040.0f, 1.0f / 120.0f), -1.0f / 6.0f), 1.0f);
            cp = fmaf(r2, fmaf(r2, fmaf(r2, fmaf(r2, 1.0f / 40320.0f, -1.0f / 720.0f), 1.0f / 24.0f), -0.5f), 1.0f);
        } else {
            sp = r * fmaf(r2, -1.0f / 6.0f, 1.0f);
            cp = fmaf(r2, fmaf(r2, 1.0f / 24.0f, -0.5f), 1.0f);
        }
        int qi = (int)q & 3;
        s = (qi & 1) ? cp : sp;
        c = (qi & 1) ? sp : cp;
        if (qi == 1 || qi == 2) c = -c;
        if (qi >= 2) s = -s;
    }
    if (s_out) { *s_out = s; *c_out = c; }
    return s + c;
}

__device__ __forceinline__ float d_eval(int F, int L, float x, const Coef &c, const float *tab) {
    switch (F) {
    case F_RSQRT: return d_rsqrt(L, x);
    case F_RCP: return d_rcp(L, x);
    case F_EXP: return d_exp(L, x, c);
    case F_GELU: return d_gelu(L, x, c, tab);
    default: return d_sincos(L, x, NULL, NULL);
    }
}

/* Input k of the compute-bound loop: stays in the domain of each function. */
__device__ __forceinline__ float d_perturb(int F, float x, int k) {
    switch (F) {
    case F_RSQRT: case F_RCP: return x * (1.0f + 0.03125f * k);
    case F_EXP: return x - 0.25f * k;
    case F_GELU: return x + 0.01f * k;
    default: return x + 0.37f * k;
    }
}

/* F and L are template arguments, so each kernel has one level only (no switch at run time). */
template <int F, int L>
__global__ void k_apply(const float *in, float *out, float *out2, int n, Coef c, const float *tab) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (F == F_SIN) d_sincos(L, in[i], out + i, out2 + i);
    else out[i] = d_eval(F, L, in[i], c, tab);
}

#define KREP 32
template <int F, int L>
__global__ void k_compute(const float *in, float *out, int n, Coef c, const float *tab) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = in[i], acc = 0.0f;
#pragma unroll 8
    for (int k = 0; k < KREP; k++) acc += d_eval(F, L, d_perturb(F, x, k), c, tab);
    out[i] = acc;
}

/* ---------- fused kernels ---------- */

/* One block for each row. */
template <int LR>
__global__ void k_rmsnorm(const float *x, const float *w, float *y, int d) {
    __shared__ float red[256];
    const float *row = x + (size_t)blockIdx.x * d;
    float s = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) s += row[i] * row[i];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
        __syncthreads();
    }
    float r = d_rsqrt(LR, red[0] / d + 1e-6f);
    for (int i = threadIdx.x; i < d; i += blockDim.x) y[(size_t)blockIdx.x * d + i] = row[i] * r * (1.0f + w[i]);
}

template <int LE, int LR>
__global__ void k_softmax(const float *x, float *y, int n, Coef c) {
    __shared__ float red[256];
    const float *row = x + (size_t)blockIdx.x * n;
    float *out = y + (size_t)blockIdx.x * n;
    float m = -3.0e38f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, row[i]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float e = d_exp(LE, row[i] - m, c); out[i] = e; s += e; }
    red[threadIdx.x] = s;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
        __syncthreads();
    }
    float inv = d_rcp(LR, red[0]);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] *= inv;
}

template <int LG>
__global__ void k_gelu(float *x, int n, Coef c, const float *tab) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = d_gelu(LG, x[i], c, tab);
}

/* ---------- host ---------- */

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static double urand() {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return ((rng * 2685821657736338717ull) >> 11) * (1.0 / 9007199254740992.0);
}
static double nrand() { return sqrt(-2 * log(urand() + 1e-300)) * cos(2 * M_PI * urand()); }

static double ref(int F, double x, double *second) {
    switch (F) {
    case F_RSQRT: return 1.0 / sqrt(x);
    case F_RCP: return 1.0 / x;
    case F_EXP: return exp(x);
    case F_GELU: return 0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
    default: *second = cos(x); return sin(x);
    }
}

static void make_input(int F, std::vector<float> &v) {
    for (auto &x : v) {
        switch (F) {
        case F_RSQRT: x = (float)exp(log(1e-4) + (log(1e4) - log(1e-4)) * urand()); break;
        case F_RCP: x = (float)exp(log(2048.0) * urand()); break;
        case F_EXP: x = (float)(-30.0 * urand()); break;
        case F_GELU: x = (float)(2.0 * nrand()); break;
        default: x = (float)(1792.0 * urand()); break;
        }
    }
}

struct Ctx { float *din, *dout, *dout2, *dtab; int n; Coef c; FILE *csv; cudaEvent_t e0, e1; };

static float time_ms(Ctx &x, void (*launch)(Ctx &), int reps) {
    launch(x);   /* warm-up */
    CK(cudaDeviceSynchronize());
    float best = 1e30f;
    for (int r = 0; r < reps; r++) {
        CK(cudaEventRecord(x.e0));
        launch(x);
        CK(cudaEventRecord(x.e1));
        CK(cudaEventSynchronize(x.e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, x.e0, x.e1));
        if (ms < best) best = ms;
    }
    return best;
}

template <int F, int L> static void launch_apply(Ctx &x) {
    k_apply<F, L><<<(x.n + 255) / 256, 256>>>(x.din, x.dout, x.dout2, x.n, x.c, x.dtab);
}
template <int F, int L> static void launch_compute(Ctx &x) {
    k_compute<F, L><<<(x.n + 255) / 256, 256>>>(x.din, x.dout, x.n, x.c, x.dtab);
}

template <int F, int L>
static void bench_level(Ctx &x, const std::vector<float> &in) {
    if (!LNAME[F][L]) return;
    int n = x.n;
    launch_apply<F, L>(x);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> out(n), out2(n);
    CK(cudaMemcpy(out.data(), x.dout, n * 4, cudaMemcpyDeviceToHost));
    if (F == F_SIN) CK(cudaMemcpy(out2.data(), x.dout2, n * 4, cudaMemcpyDeviceToHost));
    double max_abs = 0, max_rel = 0, sq = 0;
    for (int i = 0; i < n; i++) {
        double r2 = 0, r = ref(F, in[i], &r2);
        double a = fabs(out[i] - r);
        if (F == F_SIN) a = fmax(a, fabs(out2[i] - r2));
        max_abs = fmax(max_abs, a);
        if (F != F_SIN && fabs(r) > 1e-6) max_rel = fmax(max_rel, a / fabs(r));
        sq += a * a;
    }
    float ms_c = time_ms(x, launch_compute<F, L>, 10);
    float ms_m = time_ms(x, launch_apply<F, L>, 10);
    double ps_eval = ms_c * 1e9 / ((double)n * KREP);           /* picoseconds for each evaluation */
    double gbs = (double)n * 4 * (F == F_SIN ? 3 : 2) / (ms_m * 1e6);
    printf("%-7s %-14s %10.3e %10.3e %10.3e %10.2f %9.1f\n", FNAME[F], LNAME[F][L], max_abs, max_rel,
           sqrt(sq / n), ps_eval, gbs);
    if (x.csv)
        fprintf(x.csv, "%s,%s,%s,%.6e,%.6e,%.6e,%.4f,%.2f\n", Q3_PLATFORM, FNAME[F], LNAME[F][L], max_abs,
                max_rel, sqrt(sq / n), ps_eval, gbs);
}

template <int F>
static void bench_fn(Ctx &x) {
    std::vector<float> in(x.n);
    make_input(F, in);
    CK(cudaMemcpy(x.din, in.data(), x.n * 4, cudaMemcpyHostToDevice));
    bench_level<F, 0>(x, in); bench_level<F, 1>(x, in); bench_level<F, 2>(x, in);
    bench_level<F, 3>(x, in); bench_level<F, 4>(x, in); bench_level<F, 5>(x, in);
}

/* ---------- fused kernel runs ---------- */
static float *g_x, *g_w, *g_y;
static int g_rows, g_d;
static Coef g_c;
static float *g_tab;

template <int LR> static void l_rms(Ctx &) { k_rmsnorm<LR><<<g_rows, 256>>>(g_x, g_w, g_y, g_d); }
template <int LE, int LR> static void l_smx(Ctx &) { k_softmax<LE, LR><<<g_rows, 256>>>(g_x, g_y, g_d, g_c); }
template <int LG> static void l_gelu(Ctx &) { k_gelu<LG><<<(g_rows * g_d + 255) / 256, 256>>>(g_y, g_rows * g_d, g_c, g_tab); }

static void fused_row(Ctx &x, const char *kern, const char *lv, int rows, int d, float ms, double bytes) {
    printf("%-9s %-24s rows %5d x %5d  %8.4f ms  %7.1f GB/s\n", kern, lv, rows, d, ms, bytes / (ms * 1e6));
    if (x.csv) fprintf(x.csv, "%s,fused_%s,%s,%d,%d,%.5f,%.2f,\n", Q3_PLATFORM, kern, lv, rows, d, ms, bytes / (ms * 1e6));
}

int main(int argc, char **argv) {
    const char *csvp = NULL;
    int n = 1 << 22;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--csv") && i + 1 < argc) csvp = argv[++i];
        else if (!strcmp(argv[i], "--small")) n = 1 << 20;
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    size_t vfree, vtotal;
    CK(cudaMemGetInfo(&vfree, &vtotal));
    printf("device: %s (%s), %.2f GB free of %.2f GB\n", prop.name, Q3_PLATFORM, vfree / 1e9, vtotal / 1e9);
    /* The GPU may be shared: stop before allocating if less than 1 GB is free.
     * This program needs about 150 MB. */
    if (vfree < (size_t)1 << 30) { fprintf(stderr, "error: less than 1 GB free; not running\n"); return 3; }

    Ctx x;
    x.n = n;
    memcpy(x.c.p3, EXP2_P3, sizeof x.c.p3);
    memcpy(x.c.p5, EXP2_P5, sizeof x.c.p5);
    x.csv = csvp ? fopen(csvp, "w") : NULL;
    if (x.csv) fprintf(x.csv, "platform,function,level,max_abs,max_rel,rms,ps_per_eval,gbs\n");
    CK(cudaMalloc(&x.din, n * 4)); CK(cudaMalloc(&x.dout, n * 4)); CK(cudaMalloc(&x.dout2, n * 4));
    CK(cudaMalloc(&x.dtab, 65536 * 4));
    std::vector<float> tab(65536);
    for (int i = 0; i < 65536; i++) {
        uint16_t h = (uint16_t)i;
        float f = __half2float(*(__half *)&h);
        tab[i] = 0.5f * f * (1.0f + tanhf(0.7978845608f * (f + 0.044715f * f * f * f)));
    }
    CK(cudaMemcpy(x.dtab, tab.data(), 65536 * 4, cudaMemcpyHostToDevice));
    CK(cudaEventCreate(&x.e0)); CK(cudaEventCreate(&x.e1));

    printf("\n%-7s %-14s %10s %10s %10s %10s %9s\n", "func", "level", "max_abs", "max_rel", "rms", "ps/eval", "GB/s");
    bench_fn<F_RSQRT>(x); bench_fn<F_RCP>(x); bench_fn<F_EXP>(x); bench_fn<F_GELU>(x); bench_fn<F_SIN>(x);

    /* Fused kernels at model shapes: gemma-270m prefill (1792 tokens). */
    g_c = x.c; g_tab = x.dtab;
    size_t big = (size_t)1792 * 4 * (1792 / 2);   /* largest shape: softmax rows */
    CK(cudaMalloc(&g_x, big * 4)); CK(cudaMalloc(&g_y, big * 4)); CK(cudaMalloc(&g_w, 4096 * 4));
    std::vector<float> hx(big);
    for (auto &v : hx) v = (float)(2.0 * nrand());
    CK(cudaMemcpy(g_x, hx.data(), big * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g_y, hx.data(), big * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(g_w, hx.data(), 4096 * 4, cudaMemcpyHostToDevice));
    printf("\nfused kernels (best of 20)\n");
    g_rows = 1792; g_d = 640;
    double b = (double)g_rows * g_d * 8;
    fused_row(x, "rmsnorm", "exact", g_rows, g_d, time_ms(x, l_rms<0>, 20), b);
    fused_row(x, "rmsnorm", "native", g_rows, g_d, time_ms(x, l_rms<1>, 20), b);
    fused_row(x, "rmsnorm", "quake1", g_rows, g_d, time_ms(x, l_rms<3>, 20), b);
    fused_row(x, "rmsnorm", "quake2", g_rows, g_d, time_ms(x, l_rms<4>, 20), b);
    g_rows = 1792 * 4; g_d = 1792 / 2;   /* attention rows: 4 heads, mean key count */
    b = (double)g_rows * g_d * 12;
    fused_row(x, "softmax", "exact/exact", g_rows, g_d, time_ms(x, l_smx<0, 0>, 20), b);
    fused_row(x, "softmax", "native/native", g_rows, g_d, time_ms(x, l_smx<1, 1>, 20), b);
    fused_row(x, "softmax", "poly3/seed2", g_rows, g_d, time_ms(x, l_smx<3, 4>, 20), b);
    fused_row(x, "softmax", "poly5/seed2", g_rows, g_d, time_ms(x, l_smx<4, 4>, 20), b);
    fused_row(x, "softmax", "schraudolph/seed1", g_rows, g_d, time_ms(x, l_smx<2, 3>, 20), b);
    g_rows = 1792; g_d = 2048;
    b = (double)g_rows * g_d * 8;
    fused_row(x, "gelu", "exact", g_rows, g_d, time_ms(x, l_gelu<0>, 20), b);
    fused_row(x, "gelu", "native_sigexp", g_rows, g_d, time_ms(x, l_gelu<1>, 20), b);
    fused_row(x, "gelu", "pade7", g_rows, g_d, time_ms(x, l_gelu<3>, 20), b);
    fused_row(x, "gelu", "f16tab", g_rows, g_d, time_ms(x, l_gelu<5>, 20), b);
    if (x.csv) fclose(x.csv);
    return 0;
}
