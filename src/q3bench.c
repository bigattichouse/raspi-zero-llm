/* q3bench.c - Microbenchmark and error table for each factor level.
 *
 * For each factor, level, SIMD path and input distribution, the program
 * measures the error against a double-precision reference and the time for
 * each element. Replay distributions come from "q3lm --capture DIR".
 *
 * usage: q3bench [--replay DIR] [--csv FILE] [--check] [--n N]
 *   --check  R6: the AVX2 and scalar results of a level must agree within
 *            the larger of their two errors (plus 4 ulp). Exit code 1 if not.
 */
#define _GNU_SOURCE
#include "q3math.h"
#include <float.h>
#include <time.h>
#include <x86intrin.h>

typedef struct { const char *name; float *x; int n; } dist_t;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* xorshift64* + Box-Muller: deterministic inputs. */
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static double urand(void) {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return ((rng * 2685821657736338717ull) >> 11) * (1.0 / 9007199254740992.0);
}
static double nrand(void) {
    double u = urand() + 1e-300, v = urand();
    return sqrt(-2 * log(u)) * cos(2 * M_PI * v);
}

static float *falloc(size_t n) { return aligned_alloc(64, ((n * 4 + 63) / 64) * 64); }

static dist_t d_uniform(const char *name, int n, double lo, double hi) {
    dist_t d = {name, falloc(n), n};
    for (int i = 0; i < n; i++) d.x[i] = (float)(lo + (hi - lo) * urand());
    return d;
}
static dist_t d_logu(const char *name, int n, double lo, double hi) {
    dist_t d = {name, falloc(n), n};
    for (int i = 0; i < n; i++) d.x[i] = (float)exp(log(lo) + (log(hi) - log(lo)) * urand());
    return d;
}
static dist_t d_normal(const char *name, int n, double sd) {
    dist_t d = {name, falloc(n), n};
    for (int i = 0; i < n; i++) d.x[i] = (float)(sd * nrand());
    return d;
}
static int d_replay(dist_t *d, const char *dir, const char *op, int max) {
    char p[1024];
    snprintf(p, sizeof p, "%s/%s.f32", dir, op);
    FILE *f = fopen(p, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long n = ftell(f) / 4;
    fseek(f, 0, SEEK_SET);
    if (n > max) n = max;
    d->name = "replay";
    d->x = falloc(n);
    d->n = (int)fread(d->x, 4, n, f);
    fclose(f);
    return d->n > 0;
}

/* ---------- references (double) ---------- */
static double ref_gelu(double x) {
    return 0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

/* ---------- error statistics ---------- */
static int32_t ordered(float f) {
    int32_t i;
    memcpy(&i, &f, 4);
    return i < 0 ? (int32_t)0x80000000 - i : i;
}

typedef struct { double max_abs, max_rel, rms, p99, max_ulp; } err_t;

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double *g_absbuf;

static void err_add(err_t *e, double *ab, int i, float y, double r) {
    double a = fabs((double)y - r);
    ab[i] = a;
    if (a > e->max_abs) e->max_abs = a;
    if (fabs(r) > 1e-6 && a / fabs(r) > e->max_rel) e->max_rel = a / fabs(r);
    e->rms += a * a;
    if (isfinite(y)) {
        double u = fabs((double)ordered(y) - (double)ordered((float)r));
        if (u > e->max_ulp) e->max_ulp = u;
    } else e->max_ulp = INFINITY;
}

static void err_finish(err_t *e, double *ab, int n) {
    e->rms = sqrt(e->rms / n);
    qsort(ab, n, sizeof(double), cmp_d);
    e->p99 = ab[(int)(0.99 * (n - 1))];
}

/* ---------- one measurement ---------- */
enum { REPS = 7 };
static FILE *g_csv;
static int g_check, g_fail;

typedef struct { int f, lv, simd, exp_lv; } cand_t;

/* Run candidate on in[] into out[] (and out2[] for trig cos). */
static void run_cand(cand_t c, const float *in, float *out, float *out2, int n) {
    switch (c.f) {
    case F_RSQRT:
        switch (c.lv) {   /* one loop for each level, so the switch is not in the loop */
#define RL(L) case L: for (int i = 0; i < n; i++) out[i] = rsqrt_lv(L, in[i]); break;
        RL(RSQ_EXACT) RL(RSQ_QUAKE0) RL(RSQ_QUAKE1) RL(RSQ_QUAKE2) RL(RSQ_HW0) RL(RSQ_HW1) RL(RSQ_TAB1)
#undef RL
        }
        break;
    case F_RCP:
        switch (c.lv) {
#define RL(L) case L: for (int i = 0; i < n; i++) out[i] = rcp_lv(L, in[i]); break;
        RL(RCP_EXACT) RL(RCP_SEED0) RL(RCP_SEED1) RL(RCP_SEED2) RL(RCP_HW0) RL(RCP_HW1) RL(RCP_TAB1)
#undef RL
        }
        break;
    case F_EXP:
        memcpy(out, in, (size_t)n * 4);
        exp_lv(c.lv, c.simd, out, n);
        break;
    case F_GELU:
        memcpy(out, in, (size_t)n * 4);
        gelu_lv(c.lv, c.exp_lv, c.simd, out, n);
        break;
    case F_TRIG:
        sincos_lv(c.lv, c.simd, in, out, out2, n);
        break;
    }
}

static double reference(int f, double x, int second) {
    switch (f) {
    case F_RSQRT: return 1.0 / sqrt(x);
    case F_RCP: return 1.0 / x;
    case F_EXP: return exp(x);
    case F_GELU: return ref_gelu(x);
    default: return second ? cos(x) : sin(x);
    }
}

static err_t measure(cand_t c, const dist_t *d, float *out, float *out2, double *ns) {
    double best = 1e30;
    for (int r = 0; r < REPS; r++) {
        double t0 = now_s();
        run_cand(c, d->x, out, out2, d->n);
        double t = now_s() - t0;
        if (t < best) best = t;
    }
    *ns = best * 1e9 / d->n;
    err_t e = {0};
    for (int i = 0; i < d->n; i++) err_add(&e, g_absbuf, i, out[i], reference(c.f, d->x[i], 0));
    if (c.f == F_TRIG) {   /* trig: error over sin and cos together */
        err_t e2 = {0};
        double *ab2 = malloc(sizeof(double) * d->n);
        for (int i = 0; i < d->n; i++) err_add(&e2, ab2, i, out2[i], reference(c.f, d->x[i], 1));
        e.max_abs = fmax(e.max_abs, e2.max_abs);
        e.max_rel = fmax(e.max_rel, e2.max_rel);
        e.max_ulp = fmax(e.max_ulp, e2.max_ulp);
        e.rms += e2.rms;
        err_finish(&e2, ab2, d->n);
        free(ab2);
        e.rms /= 2;   /* both sums of squares; err_finish divides by n */
        err_finish(&e, g_absbuf, d->n);
        e.p99 = fmax(e.p99, e2.p99);
    } else err_finish(&e, g_absbuf, d->n);
    return e;
}

static void label(cand_t c, char *buf, size_t sz) {
    if (c.f == F_GELU && c.lv == GELU_SIGEXP)
        snprintf(buf, sz, "sigexp+%s", Q3_LEVELS[F_EXP][c.exp_lv]);
    else snprintf(buf, sz, "%s", Q3_LEVELS[c.f][c.lv]);
}

static void bench_factor(int f, dist_t *ds, int nd) {
    int maxn = 0;
    for (int k = 0; k < nd; k++) if (ds[k].n > maxn) maxn = ds[k].n;
    float *out = falloc(maxn), *out2 = falloc(maxn), *sc = falloc(maxn), *sc2 = falloc(maxn);
    int vec = (f == F_EXP || f == F_GELU || f == F_TRIG);
    printf("\n== %s ==\n%-20s %-6s %-12s %10s %10s %10s %10s %10s %8s\n", Q3_FACTOR_NAMES[f],
           "level", "simd", "dist", "max_abs", "max_rel", "rms", "p99_abs", "max_ulp", "ns/elem");
    for (int lv = 0; Q3_LEVELS[f][lv]; lv++) {
        int nexp = (f == F_GELU && lv == GELU_SIGEXP) ? q3_level_count(F_EXP) : 1;
        for (int el = 0; el < nexp; el++)
            for (int k = 0; k < nd; k++) {
                err_t es = {0};
                for (int simd = 0; simd <= vec; simd++) {
                    cand_t c = {f, lv, simd, el};
                    double ns;
                    err_t e = measure(c, &ds[k], out, out2, &ns);
                    char lb[64];
                    label(c, lb, sizeof lb);
                    printf("%-20s %-6s %-12s %10.3e %10.3e %10.3e %10.3e %10.3g %8.3f\n", lb,
                           Q3_LEVELS[F_SIMD][simd], ds[k].name, e.max_abs, e.max_rel, e.rms, e.p99,
                           e.max_ulp, ns);
                    if (g_csv)
                        fprintf(g_csv, "%s,%s,%s,%s,%d,%.6e,%.6e,%.6e,%.6e,%.6g,%.4f\n", Q3_FACTOR_NAMES[f],
                                lb, Q3_LEVELS[F_SIMD][simd], ds[k].name, ds[k].n, e.max_abs,
                                e.max_rel, e.rms, e.p99, e.max_ulp, ns);
                    if (simd == 0) {
                        es = e;
                        memcpy(sc, out, (size_t)ds[k].n * 4);
                        memcpy(sc2, out2, (size_t)ds[k].n * 4);
                    } else if (g_check) {   /* R6 */
                        /* Per element: |avx2 - scalar| <= larger level error + 4 ulp of the value. */
                        double tol = fmax(es.max_abs, e.max_abs), dmax = 0;
                        int ok = 1;
                        for (int i = 0; i < ds[k].n; i++) {
                            double dd = fabs((double)out[i] - sc[i]), mag = fmax(fabs(out[i]), fabs(sc[i]));
                            if (f == F_TRIG) {
                                dd = fmax(dd, fabs((double)out2[i] - sc2[i]));
                                mag = fmax(mag, 1.0);
                            }
                            if (dd > dmax) dmax = dd;
                            if (dd > tol + 4 * FLT_EPSILON * mag) ok = 0;
                        }
                        if (!ok) g_fail = 1;
                        printf("    R6 %s: |avx2-scalar| max %.3e, tol %.3e + 4 ulp\n",
                               ok ? "ok  " : "FAIL", dmax, tol);
                    }
                }
            }
    }
    free(out); free(out2); free(sc); free(sc2);
}

int main(int argc, char **argv) {
    const char *replay = NULL, *csv = NULL;
    int n = 1 << 20;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--replay") && i + 1 < argc) replay = argv[++i];
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc) csv = argv[++i];
        else if (!strcmp(argv[i], "--check")) g_check = 1;
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) n = atoi(argv[++i]);
        else { fprintf(stderr, "usage: q3bench [--replay DIR] [--csv FILE] [--check] [--n N]\n"); return 2; }
    }
    if (csv) {
        g_csv = fopen(csv, "w");
        fprintf(g_csv, "factor,level,simd,dist,n,max_abs,max_rel,rms,p99_abs,max_ulp,ns_per_elem\n");
    }
    g_absbuf = malloc(sizeof(double) * (size_t)(n > (4 << 20) ? n : (4 << 20)));
    gelu_tab_init();
    q3_tables_init_all();

    dist_t d[4];
    int nd;
#define REPLAY(op) if (replay && d_replay(&d[nd], replay, op, 4 << 20)) nd++;
    nd = 0; d[nd++] = d_logu("logu[1e-4:1e4]", n, 1e-4, 1e4); REPLAY("rsqrt") bench_factor(F_RSQRT, d, nd);
    nd = 0; d[nd++] = d_logu("logu[1:2048]", n, 1, 2048); REPLAY("rcp") bench_factor(F_RCP, d, nd);
    nd = 0; d[nd++] = d_uniform("u[-30:0]", n, -30, 0); d[nd++] = d_uniform("u[-87:0]", n, -87, 0);
    REPLAY("exp") bench_factor(F_EXP, d, nd);
    nd = 0; d[nd++] = d_normal("N(0,1)", n, 1); d[nd++] = d_normal("N(0,4)", n, 4);
    REPLAY("gelu") bench_factor(F_GELU, d, nd);
    nd = 0; d[nd++] = d_uniform("u[0:1792]", n, 0, 1792); REPLAY("trig") bench_factor(F_TRIG, d, nd);
    if (g_csv) fclose(g_csv);
    if (g_check) printf("\nR6: %s\n", g_fail ? "FAIL" : "PASS");
    return g_check && g_fail;
}
