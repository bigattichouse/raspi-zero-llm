/* q3qpu.h: Q8_0 matrix-vector products on the VideoCore IV QPUs of a Pi 1 / Zero (E50).
 *
 * Included by q3pi.c when built with -DQ3_QPU. Each weight matrix is copied once into GPU memory
 * (allocated through the firmware mailbox), with the weights interleaved for the kernel (16 rows,
 * one per SIMD lane, stored as w + 128) and the block scales as fp32. The kernel (q3qpu_code.h,
 * from experiments/e50/qpu_fused.py) computes y[r] = sum over b of (scale * xd) * (float)dot32 in
 * q3pi's order, with IEEE fp32 multiply and add emulated by integer operations, so its output is
 * bit-identical to matvec_rows on the ARM. A row whose arithmetic met a denormal, infinity or NaN
 * is flagged and recomputed on the ARM; a matrix that does not fit stays on the ARM.
 *
 * Needs: root (/dev/mem, /dev/vcio), the vc4 KMS driver off and a large gpu_mem (config.txt).
 * Programs are started by writing the V3D registers, as Andrew Holme's GPU_FFT does; memory is
 * allocated with the mailbox calls of the Raspberry Pi firmware (as hello_fft's mailbox.c). */
#include <signal.h>
#include <sys/ioctl.h>
#undef CSTART   /* <sys/ioctl.h> defines it (the terminal's ^Q); q3pi.c has a variable of that name */
#include "q3qpu_code.h"

#define QPU_N 12
#define QPU_INFLIGHT 4
#define QPU_V3D_ARM 0x20c00000u   /* BCM2835 */
#define QPU_MEM_FLAGS 0xcu        /* direct, uncached alias (MEM_FLAG_L1_NONALLOCATING) */

typedef struct { uint32_t handle, bus, size; uint8_t *arm; } gbuf_t;
typedef struct {
    const uint8_t *p;             /* the matrix in the model file (the key) */
    int rows, cols, nth;
    gbuf_t g;                     /* weights | scales | out | uniforms | done rows */
    size_t off_f, off_out, off_unif, off_done;
    uint32_t run;
} qpu_mat_t;

static int qpu_mb = -1, qpu_memfd = -1;
static volatile uint32_t *qpu_v3d;
static gbuf_t qpu_code, qpu_x;
static qpu_mat_t qpu_mats[512];
static int qpu_nmats;
static size_t qpu_bytes;
static long qpu_calls, qpu_flagged;

static uint32_t qpu_mbox(uint32_t tag, int n, uint32_t a0, uint32_t a1, uint32_t a2) {
    uint32_t b[32] __attribute__((aligned(16))) = {0};
    b[0] = 9 * 4; b[1] = 0;                       /* request */
    b[2] = tag; b[3] = 12; b[4] = (uint32_t)n * 4;
    b[5] = a0; b[6] = a1; b[7] = a2;
    b[8] = 0;                                     /* end tag */
    if (ioctl(qpu_mb, _IOWR(100, 0, char *), b) < 0) return 0;
    return b[5];
}
#define MB_ENABLE_QPU 0x30012
#define MB_MEM_ALLOC 0x3000c
#define MB_MEM_LOCK 0x3000d
#define MB_MEM_UNLOCK 0x3000e
#define MB_MEM_FREE 0x3000f

static int gbuf_alloc(gbuf_t *g, size_t size) {
    size = (size + 4095) & ~(size_t)4095;
    g->handle = qpu_mbox(MB_MEM_ALLOC, 3, (uint32_t)size, 4096, QPU_MEM_FLAGS);
    if (!g->handle) return 0;
    g->bus = qpu_mbox(MB_MEM_LOCK, 1, g->handle, 0, 0);
    g->size = (uint32_t)size;
    g->arm = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, qpu_memfd, g->bus & 0x3fffffffu);
    if (g->arm == MAP_FAILED) {
        qpu_mbox(MB_MEM_UNLOCK, 1, g->handle, 0, 0);
        qpu_mbox(MB_MEM_FREE, 1, g->handle, 0, 0);
        g->handle = 0;
        return 0;
    }
    return 1;
}
static void gbuf_free(gbuf_t *g) {
    if (!g->handle) return;
    munmap(g->arm, g->size);
    qpu_mbox(MB_MEM_UNLOCK, 1, g->handle, 0, 0);
    qpu_mbox(MB_MEM_FREE, 1, g->handle, 0, 0);
    g->handle = 0;
}

/* GPU memory is not freed when the process ends: give it back on every exit path. */
static void qpu_shutdown(void) {
    for (int i = 0; i < qpu_nmats; i++) gbuf_free(&qpu_mats[i].g);
    qpu_nmats = 0;
    gbuf_free(&qpu_x);
    gbuf_free(&qpu_code);
    if (qpu_mb >= 0) { qpu_mbox(MB_ENABLE_QPU, 1, 0, 0, 0); close(qpu_mb); qpu_mb = -1; }
}
static void qpu_on_signal(int s) { qpu_shutdown(); signal(s, SIG_DFL); raise(s); }

static int qpu_init(int kmax) {
    qpu_mb = open("/dev/vcio", O_RDWR);
    qpu_memfd = open("/dev/mem", O_RDWR | O_SYNC);
    if (qpu_mb < 0 || qpu_memfd < 0) { perror("q3qpu: /dev/vcio or /dev/mem (run as root)"); return 0; }
    if (qpu_mbox(MB_ENABLE_QPU, 1, 1, 0, 0)) { fprintf(stderr, "q3qpu: enable_qpu failed\n"); return 0; }
    atexit(qpu_shutdown);
    signal(SIGINT, qpu_on_signal);
    signal(SIGTERM, qpu_on_signal);
    void *v = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, qpu_memfd, QPU_V3D_ARM);
    if (v == MAP_FAILED) { perror("q3qpu: V3D registers"); return 0; }
    qpu_v3d = v;
    if (qpu_v3d[0] != 0x02443356u) { fprintf(stderr, "q3qpu: no V3D (ident %08x): is vc4-kms-v3d on?\n", qpu_v3d[0]); return 0; }
    qpu_v3d[0xe00 / 4] = 0;               /* DBCFG */
    qpu_v3d[0xe2c / 4] = 0;               /* DBQITE: QPU interrupts off, the firmware must not see them */
    qpu_v3d[0xe30 / 4] = 0xffffffffu;     /* DBQITC */
    if (!gbuf_alloc(&qpu_code, sizeof Q3QPU_CODE) || !gbuf_alloc(&qpu_x, (size_t)(kmax / 32) * 34 * 4)) {
        fprintf(stderr, "q3qpu: no GPU memory for the kernel (gpu_mem in config.txt)\n");
        return 0;
    }
    memcpy(qpu_code.arm, Q3QPU_CODE, sizeof Q3QPU_CODE);
    return 1;
}

/* Copy one matrix to GPU memory. Returns 0 (the matrix stays on the ARM) if it does not fit,
 * its shape is not a multiple of 16 rows, or a scale is not finite. */
static int qpu_upload(const qmat_t *W) {
    int R = W->rows, K = W->cols, nb = K / 32, groups = R / 16;
    if (R % 16 || K % 32 || qpu_nmats == (int)(sizeof qpu_mats / sizeof qpu_mats[0])) return 0;
    for (size_t i = 0; i < (size_t)R * nb; i++) {
        uint16_t h;
        memcpy(&h, W->p + i * 34, 2);
        if (((h >> 10) & 31) == 31) return 0;
    }
    qpu_mat_t *m = &qpu_mats[qpu_nmats];
    m->p = W->p; m->rows = R; m->cols = K; m->run = 0;
    m->nth = groups < QPU_N ? groups : QPU_N;
    size_t wbytes = (size_t)R * K + 16 * QPU_INFLIGHT * 2 * 4;   /* padding: reads past the last group */
    m->off_f = (wbytes + 63) & ~(size_t)63;
    m->off_out = m->off_f + (size_t)R * nb * 4;
    m->off_unif = m->off_out + (size_t)groups * 128;
    m->off_done = m->off_unif + (size_t)m->nth * 64;
    if (!gbuf_alloc(&m->g, m->off_done + (size_t)m->nth * 64)) return 0;
    uint32_t *stage = malloc((size_t)16 * K);
    float *fst = malloc((size_t)16 * nb * 4);
    for (int g = 0; g < groups; g++) {
        for (int l = 0; l < 16; l++) {
            const uint8_t *row = W->p + (size_t)(g * 16 + l) * nb * 34;
            for (int b = 0; b < nb; b++) {
                uint16_t h;
                memcpy(&h, row + b * 34, 2);
                fst[b * 16 + l] = h2f(h);
                for (int k = 0; k < 8; k++) {
                    uint32_t w;
                    memcpy(&w, row + b * 34 + 2 + k * 4, 4);
                    stage[(b * 8 + k) * 16 + l] = w ^ 0x80808080u;   /* int8 w -> uint8 w + 128 */
                }
            }
        }
        memcpy(m->g.arm + (size_t)g * 16 * K, stage, (size_t)16 * K);
        memcpy(m->g.arm + m->off_f + (size_t)g * nb * 64, fst, (size_t)nb * 64);
    }
    free(stage);
    free(fst);
    memset(m->g.arm + (size_t)R * K, 0, wbytes - (size_t)R * K);
    uint32_t *u = (uint32_t *)(m->g.arm + m->off_unif);
    uint32_t gb = 16u * K, fb = (uint32_t)nb * 64, ob = m->g.bus + (uint32_t)m->off_out;
    for (int q = 0; q < m->nth; q++) {
        int n = (groups - q + m->nth - 1) / m->nth;
        uint32_t v[16] = {m->g.bus + q * gb, (uint32_t)n, (m->nth - 1) * gb, ob + q * 128u, m->nth * 128u,
                          qpu_x.bus, (uint32_t)nb, m->g.bus + (uint32_t)m->off_f + q * fb, (m->nth - 1) * fb,
                          m->g.bus + (uint32_t)m->off_done + q * 64u, 0};   /* done row: unused here (SRQCS counts) */
        memcpy(u + q * 16, v, sizeof v);
    }
    qpu_bytes += m->g.size;
    qpu_nmats++;
    return 1;
}

static qpu_mat_t *qpu_find(const qmat_t *W) {
    for (int i = 0; i < qpu_nmats; i++)
        if (qpu_mats[i].p == W->p && qpu_mats[i].rows == W->rows) return &qpu_mats[i];
    return NULL;
}

typedef void (*qpu_rows_fn)(float *, const qmat_t *, int, int, const int8_t *, const float *);

/* y = W x on the QPUs. Returns 0 (nothing written) when W is not in GPU memory or an input scale
 * is outside the kernel's domain; then the caller computes it on the ARM. */
static int qpu_matvec(float *y, const qmat_t *W, const int8_t *xq, const float *xd, qpu_rows_fn arm_rows) {
    qpu_mat_t *m = qpu_find(W);
    if (!m) return 0;
    int K = m->cols, nb = K / 32, groups = m->rows / 16;
    uint32_t xs[64 * 34];
    if (nb > 64) return 0;
    for (int b = 0; b < nb; b++) {
        uint32_t d;
        memcpy(&d, &xd[b], 4);
        uint32_t e = (d >> 23) & 255;
        if ((d & 0x7fffffffu) && (e == 0 || e == 255)) return 0;   /* denormal, inf or NaN */
        int32_t sum = 0;
        for (int i = 0; i < 32; i++) { int32_t v = xq[b * 32 + i]; xs[b * 34 + i] = (uint32_t)v; sum += v; }
        xs[b * 34 + 32] = (uint32_t)(128 * sum);
        xs[b * 34 + 33] = d;
    }
    memcpy(qpu_x.arm, xs, (size_t)nb * 34 * 4);
    m->run++;
    __sync_synchronize();
    volatile uint32_t *r = qpu_v3d;
    r[0x020 / 4] = 1u << 2;                           /* L2CACTL: clear the L2 cache */
    r[0x024 / 4] = 0xffffffffu;                       /* SLCACTL: clear the slice caches */
    r[0x43c / 4] = (1u << 7) | (1u << 8) | (1u << 16);   /* SRQCS: reset the error bit and counters */
    uint32_t ub = m->g.bus + (uint32_t)m->off_unif;
    for (int q = 0; q < m->nth; q++) {
        r[0x434 / 4] = ub + q * 64u;                  /* SRQUA */
        r[0x430 / 4] = qpu_code.bus;                  /* SRQPC: queues the request */
    }
    double t0 = 0;
    for (long spin = 0; ((r[0x43c / 4] >> 16) & 0xff) != (uint32_t)m->nth; spin++)
        if ((spin & 0xffff) == 0xffff) {
            struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
            double t = ts.tv_sec + ts.tv_nsec * 1e-9;
            if (t0 == 0) t0 = t;
            else if (t - t0 > 2.0) { fprintf(stderr, "q3qpu: QPU timeout (SRQCS %08x)\n", r[0x43c / 4]); exit(1); }
        }
    r[0xe30 / 4] = 0xffffffffu;                       /* the program's exit interrupts */
    __sync_synchronize();
    const uint32_t *o = (const uint32_t *)(m->g.arm + m->off_out);
    for (int g = 0; g < groups; g++) {
        uint32_t blk[32];
        memcpy(blk, o + g * 32, sizeof blk);
        memcpy(y + g * 16, blk, 64);
        for (int l = 0; l < 16; l++)
            if (blk[16 + l]) { arm_rows(y + g * 16 + l, W, g * 16 + l, g * 16 + l + 1, xq, xd); qpu_flagged++; }
    }
    qpu_calls++;
    return 1;
}

/* Every matrix of the model, layers first, then the LM head, until GPU memory runs out. */
static void qpu_load_model(void) {
    int up = 0, total = 0;
    for (int l = 0; l < NL; l++) {
        const qmat_t *ms[7] = {&L[l].wq, &L[l].wk, &L[l].wv, &L[l].wo, &L[l].wg, &L[l].wu, &L[l].wd};
        for (int i = 0; i < 7; i++) { total++; up += qpu_upload(ms[i]); }
    }
    total++;
    up += qpu_upload(&LMH);
    fprintf(stderr, "q3qpu: %d of %d matrices in GPU memory (%.1f MB)%s\n", up, total, qpu_bytes / 1048576.0,
            qpu_find(&LMH) ? "" : ", LM head on the ARM");
}
