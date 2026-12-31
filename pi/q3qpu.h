/* q3qpu.h: Q8_0 matrix-vector products on the VideoCore IV QPUs of a Pi 1 / Zero (E50).
 *
 * Included by q3pi.c when built with -DQ3_QPU. Each weight matrix is copied once into GPU memory
 * (allocated through the firmware mailbox), with the weights interleaved for the kernel (16 rows,
 * one per SIMD lane, stored as w + 128) and the block scales as fp32. The kernel (q3qpu_code.h,
 * from experiments/e50/qpu_fused.py) computes y[r] = sum over b of (scale * xd) * (float)dot32 in
 * the exact row sum rounded once (E52: q3pi's exact_row), from integer operations, so its output is
 * bit-identical to matvec_rows on the ARM. A row whose arithmetic met a denormal, infinity or NaN
 * is flagged (its flag word has bits above 7 set) and recomputed on the ARM; a matrix that does not fit stays on the ARM.
 *
 * Needs: root (/dev/mem, /dev/vcsm-cma), the vc4 KMS driver off, and GPU-visible memory: a large
 * CMA pool (cma=320M in cmdline.txt; memory through the vcsm-cma driver, freed by the kernel when
 * the process ends) or, as a fallback, gpu_mem in config.txt (the firmware mailbox).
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

typedef struct { uint32_t handle, bus, size; uint8_t *arm; int fd; } gbuf_t;   /* fd >= 0: vcsm-cma dma-buf */
typedef struct {
    const uint8_t *p;             /* the matrix in the model file (the key) */
    int r0, rows, cols, nth;      /* this part: rows r0 .. r0 + rows - 1 */
    int nmem;                     /* > 1: matrices with the same input stacked in one part (E50k) */
    const qmat_t *mem[3];
    int mem_off[3];
    gbuf_t g;                     /* weights | scales | out | uniforms | done rows */
    size_t off_f, off_out, off_unif, off_done, off_unif_am, off_am, off_unif_gl, off_list;   /* _am: argmax; _gl: group list */
    int has2;                     /* E54: also the 2-position kernel's uniforms and output */
    int efmax;                    /* E60: the largest scale exponent offset in this part (er in F) */
    size_t off_unif4, off_out4;   /* E60: the two-range raw kernel's uniforms and output (0: none) */
    size_t off_unif2, off_out2;
    uint32_t run;
} qpu_mat_t;

static int qpu_mb = -1, qpu_memfd = -1, qpu_cma = -1;
static volatile uint32_t *qpu_v3d;
static gbuf_t qpu_code, qpu_code_am, qpu_code_gl, qpu_code_glam, qpu_code_p2, qpu_code_raw, qpu_code_raw2, qpu_x;
static int qpu_up_two;            /* E54: parts uploaded now get the 2-position kernel's areas */
static qpu_mat_t qpu_mats[512];
static int qpu_nmats;
static size_t qpu_bytes;
static long qpu_calls, qpu_flagged, qpu_retries, qpu_wide, qpu_wide_runs, qpu_wide_bad;
static double qpu_t_prep, qpu_t_run, qpu_t_read;   /* seconds: x stream, QPUs, read-back */
static double qpu_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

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

/* vcsm-cma (the Raspberry Pi kernel's vc_sm_cma driver, as Idein's rpi-vcsm uses it): one ioctl
 * gives a dma-buf fd and the bus address; the ARM maps the fd. */
struct qpu_cma_alloc {
    uint32_t size, num, cached, pad;
    char name[32];
    int32_t handle;
    uint32_t vc_handle;
    uint64_t dma_addr;
};
#define QPU_CMA_IOCTL_ALLOC _IOR('J', 0x5a, struct qpu_cma_alloc)

static int gbuf_alloc_cma(gbuf_t *g, size_t size) {
    if (qpu_cma < 0) return 0;
    struct qpu_cma_alloc a = {.size = (uint32_t)size, .num = 1, .cached = 0};
    strcpy(a.name, "q3qpu");
    if (ioctl(qpu_cma, QPU_CMA_IOCTL_ALLOC, &a) < 0 || a.handle < 0) return 0;
    g->arm = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, a.handle, 0);
    if (g->arm == MAP_FAILED) { close(a.handle); return 0; }
    g->fd = a.handle; g->handle = 1; g->bus = (uint32_t)a.dma_addr; g->size = (uint32_t)size;
    return 1;
}

/* Buffers reserved before the model file is read (qpu_load_model): file pages read during the
 * upload land in the CMA area and can block later allocations, so every part is allocated first and
 * the upload takes them in the same order. */
static gbuf_t qpu_pre[512];
static int qpu_npre, qpu_ipre, qpu_use_pre;

static int gbuf_alloc(gbuf_t *g, size_t size) {
    size = (size + 4095) & ~(size_t)4095;
    if (qpu_use_pre) {
        if (qpu_ipre < qpu_npre && qpu_pre[qpu_ipre].size == size) { *g = qpu_pre[qpu_ipre++]; return 1; }
        return 0;
    }
    g->fd = -1;
    if (gbuf_alloc_cma(g, size)) return 1;
    if (qpu_cma >= 0) {   /* CMA holding pages that would not move: drop the page cache, compact, retry */
        int tries = 0;                     /* per allocation: CMA migration can fail transiently */
        while (tries < 3) {
            tries++;
            sync();
            FILE *f = fopen("/proc/sys/vm/drop_caches", "w");
            if (f) { fputs("1", f); fclose(f); }
            f = fopen("/proc/sys/vm/compact_memory", "w");
            if (f) { fputs("1", f); fclose(f); }
            if (gbuf_alloc_cma(g, size)) { qpu_retries++; return 1; }
        }
    }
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
    if (g->fd >= 0) { close(g->fd); g->fd = -1; g->handle = 0; return; }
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
    gbuf_free(&qpu_code_am);
    gbuf_free(&qpu_code_gl);
    gbuf_free(&qpu_code_glam);
    gbuf_free(&qpu_code_p2);
    if (qpu_mb >= 0) { qpu_mbox(MB_ENABLE_QPU, 1, 0, 0, 0); close(qpu_mb); qpu_mb = -1; }
}
static void qpu_on_signal(int s) { qpu_shutdown(); signal(s, SIG_DFL); raise(s); }

static int qpu_init(int kmax) {
    qpu_mb = open("/dev/vcio", O_RDWR);
    qpu_memfd = open("/dev/mem", O_RDWR | O_SYNC);
    qpu_cma = open("/dev/vcsm-cma", O_RDWR | O_NONBLOCK);
    if (qpu_mb < 0 || qpu_memfd < 0) { perror("q3qpu: /dev/vcio or /dev/mem (run as root)"); return 0; }
    if (qpu_cma < 0) fprintf(stderr, "q3qpu: no /dev/vcsm-cma, GPU memory from gpu_mem only\n");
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
    if (!gbuf_alloc(&qpu_code, sizeof Q3QPU_CODE) || !gbuf_alloc(&qpu_code_am, sizeof Q3QPU_CODE_ARGMAX) ||
        !gbuf_alloc(&qpu_code_gl, sizeof Q3QPU_CODE_GLIST) || !gbuf_alloc(&qpu_code_glam, sizeof Q3QPU_CODE_GLAM) ||
        !gbuf_alloc(&qpu_code_p2, sizeof Q3QPU_CODE_P2) || !gbuf_alloc(&qpu_code_raw, sizeof Q3QPU_CODE_RAW) ||
        !gbuf_alloc(&qpu_code_raw2, sizeof Q3QPU_CODE_RAW2) || !gbuf_alloc(&qpu_x, ((size_t)(kmax / 32) * 68 + 2) * 4)) {
        fprintf(stderr, "q3qpu: no GPU memory for the kernel\n");
        return 0;
    }
    memcpy(qpu_code.arm, Q3QPU_CODE, sizeof Q3QPU_CODE);
    memcpy(qpu_code_am.arm, Q3QPU_CODE_ARGMAX, sizeof Q3QPU_CODE_ARGMAX);
    memcpy(qpu_code_gl.arm, Q3QPU_CODE_GLIST, sizeof Q3QPU_CODE_GLIST);
    memcpy(qpu_code_glam.arm, Q3QPU_CODE_GLAM, sizeof Q3QPU_CODE_GLAM);
    memcpy(qpu_code_p2.arm, Q3QPU_CODE_P2, sizeof Q3QPU_CODE_P2);
    memcpy(qpu_code_raw.arm, Q3QPU_CODE_RAW, sizeof Q3QPU_CODE_RAW);
    memcpy(qpu_code_raw2.arm, Q3QPU_CODE_RAW2, sizeof Q3QPU_CODE_RAW2);
    return 1;
}

/* Copy rows r0 .. r0 + R - 1 of a matrix to GPU memory as one part. Returns 0 if it does not fit,
 * the part is not a multiple of 16 rows, or a scale is not finite. */
/* Row r of a part: rows of one matrix from r0, or the stacked matrices one after another. */
static const uint8_t *qpu_src_row(const qmat_t **ws, int n, int r0, int r) {
    if (n == 1) return ws[0]->p + (size_t)(r0 + r) * (ws[0]->cols / 32) * 34;
    for (int k = 0; k < n; k++) {
        if (r < ws[k]->rows) return ws[k]->p + (size_t)r * (ws[k]->cols / 32) * 34;
        r -= ws[k]->rows;
    }
    return NULL;
}

static int qpu_upload_part_n(const qmat_t **ws, int n, int r0, int R) {
    const qmat_t *W = ws[0];
    int K = W->cols, nb = K / 32, groups = R / 16;
    if (R % 16 || K % 32 || qpu_nmats == (int)(sizeof qpu_mats / sizeof qpu_mats[0])) return 0;
    qpu_mat_t *m = &qpu_mats[qpu_nmats];
    m->p = W->p; m->r0 = r0; m->rows = R; m->cols = K; m->run = 0;
    m->nmem = n;
    for (int k = 0, off = 0; k < n; off += ws[k]->rows, k++) { m->mem[k] = ws[k]; m->mem_off[k] = off; }
    m->nth = groups < QPU_N ? groups : QPU_N;
    size_t wbytes = (size_t)R * K + 16 * QPU_INFLIGHT * 2 * 4;   /* padding: reads past the last group */
    m->off_f = (wbytes + 63) & ~(size_t)63;
    m->off_out = m->off_f + (size_t)R * (nb + 1) * 4;   /* E52: a base word per row */
    m->off_unif = m->off_out + (size_t)groups * 128;
    m->off_done = m->off_unif + (size_t)m->nth * 64;
    m->off_unif_am = m->off_done + (size_t)m->nth * 64;
    m->off_am = m->off_unif_am + (size_t)m->nth * 64;
    m->off_unif_gl = m->off_am + (size_t)m->nth * 192;
    m->off_list = m->off_unif_gl + (size_t)QPU_N * 64;
    size_t total = m->off_list + (size_t)groups * 4;
    m->has2 = qpu_up_two;
    m->efmax = 0;
    if (m->has2) {
        m->off_unif2 = (total + 63) & ~(size_t)63;
        m->off_out2 = m->off_unif2 + (size_t)m->nth * 64;
        total = m->off_out2 + (size_t)groups * 192;
    }
    m->off_unif4 = m->off_out4 = 0;
    if (R <= 4096) {   /* E60: layer matrices can get wide inputs; 4 rows per group (as qpu_part_bytes) */
        m->off_unif4 = (total + 63) & ~(size_t)63;
        m->off_out4 = m->off_unif4 + (size_t)m->nth * 64;
        total = m->off_out4 + (size_t)groups * 256;
    }
    if (!gbuf_alloc(&m->g, total)) return 0;
    for (int r = 0; r < R; r++)        /* a non-finite scale: this part stays on the ARM */
        for (int b = 0; b < nb; b++) {
            uint16_t h;
            memcpy(&h, qpu_src_row(ws, n, r0, r) + b * 34, 2);
            if (((h >> 10) & 31) == 31) { gbuf_free(&m->g); return 0; }
        }
    uint32_t *stage = malloc((size_t)16 * K);
    uint32_t *fst = malloc((size_t)16 * (nb + 1) * 4);
    for (int g = 0; g < groups; g++) {
        for (int l = 0; l < 16; l++) {
            const uint8_t *row = qpu_src_row(ws, n, r0, g * 16 + l);
            int br = 1 << 30;                  /* E52: the row's exponent base (its smallest scale) */
            for (int b = 0; b < nb; b++) {
                uint16_t h;
                memcpy(&h, row + b * 34, 2);
                int ef, mf = f16_split(h, &ef);
                if (mf && ef < br) br = ef;
            }
            if (br == 1 << 30) br = 0;
            for (int b = 0; b < nb; b++) {
                uint16_t h;
                memcpy(&h, row + b * 34, 2);
                int ef, mf = f16_split(h, &ef), er = mf ? ef - br : 0;   /* er <= 29 for fp16 */
                if (er > m->efmax) m->efmax = er;
                fst[b * 16 + l] = (uint32_t)mf << 21 | (uint32_t)(h >> 15) << 20 | (uint32_t)er << 12;
                for (int k = 0; k < 8; k++) {
                    uint32_t w;
                    memcpy(&w, row + b * 34 + 2 + k * 4, 4);
                    stage[(b * 8 + k) * 16 + l] = w ^ 0x80808080u;   /* int8 w -> uint8 w + 128 */
                }
            }
            fst[nb * 16 + l] = (uint32_t)br;   /* after the row's blocks: its base */
        }
        memcpy(m->g.arm + (size_t)g * 16 * K, stage, (size_t)16 * K);
        memcpy(m->g.arm + m->off_f + (size_t)g * (nb + 1) * 64, fst, (size_t)(nb + 1) * 64);
    }
    free(stage);
    free(fst);
    memset(m->g.arm + (size_t)R * K, 0, wbytes - (size_t)R * K);
    uint32_t *u = (uint32_t *)(m->g.arm + m->off_unif);
    uint32_t gb = 16u * K, fb = (uint32_t)(nb + 1) * 64, ob = m->g.bus + (uint32_t)m->off_out;
    for (int q = 0; q < m->nth; q++) {
        int n = (groups - q + m->nth - 1) / m->nth;
        uint32_t v[16] = {m->g.bus + q * gb, (uint32_t)n, (m->nth - 1) * gb, ob + q * 128u, m->nth * 128u,
                          qpu_x.bus, (uint32_t)nb, m->g.bus + (uint32_t)m->off_f + q * fb, (m->nth - 1) * fb,
                          m->g.bus + (uint32_t)m->off_done + q * 64u, 0};   /* done row: unused here (SRQCS counts) */
        memcpy(u + q * 16, v, sizeof v);
        if (m->has2) {   /* the 2-position kernel: 3 rows per group */
            uint32_t v2[16];
            memcpy(v2, v, sizeof v2);
            v2[3] = m->g.bus + (uint32_t)m->off_out2 + q * 192u;
            v2[4] = m->nth * 192u;
            memcpy((uint32_t *)(m->g.arm + m->off_unif2) + q * 16, v2, sizeof v2);
        }
        if (m->off_unif4) {   /* the two-range raw kernel: 4 rows per group */
            uint32_t v4[16];
            memcpy(v4, v, sizeof v4);
            v4[3] = m->g.bus + (uint32_t)m->off_out4 + q * 256u;
            v4[4] = m->nth * 256u;
            memcpy((uint32_t *)(m->g.arm + m->off_unif4) + q * 16, v4, sizeof v4);
        }
        v[3] = m->g.bus + (uint32_t)m->off_am + q * 192u;   /* argmax kernel: 3 rows per QPU */
        v[11] = (uint32_t)q * 16; v[12] = (uint32_t)m->nth * 16;
        memcpy((uint32_t *)(m->g.arm + m->off_unif_am) + q * 16, v, sizeof v);
    }
    qpu_bytes += m->g.size;
    qpu_nmats++;
    /* The rows are copied: let go of their pages, so they can leave the CMA area if they are in it */
    for (int k = 0; k < n; k++) {
        const qmat_t *w = ws[k];
        size_t rb = (size_t)(w->cols / 32) * 34;
        uintptr_t a = (uintptr_t)(w->p + (n == 1 ? (size_t)r0 * rb : 0));
        uintptr_t e = (uintptr_t)(w->p + (n == 1 ? (size_t)(r0 + R) * rb : (size_t)w->rows * rb));
        a = (a + 4095) & ~(uintptr_t)4095;
        if (e > a) madvise((void *)a, (e - a) & ~(uintptr_t)4095, MADV_DONTNEED);
    }
    return 1;
}

static int qpu_upload_part(const qmat_t *W, int r0, int R) { return qpu_upload_part_n(&W, 1, r0, R); }

#define QPU_PART_ROWS 16384   /* large matrices (the LM head) in parts of about 12 MB */

/* Upload a matrix as parts from row 0 until GPU memory runs out; rows not uploaded stay on the
 * ARM. Returns the number of rows on the QPUs. */
static int qpu_upload(const qmat_t *W) {
    int done = 0;
    while (done < W->rows) {
        int R = W->rows - done < QPU_PART_ROWS ? W->rows - done : QPU_PART_ROWS;
        if (!qpu_upload_part(W, done, R)) break;
        done += R;
    }
    return done;
}

static qpu_mat_t *qpu_find(const qmat_t *W) {   /* the first part; the others follow it */
    for (int i = 0; i < qpu_nmats; i++) {
        qpu_mat_t *m = &qpu_mats[i];
        if (m->nmem > 1) {
            for (int k = 0; k < m->nmem; k++) if (m->mem[k]->p == W->p) return m;
        } else if (m->p == W->p && m->r0 == 0 && m->cols == W->cols) return m;
    }
    return NULL;
}

/* The outputs of the last stacked run, kept for the other matrices of the stack: used only when
 * they ask with exactly the same input (the QPUs are deterministic, so this is exact). */
static qpu_mat_t *qpu_cache_m;
static float qpu_cache_y[4096];
static int8_t qpu_cache_xq[2048];
static float qpu_cache_xd[64];

typedef void (*qpu_rows_fn)(float *, const qmat_t *, int, int, const int8_t *, const float *);

/* y = W x on the QPUs. Returns 0 (nothing written) when W is not in GPU memory or an input scale
 * is outside the kernel's domain; then the caller computes it on the ARM. */
/* The x stream for one input (E52): the exponent base of the xd values, then per block 32 x values,
 * 128 * sum(x), and xd as m_x << 21 | exponent offset (m_x its 11-bit integer). 0 if an xd is outside
 * the kernel's domain (negative, not of fp16 precision, subnormal, inf, NaN, or an offset > 255). */
static int qpu_put_x_ranges(const int8_t *xq, const float *xd, int nb, int lo, int hi, int lo2, int hi2);
static int qpu_put_x(const int8_t *xq, const float *xd, int nb) { return qpu_put_x_ranges(xq, xd, nb, 0, 255, 1, 0); }
static int qpu_put_x_range(const int8_t *xq, const float *xd, int nb, int lo, int hi) {
    return qpu_put_x_ranges(xq, xd, nb, lo, hi, 1, 0);
}
/* E60: only the blocks whose exponent offset er is in [lo, hi] (the others' X word 0: no term, no
 * shift), with the base raised by lo: the part of the exact sum in that range. */
/* E60 (two-range raw kernel): also the blocks in [lo2, hi2] (empty if lo2 > hi2), relative to lo2 and
 * marked by bit 8 of the X word: they go to the kernel's second sum. */
static int qpu_put_x_ranges(const int8_t *xq, const float *xd, int nb, int lo, int hi, int lo2, int hi2) {
    uint32_t xs[64 * 34 + 1];
    int ex[64], mx[64], bx = 1 << 30;
    if (nb > 64) return 0;
    for (int b = 0; b < nb; b++) {
        uint32_t d;
        memcpy(&d, &xd[b], 4);
        uint32_t e = (d >> 23) & 255;
        if (!d) { mx[b] = 0; ex[b] = 0; continue; }
        if ((d >> 31) || e == 0 || e == 255 || (d & 0x1fffu)) return 0;
        mx[b] = (int)(((d & 0x7fffffu) | 0x800000u) >> 13);
        ex[b] = (int)e - 137;                  /* xd = m_x * 2^ex */
        if (ex[b] < bx) bx = ex[b];
    }
    if (bx == 1 << 30) bx = 0;
    xs[0] = (uint32_t)(bx + lo);
    for (int b = 0; b < nb; b++) {
        int er = mx[b] ? ex[b] - bx : 0;
        if (er > 255) return 0;
        int in = mx[b] && er >= lo && er <= hi, in2 = mx[b] && er >= lo2 && er <= hi2;
        int32_t sum = 0;
        uint32_t *o = xs + 1 + b * 34;
        for (int i = 0; i < 32; i++) { int32_t v = xq[b * 32 + i]; o[i] = (uint32_t)v; sum += v; }
        o[32] = (uint32_t)(128 * sum);
        o[33] = in ? (uint32_t)mx[b] << 21 | (uint32_t)(er - lo)
                   : in2 ? (uint32_t)mx[b] << 21 | 1u << 8 | (uint32_t)(er - lo2) : 0;
    }
    memcpy(qpu_x.arm, xs, ((size_t)nb * 34 + 1) * 4);
    __sync_synchronize();
    return 1;
}

/* Two input vectors for the 2-position kernel (E54): both bases, then per block x_1[0], x_2[0], ...
 * (64 values), the two corrections, the two X words. 0 if either is outside the domain. */
static int qpu_put_x2(const int8_t *xq, const float *xd, int nb) {
    static uint32_t s1[64 * 34 + 1], s2[64 * 34 + 1], xs[64 * 68 + 2];
    if (nb > 64 || !qpu_put_x(xq, xd, nb)) return 0;
    memcpy(s1, qpu_x.arm, ((size_t)nb * 34 + 1) * 4);
    if (!qpu_put_x(xq + nb * 32, xd + nb, nb)) return 0;
    memcpy(s2, qpu_x.arm, ((size_t)nb * 34 + 1) * 4);
    xs[0] = s1[0]; xs[1] = s2[0];
    for (int b = 0; b < nb; b++) {
        const uint32_t *a = s1 + 1 + b * 34, *c = s2 + 1 + b * 34;
        uint32_t *o = xs + 2 + b * 68;
        for (int i = 0; i < 32; i++) { o[2 * i] = a[i]; o[2 * i + 1] = c[i]; }
        o[64] = a[32]; o[65] = c[32]; o[66] = a[33]; o[67] = c[33];
    }
    memcpy(qpu_x.arm, xs, ((size_t)nb * 68 + 2) * 4);
    __sync_synchronize();
    return 1;
}

/* Start one part's program on its QPUs (qpu_wait_n waits). */
static void qpu_start_n(qpu_mat_t *m, uint32_t code_bus, size_t unif_off, int nth) {
    volatile uint32_t *r = qpu_v3d;
    m->run++;
    __sync_synchronize();
    r[0x020 / 4] = 1u << 2;                           /* L2CACTL: clear the L2 cache */
    r[0x024 / 4] = 0xffffffffu;                       /* SLCACTL: clear the slice caches */
    r[0x43c / 4] = (1u << 7) | (1u << 8) | (1u << 16);   /* SRQCS: reset the error bit and counters */
    uint32_t ub = m->g.bus + (uint32_t)unif_off;
    for (int q = 0; q < nth; q++) {
        r[0x434 / 4] = ub + q * 64u;                  /* SRQUA */
        r[0x430 / 4] = code_bus;                      /* SRQPC: queues the request */
    }
}
static void qpu_wait_n(int nth) {
    volatile uint32_t *r = qpu_v3d;
    double t0 = 0;
    for (long spin = 0; ((r[0x43c / 4] >> 16) & 0xff) != (uint32_t)nth; spin++)
        if ((spin & 0xffff) == 0xffff) {
            double t = qpu_now();
            if (t0 == 0) t0 = t;
            else if (t - t0 > 2.0) { fprintf(stderr, "q3qpu: QPU timeout (SRQCS %08x)\n", r[0x43c / 4]); exit(1); }
        }
    r[0xe30 / 4] = 0xffffffffu;                       /* the program's exit interrupts */
    __sync_synchronize();
}

/* E51e: the ARM takes the last share of each part's row groups while the QPUs run the rest (it
 * would otherwise wait). Its rows come from matvec_rows, the same values. Q3QPU_ARM_SHARE (0 to 0.5).
 * Writes each QPU's group count; returns the groups left to the QPUs. */
static double qpu_share = -1;
static int qpu_split(qpu_mat_t *m, size_t unif_off) {
    if (qpu_share < 0) {
        const char *e = getenv("Q3QPU_ARM_SHARE");
        qpu_share = e ? atof(e) : 0.0;
        if (qpu_share < 0 || qpu_share > 0.5) qpu_share = 0;
    }
    int groups = m->rows / 16, arm = groups >= 4 * m->nth ? (int)(groups * qpu_share) : 0, gq = groups - arm;
    uint32_t *u = (uint32_t *)(m->g.arm + unif_off);
    for (int q = 0; q < m->nth; q++) u[q * 16 + 1] = (uint32_t)((gq - q + m->nth - 1) / m->nth);
    return gq;
}

/* Run one part's program on its QPUs and wait. */
static void qpu_run_n(qpu_mat_t *m, uint32_t code_bus, size_t unif_off, int nth) {
    volatile uint32_t *r = qpu_v3d;
    m->run++;
    __sync_synchronize();
    r[0x020 / 4] = 1u << 2;                           /* L2CACTL: clear the L2 cache */
    r[0x024 / 4] = 0xffffffffu;                       /* SLCACTL: clear the slice caches */
    r[0x43c / 4] = (1u << 7) | (1u << 8) | (1u << 16);   /* SRQCS: reset the error bit and counters */
    uint32_t ub = m->g.bus + (uint32_t)unif_off;
    for (int q = 0; q < nth; q++) {
        r[0x434 / 4] = ub + q * 64u;                  /* SRQUA */
        r[0x430 / 4] = code_bus;                      /* SRQPC: queues the request */
    }
    double t0 = 0;
    for (long spin = 0; ((r[0x43c / 4] >> 16) & 0xff) != (uint32_t)nth; spin++)
        if ((spin & 0xffff) == 0xffff) {
            double t = qpu_now();
            if (t0 == 0) t0 = t;
            else if (t - t0 > 2.0) { fprintf(stderr, "q3qpu: QPU timeout (SRQCS %08x)\n", r[0x43c / 4]); exit(1); }
        }
    r[0xe30 / 4] = 0xffffffffu;                       /* the program's exit interrupts */
    __sync_synchronize();
}
static inline void qpu_run(qpu_mat_t *m, uint32_t code_bus, size_t unif_off) { qpu_run_n(m, code_bus, unif_off, m->nth); }

static int qpu_matvec_stack(float *y, const qmat_t *W, qpu_mat_t *m, const int8_t *xq, const float *xd, qpu_rows_fn arm_rows) {
    int K = m->cols, nb = K / 32, k = 0;
    while (m->mem[k]->p != W->p) k++;
    if (m->rows > (int)(sizeof qpu_cache_y / 4) || K > (int)sizeof qpu_cache_xq) return 0;
    if (qpu_cache_m != m || memcmp(qpu_cache_xq, xq, K) || memcmp(qpu_cache_xd, xd, (size_t)nb * 4)) {
        double ta = qpu_now();
        if (!qpu_put_x(xq, xd, nb)) return 0;
        double t1 = qpu_now();
        int gq = qpu_split(m, m->off_unif);
        qpu_start_n(m, qpu_code.bus, m->off_unif, m->nth);
        for (int j = 0; j < m->nmem; j++) {             /* the ARM's share, member by member */
            int a = m->mem_off[j], b = a + m->mem[j]->rows, lo = a > gq * 16 ? a : gq * 16;
            if (lo < b) arm_rows(qpu_cache_y + lo, m->mem[j], lo - a, b - a, xq, xd);
        }
        qpu_wait_n(m->nth);
        double t2 = qpu_now();
        const uint32_t *o = (const uint32_t *)(m->g.arm + m->off_out);
        for (int g = 0; g < gq; g++) {
            uint32_t blk[32];
            memcpy(blk, o + g * 32, sizeof blk);
            memcpy(qpu_cache_y + g * 16, blk, 64);
            for (int l = 0; l < 16; l++)
                if (blk[16 + l] >> 8) {   /* the row's own matrix, on the ARM */
                    int r = g * 16 + l, j = 0;
                    while (j + 1 < m->nmem && r >= m->mem_off[j + 1]) j++;
                    arm_rows(qpu_cache_y + r, m->mem[j], r - m->mem_off[j], r - m->mem_off[j] + 1, xq, xd);
                    qpu_flagged++;
                }
        }
        memcpy(qpu_cache_xq, xq, K);
        memcpy(qpu_cache_xd, xd, (size_t)nb * 4);
        qpu_cache_m = m;
        qpu_t_prep += t1 - ta; qpu_t_run += t2 - t1; qpu_t_read += qpu_now() - t2;
        qpu_calls++;
    }
    memcpy(y, qpu_cache_y + m->mem_off[k], (size_t)W->rows * 4);
    return 1;
}

/* E60: a wide input (scales spread past the kernel's 64-bit window: Qwen3 and MiniCPM up to 17 octaves), exact on the QPUs. The
 * kernel's 64-bit sum holds terms shifted by at most 15, so the blocks are split into exponent ranges
 * of width 15 - efmax (the matrix's largest scale offset); the raw kernel runs once per range (the
 * other blocks' X word 0) and returns each row's exact 64-bit sum; the ARM adds them, aligned, in 128
 * bits and rounds once (round_f128): the same value as matvec_rows. A row whose range sum is not exact
 * (high word 0x7fffffff) is computed on the ARM. Returns 0 if the input does not need it or does not fit
 * (the caller then takes the usual path). */
#define QPU_WIDE_MAX 4
static uint32_t *qpu_wide_buf;
static int qpu_wide_cap, qpu_wide_check = -1;
static inline void qpu_add_shifted(uint64_t *lo, int64_t *hi, int64_t t, int d) {   /* += t * 2^d, 0 <= d <= 63 */
    uint64_t tl = (uint64_t)t << d;
    int64_t th = d ? t >> (64 - d) : (t < 0 ? -1 : 0);
    uint64_t nl = *lo + tl;
    *hi += th + (nl < tl);
    *lo = nl;
}
/* The blocks' exponent offsets er (-1: xd = 0) as qpu_put_x forms them (its domain checks follow), the
 * base bx and the range width w. Returns the largest offset, or -1 if the input fits one run. */
static int qpu_wide_plan(const qmat_t *W, const qpu_mat_t *m0, const float *xd, int *er, int *bx, int *w) {
    int nb = W->cols / 32, efmax = 0;
    *bx = 1 << 30;
    if (nb > 64 || !W->br) return -1;
    for (const qpu_mat_t *m = m0; m < qpu_mats + qpu_nmats && m->p == W->p; m++) if (m->efmax > efmax) efmax = m->efmax;
    *w = 15 - efmax;
    if (*w < 0) return -1;
    for (int b = 0; b < nb; b++) {
        uint32_t d;
        memcpy(&d, &xd[b], 4);
        er[b] = -1;
        if (!d) continue;
        er[b] = (int)((d >> 23) & 255) - 137;
        if (er[b] < *bx) *bx = er[b];
    }
    if (*bx == 1 << 30) return -1;
    int emax = 0;
    for (int b = 0; b < nb; b++) if (er[b] != -1) { er[b] -= *bx; if (er[b] > emax) emax = er[b]; }
    return emax <= *w ? -1 : emax;     /* fits one run: the usual kernel */
}
static int qpu_matvec_wide(float *y, const qmat_t *W, qpu_mat_t *m0, const int8_t *xq, const float *xd, qpu_rows_fn arm_rows) {
    int nb = W->cols / 32, er[64], bx, w, emax = qpu_wide_plan(W, m0, xd, er, &bx, &w);
    if (emax < 0) return 0;
    int lo[QPU_WIDE_MAX], nr = 0;
    for (int next = 0; next <= emax;) {   /* greedy: each range starts at the smallest offset left */
        int first = 1 << 30;
        for (int b = 0; b < nb; b++) if (er[b] >= next && er[b] < first) first = er[b];
        if (first == 1 << 30) break;
        if (nr == QPU_WIDE_MAX) return 0;
        lo[nr++] = first;
        next = first + w + 1;
    }
    if (lo[nr - 1] - lo[0] > 63) return 0;
    int R = W->rows;
    if (qpu_wide_cap < R * 2 * nr) {
        free(qpu_wide_buf);
        qpu_wide_buf = malloc((size_t)R * 2 * QPU_WIDE_MAX * 4);
        qpu_wide_cap = R * 2 * QPU_WIDE_MAX;
    }
    double trun = 0, tread = 0;
    uint8_t *done = calloc((size_t)R, 1);   /* rows the ARM computed (its share, and parts not uploaded) */
    int covered = 0;
    static int one = -1;   /* Q3QPU_RAW1=1: one range per pass (the first E60 form, for comparison) */
    if (one < 0) { const char *e = getenv("Q3QPU_RAW1"); one = e && *e == '1'; }
    int two = !one;
    for (qpu_mat_t *m = m0; m < qpu_mats + qpu_nmats && m->p == W->p; m++) if (!m->off_unif4) two = 0;
    for (int k = 0; k < nr; k += two ? 2 : 1) {
        int pair = two && k + 1 < nr;   /* ranges k and k + 1 in one pass: the second sum holds k + 1 */
        if (!(pair ? qpu_put_x_ranges(xq, xd, nb, lo[k], lo[k] + w, lo[k + 1], lo[k + 1] + w)
                   : qpu_put_x_range(xq, xd, nb, lo[k], lo[k] + w))) { free(done); return 0; }
        covered = 0;
        for (qpu_mat_t *m = m0; m < qpu_mats + qpu_nmats && m->p == W->p && m->r0 == covered; m++) {
            double t1 = qpu_now();
            size_t uo = pair ? m->off_unif4 : m->off_unif;
            int gq = qpu_split(m, uo);
            qpu_start_n(m, pair ? qpu_code_raw2.bus : qpu_code_raw.bus, uo, m->nth);
            if (k == 0 && gq * 16 < m->rows) {   /* the ARM's share while the QPUs run, once */
                arm_rows(y + m->r0 + gq * 16, W, m->r0 + gq * 16, m->r0 + m->rows, xq, xd);
                memset(done + m->r0 + gq * 16, 1, (size_t)(m->rows - gq * 16));
            }
            qpu_wait_n(m->nth);
            double t2 = qpu_now();
            int rpg = pair ? 64 : 32;           /* words per group: 2 or 4 rows of 16 */
            const uint32_t *o = (const uint32_t *)(m->g.arm + (pair ? m->off_out4 : m->off_out));
            for (int g = 0; g < gq; g++)
                for (int j = 0; j <= pair; j++) {
                    uint32_t *dst = qpu_wide_buf + ((size_t)(k + j) * R + m->r0 + g * 16) * 2;
                    const uint32_t *src = o + g * rpg + j * 32;
                    for (int l = 0; l < 16; l++) { dst[2 * l] = src[l]; dst[2 * l + 1] = src[16 + l]; }
                }
            trun += t2 - t1; tread += qpu_now() - t2;
            covered += m->rows;
            qpu_wide_runs++;
        }
    }
    double t3 = qpu_now();
    for (int r = 0; r < covered; r++) {
        if (done[r]) continue;
        uint64_t sl = 0;
        int64_t sh = 0;
        int ok = 1;
        for (int k = 0; k < nr && ok; k++) {
            const uint32_t *a = qpu_wide_buf + ((size_t)k * R + r) * 2;
            if (a[1] == 0x7fffffffu) { ok = 0; break; }
            qpu_add_shifted(&sl, &sh, (int64_t)((uint64_t)a[1] << 32 | a[0]), lo[k] - lo[0]);
        }
        if (ok) y[r] = round_f128(sl, sh, W->br[r] + bx + lo[0]);
        else { arm_rows(y + r, W, r, r + 1, xq, xd); qpu_flagged++; }
    }
    free(done);
    if (covered < R) arm_rows(y + covered, W, covered, R, xq, xd);   /* rows not in GPU memory */
    if (qpu_wide_check < 0) { const char *e = getenv("Q3QPU_WIDECHECK"); qpu_wide_check = e && *e == '1'; }
    if (qpu_wide_check) {   /* test: every row against the ARM, bit for bit */
        float *ref = malloc((size_t)R * 4);
        arm_rows(ref, W, 0, R, xq, xd);
        int bad = 0;
        for (int r = 0; r < R; r++) if (f2u(ref[r]) != f2u(y[r])) bad++;
        if (bad) fprintf(stderr, "q3qpu: wide check: %d of %d rows differ (%d ranges, spread %d, w %d)\n", bad, R, nr, emax, w);
        qpu_wide_bad += bad;
        free(ref);
    }
    qpu_t_run += trun; qpu_t_read += tread + (qpu_now() - t3);
    qpu_wide++;
    qpu_calls++;
    return 1;
}

static int qpu_matvec(float *y, const qmat_t *W, const int8_t *xq, const float *xd, qpu_rows_fn arm_rows) {
    qpu_mat_t *m = qpu_find(W);
    if (!m) return 0;
    if (m->nmem > 1) return qpu_matvec_stack(y, W, m, xq, xd, arm_rows);
    if (qpu_matvec_wide(y, W, m, xq, xd, arm_rows)) return 1;
    double ta = qpu_now();
    if (!qpu_put_x(xq, xd, m->cols / 32)) return 0;
    double tb = qpu_now(), trun = 0, tread = 0;
    int covered = 0;
    for (; m < qpu_mats + qpu_nmats && m->p == W->p && m->r0 == covered; m++) {
        double t1 = qpu_now();
        int gq = qpu_split(m, m->off_unif);
        qpu_start_n(m, qpu_code.bus, m->off_unif, m->nth);
        if (gq * 16 < m->rows)                          /* the ARM's share while the QPUs run */
            arm_rows(y + m->r0 + gq * 16, W, m->r0 + gq * 16, m->r0 + m->rows, xq, xd);
        qpu_wait_n(m->nth);
        double t2 = qpu_now();
        const uint32_t *o = (const uint32_t *)(m->g.arm + m->off_out);
        for (int g = 0; g < gq; g++) {
            uint32_t blk[32];
            int rr = m->r0 + g * 16;
            memcpy(blk, o + g * 32, sizeof blk);
            memcpy(y + rr, blk, 64);
            for (int l = 0; l < 16; l++)
                if (blk[16 + l] >> 8) { arm_rows(y + rr + l, W, rr + l, rr + l + 1, xq, xd); qpu_flagged++; }
        }
        trun += t2 - t1; tread += qpu_now() - t2;
        covered += m->rows;
    }
    if (covered < W->rows) arm_rows(y + covered, W, covered, W->rows, xq, xd);   /* rows not in GPU memory */
    qpu_t_prep += tb - ta; qpu_t_run += trun; qpu_t_read += tread;
    qpu_calls++;
    return 1;
}

/* Y[t * rows + r] for t = 0, 1: two input vectors in one pass over the weights (E54, prompt tokens).
 * The same values as two qpu_matvec calls (and as matvec_rows). 0: the caller computes it otherwise. */
static float qpu_cache2_y[2 * 4096];
static int8_t qpu_cache2_xq[2 * 2048];
static float qpu_cache2_xd[2 * 64];
static qpu_mat_t *qpu_cache2_m;
static int qpu_matvec2(float *Y, const qmat_t *W, const int8_t *xq, const float *xd, qpu_rows_fn arm_rows) {
    qpu_mat_t *m = qpu_find(W);
    if (!m || !m->has2) return 0;
    int K = m->cols, nb = K / 32, rows = W->rows;
    if (m->nmem > 1) {   /* a stack: run once for both vectors, keep the outputs for its other matrices */
        int k = 0;
        while (m->mem[k]->p != W->p) k++;
        if (m->rows > 4096 || K > 2048) return 0;
        if (qpu_cache2_m != m || memcmp(qpu_cache2_xq, xq, 2 * (size_t)K) || memcmp(qpu_cache2_xd, xd, 2 * (size_t)nb * 4)) {
            double ta = qpu_now();
            if (!qpu_put_x2(xq, xd, nb)) return 0;
            double t1 = qpu_now();
            qpu_run(m, qpu_code_p2.bus, m->off_unif2);
            double t2 = qpu_now();
            const uint32_t *o = (const uint32_t *)(m->g.arm + m->off_out2);
            for (int g = 0; g < m->rows / 16; g++) {
                uint32_t blk[48];
                memcpy(blk, o + g * 48, sizeof blk);
                memcpy(qpu_cache2_y + g * 16, blk, 64);
                memcpy(qpu_cache2_y + 4096 + g * 16, blk + 16, 64);
                for (int l = 0; l < 16; l++)
                    if (blk[32 + l] >> 8) {   /* redo the row, for both vectors, with its own matrix */
                        int r = g * 16 + l, j = 0;
                        while (j + 1 < m->nmem && r >= m->mem_off[j + 1]) j++;
                        for (int t = 0; t < 2; t++)
                            arm_rows(qpu_cache2_y + t * 4096 + r, m->mem[j], r - m->mem_off[j], r - m->mem_off[j] + 1,
                                     xq + (size_t)t * K, xd + (size_t)t * nb);
                        qpu_flagged++;
                    }
            }
            memcpy(qpu_cache2_xq, xq, 2 * (size_t)K);
            memcpy(qpu_cache2_xd, xd, 2 * (size_t)nb * 4);
            qpu_cache2_m = m;
            qpu_t_prep += t1 - ta; qpu_t_run += t2 - t1; qpu_t_read += qpu_now() - t2;
            qpu_calls++;
        }
        memcpy(Y, qpu_cache2_y + m->mem_off[k], (size_t)rows * 4);
        memcpy(Y + rows, qpu_cache2_y + 4096 + m->mem_off[k], (size_t)rows * 4);
        return 1;
    }
    if (m->rows != rows) return 0;   /* (layer matrices are one part) */
    {   /* E60: a wide input: each vector on its own (the wide one through the exponent ranges) */
        int er[64], bx, w;
        if (qpu_wide_plan(W, m, xd, er, &bx, &w) >= 0 || qpu_wide_plan(W, m, xd + nb, er, &bx, &w) >= 0)
            return qpu_matvec(Y, W, xq, xd, arm_rows) && qpu_matvec(Y + rows, W, xq + K, xd + nb, arm_rows);
    }
    double ta = qpu_now();
    if (!qpu_put_x2(xq, xd, nb)) return 0;
    double t1 = qpu_now();
    qpu_run(m, qpu_code_p2.bus, m->off_unif2);
    double t2 = qpu_now();
    const uint32_t *o = (const uint32_t *)(m->g.arm + m->off_out2);
    for (int g = 0; g < rows / 16; g++) {
        uint32_t blk[48];
        memcpy(blk, o + g * 48, sizeof blk);
        memcpy(Y + g * 16, blk, 64);
        memcpy(Y + rows + g * 16, blk + 16, 64);
        for (int l = 0; l < 16; l++)
            if (blk[32 + l] >> 8) {
                int r = g * 16 + l;
                for (int t = 0; t < 2; t++)
                    arm_rows(Y + (size_t)t * rows + r, W, r, r + 1, xq + (size_t)t * K, xd + (size_t)t * nb);
                qpu_flagged++;
            }
    }
    qpu_t_prep += t1 - ta; qpu_t_run += t2 - t1; qpu_t_read += qpu_now() - t2;
    qpu_calls++;
    return 1;
}

/* Greedy argmax of y = W x without reading y back: the argmax kernel keeps each lane's best row.
 * The same choice as q3pi's loop (`if (y[i] > best)`, the first of equal values wins): float order
 * is integer order of u ^ ((u >> 31) & 0x7fffffff), with -0 taken as +0. Returns 0 (the caller
 * computes all the logits) if W is not wholly in GPU memory, an xd is out of domain, or a row was
 * flagged. */
static int qpu_argmax(const qmat_t *W, const int8_t *xq, const float *xd, int *best) {
    qpu_mat_t *m = qpu_find(W);
    if (!m) return 0;
    int covered = 0;
    for (qpu_mat_t *p = m; p < qpu_mats + qpu_nmats && p->p == W->p && p->r0 == covered; p++) covered += p->rows;
    if (covered != W->rows) return 0;
    double ta = qpu_now();
    if (!qpu_put_x(xq, xd, m->cols / 32)) return 0;
    double tb = qpu_now(), trun = 0, tread = 0;
    int32_t bk = INT32_MIN;
    int br = -1;
    static float tail[QPU_PART_ROWS];
    for (; m < qpu_mats + qpu_nmats && m->p == W->p; m++) {
        double t1 = qpu_now();
        int gq = qpu_split(m, m->off_unif_am);
        qpu_start_n(m, qpu_code_am.bus, m->off_unif_am, m->nth);
        int a = m->r0 + gq * 16, b = m->r0 + m->rows;
        if (a < b) {                                    /* the ARM's share while the QPUs run */
            matvec_rows(tail, W, a, b, xq, xd);
            for (int i = a; i < b; i++) {
                uint32_t u;
                memcpy(&u, &tail[i - a], 4);
                if (u == 0x80000000u) u = 0;            /* -0 as +0 */
                int32_t k = (int32_t)(u ^ (((int32_t)u >> 31) & 0x7fffffff));
                if (k > bk || (k == bk && i < br)) { bk = k; br = i; }
            }
        }
        qpu_wait_n(m->nth);
        double t2 = qpu_now();
        uint32_t res[12 * 48];
        memcpy(res, m->g.arm + m->off_am, (size_t)m->nth * 192);
        for (int q = 0; q < m->nth; q++)
            for (int l = 0; l < 16; l++) {
                int32_t k = (int32_t)res[q * 48 + l], row = (int32_t)res[q * 48 + 16 + l];
                if (res[q * 48 + 32 + l] >> 8) return 0;   /* a flagged row: recompute everything */
                if (row < 0) continue;                /* a lane with no rows */
                row += m->r0;
                if (k > bk || (k == bk && row < br)) { bk = k; br = row; }
            }
        trun += t2 - t1; tread += qpu_now() - t2;
    }
    qpu_t_prep += tb - ta; qpu_t_run += trun; qpu_t_read += tread;
    qpu_calls++;
    *best = br < 0 ? 0 : br;
    return 1;
}

/* y[r] for every r in the ranges [r0[i], r1[i]) (y indexed by row), for the culled LM head (E50m):
 * the QPUs compute the whole 16-row groups the ranges touch, from a group list; the values are the
 * same as matvec_rows gives for those rows. 0 if W is not wholly in GPU memory or an xd is out of
 * domain. */
static int qpu_rows_lists(float *y, const qmat_t *W, const int *r0, const int *r1, int n,
                          const int8_t *xq, const float *xd, qpu_rows_fn arm_rows) {
    qpu_mat_t *m = qpu_find(W);
    if (!m || m->nmem > 1) return 0;
    int covered = 0;
    for (qpu_mat_t *p = m; p < qpu_mats + qpu_nmats && p->p == W->p && p->r0 == covered; p++) covered += p->rows;
    if (covered != W->rows) return 0;
    double ta = qpu_now();
    if (!qpu_put_x(xq, xd, m->cols / 32)) return 0;
    double tb = qpu_now(), trun = 0, tread = 0;
    static uint8_t want[1 << 15];                 /* groups of the whole matrix */
    int G = W->rows / 16;
    if (G > (int)sizeof want) return 0;
    memset(want, 0, (size_t)G);
    for (int i = 0; i < n; i++)
        for (int g = r0[i] / 16; g * 16 < r1[i]; g++) want[g] = 1;
    int K = m->cols, nb = K / 32;
    for (; m < qpu_mats + qpu_nmats && m->p == W->p; m++) {
        int g0 = m->r0 / 16, groups = m->rows / 16, cnt = 0;
        uint32_t *list = (uint32_t *)(m->g.arm + m->off_list);
        static uint32_t tmp[1 << 15];
        for (int g = 0; g < groups; g++) if (want[g0 + g]) tmp[cnt++] = (uint32_t)g;
        if (!cnt) continue;
        memcpy(list, tmp, (size_t)cnt * 4);
        int nth = cnt < QPU_N ? cnt : QPU_N, start = 0;
        uint32_t *u = (uint32_t *)(m->g.arm + m->off_unif_gl);
        for (int q = 0; q < nth; q++) {
            int c = cnt / nth + (q < cnt % nth);
            uint32_t v[16] = {0, (uint32_t)c, m->g.bus, m->g.bus + (uint32_t)m->off_out, 16u * K, qpu_x.bus,
                              (uint32_t)nb, m->g.bus + (uint32_t)m->off_f, (uint32_t)(nb + 1) * 64,
                              m->g.bus + (uint32_t)m->off_list + (uint32_t)start * 4u, 0};
            memcpy(u + q * 16, v, sizeof v);
            start += c;
        }
        double t1 = qpu_now();
        qpu_run_n(m, qpu_code_gl.bus, m->off_unif_gl, nth);
        double t2 = qpu_now();
        const uint32_t *o = (const uint32_t *)(m->g.arm + m->off_out);
        for (int i = 0; i < cnt; i++) {
            uint32_t blk[32];
            int g = (int)tmp[i], rr = m->r0 + g * 16;
            memcpy(blk, o + g * 32, sizeof blk);
            memcpy(y + rr, blk, 64);
            for (int l = 0; l < 16; l++)
                if (blk[16 + l] >> 8) { arm_rows(y + rr + l, W, rr + l, rr + l + 1, xq, xd); qpu_flagged++; }
        }
        trun += t2 - t1; tread += qpu_now() - t2;
    }
    qpu_t_prep += tb - ta; qpu_t_run += trun; qpu_t_read += tread;
    qpu_calls++;
    return 1;
}

/* The buffer size qpu_upload_part_n allocates for a part of R rows x K columns. */
static size_t qpu_part_bytes(int R, int K) {
    int nb = K / 32, groups = R / 16, nth = groups < QPU_N ? groups : QPU_N;
    size_t w = (size_t)R * K + 16 * QPU_INFLIGHT * 2 * 4, o = (w + 63) & ~(size_t)63;
    o += (size_t)R * (nb + 1) * 4 + (size_t)groups * 128 + (size_t)nth * 64 * 3 + (size_t)nth * 192 + (size_t)QPU_N * 64;
    o += (size_t)groups * 4;
    if (qpu_up_two) o = ((o + 63) & ~(size_t)63) + (size_t)nth * 64 + (size_t)groups * 192;
    if (R <= 4096) o = ((o + 63) & ~(size_t)63) + (size_t)nth * 64 + (size_t)groups * 256;   /* E60 */
    return (o + 4095) & ~(size_t)4095;
}

static void qpu_reserve(int R, int K) {
    if (qpu_npre == (int)(sizeof qpu_pre / sizeof qpu_pre[0]) ||
        (qpu_npre && qpu_pre[qpu_npre - 1].size == 0)) return;      /* stopped at the first failure */
    if (!gbuf_alloc(&qpu_pre[qpu_npre], qpu_part_bytes(R, K))) qpu_pre[qpu_npre].size = 0;
    qpu_npre++;
}

/* The culled head's argmax without reading the logits back (E51j): the groups the ranges touch, each
 * with a mask of the rows inside the ranges. The answer must be q3pi's: its loop takes the first
 * maximum in cluster order, so this returns 0 (the caller reads the logits and runs that loop) unless
 * the maximum is unique: one lane at the top key and no tie inside it. Also 0 if a row was flagged. */
static int qpu_argmax_lists(const qmat_t *W, const int *r0, const int *r1, int n,
                            const int8_t *xq, const float *xd, int *best) {
    qpu_mat_t *m = qpu_find(W);
    if (!m || m->nmem > 1) return 0;
    int covered = 0;
    for (qpu_mat_t *p = m; p < qpu_mats + qpu_nmats && p->p == W->p && p->r0 == covered; p++) covered += p->rows;
    if (covered != W->rows) return 0;
    static uint16_t gm[1 << 15];
    int G = W->rows / 16;
    if (G > (int)(sizeof gm / sizeof gm[0])) return 0;
    double ta = qpu_now();
    if (!qpu_put_x(xq, xd, m->cols / 32)) return 0;
    memset(gm, 0, (size_t)G * 2);
    for (int i = 0; i < n; i++) {
        int a = r0[i], b = r1[i];
        while (a < b) {
            int g = a / 16, e = (g + 1) * 16 < b ? (g + 1) * 16 : b;
            gm[g] |= (uint16_t)(((1u << (e - g * 16)) - 1) & ~((1u << (a - g * 16)) - 1));
            a = e;
        }
    }
    double tb = qpu_now(), trun = 0, tread = 0;
    int K = m->cols, nb = K / 32;
    int32_t bk = INT32_MIN;
    int br = -1, ntop = 0, tie = 0;
    for (; m < qpu_mats + qpu_nmats && m->p == W->p; m++) {
        int g0 = m->r0 / 16, groups = m->rows / 16, cnt = 0;
        static uint32_t tmp[1 << 15];
        for (int g = 0; g < groups; g++) if (gm[g0 + g]) tmp[cnt++] = (uint32_t)g | (uint32_t)gm[g0 + g] << 16;
        if (!cnt) continue;
        memcpy(m->g.arm + m->off_list, tmp, (size_t)cnt * 4);
        int nth = cnt < QPU_N ? cnt : QPU_N, start = 0;
        uint32_t *u = (uint32_t *)(m->g.arm + m->off_unif_gl);
        for (int q = 0; q < nth; q++) {
            int c = cnt / nth + (q < cnt % nth);
            uint32_t v[16] = {0, (uint32_t)c, m->g.bus, m->g.bus + (uint32_t)m->off_am + q * 192u, 16u * K, qpu_x.bus,
                              (uint32_t)nb, m->g.bus + (uint32_t)m->off_f, (uint32_t)(nb + 1) * 64,
                              m->g.bus + (uint32_t)m->off_list + (uint32_t)start * 4u, 0};
            memcpy(u + q * 16, v, sizeof v);
            start += c;
        }
        double t1 = qpu_now();
        qpu_run_n(m, qpu_code_glam.bus, m->off_unif_gl, nth);
        double t2 = qpu_now();
        uint32_t res[12 * 48];
        memcpy(res, m->g.arm + m->off_am, (size_t)nth * 192);
        for (int q = 0; q < nth; q++)
            for (int l = 0; l < 16; l++) {
                int32_t k = (int32_t)res[q * 48 + l];
                uint32_t rw = res[q * 48 + 16 + l];
                if (res[q * 48 + 32 + l] >> 8) return 0;   /* a flagged row */
                if (rw == 0xffffffffu) continue;       /* no row of a chosen cluster in this lane */
                int row = (int)(rw & 0x3fffffffu) + m->r0;
                if (k > bk) { bk = k; br = row; ntop = 1; tie = (rw >> 30) & 1; }
                else if (k == bk) ntop++;
            }
        trun += t2 - t1; tread += qpu_now() - t2;
    }
    qpu_t_prep += tb - ta; qpu_t_run += trun; qpu_t_read += tread;
    qpu_calls++;
    if (br < 0 || ntop != 1 || tie) return 0;           /* not unique: q3pi's loop decides */
    *best = br;
    return 1;
}

/* Every matrix of the model, layers first, then the LM head, until GPU memory runs out. */
static int qpu_load_model(void) {   /* returns the LM-head rows in GPU memory */
    int up = 0, total = 0, stack = !getenv("Q3QPU_NOSTACK");
    {   /* reserve every part before any weight is read */
        sync();
        FILE *f = fopen("/proc/sys/vm/drop_caches", "w");
        if (f) { fputs("1", f); fclose(f); }
        f = fopen("/proc/sys/vm/compact_memory", "w");
        if (f) { fputs("1", f); fclose(f); }
        qpu_up_two = !getenv("Q3QPU_NOP2");
        for (int l = 0; l < NL; l++) {
            if (stack) {
                qpu_reserve(L[l].wq.rows + L[l].wk.rows + L[l].wv.rows, L[l].wq.cols);
                qpu_reserve(L[l].wg.rows + L[l].wu.rows, L[l].wg.cols);
            } else {
                const qmat_t *ms[5] = {&L[l].wq, &L[l].wk, &L[l].wv, &L[l].wg, &L[l].wu};
                for (int i = 0; i < 5; i++) qpu_reserve(ms[i]->rows, ms[i]->cols);
            }
            qpu_reserve(L[l].wo.rows, L[l].wo.cols);
            qpu_reserve(L[l].wd.rows, L[l].wd.cols);
        }
        qpu_up_two = 0;                   /* prompts do not run the head */
        for (int done = 0; done < LMH.rows; done += QPU_PART_ROWS)
            qpu_reserve(LMH.rows - done < QPU_PART_ROWS ? LMH.rows - done : QPU_PART_ROWS, LMH.cols);
        while (qpu_npre && qpu_pre[qpu_npre - 1].size == 0) qpu_npre--;
        qpu_use_pre = 1;
    }
    qpu_up_two = !getenv("Q3QPU_NOP2");
    for (int l = 0; l < NL; l++) {
        const qmat_t *qkv[3] = {&L[l].wq, &L[l].wk, &L[l].wv}, *gu[2] = {&L[l].wg, &L[l].wu};
        /* the matrices that read the same input, stacked: one launch, all 12 QPUs busy (E50k) */
        if (stack && qpu_upload_part_n(qkv, 3, 0, qkv[0]->rows + qkv[1]->rows + qkv[2]->rows)) up += 3;
        else if (!stack) for (int i = 0; i < 3; i++) up += qpu_upload(qkv[i]) == qkv[i]->rows;
        if (stack && qpu_upload_part_n(gu, 2, 0, gu[0]->rows + gu[1]->rows)) up += 2;
        else if (!stack) for (int i = 0; i < 2; i++) up += qpu_upload(gu[i]) == gu[i]->rows;
        up += qpu_upload(&L[l].wo) == L[l].wo.rows;
        up += qpu_upload(&L[l].wd) == L[l].wd.rows;
        total += 7;
    }
    qpu_up_two = 0;
    int head = qpu_upload(&LMH);
    qpu_use_pre = 0;
    for (int i = qpu_ipre; i < qpu_npre; i++) gbuf_free(&qpu_pre[i]);   /* reserved but unused */
    fprintf(stderr, "q3qpu: %d of %d layer matrices and %d of %d LM-head rows in GPU memory (%.1f MB, %s, %ld allocations retried)\n",
            up, total, head, LMH.rows, qpu_bytes / 1048576.0, qpu_nmats && qpu_mats[0].g.fd >= 0 ? "CMA" : "gpu_mem", qpu_retries);
    return head;
}
