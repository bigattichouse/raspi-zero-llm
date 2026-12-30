/* E52: exact_row (pi/q3pi.c) on 200,000 generated rows; check the output with exact_row_check.py. */
#define main q3pi_main
#include "q3pi.c"
#undef main
static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
int main(void) {
    h2f_init();
    FILE *f = fopen(getenv("OUT"), "wb");
    int ncases = 200000;
    for (int c = 0; c < ncases; c++) {
        int nb = 1 + rnd() % 64, kind = rnd() % 10;
        static uint8_t row[64 * 34];
        static int8_t xq[64 * 32];
        static float xd[64];
        for (int b = 0; b < nb; b++) {
            uint16_t h;
            int r = rnd() % 100;
            if (r < 3) h = rnd() & 0x83ff;                          /* subnormal or zero */
            else if (kind == 7) h = (rnd() & 0x8000) | ((1 + rnd() % 30) << 10) | (rnd() & 1023);  /* wide range */
            else h = (rnd() & 0x8000) | ((8 + rnd() % 6) << 10) | (rnd() & 1023);   /* Gemma-like 2^-7 .. 2^-2 */
            memcpy(row + b * 34, &h, 2);
            for (int i = 0; i < 32; i++) row[b * 34 + 2 + i] = (uint8_t)rnd();
            for (int i = 0; i < 32; i++) xq[b * 32 + i] = (int8_t)(kind == 8 ? (rnd() % 2 ? 127 : -127) : (int)(rnd() % 255) - 127);
            float v = (float)((rnd() % 1000000) + 1) * 1e-6f * (float)(1 << (rnd() % 8)) / 64.0f;
            uint32_t u; memcpy(&u, &v, 4);
            if (kind != 9) u = (u + 0x1000u) & 0xffffe000u;           /* fp16 precision, as quant_act */
            if (rnd() % 50 == 0) u = 0;                               /* an all-zero activation block */
            if (kind == 6 && rnd() % 4 == 0) u = (uint32_t)(rnd() % 0x800000);  /* subnormal xd */
            if (kind == 5 && rnd() % 8 == 0) u = ((uint32_t)(200 + rnd() % 50) << 23) | (u & 0x7fe000);  /* huge */
            memcpy(&xd[b], &u, 4);
        }
        float y = exact_row(row, nb, xq, xd);
        fwrite(&nb, 4, 1, f); fwrite(row, 34, nb, f); fwrite(xq, 32, nb, f); fwrite(xd, 4, nb, f); fwrite(&y, 4, 1, f);
    }
    fclose(f);
    return 0;
}
