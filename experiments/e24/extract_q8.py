# Extract one Q8_0 matrix from a .q3pi file (offsets as pi/q3pi.c load()).
# usage: extract_q8.py FILE.q3pi LAYER NAME OUT.bin  (NAME: wq wk wv wo wg wu wd)
import sys, struct, numpy as np
path, layer, name, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
b = np.memmap(path, dtype=np.uint8, mode="r")
assert bytes(b[:4]) == b"Q3PI"
h = struct.unpack("<12i", bytes(b[4:52]))
GEMMA, D, NL, NH, NKV, HD, FF, V = h[1:9]
QD, KVD = NH * HD, NKV * HD
p = 64
def take(n):
    global p
    p = (p + 63) & ~63; a = p; p += n; return a
take(V * 4); take(V * 4)
cs = take(4); nclu = struct.unpack("<i", bytes(b[cs:cs + 4]))[0]
p = cs + 4 + (nclu + 1) * 4
take(nclu * D * 4)
q = lambda r, c: (take(r * (c // 32) * 34), r, c)
q(V, D); take(D * 4)
for l in range(NL):
    take(D * 4); take(D * 4)
    if GEMMA: take(D * 4); take(D * 4)
    take(HD * 4); take(HD * 4)
    m = dict(wq=q(QD, D), wk=q(KVD, D), wv=q(KVD, D), wo=q(D, QD), wg=q(FF, D), wu=q(FF, D), wd=q(D, FF))
    if l == layer:
        a, r, c = m[name]
        raw = np.array(b[a:a + r * (c // 32) * 34])
        open(out, "wb").write(struct.pack("<ii", r, c) + raw.tobytes())
        blk = raw.reshape(r, c // 32, 34)
        w = blk[:, :, 2:].view(np.int8)
        print(f"{name} layer {l}: {r}x{c}, {raw.size} bytes, zero weights {np.mean(w == 0) * 100:.2f} %, |w|<=1 {np.mean(np.abs(w) <= 1) * 100:.2f} %, powers of two {np.mean(np.isin(np.abs(w), [1,2,4,8,16,32,64])) * 100:.1f} %")
        break
