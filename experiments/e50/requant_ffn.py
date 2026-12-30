"""E55 L1 test: copy a .q3pi file with chosen matrix types re-quantized from the HF weights at fewer
bits, still in the Q8_0 container (values in [-L, L], d = amax / L, L = 2^(bits-1) - 1), to measure
the KL of 6/5/4-bit weights with q3pi --score before writing any packed format or kernel.
usage: requant_ffn.py IN.q3pi MODEL_DIR OUT.q3pi BITS TYPES   (TYPES: e.g. wg,wu,wd)
"""
import glob
import shutil
import sys

import numpy as np
from safetensors import safe_open
import torch  # the weights are bfloat16: read through torch, as make_q3pi.py does

src, mdir, out, bits, types = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5].split(',')
L = 2 ** (bits - 1) - 1
shutil.copyfile(src, out)
buf = np.memmap(out, dtype=np.uint8, mode='r+')
h = buf[4:52].view('<i4')
gemma, noqkn, untied = h[1] & 1, (h[1] >> 1) & 1, (h[1] >> 2) & 1
D, NL, NH, NKV, HD, FF, V = (int(v) for v in h[2:9])
QD, KVD = NH * HD, NKV * HD
off = 64


def take(n):
    global off
    a = (off + 63) & ~63
    off = a + n
    return a


take(V * 4); take(V * 4)
a = take(4)
nclu = int(buf[a:a + 4].view('<i4')[0])
off = a + 4 + (nclu + 1) * 4
take(nclu * D * 4)
take(V * (D // 32) * 34)
if untied:
    take(V * (D // 32) * 34)
take(D * 4)
files = {}
for f in sorted(glob.glob(f"{mdir}/*.safetensors")):
    with safe_open(f, "pt") as st:
        for k in st.keys():
            files[k] = f
names = {'wq': 'self_attn.q_proj', 'wk': 'self_attn.k_proj', 'wv': 'self_attn.v_proj', 'wo': 'self_attn.o_proj',
         'wg': 'mlp.gate_proj', 'wu': 'mlp.up_proj', 'wd': 'mlp.down_proj'}
done = 0
for l in range(NL):
    for _ in range(4 if gemma else 2):
        take(D * 4)
    if not noqkn:
        take(HD * 4); take(HD * 4)
    for name, (r, k) in [('wq', (QD, D)), ('wk', (KVD, D)), ('wv', (KVD, D)), ('wo', (D, QD)),
                         ('wg', (FF, D)), ('wu', (FF, D)), ('wd', (D, FF))]:
        a = take(r * (k // 32) * 34)
        if name not in types:
            continue
        key = f"model.layers.{l}.{names[name]}.weight"
        if key not in files:
            key = "model.language_model.layers." + key[len("model.layers."):]
        with safe_open(files[key], "pt") as st:
            m = st.get_tensor(key).float().numpy()
        b = m.reshape(r, k // 32, 32)
        d = np.abs(b).max(axis=2) / np.float32(L)
        inv = np.where(d > 0, np.float32(1.0) / np.where(d > 0, d, 1), np.float32(0.0)).astype(np.float32)
        q = np.clip(np.round(b * inv[..., None]), -L, L).astype(np.int8)
        rec = np.zeros((r, k // 32), dtype=[("d", "<f2"), ("q", "i1", 32)])
        rec["d"] = d.astype(np.float16)
        rec["q"] = q
        buf[a:a + r * (k // 32) * 34] = np.frombuffer(rec.tobytes(), dtype=np.uint8)
        done += 1
buf.flush()
print(f"{out}: {done} matrices at {bits} bits ({', '.join(types)})")
