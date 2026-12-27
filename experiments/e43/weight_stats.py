# E43b: does a statistic of the weights alone predict which parts tolerate 4 bits?
# Compares weight statistics with the measured E22 scan (Qwen3-1.7B, one selector at q4_0, the rest q8_0).
import json, glob, sys
import numpy as np
from safetensors import safe_open

mdir = "../model/Qwen3-1.7B"
scan = {}
for l in open("experiments/e22/scan.txt"):
    k, j = l.split(" ", 1)
    scan[k] = json.loads(j)["kl_mean"]
base = scan["q8"]
TYPES = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
         "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}

def q4_err(w):
    b = w.reshape(-1, 32)
    idx = np.abs(b).argmax(1)
    mx = b[np.arange(len(b)), idx]
    d = (mx / -8.0).astype(np.float16).astype(np.float32)
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1), 0)
    q = np.clip(np.floor(b * inv[:, None] + 8.5), 0, 15) - 8
    return float(((b - q * d[:, None]) ** 2).sum())

def kurt(w):
    x = w - w.mean(1, keepdims=True)
    v = (x ** 2).mean(1)
    return float(np.mean((x ** 4).mean(1) / np.maximum(v, 1e-30) ** 2 - 3))

stats = {}   # (layer, type) -> dict
files = sorted(glob.glob(f"{mdir}/*.safetensors"))
for f in files:
    with safe_open(f, "pt") as st:
        for key in st.keys():
            if not key.startswith("model.layers."):
                continue
            for t, suf in TYPES.items():
                if key.endswith(suf + ".weight"):
                    l = int(key.split(".")[2])
                    w = st.get_tensor(key).float().numpy()
                    stats[(l, t)] = dict(err2=q4_err(w), w2=float((w ** 2).sum()), kurt=kurt(w), nw=w.size)
    print("read", f, file=sys.stderr)

def agg(sel):
    s = [v for k, v in stats.items() if sel(k)]
    e, w2 = sum(x["err2"] for x in s), sum(x["w2"] for x in s)
    return dict(err2=e, relerr=e / w2, kurt=np.mean([x["kurt"] for x in s]), nw=sum(x["nw"] for x in s))

def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])

out = {}
for group, sels in (("layers", {f"L{l}": (lambda k, l=l: k[0] == l) for l in range(28)}),
                    ("types", {f"T{t}": (lambda k, t=t: k[1] == t) for t in TYPES})):
    names = list(sels)
    meas = np.array([scan[n] - base for n in names])
    A = {n: agg(sels[n]) for n in names}
    out[group] = {}
    print(f"\n{group}: Spearman rho of each statistic against the measured extra KL ({len(names)} selectors)")
    for s in ("err2", "relerr", "kurt", "nw"):
        rho = spearman(np.array([A[n][s] for n in names]), meas)
        out[group][s] = rho
        print(f"  {s:7s} rho = {rho:+.2f}")
    print("  measured extra KL:", ", ".join(f"{n} {m:.1e}" for n, m in zip(names, meas)))
json.dump(out, open("experiments/e43/weight_stats.json", "w"), indent=1)
