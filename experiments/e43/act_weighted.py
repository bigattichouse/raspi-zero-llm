# E43b, second statistic: q4_0 output error weighted by the activations each input column sees
# (the AWQ/GPTQ idea): awerr = sum_j colerr2_j * E[x_j^2]; relout = awerr / sum_j colw2_j * E[x_j^2];
# relres = awerr / E[|residual|^2] at the layer's input (the stream the error is added to).
import json, glob, sys
import numpy as np
from safetensors import safe_open

mdir, act_f = "../model/Qwen3-1.7B", "experiments/e43/actstat_q17.f64"
D, QD, FF, NL = 2048, 2048, 6144, 28
a = np.fromfile(act_f, dtype=np.float64)
n = a[-1]; a = a[:-1].reshape(-1)
dims = [D, QD, D, FF, D]
act, p = {}, 0
for l in range(NL):
    for k in range(5):
        act[(l, k)] = a[p:p + dims[k]] / n; p += dims[k]
INP = {"q": 0, "k": 0, "v": 0, "o": 1, "gate": 2, "up": 2, "down": 3}
TYPES = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
         "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}

def q4(w):
    b = w.reshape(-1, 32)
    idx = np.abs(b).argmax(1); mx = b[np.arange(len(b)), idx]
    d = (mx / -8.0).astype(np.float16).astype(np.float32)
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1), 0)
    q = np.clip(np.floor(b * inv[:, None] + 8.5), 0, 15) - 8
    return (q * d[:, None]).reshape(w.shape)

st = {}
for f in sorted(glob.glob(f"{mdir}/*.safetensors")):
    with safe_open(f, "pt") as h:
        for key in h.keys():
            for t, suf in TYPES.items():
                if key.startswith("model.layers.") and key.endswith(suf + ".weight"):
                    l = int(key.split(".")[2])
                    w = h.get_tensor(key).float().numpy()
                    e = w - q4(w)
                    x2 = act[(l, INP[t])]
                    st[(l, t)] = dict(aw=float(((e ** 2).sum(0) * x2).sum()), sig=float(((w ** 2).sum(0) * x2).sum()), res=float(act[(l, 4)].sum()))

scan = {}
for line in open("experiments/e22/scan.txt"):
    k, j = line.split(" ", 1); scan[k] = json.loads(j)["kl_mean"]
base = scan["q8"]
def spearman(x, y):
    return float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])
res = {}
for group, names, sel in (("layers", [f"L{l}" for l in range(NL)], lambda n, k: k[0] == int(n[1:])),
                          ("types", [f"T{t}" for t in TYPES], lambda n, k: k[1] == n[1:])):
    meas = np.array([scan[n] - base for n in names])
    aw = np.array([sum(v["aw"] for k, v in st.items() if sel(n, k)) for n in names])
    rel = np.array([sum(v["aw"] for k, v in st.items() if sel(n, k)) / sum(v["sig"] for k, v in st.items() if sel(n, k)) for n in names])
    rr = np.array([sum(v["aw"] / v["res"] for k, v in st.items() if sel(n, k)) for n in names])
    res[group] = dict(awerr=spearman(aw, meas), relout=spearman(rel, meas), relres=spearman(rr, meas))
    print(f"{group}: Spearman rho  awerr {res[group]['awerr']:+.2f}   relout {res[group]['relout']:+.2f}   relres {res[group]['relres']:+.2f}")
    if group == "layers":
        sub = slice(0, NL - 1)
        res[group]["relres_noL27"] = spearman(rr[sub], meas[sub])
        print(f"  without L27: awerr {spearman(aw[sub], meas[sub]):+.2f}   relout {spearman(rel[sub], meas[sub]):+.2f}   relres {res[group]['relres_noL27']:+.2f}")
        print("  residual E|x|^2 by layer:", ", ".join(f"{act[(l, 4)].sum():.0f}" for l in range(NL)))
    else:
        for nm, m, x, r, q in zip(names, meas, aw, rel, rr):
            print(f"  {nm:6s} measured {m:.2e}  awerr {x:.3e}  relout {r:.3e}  relres {q:.3e}")
json.dump(res, open("experiments/e43/act_weighted.json", "w"), indent=1)
