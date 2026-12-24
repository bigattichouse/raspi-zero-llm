#!/usr/bin/env python3
"""Prototype: a "BSP / PVS" for the LM head (E14).

Compile once: k-means clusters over the LM-head rows; each cluster keeps its
centroid mu and radius r = max |e - mu|. Then for each hidden state h:
  bound(c) = mu_c . h + r_c |h|  >=  e . h for every row e in cluster c.

Strategies (measured against the full softmax of the same h):
  exact  : visit clusters by bound, best first; stop when the tail mass that
           the unvisited clusters can still add is <= EPS of the visited mass.
           Top-1 is exact; unvisited rows get the centroid estimate mu . h.
  budget : score the rows of the best clusters by centroid score until a fixed
           share of the vocabulary is scored; unvisited rows get mu . h.
usage: vocab_tree.py MODEL_DIR DATA_DIR TOKENS CLUSTERS
Writes one JSON line to stdout.
"""
import sys, json, math
import numpy as np
import torch
from transformers import AutoModelForCausalLM

mdir, ddir, ntok, C = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
torch.manual_seed(0)
torch.set_num_threads(8)
model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32)
model.eval()
ids = [int(x) for x in open(f"{ddir}/eval.ids").read().split()][:ntok]

H = []
model.lm_head.register_forward_hook(lambda m, i, o: H.append(i[0].detach()[0]))
with torch.no_grad():
    model(torch.tensor([ids]))
H = H[0]                                   # [T, D] hidden states entering the LM head
E = model.lm_head.weight.detach()          # [V, D]
V, D = E.shape

# ---- compile: k-means, 12 iterations (SPHERICAL=1: on unit directions) ----
import os
SPH = os.environ.get("SPHERICAL") == "1"
Ek = torch.nn.functional.normalize(E, dim=1) if SPH else E
cent = Ek[torch.randperm(V)[:C]].clone()
for it in range(12):
    # nearest centroid: argmin |e|^2 - 2 e.mu + |mu|^2 = argmax e.mu - |mu|^2/2
    assign = torch.empty(V, dtype=torch.long)
    for s in range(0, V, 32768):
        assign[s:s + 32768] = (Ek[s:s + 32768] @ cent.T - 0.5 * (cent * cent).sum(1)).argmax(1)
    cnt = torch.bincount(assign, minlength=C).clamp(min=1).unsqueeze(1).float()
    cent = torch.zeros(C, D).index_add_(0, assign, Ek) / cnt
    if SPH:
        cent = torch.nn.functional.normalize(cent, dim=1)
# centroids of the raw rows (for scores, radius, variance)
cnt = torch.bincount(assign, minlength=C).clamp(min=1).unsqueeze(1).float()
cent = torch.zeros(C, D).index_add_(0, assign, E) / cnt
rad = torch.zeros(C).scatter_reduce_(0, assign, (E - cent[assign]).norm(dim=1), reduce="amax")
# Diagonal variance of each cluster: if e = mu + noise with variance var, then
# sum_rows e^(e.h) ~= n e^(mu.h + 0.5 sum_d var_d h_d^2): a calibrated tail mass.
var = torch.zeros(C, D).index_add_(0, assign, (E - cent[assign]) ** 2) / torch.bincount(assign, minlength=C).clamp(min=1).unsqueeze(1).float()
size = torch.bincount(assign, minlength=C)
order = torch.argsort(assign)               # rows grouped by cluster
start = torch.zeros(C + 1, dtype=torch.long)
start[1:] = torch.cumsum(size, 0)

def kl_top1(full, approx):
    lp, lq = torch.log_softmax(full.double(), 0), torch.log_softmax(approx.double(), 0)
    return float((lp.exp() * (lp - lq)).sum()), int(full.argmax() == approx.argmax())

EPS = 1e-4
budgets = [0.01, 0.02, 0.05, 0.10, 0.20]
gbud = {b: ([], [], []) for b in budgets}   # gaussian-tail KL, top1, captured mass
res = {"model": mdir.split("/")[-1], "V": V, "D": D, "clusters": C, "tokens": ntok, "spherical": SPH,
       "radius_over_mean_norm": float(rad.mean() / E.norm(dim=1).mean())}
ex_frac, ex_kl, ex_top1 = [], [], []
bud = {b: ([], []) for b in budgets}
with torch.no_grad():
    for t in range(H.shape[0] - 1):
        h = H[t]
        full = E @ h
        cs = cent @ h
        est = cs[assign]                                 # centroid estimate for every row
        gest = (cs + 0.5 * (var @ (h * h)))[assign]      # Gaussian estimate: calibrated cluster mass
        hn = float(h.norm())
        ub = cs + rad * hn
        # exact mode, vectorized: visit clusters by bound (best first). After k
        # clusters, stop when sum_{j>k} n_j e^(ub_j) <= EPS * sum_{j<=k} sum_rows e^(logit)
        # (both relative to the same reference G, so the test is the same).
        G = float(full.max())
        S = torch.zeros(C, dtype=torch.float64).index_add_(0, assign, torch.exp((full - G).double()))
        ordc = torch.argsort(ub, descending=True)
        z = torch.cumsum(S[ordc], 0)
        tail_all = size[ordc].double() * torch.exp((ub[ordc] - G).double())
        tail = torch.flip(torch.cumsum(torch.flip(tail_all, [0]), 0), [0])   # sum over j >= k
        tail_after = torch.cat([tail[1:], torch.zeros(1, dtype=torch.float64)])
        k = int(torch.nonzero(tail_after <= EPS * z)[0, 0])
        vis = torch.zeros(C, dtype=torch.bool)
        vis[ordc[:k + 1]] = True
        rowmask = vis[assign]
        approx = torch.where(rowmask, full, est)
        k1, a1 = kl_top1(full, approx)
        ex_frac.append(float(rowmask.float().mean())); ex_kl.append(k1); ex_top1.append(a1)
        # budget mode: the best clusters by centroid score until the share is reached
        ordb = torch.argsort(cs, descending=True)
        cum = torch.cumsum(size[ordb], 0)
        for bb in budgets:
            nb = int(torch.searchsorted(cum, torch.tensor(int(bb * V))).item()) + 1
            selc = torch.zeros(C, dtype=torch.bool)
            selc[ordb[:nb]] = True
            rm = selc[assign]
            approx = torch.where(rm, full, est)
            kk, aa = kl_top1(full, approx)
            bud[bb][0].append(kk); bud[bb][1].append(aa)
            approx = torch.where(rm, full, gest)
            kk, aa = kl_top1(full, approx)
            p = torch.softmax(full.double(), 0)
            gbud[bb][0].append(kk); gbud[bb][1].append(aa); gbud[bb][2].append(float(p[rm].sum()))
res["exact_mean_frac_scored"] = float(np.mean(ex_frac))
res["exact_p90_frac_scored"] = float(np.percentile(ex_frac, 90))
res["exact_kl_mean"] = float(np.mean(ex_kl))
res["exact_top1"] = float(np.mean(ex_top1))
for b in budgets:
    res[f"budget_{int(b * 100)}pct_kl_mean"] = float(np.mean(bud[b][0]))
    res[f"budget_{int(b * 100)}pct_top1"] = float(np.mean(bud[b][1]))
for b in budgets:
    res[f"gauss_{int(b * 100)}pct_kl_mean"] = float(np.mean(gbud[b][0]))
    res[f"gauss_{int(b * 100)}pct_top1"] = float(np.mean(gbud[b][1]))
    res[f"captured_mass_{int(b * 100)}pct"] = float(np.mean(gbud[b][2]))
    res[f"captured_mass_{int(b * 100)}pct_p10"] = float(np.percentile(gbud[b][2], 10))
print(json.dumps(res))
