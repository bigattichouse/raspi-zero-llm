#!/usr/bin/env python3
"""Histograms of int8 codes (block-32, Q8_0 style) of weights and matmul inputs,
and the coverage of a "common pair" product ROM.

For each model: hook every nn.Linear, run the first TOKENS eval tokens, quantize
inputs and weights in blocks of 32 (scale = amax/127), and count codes. A MAC
multiplies one activation code by one weight code; with the activation and weight
of a MAC independent, the pair frequency is p_a(i) * p_w(j). Reported: how many
distinct pairs cover 90 / 99 / 99.9 % of the MACs, and the share that a K x K ROM
of the most common codes covers.
usage: code_histograms.py MODEL_DIR DATA_DIR TOKENS
"""
import sys, json
import numpy as np
import torch
from transformers import AutoModelForCausalLM

mdir, ddir, ntok = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(4)
model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32)
model.eval()
ids = [int(x) for x in open(f"{ddir}/eval.ids").read().split()][:ntok]

def codes(t):
    t = t.reshape(-1, 32)
    s = t.abs().amax(1, keepdim=True) / 127.0
    s[s == 0] = 1
    return torch.round(t / s).clamp(-127, 127).to(torch.int64).flatten()

hw = torch.zeros(255, dtype=torch.float64)    # weight codes, weighted by MAC count
ha = torch.zeros(255, dtype=torch.float64)    # activation codes, weighted by MAC count
def hook(mod, inp, out):
    x = inp[0].detach().reshape(-1, mod.in_features)
    ha.add_(torch.bincount(codes(x) + 127, minlength=255).double() * mod.out_features)
for m in model.modules():
    if isinstance(m, torch.nn.Linear) and m.in_features % 32 == 0:
        m.register_forward_hook(hook)
        hw.add_(torch.bincount(codes(m.weight.detach()) + 127, minlength=255).double() * ntok)
with torch.no_grad():
    model(torch.tensor([ids]))

pa, pw = (ha / ha.sum()).numpy(), (hw / hw.sum()).numpy()
pairs = np.sort(np.outer(pa, pw).ravel())[::-1]
cum = np.cumsum(pairs)
res = {"model": mdir.split("/")[-1], "tokens": ntok,
       "p_zero_act": float(pa[127]), "p_zero_w": float(pw[127]),
       "act_codes_99pct": int(np.searchsorted(np.cumsum(np.sort(pa)[::-1]), 0.99) + 1),
       "w_codes_99pct": int(np.searchsorted(np.cumsum(np.sort(pw)[::-1]), 0.99) + 1)}
for q in (0.9, 0.99, 0.999):
    res[f"pairs_for_{q}"] = int(np.searchsorted(cum, q) + 1)
for k in (16, 32, 64):   # K x K ROM: the K most common activation codes x the K most common weight codes
    ia, iw = np.argsort(pa)[::-1][:k], np.argsort(pw)[::-1][:k]
    res[f"rom_{k}x{k}_coverage"] = float(pa[ia].sum() * pw[iw].sum())
print(json.dumps(res))
