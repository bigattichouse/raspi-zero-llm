#!/usr/bin/env python3
"""Prototype: a "mipmap" of the LM head (E14b).

Compile once: SVD of the LM-head rows E (V x D); keep the top r right singular
vectors P (D x r), the projected rows Er = E P (V x r), and each row's residual
norm |e - Er P^T|. Per hidden state h:
  coarse = Er (P^T h)               (V x r work: r/D of the full LM head)
  top K rows by coarse -> exact logits (K x D work)
  tail rows: coarse + 0.5 |e_res|^2 |h_res|^2 / (D - r)
             (if the residual dot product is noise with that variance, this
              makes the expected e^(logit) right: an unbiased cluster mass)
Reports KL and top-1 against the full softmax, and the probability mass inside
the K exact rows (what truncated sampling keeps).
usage: vocab_mip.py MODEL_DIR DATA_DIR TOKENS
"""
import sys, json
import numpy as np
import torch
from transformers import AutoModelForCausalLM

mdir, ddir, ntok = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(8)
model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32)
model.eval()
ids = [int(x) for x in open(f"{ddir}/eval.ids").read().split()][:ntok]
H = []
model.lm_head.register_forward_hook(lambda m, i, o: H.append(i[0].detach()[0]))
with torch.no_grad():
    model(torch.tensor([ids]))
H = H[0]
E = model.lm_head.weight.detach()
V, D = E.shape
_, S, Vt = torch.linalg.svd(E, full_matrices=False)       # E = U S Vt
res = {"model": mdir.split("/")[-1], "V": V, "D": D, "tokens": ntok}
for r in (32, 64, 128):
    P = Vt[:r].T                                           # D x r
    Er = E @ P                                             # V x r
    eres2 = ((E - Er @ P.T) ** 2).sum(1)                   # V
    for K in (256, 1024, 4096):
        kls, kls_raw, t1, cap = [], [], [], []
        for t in range(H.shape[0] - 1):
            h = H[t]
            full = E @ h
            hr = P.T @ h
            hres2 = float((h - P @ hr).pow(2).sum())
            coarse = Er @ hr
            tail = coarse + 0.5 * eres2 * hres2 / (D - r)
            top = torch.topk(coarse, K).indices
            m = torch.zeros(V, dtype=torch.bool); m[top] = True
            p = torch.softmax(full.double(), 0)
            lp = torch.log(p)
            for est, acc in ((tail, kls), (coarse, kls_raw)):
                q = torch.where(m, full, est)
                lq = torch.log_softmax(q.double(), 0)
                acc.append(float((p * (lp - lq)).sum()))
            t1.append(int(full.argmax() == torch.where(m, full, tail).argmax()))
            cap.append(float(p[m].sum()))
        key = f"r{r}_K{K}"
        res[key + "_cost_frac"] = (V * r + K * D) / (V * D)
        res[key + "_kl"] = float(np.mean(kls))
        res[key + "_kl_coarse_tail"] = float(np.mean(kls_raw))
        res[key + "_top1"] = float(np.mean(t1))
        res[key + "_captured"] = float(np.mean(cap))
        res[key + "_captured_p10"] = float(np.percentile(cap, 10))
print(json.dumps(res))
