#!/usr/bin/env python3
"""Hit rates of range tables on real activation-function inputs.

Hooks the MLP activation (GELU in gemma, SiLU in qwen) and reports the share of
inputs inside |x| <= R for several R, and percentiles of |x|.
usage: act_hit_rates.py MODEL_DIR DATA_DIR TOKENS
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
vals = []
for layer in model.model.layers:
    layer.mlp.act_fn.register_forward_hook(lambda m, i, o: vals.append(i[0].detach().abs().flatten()))
with torch.no_grad():
    model(torch.tensor([ids]))
a = torch.cat(vals).numpy()
res = {"model": mdir.split("/")[-1], "n": int(a.size)}
for r in (1, 2, 4, 8, 16):
    res[f"in_abs_le_{r}"] = float((a <= r).mean())
for q in (50, 99, 99.9, 99.99):
    res[f"p{q}_abs"] = float(np.percentile(a, q))
res["max_abs"] = float(a.max())
print(json.dumps(res))
