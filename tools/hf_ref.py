#!/usr/bin/env python3
"""R1 check: compare q3lm exact logits with HF transformers fp32 logits.

usage: hf_ref.py [STRIDE] [MODEL_DIR] [DATA_DIR]   (default 8 ../model/gemma-3-270M-it data)
Reads DATA_DIR/eval.ids and DATA_DIR/q3_logits_s8.f32 (every STRIDE-th position,
from q3lm --make-ref --dump-logits FILE STRIDE). Prints the agreement statistics.
"""
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM

stride = int(sys.argv[1]) if len(sys.argv) > 1 else 8
mdir = sys.argv[2] if len(sys.argv) > 2 else "../model/gemma-3-270M-it"
ddir = sys.argv[3] if len(sys.argv) > 3 else "data"
import json
cfg = json.load(open(f"{mdir}/config.json"))
V = cfg.get("text_config", cfg)["vocab_size"]
ids = [int(x) for x in open(f"{ddir}/eval.ids").read().split()]
q3 = np.fromfile(f"{ddir}/q3_logits_s8.f32", dtype=np.float32).reshape(-1, V)

torch.set_num_threads(8)
model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32,
                                             attn_implementation="eager")
model.eval()
with torch.no_grad():
    logits = model(torch.tensor([ids])).logits[0].float().numpy()

pos = np.arange(0, len(ids) - 1, stride)[: q3.shape[0]]
hf = logits[pos]
diff = np.abs(hf - q3)
top1 = np.mean(hf.argmax(1) == q3.argmax(1))
def lsm(z):
    z = z.astype(np.float64); m = z.max(1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(1, keepdims=True))
lh, lq = lsm(hf), lsm(q3)
kl = (np.exp(lh) * (lh - lq)).sum(1)
nll = -lh[np.arange(len(pos)), np.array(ids)[pos + 1]]
print(f"positions compared: {len(pos)} (stride {stride}, up to {pos[-1]})")
print(f"logit max abs diff: {diff.max():.3e}   mean abs diff: {diff.mean():.3e}")
print(f"max abs diff in last 25% positions: {diff[3*len(pos)//4:].max():.3e}")
print(f"top1 agreement: {top1:.4f}   KL(hf||q3) mean {kl.mean():.3e} max {kl.max():.3e}")
print(f"HF ppl over sampled positions: {np.exp(nll.mean()):.4f}")
r1 = top1 >= 0.999 and diff.max() <= 1e-2
print("R1:", "PASS" if r1 else "FAIL")
