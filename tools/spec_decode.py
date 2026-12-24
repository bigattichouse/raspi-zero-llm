#!/usr/bin/env python3
"""Speculative decoding analysis (E19): draft acceptance and the bandwidth-bound speedup.

Greedy speculative decoding accepts a drafted token when it equals the target's
greedy token at that position. Teacher-forced on the target's own text, the
acceptance rate alpha is the share of positions where draft argmax == target argmax.
With i.i.d. acceptance and K drafted tokens, one verify step yields
E = (1 - alpha^(K+1)) / (1 - alpha) tokens and reads B_target + K * B_draft bytes.
Prompt lookup (a draft with no model): at each position, find the latest earlier
occurrence of the last N tokens and propose the token that followed it.
usage: spec_decode.py TARGET_DIR DRAFT_DIR DATA_DIR TOKENS B_TARGET_MB B_DRAFT_MB
"""
import sys, json
import numpy as np
import torch
from transformers import AutoModelForCausalLM

tdir, ddir, data, ntok, bt, bd = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
torch.set_num_threads(8)
ids = [int(x) for x in open(f"{data}/eval.ids").read().split()][:ntok]
x = torch.tensor([ids])
def argmax_of(d):
    m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32); m.eval()
    with torch.no_grad():
        return m(x).logits[0].argmax(-1).numpy()
at, ad = argmax_of(tdir), argmax_of(ddir)
alpha = float((at == ad).mean())
res = {"target": tdir.split("/")[-1], "draft": ddir.split("/")[-1], "tokens": len(ids), "alpha_model_draft": alpha}
for K in (1, 2, 3, 4, 6, 8):
    E = (1 - alpha ** (K + 1)) / (1 - alpha)
    res[f"K{K}_tokens_per_step"] = E
    res[f"K{K}_speedup_bandwidth"] = E * bt / (bt + K * bd)
# prompt lookup: N-gram match against the text so far; accept if the proposal equals the target's greedy token
for N in (1, 2, 3):
    hit = acc = 0
    last = {}
    for t in range(len(ids) - 1):
        if t + 1 >= N:
            key = tuple(ids[t + 1 - N:t + 1])
            if key in last:
                hit += 1
                acc += int(ids[last[key] + 1] == at[t])
            last[key] = t
    res[f"lookup_N{N}_proposal_rate"] = hit / (len(ids) - 1)
    res[f"lookup_N{N}_accepted_rate"] = acc / (len(ids) - 1)
    res[f"lookup_N{N}_accept_given_proposal"] = acc / hit if hit else 0
print(json.dumps(res))
