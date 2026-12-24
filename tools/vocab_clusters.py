#!/usr/bin/env python3
"""Compile the vocabulary clusters for the culled LM head (the "BSP compile").

k-means (Euclidean, 12 iterations, seed 0) over the LM-head rows; writes
OUT: int32 C, int32 V, int32 D, then float32 centroids [C x D], then int32
cluster id for each row [V]. The engine (Q3_lmcull) reads it.
usage: vocab_clusters.py MODEL_DIR OUT C
"""
import sys, struct
import torch
from safetensors import safe_open
import glob, json

mdir, out, C = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.manual_seed(0)
torch.set_num_threads(8)
cfg = json.load(open(f"{mdir}/config.json"))
tied = cfg.get("tie_word_embeddings", True)
E = None
for f in sorted(glob.glob(f"{mdir}/*.safetensors")):
    with safe_open(f, "pt") as st:
        keys = list(st.keys())
        name = "lm_head.weight" if (not tied and "lm_head.weight" in keys) else "model.embed_tokens.weight"
        if name in keys:
            E = st.get_tensor(name).float()
V, D = E.shape
cent = E[torch.randperm(V)[:C]].clone()
for it in range(12):
    assign = torch.empty(V, dtype=torch.long)
    for s in range(0, V, 32768):
        assign[s:s + 32768] = (E[s:s + 32768] @ cent.T - 0.5 * (cent * cent).sum(1)).argmax(1)
    cnt = torch.bincount(assign, minlength=C).clamp(min=1).unsqueeze(1).float()
    cent = torch.zeros(C, D).index_add_(0, assign, E) / cnt
with open(out, "wb") as f:
    f.write(struct.pack("<iii", C, V, D))
    f.write(cent.numpy().astype("float32").tobytes())
    f.write(assign.numpy().astype("int32").tobytes())
print(f"wrote {out}: C={C} V={V} D={D}, sizes min {int(cnt.min())} max {int(cnt.max())}")
