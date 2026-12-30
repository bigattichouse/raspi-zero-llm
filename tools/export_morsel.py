#!/usr/bin/env python3
"""Export a morsel-gemma training checkpoint (../morsel runs/NAME/checkpoint.pt) as a model folder
that make_q3pi.py reads.

usage: export_morsel.py CONVERTED_MODEL_DIR CHECKPOINT OUT_DIR [HEAD_SCALE]

morsel's forward pass (scripts/train_morse_gemma.py, Interface):
  h = norm2(body(inputs_embeds = embed[ids]))      body = Gemma3TextModel, its own final norm included
  scores = head(F.normalize(h) * head_scale)
Written: model.layers.*, model.norm.weight (the body's final norm), model.embed_tokens.weight (the
symbol embedding; morsel does not scale it by sqrt(D)), model.unit_norm.weight (norm2),
lm_head.weight (the 4-way head), config.json (untied) and morse.json {"head_scale": ...}.
"""
import sys, os, json
import torch
from safetensors.torch import save_file

src, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
head_scale = float(sys.argv[4]) if len(sys.argv) > 4 else 8.0
c = torch.load(ckpt, map_location="cpu", weights_only=False)
b = c["body"]
T = {"model." + k[len("body."):]: v for k, v in b.items()
     if k.startswith("body.") and k != "body.embed_tokens.weight"}
T["model.unit_norm.weight"] = b["norm.weight"]
T["model.embed_tokens.weight"] = c["embed"]
T["lm_head.weight"] = c["head"]
T = {k: v.float().contiguous() for k, v in T.items()}
os.makedirs(out, exist_ok=True)
save_file(T, os.path.join(out, "model.safetensors"))
cfg = json.load(open(os.path.join(src, "config.json")))
cfg["tie_word_embeddings"] = False
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
json.dump({"head_scale": head_scale, "step": c["step"], "checkpoint": os.path.abspath(ckpt)},
          open(os.path.join(out, "morse.json"), "w"), indent=1)
print(f"wrote {out}: {len(T)} tensors, step {c['step']}, head_scale {head_scale}")
