#!/usr/bin/env python3
"""Write a q3pi deployment file: Q8_0 weights, vocabulary in cluster order.

usage: make_q3pi.py MODEL_DIR CLUSTERS_BIN OUT      (CLUSTERS_BIN "-": one cluster, for a tiny vocabulary)

A folder with morse.json (tools/export_morsel.py) is a morsel model: header flag bit 3, the head
scale folded into the head, the second norm (model.unit_norm.weight) after the final norm.

Layout (little endian, every section aligned to 64 bytes):
  header  : magic "Q3PI", version 1, then int32 fields (see HDR below) and float32
            rope_local, rope_global, attn_scale
  vocab   : int32 tok_of[V] (sorted position -> token), int32 pos_of[V] (token -> position),
            int32 nclu, int32 cstart[nclu + 1], float32 centroids[nclu x D]
  tensors : in a fixed order (see the engine); a matrix [rows x cols] is stored as
            rows x (cols / 32) blocks of {fp16 scale, int8 q[32]} (34 bytes, ggml Q8_0);
            a norm vector is float32[n], already (1 + w) for gemma3.
Q8_0 rounding is the same as the q3lm engine: d = amax / 127, q = round(x / d)
computed as round(x * (1/d)) in float32, scale stored as fp16.
"""
import sys, os, json, glob, struct
import numpy as np
import torch
from safetensors import safe_open

mdir, cluf, out = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.load(open(f"{mdir}/config.json"))
t = cfg.get("text_config", cfg)
gemma = "gemma3" in json.dumps(cfg)
llama = cfg.get("model_type") == "llama"   # qwen3 without q/k norm (MiniCPM5)
D, NL, NH, NKV, HD, FF, V = (t["hidden_size"], t["num_hidden_layers"], t["num_attention_heads"],
                             t["num_key_value_heads"], t["head_dim"], t["intermediate_size"], t["vocab_size"])
tied = t.get("tie_word_embeddings", cfg.get("tie_word_embeddings", True))
morse = json.load(open(f"{mdir}/morse.json")) if os.path.exists(f"{mdir}/morse.json") else None

W = {}
for f in sorted(glob.glob(f"{mdir}/*.safetensors")):
    with safe_open(f, "pt") as st:
        for k in st.keys():
            W[k] = (f, k)
def get(name):
    f, k = W[name]
    with safe_open(f, "pt") as st:
        return st.get_tensor(k).float().numpy()

def q8_0(m):
    m = np.ascontiguousarray(m, dtype=np.float32)
    rows, cols = m.shape
    assert cols % 32 == 0
    b = m.reshape(rows, cols // 32, 32)
    d = np.abs(b).max(axis=2) / np.float32(127.0)
    inv = np.where(d > 0, np.float32(1.0) / np.where(d > 0, d, 1), np.float32(0.0)).astype(np.float32)
    q = np.round(b * inv[..., None]).astype(np.int8)
    rec = np.zeros((rows, cols // 32), dtype=[("d", "<f2"), ("q", "i1", 32)])
    rec["d"] = d.astype(np.float16)
    rec["q"] = q
    return rec.tobytes()

def norm(name):
    v = get(name).astype(np.float32)
    return ((1.0 + v) if gemma else v).astype(np.float32).tobytes()

# vocabulary order from the clusters: rows grouped by cluster
if cluf == "-":
    C, Vc, Dc = 1, V, D
    cent, assign = np.zeros((1, D), dtype=np.float32), np.zeros(V, dtype=np.int32)
else:
  with open(cluf, "rb") as f:
    C, Vc, Dc = struct.unpack("<iii", f.read(12))
    cent = np.frombuffer(f.read(4 * C * Dc), dtype=np.float32).reshape(C, Dc)
    assign = np.frombuffer(f.read(4 * Vc), dtype=np.int32)
assert Vc == V and Dc == D
tok_of = np.argsort(assign, kind="stable").astype(np.int32)
pos_of = np.empty(V, dtype=np.int32); pos_of[tok_of] = np.arange(V, dtype=np.int32)
cstart = np.zeros(C + 1, dtype=np.int32); cstart[1:] = np.cumsum(np.bincount(assign, minlength=C))

fh = open(out, "wb")
def pad():
    fh.write(b"\0" * ((-fh.tell()) % 64))
def put(b):
    pad(); fh.write(b)

rope_local = t.get("rope_local_base_freq", t.get("rope_theta", 1e6)) if gemma else t.get("rope_theta", 1e6)
rope_global = t.get("rope_theta", 1e6)
rp = t.get("rope_parameters")   # newer transformers configs: {"sliding_attention": {...}, "full_attention": {...}}
if rp and "full_attention" in rp:
    rope_global = rp["full_attention"]["rope_theta"]
    rope_local = rp.get("sliding_attention", rp["full_attention"])["rope_theta"] if gemma else rope_global
elif rp and "rope_theta" in rp:
    rope_local = rope_global = rp["rope_theta"]
attn_scale = 1.0 / np.sqrt(t.get("query_pre_attn_scalar", HD)) if gemma else 1.0 / np.sqrt(HD)
stop = (1, 106) if gemma else (151645, 151643)
if morse:
    stop = (-1, -1)   # Morse symbols: no stop token
if llama:
    eos = cfg.get("eos_token_id", 1)
    eos = eos if isinstance(eos, list) else [eos]
    stop = (eos[0], eos[-1])
# header flags: bit 0 gemma3, bit 1 no q/k norm (llama), bit 2 separate (untied) LM head, bit 3 morsel
flags = (1 if gemma else 0) | (2 if llama else 0) | (0 if tied else 4) | (8 if morse else 0)
HDR = [flags, D, NL, NH, NKV, HD, FF, V, 512 if gemma else 0, stop[0], stop[1]]
fh.write(b"Q3PI" + struct.pack("<i", 1) + struct.pack(f"<{len(HDR)}i", *HDR)
         + struct.pack("<3f", rope_local, rope_global, attn_scale))
put(tok_of.tobytes()); put(pos_of.tobytes())
put(struct.pack("<i", C) + cstart.tobytes()); put(cent.astype(np.float32).tobytes())
# embedding (also the tied LM head) in vocabulary-sorted order
E = get("model.embed_tokens.weight")[tok_of]
put(q8_0(E))
if not tied:
    # morsel: head(unit * s) = (s * head)(unit); a power-of-two s changes only the fp16 scales, exactly
    put(q8_0(get("lm_head.weight")[tok_of] * np.float32(morse["head_scale"] if morse else 1.0)))
put(norm("model.norm.weight"))
if morse:
    put(norm("model.unit_norm.weight"))
for l in range(NL):
    p = f"model.layers.{l}."
    put(norm(p + "input_layernorm.weight")); put(norm(p + "post_attention_layernorm.weight"))
    if gemma:
        put(norm(p + "pre_feedforward_layernorm.weight")); put(norm(p + "post_feedforward_layernorm.weight"))
    if not llama:
        put(norm(p + "self_attn.q_norm.weight")); put(norm(p + "self_attn.k_norm.weight"))
    for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
        put(q8_0(get(p + "self_attn." + n + ".weight")))
    for n in ("gate_proj", "up_proj", "down_proj"):
        put(q8_0(get(p + "mlp." + n + ".weight")))
pad()
print(f"wrote {out}: {fh.tell() / 1e6:.1f} MB, gemma={gemma}, llama={llama}, tied={tied}, morse={bool(morse)}, V={V}, clusters={C}")
fh.close()
