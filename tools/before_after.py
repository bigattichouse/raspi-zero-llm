#!/usr/bin/env python3
"""Before/after table for small machines (E23): which model fits, its measured
accuracy, and its decode speed, for each machine and each weight format.

Memory: weights at the format's bytes per parameter (whole model), plus the KV
cache for a 2,048-token context (fp16 "before", int8 for context older than 128
tokens "after"), plus 10 % for buffers, against RAM left after the OS.
Speed: decode tok/s = streaming read bandwidth / bytes read per token (weights
and KV); bandwidth = 1x to 2x the measured tinymembench memcpy rate (Digi-Key
forum). The i7 row uses measured q3pi speed where it exists. Accuracy: E21
(ARC-Easy acc, HellaSwag acc_norm, 500 questions each).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODELS = [  # name, params (all weights), KV bytes per token at fp16, data key
    ("Gemma 3 270M", 268e6, 18 * 2 * 1 * 256 * 2, "gemma"),
    ("Qwen3-0.6B", 596e6, 28 * 2 * 8 * 128 * 2, "q06"),
    ("Qwen3-1.7B", 1.72e9, 28 * 2 * 8 * 128 * 2, "q17"),
]
FMT = {"fp16": 2.0, "q8_0": 34 / 32, "nf4": 18 / 32, "q4_0": 18 / 32}
MACHINES = [  # name, RAM usable for the model (MB), memcpy MB/s
    ("Pi Zero (512 MB)", 400, 291),
    ("Pi 3 Model B (1 GB)", 800, 1297),
    ("Pi 400 (4 GB)", 3400, 2700),
]
CTX = 2048

def acc(key, cfg):
    p = f"experiments/e21/{key}_{cfg}.txt"
    e = f"experiments/e21/{key}_exact.txt"
    if not os.path.exists(p) or not os.path.exists(e):
        return None
    data = {"gemma": "data", "q06": "data/qwen3-0.6b", "q17": "data/qwen3-1.7b"}[key]
    import subprocess
    out = subprocess.run([".venv/bin/python", "tools/task_eval.py", data, e, p], capture_output=True, text=True).stdout
    r = json.loads(out)
    return r["arc_easy"]["acc_other"], r["hellaswag"]["acc_other"]

def mem_mb(params, kvtok, fmt, after):
    kv = kvtok * CTX * ((128 * 1.0 + (CTX - 128) * 34 / 32 / 2) / CTX if after else 1.0)
    return (params * FMT[fmt] + kv) * 1.10 / 1e6

rows = []
for mname, ram, bw in MACHINES:
    for fmt, cfg_before, cfg_after in (("fp16", "exact", "potato"), ("q8_0", "q8", "potato"), ("nf4", "nf4", "nf4")):
        def best(after):
            f = "q8_0" if (after and fmt == "fp16") else fmt
            fit = [m for m in MODELS if mem_mb(m[1], m[2], f, after) <= ram]
            return (fit[-1], f) if fit else (None, f)
        (mb, fb), (ma, fa) = best(False), best(True)
        def info(m, f, cfg, after):
            if not m: return "—", "", "", ""
            a = acc(m[3], cfg)
            sz = mem_mb(m[1], m[2], f, after)
            bytes_tok = m[1] * FMT[f]
            sp = f"{bw / (bytes_tok / 1e6):.1f}–{2 * bw / (bytes_tok / 1e6):.1f}"
            return m[0] + f" ({f})", f"{sz:.0f} MB", (f"{100 * a[0]:.1f} / {100 * a[1]:.1f}" if a else "pending"), sp
        rows.append((mname, fmt, info(mb, fb, cfg_before, False), info(ma, fa, cfg_after if fmt != "nf4" else "nf4", True)))

print("| Machine | Baseline format | Before: model | RAM | ARC / HellaSwag % | tok/s (est.) | After: model | RAM | ARC / HellaSwag % | tok/s (est.) |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for mname, fmt, b, a in rows:
    print(f"| {mname} | {fmt} | {b[0]} | {b[1]} | {b[2]} | {b[3]} | {a[0]} | {a[1]} | {a[2]} | {a[3]} |")
