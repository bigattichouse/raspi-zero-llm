#!/usr/bin/env python3
"""Compare the one-factor KL of each level across models (E10).

Reads the gemma E2/E7/E8 results and experiments/q06_e2_*, q17_e2_* (Qwen3).
Prints a table and writes experiments/scaling_table.csv.
"""
import csv, json, os

def load(design, results, defaults):
    if not os.path.exists(results):
        return {}
    d = list(csv.DictReader(open(design)))
    r = {x["run_id"]: x for x in csv.DictReader(open(results))}
    out = {}
    for row in d:
        if row["run_id"] not in r:
            continue
        ch = tuple(sorted((k, v) for k, v in row.items() if k != "run_id" and v != defaults.get(k, "exact")))
        out[ch] = r[row["run_id"]]
    return out

gemma = load("experiments/e2_ofat_design.csv", "experiments/e2_ofat_results.csv", {"simd": "scalar"})
for lv in ["lmul", "ilm1", "ilm2", "ilm3"]:
    j = json.load(open(f"experiments/e7/{lv}_all.json"))
    gemma[(("mul", lv),)] = {k: j[k] for k in ["kl_mean", "top1_agree", "gen_exact"]}
d8 = list(csv.DictReader(open("experiments/e8_quant_cross_design.csv")))
r8 = {x["run_id"]: x for x in csv.DictReader(open("experiments/e8_quant_cross_results.csv"))}
for row in d8:
    if row["rsqrt"] == "exact" and row["wq"] != "f32":
        gemma[(("wq", row["wq"]),)] = r8[row["run_id"]]
# map gemma gelu levels onto the shared "act" name
for k in list(gemma):
    if len(k) == 1 and k[0][0] == "gelu":
        gemma[(("act", k[0][1]),)] = gemma[k]

qd = {"simd": "scalar", "wq": "f32"}
models = [("gemma-3-270m", 0.27, gemma),
          ("qwen3-0.6b", 0.6, load("experiments/q06_e2_design.csv", "experiments/q06_e2_results.csv", qd)),
          ("qwen3-1.7b", 1.7, load("experiments/q06_e2_design.csv", "experiments/q17_e2_results.csv", qd))]
for _, _, m in models[1:]:
    for k in list(m):
        if len(k) == 1 and k[0][0] == "silu":
            m[(("act", k[0][1]),)] = m[k]

levels = [("rsqrt", "quake0"), ("rsqrt", "quake1"), ("rsqrt", "hw0"), ("rcp", "seed0"), ("rcp", "seed1"),
          ("exp", "schraudolph"), ("exp", "poly3"), ("act", "pade3"), ("act", "f16tab"), ("trig", "poly_lo"),
          ("wq", "q8_0"), ("wq", "q4_0"), ("mul", "lmul"), ("mul", "ilm1"), ("mul", "ilm2"), ("mul", "ilm3")]
with open("experiments/scaling_table.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["factor", "level"] + [f"{n}_{c}" for n, _, _ in models for c in ("kl", "top1")])
    print(f"{'level':18}" + "".join(f"{n:>24}" for n, _, _ in models))
    for f, l in levels:
        cells, row = [], [f, l]
        for _, _, m in models:
            x = m.get(((f, l),))
            if x:
                cells.append(f"{float(x['kl_mean']):11.2e} {100 * float(x['top1_agree']):6.2f}%")
                row += [x["kl_mean"], x["top1_agree"]]
            else:
                cells.append(f"{'-':>19}")
                row += ["", ""]
        print(f"{f + '=' + l:18}" + "".join(f"{c:>24}" for c in cells))
        w.writerow(row)
print("\nwrote experiments/scaling_table.csv  (cells: KL, top-1)")
