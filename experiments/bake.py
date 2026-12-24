#!/usr/bin/env python3
"""Run a robust design CSV through q3lm and print a results CSV.

usage: bake.py DESIGN.csv [--gen] [--threads N] [--model NAME] [--fixed k=v ...] > results.csv

--model NAME uses ../model/NAME and data/<name lower case>/ (eval, prompts, ref).

The design header gives the factor names. Each row sets Q3_<factor>.
Factors that are not in the design stay at level 0 (exact / scalar), or
take the value from --fixed. The engine is deterministic for a fixed
thread count, so results are cached in experiments/cache.jsonl by
(configuration, gen, threads). Morris repeats points; the cache runs them once.
"""
import csv, json, os, subprocess, sys

FACTORS = ["rsqrt", "rcp", "exp", "gelu", "trig", "simd"]
METRICS = ["log10_kl", "kl_mean", "kl_p99", "kl_max", "top1_agree", "ppl_ratio", "lp_maxabs",
           "gen_first_div", "gen_exact", "captured", "target_miss", "ns_dec_lmhead", "ns_dec_matmul", "att_drop_frac", "att_bound_skip_frac"]
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(HERE, "cache.jsonl")

def load_cache():
    c = {}
    if os.path.exists(CACHE):
        for line in open(CACHE):
            r = json.loads(line)
            c[r["key"]] = r["result"]
    return c

EXTRA_DEFAULT = {"wq": "f32", "mul": "exact", "silu": "exact", "aq": "f32", "lmcull": "off", "attcull": "off", "kvq": "off"}

def run(cfg, gen, threads, cache, model=None):
    key = json.dumps([[f, cfg.get(f, "0")] for f in FACTORS] + [gen, threads])
    extra = any(cfg.get(k, d) not in (d, "0") for k, d in EXTRA_DEFAULT.items())
    if model or extra:   # newer factors and models: a full key; older cache keys stay valid
        key = json.dumps([sorted(cfg.items()), gen, threads, model])
    if key in cache:
        return cache[key]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("Q3_", "MORRIS_", "SOBOL_", "TAGUCHI_", "OFAT_", "GRID_", "ROBUST_"))}
    for f, v in cfg.items():
        if f == "MUL_SITES":
            env["Q3_MUL_SITES"] = v
        else:
            env["Q3_" + f] = v
    cmd = [os.path.join(ROOT, "q3lm"), "--threads", str(threads), "--all"] + (["--gen"] if gen else [])
    if model:
        dd = os.path.join("data", model.lower())
        cmd += ["--model", os.path.join("..", "model", model), "--eval", f"{dd}/eval.ids",
                "--prompts", f"{dd}/prompts.ids", "--ref", f"{dd}/ref"]
    out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"q3lm failed for {cfg}: {out.stderr}")
    r = json.loads(out.stdout.strip().splitlines()[-1])
    kl = r["kl_mean"]
    import math
    r["log10_kl"] = math.log10(max(kl, 1e-10))
    with open(CACHE, "a") as f:
        f.write(json.dumps({"key": key, "result": r}) + "\n")
    cache[key] = r
    return r

def main():
    a = sys.argv[1:]
    design, gen, threads, fixed, model = a[0], "--gen" in a, 16, {}, None
    if "--threads" in a:
        threads = int(a[a.index("--threads") + 1])
    if "--model" in a:
        model = a[a.index("--model") + 1]
    if "--fixed" in a:
        for kv in a[a.index("--fixed") + 1:]:
            if kv.startswith("--"):
                break
            k, v = kv.split("=")
            fixed[k] = v
    cache = load_cache()
    rows = list(csv.DictReader(open(design)))
    w = csv.writer(sys.stdout)
    w.writerow(["run_id"] + METRICS)
    for i, row in enumerate(rows):
        cfg = dict(fixed)
        cfg.update({k: v for k, v in row.items() if k != "run_id"})
        r = run(cfg, gen, threads, cache, model)
        w.writerow([row["run_id"]] + [r.get(m, "") for m in METRICS])
        sys.stdout.flush()
        print(f"[{i+1}/{len(rows)}] {cfg} -> kl {r['kl_mean']:.3e} top1 {r['top1_agree']:.4f}", file=sys.stderr)

if __name__ == "__main__":
    main()
