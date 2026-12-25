#!/usr/bin/env python3
"""E20 runner: expand the potato design, run it, write results with quality and cost.

usage: run.py DESIGN.csv [--model NAME] > results.csv
Columns: run_id, disagree_log10 (log10 of 1 - top-1 agreement; lower is better),
top1, gen_exact, gen_first_div, mb_per_token (bytes read per decode token at the
end of the 1.8k-token eval text; lower is better), kl (not comparable between
culled and unculled runs: culled runs report reverse KL).
Bytes model (decode at position P): layer weights + LM head x culled share (+ the
centroids) + K reads for every attended position + V reads for the positions that
attention culling keeps (measured drop share).
"""
import csv, json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bake

MATH = {
    "exact": {},
    "hybrid": {"rsqrt": "tab1", "rcp": "tab1", "exp": "tab8p3", "ACT": "lin1024u", "trig": "poly_hi"},
    "crude": {"rsqrt": "quake0", "rcp": "seed0", "exp": "schraudolph", "ACT": "pade3", "trig": "poly_lo"},
}
BYTES = {"f32": 4.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
CULL = {"off": 1.0, "b30": 0.30, "b20": 0.20}

def main():
    a = sys.argv[1:]
    design, model = a[0], (a[a.index("--model") + 1] if "--model" in a else None)
    mdir = os.path.join(bake.ROOT, "..", "model", model or "gemma-3-270M-it")
    c = json.load(open(os.path.join(mdir, "config.json")))
    t = c.get("text_config", c)
    gemma = "gemma3" in json.dumps(c)
    D, NL, NH, NKV, HD, FF, V = (t["hidden_size"], t["num_hidden_layers"], t["num_attention_heads"],
                                 t["num_key_value_heads"], t["head_dim"], t["intermediate_size"], t["vocab_size"])
    act = "gelu" if gemma else "silu"
    layer_params = NL * (NH * HD * D + 2 * NKV * HD * D + D * NH * HD + 3 * FF * D)
    P = 1791
    nglob = sum(1 for l in range(NL) if (not gemma) or l % 6 == 5)
    pos_reads = nglob * P + (NL - nglob) * (min(P, 512) if gemma else P)   # attended positions, summed over layers
    cache = bake.load_cache()
    w = csv.writer(sys.stdout)
    w.writerow(["run_id", "disagree_log10", "top1", "gen_exact", "gen_first_div", "mb_per_token", "kl"])
    for row in csv.DictReader(open(design)):
        cfg = {k: v for k, v in row.items() if k not in ("run_id", "math")}
        for k, v in MATH[row["math"]].items():
            cfg[act if k == "ACT" else k] = v
        r = bake.run(cfg, True, 8, cache, model)
        top1 = float(r["top1_agree"])
        drop = float(r.get("att_drop_frac", 0) or 0)
        kvb = {"off": 4.0, "q8old": None, "q8all": 34 / 32}[row["kvq"]]
        if kvb is None:   # int8 beyond 128 positions, fp32 for the recent 128
            old = sum(max(0, n - 128) for n in [P] * nglob + [min(P, 512) if gemma else P] * (NL - nglob))
            kv_k = (old * 34 / 32 + (pos_reads - old) * 4.0) * NKV * HD
        else:
            kv_k = pos_reads * kvb * NKV * HD
        kv_v = kv_k * (1 - drop)
        lm = V * D * BYTES[row["wq"]] * CULL[row["lmcull"]] + (1024 * D * 4 if row["lmcull"] != "off" else 0)
        mb = (layer_params * BYTES[row["wq"]] + lm + kv_k + kv_v) / 1e6
        w.writerow([row["run_id"], round(math.log10(max(1 - top1, 1e-5)), 4), top1, r.get("gen_exact"),
                    r.get("gen_first_div"), round(mb, 2), r["kl_mean"]])
        sys.stdout.flush()
        print(f"[{row['run_id']}] {row} -> top1 {top1:.4f} MB/token {mb:.1f}", file=sys.stderr)

if __name__ == "__main__":
    main()
