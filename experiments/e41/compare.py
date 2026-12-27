# E41: MiniCPM5-2B (42 layers, no q/k norm) against Qwen3-1.7B (28 layers, q/k norm), same designs and run IDs.
import csv, math
def load(p): return {r["run_id"]: r for r in csv.DictReader(open(p))}
pairs = [("E2 subset", "experiments/e41/e2_subset_design.csv", "experiments/e41/e2_subset_results.csv", "experiments/q17_e2_results.csv"),
         ("E12 int8 activations", "experiments/e41/e12_design.csv", "experiments/e41/e12_results.csv", "experiments/e12_q17_results.csv"),
         ("E17 attention cull / KV", "experiments/e41/e17_design.csv", "experiments/e41/e17_results.csv", "experiments/e17_q17_results.csv")]
ratios = {}
for name, dz, mf, qf in pairs:
    des, m, q = load(dz), load(mf), load(qf)
    print(f"\n{name}")
    for rid, d in des.items():
        lev = ",".join(f"{k}={v}" for k, v in d.items() if k != "run_id" and v not in ("exact", "scalar", "f32", "off", "0"))
        km, kq = float(m[rid]["kl_mean"]), float(q[rid]["kl_mean"])
        r = km / kq if kq > 1e-9 and km > 1e-9 else float("nan")
        if not math.isnan(r): ratios.setdefault(name, []).append((lev or "exact", r))
        print(f"  {lev or 'exact':34s} MiniCPM KL {km:9.2e} top1 {float(m[rid]['top1_agree'])*100:5.1f} %   Qwen3-1.7B KL {kq:9.2e} top1 {float(q[rid]['top1_agree'])*100:5.1f} %   ratio {r:6.2f}")
for name, rs in ratios.items():
    g = math.exp(sum(math.log(r) for _, r in rs) / len(rs))
    print(f"{name}: geometric mean KL ratio {g:.2f} over {len(rs)} levels (range {min(r for _, r in rs):.2f} to {max(r for _, r in rs):.2f})")
