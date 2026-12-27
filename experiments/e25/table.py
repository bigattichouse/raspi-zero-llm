import json, sys
for l in open(sys.argv[1]):
    p = l.split(' ', 2)
    if len(p) < 3 or not p[2].strip().startswith('{'): print(p[:2], 'missing'); continue
    r = json.loads(p[2])
    print(f'{p[0]:11s} {p[1]:5s} KL {r["kl_mean"]:.3e}  top1 {r["top1_agree"]*100:.1f} %  ppl_ratio {r["ppl_ratio"]:.4f}  drop {r.get("ffc_drop_frac", 0):.3f}')
