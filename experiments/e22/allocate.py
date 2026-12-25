#!/usr/bin/env python3
"""E22 allocation: choose disjoint parts (embedding, layers) for q4_0 under a KL budget.

Extra KL of a part = KL(part at q4_0) - KL(all q8_0). The KLs add (spec sections 9
and 19), so the predicted KL of a mix is KL(q8_0) + the sum of the chosen extras.
Greedy: take parts in order of extra KL per bit saved until the budget is reached.
"""
import json
BUDGET = 4e-3
rows = {}
for line in open("experiments/e22/scan.txt"):
    sel, js = line.split(" ", 1)
    rows[sel] = json.loads(js)
base = rows["q8"]
kl0, bits0 = base["kl_mean"], base["weight_bits"]
parts = [s for s in rows if s == "embed" or (s.startswith("L") and s[1:].isdigit())]
cand = []
for s in parts:
    r = rows[s]
    saved = bits0 - r["weight_bits"]           # average bits per weight saved by this part
    extra = max(r["kl_mean"] - kl0, 0.0)
    cand.append((extra / saved if saved > 0 else 1e9, s, extra, saved))
cand.sort()
kl, bits, chosen = kl0, bits0, []
for ratio, s, extra, saved in cand:
    if kl + extra > BUDGET:
        continue
    kl += extra; bits -= saved; chosen.append(s)
types = {s: {"kl": rows[s]["kl_mean"], "bits": rows[s]["weight_bits"]} for s in rows if s.startswith("T")}
print(json.dumps({"budget": BUDGET, "kl_q8": kl0, "bits_q8": bits0, "chosen": chosen,
                  "predicted_kl": kl, "predicted_bits": bits, "params_vs_q8": bits0 / bits,
                  "share_weights_q4": (bits0 - bits) / (bits0 - 4.5),
                  "parts_sorted": [[s, e, sv] for _, s, e, sv in cand], "types": types}, indent=1))
