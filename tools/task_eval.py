#!/usr/bin/env python3
"""Accuracy for the E21 task benchmark, exact against a configuration, paired.

usage: task_eval.py DATA_DIR EXACT.txt OTHER.txt
ARC-Easy: acc (highest summed log-likelihood). HellaSwag: acc_norm (log-likelihood
divided by the byte length of the ending, the usual normalisation). Paired: share
of questions with the same chosen answer, and the accuracy change with a 95 %
bootstrap interval (2,000 resamples of the questions).
"""
import json, sys, random

data, ef, of = sys.argv[1], sys.argv[2], sys.argv[3]
idx = json.load(open(f"{data}/tasks_index.json"))
def load(p): return [float(l.split()[0]) for l in open(p)]
E, O = load(ef), load(of)
assert len(E) == len(O) == len(idx), (len(E), len(O), len(idx))
res = {}
for task in ("arc_easy", "hellaswag"):
    items = {}
    for (t, qi, ci, lab, nb), e, o in zip(idx, E, O):
        if t != task: continue
        sc = (lambda v: v / nb) if task == "hellaswag" else (lambda v: v)
        it = items.setdefault(qi, {"lab": lab, "e": [], "o": []})
        it["e"].append(sc(e)); it["o"].append(sc(o))
    qs = list(items.values())
    ce = [max(range(len(q["e"])), key=q["e"].__getitem__) == q["lab"] for q in qs]
    co = [max(range(len(q["o"])), key=q["o"].__getitem__) == q["lab"] for q in qs]
    same = sum(max(range(len(q["e"])), key=q["e"].__getitem__) == max(range(len(q["o"])), key=q["o"].__getitem__) for q in qs) / len(qs)
    rnd = random.Random(0); n = len(qs); diffs = []
    for _ in range(2000):
        s = [rnd.randrange(n) for _ in range(n)]
        diffs.append(sum(co[i] - ce[i] for i in s) / n)
    diffs.sort()
    res[task] = {"n": n, "acc_exact": sum(ce) / n, "acc_other": sum(co) / n, "delta": (sum(co) - sum(ce)) / n,
                 "delta_ci95": [diffs[50], diffs[1949]], "same_answer": same}
print(json.dumps(res))
