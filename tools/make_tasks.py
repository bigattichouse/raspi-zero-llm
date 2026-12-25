#!/usr/bin/env python3
"""Write score files for the task benchmark: one line per (question, choice).

usage: make_tasks.py MODEL_DIR OUT_DIR
Line format: context ids | continuation ids. The continuation is the full
tokenization minus the context prefix (so a token that joins the boundary is
counted once); if the prefix does not match, the choice is tokenized alone.
Also writes OUT_DIR/tasks_index.json (task, item, choice, label, choice bytes).
"""
import json, sys
from transformers import AutoTokenizer

mdir, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(mdir)
T = json.load(open("data/tasks.json"))
index = []
with open(f"{out}/tasks.score", "w") as f:
    for task, items in T.items():
        for qi, it in enumerate(items):
            c = tok(it["ctx"], add_special_tokens=True)["input_ids"]
            for ci, ch in enumerate(it["choices"]):
                full = tok(it["ctx"] + ch, add_special_tokens=True)["input_ids"]
                cont = full[len(c):] if full[:len(c)] == c else tok(ch, add_special_tokens=False)["input_ids"]
                f.write(" ".join(map(str, c)) + " | " + " ".join(map(str, cont)) + "\n")
                index.append([task, qi, ci, it["label"], len(ch.encode())])
json.dump(index, open(f"{out}/tasks_index.json", "w"))
print(f"{out}: {len(index)} lines")
