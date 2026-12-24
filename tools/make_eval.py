#!/usr/bin/env python3
"""Tokenize data/eval.txt and data/prompts.txt with the HF tokenizer.

Writes data/eval.ids (one line) and data/prompts.ids (one chat prompt per line,
in the gemma chat template, ready for generation).
"""
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("../model/gemma-3-270M-it")
text = open("data/eval.txt").read()
ids = tok(text, add_special_tokens=True)["input_ids"]
open("data/eval.ids", "w").write(" ".join(map(str, ids)) + "\n")
print(f"eval: {len(ids)} tokens; first {ids[:5]}; has <start_of_turn>: {105 in ids}")

with open("data/prompts.ids", "w") as f:
    for line in open("data/prompts.txt"):
        line = line.strip()
        if not line:
            continue
        p = tok.apply_chat_template([{"role": "user", "content": line}],
                                    add_generation_prompt=True, tokenize=False)
        pid = tok(p, add_special_tokens=False)["input_ids"]
        f.write(" ".join(map(str, pid)) + "\n")
        print(f"prompt: {len(pid)} tokens: {line[:40]}")
