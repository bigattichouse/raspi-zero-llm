#!/usr/bin/env python3
"""Turn text prompts (one per line) into q3pi token id lines, in the model's own chat format.

usage: encode.py [--model DIR] [FILE ...]   (default model: ../model/gemma-3-270M-it; stdin if no FILE)
       encode.py --model ../model/Qwen3-0.6B my_prompts.txt > my_prompts.ids
Each line becomes one user turn with the generation prompt after it (as tools/make_eval.py writes
data/prompts.ids). The counterpart is tools/decode.py.
"""
import sys, fileinput
from transformers import AutoTokenizer

args = sys.argv[1:]
model = "../model/gemma-3-270M-it"
if args[:1] == ["--model"]:
    model, args = args[1], args[2:]
tok = AutoTokenizer.from_pretrained(model)
kw = {} if "gemma" in model.lower() else {"enable_thinking": False}
for line in fileinput.input(args):
    line = line.strip()
    if not line:
        continue
    p = tok.apply_chat_template([{"role": "user", "content": line}], add_generation_prompt=True,
                                tokenize=False, **kw)
    print(" ".join(map(str, tok(p, add_special_tokens=False)["input_ids"])))
