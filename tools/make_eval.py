#!/usr/bin/env python3
"""Tokenize the eval texts and chat prompts for one model.

usage: make_eval.py [MODEL_DIR] [OUT_DIR]
  default: ../model/gemma-3-270M-it data
Writes OUT_DIR/eval.ids, heldout.ids, prompts.ids. For a model that is not
gemma, the gemma chat markers in the texts become the model's own markers
(ChatML for qwen), so each model reads the chat turn in its own format.
"""
import os, sys
from transformers import AutoTokenizer

model = sys.argv[1] if len(sys.argv) > 1 else "../model/gemma-3-270M-it"
out = sys.argv[2] if len(sys.argv) > 2 else "data"
os.makedirs(out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(model)
is_gemma = "gemma" in model.lower()

def convert(text):
    if is_gemma:
        return text
    return (text.replace("<start_of_turn>user\n", "<|im_start|>user\n")
                .replace("<start_of_turn>model\n", "<|im_start|>assistant\n")
                .replace("<end_of_turn>", "<|im_end|>"))

for name in ["eval", "heldout"]:
    ids = tok(convert(open(f"data/{name}.txt").read()), add_special_tokens=True)["input_ids"]
    open(f"{out}/{name}.ids", "w").write(" ".join(map(str, ids)) + "\n")
    print(f"{name}: {len(ids)} tokens; first {ids[:4]}")

kw = {} if is_gemma else {"enable_thinking": False}
with open(f"{out}/prompts.ids", "w") as f:
    for line in open("data/prompts.txt"):
        line = line.strip()
        if not line:
            continue
        p = tok.apply_chat_template([{"role": "user", "content": line}], add_generation_prompt=True,
                                    tokenize=False, **kw)
        pid = tok(p, add_special_tokens=False)["input_ids"]
        f.write(" ".join(map(str, pid)) + "\n")
print("prompts written")
