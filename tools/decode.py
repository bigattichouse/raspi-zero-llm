#!/usr/bin/env python3
"""Decode token id lines to text with the HF tokenizer.

usage: decode.py [--model DIR] [FILE ...]   (default model: ../model/gemma-3-270M-it; stdin if no FILE)
"""
import sys, fileinput
from transformers import AutoTokenizer

args = sys.argv[1:]
model = "../model/gemma-3-270M-it"
if args[:1] == ["--model"]:
    model, args = args[1], args[2:]
tok = AutoTokenizer.from_pretrained(model)
for line in fileinput.input(args):
    print(repr(tok.decode([int(x) for x in line.split()])))
