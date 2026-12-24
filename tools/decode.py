#!/usr/bin/env python3
"""Decode token id lines (stdin or files) to text with the HF tokenizer."""
import sys, fileinput
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("../model/gemma-3-270M-it")
for line in fileinput.input(sys.argv[1:]):
    ids = [int(x) for x in line.split()]
    print(repr(tok.decode(ids)))
