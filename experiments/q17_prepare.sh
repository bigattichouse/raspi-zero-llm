#!/bin/sh
# After the 0.6B sweep: 1.7B reference, R1 check, then the same E2 design.
cd "$(dirname "$0")/.."
until [ "$(wc -l < experiments/q06_e2_results.csv)" -ge 33 ] || grep -q 'failed\|Traceback' experiments/q06_e2.log; do sleep 20; done
Q=data/qwen3-1.7b
./q3lm --model ../model/Qwen3-1.7B --eval $Q/eval.ids --prompts $Q/prompts.ids --ref $Q/ref --make-ref \
    --threads 8 --dump-logits $Q/q3_logits_s8.f32 8 > $Q/make_ref.json 2>&1
.venv/bin/python tools/hf_ref.py 8 ../model/Qwen3-1.7B $Q > $Q/r1.txt 2>&1
grep -q "R1: PASS" $Q/r1.txt || { echo "R1 failed"; exit 1; }
python3 experiments/bake.py experiments/q06_e2_design.csv --gen --threads 8 --model Qwen3-1.7B \
    > experiments/q17_e2_results.csv 2> experiments/q17_e2.log
