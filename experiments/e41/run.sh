#!/bin/sh
# E41: the Qwen3-1.7B designs (E2 subset, E12, E17) on MiniCPM5-2B, after the R1 check passes.
cd "$(dirname "$0")/../.."
until [ -s data/minicpm5-2b/r1.txt ]; do sleep 30; done
grep -q "R1: PASS" data/minicpm5-2b/r1.txt || { echo "R1 failed"; exit 1; }
for d in e2_subset e12 e17; do
  python3 experiments/bake.py experiments/e41/${d}_design.csv --threads 8 --model MiniCPM5-2B \
      > experiments/e41/${d}_results.csv 2> experiments/e41/${d}.log
done
