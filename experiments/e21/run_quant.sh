#!/bin/sh
# E21b: task accuracy for q4_0 everywhere (3 models) and the E22 mixed q4/q8 setting (Qwen3-1.7B).
cd "$(dirname "$0")/../.."
until [ -s experiments/e22/confirm.txt ] && grep -q kl_mean experiments/e22/confirm.txt; do sleep 30; done
for m in "gemma|../model/gemma-3-270M-it|data" "q06|../model/Qwen3-0.6B|data/qwen3-0.6b" "q17|../model/Qwen3-1.7B|data/qwen3-1.7b"; do
  name=$(echo "$m" | cut -d'|' -f1); mdir=$(echo "$m" | cut -d'|' -f2); dd=$(echo "$m" | cut -d'|' -f3)
  Q3_wq=q4_0 ./q3lm --model $mdir --threads 8 --score $dd/tasks.score > experiments/e21/${name}_q4.txt 2>/dev/null
  Q3_wq=q8_0 ./q3lm --model $mdir --threads 8 --score $dd/tasks.score > experiments/e21/${name}_q8.txt 2>/dev/null
done
SEL=$(python3 -c "import json; print(','.join(json.load(open('experiments/e22/allocation.json'))['chosen']))")
Q3_wq=q8_0 Q3_WQ4="$SEL" ./q3lm --model ../model/Qwen3-1.7B --threads 8 --score data/qwen3-1.7b/tasks.score > experiments/e21/q17_mix.txt 2>/dev/null
touch experiments/e21/quant_done
