#!/bin/sh
# E22: which parts of Qwen3-1.7B can be q4_0 (others q8_0), the error-budget mix, and its confirmation.
cd "$(dirname "$0")/../.."
# wait until E21 has finished (the CPU is shared)
until [ "$(wc -l < experiments/e21/q17_potato.txt 2>/dev/null || echo 0)" -ge 3998 ]; do sleep 30; done
M="--model ../model/Qwen3-1.7B --eval data/qwen3-1.7b/eval.ids --prompts data/qwen3-1.7b/prompts.ids --ref data/qwen3-1.7b/ref --threads 8"
printf 'q8 ' > experiments/e22/scan.txt
Q3_wq=q8_0 ./q3lm $M 2>/dev/null >> experiments/e22/scan.txt
for sel in embed $(seq -f "L%g" 0 27) Tq Tk Tv To Tgate Tup Tdown; do
  printf '%s ' "$sel" >> experiments/e22/scan.txt
  Q3_wq=q8_0 Q3_WQ4="$sel" ./q3lm $M 2>/dev/null >> experiments/e22/scan.txt
done
python3 experiments/e22/allocate.py > experiments/e22/allocation.json
SEL=$(python3 -c "import json; print(','.join(json.load(open('experiments/e22/allocation.json'))['chosen']))")
printf 'mix ' > experiments/e22/confirm.txt
Q3_wq=q8_0 Q3_WQ4="$SEL" ./q3lm $M --gen 2>/dev/null >> experiments/e22/confirm.txt
