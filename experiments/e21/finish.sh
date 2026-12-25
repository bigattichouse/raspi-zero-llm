#!/bin/sh
# Remaining E21b runs in two streams: A = Qwen3-1.7B q4 (running) then q8; B = the nf4 runs.
cd "$(dirname "$0")/../.."
(
  while [ "$(wc -l < experiments/e21/q17_q4.txt)" -lt 3998 ]; do sleep 20; done
  Q3_wq=q8_0 ./q3lm --model ../model/Qwen3-1.7B --threads 8 --score data/qwen3-1.7b/tasks.score > experiments/e21/q17_q8.txt 2>/dev/null
) &
(
  Q3_wq=nf4 ./q3lm --model ../model/Qwen3-0.6B --threads 8 --score data/qwen3-0.6b/tasks.score > experiments/e21/q06_nf4.txt 2>/dev/null
  Q3_wq=nf4 ./q3lm --threads 8 --score data/tasks.score > experiments/e21/gemma_nf4.txt 2>/dev/null
  Q3_wq=nf4 ./q3lm --model ../model/Qwen3-1.7B --threads 8 --score data/qwen3-1.7b/tasks.score > experiments/e21/q17_nf4.txt 2>/dev/null
) &
wait
touch experiments/e21/nf4_done
