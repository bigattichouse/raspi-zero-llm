#!/bin/sh
cd "$(dirname "$0")/../.."
until [ -f experiments/e21/quant_done ]; do sleep 30; done
Q3_wq=nf4 ./q3lm --model ../model/Qwen3-0.6B --threads 8 --score data/qwen3-0.6b/tasks.score > experiments/e21/q06_nf4.txt 2>/dev/null
Q3_wq=nf4 ./q3lm --model ../model/Qwen3-1.7B --threads 8 --score data/qwen3-1.7b/tasks.score > experiments/e21/q17_nf4.txt 2>/dev/null
Q3_wq=nf4 ./q3lm --threads 8 --score data/tasks.score > experiments/e21/gemma_nf4.txt 2>/dev/null
touch experiments/e21/nf4_done
