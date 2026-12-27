#!/bin/sh
# E24d: KL and top-1 of the pot1 / pot2 weight formats against q8_0 and nf4 on three models.
cd "$(dirname "$0")/../.."
for m in gemma qwen3-0.6b qwen3-1.7b; do
  case $m in
    gemma) M="";;
    qwen3-0.6b) M="--model ../model/Qwen3-0.6B --eval data/qwen3-0.6b/eval.ids --prompts data/qwen3-0.6b/prompts.ids --ref data/qwen3-0.6b/ref";;
    qwen3-1.7b) M="--model ../model/Qwen3-1.7B --eval data/qwen3-1.7b/eval.ids --prompts data/qwen3-1.7b/prompts.ids --ref data/qwen3-1.7b/ref";;
  esac
  for f in q8_0 pot2 pot1 nf4; do
    printf '%s %s ' "$m" "$f"
    Q3_wq=$f ./q3lm $M --threads 8 2>/dev/null
  done
done
