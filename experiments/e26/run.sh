#!/bin/sh
# E26: codebook weight formats (vq2, vq2m, vq4) against nf4 on three models.
cd "$(dirname "$0")/../.."
for m in gemma qwen3-0.6b qwen3-1.7b; do
  case $m in
    gemma) M="";;
    qwen3-0.6b) M="--model ../model/Qwen3-0.6B --eval data/qwen3-0.6b/eval.ids --prompts data/qwen3-0.6b/prompts.ids --ref data/qwen3-0.6b/ref";;
    qwen3-1.7b) M="--model ../model/Qwen3-1.7B --eval data/qwen3-1.7b/eval.ids --prompts data/qwen3-1.7b/prompts.ids --ref data/qwen3-1.7b/ref";;
  esac
  for f in vq2m vq2 vq4; do
    printf '%s %s ' "$m" "$f"
    Q3_wq=$f ./q3lm_e26 $M --threads 8 2>/dev/null
  done
done
