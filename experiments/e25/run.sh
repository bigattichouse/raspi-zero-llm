#!/bin/sh
# E25: KL and top-1 against the exact model when the smallest fraction of FFN inputs is zeroed (ffcull).
# Weights fp32 (wq=f32) so the effect is the sparsity alone.
cd "$(dirname "$0")/../.."
for m in gemma qwen3-0.6b qwen3-1.7b; do
  case $m in
    gemma) M="";;
    qwen3-0.6b) M="--model ../model/Qwen3-0.6B --eval data/qwen3-0.6b/eval.ids --prompts data/qwen3-0.6b/prompts.ids --ref data/qwen3-0.6b/ref";;
    qwen3-1.7b) M="--model ../model/Qwen3-1.7B --eval data/qwen3-1.7b/eval.ids --prompts data/qwen3-1.7b/prompts.ids --ref data/qwen3-1.7b/ref";;
  esac
  for f in off d25 d40 d50 d60 d70 g25 g40 g50; do
    printf '%s %s ' "$m" "$f"
    Q3_ffcull=$f ./q3lm_e25 $M --threads 8 2>/dev/null
  done
done
