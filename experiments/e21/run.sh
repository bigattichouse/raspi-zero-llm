#!/bin/sh
# E21: task benchmark (ARC-Easy, HellaSwag; 500 questions each), exact against the potato stack.
cd "$(dirname "$0")/../.."
POTATO_COMMON="Q3_wq=q8_0 Q3_aq=q8b32 Q3_kvq=q8old Q3_attcull=t12 Q3_rsqrt=tab1 Q3_rcp=tab1 Q3_exp=tab8p3 Q3_trig=poly_hi"
for m in "gemma|../model/gemma-3-270M-it|data|Q3_gelu=lin1024u" "q06|../model/Qwen3-0.6B|data/qwen3-0.6b|Q3_silu=lin1024u" "q17|../model/Qwen3-1.7B|data/qwen3-1.7b|Q3_silu=lin1024u"; do
  name=$(echo "$m" | cut -d'|' -f1); mdir=$(echo "$m" | cut -d'|' -f2); dd=$(echo "$m" | cut -d'|' -f3); act=$(echo "$m" | cut -d'|' -f4)
  ./q3lm --model $mdir --threads 8 --score $dd/tasks.score > experiments/e21/${name}_exact.txt 2>/dev/null
  env $POTATO_COMMON $act ./q3lm --model $mdir --threads 8 --score $dd/tasks.score > experiments/e21/${name}_potato.txt 2>/dev/null
done
