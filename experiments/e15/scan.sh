#!/bin/sh
# E15: KL of putting one part of Gemma 3 270M at q4_0 (others q8_0).
cd "$(dirname "$0")/../.."
for sel in embed $(seq -f "L%g" 0 17) Tq Tk Tv To Tgate Tup Tdown; do
  printf '%s ' "$sel"
  Q3_wq=q8_0 Q3_WQ4="$sel" ./q3lm --threads 8 2>/dev/null
done
