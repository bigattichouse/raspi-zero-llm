#!/bin/sh
# E5 confirmation and timing: single thread, pinned to one core, configurations
# interleaved twice (A B C D A B C D) so that background load affects each the same way.
cd "$(dirname "$0")/../.."
FREE="Q3_rsqrt=hw1 Q3_rcp=hw1 Q3_exp=poly3 Q3_gelu=f16tab Q3_trig=poly_hi"
for rep in 1 2; do
  for cfg in "A_exact_scalar|" "B_exact_avx2|Q3_simd=avx2" "C_free_avx2|$FREE Q3_simd=avx2" "D_free_scalar|$FREE"; do
    name=${cfg%%|*}; vars=${cfg#*|}
    env $vars taskset -c 5 ./q3lm --threads 1 --gen > experiments/e5/${name}_rep$rep.json 2>/dev/null
  done
done
