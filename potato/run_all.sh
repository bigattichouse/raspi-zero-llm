#!/bin/sh
# Cycles per multiply-accumulate for each method on both cores (simavr).
# Cycles/MAC = (cycles(N=64) - cycles(N=32)) / 32, so loop setup cancels.
cd "$(dirname "$0")"
echo "mcu,method,ilm_k,cycles_n32,cycles_n64,cycles_per_mac"
for mcu in attiny85 atmega328p; do
  for spec in "0 ref 2" "1 shadd 2" "2 qsq 2" "3 logtab 2" "4 ilm 0" "4 ilm 1" "4 ilm 2" "4 ilm 3"; do
    set -- $spec
    a=$(./measure.sh $mcu $1 $3 32 | cut -d' ' -f1)
    b=$(./measure.sh $mcu $1 $3 64 | cut -d' ' -f1)
    echo "$mcu,$2,$3,$a,$b,$(echo "scale=1; ($b - $a) / 32" | bc)"
  done
done
