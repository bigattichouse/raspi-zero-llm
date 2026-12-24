#!/bin/sh
# Held-out check for the ppl_ratio < 1 results of E2. Runs after E8.
cd "$(dirname "$0")/.."
H="--eval data/heldout.ids --ref data/heldout --threads 16"
[ -f data/heldout.lp32 ] || ./q3lm $H --make-ref > /dev/null 2>&1
for c in "gelu=pade3" "rsqrt=quake0" "rsqrt=quake1" "rcp=seed0" "exp=schraudolph" "gelu=f16tab" "trig=poly_lo"; do
    k=${c%=*}; v=${c#*=}
    printf '%s ' "$c"
    env "Q3_$k=$v" ./q3lm $H --all 2>/dev/null
done
