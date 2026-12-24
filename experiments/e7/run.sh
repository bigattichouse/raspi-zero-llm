#!/bin/sh
# E7: approximate multiply (Mitchell, L-Mul) at each site, then at all sites.
cd "$(dirname "$0")/../.."
for lv in mitchell lmul; do
  for sites in proj attn ffmul lmhead proj,attn,ffmul,lmhead; do
    tag=$(echo $sites | tr ',' '+')
    [ "$sites" = "proj,attn,ffmul,lmhead" ] && tag=all
    Q3_mul=$lv Q3_MUL_SITES=$sites ./q3lm --threads 8 --gen --gen-out experiments/e7/${lv}_${tag}.gen \
        > experiments/e7/${lv}_${tag}.json 2>/dev/null || echo "fail $lv $sites"
  done
done
