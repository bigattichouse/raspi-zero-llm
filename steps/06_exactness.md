# 6. Exactness

"Exact" here: the Pi writes the same tokens as the PC build of the same engine with the same Q8 file, and
the CPU and GPU builds agree bit for bit. (Q8 itself differs slightly from the original model: KL 2.7e-3
for Gemma, see [02_model_file.md](02_model_file.md).)

## How it is kept

- **Exact row sums.** Each product of a weight block and an activation block is an integer (41 bits at
  most); the terms are added without rounding (int64, 128-bit or 512-bit as needed) and rounded once to
  fp32. The result does not depend on summation order, threads or hardware. Idea: Ulrich Kulisch's exact dot
  product.
- **No fused multiply-add on the PC check build.** The Pi's VFPv2 has no FMA; gcc on x86 contracts `a*b+c`
  into FMA by default, which changes roundings. Build PC checks with `-ffp-contract=off`
  (`fit_pi.py check` and `deploy` do). With it the Pi's logits are bit-identical to the PC's.
- **Every speed change is checked:** tokens before and after, and for GPU changes every row against the
  ARM (`Q3QPU_WIDECHECK=1` for the wide-input path).

## Check it yourself

```sh
.venv/bin/python tools/fit_pi.py deploy pi/gemma.q3pi my_prompts.ids --gpu   # prints "tokens: identical to the x86 build"
```
