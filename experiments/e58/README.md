# E58: four-level evaluation of the lossy options

2026-12-30, branch `e58-lossy-eval`. Results in `docs/lossy_options.md` (L2); the files here are from the
final run.

## What was measured

`tools/lossy_eval.py` runs each configuration at four levels:

1. **Distribution**: `q3pi --score` on `data/eval.ids` (1,792 tokens, every 8th position) against the exact
   fp32 model (`q3lm --dump-logits`): KL and top-1 for the exact head, the fp32 probability mass kept for a
   culled head.
2. **Answers**: 40 chat prompts × 64 tokens, identical or not to the exact head (`answers_NAME.md`: the
   ones that differ, side by side).
3. **Tasks**: `q3pi --tasks` (new here): log-likelihood of each choice, ARC-Easy and HellaSwag, 500 items
   each; with `--cull` the culled model's distribution. Paired difference against the exact head with a
   95 % bootstrap interval (`tools/task_eval.py`).
4. **Reading**: the changed answers, read by hand.

## Results (x86 build with `-ffp-contract=off`: the Pi's arithmetic)

| Configuration | KL mean / p99 (or fp32 mass kept) | top-1 | answers identical | ARC-Easy | HellaSwag |
| --- | --- | --- | --- | --- | --- |
| exact | 8.09e-03 / 7.27e-02 | 95.5 % | 40 / 40 | 53.4 % (reference) | 37.8 % (reference) |
| cull0.6 | mass 99.98 % (min 98.3 %) | 95.5 % | 39 / 40 | 53.6 % (+0.2, CI -0.6 to +1.0) | 37.2 % (-0.6, CI -1.4 to +0.0) |
| cull0.5 | mass 99.95 % (min 97.5 %) | 95.5 % | 39 / 40 | 52.6 % (-0.8, CI -2.0 to +0.4) | 37.2 % (-0.6, CI -1.8 to +0.4) |
| cull0.4 | mass 99.42 % (min 0.0 %) | 95.1 % | 37 / 40 | 52.0 % (-1.4, CI -3.0 to +0.0) | 36.2 % (-1.6, CI -3.4 to +0.2) |
| cull0.3 | mass 99.18 % (min 0.0 %) | 95.1 % | 31 / 40 | 51.4 % (-2.0, CI -4.0 to +0.0) | 34.0 % (-3.8, CI -6.6 to -1.0) |

**Reading the changed answers.** `--cull 0.6` changes one answer: "How do I reverse a string in Python?" ends
in `return input_string[::-1]` (exact) and in `return input_string.zfill(len(input...` (culled): a wrong
answer. The same tokens come from the Pi's GPU build with `--cull 0.6` (checked on the board). So 0.6 is
not free; see the bands in `docs/lossy_options.md`.

## The KL puzzle, solved

Before this run, the exact build's KL here (6.95e-3) differed from E52's (7.59e-3) for the same arithmetic.
Bisected over every q3pi commit since E52: the step is E54's RoPE rounding line (`(y + 1.5·2^23) − 1.5·2^23`).
It is exact, but GCC on x86 contracts `x · (2/π) + 1.5·2^23` into a fused multiply-add (`-march=native`
allows contraction), which rounds `q` differently near ties. With `-ffp-contract=off` the E52 and E54
builds are bit-identical. The Pi's VFPv2 has no fused multiply-add: **the Pi GPU build's logits are
bit-identical to the x86 build with `-ffp-contract=off`** (all 224 × 262,144 values; scored on the board,
`q3pi --score`, 943 s).

Consequence: E52's "the exact sum is closer to fp32" does not hold. Without FMA, the float chain measures
6.51e-3 and the exact sum 8.09e-3; with FMA it was 8.04e-3 and 7.59e-3. The difference is noise at this
size and its sign depends on compiler flags. E52's reasons that stand: each row correctly rounded, and the
CPU and GPU builds' tokens identical. Corrected in `docs/gpu_next_steps.md`, `comparison_llamacpp.md`,
`inspirations.md`, `tricks_cpu_and_gpu.md` and `old_school_tricks.md` (where "no fused multiply-add" is now
a trick of its own). x86 reference builds use `-ffp-contract=off` from here on.

The first run of this experiment (x86 with FMA, commit 1397ac9) gave 40 / 40 answers for 0.6, 38 for 0.5,
36 for 0.4, 31 for 0.3, and task differences within 0.4 points of the table above.

## Also found

- `q3pi --score --dump-logits` on `main` wrote zeros with the GPU build: with the whole head in GPU memory
  the argmax runs on the QPUs and the logits are never read back. The `g_scoring` path of this branch reads
  them; use it for any scoring on the Pi.
- The first run's `exact` task file stopped at line 2,753 of 3,998 (cause unknown; the machine was busy).
  Its lines matched the complete pre-reboot file byte for byte, so that file was used for the first report.
  The final run's files are complete.

## Reproduce

```sh
gcc -O3 -march=native -ffp-contract=off -fopenmp -o /tmp/q3pi_x86_nofma pi/q3pi.c -lm
./q3lm --dump-logits /tmp/ref_s8.f32 8
OMP_NUM_THREADS=6 .venv/bin/python tools/lossy_eval.py /tmp/q3pi_x86_nofma /tmp/ref_s8.f32 experiments/e58 \
  exact=pi/gemma-3-270m-q8.q3pi cull0.6=pi/gemma-3-270m-q8.q3pi:0.6 cull0.5=pi/gemma-3-270m-q8.q3pi:0.5 \
  cull0.4=pi/gemma-3-270m-q8.q3pi:0.4 cull0.3=pi/gemma-3-270m-q8.q3pi:0.3
```

About 25 minutes per configuration at 6 threads.

## Next

L3 (GPTQ-style rounding) and L4 (AWQ scaling) KL tests with `experiments/e50/requant_ffn.py`, with the
no-FMA build.
