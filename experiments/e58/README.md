# E58: four-level evaluation of the lossy options (in progress)

Stopped 2026-12-30 10:30 CST for a reboot (over-temperature alarm on the PC). Resume from here.

## State

- Branch `e58-lossy-eval` (from main). Code is committed: `q3pi --tasks` (task log-likelihoods; with `--cull` the culled model's distribution), `tools/lossy_eval.py` (the four levels: distribution, answers, tasks, reading).
- Finished: **exact** (KL mean 6.95e-3, p99 0.060, max 0.065, top-1 96.0 %; chat answers and task scores in this folder).
- Partial: **cull0.6** (distribution and chat answers done; task scoring was about half done; `cull0.6.tasks.txt` is incomplete: rerun it).
- Not started: cull0.5, cull0.4, cull0.3.
- **Open question**: the exact build's KL here (6.95e-3, top-1 96.0 %) differs from the E52 measurement (7.59e-3, 93.8 %, `docs/gpu_next_steps.md`) of the same arithmetic. Before quoting either, diff the two builds' dumped logits position by position. Candidates: the E52 test-only `-DQ3_EXACTSUM` build against the final reference code, or the E53/E54 changes.

## Resume (on the PC; the scratch files under /tmp are gone after the reboot)

```sh
cd ~/workspace/quake3-model
# 1. the x86 build and the fp32 reference logits (about 1 minute each)
gcc -O3 -march=native -fopenmp -o /tmp/q3pi_x86 pi/q3pi.c -lm
./q3lm --dump-logits /tmp/ref_s8.f32 8
# 2. the remaining configurations (about 25 minutes each at load ~15; machine shared: 6 threads)
OMP_NUM_THREADS=6 .venv/bin/python tools/lossy_eval.py /tmp/q3pi_x86 /tmp/ref_s8.f32 experiments/e58 \
  exact=pi/gemma-3-270m-q8.q3pi cull0.6=pi/gemma-3-270m-q8.q3pi:0.6 cull0.5=pi/gemma-3-270m-q8.q3pi:0.5 \
  cull0.4=pi/gemma-3-270m-q8.q3pi:0.4 cull0.3=pi/gemma-3-270m-q8.q3pi:0.3
```

(`lossy_eval.py` reruns every configuration it is given, the exact one too; it writes `report.md`, `report.json` and `answers_NAME.md` here.)

## After it

Place each option in the bands of `docs/lossy_options.md`, read the changed answers, update `lossy_options.md` and `comparison_llamacpp.md`, merge to main. Then L3 (GPTQ-style rounding) and L4 (AWQ scaling) KL tests with `experiments/e50/requant_ffn.py`.

## Other state

- The Pi Zero is idle in its GPU setup (`cma=320M`, `gpu_mem=64`, KMS off); nothing runs on it.
- The llama.cpp ARMv6 build and the Q8_0 GGUF were in /tmp too; rebuild with `experiments/e50/llamacpp_baseline.md` if needed (the GGUF and binary are also on the Pi in `~/q3`).
