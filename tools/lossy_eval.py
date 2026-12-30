#!/usr/bin/env python3
"""Measure how good a lossy q3pi option is, at four levels, against the exact build (E58).

usage: lossy_eval.py Q3PI_BINARY REF_LOGITS OUT_DIR NAME=MODEL[:CULL] ...
  Q3PI_BINARY: an x86 q3pi build (the same arithmetic as the Pi builds)
  REF_LOGITS:  the exact fp32 model's logits on data/eval.ids, every 8th position (q3lm --dump-logits)
  NAME=MODEL[:CULL]: a configuration: a .q3pi file and an optional --cull fraction.
                     The first one is the reference configuration (normally the exact build).

Levels, for each configuration:
  1. distribution: KL to the fp32 model (mean, p99, max) and top-1 agreement on data/eval.ids.
     With culling the KL is infinite (masked tokens), so: the fp32 probability mass inside the kept
     clusters, and top-1 agreement.
  2. answers: greedy answers on data/chat40.ids (64 tokens) identical to the reference configuration,
     and where the others first differ.
  3. tasks: ARC-Easy acc and HellaSwag acc_norm, paired with the reference, 95 % bootstrap interval
     of the change (tools/task_eval.py).
  4. reading: the differing answers as text, side by side (OUT_DIR/answers_NAME.md), to judge by eye.
Writes OUT_DIR/report.md and OUT_DIR/report.json.
"""
import json
import os
import subprocess
import sys

import numpy as np

V = 262144
q3pi, ref_path, outd = sys.argv[1], sys.argv[2], sys.argv[3]
configs = []
for a in sys.argv[4:]:
    name, spec = a.split('=', 1)
    model, cull = (spec.rsplit(':', 1) + ['0'])[:2] if ':' in spec else (spec, '0')
    configs.append((name, model, cull))
os.makedirs(outd, exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '6'))


def run(args, log):
    with open(log, 'w') as f:
        subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, check=True, env=env)


def lsm(x):
    x = x.astype(np.float64)
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


ref = np.fromfile(ref_path, dtype=np.float32).reshape(-1, V)
lr = lsm(ref)
pr = np.exp(lr)
results = {}
for name, model, cull in configs:
    r = {'model': model, 'cull': float(cull)}
    base = os.path.join(outd, name)
    # 1. distribution
    run([q3pi, model, '--score', 'data/eval.ids', '--dump-logits', base + '.s8.f32', '8', '--ctx', '2048',
         '--cull', cull], base + '.score.log')
    q = np.fromfile(base + '.s8.f32', dtype=np.float32).reshape(-1, V)
    r['top1'] = float((ref.argmax(1) == q.argmax(1)).mean())
    if float(cull) > 0:
        r['mass_kept'] = float((pr * np.isfinite(q)).sum(1).mean())
        r['mass_kept_min'] = float((pr * np.isfinite(q)).sum(1).min())
    else:
        kl = (pr * (lr - lsm(q))).sum(1)
        r.update(kl_mean=float(kl.mean()), kl_p99=float(np.percentile(kl, 99)), kl_max=float(kl.max()))
    os.remove(base + '.s8.f32')
    # 2. answers
    run([q3pi, model, '--prompts', 'data/chat40.ids', '--n', '64', '--ctx', '256', '--cull', cull,
         '--out', base + '.chat40.ids'], base + '.chat.log')
    # 3. tasks
    run([q3pi, model, '--tasks', 'data/tasks.score', '--ctx', '1024', '--cull', cull, '--out', base + '.tasks.txt'],
        base + '.tasks.log')
    results[name] = r
    print(name, json.dumps(r), flush=True)

refname = configs[0][0]
reflines = [l.split() for l in open(os.path.join(outd, refname + '.chat40.ids')) if l.strip()]
prompts_txt = [l.rstrip('\n') for l in open('data/chat40.txt')]
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('../model/gemma-3-270M-it')
    dec = lambda ids: tok.decode([int(x) for x in ids])
except Exception:   # no tokenizer: show ids
    dec = lambda ids: ' '.join(ids)
for name, model, cull in configs:
    r = results[name]
    lines = [l.split() for l in open(os.path.join(outd, name + '.chat40.ids')) if l.strip()]
    same = [a == b for a, b in zip(reflines, lines)]
    firsts = [next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
              for a, b, s in zip(reflines, lines, same) if not s]
    r['answers_same'] = sum(same)
    r['answers_total'] = len(same)
    r['first_diff_median'] = sorted(firsts)[len(firsts) // 2] if firsts else None
    if name != refname:
        te = subprocess.run([sys.executable, 'tools/task_eval.py', 'data', os.path.join(outd, refname + '.tasks.txt'),
                             os.path.join(outd, name + '.tasks.txt')], capture_output=True, text=True, check=True)
        r['tasks'] = json.loads(te.stdout.strip().splitlines()[-1])
        with open(os.path.join(outd, f'answers_{name}.md'), 'w') as f:
            f.write(f'# Answers that differ: {name} against {refname}\n\n')
            for i, (a, b, s) in enumerate(zip(reflines, lines, same)):
                if s:
                    continue
                f.write(f'## {i + 1}. {prompts_txt[i] if i < len(prompts_txt) else ""}\n\n')
                f.write(f'**{refname}:** {dec(a)}\n\n**{name}:** {dec(b)}\n\n')
others = [results[n].get('tasks') for n, _, _ in configs if results[n].get('tasks')]
if others:   # the reference's own accuracy, from any paired comparison
    results[refname]['tasks_ref'] = {k: others[0][k]['acc_exact'] for k in ('arc_easy', 'hellaswag')}
json.dump(results, open(os.path.join(outd, 'report.json'), 'w'), indent=1)
with open(os.path.join(outd, 'report.md'), 'w') as f:
    f.write('| Configuration | KL mean / p99 (or fp32 mass kept) | top-1 | answers identical | ARC-Easy | HellaSwag |\n')
    f.write('| --- | --- | --- | --- | --- | --- |\n')
    for name, model, cull in configs:
        r = results[name]
        dist = (f"{r['kl_mean']:.2e} / {r['kl_p99']:.2e}" if 'kl_mean' in r
                else f"mass {r['mass_kept'] * 100:.2f} % (min {r['mass_kept_min'] * 100:.1f} %)")
        t = r.get('tasks')
        tr = r.get('tasks_ref')
        arc = (f"{t['arc_easy']['acc_other'] * 100:.1f} % ({t['arc_easy']['delta'] * 100:+.1f}, CI {t['arc_easy']['delta_ci95'][0] * 100:+.1f} to {t['arc_easy']['delta_ci95'][1] * 100:+.1f})"
               if t else (f"{tr['arc_easy'] * 100:.1f} % (reference)" if tr else 'reference'))
        hs = (f"{t['hellaswag']['acc_other'] * 100:.1f} % ({t['hellaswag']['delta'] * 100:+.1f}, CI {t['hellaswag']['delta_ci95'][0] * 100:+.1f} to {t['hellaswag']['delta_ci95'][1] * 100:+.1f})"
              if t else (f"{tr['hellaswag'] * 100:.1f} % (reference)" if tr else 'reference'))
        f.write(f"| {name} | {dist} | {r['top1'] * 100:.1f} % | {r['answers_same']} / {r['answers_total']} | {arc} | {hs} |\n")
print(open(os.path.join(outd, 'report.md')).read())
