#!/usr/bin/env python3
"""Fit a model on a Raspberry Pi Zero: plan, convert, check, deploy.

  fit_pi.py plan MODEL_DIR [--target zero-gpu|zero-cpu] [--ctx N]
      Can q3pi run it, does it fit, how fast (a rough estimate from measured points)?
  fit_pi.py convert MODEL_DIR OUT.q3pi [--clusters C]
      Q8_0 deployment file (tools/make_q3pi.py). --clusters C: vocabulary clusters for --cull
      (tools/vocab_clusters.py, k-means; 1024 for Gemma). Default: one cluster (no culling).
  fit_pi.py check MODEL_DIR MODEL.q3pi IDS [--stride S]
      KL and top-1 of the q3pi file against HF transformers fp32 on a token file (e.g. data/eval.ids
      from tools/make_eval.py), with the x86 build compiled without FMA (the Pi's arithmetic).
  fit_pi.py deploy MODEL.q3pi PROMPTS.ids [--host pi@192.168.7.2] [--dir q3/fit] [--gpu] [--n N]
      Copy the file and the engine to the Pi, check the checksum, build there, run the prompts,
      compare the tokens with the x86 build's, report speed and temperature.

For a morsel (Morse) model, run tools/export_morsel.py first and give its folder as MODEL_DIR.
Numbers here are from experiments E48 to E59 (Pi Zero W, stock clocks).
"""
import argparse, json, os, subprocess, sys, hashlib, tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

# Memory budgets (MB). GPU mode (cma=320M, gpu_mem=64): the weights go in the CMA pool (E50f), the KV
# cache and buffers in the ARM's memory (about 100 MB left beside the pool). CPU mode (normal config):
# about 380 MB free, weights and KV cache together; leave room for the OS and buffers.
TARGETS = {"zero-gpu": (315, 100), "zero-cpu": (370, None)}
# Measured decode points (ms per step): (file MB, ms). Stock Gemma 3 270M (289.7 MB, full head) and
# morsel G2 (106.8 MB, 4-way head), short contexts. A two-point line, nothing more.
POINTS = {"zero-gpu": [(289.7, 226.0), (106.8, 148.3)], "zero-cpu": [(289.7, 1537.0), (106.8, 726.0)]}


def cfg_of(mdir):
    c = json.load(open(os.path.join(mdir, "config.json")))
    return c, c.get("text_config", c)


def plan(a):
    c, t = cfg_of(a.model)
    problems = []
    mt = (t.get("model_type") or c.get("model_type") or "").lower()
    js = json.dumps(c)
    gemma, qwen3, llama = "gemma3" in js, mt.startswith("qwen3") and "moe" not in mt, mt == "llama"
    if not (gemma or qwen3 or llama):
        problems.append(f"model_type {mt!r}: q3pi runs gemma3, qwen3 and llama-shaped (no q/k norm) models")
    if any(k in t for k in ("num_experts", "num_local_experts", "n_routed_experts")) or "moe" in mt:
        problems.append("mixture of experts: q3pi has no expert routing")
    lt = t.get("layer_types") or []
    other = sorted(set(lt) - {"sliding_attention", "full_attention"})
    if other:
        problems.append(f"layer types {other}: q3pi has softmax attention only (hybrid / linear attention not supported)")
    D, NL, V = t["hidden_size"], t["num_hidden_layers"], t["vocab_size"]
    NH, NKV = t["num_attention_heads"], t.get("num_key_value_heads", t["num_attention_heads"])
    HD = t.get("head_dim", D // NH)
    FF = t.get("intermediate_size") or 0
    tied = t.get("tie_word_embeddings", c.get("tie_word_embeddings", True))
    if D % 32 or (FF and FF % 32) or (NH * HD) % 32:
        problems.append("a matrix width is not a multiple of 32 (Q8_0 blocks)")
    layer = NH * HD * D * 2 + NKV * HD * D * 2 + 3 * D * FF
    params = NL * layer + V * D * (1 if tied else 2)
    clusters = 1024 if V > 4096 else 1              # convert's default for a large vocabulary
    mb = params * 34 / 32 / 1e6 + V * 8 / 1e6 + clusters * D * 4 / 1e6   # Q8_0 blocks, order tables, centroids
    kv = 2 * NL * NKV * HD * a.ctx * 4 / 1e6
    wbud, kvbud = TARGETS[a.target]
    print(f"{a.model}: {mt}, D={D}, layers={NL}, heads={NH}/{NKV}x{HD}, FF={FF}, vocab={V}, tied={tied}")
    print(f"  parameters ~{params / 1e6:.1f} M (vocabulary {V * D / 1e6:.1f} M = {100 * V * D * (1 if tied else 2) / params:.0f} %)")
    print(f"  q3pi file (Q8_0) ~{mb:.1f} MB; KV cache (fp32) at ctx {a.ctx}: {kv:.1f} MB")
    if kvbud is None:
        fits = mb + kv <= wbud
        print(f"  {a.target}: weights + KV cache {mb + kv:.0f} of ~{wbud} MB: {'fits' if fits else 'does NOT fit'}")
    else:
        fits = mb <= wbud and kv <= kvbud
        print(f"  {a.target}: weights {mb:.0f} of ~{wbud} MB (GPU pool), KV cache {kv:.0f} of ~{kvbud} MB: "
              f"{'fits' if fits else 'does NOT fit'}")
    (x0, y0), (x1, y1) = POINTS[a.target]
    ms = y1 + (y0 - y1) / (x0 - x1) * (mb - x1)
    print(f"  decode estimate: ~{ms:.0f} ms/step (~{1000 / ms:.1f} steps/s) at short context; slower as context grows."
          " Rough: a line through two measured models (E58, E59), not a measurement")
    for p in problems:
        print("  PROBLEM:", p)
    return 0 if fits and not problems else 1


def run(cmd, **kw):
    print("+", " ".join(cmd), file=sys.stderr)
    return subprocess.run(cmd, check=True, **kw)


def convert(a):
    clu = "-"
    if a.clusters:
        clu = a.out + ".clusters"
        run([PY, os.path.join(HERE, "tools/vocab_clusters.py"), a.model, clu, str(a.clusters)])
    run([PY, os.path.join(HERE, "tools/make_q3pi.py"), a.model, clu, a.out])
    print(f"sha256 {hashlib.sha256(open(a.out, 'rb').read()).hexdigest()}  {a.out}")
    return 0


def x86_build(tmp):
    exe = os.path.join(tmp, "q3pi_x86")
    # -ffp-contract=off: no fused multiply-add, the arithmetic the Pi's VFPv2 does (E58: bit-identical logits)
    run(["gcc", "-O3", "-march=native", "-ffp-contract=off", "-fopenmp", "-I", os.path.join(HERE, "pi"),
         "-o", exe, os.path.join(HERE, "pi/q3pi.c"), "-lm"])
    return exe


def check(a):
    import numpy as np, torch
    from transformers import AutoModelForCausalLM
    ids = [int(x) for x in open(a.ids).read().split()]
    with tempfile.TemporaryDirectory() as tmp:
        exe = x86_build(tmp)
        dump = os.path.join(tmp, "q.f32")
        run([exe, a.q3pi, "--score", a.ids, "--dump-logits", dump, str(a.stride), "--ctx", str(max(2048, len(ids) + 1)),
             "--cull", "0"], stderr=subprocess.DEVNULL)
        q = np.fromfile(dump, dtype=np.float32)
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    with torch.no_grad():
        ref = m(torch.tensor([ids])).logits[0, ::a.stride].double()
    V = ref.shape[1]
    q = torch.from_numpy(q.reshape(-1, V)).double()[: ref.shape[0]]
    lr, lq = torch.log_softmax(ref, 1), torch.log_softmax(q, 1)
    kl = (lr.exp() * (lr - lq)).sum(1).numpy()
    top1 = float((ref.argmax(1) == q.argmax(1)).double().mean())
    print(f"{len(kl)} positions: KL mean {kl.mean():.3e}, p99 {np.percentile(kl, 99):.3e}, max {kl.max():.3f}; top-1 {100 * top1:.1f} %")
    print("  for scale: Gemma 3 270M at Q8_0 measures KL 8.1e-3 and top-1 95.5 % against its fp32 model (E58)")
    return 0


def deploy(a):
    name = os.path.basename(a.q3pi)
    ssh = ["ssh", "-o", "ConnectTimeout=10", a.host]
    with tempfile.TemporaryDirectory() as tmp:
        exe = x86_build(tmp)
        xout = os.path.join(tmp, "x86.ids")
        run([exe, a.q3pi, "--prompts", a.prompts, "--n", str(a.n), "--ctx", "1024", "--cull", "0", "--out", xout],
            stderr=subprocess.DEVNULL)
        run(ssh + [f"mkdir -p {a.dir}"])
        files = [a.q3pi, a.prompts] + [os.path.join(HERE, "pi", f) for f in ("q3pi.c", "q3qpu.h", "q3qpu_code.h")]
        run(["scp", "-q"] + files + [f"{a.host}:{a.dir}/"])
        local = hashlib.sha256(open(a.q3pi, "rb").read()).hexdigest()
        remote = run(ssh + [f"sha256sum {a.dir}/{name}"], capture_output=True, text=True).stdout.split()[0]
        if remote != local:
            sys.exit(f"checksum differs on the Pi: {remote} vs {local}")
        print("checksum ok")
        flags = "-DQ3_QPU" if a.gpu else ""
        sudo = "sudo " if a.gpu else ""
        pr = os.path.basename(a.prompts)
        cmd = (f"cd {a.dir} && gcc -O3 -mcpu=native {flags} -o q3pi_fit q3pi.c -lm && "
               f"{sudo}./q3pi_fit {name} --prompts {pr} --n {a.n} --ctx 1024 --cull 0 --out fit.ids 2>&1 | tail -1; "
               f"vcgencmd measure_temp; vcgencmd get_throttled")
        print(run(ssh + [cmd], capture_output=True, text=True).stdout.strip())
        pout = os.path.join(tmp, "pi.ids")
        run(["scp", "-q", f"{a.host}:{a.dir}/fit.ids", pout])
        same = open(pout).read() == open(xout).read()
        print("tokens: identical to the x86 build" if same else "tokens: DIFFER from the x86 build")
        return 0 if same else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("plan"); q.add_argument("model"); q.add_argument("--target", default="zero-gpu", choices=list(TARGETS))
    q.add_argument("--ctx", type=int, default=1024)
    q = s.add_parser("convert"); q.add_argument("model"); q.add_argument("out"); q.add_argument("--clusters", type=int, default=0)
    q = s.add_parser("check"); q.add_argument("model"); q.add_argument("q3pi"); q.add_argument("ids")
    q.add_argument("--stride", type=int, default=8)
    q = s.add_parser("deploy"); q.add_argument("q3pi"); q.add_argument("prompts")
    q.add_argument("--host", default="pi@192.168.7.2"); q.add_argument("--dir", default="q3/fit")
    q.add_argument("--gpu", action="store_true"); q.add_argument("--n", type=int, default=32)
    a = p.parse_args()
    return {"plan": plan, "convert": convert, "check": check, "deploy": deploy}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
