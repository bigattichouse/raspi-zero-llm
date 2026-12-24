#!/usr/bin/env python3
"""Write one SVG for each section of the math (figures/formulas/*.svg).

Each SVG shows the exact function and each tested level. The annotations
come from the measured data:
  - function error: experiments/bench_synth.csv (q3bench, synthetic inputs)
  - model effect:   experiments/e2_ofat_results.csv (KL and top-1, one factor at a time)
Glyphs are written as paths, so the files need no fonts.
"""
import csv
import os
import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

plt.rcParams["svg.fonttype"] = "path"
plt.rcParams["mathtext.fontset"] = "cm"

OUT = "figures/formulas"
INK, MUTED, ACCENT = "#1a1a1a", "#666666", "#9a3412"

# ---------- measured data ----------
bench = {}
COLS = ["factor", "level", "simd", "dist", "n", "max_abs", "max_rel", "rms", "p99_abs", "max_ulp", "ns_per_elem"]
rows = list(csv.reader(open("experiments/bench_synth.csv")))[1:]
for f in rows:
    extra = len(f) - len(COLS)          # older files: a comma inside the dist name
    if extra > 0:
        f = f[:3] + [",".join(f[3:4 + extra])] + f[4 + extra:]
    r = dict(zip(COLS, f))
    if r["simd"] == "scalar":
        bench.setdefault((r["factor"], r["level"]), r)   # first distribution only

kl = {}
d = list(csv.DictReader(open("experiments/e2_ofat_design.csv")))
res = {r["run_id"]: r for r in csv.DictReader(open("experiments/e2_ofat_results.csv"))}
for row in d:
    ch = [(k, v) for k, v in row.items() if k != "run_id" and v not in ("exact", "scalar")]
    if len(ch) == 1:
        kl[ch[0]] = res[row["run_id"]]
    elif len(ch) == 2 and dict(ch).get("gelu") == "sigexp":
        kl[("gelu", "sigexp+" + dict(ch)["exp"])] = res[row["run_id"]]


def note(factor, level, err="max_rel", bench_level=None, kl_level=None):
    parts = []
    b = bench.get((factor, bench_level or level))
    if b:
        name = {"max_rel": "max rel err", "max_abs": "max abs err"}[err]
        parts.append(f"{name} {float(b[err]):.1e}")
    k = kl.get((factor, kl_level or level))
    if k:
        parts.append(f"model KL {float(k['kl_mean']):.1e}, top-1 {100 * float(k['top1_agree']):.2f}%")
    return "   ·   ".join(parts)


# ---------- renderer ----------
def render(name, title, rows, subtitle=None, width=11.0):
    """rows: list of (label, latex, note). label None = a plain formula line."""
    line_h = 0.62
    h = 0.9 + (0.35 if subtitle else 0) + sum(line_h + (0.28 if n else 0) for _, _, n in rows)
    fig = plt.figure(figsize=(width, h))
    y = h - 0.45
    fig.text(0.25 / width, y / h, title, fontsize=17, color=INK, weight="bold", va="center")
    y -= 0.38
    if subtitle:
        fig.text(0.25 / width, y / h, subtitle, fontsize=10.5, color=MUTED, va="center")
        y -= 0.35
    for label, tex, nt in rows:
        y -= line_h * 0.55
        if label:
            fig.text(0.25 / width, y / h, label, fontsize=11.5, color=ACCENT, va="center", family="monospace")
        fig.text(2.0 / width, y / h, tex, fontsize=15, color=INK, va="center")
        if nt:
            y -= 0.30
            fig.text(2.0 / width, y / h, nt, fontsize=9.5, color=MUTED, va="center")
        y -= line_h * 0.45
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".svg")
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    if os.environ.get("PREVIEW_DIR"):   # PNG copies for a visual check
        fig.savefig(os.path.join(os.environ["PREVIEW_DIR"], name + ".png"), dpi=110,
                    facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", path)


# ---------- sections ----------
render("01_rsqrt", "Inverse square root (RMSNorm)", [
    ("exact", r"$y = 1/\sqrt{x}$", note("rsqrt", "exact")),
    ("quake0", r"$i \leftarrow \mathtt{0x5F3759DF} - (\,\mathrm{bits}(x) \gg 1\,),\quad y = \mathrm{float}(i)$",
     note("rsqrt", "quake0")),
    ("quake1", r"$y \leftarrow y\,\left(\frac{3}{2} - \frac{1}{2}\,x\,y^{2}\right)$   (one Newton step)",
     note("rsqrt", "quake1")),
    ("quake2", r"$y \leftarrow y\,\left(\frac{3}{2} - \frac{1}{2}\,x\,y^{2}\right)$   (two Newton steps)",
     note("rsqrt", "quake2")),
    ("hw0", r"$y = \mathrm{rsqrtss}(x)$   (12-bit hardware estimate)", note("rsqrt", "hw0")),
    ("hw1", r"$y = \mathrm{rsqrtss}(x)$, then one Newton step", note("rsqrt", "hw1")),
], subtitle="bits(x) reads the IEEE-754 float as an integer; float(i) is the reverse.")

render("02_rmsnorm", "Where rsqrt is used: RMSNorm", [
    (None, r"$\mathrm{RMSNorm}(\mathbf{x}) = \mathbf{x}\cdot \mathrm{rsqrt}\!\left(\frac{1}{n}\sum_{j=1}^{n} x_j^{2} + \epsilon\right)\cdot(1 + \mathbf{w})$", None),
    (None, r"$n = 640$ (hidden), $256$ (q/k heads),   $\epsilon = 10^{-6}$", None),
], subtitle="Gemma 3 has 4 norms per layer plus q_norm and k_norm; one rsqrt for each row. A rsqrt error scales the whole row.")

render("03_rcp", "Reciprocal (softmax 1/sum)", [
    ("exact", r"$y = 1/x$", note("rcp", "exact")),
    ("seed0", r"$i \leftarrow \mathtt{0x7EF311C3} - \mathrm{bits}(x),\quad y = \mathrm{float}(i)$", note("rcp", "seed0")),
    ("seed1", r"$y \leftarrow y\,(2 - x\,y)$   (one Newton step)", note("rcp", "seed1")),
    ("seed2", r"$y \leftarrow y\,(2 - x\,y)$   (two Newton steps)", note("rcp", "seed2")),
    ("hw0", r"$y = \mathrm{rcpss}(x)$   (12-bit hardware estimate)", note("rcp", "hw0")),
    ("hw1", r"$y = \mathrm{rcpss}(x)$, then one Newton step", note("rcp", "hw1")),
], subtitle="The Newton step squares the relative error: e' = e^2.")

render("04_exp", "Exponential (attention softmax)", [
    ("exact", r"$y = e^{x}$", note("exp", "exact")),
    ("schraudolph", r"$\mathrm{bits}(y) = \mathrm{round}(a\,x + b),\quad a = \frac{2^{23}}{\ln 2},\quad b = 127\cdot 2^{23} - 486411$",
     note("exp", "schraudolph")),
    ("poly3 / poly5", r"$x\,\log_2 e = n + f,\quad n = \lfloor x \log_2 e \rfloor,\quad f \in [0, 1)$", None),
    (None, r"$e^{x} = 2^{n}\cdot 2^{f} \approx \mathrm{float}\!\left((n + 127) \ll 23\right)\cdot \sum_{k=0}^{d} c_k\,f^{k}$", None),
    ("poly3", r"$c = (0.99993,\ 0.69583,\ 0.22607,\ 0.07802)$", note("exp", "poly3")),
    ("poly5", r"$c = (1.0,\ 0.69315,\ 0.24015,\ 0.05583,\ 0.00899,\ 0.00188)$", note("exp", "poly5")),
], subtitle="Input is clamped to [-87, 88]. Coefficients: near-minimax fit of relative error (Lawson IRLS), tools/fit_coeffs.py.")

render("05_softmax", "Where exp and rcp are used: attention softmax", [
    (None, r"$s_j = \frac{\mathbf{q}\cdot\mathbf{k}_j}{\sqrt{256}},\qquad m = \max_j s_j$", None),
    (None, r"$p_j = \exp(s_j - m)\cdot \mathrm{rcp}\!\left(\sum_k \exp(s_k - m)\right)$", None),
    (None, r"$\mathbf{o} = \sum_j p_j\,\mathbf{v}_j$", None),
], subtitle="exp runs once for each key; rcp runs once for each query row and head.")

render("06_gelu", "GELU activation (MLP)", [
    ("exact", r"$\mathrm{GELU}(x) = \frac{x}{2}\left(1 + \tanh u\right),\quad u = \sqrt{2/\pi}\,\left(x + 0.044715\,x^{3}\right)$",
     note("gelu", "exact", "max_abs")),
    ("pade3", r"$\tanh u \approx \frac{u\,(27 + u^{2})}{27 + 9u^{2}},\quad |u| \leq 3$", note("gelu", "pade3", "max_abs")),
    ("pade7", r"$\tanh u \approx \frac{u\,(135135 + 17325u^{2} + 378u^{4} + u^{6})}{135135 + 62370u^{2} + 3150u^{4} + 28u^{6}},\quad |u| \leq 4.97$",
     note("gelu", "pade7", "max_abs")),
    ("sigexp", r"$\frac{1}{2}(1 + \tanh u) = \sigma(2u)\quad\Rightarrow\quad \mathrm{GELU}(x) = \frac{x}{1 + e^{-2u}}$",
     note("gelu", "sigexp+exact", "max_abs", kl_level="sigexp")),
    (None, r"$e^{-2u}$ uses the selected exp level", "sigexp+poly3: " + note("gelu", "sigexp+poly3", "max_abs")),
    ("f16tab", r"$\mathrm{GELU}(x) \approx T\left[\,\mathrm{fp16}(x)\,\right],\quad T$ = 65536-entry table", note("gelu", "f16tab", "max_abs")),
], subtitle="f16tab is the method of the ggml CPU backend: round the input to fp16, then look up the result.")

render("07_rope_trig", "Rotary position embedding: sin and cos", [
    (None, r"$\theta_{p,i} = p\cdot b^{-2i/256},\qquad b = 10^{4}\ \mathrm{(local)},\ 10^{6}\ \mathrm{(global)}$", None),
    (None, r"$x'_i = x_i\cos\theta - x_{i+128}\sin\theta,\qquad x'_{i+128} = x_{i+128}\cos\theta + x_i\sin\theta$", None),
    ("reduction", r"$q = \mathrm{round}(2\theta/\pi),\quad r = \theta - q\,(C_1 + C_2 + C_3),\quad r \in [-\pi/4,\ \pi/4]$", None),
    ("poly_hi", r"$\sin r \approx r - \frac{r^{3}}{3!} + \frac{r^{5}}{5!} - \frac{r^{7}}{7!},\qquad \cos r \approx 1 - \frac{r^{2}}{2!} + \frac{r^{4}}{4!} - \frac{r^{6}}{6!} + \frac{r^{8}}{8!}$",
     note("trig", "poly_hi", "max_abs")),
    ("poly_lo", r"$\sin r \approx r - \frac{r^{3}}{3!},\qquad \cos r \approx 1 - \frac{r^{2}}{2!} + \frac{r^{4}}{4!}$",
     note("trig", "poly_lo", "max_abs")),
], subtitle="C1 + C2 + C3 = pi/2 in three parts (Cody-Waite), so q*C1 is exact. The quadrant q mod 4 selects the signs.")

render("08_weight_quant", "Weight quantization (for comparison)", [
    ("q8_0", r"$d = \frac{\max_i |w_i|}{127},\quad q_i = \mathrm{round}(w_i/d) \in [-127, 127],\quad \hat{w}_i = q_i\,d$", None),
    ("q4_0", r"$d = \frac{w_{\max}}{-8},\quad q_i = \min\!\left(15,\ \lfloor w_i/d + 8.5 \rfloor\right),\quad \hat{w}_i = (q_i - 8)\,d$", None),
], subtitle="ggml block formats: 32 weights for each block, one fp16 scale d. w_max is the signed weight of largest magnitude.")

render("09_mul_planned", "Planned: approximate multiply in the dot products", [
    ("mitchell", r"$\mathrm{bits}(a\,b) \approx \mathrm{bits}(|a|) + \mathrm{bits}(|b|) - \mathtt{0x3F800000},\quad \mathrm{sign} = s_a \oplus s_b$", None),
    (None, r"$\mathrm{because}\quad \mathrm{bits}(x) \approx 2^{23}\,(\log_2 x + 127 - \mu)$", None),
    ("lmul", r"$(1 + m_a)(1 + m_b) \approx 1 + m_a + m_b + 2^{-l(k)}$   (L-Mul: constant correction for $m_a m_b$)", None),
], subtitle="One integer add replaces one float multiply. Accumulation stays fp32 addition. Status: not run yet.")

render("10_error_budget", "Measuring 'close enough'", [
    ("KL", r"$\mathrm{KL}_t = \sum_{v=1}^{262144} p_{\mathrm{ref}}(v)\,\left[\log p_{\mathrm{ref}}(v) - \log p_{\mathrm{approx}}(v)\right]$", None),
    ("small error", r"$\mathrm{KL} \approx \frac{1}{2}\,\delta^{\top} F\,\delta \ \propto\ \varepsilon^{2}$   (F: Fisher information)", None),
    ("budget", r"$\mathrm{KL}_{\mathrm{total}} \approx \sum_{f} c_f\,\varepsilon_f^{2}$", None),
], subtitle="Measured: KL tracks (max error)^2 over 8 decades; combined KL = sum of single-factor KL within 7% (58 configurations). Noise floor 2e-9.")
