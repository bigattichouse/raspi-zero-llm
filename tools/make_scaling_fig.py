#!/usr/bin/env python3
"""Article figures for E10 (scaling) and the error budget.

figures/scaling_kl.svg  - KL of each approximation on three models (dot plot, log axis)
figures/error_law.svg   - KL against the error of one operation (log-log): slope 2
Data: experiments/scaling_table.csv (tools/compare_models.py) and measured errors.
Palette: the dataviz reference categorical slots 1-3 (validated, light mode);
each model also has its own marker shape, so color is not the only encoding.
"""
import csv, math, os
import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt

plt.rcParams.update({"svg.fonttype": "path", "font.size": 10.5, "font.family": "DejaVu Sans"})
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
SER = ["#2a78d6", "#eb6834", "#1baf7a"]
MARK = ["o", "s", "D"]
MODELS = [("gemma-3-270m", "Gemma 3 270M"), ("qwen3-0.6b", "Qwen3 0.6B"), ("qwen3-1.7b", "Qwen3 1.7B")]
FLOOR = 1e-8

LABEL = {("rsqrt", "quake0"): "rsqrt: Quake seed, no Newton step", ("rsqrt", "quake1"): "rsqrt: Quake seed + 1 Newton step",
         ("rsqrt", "hw0"): "rsqrt: hardware estimate", ("rcp", "seed0"): "rcp: magic seed, no step",
         ("rcp", "seed1"): "rcp: magic seed + 1 step", ("exp", "schraudolph"): "exp: Schraudolph bit hack",
         ("exp", "poly3"): "exp: range-reduced cubic", ("act", "pade3"): "activation: Padé 3",
         ("act", "f16tab"): "activation: fp16 lookup table", ("trig", "poly_lo"): "RoPE sin/cos: short Taylor",
         ("wq", "q8_0"): "weights: Q8_0 (for comparison)", ("wq", "q4_0"): "weights: Q4_0 (for comparison)",
         ("mul", "lmul"): "multiply: L-Mul (log add)", ("mul", "ilm1"): "multiply: ILM, 1 correction",
         ("mul", "ilm2"): "multiply: ILM, 2 corrections", ("mul", "ilm3"): "multiply: ILM, 3 corrections"}

def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, length=0)

def fig_scaling():
    rows = list(csv.DictReader(open("experiments/scaling_table.csv")))
    rows.sort(key=lambda r: float(r["qwen3-1.7b_kl"] or r["gemma-3-270m_kl"]))
    fig, ax = plt.subplots(figsize=(8.6, 6.4), facecolor=SURF)
    style(ax)
    ax.axvspan(1e-10, FLOOR, color="#eeede8", zorder=0)
    ax.text(1.15e-10, len(rows) - 0.35, "below the noise floor\n(same as exact)", color=INK2, fontsize=9, va="top")
    for i, r in enumerate(rows):
        ax.axhline(i, color=GRID, lw=0.8, zorder=1)
        for j, (m, _) in enumerate(MODELS):   # dodge: one sub-row for each model
            if r[f"{m}_kl"]:
                ax.plot(float(r[f"{m}_kl"]), i + (j - 1) * 0.22, MARK[j], color=SER[j], ms=7, mec=SURF, mew=1.2, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([LABEL[(r["factor"], r["level"])] for r in rows], color=INK)
    ax.set_xscale("log")
    ax.set_xlim(1e-10, 2)
    ax.set_xlabel("KL divergence from the exact model (nats per token, log scale)", color=INK2)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], ls="", marker=MARK[j], color=SER[j], ms=8, label=n) for j, (_, n) in enumerate(MODELS)]
    ax.legend(handles=handles, loc="lower right", frameon=False, labelcolor=INK)
    fig.suptitle("Each approximation costs about the same on every model", x=0.02, ha="left", fontsize=14, weight="bold", color=INK)
    ax.set_title("KL of one approximation at a time; the 0.6B and 1.7B Qwen3 models almost coincide",
                 loc="left", fontsize=10, color=INK2, pad=10, x=-0.42)
    fig.tight_layout()
    fig.savefig("figures/scaling_kl.svg", facecolor=SURF)
    if os.environ.get("PREVIEW_DIR"):
        fig.savefig(os.path.join(os.environ["PREVIEW_DIR"], "scaling_kl.png"), dpi=110, facecolor=SURF)
    print("wrote figures/scaling_kl.svg")

def fig_law():
    # Gemma 270M. Error per operation from q3bench (rsqrt: max rel, synthetic) and
    # tools/mulerr.c (multiply: rms rel); KL from E2 and E7 (all sites).
    rsq = [("quake0", 3.438e-2, 4.18e-2), ("quake1", 1.752e-3, 7.80e-5), ("hw0", 3.233e-4, 1.49e-6), ("quake2", 4.72e-6, 7.15e-10)]
    mul = [("mitchell", 5.028e-2, 9.02e-2), ("lmul", 3.172e-2, 6.52e-2), ("ilm1", 1.303e-2, 7.26e-3),
           ("ilm2", 1.797e-3, 1.53e-4), ("ilm3", 2.531e-4, 3.32e-6)]
    fig, ax = plt.subplots(figsize=(7.2, 5.0), facecolor=SURF)
    style(ax)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(INK2)
    ax.axhspan(1e-11, FLOOR, color="#eeede8", zorder=0)
    ax.text(2e-6, 2.5e-9, "noise floor", color=INK2, fontsize=9)
    for j, (name, pts, lab) in enumerate([("rsqrt", rsq, "rsqrt levels (max rel. error)"),
                                           ("mul", mul, "multiply levels (rms rel. error)")]):
        e = [p[1] for p in pts]; k = [p[2] for p in pts]
        # slope-2 line through the geometric mean of the points
        c = math.exp(sum(math.log(kk / ee ** 2) for ee, kk in zip(e, k)) / len(e))
        xs = [min(e) / 2, max(e) * 2]
        ax.plot(xs, [c * x * x for x in xs], color=SER[j], lw=2, alpha=0.35, zorder=2)
        ax.plot(e, k, MARK[j], color=SER[j], ms=8, mec=SURF, mew=1.5, zorder=3, label=lab)
        off = {"lmul": (-30, 4), "mitchell": (8, 2), "quake0": (8, -10)}
        for n, ee, kk in pts:
            ax.annotate(n, (ee, kk), textcoords="offset points", xytext=off.get(n, (7, -3)), fontsize=9, color=INK2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1e-10, 1.0)
    ax.set_xlabel("error of one operation (relative)", color=INK2)
    ax.set_ylabel("model KL (nats per token)", color=INK2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, labelcolor=INK)
    fig.suptitle("Model damage grows with the square of the error", x=0.02, ha="left", fontsize=14, weight="bold", color=INK)
    ax.set_title("Gemma 3 270M; faint lines have slope 2 (KL proportional to error squared)", loc="left", fontsize=10, color=INK2, pad=10)
    fig.tight_layout()
    fig.savefig("figures/error_law.svg", facecolor=SURF)
    if os.environ.get("PREVIEW_DIR"):
        fig.savefig(os.path.join(os.environ["PREVIEW_DIR"], "error_law.png"), dpi=110, facecolor=SURF)
    print("wrote figures/error_law.svg")

fig_scaling()
fig_law()
