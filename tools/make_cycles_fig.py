#!/usr/bin/env python3
"""Cycles per weight of each multiply method on the simulated AVRs.

figures/cycles_per_weight.svg (and .png): dot plot (one row per method, a marker per CPU), log axis.
Data: docs/potato.md (E11), experiments/e24, e24d, e26 (simavr, avr-gcc 14.3).
The codebook value includes building its per-token tables, amortized over Gemma 3 270M.
Palette: the dataviz reference categorical slots 1-2 (as tools/make_scaling_fig.py).
"""
import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt
import matplotlib.ticker

plt.rcParams.update({"svg.fonttype": "path", "font.size": 10.5, "font.family": "DejaVu Sans"})
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e4e3de"
SER = ["#2a78d6", "#eb6834"]
# (label, ATtiny85, ATmega328P), slowest first
ROWS = [("Shift-and-add loop (E11)", 431.8, 132.5),
        ("C multiply: libgcc / MULS (E11)", 151.3, 21.0),
        ("Log / antilog tables, approx. (E11)", 146.5, 146.5),
        ("Quarter-square table (E11)", 50.0, 50.0),
        ("Codes ±2^a ± 2^b (E24d)", 49.4, 49.4),
        ("Compiled weights, -O2 (E24c)", 28.5, 15.9),
        ("Codebook, 2 weights per byte (E26)", 13.9, 13.6)]
CPUS = ["ATtiny85 (no multiplier)", "ATmega328P (2-cycle MULS)"]

fig, ax = plt.subplots(figsize=(8.6, 4.6), facecolor=SURF)
ax.set_facecolor(SURF)
MARK = ["o", "s"]
for i, (lab, *vals) in enumerate(ROWS):
    y = len(ROWS) - 1 - i
    off = (0.14, -0.14)
    ax.plot(vals, [y + off[0], y + off[1]], color=GRID, linewidth=2, zorder=1)
    for s_, v in enumerate(vals):
        ax.scatter(v, y + off[s_], s=70, marker=MARK[s_], color=SER[s_], edgecolor=SURF, linewidth=1.5, zorder=3,
                   label=CPUS[s_] if i == 0 else None)
    lo, hi = min(vals), max(vals)
    if lo == hi:
        ax.text(hi * 1.12, y, f"{hi:g} (both)", va="center", ha="left", fontsize=9, color=INK2)
    else:
        ax.text(lo / 1.12, y + off[vals.index(lo)], f"{lo:g}", va="center", ha="right", fontsize=9, color=INK2)
        ax.text(hi * 1.12, y + off[vals.index(hi)], f"{hi:g}", va="center", ha="left", fontsize=9, color=INK2)
ax.set_yticks(range(len(ROWS)))
ax.set_yticklabels([r[0] for r in reversed(ROWS)], color=INK)
ax.set_ylim(-0.6, len(ROWS) - 0.4)
ax.set_xscale("log")
ax.set_xlim(7, 700)
ax.set_xticks([10, 20, 50, 100, 200, 500])
ax.set_xticklabels(["10", "20", "50", "100", "200", "500"])
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xlabel("cycles per weight (log scale; lower is faster)", color=INK2)
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", colors=MUTED, length=0)
fig.suptitle("The codebook dot product is the fastest multiply on both AVRs", x=0.012, y=0.985, ha="left",
             fontsize=12.5, color=INK, fontweight="bold")
fig.text(0.012, 0.915, "Exact int8 multiply-add except where noted; simavr, avr-gcc 14.3. "
         "The codebook includes its per-token table build (Gemma 3 270M).", fontsize=8.8, color=INK2)
fig.legend(loc="upper left", bbox_to_anchor=(0.006, 0.895), ncol=2, frameon=False, labelcolor=INK2, fontsize=9.5,
           handletextpad=0.3, columnspacing=1.5)
fig.tight_layout(rect=(0, 0, 1, 0.87))
for ext in ("svg", "png"):
    fig.savefig(f"figures/cycles_per_weight.{ext}", facecolor=SURF, dpi=150)
print("wrote figures/cycles_per_weight.svg, .png")
