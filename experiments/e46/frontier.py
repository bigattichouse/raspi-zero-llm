# E46 first pass: per-layer kernel/format choice for Qwen3-1.7B on the ATtiny85, from data already measured.
# Quality: E22 scan (extra KL of one layer at q4_0, the rest q8_0; KLs add, spec section 9).
# Cost (cycles per weight, measured in simavr): 4-bit pairs through the lookup table (E26: 25 per pair + 9,200 per
# 256-entry table per input pair); exact 8-bit through a lookup table (one 256-entry product table per input, built
# by additions only, 2,588 cycles measured (avr_lut.c METHOD 3); one lookup + add, 25 cycles, per weight);
# quarter squares (50); compiled (28.5).
import json
D, QD, KVD, FF, NL, V = 2048, 2048, 1024, 6144, 28, 151936
scan = {}
for l in open("experiments/e22/scan.txt"):
    k, j = l.split(" ", 1); scan[k] = json.loads(j)["kl_mean"]
base = scan["q8"]
# per layer: (input width, total rows reading it) for the four distinct inputs
inputs = [(D, QD + 2 * KVD), (QD, D), (D, 2 * FF), (FF, D)]
w_layer = sum(i * r for i, r in inputs)
def cyc_lut4(): return sum(i * r / 2 * 25 + i / 2 * 9200 for i, r in inputs)
def cyc_lut8(): return sum(i * r * 25 + i * 2588 for i, r in inputs)
cyc = {"q8 quarter squares": w_layer * 50.0, "q8 compiled": w_layer * 28.5, "q8 lookup (exact)": cyc_lut8(), "q4 lookup": cyc_lut4()}
head = D * V   # LM head stays 8-bit (tied embedding); its cost per method
head_c = {"q8 quarter squares": head * 50.0, "q8 lookup (exact)": head * 25 + D * 2588, "q4 lookup": head * 12.5 + D / 2 * 9200}
print("cycles per layer (M):", {k: round(v / 1e6) for k, v in cyc.items()})
# greedy: start all layers at q8 lookup; move the layers with the least extra KL per cycle saved to q4 lookup
gain = cyc["q8 lookup (exact)"] - cyc["q4 lookup"]
order = sorted(range(NL), key=lambda l: scan[f"L{l}"] - base)
kl, rows = base, []
total = NL * cyc["q8 lookup (exact)"] + head_c["q8 lookup (exact)"]
rows.append((0, kl, total))
for n, l in enumerate(order, 1):
    kl += scan[f"L{l}"] - base; total -= gain
    rows.append((n, kl, total))
print("\nQwen3-1.7B on the ATtiny85, cycles per token (G), LM head at 8-bit lookup:")
print(f"  all q8, quarter squares:      {(NL * cyc['q8 quarter squares'] + head_c['q8 quarter squares']) / 1e9:6.1f} G   KL {base:.1e}")
print(f"  all q8, compiled weights:     {(NL * cyc['q8 compiled'] + head * 28.5) / 1e9:6.1f} G   KL {base:.1e}   (55 bytes of code per weight)")
for n, k, t in rows:
    if n in (0, 4, 8, 12, 16, 20, 28):
        print(f"  {n:2d} layers q4 lookup, rest q8 lookup: {t / 1e9:6.1f} G   predicted KL {k:.1e}")
json.dump(dict(order=[f"L{l}" for l in order], rows=rows), open("experiments/e46/frontier.json", "w"))
