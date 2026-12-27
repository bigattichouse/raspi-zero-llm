# E26: cycles per token of the vq2 codebook dot product on the simulated AVRs, against the
# E11/E24 methods. Lookup: 25 cycles per weight pair; build: one 256-entry table per input
# pair per token, shared by every matrix that reads the same input (q/k/v; gate/up).
import struct, glob
LOOK = {"attiny85": 25.0, "atmega328p": 25.0}           # avr_lut_results.txt: (1662 - 862) / 32
BUILD = {"attiny85": 9200, "atmega328p": 7223}         # per table, C multiply build
OTHER = {"attiny85": {"C multiply": 151.3, "quarter squares": 50.0, "compiled weights": 28.5},
         "atmega328p": {"C multiply (MULS)": 21.0, "quarter squares": 50.0, "compiled weights": 15.9}}
for f in sorted(glob.glob("../../pi/*.q3pi")):
    h = struct.unpack("<12i", open(f, "rb").read(52)[4:])
    fl, D, NL, NH, NKV, HD, FF, V = h[1:9]
    QD, KVD = NH * HD, NKV * HD
    macs = NL * (D * QD + 2 * D * KVD + QD * D + 3 * D * FF) + D * V
    inputs = NL * (D + QD + D + FF) + D          # distinct matmul inputs per token (qkv, o, gate/up, down; LM head)
    print(f"\n{f.split('/')[-1]}: {macs / 1e6:.0f} M weight MACs, {inputs // 2} tables per token")
    for cpu in LOOK:
        look, build = macs / 2 * LOOK[cpu], inputs / 2 * BUILD[cpu]
        tot = look + build
        print(f"  {cpu:10s} vq2 lookup {look / 1e9:.2f} G + build {build / 1e9:.2f} G = {tot / 1e9:.2f} G cycles/token ({tot / macs:.1f} cycles/weight)")
        for m, c in OTHER[cpu].items():
            print(f"  {cpu:10s} {m:20s} {c * macs / 1e9:6.2f} G cycles/token  (vq2 is {c * macs / tot:.1f}x faster)")
