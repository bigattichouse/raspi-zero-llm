# E24: cycles per token on the simulated AVRs = measured cycles per operation x
# operations per token (shapes from the .q3pi headers; context 128 positions).
import struct, glob
CTX = 128
# measured (simavr): cycles per MAC (int8 x int8, from 64 - 32 MACs) and per exp call
MAC = {"attiny85": {"C multiply (libgcc)": 151.3, "quarter squares (E11)": 50.0, "compiled weights -O2": 28.5},
       "atmega328p": {"C multiply (MULS)": 21.0, "quarter squares (E11)": 50.0, "compiled weights -O2": 15.9}}
EXP = {"attiny85": {"float table8+cubic": 3815, "int16 table+cubic": 1620, "shift-add K20": 2151, "CORDIC K20": 5340},
       "atmega328p": {"float table8+cubic": 2459, "int16 table+cubic": 834, "shift-add K20": 2155, "CORDIC K20": 4732}}
for f in sorted(glob.glob("../../pi/*.q3pi")):
    h = struct.unpack("<12i", open(f, "rb").read(52)[4:])
    G, D, NL, NH, NKV, HD, FF, V = h[1:9]
    QD, KVD = NH * HD, NKV * HD
    lin = NL * (D * QD + 2 * D * KVD + QD * D + 3 * D * FF) + D * V
    att = NL * NH * HD * CTX * 2
    nexp = NL * NH * CTX
    print(f"\n{f.split('/')[-1]}: {lin / 1e6:.1f} M weight MACs + {att / 1e6:.1f} M attention MACs, {nexp} exp per token (ctx {CTX})")
    for cpu in MAC:
        for m, c in MAC[cpu].items():
            print(f"  {cpu:10s} {m:24s} {c * (lin + att) / 1e9:8.2f} G cycles/token  ({c * (lin + att) / 16e6:7.0f} s at 16 MHz)")
        for m, c in EXP[cpu].items():
            print(f"  {cpu:10s} exp {m:20s} {c * nexp / 1e6:8.2f} M cycles/token  ({100 * c * nexp / (MAC[cpu]['quarter squares (E11)'] * (lin + att)):.2f} % of a quarter-square token)")
