#!/bin/sh
# Measure cycles for one dot product: build, run in simavr (atmega328p core),
# stop at done() with avr-gdb, print "cycles cycles0".
# usage: measure.sh ARCH METHOD ILM_K N    (ARCH: attiny85 = no MUL, atmega328p = MUL)
# The attiny85 build (no MUL instruction; C multiply = libgcc routine) runs on the
# atmega328p core of simavr: same instruction timings, a 16-bit Timer1 at clk/1.
set -e
ARCH=$1; M=$2; K=$3; N=$4
D=$(dirname "$0")
T=$(mktemp -d)
# The attiny85 puts data at 0x60, which is I/O space on the atmega328p core
# (Timer1 is at 0x80): move data and stack into the ATmega RAM.
EXTRA=""
[ "$ARCH" = attiny85 ] && EXTRA="-Wl,-Tdata=0x800100 -Wl,--defsym=__stack=0x8ff"
avr-gcc -mmcu=$ARCH -Os -g -DMETHOD=$M -DILM_K=$K -DN=$N -I$D $EXTRA -o $T/b.elf $D/avr_bench.c 2>/dev/null
simavr -m atmega328p -f 16000000 -g $T/b.elf > $T/sim.log 2>&1 &
SP=$!
sleep 0.5
timeout 60 avr-gdb -batch -nx -ex 'target remote :1234' -ex 'break done' -ex 'continue' \
    -ex 'printf "%u %u\n", cycles, cycles0' $T/b.elf 2>&1 | grep -E "^[0-9]+ [0-9]+$|rror" | tail -1
kill $SP 2>/dev/null || true
wait $SP 2>/dev/null || true
sleep 1   # let port 1234 close before the next run
rm -rf $T
