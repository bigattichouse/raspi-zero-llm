#!/bin/sh
# usage: measure_avr.sh ARCH METHOD KIT  -> prints "cycles cycles0" for 8 calls
set -e
ARCH=$1; M=$2; K=$3; D=$(dirname "$0"); T=$(mktemp -d)
EXTRA=""
[ "$ARCH" = attiny85 ] && EXTRA="-Wl,-Tdata=0x800100 -Wl,--defsym=__stack=0x8ff -Wl,--defsym=__DATA_REGION_LENGTH__=0x800"
avr-gcc -mmcu=$ARCH -Os -g -DMETHOD=$M  -I$D $EXTRA -o $T/b.elf -I$D/../../potato -DN=$4 $D/avr_pot2.c
avr-size -A $T/b.elf | awk '/\.text/{t=$2} /\.data/{d=$2} END{printf "text=%d data=%d ", t, d}'
simavr -m atmega328p -f 16000000 -g $T/b.elf > $T/sim.log 2>&1 &
SP=$!
sleep 0.5
timeout 60 avr-gdb -batch -nx -ex 'target remote :1234' -ex 'break done' -ex 'continue' \
    -ex 'printf "%u %u\n", cycles, cycles0' $T/b.elf 2>&1 | grep -E "^[0-9]+ [0-9]+$|rror" | tail -1
kill $SP 2>/dev/null || true; wait $SP 2>/dev/null || true; sleep 1; rm -rf $T
