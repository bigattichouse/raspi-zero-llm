#!/bin/sh
# Run q3gpu politely on a shared GPU: low CPU priority, a time limit,
# a VRAM check in the program, and no run when the junction is at 100 C or more.
cd "$(dirname "$0")/.."
J=$(rocm-smi --showtemp 2>/dev/null | awk -F': ' '/junction/ {print int($NF)}' | head -1)
if [ -n "$J" ] && [ "$J" -ge 100 ]; then
    echo "junction ${J} C >= 100 C: not running"; exit 4
fi
echo "junction before: ${J:-unknown} C"
nice -n 19 timeout 120 ./q3gpu "$@"
rc=$?
echo "exit $rc; junction after: $(rocm-smi --showtemp 2>/dev/null | awk -F': ' '/junction/ {print int($NF)}' | head -1) C"
exit $rc
