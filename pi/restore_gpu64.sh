#!/bin/sh
# Restore the Pi Zero's boot config from config.txt.gpu64 (GPU mode, gpu_mem=64) on an SD card
# in a USB reader. Run on the PC: sh pi/restore_gpu64.sh [/dev/sdX1]   (default /dev/sdb1)
set -e
DEV=${1:-/dev/sdb1}
[ "$(lsblk -no LABEL "$DEV" 2>/dev/null)" = bootfs ] || { echo "$DEV is not the Pi's bootfs partition"; exit 1; }
M=$(lsblk -no MOUNTPOINTS "$DEV" | head -1)
if [ -z "$M" ]; then
    udisksctl mount -b "$DEV" >/dev/null 2>&1 || sudo udisksctl mount -b "$DEV" >/dev/null
    M=$(lsblk -no MOUNTPOINTS "$DEV" | head -1)
fi
[ -n "$M" ] || { echo "could not mount $DEV"; exit 1; }
[ -f "$M/config.txt.gpu64" ] || { echo "no $M/config.txt.gpu64"; exit 1; }
grep -q '^gpu_mem=64$' "$M/config.txt.gpu64" || { echo "config.txt.gpu64 does not say gpu_mem=64: not touching it"; exit 1; }
echo "before: $(grep -n '^gpu_mem' "$M/config.txt")"
cp "$M/config.txt" "$M/config.txt.gpu368" 2>/dev/null || sudo cp "$M/config.txt" "$M/config.txt.gpu368"
cp "$M/config.txt.gpu64" "$M/config.txt" 2>/dev/null || sudo cp "$M/config.txt.gpu64" "$M/config.txt"
echo "after:  $(grep -n '^gpu_mem' "$M/config.txt")"
sync
udisksctl unmount -b "$DEV" >/dev/null 2>&1 || sudo udisksctl unmount -b "$DEV" >/dev/null
echo "done: unmounted, put the card back in the Pi"
