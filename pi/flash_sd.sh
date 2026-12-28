#!/bin/bash
# Write a prepared Raspberry Pi OS image to an SD card in a USB reader.
# Usage: sudo pi/flash_sd.sh IMAGE.img /dev/sdX
# It refuses a device that is not on USB or that has a mounted partition,
# and asks you to type the device name before it writes.
set -euo pipefail

img=${1:?usage: sudo $0 IMAGE.img /dev/sdX}
dev=${2:?usage: sudo $0 IMAGE.img /dev/sdX}
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
[ -f "$img" ] || { echo "no image: $img"; exit 1; }
[ -b "$dev" ] || { echo "not a block device: $dev"; exit 1; }
[ "$(lsblk -dno TYPE "$dev")" = disk ] || { echo "$dev is not a whole disk"; exit 1; }
[ "$(lsblk -dno TRAN "$dev")" = usb ] || { echo "$dev is not on USB; refusing"; exit 1; }
if lsblk -no MOUNTPOINTS "$dev" | grep -q .; then
    echo "$dev has mounted partitions; unmount them first"; exit 1
fi

lsblk -o NAME,SIZE,TYPE,TRAN,VENDOR,MODEL,FSTYPE,LABEL "$dev"
echo
echo "ALL DATA ON $dev WILL BE ERASED."
read -r -p "Type the device name ($dev) to continue: " answer
[ "$answer" = "$dev" ] || { echo "aborted"; exit 1; }

wipefs -a "$dev" >/dev/null
dd if="$img" of="$dev" bs=4M conv=fsync status=progress
sync
partprobe "$dev" 2>/dev/null || true

# Read back the bytes just written and compare.
bytes=$(stat -L -c %s "$img")   # -L: size of the image, not of a symlink to it
blockdev --flushbufs "$dev"   # read from the card, not the page cache
echo "verifying $bytes bytes"
if cmp -n "$bytes" "$img" "$dev"; then
    echo "verify OK. Eject the card, put it in the Pi, and connect the Pi's USB data port (the inner one) to this computer."
else
    echo "verify FAILED"; exit 1
fi
