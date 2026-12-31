# 3. The SD card and USB networking

The Zero's port marked **USB** (not PWR) is USB OTG: one cable powers the Pi and gives it an Ethernet link
to the PC (the "USB gadget" mode). No Wi-Fi, keyboard or screen needed.

## Flash

Raspberry Pi Imager → **Raspberry Pi OS Lite (32-bit)**. In its settings: hostname (here `q3pi`), user `pi`
with a password or SSH key, SSH on. Tested image: Trixie, 2026-12-25 (armhf).

Or write a prepared image: `sudo pi/flash_sd.sh IMAGE.img /dev/sdX` (writes only to an unmounted USB disk,
asks for the device name, reads back what it wrote).

## Turn on the USB gadget

On the card's boot partition:

- `config.txt`, last line: `dtoverlay=dwc2`
- `cmdline.txt` (one line), after `rootwait`: ` modules-load=dwc2,g_ether`
- Optional, so the PC's interface name stays the same each boot:
  ` g_ether.host_addr=02:00:00:00:00:01 g_ether.dev_addr=02:00:00:00:00:02`

## Connect

Plug in, wait about two minutes on first boot. A new network interface appears on the PC.

- In NetworkManager set that interface to **Shared to other computers**: the Pi gets an address and
  internet through the PC.
- Or give it a static address (PC `192.168.7.1/24`, Pi `192.168.7.2/24` in the Pi's network config).

Then `ssh pi@q3pi.local` (or the static address), and once, with the shared connection:

```sh
sudo apt update && sudo apt install -y build-essential
```

## No internet on the Pi

Build on the PC instead: `zig cc -target arm-linux-musleabihf -mcpu=arm1176jzf_s -O3 -static -o q3pi pi/q3pi.c -lm`
gives a static CPU binary. The 0.65 tokens/s figure is the Pi's own gcc 14 build; the zig build of the
current source is not measured.
