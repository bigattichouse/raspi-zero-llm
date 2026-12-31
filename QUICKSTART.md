# Quick start

Gemma 3 270M on a Pi Zero W. Details for each part are in [steps/](steps/).

**PC**

```sh
git clone https://github.com/bigattichouse/quake3-model && cd quake3-model
python3 -m venv .venv && .venv/bin/pip install torch transformers safetensors numpy huggingface_hub
.venv/bin/hf auth login            # accept the license at huggingface.co/google/gemma-3-270m-it first
.venv/bin/hf download google/gemma-3-270m-it --local-dir ../model/gemma-3-270M-it
.venv/bin/python tools/fit_pi.py convert ../model/gemma-3-270M-it pi/gemma.q3pi
printf 'Why is the sky blue?\n' > my_prompts.txt
.venv/bin/python tools/encode.py my_prompts.txt > my_prompts.ids
```

**SD card:** Raspberry Pi Imager → Pi OS Lite (32-bit), hostname `q3pi`, user `pi`, SSH on. On the boot
partition: add `dtoverlay=dwc2` to `config.txt`, and ` modules-load=dwc2,g_ether` after `rootwait` in
`cmdline.txt`. Plug the Pi's **USB** port (not PWR) into the PC; share the PC's connection with the new
interface ([steps/03_sd_card.md](steps/03_sd_card.md)).

**Copy and run (CPU, ~0.65 tokens/s)**

```sh
scp pi/q3pi.c pi/q3qpu.h pi/q3qpu_code.h pi/gemma.q3pi my_prompts.ids pi@q3pi.local:
ssh pi@q3pi.local
sudo apt install -y build-essential
gcc -O3 -mcpu=native -o q3pi q3pi.c -lm
./q3pi gemma.q3pi --prompts my_prompts.ids --n 64 --out answers.ids
```

Back on the PC: `scp pi@q3pi.local:answers.ids . && .venv/bin/python tools/decode.py answers.ids`

**GPU (~4.5 tokens/s).** Back up and edit the boot files, then reboot:
- `/boot/firmware/config.txt`: `#` before `dtoverlay=vc4-kms-v3d`; add `gpu_mem=64` and `disable_fw_kms_setup=1`.
- `/boot/firmware/cmdline.txt`: add ` cma=320M` at the end.

```sh
gcc -O3 -mcpu=native -DQ3_QPU -o q3pi_gpu q3pi.c -lm
sudo ./q3pi_gpu gemma.q3pi --prompts my_prompts.ids --n 64 --out answers.ids
```

If the Pi stops answering: unplug and replug it ([steps/08_troubleshooting.md](steps/08_troubleshooting.md)).
