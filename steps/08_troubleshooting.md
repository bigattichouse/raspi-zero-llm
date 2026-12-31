# 8. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `q3pi.local` not found | USB gadget not up, or the PC interface has no address | wait 2 min on first boot; check `dtoverlay=dwc2` and `modules-load=dwc2,g_ether`; set the interface to "Shared" or static 192.168.7.1/24 |
| Pi does not come back after a GPU-mode edit | `gpu_mem` too large, or a typo in `cmdline.txt` (it must stay one line) | SD card in the PC, restore the backups (`pi/restore_gpu64.sh` restores a `config.txt.gpu64`) |
| `q3qpu: /dev/vcio or /dev/mem (run as root)` | not root | `sudo` |
| `no V3D ... is vc4-kms-v3d on?` | the KMS driver still owns the GPU | `#` before `dtoverlay=vc4-kms-v3d`, reboot |
| `q3qpu: QPU timeout`, or the Pi stops answering | a GPU hang | unplug and replug |
| GPU build slow, few matrices "in GPU memory" | no `cma=320M`, or the pool is fragmented | check `cat /proc/cmdline`; reboot, then run before anything else (even a `gcc` build can scatter pinned pages through the pool: 3.0 instead of 4.47 tokens/s, E62) |
| `token id N outside the vocabulary` | prompt ids made for another model | `tools/encode.py --model` with this model |
| `unknown header flags` | a file from a newer converter or a Morse model | convert again with this repo's `fit_pi.py` |
| CPU build slower than 0.65 tokens/s | the Pi is in GPU mode (less RAM: the file pages in and out) | restore the normal boot files |
| Garbled text | `decode.py` with another model's tokenizer | `decode.py --model MODEL_DIR` |
