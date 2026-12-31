# Run a language model on a Raspberry Pi Zero

Gemma 3 270M on a Pi Zero W (1 GHz ARM11, 512 MB), with the small C engine `q3pi` and the Zero's idle GPU.  The goal was to run 270M (about twice the size of other LLMs on raspi zero) at Q8 (twice the Q4 of the others) without sacrificing quality.

| Pi Zero W, Gemma 3 270M, Q8_0 | Tokens/s |
|---|---|
| llama.cpp | 0.25 |
| `q3pi`, CPU | **0.65** |
| `q3pi`, CPU + GPU | **4.47** |

Output is exact: the same tokens as the engine on a PC, bit for bit. No culling, no pruning, no sampling
shortcuts: every weight of the Q8_0 model is used for every token. You CAN run culled (`--cull 0.6`, about
4.9 tokens/s) and squeeze more performance at a loss; see [HACKS.md](HACKS.md).

- [QUICKSTART.md](QUICKSTART.md): the shortest path.
- [HACKS.md](HACKS.md): every trick, its gain, its source.
- [steps/](steps/): detail for each step below.

## You need

A Pi Zero W (or Zero, Pi 1), a micro-SD card and reader, a micro-USB data cable, a Linux PC with Python 3,
and a Hugging Face account.

## Steps

1. **PC setup and model download.** [steps/01_pc_setup.md](steps/01_pc_setup.md)
   ```sh
   python3 -m venv .venv && .venv/bin/pip install torch transformers safetensors numpy huggingface_hub
   .venv/bin/hf download google/gemma-3-270m-it --local-dir ../model/gemma-3-270M-it
   ```
2. **Make the model file.** [steps/02_model_file.md](steps/02_model_file.md)
   ```sh
   .venv/bin/python tools/fit_pi.py plan    ../model/gemma-3-270M-it
   .venv/bin/python tools/fit_pi.py convert ../model/gemma-3-270M-it pi/gemma.q3pi
   ```
3. **Write prompts** (one per line, turned into token ids).
   ```sh
   .venv/bin/python tools/encode.py my_prompts.txt > my_prompts.ids
   ```
4. **Set up the Pi:** Pi OS Lite 32-bit, SSH over USB, `build-essential`. [steps/03_sd_card.md](steps/03_sd_card.md)
5. **Run on the CPU.** [steps/04_cpu_build.md](steps/04_cpu_build.md)
   ```sh
   gcc -O3 -mcpu=native -o q3pi q3pi.c -lm
   ./q3pi gemma.q3pi --prompts my_prompts.ids --n 64 --out answers.ids
   ```
6. **Run on the GPU** (Zero / Pi 1): boot with the display driver off, `gpu_mem=64`, `cma=320M`.
   [steps/05_gpu_build.md](steps/05_gpu_build.md)
   ```sh
   gcc -O3 -mcpu=native -DQ3_QPU -o q3pi_gpu q3pi.c -lm
   sudo ./q3pi_gpu gemma.q3pi --prompts my_prompts.ids --n 64 --out answers.ids
   ```
7. **Read the answers.**
   ```sh
   .venv/bin/python tools/decode.py answers.ids
   ```

`tools/fit_pi.py deploy pi/gemma.q3pi my_prompts.ids --gpu` does steps 5–6 and checks the tokens against
the PC build.

## More

| | |
|---|---|
| [steps/06_exactness.md](steps/06_exactness.md) | What "exact" means and how it is checked |
| [steps/07_options.md](steps/07_options.md) | Other models, lossy speed-ups |
| [steps/08_troubleshooting.md](steps/08_troubleshooting.md) | GPU hangs, a Pi that does not boot, wrong ids |
| [docs/research.md](docs/research.md) | The research behind it |
| [docs/how_others_do_it.md](docs/how_others_do_it.md) | Prior work, credited |
| [CHANGELOG.md](CHANGELOG.md), `experiments/` | Every experiment and its numbers |

## Support More of This Nonsense

I publish all sorts of garage-inventor and local model stuff @ https://medium.com/@bigattichouse/  - Come read my articles and help support this sort of silliness.

To support more of these shenanigans, buy me a [coffee](https://ko-fi.com/bigattichouse).
