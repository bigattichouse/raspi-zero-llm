# 1. PC setup and model download

```sh
git clone https://github.com/bigattichouse/quake3-model && cd quake3-model
python3 -m venv .venv
.venv/bin/pip install torch transformers safetensors numpy huggingface_hub
```

- PyTorch is used only for conversion and checks (CPU-only wheels are enough).
- Gemma is gated: open https://huggingface.co/google/gemma-3-270m-it, accept the license, then
  `.venv/bin/hf auth login` with a read token.

```sh
.venv/bin/hf download google/gemma-3-270m-it --local-dir ../model/gemma-3-270M-it
```

The tools default to `../model/gemma-3-270M-it`; for another path, pass `--model DIR` to
`encode.py` / `decode.py`.

Tested with Python 3.14, torch 2.14, transformers 5.27.
