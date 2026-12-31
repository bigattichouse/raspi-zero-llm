# 7. Other models and lossy options

## Other models

Run `tools/fit_pi.py plan MODEL_DIR` first. Supported: Gemma 3, Qwen3, llama-shaped dense models with
softmax attention.

| Model | Q8 file | Pi Zero | PC, 1 thread (i7-10700) |
|---|---|---|---|
| Gemma 3 270M | 290 MB | fits: 0.65 (CPU), 4.47 (GPU) tokens/s | 35 tokens/s |
| Qwen3-0.6B | 639 MB | does not fit | 15 |
| Qwen3-1.7B | 1,838 MB | does not fit | 5.7 |
| MiniCPM5-2B | 2,684 MB | does not fit | — |

Prompts must be tokenized for the model: `tools/encode.py --model MODEL_DIR`. Ids from another model are
rejected ("token id outside the vocabulary").

Bigger models on a Zero would need fewer bits per weight (lossy, not run yet) or reading weights from the
SD card each token (exact, several seconds per token, not run yet): [docs/next_experiments.md](../docs/next_experiments.md) E47a, E49.

## Lossy speed-ups (opt-in)

| Option | Gain (GPU build) | Cost |
|---|---|---|
| `--cull 0.6`: score the likeliest 60 % of the vocabulary, by cluster (needs `convert --clusters 1024`) | 4.47 → ~4.9 tokens/s | 1 of 40 chat answers changed |
| `--cull 0.3` | CPU build 0.65 → 1.03 | 7 of 40 answers changed |

On the CPU build `--cull 0.6` gives 0.65 → 0.81. Measurements and the planned 4-bit options:
[docs/lossy_options.md](../docs/lossy_options.md).
