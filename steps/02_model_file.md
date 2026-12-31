# 2. The model file (`.q3pi`)

```sh
.venv/bin/python tools/fit_pi.py plan    ../model/gemma-3-270M-it [--target zero-gpu|zero-cpu]
.venv/bin/python tools/fit_pi.py convert ../model/gemma-3-270M-it pi/gemma.q3pi [--clusters 1024]
.venv/bin/python tools/fit_pi.py check   ../model/gemma-3-270M-it pi/gemma.q3pi data/eval.ids
```

## plan

Reads `config.json` and reports: supported or not (Gemma 3, Qwen3, llama-shaped; no mixture of experts, no
hybrid or linear attention), file size (within 0.1 %), KV cache size, and a rough speed (a line through two
measured Pi Zero runs, not a measurement).

Budgets: GPU mode puts the weights in the ~315 MB CMA pool and the KV cache in the ARM's ~100 MB; CPU mode
has ~370 MB for both.

## convert

`tools/make_q3pi.py` underneath. The file holds:

- **Q8_0 weights:** each run of 32 weights is 32 int8 values and one fp16 scale (34 bytes). Error against
  the full model: KL 2.7e-3 for Gemma, no measurable task change ([docs/potato.md](../docs/potato.md)).
- The vocabulary in cluster order, the norms, and the RoPE settings.
- `--clusters 1024`: k-means clusters of the vocabulary (`tools/vocab_clusters.py`). Needed only for the
  lossy `--cull` option ([07_options.md](07_options.md)); without it the file has one cluster.

Gemma 3 270M: 287 MB (290 with clusters), about 10 seconds on a PC. Print a file's checksum with `sha256sum` to compare it after
copying.

## check (optional)

Builds the PC engine without fused multiply-add (the Pi's arithmetic, see [06_exactness.md](06_exactness.md)),
scores a text with it and with the original model in PyTorch fp32, and prints KL and top-1 agreement.
`data/eval.ids` is Gemma-tokenized; for another model make one with `tools/make_eval.py MODEL_DIR OUT_DIR`.
