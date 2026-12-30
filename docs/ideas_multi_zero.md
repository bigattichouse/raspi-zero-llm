# Ideas: several Pi Zeros for one model

Ideas only, not built or measured (2026-12-30). The estimates below are reasoning, to be tested.

## Why

One Zero has about 320 MB of GPU-visible memory (the CMA pool): enough for Gemma 3 270M at Q8 (290 MB), not for anything larger. Several Zeros could run a larger model, or the same model faster.

| Model (Q8_0) | Size | Zeros needed |
| --- | --- | --- |
| Gemma 3 270M | 290 MB | 1 (today) |
| Qwen3-0.6B | 639 MB | 2 (3 more comfortably) |
| Qwen3-1.7B | 1.84 GB | about 6 to 7 |

## Two ways to split

| | Tensor parallel (split within each layer) | Pipeline parallel (split by layers) |
| --- | --- | --- |
| Source | TPI-LLM (Li et al., 2024): star all-reduce, because latency, not bandwidth, sets the cost on edge links | GPipe-style layer stages; the simplest split |
| Messages per token | about 2 per layer (about 56 for a 28-layer model) | 1 per board boundary (2 for 3 boards) |
| Speed | each board streams only its share: faster than one board, minus the message latency | sequential: no faster than one big board; it only makes the model fit |
| Rough estimate | Qwen3-0.6B on 2 to 3 Zeros: perhaps 2 to 4 tok/s | Qwen3-1.7B on 6 to 7 Zeros: perhaps 0.5 to 0.8 tok/s |

**Exactness is possible in both.** Pipeline parallel passes the exact hidden state. Tensor parallel normally sums rounded partial results in some order, which changes the rounding. With the E52 exact row sum, the boards can exchange their 64-bit integer accumulators instead, and the combined sum is bit-identical to one machine's.

**Wiring**: a Zero has one USB port, so a hub with each board in USB-gadget networking mode, or the Zero W's Wi-Fi (higher, jumpier latency). Each round trip is perhaps 0.5 to 1 ms over USB.

## Compressing the messages: probably not worth it

A hidden vector is 4 KB (Qwen3-0.6B, fp32) or 8 KB (64-bit exact accumulators). It transfers in about 0.05 to 0.1 ms; the round trip itself costs 0.5 to 1 ms. **The number of messages sets the cost, not their size.**

- **Rotate, transform, de-rotate, exactly**: a float rotation is not bit-reversible (it rounds both ways). Reversible integer transforms are (lifting schemes, as in JPEG 2000's lossless 5/3 wavelet; a reversible integer Hadamard), and with entropy coding they would shrink each message somewhat without loss. Savings: about 0.05 ms per message.
- **Lossy**: rotate into a basis where most of the energy sits in a few coordinates (as Platonic-Context's rotations exploit), send those, de-rotate: maybe 4x to 10x smaller messages, with a quality cost to measure. It saves little time for the same reason.
- Worth revisiting only for a bandwidth-starved link: a slow radio, or many boards sharing one Wi-Fi channel.

## A cross-model hand-off (speculative)

From `../Platonic-Context` (frozen LMs retrieve by meaning with their early-middle token states; a cheap rotation lets other models read them): a small model on one Zero runs its first layers, and its layer-8 state, rotated into a larger model's space, is fed to the larger model's later layers on other boards. Lossy, and a research question in its own right (does a rotated small-model state work as a larger model's mid-layer input?), not a speed trick.
