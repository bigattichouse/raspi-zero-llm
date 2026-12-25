# Summary: Quake-style math for small LLMs

Quake-style "fast and close enough" math works for LLMs: combined with the other game-engine tricks, a model needs 3.8x less memory and gives the same answers, so a small machine can run a model one size class larger.

## The question

Can approximating the math (not only the weights) make LLMs run on small hardware, without changing what they say?

## The final "potato stack"

| Part | From |
| --- | --- |
| Q8 weights and int8 activations (integer dot products) | fixed-point math (Doom, Quake) |
| rsqrt: table seed + one Newton step | fast inverse square root (Quake III Arena) |
| exp: 8-entry table + cubic; reciprocal: table seed + one Newton step | lookup tables (Doom era) |
| GELU / SiLU: unbiased 1,024-segment interpolation table | exact on a grid, interpolate between (Quake perspective correction; Halo 3 lightmap grids) |
| int8 keys and values for context older than 128 tokens | cheaper detail for distant objects (Quake, mipmapping) |
| skip attention terms below e^-12 of the maximum | zero overdraw (Quake span buffer) |

## What it achieves (measured)

| | Full precision | Potato stack |
| --- | --- | --- |
| Memory (Gemma 3 270M) | 1,099 MB | 290 MB (3.8x smaller) |
| Decode, one CPU core | 52 ms/token | 28 ms/token (1.8x faster) |
| Accuracy, ARC-Easy / HellaSwag, 3 models | baseline | 0 to −0.6 points, every 95 % interval includes zero |
| Same answer as the exact model | — | 95 % to 98 % of questions |

On small machines (memory from file sizes; speed estimated, not yet measured on the boards): a Pi Zero goes from no model to Gemma 3 270M; a Pi 400 goes from Qwen3-0.6B to Qwen3-1.7B (+10 points ARC-Easy, +12 HellaSwag). Details: [before_after.md](before_after.md), [tasks.md](tasks.md).

## What we learned

1. **The tricks are safe and predictable.** Model damage grows with the square of each operation's error and adds up across operations; this predicted the full stack's quality within 6 % on three models before it ran ([potato.md](potato.md), [scaling.md](scaling.md)).
2. **Bias matters more than size.** A one-sided error does 10x to 1000x more damage than a scattered one of the same size ([tables.md](tables.md)).
3. **The famous trick alone is a small lever.** It speeds up only the ~14 % of the work that is not multiply-adds: 2.2x on those functions, about 7 % overall on a weak CPU.
4. **The large gains come from reading fewer bytes** (fixed point, lower detail for old context), not from cheaper arithmetic.
5. **Use the hardware's own fast path.** GPUs and CPUs with multipliers beat the software hacks; the hacks win where the hardware lacks the instruction (an exact table multiply is 2.8x faster on a CPU without a multiplier; Taylor sin/cos beats the GPU's native one at full accuracy) ([potato.md](potato.md)).
6. **Quake's visibility tricks fail in high dimensions.** Exact culling bounds skip nothing; approximate vocabulary culling gives about 2x decode on Gemma at a quality cost ([vocab_culling.md](vocab_culling.md), [attention_lod.md](attention_lod.md)).
7. **"Close enough" depends on the operation, not the model size**, and simple 4-bit is too crude for models of 1.7B and smaller (2 to 8 points) ([before_after.md](before_after.md)).

Every technique, its game of origin, and its effect: [engine_tricks.md](engine_tricks.md). Sources: [references.md](references.md).

## Open

- Real Raspberry Pi measurements (builds and model files are ready for the Zero, 3B and 400: `pi/`).
- Draft-and-verify speed: lossless, but it needs bandwidth-bound hardware to pay off ([speculative.md](speculative.md)).
- Importance-weighted 4-bit methods for "1.5x the parameters of Q8".
- A clean GPU rerun, a CUDA run, and the Qwen3.5 hybrid models.
