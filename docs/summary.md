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

On small machines (memory from file sizes; speed estimated except the Pi Zero, measured at 0.65 tokens per second with Gemma 3 270M and identical output, 0.81 with LM-head culling that changed no answer in 45 prompts, E48): a Pi Zero goes from no model to Gemma 3 270M; a Pi 400 goes from Qwen3-0.6B to Qwen3-1.7B (+10 points ARC-Easy, +12 HellaSwag). Details: [before_after.md](before_after.md), [tasks.md](tasks.md).

## What we learned

1. **The tricks are safe and predictable.** Model damage grows with the square of each operation's error and adds up across operations; this predicted the full stack's quality within 6 % on three models before it ran ([potato.md](potato.md), [scaling.md](scaling.md)).
2. **Bias matters more than size.** A one-sided error does 10x to 1000x more damage than a scattered one of the same size ([tables.md](tables.md)).
3. **The famous trick alone is a small lever.** It speeds up only the ~14 % of the work that is not multiply-adds: 2.2x on those functions, about 7 % overall on a weak CPU.
4. **The large gains come from reading fewer bytes** (fixed point, lower detail for old context), not from cheaper arithmetic.
5. **Use the hardware's own fast path.** GPUs and CPUs with multipliers beat the software hacks; the hacks win where the hardware lacks the instruction (an exact table multiply is 2.8x faster on a CPU without a multiplier; Taylor sin/cos beats the GPU's native one at full accuracy) ([potato.md](potato.md)).
6. **Quake's visibility tricks fail in high dimensions.** Exact culling bounds skip nothing; approximate vocabulary culling gives about 2x decode on Gemma at a quality cost ([vocab_culling.md](vocab_culling.md), [attention_lod.md](attention_lod.md)).
7. **"Close enough" depends on the operation, not the model size**, and simple 4-bit is too crude for models of 1.7B and smaller (2 to 8 points) ([before_after.md](before_after.md)).

The full catalogue of game-engine techniques considered (26, with sources): [engine_tricks.md](engine_tricks.md). How other projects make models work on very small hardware (bog.cool, esp-sr, Soprano, llama.cpp, T-MAC, TEAL, and others), credited, with what this project took from each: [how_others_do_it.md](how_others_do_it.md). Sources for every method: [references.md](references.md).

## Update 2026-12-27, in plain words

A day of testing ideas instead of assuming them (E24 to E46). What changed, and what it means:

- **On a computer without a hardware multiplier, the model now needs half the arithmetic for the same answers.** Before each token, the engine builds a small table per input value (256 entries, by adding only). After that, every weight costs one table lookup and one addition instead of a multiplication. On the simulated ATtiny85 a Qwen3-1.7B token drops from 86 to 44 billion cycles, with bit-identical output. It needs a few MB of RAM for the tables, so it suits weak CPUs with memory, not the ATtiny itself. ([E46](../experiments/e46/README.md))
- **The Raspberry Pi results do not change.** Every Pi has a fast multiplier, so the table trick does not beat it, and no 4-bit format got better, so which model fits each Pi is the same as before ([before_after.md](before_after.md)).
- **A fourth model works with the stack.** MiniCPM5-2B, from another family, loses about the same small amount to each trick as Qwen3-1.7B, and its memory of the conversation (the KV cache) tolerates 8-bit storage everywhere. It fits a 4 GB Pi 400; whether it answers better than Qwen3-1.7B is not yet measured. ([E41](../experiments/e41/README.md))
- **Several ideas failed and are recorded as failures:** skipping small feed-forward values (costs as much as 8-bit weights for an 8 % saving), weights limited to sums of two powers of two, streaming weights from disk (49x slower), learned codebooks as a better 4-bit format (no better than NF4), and predicting which layers tolerate 4 bits from statistics (only depth predicts it).
- **Credit:** many of the ideas came from other projects that run models on very small hardware; each is credited, with what was taken from it, in [how_others_do_it.md](how_others_do_it.md).

Every speed number here is computed or simulated; none is yet measured on a real Pi.

## Every technique, its origin, and its effect on the final model

"In the final stack" means part of the potato configuration that measured within noise on the task benchmarks.

### In the final stack

| Technique | Came from | What we did in the LLM | Effect on the final model |
| --- | --- | --- | --- |
| Fast inverse square root (magic-constant seed + Newton step) | Quake III Arena (1999) | rsqrt in every RMSNorm: a seed, then a Newton step; the final form uses a small table seed instead of the magic constant | The raw seed alone was too crude (KL 0.04, top-1 92 %). Seed + 1 step: KL 8e-5. Table seed + 1 step: at the noise floor. |
| Lookup tables instead of math | Doom / Wolfenstein era (precomputed sine and tangent tables) | exp from an 8-entry table + cubic; rsqrt and reciprocal from 256-entry seed tables | At the noise floor on all three models; part of the 2.2x speed-up of the math functions on CPUs without SIMD. |
| Exact every 16 pixels, interpolate between | Quake (perspective-correct texture mapping) | GELU / SiLU from a 1,024-segment interpolation table | First version KL 4e-8 to 1e-7; with the bias removed 1.2e-9 to 8.8e-9 (noise floor). |
| Coefficients on a coarse grid, interpolated | Halo 3 (spherical-harmonic lightmaps, irradiance volumes) | The same interpolation-table idea, used to test biased against scattered error | Showed that bias matters more than size: removing it cut KL 12x to 36x. This shaped the final tables. |
| Fixed-point math | Doom, Quake (integer arithmetic on 1990s CPUs) | int8 weights and int8 activations (W8A8), integer dot products | 3.8x smaller than fp32; at most 0.6 accuracy points on ARC-Easy / HellaSwag. The largest single gain. |
| Cheaper detail for distant objects | Quake (distant models), mipmapping (1983), Comanche (Voxel Space) | Keys and values older than 128 tokens stored as int8 | KL about 2e-4; old KV takes half the memory of fp16. Recent context needs full precision: int8 for all context cost 6x to 60x more. |
| Zero overdraw (never shade a hidden pixel) | Quake (edge list / span buffer) | Skip attention terms below e^-12 of the maximum | 22 % to 36 % of attention exp and value work skipped at KL about 1e-6. |

### Works, but optional (a trade-off)

| Technique | Came from | What we did | Effect |
| --- | --- | --- | --- |
| Visibility sets (BSP + PVS) | Doom (BSP tree), Quake (potentially visible set) | Score only the most promising 20 % to 30 % of vocabulary clusters in the LM head | Gemma decode 1.7x to 1.9x faster, but greedy outputs drift. Not worth it on Qwen3 (its LM head is a smaller share of the model). |
| Detail set by an error metric | Unreal Engine 5 (Nanite) | The error budget: damage adds up, so precision can be chosen per part | Predicted the full stack's KL within 6 % on three models. Mixed 4/8-bit on Qwen3-1.7B reached only 1.014x the parameters of Q8: simple 4-bit formats are too crude at this size. |

### Built, speed not yet proven

| Technique | Came from | What we did | Effect |
| --- | --- | --- | --- |
| Cheap estimate, corrected | DLSS / temporal upscaling, ray-tracing denoisers | Draft and verify: Qwen3-0.6B proposes tokens, Qwen3-1.7B checks them in one pass | Output bit-identical to the large model alone. Estimated 1.5x on bandwidth-bound hardware; slower on the compute-bound x86 kernel. Needs a Pi to confirm. |

### Tested and failed, or rejected

| Technique | Came from | What we tried | Why it failed |
| --- | --- | --- | --- |
| Hierarchical Z / cluster culling (skip whole blocks by a bound) | Greene et al. 1993; Assassin's Creed Unity (GPU cluster culling) | Exact bounds on vocabulary clusters and on 64-key attention blocks | In 128 to 640 dimensions the bounds are always too loose: 0 % of attention skippable, 98.5 % of the vocabulary still scored. |
| Raycasting (start from the output, march only along the ray) | Wolfenstein 3D | Query-as-ray search over keys and vocabulary | The same high-dimensional problem as the bounds: the idea transfers, exact skipping does not. |
| A low-resolution version first | Mipmapping | Low-rank "coarse logits" to pre-select vocabulary | The LM head has no dominant directions: top-1 only 57 %. |
| Bit-level exponential | Schraudolph 1999 (a neural-network paper, not a game) | exp written straight into the float bits | Too crude (KL 8e-4); replaced by the table + cubic. |
| Log-domain multiply + correction steps | The Quake "seed + Newton step" idea, applied to multiplication | Every multiply in the model via Mitchell / the iterative log multiplier | Quality fine at 3 steps (KL 3e-6), but slower than hardware multipliers everywhere tested: a technique for silicon. |
| Skip near-zero FFN activations (E25) | Quake span buffer (zero overdraw); sparse matrices (1977) | Zero the smallest 25 % to 70 % of FFN inputs per token (TEAL-style) | 25 % of the down-projection input already costs KL 2.5e-3 to 7.6e-3 (as much as Q8_0 weights) for 8 % fewer FFN bytes. |
| Weights as ±2^a ± 2^b (E24d) | Shift-and-add multipliers; follow-up to compiled weights | One-byte codes, multiply = two table shifts and an add | 49.4 cycles/MAC on the AVRs, a tie with exact quarter squares, at 10x the KL of Q8_0. |
| Weights streamed from storage (E24b) | Overlays, bank switching (1970s to 80s) | Qwen3-1.7B with 1 GB of memory, weights reread from disk | 14.0 s/token against 0.29 s in RAM: the decode rereads the whole file every token. |
| Baking (precompute what does not change) | Quake (lightmaps), Half-Life 2 (radiosity normal mapping) | Precompute layer-0 projections for every token | Rejected on paper: saves about 1.4 % of compute for 1.6 GB of memory, the wrong trade on a Pi. |

### Not from a game, but it won on the CPU with no multiplier

| Technique | Came from | Effect |
| --- | --- | --- |
| Quarter-square multiplication tables | Mathematical tables of 1690 to 1820, used again on 8-bit computers | Exact, and 2.8x faster than software multiply on an ATtiny85; for hardware without a multiplier. |
| Exact 8-bit lookup (E46a) | Multiplication tables; T-MAC and LUT-GEMM (table-lookup inference) | A 256-entry product table per input, built by additions; each weight one lookup and an add: 25.4 cycles on an ATtiny85, bit-identical, 2x fewer cycles per token than quarter squares (Qwen3-1.7B: 43.9 G against 86.0 G). The best exact method on a CPU without a multiplier. |
| Compiled weights (E24c) | Compiled sprites (1980s PC games) | Exact, 1.75x faster than quarter squares on an ATtiny85 (7.8 G against 13.6 G cycles per Gemma token), but 55 bytes of flash per weight: too large for a model. |
| Shift-add exp, CORDIC (E24a) | Meggitt (1962), Volder (1959), HP-35 (1972) | Shift-add matches the float table's accuracy at 1.8x its speed on an ATtiny85, but exp is under 1 % of a token: no change. |

**In one line:** the winners were Doom and Quake's fixed point, lookup tables, interpolation, cheaper detail for distant objects, and zero overdraw: together, a model 3.8x smaller with no measurable accuracy loss. Quake's visibility tricks gave speed only at a quality cost, or failed in high dimensions. The famous fast inverse square root survives, as a table seed with one Newton step, and on its own it speeds up only a small part of the model.

## Open

Plan for E24 to E40 (1970s to 2010s techniques, each tested before it is dropped): [next_experiments.md](next_experiments.md).


- Real Raspberry Pi measurements for the 3B and 400 (the Zero is measured: 0.25 tok/s at first, 0.65 after the exact E48 kernel changes, 0.81 with light culling; `pi/`, [E48](../experiments/e48/README.md)).
- Draft-and-verify speed: lossless, but it needs bandwidth-bound hardware to pay off ([speculative.md](speculative.md)).
- Importance-weighted 4-bit methods for "1.5x the parameters of Q8".
- A clean GPU rerun, a CUDA run, and the Qwen3.5 hybrid models.
