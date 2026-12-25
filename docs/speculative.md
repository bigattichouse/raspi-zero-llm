# Draft and verify (speculative decoding)

A small draft model that proposes 3 tokens for a larger model to verify in one pass is estimated to make bandwidth-bound decode about 1.5 times faster for Qwen3-1.7B with Qwen3-0.6B as the draft; copying n-grams from the context (no draft model) helps little on this text.

This is the LLM counterpart of temporal upscaling (DLSS, TSR) and of one-sample-per-pixel rendering with a denoiser: a cheap estimate, checked and corrected by the expensive method. It is an established LLM technique ([Leviathan et al. 2023](https://arxiv.org/abs/2211.17192); [Chen et al. 2023](https://arxiv.org/abs/2302.01318)); here it is measured for small hardware, where decode time is bytes read per token, and the target model reads its weights once to check several drafted tokens.

## Model

Greedy speculative decoding keeps a drafted token when it equals the target's greedy token. With acceptance rate α (assumed independent for each token) and K drafted tokens, one verify step gives E = (1 − α^(K+1)) / (1 − α) tokens and reads B_target + K·B_draft bytes. Speedup on bandwidth-bound hardware: E·B_target / (B_target + K·B_draft). Q8_0 sizes: Qwen3-1.7B 1,838 MB, Qwen3-0.6B 639 MB.

## Results (E19)

| Text | Draft acceptance α | Best K | Estimated speedup |
| --- | --- | --- | --- |
| Eval text (human text, teacher forced) | 0.674 | 2 | 1.26x |
| The target's own greedy answers (5 prompts, 289 positions) | 0.827 | 3 | 1.51x |

Prediction before the run: α 0.7 to 0.8 and 1.2x to 1.4x (on the eval text). In real decoding the draft has to match the target's own output, which is more predictable than human text, so the second row is the relevant one.

Prompt lookup on the eval text (propose the token that followed the latest earlier occurrence of the last N tokens): proposals at 60 % (N = 1), 18 % (N = 2), 4 % (N = 3) of positions, accepted at 9.7 %, 4.2 %, 1.6 %. It costs nothing but gains little on prose; it is known to help more on code and text that repeats its context ([prompt lookup decoding](https://github.com/apoorvumang/prompt-lookup-decoding)).

## Implemented in the potato engine (E19b)

`pi/q3pi.c --draft DRAFT.q3pi --k K`: the model checks K + 1 positions with one read of each weight row (`matmul_n`), with the same arithmetic as a single step.

| Run (Qwen3-1.7B, x86) | Decode | Accepted per step | Output |
| --- | --- | --- | --- |
| alone, 1 thread | 5.40 tok/s | — | — |
| draft K = 2 / 3 / 4, 1 thread | 4.13 / 3.70 / 3.49 tok/s | 1.49 / 1.93 / 2.42 | identical to alone |
| alone, 8 threads | 14.73 tok/s | — | — |
| draft K = 3, 8 threads | 12.24 tok/s | 1.93 | identical to alone |

Greedy draft and verify is lossless: the outputs are bit-for-bit the same as the model alone. It is slower here because the q3pi int8 kernel is compute-bound, not bandwidth-bound: checking 4 positions costs about 4 times the arithmetic, and the single read of the weights saves little. The 1.5x estimate needs a kernel where memory is the limit, which means an efficient SIMD int8 dot product (NEON on the Pi 4 / 400; the `sdot` instruction on the Pi 5). Cheap arithmetic is the condition for this gain.

Two fixes followed: a SIMD int8 dot product (`dot32_i8`: AVX2 `maddubs`, ARM `sdot`, NEON `vmull`/`vpadal`, scalar; exact, so outputs stay bit-identical), measured 1.1x to 1.4x faster than the scalar build in interleaved runs; and a batched LM head in the verify step (before the fix, the check read the LM head once for each of the K + 1 positions). After both, timings on this shared machine were too noisy to decide (the same run measured 2.5 and 4.3 tok/s), so the speed of draft and verify is open until a quiet machine or a Pi.

Data: `experiments/e19_spec_qwen.json`; tool: `tools/spec_decode.py`.
