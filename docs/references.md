# References for the methods used

Each method this project implements or compares against, with its source. Game-engine techniques have their own source list in [engine_tricks.md](engine_tricks.md); other projects that solve small hardware, credited with what was taken from each, are in [how_others_do_it.md](how_others_do_it.md).

| Method | Used as | Source |
| --- | --- | --- |
| Fast inverse square root (0x5F3759DF + Newton step) | rsqrt levels quake0, quake1, quake2 | [Fast inverse square root (Wikipedia)](https://en.wikipedia.org/wiki/Fast_inverse_square_root); Lomont, "Fast Inverse Square Root" (2003), analysed in [Algorithmica: Fast Inverse Square Root](https://en.algorithmica.org/hpc/arithmetic/rsqrt/) and [Generalising the Fast Reciprocal Square Root Algorithm (arXiv 2307.15600)](https://arxiv.org/pdf/2307.15600) |
| Bit-level exponential | exp level schraudolph | Schraudolph, "A Fast, Compact Approximation of the Exponential Function", Neural Computation 11:853–862 (1999), [mlanthology](https://mlanthology.org/neco/1999/schraudolph1999neco-fast) |
| Logarithmic multiplication | mul level mitchell | Mitchell, "Computer Multiplication and Division Using Binary Logarithms", IRE Transactions on Electronic Computers (1962), [record](https://www.bohrium.com/paper-details/computer-multiplication-and-division-using-binary-logarithms/811835730077679617-18172) |
| L-Mul | mul level lmul | Luo, Sun, "Addition is All You Need for Energy-efficient Language Models", [arXiv 2410.00907](https://arxiv.org/abs/2410.00907) (2024) |
| Iterative logarithmic multiplier | mul levels ilm1–ilm3; potato/ (integer form) | Babić, Avramović, Bulić, "An Iterative Logarithmic Multiplier", Microprocessors and Microsystems 35(1):23–33 (2011), [researchr](https://researchr.org/publication/BabicAB11), [repository](https://www.pub.unibl.org/s/eng/item/44492) |
| CORDIC (hyperbolic) | E24a exp_cordic | Volder, "The CORDIC Trigonometric Computing Technique", IRE Transactions on Electronic Computers EC-8(3):330–334 (1959); Walther, "A Unified Algorithm for Elementary Functions", AFIPS SJCC (1971); [CORDIC (Wikipedia)](https://en.wikipedia.org/wiki/CORDIC) |
| Pseudo-multiplication (shift-add exp) | E24a exp_shiftadd | Meggitt, "Pseudo Division and Pseudo Multiplication Processes", IBM Journal 6(2):210–226 (1962); used in the HP-35 calculator (1972) |
| Compiled sprites | E24c compiled weights | [Sprite (computer graphics): compiled sprites (Wikipedia)](https://en.wikipedia.org/wiki/Sprite_(computer_graphics)) |
| LUT-based low-bit matrix multiplication | the "common-pair ROM" comparison in [tables.md](tables.md) | Park et al., "LUT-GEMM", [arXiv 2206.09557](https://arxiv.org/abs/2206.09557); Wei et al., "T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge", [arXiv 2407.00088](https://arxiv.org/abs/2407.00088) |
| fp16 lookup table for GELU | gelu level f16tab | the ggml CPU backend (GGML_GELU_FP16) in [llama.cpp](https://github.com/ggml-org/llama.cpp) |
| Q8_0 / Q4_0 block quantization | weight levels q8_0, q4_0; activation level q8b32 | the ggml block formats in [llama.cpp](https://github.com/ggml-org/llama.cpp) |
| Design of experiments (Morris, Sobol, Taguchi) | E3 screen | [robust](https://github.com/bigattichouse/robust) |
| NF4 (4-bit NormalFloat) codebook | weight level nf4 (E22) | Dettmers, Pagnoni, Holtzman, Zettlemoyer, "QLoRA: Efficient Finetuning of Quantized LLMs", [arXiv 2305.14314](https://arxiv.org/abs/2305.14314); values from [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) `get_4bit_type("nf4")` |
| Speculative decoding (draft and verify) | E19, `pi/q3pi.c --draft` | Leviathan, Kalman, Matias, "Fast Inference from Transformers via Speculative Decoding", ICML 2023, [arXiv 2211.17192](https://arxiv.org/abs/2211.17192); Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling", [arXiv 2302.01318](https://arxiv.org/abs/2302.01318) |
| Prompt lookup decoding | E19 (n-gram draft) | Saxena, [prompt-lookup-decoding](https://github.com/apoorvumang/prompt-lookup-decoding) (2023) |
| KV-cache quantization | E18 comparison | Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache", ICML 2024, [arXiv 2402.02750](https://arxiv.org/abs/2402.02750) |
| Gemma 3 architecture (5 local sliding-window layers for each global layer; RoPE bases 10k / 1M) | engine, `is_global` | Gemma Team, "Gemma 3 Technical Report", [arXiv 2503.19786](https://arxiv.org/abs/2503.19786). The report gives a local span of 1,024 tokens; the 270M config in this repository has `sliding_window: 512`, which the engine uses. |
| Quarter-square multiplication | E11, `potato/` | [Multiplication table: quarter squares (Wikipedia)](https://en.wikipedia.org/wiki/Multiplication_table); tables by Ludolff (1690), Voisin (1817), Leslie (1820) |
| AVR MUL timing (8 × 8 → 16 bits in 2 cycles; not on every ATtiny) | E11 baseline | [AVR instruction set (Wikipedia)](https://en.wikipedia.org/wiki/Atmel_AVR_instruction_set); [Atmel AVR Instruction Set Manual](https://web.engr.oregonstate.edu/~jangha/ece375/pdf/atmel-0856-avr-instruction-set-manual.pdf) |
| Raspberry Pi memory bandwidth (tinymembench memcpy) | `pi/README.md` performance model | [Digi-Key forum: Raspberry Pi 5 vs. other models, memory tests](https://forum.digikey.com/t/raspberry-pi-5-vs-other-models-memory-tests/53453); [tinymembench, BCM2835](https://github.com/ssvb/tinymembench/wiki/Raspberry-Pi-(BCM2835)) |
| Tools | build and measurement | [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS), glibc libmvec, [simavr](https://github.com/buserror/simavr), [Zig](https://ziglang.org) (`zig cc` cross-compiler), [Hugging Face transformers](https://github.com/huggingface/transformers) |

## Cross-checks against the sources

- **Fast inverse square root, one Newton step:** Lomont's analysis gives a maximum relative error of 1.7513 × 10⁻³ for this method; `q3bench` measured 1.752 × 10⁻³ for `quake1` (same constant, same step).
- **Mitchell:** the maximum relative error of the method is 11.1 % (1/9); `tools/mulerr.c` measured 11.11 %, with a mean of −4.06 %.
- **Iterative log multiplier:** the source describes arbitrary accuracy from correction steps with adders and shifters; measured max error per step: 6.2 %, 1.5 %, 0.38 % (about 1/4 per step).
- **L-Mul:** the source reports an average loss of 0.07 % on reasoning tasks for L-Mul-based attention. Here, L-Mul on every multiply of the model (not attention alone) gives KL 0.033 to 0.065 and top-1 agreement 89 % to 92 %: the attention site alone gives KL 0.017 on Gemma 3 270M. The measures are different (task accuracy against agreement with the exact model).
