# Quake-Style Numerical Approximations for LLM Kernels

## Purpose

This document describes an experiment to test one narrow hypothesis:

> Can deliberately approximate implementations of common mathematical functions make transformer/LLM kernels faster than accurate library or hardware implementations, while keeping numerical error within a chosen budget?

The inspiration is Quake III's fast inverse square root: reinterpret a floating-point value as an integer, use a cheap integer transformation to get a useful initial estimate, and optionally refine it with one or more Newton iterations.

The goal here is to study the numerical tricks themselves. This plan does **not** change model weights, quantization, architecture, vocabulary, factual memory, or model behavior intentionally. Begin with independent scalar/vector functions, then test them in small fused kernels that resemble transformer operations. No model-level quality experiment is required for this first study.

A crucial distinction: a mathematically cheaper approximation is not automatically a faster GPU implementation. Modern GPUs have specialized approximate-math instructions, and a sequence of bit manipulation plus extra arithmetic can lose to one native instruction. Measure every candidate on the target GPU and inspect the generated machine code.

---

## 1. Experimental principles

For each function, compare at least these implementations:

1. **Reference:** the standard device/library function or a carefully written FP32 reference.
2. **Native approximate:** a GPU/compiler-provided approximate instruction, where available.
3. **Quake-style seed:** a bit-level or low-cost approximation with no refinement.
4. **Refined seed:** the same approximation followed by one and then two refinement steps.
5. **Polynomial/rational:** a range-reduced polynomial or rational approximation.

Keep the input data, output type, launch geometry, compiler options, and surrounding kernel identical when comparing candidates. Benchmark FP32 first. Only later repeat with FP16 inputs/outputs while retaining FP32 accumulators where the operation normally needs them.

### What to measure

For a scalar function, record:

- Maximum absolute error: `max(abs(candidate - reference))`.
- Maximum relative error, excluding or flooring values very close to zero.
- Mean and RMS absolute error.
- 99th and 99.9th percentile absolute error.
- Maximum ULP distance for finite FP32 results.
- Throughput and latency, measured on the GPU.

For compound operations, add operation-specific measures:

- **Softmax:** maximum output error, row-sum error, L1 error, and KL divergence where all reference probabilities are positive.
- **Normalization:** output-vector error and resulting norm error.
- **Activation functions:** maximum and RMS output error over realistic and stress-test input distributions.

Report both accuracy and speed. Do not reduce a result to a single “fastest” number: a candidate that is 2% faster but has a large or pathological error may not be useful.

### Input sets

Use multiple distributions rather than only uniform random values:

- Uniform values over the function's intended domain.
- Standard normal values, which are a useful first proxy for transformer activations.
- Wider normal distributions, such as standard deviations 2 and 4.
- Values concentrated near zero, where relative error can be misleading.
- Values near polynomial interval boundaries and powers of two.
- Large-magnitude and very small positive values for reciprocal, logarithm, and inverse square root.
- Special values: `+0`, `-0`, subnormals, infinities, and NaNs, if the candidate is intended to support them.

For the most useful test, capture representative input tensors from a real inference run and replay those tensors through the isolated operators. That gives realistic ranges without making model behavior part of the hypothesis.

---

## 2. Fast inverse square root: the direct Quake experiment

### Mathematical target

For positive `x`, compute:

\[
 f(x) = x^{-1/2} = \frac{1}{\sqrt{x}}.
\]

This is directly useful for RMSNorm and L2 normalization.

### Quake-style bit seed

The original trick uses the approximate logarithmic structure of the IEEE-754 single-precision exponent and mantissa fields. A well-known seed is:

```cpp
#include <bit>
#include <cstdint>

float rsqrt_seed(float x) {
    // This function is only intended for positive, finite, normal FP32 x.
    uint32_t bits = std::bit_cast<uint32_t>(x);
    bits = 0x5f3759dfu - (bits >> 1);
    return std::bit_cast<float>(bits);
}
```

The integer constant is an empirically useful approximation to the intercept needed to turn the halved floating-point bit pattern into an estimate of the inverse square root. It is not a mathematical identity, and the best constant can depend on the error metric and input domain.

**Do not copy the original pointer-punning C code literally into modern C++.** Reinterpreting a `float*` as an `int*` can violate strict-aliasing rules. Use `std::bit_cast` (C++20) or `memcpy` in older C++.

### Newton refinement

If `y` approximates `1/sqrt(x)`, Newton's method gives:

\[
 y_{new} = y\left(\frac{3}{2} - \frac{x y^2}{2}\right).
\]

```cpp
float rsqrt_newton(float x, float y) {
    const float half_x = 0.5f * x;
    return y * (1.5f - half_x * y * y);
}

float quake_rsqrt_0(float x) {
    return rsqrt_seed(x);
}

float quake_rsqrt_1(float x) {
    float y = rsqrt_seed(x);
    return rsqrt_newton(x, y);
}

float quake_rsqrt_2(float x) {
    float y = rsqrt_seed(x);
    y = rsqrt_newton(x, y);
    return rsqrt_newton(x, y);
}
```

Test zero, one, and two Newton iterations. Each refinement usually reduces the error substantially, but adds multiplies and may erase the speed advantage. The GPU's native approximate reciprocal-square-root instruction is an essential comparator.

### Domain and edge handling

The bit seed above is not a general-purpose `rsqrt` replacement. Handle or explicitly exclude:

- `x <= 0`;
- subnormal inputs;
- infinities and NaNs;
- values whose result overflows or underflows.

For an operator experiment, first constrain inputs to the positive finite range actually produced by the relevant reduction plus epsilon. Then add edge-case tests separately. Never silently use the approximation outside its tested domain.

---

## 3. Reciprocal: approximate seed plus Newton iteration

### Mathematical target

\[
 f(x)=\frac{1}{x}, \qquad x\ne 0.
\]

The reciprocal is used in normalization, softmax's final division, and several activation formulas.

### Newton refinement

Given an initial estimate `y0`, use:

\[
 y_{n+1}=y_n(2-xy_n).
\]

If \(y_0=(1+\delta)/x\), then the relative error after one ideal Newton step is approximately \(-\delta^2\). Thus, one iteration squares the seed's relative error; a second iteration can reduce it further.

```cpp
float reciprocal_newton(float x, float y) {
    return y * (2.0f - x * y);
}

float reciprocal_from_seed(float x, float approximate_rcp_seed) {
    return reciprocal_newton(x, approximate_rcp_seed);
}
```

The most meaningful GPU experiment is to obtain `y0` from the device's approximate reciprocal instruction, then compare:

- native approximate reciprocal, no refinement;
- approximate reciprocal plus one Newton step;
- approximate reciprocal plus two Newton steps;
- ordinary division/reference.

If a custom bit-level seed is also tested, normalize the input as \(x=m2^e\), approximate \(1/m\) on a bounded mantissa interval, and rescale by \(2^{-e}\). Fit the mantissa approximation over the actual interval; do not assume that simply inverting the raw IEEE bit pattern will produce a good reciprocal.

Test positive and negative inputs separately, and test values near zero. Define behavior for zero and infinities explicitly rather than letting integer conversions or rescaling overflow accidentally.

---

## 4. Exponential: exponent-bit seed and range-reduced polynomials

Exponential is used by softmax, sigmoid, and related functions.

### Mathematical target

\[
 f(x)=e^x=2^{x\log_2(e)}.
\]

### Candidate A: deliberately crude exponent-bit approximation

A simple bit-level experiment maps the base-2 exponent input approximately linearly into the FP32 exponent/mantissa representation:

```cpp
float rough_exp2(float z) {
    // Demonstration only: valid only over a restricted normal-result range.
    // Clamp/check z before converting to an integer.
    constexpr float scale = 8388608.0f; // 2^23
    int32_t bits = static_cast<int32_t>((127.0f + z) * scale + 0.5f);
    return std::bit_cast<float>(static_cast<uint32_t>(bits));
}

float rough_exp(float x) {
    constexpr float log2e = 1.4426950408889634f;
    return rough_exp2(x * log2e);
}
```

Why it works at all: if \(z=n+f\), with integer `n` and \(0\le f<1\), the construction approximately returns:

\[
 2^n(1+f)
\]

instead of the exact:

\[
 2^n2^f.
\]

It is exact at integer `z`, but the linear mantissa approximation produces errors of several percent between integers (roughly 6% at its worst). This is useful as a low-cost baseline for the hypothesis, not as a presumed production implementation.

This bit construction also needs explicit range checks. It is not safe for arbitrary `z`, subnormal outputs, overflow, NaN, or infinity.

### Candidate B: range-reduced degree-4 polynomial

Reduce the input to a small interval:

\[
 k=\operatorname{round}\left(\frac{x}{\ln 2}\right),\qquad
 r=x-k\ln 2.
\]

Then \(|r|\le\ln(2)/2\), and:

\[
 e^x=2^k e^r.
\]

Approximate \(e^r\) with a Taylor polynomial:

\[
 P_4(r)=1+r+\frac{r^2}{2}+\frac{r^3}{6}+\frac{r^4}{24}.
\]

Horner form:

```cpp
float fast_exp_p4(float x) {
    constexpr float inv_ln2 = 1.4426950408889634f;
    constexpr float ln2     = 0.6931471805599453f;

    int k = static_cast<int>(std::nearbyint(x * inv_ln2));
    float r = x - static_cast<float>(k) * ln2;

    float p = 1.0f / 24.0f;
    p = 1.0f / 6.0f + r * p;
    p = 0.5f       + r * p;
    p = 1.0f       + r * p;
    p = 1.0f       + r * p;

    return std::ldexp(p, k);
}
```

The final `ldexp` can be replaced by an exponent-field adjustment only after the polynomial result is normalized and the normal/subnormal/overflow cases are handled. Benchmark both forms if exponent manipulation is part of the hypothesis.

Also test degree 2, 3, and 5 variants. Lower degree means fewer operations but larger approximation error. The bounded interval makes the polynomial much better behaved than a polynomial fitted over a wide input range.

### Candidate C: base-2 polynomial

For softmax, it can be convenient to approximate \(2^f\) after splitting \(z=n+f\), where `n=floor(z)` and \(f\in[0,1)\):

\[
 2^z=2^n 2^f.
\]

Approximate \(2^f\) with a polynomial or a small table plus polynomial correction. This isolates the mantissa approximation from exponent scaling and gives a clean way to compare:

- raw bit-linear approximation;
- degree-2/3/4 polynomial for the fractional part;
- small lookup table with interpolation;
- native `exp2` instruction.

---

## 5. Logarithm: extract exponent, approximate mantissa

### Mathematical target

\[
 f(x)=\ln(x), \qquad x>0.
\]

For a normal positive FP32 number, decompose it as:

\[
 x=2^e m,\qquad 1\le m<2.
\]

Then:

\[
 \ln(x)=e\ln 2+\ln(m).
\]

The exponent `e` and mantissa `m` can be extracted from the IEEE-754 bit fields. Alternatively, use `frexp` as a correctness-first implementation, then replace it with bit extraction if the decomposition itself shows up in the profile.

### Mantissa approximation using the atanh series

Set:

\[
 t=\frac{m-1}{m+1}.
\]

Then:

\[
 \ln(m)=2\left(t+\frac{t^3}{3}+\frac{t^5}{5}+\frac{t^7}{7}+\cdots\right).
\]

Since \(1\le m<2\), we have \(0\le t<1/3\), so the series converges quickly. A four-term candidate is:

```cpp
float fast_log_mantissa(float m) {
    float t  = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    // 2 * (t + t^3/3 + t^5/5 + t^7/7)
    float p = 1.0f / 7.0f;
    p = 1.0f / 5.0f + t2 * p;
    p = 1.0f / 3.0f + t2 * p;
    return 2.0f * t * (1.0f + t2 * p);
}
```

For this truncation, the omitted positive tail is bounded by:

\[
 0\le R\le \frac{2t^9}{9(1-t^2)}.
\]

At \(t=1/3\), this bound is about \(1.3\times10^{-5}\) in absolute log units. That bound concerns the mantissa series; include rounding and exponent-reconstruction error in the measured results.

The full candidate is:

```cpp
float fast_log_positive(float x) {
    // Pseudocode: handle subnormals separately before this decomposition.
    uint32_t b = std::bit_cast<uint32_t>(x);
    int e = static_cast<int>((b >> 23) & 0xffu) - 127;
    uint32_t mantissa_bits = b & 0x7fffffu;
    float m = 1.0f + static_cast<float>(mantissa_bits) * (1.0f / 8388608.0f);
    return static_cast<float>(e) * 0.6931471805599453f
         + fast_log_mantissa(m);
}
```

This version assumes a positive, finite, normal input. Add a separate normalization path for subnormals and explicit handling for zero, negative values, infinity, and NaN. Compare the result with the device's native `log`/`log2` implementation.

---

## 6. Sigmoid and tanh

### Sigmoid

\[
 \sigma(x)=\frac{1}{1+e^{-x}}.
\]

A direct implementation can overflow for large negative `x`. Use the stable split:

\[
 \sigma(x)=\begin{cases}
 \frac{1}{1+e^{-x}}, & x\ge0,\\
 \frac{e^x}{1+e^x}, & x<0.
 \end{cases}
\]

Then compare combinations of the exponential and reciprocal candidates:

1. Reference exponential + reference division.
2. Approximate exponential + reference division.
3. Reference exponential + approximate reciprocal.
4. Approximate exponential + approximate reciprocal.

This factorial-style comparison reveals which primitive contributes most of the error and whether the errors compound.

### Tanh via sigmoid

\[
 \tanh(x)=2\sigma(2x)-1.
\]

This is easy to implement but inherits sigmoid's exponential and reciprocal costs.

### Tanh via a rational approximation

A useful independent candidate is the rational function:

\[
 \tanh(x)\approx x\,
 \frac{135135+x^2(17325+x^2(378+x^2))}
 {135135+x^2(62370+x^2(3150+28x^2))}.
\]

It is a Padé-style approximation. Test it over a bounded interval such as \([-5,5]\), clamp the final result to \([-1,1]\), and measure the actual error on the chosen compiler and input set. Do not extrapolate its measured accuracy beyond the tested interval.

This candidate is worth testing against both native `tanh` and the sigmoid-based construction. It has more arithmetic than a tiny polynomial, but may avoid exponentiation altogether.

---

## 7. SiLU and GELU

These are common transformer activation functions.

### SiLU / Swish

\[
 \operatorname{SiLU}(x)=x\sigma(x)=\frac{x}{1+e^{-x}}.
\]

Test the following variants independently:

- reference sigmoid;
- stable sigmoid using approximate exponential;
- stable sigmoid using approximate exponential and reciprocal;
- sigmoid computed from the rational tanh approximation:
  \[
  \sigma(x)=\frac{1+\tanh(x/2)}{2}.
  \]

The last form permits a direct comparison between an exp/reciprocal path and a rational-only path.

### GELU

The exact definition is:

\[
 \operatorname{GELU}(x)=\frac{x}{2}
 \left(1+\operatorname{erf}\left(\frac{x}{\sqrt2}\right)\right).
\]

A widely used tanh approximation is:

\[
 \operatorname{GELU}(x)\approx\frac{x}{2}\left[
 1+\tanh\left(\sqrt{\frac{2}{\pi}}
  (x+0.044715x^3)\right)\right].
\]

Use the same tanh candidates from the previous section. This separates the GELU approximation itself from the quality and speed of the tanh implementation.

For both activations, measure absolute error over at least \([-10,10]\), with denser sampling near zero and across the transition region. Include actual activation traces if available. Test fused activation kernels as well as isolated function calls, because memory traffic and instruction scheduling can change the performance result.

---

## 8. Softmax: combine exponential and reciprocal tests

Softmax is a useful compound test because it exercises two of the candidate primitives together.

For a row \(x_1,\ldots,x_n\), use the numerically stable form:

\[
 m=\max_i x_i,
 \qquad a_i=e^{x_i-m},
 \qquad s=\sum_i a_i,
 \qquad y_i=a_i/s.
\]

The approximate version should preserve this structure initially. Substitute only the exponential and/or reciprocal:

```cpp
// Conceptual row-level pseudocode; reduction implementation is GPU-specific.
float m = reduce_max(x);
float sum = 0.0f;
for (int i = 0; i < n; ++i) {
    a[i] = candidate_exp(x[i] - m);
    sum += a[i];                 // Keep accumulation FP32 initially.
}
float inv_sum = candidate_reciprocal(sum);
for (int i = 0; i < n; ++i) {
    y[i] = a[i] * inv_sum;
}
```

Test a 2-by-2 matrix of choices:

| Exponential | Final reciprocal | Purpose |
|---|---|---|
| Reference | Reference | Baseline |
| Approximate | Reference | Isolate exponential error |
| Reference | Approximate | Isolate reciprocal error |
| Approximate | Approximate | Measure combined error |

Keep the max subtraction and FP32 accumulation unchanged for the first round. Otherwise it becomes difficult to attribute differences to the approximation under test.

Test row lengths representative of attention and other reductions: 32, 64, 128, 256, 512, 1,024, 4,096, and larger sizes if relevant. Include rows with nearly equal logits, one dominant logit, and broad distributions. Record row-sum error as well as per-element error.

Only after this comparison should you try optional shortcuts such as clamping very negative exponent inputs. Such a clamp is a separate approximation and should have its own measured error contribution.

---

## 9. Normalization: combine reduction and reciprocal square root

### RMSNorm

A simplified RMSNorm operation is:

\[
 s=\frac{1}{d}\sum_{j=1}^{d}x_j^2,
 \qquad
 y_i=x_i\frac{1}{\sqrt{s+\epsilon}}w_i.
\]

The numerical experiment should initially change only the reciprocal-square-root operation:

- baseline square-and-sum + reference `rsqrt`;
- same reduction + native approximate `rsqrt`;
- same reduction + Quake seed;
- same reduction + Quake seed and one Newton step;
- same reduction + Quake seed and two Newton steps.

Keep the reduction order, accumulation precision, epsilon, and multiplication order fixed. Reduction-order changes can themselves alter floating-point results and would confound the experiment.

### L2 vector normalization

\[
 y_i=\frac{x_i}{\sqrt{\sum_jx_j^2+\epsilon}}
 =x_i\operatorname{rsqrt}\left(\sum_jx_j^2+\epsilon\right).
\]

Use this as a second normalization case with vector lengths such as 64, 128, 256, 768, 1,024, and 4,096. Measure both elementwise error and the final vector norm's deviation from one.

---

## 10. Benchmark design

### Stage A: scalar/vector microbenchmarks

Write one GPU kernel per primitive, with enough independent elements to amortize launch overhead. Keep input and output buffers resident on the GPU. Each candidate should process the same input array and write a result array so the compiler cannot remove the calculation.

For timing:

1. Warm up the kernel.
2. Run many repetitions using GPU events (for HIP, use HIP events), not host wall-clock timing around a single launch.
3. Synchronize before reading elapsed time.
4. Repeat the complete measurement and report median plus spread.
5. Test multiple array sizes; very small workloads mostly measure launch overhead.

Measure throughput in elements/second as well as time. Where possible, test a kernel that repeats the operation on device-resident values to distinguish arithmetic throughput from memory bandwidth.

### Stage B: representative fused kernels

Build small fused kernels for:

- RMSNorm;
- L2 normalization;
- softmax;
- SiLU;
- GELU.

Change one primitive at a time. For example, in RMSNorm, replace only `rsqrt`; do not simultaneously change reduction precision or vectorization. In softmax, use the 2-by-2 exponential/reciprocal comparison above.

Compare both:

- an implementation that reads and writes tensors in the same way for every candidate;
- an implementation that allows the compiler to fuse and schedule the candidate naturally.

The first is useful for attribution; the second measures realistic kernel performance.

### Stage C: machine-code inspection

A source-level approximation is only a hypothesis about the instructions that will execute. Inspect the generated GPU code or compiler assembly to check:

- whether a native approximate-math instruction was emitted;
- whether division or square root became a sequence of instructions;
- whether bit conversions were optimized away or added overhead;
- whether extra registers reduce occupancy;
- whether branches introduced by range/edge handling cause divergence.

Use identical compiler options for the primary comparison. Treat fast-math compiler flags as a separate experiment, because they can change many operations beyond the one being studied.

---

## 11. Suggested experiment matrix

Start with a compact matrix rather than trying every combination at once.

| Primitive | Candidates | First test domain |
|---|---|---|
| `rsqrt` | library, native approximate, Quake seed, seed + 1 NR, seed + 2 NR | positive normal FP32 values from norm reductions |
| `rcp` | division, native approximate, approximate + 1 NR, approximate + 2 NR | positive and negative nonzero values |
| `exp` | library, native approximate, bit-linear seed, range-reduced P2/P3/P4/P5 | `[-20, 0]` for softmax; `[-10, 10]` for sigmoid |
| `log` | library, native approximate, exponent/mantissa + atanh P3/P5/P7 | positive normal FP32 values |
| `sigmoid` | reference, approximate exp, approximate exp + reciprocal, tanh route | `[-10, 10]` |
| `tanh` | library, sigmoid route, rational approximation | `[-5, 5]` plus saturation tests |
| `SiLU` | reference, approximate sigmoid variants | `[-10, 10]` |
| `GELU` | exact/reference, tanh GELU + native tanh, tanh GELU + rational tanh | `[-10, 10]` |
| `softmax` | 2-by-2 exp/reciprocal variants | varied row lengths and logit distributions |
| normalization | RMSNorm and L2 norm with each `rsqrt` candidate | realistic dimensions and captured values |

For the first pass, do not optimize all candidates simultaneously. Rank each primitive by its speed/error curve, then carry only the most promising variants into the fused-kernel stage.

---

## 12. MI50 / ROCm implementation notes

For an MI50 experiment, compile a HIP kernel for the `gfx906` target and record the exact ROCm version, compiler version, optimization flags, and GPU clocks/thermals for every run. The same source can be compiled for another architecture later, but the ranking of approximations may change because native instruction accuracy and throughput vary by GPU.

A few practical cautions:

- Do not assume `1.0f/x`, `sqrtf`, `expf`, or `logf` maps to a particular instruction. Inspect the generated code.
- Use a device intrinsic or compiler-recognized native function only after confirming its availability and semantics in the installed HIP/ROCm toolchain.
- Keep reductions and accumulations in FP32 during the initial tests.
- Avoid enabling broad fast-math flags for only one candidate. They can alter the baseline too.
- If a candidate uses a branch for exceptional values, measure both branch-free common-case code and the fully guarded version. A two-path implementation may be worthwhile, but that is an additional design choice.

A useful source layout is:

```text
math-approx/
  include/
    candidates.hpp       # scalar/device candidate functions
    references.hpp       # reference wrappers
  kernels/
    unary_bench.hip      # exp, log, rcp, rsqrt, sigmoid, tanh
    norm_bench.hip       # RMSNorm and L2 normalization
    softmax_bench.hip    # row softmax variants
    activation_bench.hip # SiLU and GELU
  tests/
    correctness.cpp      # host-side dense sweeps and edge cases
    compare.cpp          # error metrics and ULP distance
  results/
    README.md            # GPU/compiler/flags and measurement notes
```

Keep host reference tests separate from GPU timing. A candidate can pass a host numerical test but compile differently in a GPU kernel.

---

## 13. How to decide whether a trick is genuinely useful

For each candidate, make an error-versus-throughput plot. A candidate is interesting when it lies on the useful frontier: no other tested candidate is both faster and more accurate.

Use these decision rules:

1. **Reject** candidates with unbounded behavior, undocumented input assumptions, or large errors near common operating points.
2. **Keep for further study** candidates that are measurably faster at similar error, or substantially more accurate at similar speed.
3. **Do not count** a speedup that disappears in the fused kernel. The primitive may not be a meaningful bottleneck once memory traffic and reductions are included.
4. **Do not count** a source-level operation reduction unless generated code and timings confirm it.
5. **Record** the speed/error tradeoff rather than declaring one universal winner. A different GPU, compiler, dtype, or input distribution may change the result.

A practical first milestone would be:

- establish the reference and native-approximate baselines for `rsqrt`, `rcp`, and `exp`;
- test Quake `rsqrt` with zero, one, and two Newton steps;
- test the bit-linear exponential and range-reduced P3/P4 exponential;
- use the winners in RMSNorm and softmax microkernels;
- then expand to `log`, sigmoid/tanh, SiLU, and GELU.

This sequence tests the central idea quickly while keeping the source of any speed or accuracy change identifiable.

---

## 14. Important interpretation

The Quake inverse-square-root trick was compelling partly because it replaced a relatively expensive operation on the hardware of its time. Current GPUs have very different instruction sets. The most likely successful result may not be a literal integer bit hack; it may be a good initial approximation followed by one Newton step, a short range-reduced polynomial, or simply choosing the right native approximate instruction.

The hypothesis is therefore not “bit hacks are always faster.” It is:

> For selected functions and input domains, can a deliberately chosen approximation produce a better speed/error tradeoff than the GPU's ordinary implementation?

The experiments above are designed to answer that question function by function.
