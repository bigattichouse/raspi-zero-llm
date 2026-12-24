# -fno-tree-vectorize keeps the "scalar" path scalar. -ffp-contract=off stops
# the compiler from adding FMA that the source does not show.
CC      = gcc
CFLAGS  = -O2 -march=x86-64-v3 -mavx2 -mfma -mf16c -ffp-contract=off -fno-tree-vectorize -funswitch-loops -fno-math-errno \
          -fopenmp -Wall -Wextra -Wno-unused-function -g
LDLIBS  = -lmvec -lm -l:libopenblas.so.0

all: q3lm q3bench

q3lm: src/q3lm.c src/q3math.h src/q3coef.h
	$(CC) $(CFLAGS) -o $@ src/q3lm.c $(LDLIBS)

q3bench: src/q3bench.c src/q3math.h src/q3coef.h
	$(CC) $(CFLAGS) -o $@ src/q3bench.c $(LDLIBS)

src/q3coef.h: tools/fit_coeffs.py
	python3 tools/fit_coeffs.py

clean:
	rm -f q3lm q3bench

.PHONY: all clean

# GPU benchmark (one source for both). CUDA: set the arch of your card (sm_86 = RTX 30xx, sm_89 = RTX 40xx).
CUDA_ARCH ?= sm_86
q3gpu-hip: gpu/q3gpu.cu gpu/compat.h src/q3coef.h
	hipcc -O3 --offload-arch=gfx906 -o q3gpu gpu/q3gpu.cu

q3gpu-cuda: gpu/q3gpu.cu gpu/compat.h src/q3coef.h
	nvcc -O3 -arch=$(CUDA_ARCH) -o q3gpu gpu/q3gpu.cu

.PHONY: q3gpu-hip q3gpu-cuda
