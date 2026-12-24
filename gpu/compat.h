/* compat.h - One source for CUDA (nvcc) and HIP (hipcc).
 *
 * The kernels use CUDA names. Under HIP this header maps them to HIP.
 * The native_* functions select the hardware approximate instruction of
 * each platform: the "native approximate" baseline of the experiment.
 */
#ifndef Q3_COMPAT_H
#define Q3_COMPAT_H

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaEvent_t hipEvent_t
#define cudaEventCreate hipEventCreate
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaMemGetInfo hipMemGetInfo
#define cudaDeviceProp hipDeviceProp_t
#define Q3_PLATFORM "hip"
/* AMD GCN/CDNA native instructions (about 1 ulp, no denormal or range handling). */
__device__ __forceinline__ float native_rsqrt(float x) { return __builtin_amdgcn_rsqf(x); }
__device__ __forceinline__ float native_rcp(float x) { return __builtin_amdgcn_rcpf(x); }
__device__ __forceinline__ float native_exp(float x) { return __builtin_amdgcn_exp2f(x * 1.44269504f); }
__device__ __forceinline__ float native_sin(float x) { return __builtin_amdgcn_sinf(x * 0.159154943f); }
__device__ __forceinline__ float native_cos(float x) { return __builtin_amdgcn_cosf(x * 0.159154943f); }
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define Q3_PLATFORM "cuda"
/* NVIDIA SFU (MUFU) instructions. */
__device__ __forceinline__ float native_rsqrt(float x) { return rsqrtf(x); }
__device__ __forceinline__ float native_rcp(float x) { return __fdividef(1.0f, x); }
__device__ __forceinline__ float native_exp(float x) { return __expf(x); }
__device__ __forceinline__ float native_sin(float x) { return __sinf(x); }
__device__ __forceinline__ float native_cos(float x) { return __cosf(x); }
#endif

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

#endif
