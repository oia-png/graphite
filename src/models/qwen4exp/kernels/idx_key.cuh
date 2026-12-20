// src/models/qwen4exp/kernels/idx_key.cuh - the indexer's pooled block keys (and the spare `dead` key) are stored as
// FP16: half the VRAM of FP32 (at 1M positions 0.62 GiB less for Qwen4-35B-A3B's 10 QSA layers), and half the bytes a
// decode step's block scores read.  Every score is still accumulated in FP32 (FP64 in the reference kernel).
#pragma once
#include <cuda_fp16.h>

namespace basalt::kernels {

// four keys held as two __half2 words, as FP32
__device__ __forceinline__ float4 k4_of(uint2 u) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

// four consecutive keys from an 8-byte aligned address, as FP32
__device__ __forceinline__ float4 ldk4(const __half* p) { return k4_of(*reinterpret_cast<const uint2*>(p)); }

// the same through the read-only cache
__device__ __forceinline__ float4 ldk4_ldg(const __half* p) { return k4_of(__ldg(reinterpret_cast<const uint2*>(p))); }

}  // namespace basalt::kernels
