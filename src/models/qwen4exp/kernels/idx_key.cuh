// src/models/qwen4exp/kernels/idx_key.cuh - the indexer's pooled block keys (and the spare `dead` key) are stored as
// FP16: half the VRAM of FP32 (at 1M positions 0.62 GiB less for Qwen4-35B-A3B's 10 QSA layers), and half the bytes a
// decode step's block scores read.  Every score is still accumulated in FP32 (FP64 in the reference kernel).
#pragma once
#include <cuda_fp16.h>

namespace basalt::kernels {

// four consecutive keys from an 8-byte aligned address, as FP32
__device__ __forceinline__ float4 ldk4(const __half* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

// the same through the read-only cache
__device__ __forceinline__ float4 ldk4_ldg(const __half* p) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

}  // namespace basalt::kernels
