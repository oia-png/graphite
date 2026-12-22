// include/basalt/kernels/kvtc_dev.cuh - device inlines the KVTC codec's kernels share (kvtc.cu, kvtc_attn.cu): a 256-value
// row's orthonormal Hadamard in one warp. No kernel here; include from a .cu.
#pragma once

#include <cuda_runtime.h>

namespace basalt::kernels::kvtc_dev {

/// One 256-value row in one warp, 8 values a lane (element i * 32 + lane): the normalized Hadamard (its own inverse).
__device__ __forceinline__ void fwht_regs(float (&reg)[8], int lane) {
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = reg[j], v2 = __shfl_xor_sync(0xffffffffu, v, h);
            reg[j] = (lane & h) == 0 ? v + v2 : v2 - v;
        }
    }
#pragma unroll
    for (int h = 32; h < 256; h *= 2) {
        const int st = h / 32;
#pragma unroll
        for (int j = 0; j < 8; j += 2 * st) {
#pragma unroll
            for (int k = 0; k < st; ++k) {
                const float x = reg[j + k], y = reg[j + k + st];
                reg[j + k] = x + y;
                reg[j + k + st] = x - y;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) reg[j] *= 0.0625f;
}

}  // namespace basalt::kernels::kvtc_dev
