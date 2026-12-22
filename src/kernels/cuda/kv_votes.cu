// src/kernels/cuda/kv_votes.cu - see include/basalt/kernels/kv_votes.hpp.
#include "basalt/kernels/kv_votes.hpp"
#include "basalt/kernels/kv_blocks.cuh"

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

// one CUDA block per row
__global__ void kv_votes_kernel(const int32_t* __restrict__ ids, int64_t cap, const int32_t* __restrict__ steps,
                                int step_stride, int width_at, int nkv_at, int cell, const int32_t* __restrict__ table,
                                uint32_t* __restrict__ votes, int64_t blocks) {
    const int r = blockIdx.x;
    const int32_t width = steps[r * step_stride + width_at], n_kv = steps[r * step_stride + nkv_at];
    if (n_kv <= width) return;
    const int32_t* row = ids + (int64_t) r * cap;
    uint32_t picks = 0, packed = 0;
    for (int32_t j = threadIdx.x; j < width; j += blockDim.x) {
        const int32_t b = row[j] / cell;
        if ((j > 0 && row[j - 1] / cell == b) || b < 0 || b >= blocks) continue;
        atomicAdd(&votes[b], 1u);
        ++picks;
        packed += table[b] <= kKvBlockPacked0 ? 1u : 0u;
    }
    if (picks) atomicAdd(&votes[blocks + kVotePicks], picks);
    if (packed) atomicAdd(&votes[blocks + kVotePacked], packed);
    if (threadIdx.x == 0) atomicAdd(&votes[blocks + kVoteRows], 1u);
}

}  // namespace

void kv_votes_add(const int32_t* ids, int64_t cap, const int32_t* steps, int step_stride, int width_at, int nkv_at,
                  int rows, int cell, const int32_t* table, uint32_t* votes, int64_t blocks, void* stream) {
    if (rows <= 0) return;
    kv_votes_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(ids, cap, steps, step_stride, width_at, nkv_at,
                                                                       cell, table, votes, blocks);
}

}  // namespace basalt::kernels
