// src/kernels/cuda/kvtc_union.cu - see include/basalt/kernels/kvtc_union.hpp.
#include "basalt/kernels/kvtc_union.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

constexpr int32_t kHidden = -3, kPacked0 = -16;

// one block a row
__global__ void __launch_bounds__(256) votes_kernel(const int32_t* table, int page, const int32_t* ids,
                                                    const int32_t* steps, int64_t cap, int step_stride, int width_at,
                                                    int nkv_at, int32_t* votes, int32_t* saved, int32_t* list,
                                                    int64_t list_cap, int32_t* count) {
    const int64_t r = blockIdx.x;
    const int32_t* st = steps + r * step_stride;
    const int width = (int) min((int64_t) st[width_at], cap);
    const bool prefix = st[width_at] == st[nkv_at];   // the whole prefix: the ids are the positions
    for (int e = threadIdx.x; e < width; e += blockDim.x) {
        const int cell = prefix ? e : ids[r * cap + e];
        if (cell < 0) continue;
        const int b = cell / page;
        if (e > 0) {   // a block's cells come together: one vote a row for each block
            const int prev = prefix ? e - 1 : ids[r * cap + e - 1];
            if (prev >= 0 && prev / page == b) continue;
        }
        const int32_t entry = table[b];
        if (entry > kPacked0) continue;
        if (atomicAdd(&votes[b], 1) == 0) {
            saved[b] = entry;
            const int i = atomicAdd(count, 1);
            if (i < list_cap) list[i] = b;
        }
    }
}

__global__ void votes_of_kernel(const int32_t* votes, const int32_t* list, int64_t n, int32_t* out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = votes[list[i]];
}

// one block a record, 16 bytes a thread where the record allows it
__global__ void __launch_bounds__(128) gather_kernel(const uint8_t* pool, int64_t rec_bytes, const int32_t* saved,
                                                     const int32_t* blocks, uint8_t* out) {
    const int64_t i = blockIdx.x;
    const int64_t slot = kPacked0 - (int64_t) saved[blocks[i]];
    const uint8_t* src = pool + slot * rec_bytes;
    uint8_t* dst = out + i * rec_bytes;
    if (rec_bytes % 16 == 0) {
        for (int64_t j = threadIdx.x; j < rec_bytes / 16; j += blockDim.x)
            reinterpret_cast<uint4*>(dst)[j] = reinterpret_cast<const uint4*>(src)[j];
    } else {
        for (int64_t j = threadIdx.x; j < rec_bytes; j += blockDim.x) dst[j] = src[j];
    }
}

__global__ void point_kernel(int32_t* table, const int32_t* blocks, int64_t n, int64_t first, int64_t mul) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) table[blocks[i]] = (int32_t) ((first + i) * mul);
}

__global__ void hide_kernel(int32_t* table, int64_t blocks, int32_t* votes, int32_t* saved) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    const int32_t entry = table[b];
    if (entry > kPacked0) return;
    if (votes[b] == 0) {
        saved[b] = entry;
        votes[b] = -1;
    }
    table[b] = kHidden;
}

__global__ void restore_kernel(int32_t* table, int64_t blocks, int32_t* votes, const int32_t* saved, int32_t* count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b == 0) count[0] = 0;
    if (b >= blocks || votes[b] == 0) return;
    table[b] = saved[b];
    votes[b] = 0;
}

unsigned grid_of(int64_t n, int t) { return (unsigned) ((n + t - 1) / t); }

}  // namespace

void kvtc_union_votes(const int32_t* table, int page, const int32_t* ids, const int32_t* steps, int64_t rows, int64_t cap,
                      int step_stride, int width_at, int nkv_at, int32_t* votes, int32_t* saved, int32_t* list,
                      int64_t list_cap, int32_t* count, void* stream) {
    if (rows <= 0) return;
    votes_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(table, page, ids, steps, cap, step_stride, width_at,
                                                                      nkv_at, votes, saved, list, list_cap, count);
}

void kvtc_union_votes_of(const int32_t* votes, const int32_t* list, int64_t n, int32_t* out, void* stream) {
    if (n <= 0) return;
    votes_of_kernel<<<grid_of(n, 256), 256, 0, (cudaStream_t) stream>>>(votes, list, n, out);
}

void kvtc_union_gather(const uint8_t* pool, int64_t rec_bytes, const int32_t* saved, const int32_t* blocks, int64_t n,
                       uint8_t* out, void* stream) {
    if (n <= 0) return;
    gather_kernel<<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>(pool, rec_bytes, saved, blocks, out);
}

void kvtc_union_point(int32_t* table, const int32_t* blocks, int64_t n, int64_t first, int64_t mul, void* stream) {
    if (n <= 0) return;
    point_kernel<<<grid_of(n, 256), 256, 0, (cudaStream_t) stream>>>(table, blocks, n, first, mul);
}

void kvtc_union_hide(int32_t* table, int64_t blocks, int32_t* votes, int32_t* saved, void* stream) {
    if (blocks <= 0) return;
    hide_kernel<<<grid_of(blocks, 256), 256, 0, (cudaStream_t) stream>>>(table, blocks, votes, saved);
}

void kvtc_union_restore(int32_t* table, int64_t blocks, int32_t* votes, const int32_t* saved, int32_t* count,
                        void* stream) {
    restore_kernel<<<grid_of(blocks > 0 ? blocks : 1, 256), 256, 0, (cudaStream_t) stream>>>(table, blocks, votes, saved,
                                                                                            count);
}

}  // namespace basalt::kernels
