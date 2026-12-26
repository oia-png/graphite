// src/kernels/cuda/kv_pages.cu - see include/basalt/kernels/kv_pages.hpp.
#include "basalt/kernels/kv_pages.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

// one CUDA block per page: each array's page as 16-byte words
template <bool kGather>
__global__ void kv_pages_kernel(KvPages a, const int32_t* __restrict__ phys, uint8_t* __restrict__ flat) {
    const int64_t i = blockIdx.x;
    if (phys[i] < 0) return;
    const uint64_t p = (uint64_t) phys[i];
    uint64_t off = 0;
    for (int k = 0; k < a.n; ++k) {
        uint4* page = (uint4*) (a.base[k] + p * a.mul * a.pb[k]);
        uint4* rec = (uint4*) (flat + (uint64_t) i * a.rec + off);
        const uint64_t words = a.pb[k] / 16;
        for (uint64_t w = threadIdx.x; w < words; w += blockDim.x) {
            if (kGather) rec[w] = page[w];
            else page[w] = rec[w];
        }
        off += a.pb[k];
    }
}

__global__ void kv_table_set_kernel(int32_t* __restrict__ table, const int32_t* __restrict__ pairs, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) table[pairs[2 * i]] = pairs[2 * i + 1];
}

}  // namespace

void kv_table_set(int32_t* table, const int32_t* pairs, int64_t n, void* stream) {
    if (n <= 0) return;
    constexpr int kThreads = 256;
    kv_table_set_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(table, pairs, n);
}

void kv_pages_gather(const KvPages& a, const int32_t* phys, int64_t n, uint8_t* out, void* stream) {
    if (n <= 0) return;
    kv_pages_kernel<true><<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>(a, phys, out);
}

void kv_pages_scatter(const KvPages& a, const int32_t* phys, int64_t n, const uint8_t* in, void* stream) {
    if (n <= 0) return;
    kv_pages_kernel<false><<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>(a, phys, (uint8_t*) in);
}

}  // namespace basalt::kernels
