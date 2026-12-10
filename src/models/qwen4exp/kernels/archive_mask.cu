// src/models/qwen4exp/kernels/archive_mask.cu - see include/basalt/models/qwen4exp/kernels/archive_mask.hpp.
#include "basalt/models/qwen4exp/kernels/archive_mask.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

__global__ void archive_mask_kernel(float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t stride,
                                 const float* __restrict__ bias, int64_t n_cap) {
    const int64_t q = blockIdx.y;
    int64_t n = steps[q * kStepCount + kStepNBid];
    if (n > n_cap) n = n_cap;
    float* row = scores + q * stride;
    for (int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; b < n; b += (int64_t) gridDim.x * blockDim.x)
        row[b] += bias[b];
}

// one CUDA block per page: each array's page as 16-byte words
template <bool kGather>
__global__ void kv_pages_kernel(KvPages a, const int32_t* __restrict__ phys, uint8_t* __restrict__ flat) {
    const int64_t i = blockIdx.x;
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

}  // namespace

void archive_mask_scores(float* scores, const int32_t* steps, int64_t nq, int64_t stride, const float* bias,
                      int64_t n_cap, void* stream) {
    if (nq <= 0 || n_cap <= 0 || bias == nullptr) return;
    int64_t gx = (n_cap + 255) / 256;
    if (gx > 512) gx = 512;
    archive_mask_kernel<<<dim3((unsigned) gx, (unsigned) nq), 256, 0, (cudaStream_t) stream>>>(scores, steps, stride,
                                                                                         bias, n_cap);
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
