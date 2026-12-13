// src/kernels/cuda/kitty_encode.cu - the far tier's page coded into Kitty blocks on the card (include/basalt/kernels/
// kitty_attn.hpp kitty_encode_page), byte for byte the CPU encoder's (src/kernels/kitty.cpp): the same float operations in
// the same order (IEEE round-to-nearest, written out so a fast-math build cannot change them), the same fp16 conversions
// and the same boosted channels (the largest sums of |x|, ties to the lower channel).
//
// A block codes one (attention layer, key/value head) of the page with 128 threads: the page's 128 rows of keys, then of
// values, in shared memory as they are in the cache (fp16); a thread per key channel scores, picks and codes its channel
// over the rows, a thread per row codes its values over the head's dimensions; then every word of the block is packed
// from the codes.
#include "basalt/kernels/kitty_attn.hpp"

#include "basalt/kernels/kitty.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int kRows = kitty::kPage;   // 128

__device__ __forceinline__ uint16_t f2h(float f) {   // kitty::float_to_half
    const uint32_t x = __float_as_uint(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x007FFFFFu;
    int exp = (int) ((x >> 23) & 0xFFu);
    if (exp == 0xFF) return (uint16_t) (sign | 0x7C00u | (mant ? 0x200u | (mant >> 13) : 0u));
    exp += 15 - 127;
    if (exp >= 0x1F) return (uint16_t) (sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return (uint16_t) (sign | half);
    }
    uint32_t half = ((uint32_t) exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return (uint16_t) (sign | half);
}

__device__ __forceinline__ float h2f(uint16_t h) {   // kitty::half_to_float
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            exp = 127 - 15 + 1;
            while (!(mant & 0x400u)) {
                mant <<= 1;
                --exp;
            }
            x = sign | (exp << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 0x1F) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    return __uint_as_float(x);
}

__device__ __forceinline__ uint32_t pack16(const uint8_t* c, int step) {   // kitty::pack16 over c[0], c[step], ...
    uint32_t w = 0;
    for (int u = 0; u < 4; ++u)
        for (int e = 0; e < 2; ++e) {
            w |= (uint32_t) (c[(2 * u + e) * step] & 3) << (16 * e + 4 * u);
            w |= (uint32_t) (c[(8 + 2 * u + e) * step] & 3) << (16 * e + 4 * u + 2);
        }
    return w;
}

// kitty::encode_group over n values v[0], v[stride], ... (fp16 in shared memory): the codes and (scale, min)
__device__ __forceinline__ void encode_group(const uint16_t* v, int stride, int n, int bits, uint8_t* codes, int cstride,
                                             uint16_t& s16, uint16_t& m16) {
    const float top = (float) ((1 << bits) - 1);
    float lo = h2f(v[0]), hi = lo;
    for (int i = 1; i < n; ++i) {
        const float x = h2f(v[i * stride]);
        lo = x < lo ? x : lo;   // std::min(lo, x)
        hi = hi < x ? x : hi;   // std::max(hi, x)
    }
    s16 = f2h(__fdiv_rn(__fsub_rn(hi, lo), top));
    m16 = f2h(lo);
    const float s = h2f(s16), mn = h2f(m16);
    for (int i = 0; i < n; ++i) {
        uint8_t c = 0;
        if (s > 0.0f) {
            float q = rintf(__fdiv_rn(__fsub_rn(h2f(v[i * stride]), mn), s));
            q = 0.0f < q ? q : 0.0f;   // std::max(0.0f, q)
            q = q < top ? q : top;     // std::min(top, q)
            c = (uint8_t) q;
        }
        codes[i * cstride] = c;
    }
}

struct Offsets {
    uint32_t kmask, kmeta, vmeta, klo, khi, vc, size;
};

template <int D, int NB>
__global__ void __launch_bounds__(kRows) kitty_encode_kernel(const uint8_t* __restrict__ cells, int64_t stride, int64_t pos0,
                                                             const int64_t* __restrict__ k_off, const int64_t* __restrict__ v_off,
                                                             int n_kv, Offsets o, uint8_t* __restrict__ out) {
    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t* raw = reinterpret_cast<uint16_t*>(smem);                      // [kRows][D]
    uint8_t* codes = smem + (size_t) kRows * D * 2;                         // [kRows][D]
    float* score = reinterpret_cast<float*>(codes + (size_t) kRows * D);    // [D]
    uint16_t* s16 = reinterpret_cast<uint16_t*>(score + D);                 // [kRows]
    uint16_t* m16 = s16 + kRows;                                            // [kRows]
    int* bidx = reinterpret_cast<int*>(m16 + kRows);                        // [NB > 0 ? NB : 1]
    uint8_t* boosted = reinterpret_cast<uint8_t*>(bidx + (NB > 0 ? NB : 1));   // [D]

    const int ai = blockIdx.x / n_kv, h = blockIdx.x % n_kv, t = threadIdx.x;
    uint8_t* block = out + (size_t) blockIdx.x * o.size;
    const uint8_t* base = cells + pos0 * stride;

    // ---- keys
    for (int i = t; i < kRows * D; i += kRows) {
        const int r = i / D, c = i % D;
        raw[i] = *reinterpret_cast<const uint16_t*>(base + r * stride + k_off[ai] + (int64_t) (h * D + c) * 2);
    }
    __syncthreads();
    if (t < D) {   // the channel's sum of |x| over the rows, in double as the CPU sums it
        double s = 0.0;
        for (int r = 0; r < kRows; ++r) s += (double) fabsf(h2f(raw[r * D + t]));
        score[t] = (float) s;
    }
    __syncthreads();
    if (t < D) {   // boosted: among the NB largest sums, ties to the lower channel
        int rank = 0;
        const float me = score[t];
        for (int j = 0; j < D; ++j) rank += (score[j] > me || (score[j] == me && j < t)) ? 1 : 0;
        boosted[t] = NB > 0 && rank < NB ? 1 : 0;
    }
    __syncthreads();
    if (t < D) {
        if (NB > 0 && boosted[t]) {   // its place among the boosted channels in ascending order
            int pos = 0;
            for (int j = 0; j < t; ++j) pos += boosted[j];
            bidx[pos] = t;
        }
        uint16_t ks, km;
        encode_group(raw + t, D, kRows, boosted[t] ? 4 : 2, codes + t, D, ks, km);
        *reinterpret_cast<uint32_t*>(block + o.kmeta + 4 * t) = (uint32_t) ks | ((uint32_t) km << 16);
    }
    __syncthreads();
    if (NB > 0 && t < 4) {
        uint32_t m = 0;
        for (int b = 0; b < 32; ++b)
            if (32 * t + b < D && boosted[32 * t + b]) m |= 1u << b;
        *reinterpret_cast<uint32_t*>(block + o.kmask + 4 * t) = m;
    }
    for (int i = t; i < kRows * (D / 16); i += kRows) {   // the low 2 bits, row-major
        const int r = i / (D / 16), w = i % (D / 16);
        *reinterpret_cast<uint32_t*>(block + o.klo + 4 * (size_t) i) = pack16(codes + r * D + 16 * w, 1);
    }
    if constexpr (NB > 0) {
        for (int i = t; i < kRows * (NB / 16); i += kRows) {   // the boosted channels' high 2 bits
            const int r = i / (NB / 16), w = i % (NB / 16);
            uint8_t c16[16];
            for (int j = 0; j < 16; ++j) c16[j] = (uint8_t) (codes[r * D + bidx[16 * w + j]] >> 2);
            *reinterpret_cast<uint32_t*>(block + o.khi + 4 * (size_t) i) = pack16(c16, 1);
        }
    }
    __syncthreads();

    // ---- values: a thread a row
    for (int i = t; i < kRows * D; i += kRows) {
        const int r = i / D, c = i % D;
        raw[i] = *reinterpret_cast<const uint16_t*>(base + r * stride + v_off[ai] + (int64_t) (h * D + c) * 2);
    }
    __syncthreads();
    encode_group(raw + t * D, 1, D, 2, codes + t * D, 1, s16[t], m16[t]);
    *reinterpret_cast<uint32_t*>(block + o.vmeta + 4 * t) = (uint32_t) s16[t] | ((uint32_t) m16[t] << 16);
    __syncthreads();
    for (int i = t; i < D * (kRows / 16); i += kRows) {   // a line per dimension, word w holding rows 16 w .. 16 w + 15
        const int d = i / (kRows / 16), w = i % (kRows / 16);
        *reinterpret_cast<uint32_t*>(block + o.vc + 4 * (size_t) i) = pack16(codes + (16 * w) * D + d, D);
    }
}

template <int D, int NB>
size_t smem_bytes() {
    return (size_t) kRows * D * 3 + D * 4 + kRows * 4 + (NB > 0 ? NB : 1) * 4 + D;
}

template <int D, int NB>
void launch(const uint8_t* cells, int64_t stride, int64_t pos0, const int64_t* k_off, const int64_t* v_off, int n_attn, int n_kv,
            const Offsets& o, uint8_t* out, cudaStream_t s) {
    const size_t bytes = smem_bytes<D, NB>();
    static const bool opted = cudaFuncSetAttribute(kitty_encode_kernel<D, NB>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   (int) bytes) == cudaSuccess;
    (void) opted;
    kitty_encode_kernel<D, NB><<<n_attn * n_kv, kRows, bytes, s>>>(cells, stride, pos0, k_off, v_off, n_kv, o, out);
}

}  // namespace

bool kitty_encode_page(const uint8_t* cells, int64_t stride, int64_t pos0, const int64_t* k_off, const int64_t* v_off, int n_attn,
                       int n_kv, int head_dim, int n_boost, uint8_t* out, void* stream) {
    if (n_attn <= 0 || n_kv <= 0) return true;
    if ((head_dim != 64 && head_dim != 128) || (n_boost != 0 && n_boost != head_dim / 4)) return false;
    const kitty::Layout L = kitty::layout(head_dim, n_boost);
    const Offsets o{(uint32_t) L.kmask, (uint32_t) L.kmeta, (uint32_t) L.vmeta, (uint32_t) L.klo,
                    (uint32_t) L.khi, (uint32_t) L.vc, (uint32_t) L.size};
    const cudaStream_t s = (cudaStream_t) stream;
    if (head_dim == 128) {
        if (n_boost) launch<128, 32>(cells, stride, pos0, k_off, v_off, n_attn, n_kv, o, out, s);
        else launch<128, 0>(cells, stride, pos0, k_off, v_off, n_attn, n_kv, o, out, s);
    } else {
        if (n_boost) launch<64, 16>(cells, stride, pos0, k_off, v_off, n_attn, n_kv, o, out, s);
        else launch<64, 0>(cells, stride, pos0, k_off, v_off, n_attn, n_kv, o, out, s);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace basalt::kernels
