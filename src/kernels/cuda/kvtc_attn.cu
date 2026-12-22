// src/kernels/cuda/kvtc_attn.cu - see include/basalt/kernels/kvtc_attn.hpp.
#include "basalt/kernels/kvtc_attn.hpp"
#include "basalt/kernels/kvtc_dev.cuh"
#include "basalt/kernels/mma_f16.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>

namespace basalt::kernels {
namespace {

constexpr int HD = 256, G = 8, NKV = 2, NH = NKV * G, NROT = 64, HALF_ROT = NROT / 2, PASS = HD - NROT;
constexpr int LDS = 40;   // a shared tile row: 32 halves of k and 8 of padding (ldmatrix rows in distinct banks)
constexpr float SL2 = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(head width): the merge's log2 domain

using mma_f16::ldsm4;
using mma_f16::ldsm4t;
using mma_f16::mma16816h;

size_t align256(size_t n) { return (n + 255) & ~(size_t) 255; }
__host__ __device__ __forceinline__ int pad32(int n) { return (n + 31) / 32 * 32; }
// union cells for `rows` rows of `cap` cells: every row's blocks, a multiple of 64
__host__ __device__ __forceinline__ int union_cap(int rows, int cap) { return (4 * rows * (cap / 4 + 2) + 63) / 64 * 64; }

__device__ __forceinline__ uint16_t hbits(float v) { return __half_as_ushort(mma_f16::f32_to_h_clamped(v)); }
__device__ __forceinline__ float neg_inf() { return __int_as_float((int) 0xff800000u); }

// One block's C[BM][BN] = A[BM][K] B[BN][K]^T, 4 warps on a WM x WN grid, k in steps of 32. Item i of a tile is eight
// halves: of an operand stored along k (AT / BT false) row i >> 2, halves [k0 + 8 (i & 3), +8); of one stored along m
// or n (true) row k0 + i / (W / 8), halves [8 (i % (W / 8)), +8), read into the fragments by ldmatrix.trans. An item
// comes in two steps, fetch(k0, i) its raw words and make(raw) its halves, so the next tile's loads are in flight
// during this tile's MMAs. Zeros past the operands. store(row, col, value) takes the sums.
template <int BM, int BN, int WM, int WN, bool AT, bool BT, class FA, class MA, class FB, class MB, class Store>
__device__ __forceinline__ void block_gemm(int K, FA fetch_a, MA make_a, FB fetch_b, MB make_b, Store store) {
    static_assert(WM * WN == 4 && BM % (16 * WM) == 0 && BN % (16 * WN) == 0, "block_gemm: tile shape");
    constexpr int TM = BM / WM / 16, TN = BN / WN / 8;
    constexpr int AR = AT ? 32 : BM, AC = AT ? BM + 8 : LDS;
    constexpr int BR = BT ? 32 : BN, BC = BT ? BN + 8 : LDS;
    constexpr int NA = (BM * 4 + 127) / 128, NB = (BN * 4 + 127) / 128;   // items a thread takes
    __shared__ __align__(16) __half As[AR][AC];
    __shared__ __align__(16) __half Bs[BR][BC];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wm = warp / WN, wn = warp % WN;
    decltype(fetch_a(0, 0)) ra[NA];
    decltype(fetch_b(0, 0)) rb[NB];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < NA; ++j)
            if (threadIdx.x + 128 * j < BM * 4) ra[j] = fetch_a(k0, threadIdx.x + 128 * j);
#pragma unroll
        for (int j = 0; j < NB; ++j)
            if (threadIdx.x + 128 * j < BN * 4) rb[j] = fetch_b(k0, threadIdx.x + 128 * j);
    };
    float acc[TM][TN][4];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int j = 0; j < NA; ++j) {
            const int i = threadIdx.x + 128 * j;
            if (i >= BM * 4) continue;
            const uint4 v = make_a(ra[j]);
            if constexpr (AT) *reinterpret_cast<uint4*>(&As[i / (BM / 8)][(i % (BM / 8)) * 8]) = v;
            else *reinterpret_cast<uint4*>(&As[i >> 2][(i & 3) * 8]) = v;
        }
#pragma unroll
        for (int j = 0; j < NB; ++j) {
            const int i = threadIdx.x + 128 * j;
            if (i >= BN * 4) continue;
            const uint4 v = make_b(rb[j]);
            if constexpr (BT) *reinterpret_cast<uint4*>(&Bs[i / (BN / 8)][(i % (BN / 8)) * 8]) = v;
            else *reinterpret_cast<uint4*>(&Bs[i >> 2][(i & 3) * 8]) = v;
        }
        __syncthreads();
        if (k0 + 32 < K) fetch(k0 + 32);
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            uint32_t af[TM][4], bf[TN][2];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int m0 = wm * TM * 16 + i * 16;
                if constexpr (AT) ldsm4t(af[i], &As[kk + (lane & 7) + ((lane >> 4) << 3)][m0 + ((lane >> 3) & 1) * 8]);
                else ldsm4(af[i], &As[m0 + (lane & 15)][kk + (lane >> 4) * 8]);
            }
#pragma unroll
            for (int j = 0; j < TN; j += 2) {
                const int n0 = wn * TN * 8 + j * 8;
                uint32_t b4[4];
                if constexpr (BT) ldsm4t(b4, &Bs[kk + (lane & 15)][n0 + (lane >> 4) * 8]);
                else ldsm4(b4, &Bs[n0 + (lane & 7) + ((lane >> 4) << 3)][kk + ((lane >> 3) & 1) * 8]);
                bf[j][0] = b4[0];
                bf[j][1] = b4[1];
                bf[j + 1][0] = b4[2];
                bf[j + 1][1] = b4[3];
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) mma16816h(acc[i][j], af[i], bf[j][0], bf[j][1]);
        }
        __syncthreads();
    }
    const int gid = lane >> 2, tid = lane & 3;
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q)
                store(wm * TM * 16 + i * 16 + gid + (q >= 2 ? 8 : 0), wn * TN * 8 + j * 8 + 2 * tid + (q & 1),
                      acc[i][j][q]);
}

// a plain item's halves are its raw words
struct Same {
    __device__ __forceinline__ uint4 operator()(const uint4& v) const { return v; }
};

// eight floats as eight halves (saturated)
__device__ __forceinline__ uint4 pack8(const float (&v)[8]) {
    uint32_t h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half2 t = __halves2half2(mma_f16::f32_to_h_clamped(v[2 * j]), mma_f16::f32_to_h_clamped(v[2 * j + 1]));
        h[j] = *reinterpret_cast<const uint32_t*>(&t);
    }
    return make_uint4(h[0], h[1], h[2], h[3]);
}
// eight floats at a 16-byte aligned address
__device__ __forceinline__ uint4 halves8(const float* p) {
    const float4 x = *reinterpret_cast<const float4*>(p), y = *reinterpret_cast<const float4*>(p + 4);
    const float v[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
    return pack8(v);
}

constexpr uint64_t kNoBit = ~0ull;   // a listed cell dropped from the union

__device__ __forceinline__ int union_cells(const KvtcAttnArgs& a) {
    return min(a.s.counts[0], a.s.ucap / 4) * 4;
}

// The bit, counted from the pool's start, where cell c of block b's record starts (b packed in the table).
__device__ __forceinline__ uint64_t cell_bit(const KvtcAttnArgs& a, int b, int c) {
    const int64_t slot = -16 - (int64_t) __ldg(a.table + b);
    return (uint64_t) slot * (uint64_t) a.rec_bytes * 8u + (uint64_t) c * (uint64_t) a.t.payload_bits;
}

// Components [8 g, 8 g + 8) of table tb (0 K, 1 V) of the position whose symbols start at bit pbit (kNoBit: zeros), in
// two steps: the three words around the group's symbols (they are contiguous and at most 64 bits), then the halves.
struct Coef {
    uint32_t w0 = 0, w1 = 0, w2 = 0, sh = 0xffffffffu;   // sh: the group's first bit in w0 (all ones: zeros)
    int g = 0;
};
__device__ __forceinline__ Coef coef_fetch(const KvtcAttnArgs& a, uint64_t pbit, int tb, int g) {
    Coef c;
    if (pbit == kNoBit || 8 * g >= a.t.kept_pad[tb]) return c;
    const uint64_t b0 = pbit + __ldg(a.t.grp[tb] + g).x;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(a.pool) + (b0 >> 5);
    c.w0 = __ldg(w);
    c.w1 = __ldg(w + 1);
    c.w2 = __ldg(w + 2);
    c.sh = (uint32_t) (b0 & 31);
    c.g = g;
    return c;
}
__device__ __forceinline__ uint4 coef_make(const KvtcAttnArgs& a, const Coef& c, int tb) {
    if (c.sh == 0xffffffffu) return make_uint4(0, 0, 0, 0);
    uint64_t v = ((((uint64_t) c.w1) << 32) | (uint64_t) c.w0) >> c.sh;
    if (c.sh != 0) v |= ((uint64_t) c.w2) << (64 - c.sh);
    const uint32_t gy = __ldg(a.t.grp[tb] + c.g).y;
    const float4* ls = reinterpret_cast<const float4*>(a.t.ls[tb] + 8 * c.g);
    uint32_t h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t n0 = (gy >> (8 * j)) & 15u, n1 = (gy >> (8 * j + 4)) & 15u;
        const uint32_t s0 = (uint32_t) v & ((1u << n0) - 1u);
        v >>= n0;
        const uint32_t s1 = (uint32_t) v & ((1u << n1) - 1u);
        v >>= n1;
        const float4 l = __ldg(ls + j);   // {x, y} of components 2 j and 2 j + 1
        const __half2 p = __floats2half2_rn(fmaf((float) s0, l.y, l.x), fmaf((float) s1, l.w, l.z));
        h[j] = *reinterpret_cast<const uint32_t*>(&p);
    }
    return make_uint4(h[0], h[1], h[2], h[3]);
}

// ---- 1. each row's packed cells, in its selection's order, and the union of their blocks
__global__ void __launch_bounds__(256) lists_kernel(KvtcAttnArgs a) {
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = a.steps + (size_t) r * a.step_stride;
    const int width = min(st[a.width_at], a.cap);
    const bool prefix = st[a.width_at] == st[a.nkv_at];   // the whole prefix: the ids are the positions
    const int32_t* ids = a.ids + (size_t) r * a.cap;
    int32_t* out = a.s.cells + (size_t) r * a.cap;
    __shared__ int tot[8];
    __shared__ int base;
    if (t == 0) base = 0;
    __syncthreads();
    for (int e0 = 0; e0 < width; e0 += 256) {
        const int e = e0 + t;
        int cell = -1;
        bool pk = false;
        if (e < width) {
            cell = prefix ? e : ids[e];
            pk = cell >= 0 && a.table[cell / a.page] <= -16;
        }
        const unsigned m = __ballot_sync(0xffffffffu, pk);
        if (lane == 0) tot[warp] = __popc(m);
        __syncthreads();
        int off = base;
        for (int w = 0; w < warp; ++w) off += tot[w];
        if (pk) {
            out[off + __popc(m & ((1u << lane) - 1u))] = cell;
            const int b = cell / a.page;
            if (atomicCAS(&a.s.mark[b], -1, -2) == -1) {
                const int u = atomicAdd(&a.s.counts[0], 1);
                if (u < a.s.ucap / 4) {
                    a.s.ublocks[u] = b;
                    a.s.mark[b] = u;
                } else {
                    a.s.mark[b] = -3;
                    a.s.over[atomicAdd(&a.s.counts[1], 1)] = b;
                }
            }
        }
        __syncthreads();
        if (t == 0) {
            int s = 0;
            for (int w = 0; w < 8; ++w) s += tot[w];
            base += s;
        }
        __syncthreads();
    }
    if (t == 0) a.s.n_list[r] = base;
}

// ---- 2. each listed cell's union cell (-1: its block found the union full) and its first bit in the pool
__global__ void __launch_bounds__(256) index_kernel(KvtcAttnArgs a) {
    const int r = blockIdx.x, n = a.s.n_list[r];
    for (int j = threadIdx.x; j < n; j += 256) {
        const int cell = a.s.cells[(size_t) r * a.cap + j];
        const int u = a.s.mark[cell / a.page];
        a.s.upos[(size_t) r * a.cap + j] = u >= 0 ? u * a.page + cell % a.page : -1;
        a.s.pbit[(size_t) r * a.cap + j] = u >= 0 ? cell_bit(a, cell / a.page, cell % a.page) : kNoBit;
        if (u < 0) atomicAdd(&a.s.counts[2], 1);
    }
}

// ---- 3. each row's queries out of the Hadamard domain: the pass dims, the rotated dims, q_pass . mu_pass
__global__ void __launch_bounds__(32) qprep_kernel(KvtcAttnArgs a) {
    const int r = blockIdx.x / NH, hh = blockIdx.x % NH, kvh = hh / G, lane = threadIdx.x;
    const float* q = a.q + ((size_t) r * NH + hh) * HD;
    float reg[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) reg[g] = q[g * 32 + lane];
    kvtc_dev::fwht_regs(reg, lane);
    const float* mu = a.t.mean_k + (size_t) (a.layer * NKV + kvh) * HD;
    float qm = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int d = g * 32 + lane;
        if (d < NROT) a.s.qrot[((size_t) r * NH + hh) * NROT + d] = reg[g];
        else {
            a.s.qpass[((size_t) r * NH + hh) * PASS + d - NROT] = reg[g];
            qm += reg[g] * mu[d];
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm += __shfl_xor_sync(0xffffffffu, qm, o);
    if (lane == 0) a.s.qmean[(size_t) r * NH + hh] = qm;
}

// ---- 4. the queries' pass dims on the key basis: pt[r][hh][c] = B_c,pass(layer, kvh) . q_pass; per row, KV head and
// 64 components, the 8 query heads as the rows of A (8 more of zeros)
__global__ void __launch_bounds__(128) ptk_gemm(KvtcAttnArgs a) {
    const int c0 = blockIdx.x * 64, kvh = blockIdx.y, r = blockIdx.z;
    const int kept = a.t.kept[0], kp = a.t.kept_pad[0];
    const float* q = a.s.qpass + ((size_t) r * NH + kvh * G) * PASS;
    const uint16_t* bk = a.t.basis_k + (size_t) (a.layer * NKV + kvh) * HD + NROT;
    auto la = [&](int k0, int i) {
        const int m = i >> 2;
        return m < G ? halves8(q + (size_t) m * PASS + k0 + (i & 3) * 8) : make_uint4(0, 0, 0, 0);
    };
    auto lb = [&](int k0, int i) {
        const int c = c0 + (i >> 2);
        return c < kept ? *reinterpret_cast<const uint4*>(bk + (size_t) c * a.t.dims + k0 + (i & 3) * 8) : make_uint4(0, 0, 0, 0);
    };
    auto st = [&](int row, int col, float v) {
        if (row < G && c0 + col < kp) a.s.pt[((size_t) r * NH + kvh * G + row) * kp + c0 + col] = hbits(v);
    };
    block_gemm<16, 64, 1, 4, false, false>(PASS, la, Same{}, lb, Same{}, st);
}

// ---- 5. the rotated dims of every union cell: kr[u][kvh * 64 + d] = y_u . B_d(layer, kvh)
__global__ void __launch_bounds__(128) rot_gemm(KvtcAttnArgs a) {
    const int nU = union_cells(a), m0 = blockIdx.y * 64, kvh = blockIdx.x;
    if (m0 >= nU) return;
    __shared__ uint64_t pb[64];   // each cell's first bit in the pool
    if (threadIdx.x < 64) {
        const int u = m0 + threadIdx.x;
        pb[threadIdx.x] = u < nU ? cell_bit(a, a.s.ublocks[u / 4], u % 4) : 0;
    }
    __syncthreads();
    const int kp = a.t.kept_pad[0], kept = a.t.kept[0];
    const uint16_t* bk = a.t.basis_k + (size_t) (a.layer * NKV + kvh) * HD;
    auto la = [&](int k0, int i) {
        const int row = i >> 2;
        return coef_fetch(a, m0 + row < nU ? pb[row] : kNoBit, 0, k0 / 8 + (i & 3));
    };
    auto lb = [&](int k0, int i) {   // B along n: row k0 + i / 8 of the basis, the layer and head's rotated dims
        const int k = k0 + (i >> 3);
        return k < kept ? *reinterpret_cast<const uint4*>(bk + (size_t) k * a.t.dims + (i & 7) * 8) : make_uint4(0, 0, 0, 0);
    };
    auto st = [&](int row, int col, float v) {
        if (m0 + row < nU) a.s.kr[(size_t) (m0 + row) * (NKV * NROT) + kvh * NROT + col] = v;
    };
    auto ma = [&](const Coef& c) { return coef_make(a, c, 0); };
    block_gemm<64, 64, 2, 2, false, true>(kp, la, ma, lb, Same{}, st);
}

// ---- 6. each row's pass scores over its own cells: sp[r][j][hh] = y_j . pt[r][hh]
__global__ void __launch_bounds__(128) pass_gemm(KvtcAttnArgs a) {
    const int r = blockIdx.y, n = a.s.n_list[r], m0 = blockIdx.x * 64;
    if (m0 >= n) return;
    const int kp = a.t.kept_pad[0];
    const uint64_t* pbr = a.s.pbit + (size_t) r * a.cap + m0;
    auto la = [&](int k0, int i) {
        const int row = i >> 2;
        const uint64_t pb = m0 + row < n ? pbr[row] : kNoBit;
        return coef_fetch(a, pb, 0, k0 / 8 + (i & 3));
    };
    auto lb = [&](int k0, int i) {
        return *reinterpret_cast<const uint4*>(a.s.pt + ((size_t) r * NH + (i >> 2)) * kp + k0 + (i & 3) * 8);
    };
    auto st = [&](int row, int col, float v) {
        if (m0 + row < n) a.s.sp[((size_t) r * a.cap + m0 + row) * NH + col] = v;
    };
    auto ma = [&](const Coef& c) { return coef_make(a, c, 0); };
    block_gemm<64, 16, 4, 1, false, false>(kp, la, ma, lb, Same{}, st);
}

// ---- 7. the softmax in two passes, so the rotated part (a dot a cell, turned at its position) runs over every cell at
// once: (a) per row, KV head and 256 cells, the scores (pass part, q_pass . mu_pass, the rotated part) as log2-domain
// logits in sp and the tile's maximum; (b) per row and KV head, the maximum of the tiles, the probabilities to pr, their
// sum, and m and l to the merge's chunk
__global__ void __launch_bounds__(256) logits_kernel(KvtcAttnArgs a) {
    const int r = blockIdx.x, kvh = blockIdx.y, tile = blockIdx.z, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int n = a.s.n_list[r], tiles = (a.cap + 255) / 256;
    float* tm = a.s.tmax + (((size_t) r * NKV + kvh) * tiles + tile) * G;
    if (tile * 256 >= n) {
        if (t < G) tm[t] = neg_inf();
        return;
    }
    __shared__ float qr[G][NROT];
    __shared__ float qm[G];
    __shared__ float red[G][8];
    for (int i = t; i < G * NROT; i += 256) qr[i / NROT][i % NROT] = a.s.qrot[((size_t) r * NH + kvh * G) * NROT + i];
    if (t < G) qm[t] = a.s.qmean[(size_t) r * NH + kvh * G + t];
    __syncthreads();
    const float* mu = a.t.mean_k + (size_t) (a.layer * NKV + kvh) * HD;
    float mx[G];
#pragma unroll
    for (int h = 0; h < G; ++h) mx[h] = neg_inf();
    const int j = tile * 256 + t;
    if (j < n) {
        float* x = a.s.sp + ((size_t) r * a.cap + j) * NH + kvh * G;
        const int u = a.s.upos[(size_t) r * a.cap + j];
        if (u < 0) {
#pragma unroll
            for (int h = 0; h < G; ++h) x[h] = neg_inf();
        } else {
            const int64_t pos = a.s.cells[(size_t) r * a.cap + j];
            const float* kr = a.s.kr + (size_t) u * (NKV * NROT) + kvh * NROT;
            float dot[G];
#pragma unroll
            for (int h = 0; h < G; ++h) dot[h] = 0.0f;
            // the rotation at the cell's position: from the table, or composed from the two small ones (rope_hi / rope_lo)
            const bool composed = a.rope_hi != nullptr;
            const float2* rh = composed ? a.rope_hi + (pos >> kKvtcRopeLoBits) * HALF_ROT : nullptr;
            const float2* rl = composed ? a.rope_lo + (pos & ((1 << kKvtcRopeLoBits) - 1)) * HALF_ROT : nullptr;
            for (int i = 0; i < HALF_ROT; ++i) {
                float c, sn;
                if (composed) {
                    const float2 h = __ldg(rh + i), l = __ldg(rl + i);
                    c = h.x * l.x - h.y * l.y;
                    sn = h.y * l.x + h.x * l.y;
                } else {
                    c = a.cos_tab[pos * HALF_ROT + i];
                    sn = a.sin_tab[pos * HALF_ROT + i];
                }
                const float k0 = kr[i] + mu[i], k1 = kr[i + HALF_ROT] + mu[i + HALF_ROT];
                const float r0 = k0 * c - k1 * sn, r1 = k0 * sn + k1 * c;
#pragma unroll
                for (int h = 0; h < G; ++h) dot[h] += qr[h][i] * r0 + qr[h][i + HALF_ROT] * r1;
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float v = (x[h] + qm[h] + dot[h]) * SL2;
                x[h] = v;
                mx[h] = v;
            }
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        float v = mx[h];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) red[h][warp] = v;
    }
    __syncthreads();
    if (t < G) {
        float v = red[t][0];
        for (int w = 1; w < 8; ++w) v = fmaxf(v, red[t][w]);
        tm[t] = v;
    }
}

__global__ void __launch_bounds__(256) probs_kernel(KvtcAttnArgs a) {
    const int r = blockIdx.x, kvh = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int n = a.s.n_list[r], tiles = (a.cap + 255) / 256;
    __shared__ float red[G][8];
    __shared__ float res[G];
    if (t < G) {
        const float* tm = a.s.tmax + ((size_t) r * NKV + kvh) * tiles * G;
        float v = neg_inf();
        for (int k = 0; k < tiles && k * 256 < n; ++k) v = fmaxf(v, tm[(size_t) k * G + t]);
        res[t] = v;
    }
    __syncthreads();
    float M[G], sum[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        M[h] = res[h];
        sum[h] = 0.0f;
    }
    for (int j = t; j < n; j += 256) {
        const float* x = a.s.sp + ((size_t) r * a.cap + j) * NH + kvh * G;
        uint16_t* p = a.s.pr + ((size_t) r * a.cap + j) * NH + kvh * G;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float v = M[h] == neg_inf() || x[h] == neg_inf() ? 0.0f : exp2f(x[h] - M[h]);
            p[h] = __half_as_ushort(__float2half_rn(v));
            sum[h] += v;
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        float v = sum[h];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[h][warp] = v;
    }
    __syncthreads();
    if (t < G) {
        float v = 0.0f;
        for (int w = 0; w < 8; ++w) v += red[t][w];
        float* part_acc = a.part + (size_t) r * (size_t) a.stride;
        float* part_m = part_acc + (size_t) a.n_chunks * NKV * G * HD;
        float* part_l = part_m + (size_t) a.n_chunks * NKV * G;
        const int slot = kvh * a.n_chunks + a.chunk;
        part_m[slot * G + t] = res[t];
        part_l[slot * G + t] = v;
        a.s.lsum[(size_t) r * NH + kvh * G + t] = v;
    }
}

// ---- 8. each row's value coefficients: z[r][hh][c] = sum_j p[j][hh] y_j,c over its own cells (A and B stored along
// the heads and the components: ldmatrix.trans)
__global__ void __launch_bounds__(128) zv_gemm(KvtcAttnArgs a) {
    const int r = blockIdx.y, n = a.s.n_list[r], c0 = blockIdx.x * 64;
    if (n == 0) return;
    const int kp = a.t.kept_pad[1];
    const uint64_t* pbr = a.s.pbit + (size_t) r * a.cap;
    const uint16_t* pr = a.s.pr + (size_t) r * a.cap * NH;
    auto la = [&](int k0, int i) {   // row k0 + i / 2 of the probabilities, heads 8 (i & 1) ..
        const int j = k0 + (i >> 1);
        return j < n ? *reinterpret_cast<const uint4*>(pr + (size_t) j * NH + (i & 1) * 8) : make_uint4(0, 0, 0, 0);
    };
    auto lb = [&](int k0, int i) {   // cell k0 + i / 8, components c0 + 8 (i & 7) ..
        const int j = k0 + (i >> 3), g = c0 / 8 + (i & 7);
        const uint64_t pb = j < n ? pbr[j] : kNoBit;
        return coef_fetch(a, pb, 1, g);
    };
    auto st = [&](int row, int col, float v) {
        if (c0 + col < kp) a.s.z[((size_t) r * NH + row) * kp + c0 + col] = v;
    };
    auto mb = [&](const Coef& c) { return coef_make(a, c, 1); };
    block_gemm<16, 64, 1, 4, true, true>(pad32(n), la, Same{}, lb, mb, st);
}

// ---- 9. the values back: acc[h][d] = l (z[hh] / l . B_V,H(layer, kvh) + mu_V,H), into the merge's chunk. z / l is a
// weighted mean of coefficients, in the fp16 range whatever the row's sum.
__global__ void __launch_bounds__(128) out_gemm(KvtcAttnArgs a) {
    const int nt = blockIdx.x, kvh = blockIdx.y, r = blockIdx.z;
    if (a.s.n_list[r] == 0) return;
    const int kp = a.t.kept_pad[1], kept = a.t.kept[1];
    const size_t col0 = (size_t) (a.layer * NKV + kvh) * HD + nt * 64;
    const float* z = a.s.z + ((size_t) r * NH + kvh * G) * kp;
    const float* lsum = a.s.lsum + (size_t) r * NH + kvh * G;
    auto la = [&](int k0, int i) {
        const int m = i >> 2;
        if (m >= G || !(lsum[m] > 0.0f)) return make_uint4(0, 0, 0, 0);
        const float* p = z + (size_t) m * kp + k0 + (i & 3) * 8;
        const float inv = 1.0f / lsum[m];
        float w[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) w[e] = p[e] * inv;
        return pack8(w);
    };
    auto lb = [&](int k0, int i) {   // B along n: row k0 + i / 8 of the value basis
        const int k = k0 + (i >> 3);
        return k < kept ? *reinterpret_cast<const uint4*>(a.t.basis_vh + (size_t) k * a.t.dims + col0 + (i & 7) * 8)
                        : make_uint4(0, 0, 0, 0);
    };
    float* part_acc = a.part + (size_t) r * (size_t) a.stride;
    const int slot = kvh * a.n_chunks + a.chunk;
    const float* mu = a.t.mean_vh + col0;
    auto st = [&](int row, int col, float v) {
        if (row < G) part_acc[((size_t) slot * G + row) * HD + nt * 64 + col] = lsum[row] * (v + mu[col]);
    };
    block_gemm<16, 64, 1, 4, false, true>(kp, la, Same{}, lb, Same{}, st);
}

// ---- 10. the union's marks cleared (and those of the blocks that found it full); the window's counts zeroed (the
// dropped cells summed into counts[3])
__global__ void __launch_bounds__(256) fin_kernel(KvtcAttnArgs a) {
    const int nu = min(a.s.counts[0], a.s.ucap / 4), no = a.s.counts[1];
    for (int i = threadIdx.x; i < nu; i += 256) a.s.mark[a.s.ublocks[i]] = -1;
    for (int i = threadIdx.x; i < no; i += 256) a.s.mark[a.s.over[i]] = -1;
    __syncthreads();
    if (threadIdx.x == 0) {
        a.s.counts[3] += a.s.counts[2];
        a.s.counts[0] = a.s.counts[1] = a.s.counts[2] = 0;
    }
}

// grid (rows, dims / 256), one warp: a row's heads through the Hadamard
template <typename T>
__global__ void hadamard_rows_kernel(const T* in, T* out, int64_t dims) {
    const int64_t r = blockIdx.x, h = blockIdx.y;
    const int lane = threadIdx.x;
    float reg[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const T v = in[r * dims + h * HD + g * 32 + lane];
        if constexpr (sizeof(T) == 2) reg[g] = __half2float(__ushort_as_half(v));
        else reg[g] = v;
    }
    kvtc_dev::fwht_regs(reg, lane);
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        if constexpr (sizeof(T) == 2) out[r * dims + h * HD + g * 32 + lane] = __half_as_ushort(__float2half_rn(reg[g]));
        else out[r * dims + h * HD + g * 32 + lane] = reg[g];
    }
}

}  // namespace

size_t kvtc_attn_scratch_bytes(int rows, int cap, int64_t blocks, const KvtcTables& t) {
    const size_t R = (size_t) rows, C = (size_t) cap, U = (size_t) union_cap(rows, cap);
    const size_t kk = (size_t) pad32(t.kept[0]), kv = (size_t) pad32(t.kept[1]);
    return align256(R * 4) + 2 * align256(R * C * 4) + align256((size_t) blocks * 4) + align256(U / 4 * 4) +
           align256(4 * 4) + align256(R * C * 4) + align256(U * NKV * NROT * 4) + align256(R * NH * kk * 2) +
           align256(R * NH * PASS * 4) + align256(R * NH * NROT * 4) + align256(R * NH * 4) + align256(R * C * NH * 4) +
           align256(R * C * NH * 2) + align256(R * NH * 4) + align256(R * NH * kv * 4) + align256(R * C * 8) +
           align256(R * NKV * ((C + 255) / 256) * G * 4);
}

bool kvtc_attn_scratch_init(void* base, int rows, int cap, int64_t blocks, const KvtcTables& t, KvtcAttnScratch& s,
                            void* stream) {
    const size_t R = (size_t) rows, C = (size_t) cap, U = (size_t) union_cap(rows, cap);
    const size_t kk = (size_t) pad32(t.kept[0]), kv = (size_t) pad32(t.kept[1]);
    unsigned char* p = static_cast<unsigned char*>(base);
    auto take = [&](size_t bytes) {
        unsigned char* q = p;
        p += align256(bytes);
        return q;
    };
    s = KvtcAttnScratch{};
    s.rows = rows;
    s.cap = cap;
    s.ucap = (int) U;
    s.n_list = (int32_t*) take(R * 4);
    s.cells = (int32_t*) take(R * C * 4);
    s.upos = (int32_t*) take(R * C * 4);
    s.mark = (int32_t*) take((size_t) blocks * 4);
    s.ublocks = (int32_t*) take(U / 4 * 4);
    s.counts = (int32_t*) take(4 * 4);
    s.over = (int32_t*) take(R * C * 4);
    s.kr = (float*) take(U * NKV * NROT * 4);
    s.pt = (uint16_t*) take(R * NH * kk * 2);
    s.qpass = (float*) take(R * NH * PASS * 4);
    s.qrot = (float*) take(R * NH * NROT * 4);
    s.qmean = (float*) take(R * NH * 4);
    s.sp = (float*) take(R * C * NH * 4);
    s.pr = (uint16_t*) take(R * C * NH * 2);
    s.lsum = (float*) take(R * NH * 4);
    s.z = (float*) take(R * NH * kv * 4);
    s.pbit = (uint64_t*) take(R * C * 8);
    s.tmax = (float*) take(R * NKV * ((C + 255) / 256) * G * 4);
    const cudaStream_t cs = (cudaStream_t) stream;
    return cudaMemsetAsync(s.mark, 0xff, (size_t) blocks * 4, cs) == cudaSuccess &&
           cudaMemsetAsync(s.counts, 0, 16, cs) == cudaSuccess && cudaMemsetAsync(s.n_list, 0, R * 4, cs) == cudaSuccess;
}

namespace {
// the stages in turn; ev (kKvtcAttnStages + 1 events, or null) recorded around each
void launch_stages(const KvtcAttnArgs& a, cudaStream_t cs, cudaEvent_t* ev) {
    const unsigned R = (unsigned) a.rows;
    auto mark = [&](int i) {
        if (ev != nullptr) cudaEventRecord(ev[i], cs);
    };
    mark(0);
    lists_kernel<<<R, 256, 0, cs>>>(a);
    mark(1);
    index_kernel<<<R, 256, 0, cs>>>(a);
    mark(2);
    qprep_kernel<<<R * NH, 32, 0, cs>>>(a);
    mark(3);
    ptk_gemm<<<dim3((unsigned) ((a.t.kept_pad[0] + 63) / 64), NKV, R), 128, 0, cs>>>(a);
    mark(4);
    rot_gemm<<<dim3(NKV, (unsigned) (a.s.ucap / 64)), 128, 0, cs>>>(a);
    mark(5);
    pass_gemm<<<dim3((unsigned) ((a.cap + 63) / 64), R), 128, 0, cs>>>(a);
    mark(6);
    logits_kernel<<<dim3(R, NKV, (unsigned) ((a.cap + 255) / 256)), 256, 0, cs>>>(a);
    probs_kernel<<<dim3(R, NKV), 256, 0, cs>>>(a);
    mark(7);
    zv_gemm<<<dim3((unsigned) ((a.t.kept_pad[1] + 63) / 64), R), 128, 0, cs>>>(a);
    mark(8);
    out_gemm<<<dim3(HD / 64, NKV, R), 128, 0, cs>>>(a);
    mark(9);
    fin_kernel<<<1, 256, 0, cs>>>(a);
    mark(10);
}
}  // namespace

void kvtc_packed_attn(const KvtcAttnArgs& a, void* stream) {
    if (a.rows > 0) launch_stages(a, (cudaStream_t) stream, nullptr);
}

void kvtc_packed_attn_timed(const KvtcAttnArgs& a, void* stream, float* ms) {
    for (int i = 0; i < kKvtcAttnStages; ++i) ms[i] = 0.0f;
    if (a.rows <= 0) return;
    cudaEvent_t ev[kKvtcAttnStages + 1];
    for (auto& e : ev) cudaEventCreate(&e);
    launch_stages(a, (cudaStream_t) stream, ev);
    cudaEventSynchronize(ev[kKvtcAttnStages]);
    for (int i = 0; i < kKvtcAttnStages; ++i) cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
    for (auto& e : ev) cudaEventDestroy(e);
}

const char* kvtc_attn_stage(int i) {
    static const char* const names[kKvtcAttnStages] = {"lists", "index", "qprep", "ptk", "rot", "pass",
                                                        "softmax", "zv", "out", "fin"};
    return i >= 0 && i < kKvtcAttnStages ? names[i] : "?";
}

void kvtc_hadamard_rows(const uint16_t* in, uint16_t* out, int64_t rows, int64_t dims, void* stream) {
    if (rows <= 0 || dims <= 0 || dims % HD != 0) return;
    hadamard_rows_kernel<uint16_t><<<dim3((unsigned) rows, (unsigned) (dims / HD)), 32, 0, (cudaStream_t) stream>>>(
        in, out, dims);
}

void kvtc_hadamard_rows_f32(const float* in, float* out, int64_t rows, int64_t dims, void* stream) {
    if (rows <= 0 || dims <= 0 || dims % HD != 0) return;
    hadamard_rows_kernel<float><<<dim3((unsigned) rows, (unsigned) (dims / HD)), 32, 0, (cudaStream_t) stream>>>(
        in, out, dims);
}

}  // namespace basalt::kernels
