// src/kernels/cuda/kitty_attn.cu - attention to the far tier's Kitty pages (include/basalt/kernels/kitty_attn.hpp) on the
// tensor cores, straight from the blocks. Ported from the far kernel of the Inkling 2 fork of Basalt 0.6.2, generalised
// over the head width (64, 128) and the query heads a key/value head serves (up to 16).
//
// A block takes up to 64 head rows (MT tiles of 16: window rows x the G query heads of one key/value head), one chunk of
// the listed pages and one key/value head, with 4 warps; warp w takes the page rows 32 w .. 32 w + 31. A page's block is
// copied to shared memory while the page before it is scored. Logits are in log2 units: operand A of QK is
// q16 = fp16(scale_log2 q) per channel, operand B the decoded keys min + scale * code (one fused multiply-add in fp16)
// unpacked from the 2-bit codes, plus a second pass over the boosted channels' high codes. The softmax runs online over
// the chunk's pages; PV takes the probabilities (fp16, scaled by 2^15 so that small ones stay normal) as A and the decoded
// values as B. A page's PV goes into its own accumulator and then into the chunk's in fp32 (the tensor core truncates its
// fp32 accumulation; a chain over a whole chunk would bias the output low against the denominator).
//
// Every listed page is full and wholly in every row's past: no causal mask, and a row's result does not depend on the
// other rows of its call.
#include "basalt/kernels/kitty_attn.hpp"

#include "basalt/kernels/kitty.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_set>

namespace basalt::kernels {
namespace {

constexpr int kN = kitty::kPage;     // rows of a page = threads of a block
constexpr float kPScale = 32768.0f;  // 2^15: a probability times it stays below fp16's largest
constexpr float kNegL = -1e30f;      // the decode partials' "no cell" maximum

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// byte offsets of a block's parts (kitty::layout) for head width HD and NB boosted channels (0 or HD / 4)
template <int HD, int NB>
struct Blk {
    static constexpr int kmask = 0;
    static constexpr int kmeta = NB ? 16 : 0;
    static constexpr int vmeta = kmeta + 4 * HD;
    static constexpr int klo = vmeta + 4 * kN;
    static constexpr int khi = klo + 4 * kN * (HD / 16);
    static constexpr int vc = khi + 4 * kN * (NB / 16);
    static constexpr int size = vc + 4 * HD * (kN / 16);
    static constexpr int kline = HD / 4;   // bytes of a row of klo (HD / 16 words)
};
static_assert(Blk<128, 32>::size == 10256 && Blk<128, 0>::size == 9216, "the Kitty block layout changed");
static_assert(Blk<64, 16>::size % 16 == 0 && Blk<64, 16>::klo % 16 == 0 && Blk<64, 16>::vc % 16 == 0, "16-byte pieces");

// the block's shared memory: two page buffers, the queries per channel, the probabilities, the rows' reductions
template <int HD, int NB>
struct Cfg {
    static constexpr int R = 64;     // the most head rows of a block
    static constexpr int QS = 72;    // q16 row stride in halves (144 B, an odd number of 16-byte pieces): no bank conflicts
    static constexpr int PS = 136;   // P row stride in halves (272 B)
    static constexpr int OS = HD + 4;   // the epilogue's output row stride in floats
    static constexpr int blk = Blk<HD, NB>::size;
    static constexpr int blk16 = (blk + 15) / 16 * 16;
    static constexpr int o_q = 2 * blk16;               // half q16[HD channels][QS]
    static constexpr int o_p = o_q + 2 * HD * QS;       // half P[R][PS]; epilogue: float m[R]
    static constexpr int o_red = o_p + 2 * R * PS;      // float [R][4 warps]: row maxima, then row sums
    static constexpr int o_bl = o_red + 4 * R * 4;      // uint8 [4 warps][32]: the boosted channel of each rank
    static constexpr int nbytes = o_bl + (NB ? 4 * 32 : 0);
};
static_assert(4 * Cfg<128, 0>::R * Cfg<128, 0>::OS <= Cfg<128, 0>::o_p, "the epilogue's output aliases the page buffers and q16");
static_assert(4 * Cfg<64, 0>::R * Cfg<64, 0>::OS <= Cfg<64, 0>::o_p, "the epilogue's output aliases the page buffers and q16");

__device__ __forceinline__ uint32_t h2u(const __half2 x) { return *reinterpret_cast<const uint32_t*>(&x); }
__device__ __forceinline__ __half2 u2h(const uint32_t x) { return *reinterpret_cast<const __half2*>(&x); }
__device__ __forceinline__ uint32_t pack_h2(const float lo, const float hi) { return h2u(__floats2half2_rn(lo, hi)); }

// x = W >> 4t: the codes of rows (or channels) 2t, 2t+1 at bits 0, 16 and of 2t+8, 2t+9 at bits 2, 18; exact halves
__device__ __forceinline__ void codes(const uint32_t x, __half2& c01, __half2& c89) {
    const uint32_t u0 = (x & 0x00030003u) | 0x64006400u;   // 1024 + c
    const uint32_t u1 = (x & 0x000C000Cu) | 0x64006400u;   // 1024 + 4c
    c01 = __hsub2(u2h(u0), __half2half2(__ushort_as_half(0x6400)));                                          // - 1024
    c89 = __hfma2(u2h(u1), __half2half2(__ushort_as_half(0x3400)), __half2half2(__ushort_as_half(0xDC00)));  // * 0.25 - 256
}
// entries i, i+1 (i even) of an array of fp16 (scale, min) pairs; a scale that is not positive counts as 0 (kitty::decode)
__device__ __forceinline__ void meta2(const uint8_t* meta, const int i, __half2& s, __half2& m) {
    const uint2 v = *reinterpret_cast<const uint2*>(meta + 4 * i);
    s = __hmax2(u2h(__byte_perm(v.x, v.y, 0x5410)), __float2half2_rn(0.0f));
    m = u2h(__byte_perm(v.x, v.y, 0x7632));
}
// 4 * scale of key channel c (the boosted plane), 0 for the sentinel of a missing rank
template <int HD>
__device__ __forceinline__ __half scale4(const uint8_t* kmeta, const int c) {
    return c < HD ? __hmul(__hmax(*reinterpret_cast<const __half*>(kmeta + 4 * c), __float2half(0.0f)), __float2half(4.0f))
                  : __float2half(0.0f);
}

// One block to shared memory in 16-byte pieces. The two halves of the 32-byte lines of vc (and of klo at width 128) swap
// places on every other group of 4 lines, so a warp's code reads hit 8 different banks.
template <int HD, int NB>
__device__ __forceinline__ void load_block(uint8_t* dst, const uint8_t* src) {
    using L = Blk<HD, NB>;
    constexpr int n16 = L::size / 16, klo0 = L::klo / 16, vc0 = L::vc / 16, nk = HD == 128 ? 2 * kN : 0, nv = 2 * HD;
#pragma unroll
    for (int i0 = 0; i0 < n16; i0 += kN) {
        const int i = i0 + (int) threadIdx.x;
        if (i < n16) {
            const int rk = i - klo0, rv = i - vc0;
            int j = i;
            bool key_line = false;   // the key codes are laid out swizzled at width 128 only
            if constexpr (nk > 0) key_line = (unsigned) rk < (unsigned) nk;
            if (key_line) j = klo0 + (rk ^ ((rk >> 3) & 1));
            else if ((unsigned) rv < (unsigned) nv) j = vc0 + (rv ^ ((rv >> 3) & 1));
            const unsigned d = (unsigned) __cvta_generic_to_shared(dst + 16 * j);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src + 16 * i) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// MT: the tiles of 16 head rows a block takes (G query heads a window row); TR window rows a block
template <int HD, int NB, int MT>
__global__ void __launch_bounds__(kN, 2) kitty_attn_kernel(const float* q_all, int rows, int n_head, int G, float c_l2, KittyPages f,
                                                           float* part, int stride, int s0, float* ml) {
    using C = Cfg<HD, NB>;
    using L = Blk<HD, NB>;
    constexpr int QS = C::QS, PS = C::PS, JD = HD / 32, DW = HD / 4;   // DW: the value dims a warp takes
    constexpr int R = 16 * MT;
    const int TR = R / G;

    extern __shared__ float4 far_smem[];
    uint8_t* smem = reinterpret_cast<uint8_t*>(far_smem);
    __half* q16 = reinterpret_cast<__half*>(smem + C::o_q);
    __half* P_s = reinterpret_cast<__half*>(smem + C::o_p);
    float* s_red = reinterpret_cast<float*>(smem + C::o_red);

    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int sw = (g >> 2) & 1;   // the swizzle bit of the lines 32 w + 8 j + g
    const int qt = blockIdx.x, pc = blockIdx.y, h = blockIdx.z, n_kv = gridDim.z;

    // the pages [p_begin, p_end) of chunk pc
    const int n_list = min(max(f.list[0], 0), f.cap);
    const int ppc = (n_list + f.splits - 1) / f.splits;
    const int p_begin = min(pc * ppc, n_list), p_end = min(p_begin + ppc, n_list);
    const auto page_block = [&](const int ip) {
        const size_t slot = f.slot_bytes ? (size_t) f.slot_bytes : (size_t) n_kv * (size_t) L::size;
        return f.pool + (size_t) f.list[1 + ip] * slot + (size_t) h * (size_t) L::size;
    };
    int ip = p_begin;
    if (ip < p_end) load_block<HD, NB>(smem, page_block(ip));

    pdl_wait();
    pdl_launch_dependents();

    // q16 per channel; the rows past the window stay zero and are never written out
    for (int r = w; r < R; r += 4) {
        const int wr = r / G, iq = qt * TR + wr;
        float x[HD / 32];
#pragma unroll
        for (int i = 0; i < HD / 32; ++i) x[i] = 0.0f;
        if (wr < TR && iq < rows) {
            const float* qr = q_all + ((size_t) iq * n_head + (size_t) (G * h + r % G)) * HD;
#pragma unroll
            for (int i = 0; i < HD / 32; ++i) x[i] = qr[lane + 32 * i];
        }
#pragma unroll
        for (int i = 0; i < HD / 32; ++i) q16[(lane + 32 * i) * QS + r] = __float2half_rn(x[i] * c_l2);
    }

    // a thread's rows: rho(mt, hh) = 16 mt + g + 8 hh
    float O[MT][JD][4];
    float m2[MT][2], l[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int jd = 0; jd < JD; ++jd)
#pragma unroll
            for (int e = 0; e < 4; ++e) O[mt][jd][e] = 0.0f;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            m2[mt][hh] = -3.0e38f;
            l[mt][hh] = 0.0f;
        }
    }
    __syncthreads();

    int ib = 0;
    while (ip < p_end) {
        const int ip_next = ip + 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();   // block ip is in place; the page before is through its PV, so its buffer and P are free
        if (ip_next < p_end) load_block<HD, NB>(smem + (ib ^ 1) * C::blk16, page_block(ip_next));
        const uint8_t* B = smem + ib * C::blk16;

        // S[mt][j][e]: row 16 mt + g + 8 (e >> 1), page row 32 w + 8 j + 2 t + (e & 1)
        float S[MT][4][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) S[mt][j][e] = 0.0f;
        {
            // the low plane: k = channel 16 kk + 0..15, B = min + scale * code
            const uint8_t* kq = B + L::klo + L::kline * (32 * w + g);
#pragma unroll
            for (int kk = 0; kk < HD / 16; ++kk) {
                unsigned A[MT][4];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    ldsm_x4_t(A[mt][0], A[mt][1], A[mt][2], A[mt][3],
                              q16 + (16 * kk + (lane & 7) + 8 * (lane >> 4)) * QS + 16 * mt + 8 * ((lane >> 3) & 1));
                __half2 ks01, km01, ks89, km89;
                meta2(B + L::kmeta, 16 * kk + 2 * t, ks01, km01);
                meta2(B + L::kmeta, 16 * kk + 2 * t + 8, ks89, km89);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int wo = HD == 128 ? 16 * ((kk >> 2) ^ sw) + 4 * (kk & 3) : 4 * kk;
                    const uint32_t W = *reinterpret_cast<const uint32_t*>(kq + 8 * L::kline * j + wo);
                    __half2 c01, c89;
                    codes(W >> (4 * t), c01, c89);
                    const unsigned b0 = h2u(__hfma2(c01, ks01, km01)), b1 = h2u(__hfma2(c89, ks89, km89));
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) mma16816(S[mt][j], A[mt][0], A[mt][1], A[mt][2], A[mt][3], b0, b1);
                }
            }
            if constexpr (NB > 0) {
                // the boosted plane: k = rank (ascending channel order), B = 4 scale * high code; a mask with fewer than
                // NB bits leaves sentinel ranks that add 0
                uint8_t* bl = smem + C::o_bl + 32 * w;
                const uint32_t* kmask = reinterpret_cast<const uint32_t*>(B + L::kmask);
                bl[lane] = 0xFF;
                __syncwarp();
                int base = 0;
#pragma unroll
                for (int i = 0; i < HD / 32; ++i) {
                    const uint32_t mk = kmask[i];
                    if ((mk >> lane) & 1) {
                        const int k = base + __popc(mk & ((1u << lane) - 1));
                        if (k < NB) bl[k] = (uint8_t) (32 * i + lane);
                    }
                    base += __popc(mk);
                }
                __syncwarp();
                const uint8_t* kh = B + L::khi + 4 * (NB / 16) * (32 * w + g);
#pragma unroll
                for (int kk = 0; kk < NB / 16; ++kk) {
                    unsigned A[MT][4];
                    const int cr = bl[16 * kk + (lane & 7) + 8 * (lane >> 4)];
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt)
                        ldsm_x4_t(A[mt][0], A[mt][1], A[mt][2], A[mt][3], q16 + (cr < HD ? cr : 0) * QS + 16 * mt + 8 * ((lane >> 3) & 1));
                    const __half2 hs01 = __halves2half2(scale4<HD>(B + L::kmeta, bl[16 * kk + 2 * t]), scale4<HD>(B + L::kmeta, bl[16 * kk + 2 * t + 1]));
                    const __half2 hs89 = __halves2half2(scale4<HD>(B + L::kmeta, bl[16 * kk + 2 * t + 8]), scale4<HD>(B + L::kmeta, bl[16 * kk + 2 * t + 9]));
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t W = *reinterpret_cast<const uint32_t*>(kh + 4 * (NB / 16) * 8 * j + 4 * kk);   // line 32 w + 8 j + g
                        __half2 c01, c89;
                        codes(W >> (4 * t), c01, c89);
                        const unsigned b0 = h2u(__hmul2(c01, hs01)), b1 = h2u(__hmul2(c89, hs89));
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) mma16816(S[mt][j], A[mt][0], A[mt][1], A[mt][2], A[mt][3], b0, b1);
                    }
                }
            }
        }

        // the row's largest logit over this warp's page rows
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float mx = -3.0e38f;
#pragma unroll
                for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fmaxf(S[mt][j][2 * hh], S[mt][j][2 * hh + 1]));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                if (t == 0) s_red[4 * (16 * mt + g + 8 * hh) + w] = mx;
            }
        __syncthreads();

        // the online softmax; P to the tensor cores as fp16 of p 2^15 (undone in the epilogue), the denominator in fp32
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int rho = 16 * mt + g + 8 * hh;
                const float4 v = *reinterpret_cast<const float4*>(s_red + 4 * rho);
                const float mn = fmaxf(m2[mt][hh], fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
                const float msub = mn <= -3.0e38f ? 0.0f : mn;
                const float alpha = exp2f(m2[mt][hh] - msub);
                m2[mt][hh] = mn;
                float ls = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float p0 = exp2f(S[mt][j][2 * hh] - msub), p1 = exp2f(S[mt][j][2 * hh + 1] - msub);
                    ls += p0 + p1;
                    *reinterpret_cast<uint32_t*>(P_s + rho * PS + 32 * w + 8 * j + 2 * t) = pack_h2(p0 * kPScale, p1 * kPScale);
                }
                l[mt][hh] = l[mt][hh] * alpha + ls;
#pragma unroll
                for (int jd = 0; jd < JD; ++jd) {
                    O[mt][jd][2 * hh] *= alpha;
                    O[mt][jd][2 * hh + 1] *= alpha;
                }
            }
        __syncthreads();

        // PV: k = page row 16 kp + 0..15, n = value DW w + 8 jd + 0..7, B = min + scale * code
        {
            const uint8_t* vq = B + L::vc + 32 * (DW * w + g);
            float Op[MT][JD][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int jd = 0; jd < JD; ++jd)
#pragma unroll
                    for (int e = 0; e < 4; ++e) Op[mt][jd][e] = 0.0f;
#pragma unroll
            for (int kp = 0; kp < kN / 16; ++kp) {
                unsigned A[MT][4];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    ldsm_x4(A[mt][0], A[mt][1], A[mt][2], A[mt][3], P_s + (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * PS + 16 * kp + 8 * (lane >> 4));
                __half2 vs01, vm01, vs89, vm89;
                meta2(B + L::vmeta, 16 * kp + 2 * t, vs01, vm01);
                meta2(B + L::vmeta, 16 * kp + 2 * t + 8, vs89, vm89);
#pragma unroll
                for (int jd = 0; jd < JD; ++jd) {
                    const uint32_t W = *reinterpret_cast<const uint32_t*>(vq + 256 * jd + 16 * ((kp >> 2) ^ sw) + 4 * (kp & 3));
                    __half2 c01, c89;
                    codes(W >> (4 * t), c01, c89);
                    const unsigned b0 = h2u(__hfma2(c01, vs01, vm01)), b1 = h2u(__hfma2(c89, vs89, vm89));
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) mma16816(Op[mt][jd], A[mt][0], A[mt][1], A[mt][2], A[mt][3], b0, b1);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int jd = 0; jd < JD; ++jd)
#pragma unroll
                    for (int e = 0; e < 4; ++e) O[mt][jd][e] += Op[mt][jd][e];
        }
        ib ^= 1;
        ip = ip_next;
    }

    // the chunk's slot of each row: the row sums over the quad and the warps, then (m, l) and the output
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            l[mt][hh] += __shfl_xor_sync(0xffffffffu, l[mt][hh], 1);
            l[mt][hh] += __shfl_xor_sync(0xffffffffu, l[mt][hh], 2);
        }
    __syncthreads();   // PV is done: the page buffers, q16, P and s_red are free (no copy is in flight after the last page)
    float* Os = reinterpret_cast<float*>(smem);
    float* s_m = reinterpret_cast<float*>(smem + C::o_p);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int rho = 16 * mt + g + 8 * hh;
#pragma unroll
            for (int jd = 0; jd < JD; ++jd)
                *reinterpret_cast<float2*>(Os + rho * C::OS + DW * w + 8 * jd + 2 * t) = make_float2(O[mt][jd][2 * hh], O[mt][jd][2 * hh + 1]);
            if (t == 0) {
                s_red[4 * rho + w] = l[mt][hh];
                if (w == 0) s_m[rho] = m2[mt][hh];
            }
        }
    __syncthreads();
    for (int r = w; r < R; r += 4) {
        const int wr = r / G, iq = qt * TR + wr;
        if (wr >= TR || iq >= rows) continue;
        if (ml) {   // the probe: the chunk's (largest, sum) alone, [chunk][row][head]
            if (lane == 0) {
                const float4 ls = *reinterpret_cast<const float4*>(s_red + 4 * r);
                const float m = s_m[r];
                *reinterpret_cast<float2*>(ml + 2 * (((size_t) (s0 + pc) * rows + iq) * n_head + (size_t) (G * h + r % G))) =
                    make_float2(m <= -3.0e38f ? kNegL : m, (ls.x + ls.y) + (ls.z + ls.w));
            }
            continue;
        }
        float* out = part + (((size_t) iq * n_head + (size_t) (G * h + r % G)) * (size_t) stride + (size_t) (s0 + pc)) * (HD + 2);
        const float m = s_m[r];
        if (lane == 0) {
            const float4 ls = *reinterpret_cast<const float4*>(s_red + 4 * r);
            out[0] = m <= -3.0e38f ? kNegL : m;
            out[1] = (ls.x + ls.y) + (ls.z + ls.w);
        }
#pragma unroll
        for (int i = 0; i < HD / 32; ++i)
            out[2 + lane + 32 * i] = m <= -3.0e38f ? 0.0f : Os[r * C::OS + lane + 32 * i] * (1.0f / kPScale);   // exact: undoes P's scaling
    }
}

template <int HD, int NB>
void launch(const float* q, int rows, int n_head, int n_kv, float c_l2, const KittyPages& f, float* part, int stride, int s0,
            cudaStream_t s, float* ml = nullptr) {
    const int G = n_head / n_kv;
    const int mt = rows * G <= 16 ? 1 : rows * G <= 32 ? 2 : rows * G <= 48 ? 3 : 4;   // the tiles a block needs for the window
    const int tr = 16 * mt / G;
    const dim3 grid((unsigned) ((rows + tr - 1) / tr), (unsigned) f.splits, (unsigned) n_kv);
    const int smem = Cfg<HD, NB>::nbytes;
    const auto go = [&](auto kernel) {
        // the dynamic shared memory past 48 KiB, once per kernel (the variants share one pointer type, so the kernel's
        // address is the key, not a static of this lambda)
        static std::mutex mu;
        static std::unordered_set<const void*> opted;
        {
            std::lock_guard<std::mutex> lock(mu);
            if (opted.insert((const void*) kernel).second) {
                const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
                if (e != cudaSuccess) basalt::log::error("basalt", "kitty_attn: %d bytes of shared memory: %s", smem, cudaGetErrorString(e));
            }
        }
        launch_pdl(kernel, grid, dim3(kN), (size_t) smem, s, q, rows, n_head, G, c_l2, f, part, stride, s0, ml);
    };
    if (mt == 1) go(kitty_attn_kernel<HD, NB, 1>);
    else if (mt == 2) go(kitty_attn_kernel<HD, NB, 2>);
    else if (mt == 3) go(kitty_attn_kernel<HD, NB, 3>);
    else go(kitty_attn_kernel<HD, NB, 4>);
}

// The probe's sum: for each row and head (a block), every page's share of the row's attention to the pages, added to
// score[the page's slot]
__global__ void kitty_probe_score_kernel(const float2* ml, int pages, int rows_heads, const int32_t* list, float* score) {
    __shared__ float red[32];
    const int rh = blockIdx.x, tid = threadIdx.x;
    const auto block_reduce = [&](float v, bool is_max) {
        for (int o = 16; o > 0; o >>= 1) {
            const float u = __shfl_xor_sync(0xffffffffu, v, o);
            v = is_max ? fmaxf(v, u) : v + u;
        }
        if ((tid & 31) == 0) red[tid >> 5] = v;
        __syncthreads();
        v = tid < (int) (blockDim.x >> 5) ? red[tid] : (is_max ? kNegL : 0.0f);
        if (tid < 32)
            for (int o = 16; o > 0; o >>= 1) {
                const float u = __shfl_xor_sync(0xffffffffu, v, o);
                v = is_max ? fmaxf(v, u) : v + u;
            }
        if (tid == 0) red[0] = v;
        __syncthreads();
        v = red[0];
        __syncthreads();
        return v;
    };
    float mx = kNegL;
    for (int p = tid; p < pages; p += blockDim.x) mx = fmaxf(mx, ml[(size_t) p * rows_heads + rh].x);
    mx = block_reduce(mx, true);
    if (mx <= kNegL) return;   // no page holds anything for this row and head
    float z = 0.0f;
    for (int p = tid; p < pages; p += blockDim.x) {
        const float2 v = ml[(size_t) p * rows_heads + rh];
        z += v.y * exp2f(v.x - mx);
    }
    z = block_reduce(z, false);
    if (!(z > 0.0f)) return;
    const float inv = 1.0f / z;
    for (int p = tid; p < pages; p += blockDim.x) {
        const float2 v = ml[(size_t) p * rows_heads + rh];
        const float share = v.y * exp2f(v.x - mx) * inv;
        if (share > 0.0f) atomicAdd(score + list[1 + p], share);
    }
}

template <int HD, int NB>
void prepare_all() {
    const int smem = Cfg<HD, NB>::nbytes;
    cudaFuncSetAttribute(kitty_attn_kernel<HD, NB, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(kitty_attn_kernel<HD, NB, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(kitty_attn_kernel<HD, NB, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(kitty_attn_kernel<HD, NB, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}

}  // namespace

void kitty_attn_prepare(int head_dim, int n_boost) {
    if (head_dim == 128) {
        if (n_boost) prepare_all<128, 32>();
        else prepare_all<128, 0>();
    } else if (head_dim == 64) {
        if (n_boost) prepare_all<64, 16>();
        else prepare_all<64, 0>();
    }
    (void) cudaGetLastError();
}

void kitty_attn_probe(const float* q, int rows, int n_head, int n_kv, int head_dim, float scale_log2, const KittyPages& pages,
                      float* ml, float* score, void* stream) {
    if (rows <= 0 || pages.splits <= 0) return;
    if (n_kv < 1 || n_head % n_kv || n_head / n_kv > 16 || !pages.pool || !pages.list || pages.splits > pages.cap ||
        (head_dim != 128 && head_dim != 64) || (pages.n_boost != 0 && pages.n_boost != head_dim / 4) || !ml || !score) {
        basalt::log::error("basalt", "kitty_attn_probe: invalid arguments (heads %d/%d, width %d, pages %d)", n_head, n_kv, head_dim,
                           pages.splits);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    if (head_dim == 128) {
        if (pages.n_boost) launch<128, 32>(q, rows, n_head, n_kv, scale_log2, pages, nullptr, 0, 0, s, ml);
        else launch<128, 0>(q, rows, n_head, n_kv, scale_log2, pages, nullptr, 0, 0, s, ml);
    } else {
        if (pages.n_boost) launch<64, 16>(q, rows, n_head, n_kv, scale_log2, pages, nullptr, 0, 0, s, ml);
        else launch<64, 0>(q, rows, n_head, n_kv, scale_log2, pages, nullptr, 0, 0, s, ml);
    }
    kitty_probe_score_kernel<<<rows * n_head, 256, 0, s>>>(reinterpret_cast<const float2*>(ml), pages.splits, rows * n_head, pages.list,
                                                           score);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "kitty_attn_probe: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void kitty_attn_partials(const float* q, int rows, int n_head, int n_kv, int head_dim, float scale_log2, const KittyPages& pages,
                         float* part, int stride, int s0, void* stream) {
    if (rows <= 0 || pages.splits <= 0) return;
    if (n_kv < 1 || n_head % n_kv || n_head / n_kv > 16 || !pages.pool || !pages.list || pages.cap < 1 ||
        (head_dim != 128 && head_dim != 64) || (pages.n_boost != 0 && pages.n_boost != head_dim / 4)) {
        basalt::log::error("basalt", "kitty_attn_partials: invalid arguments (heads %d/%d, width %d, boost %d)", n_head, n_kv, head_dim,
                           pages.n_boost);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    if (head_dim == 128) {
        if (pages.n_boost) launch<128, 32>(q, rows, n_head, n_kv, scale_log2, pages, part, stride, s0, s);
        else launch<128, 0>(q, rows, n_head, n_kv, scale_log2, pages, part, stride, s0, s);
    } else {
        if (pages.n_boost) launch<64, 16>(q, rows, n_head, n_kv, scale_log2, pages, part, stride, s0, s);
        else launch<64, 0>(q, rows, n_head, n_kv, scale_log2, pages, part, stride, s0, s);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "kitty_attn_partials: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
