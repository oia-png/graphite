// src/spec/gru_train.cu - trains a GRU drafter (include/basalt/spec/gru_format.hpp) on a model's final hidden rows, on
// the GPU, and checks it the way it will be used: drafts after every position of held-out answers, kept while they
// match.
//
//   gru_train --dump hidden.bin --index hidden_index.bin --gguf MODEL.gguf --out MODEL.bgru
//             [--vocab 8192] [--rank 512] [--steps 8] [--epochs 8] [--batch 512] [--lr 2e-3] [--dropout 0.3] [--wd 0.1]
//             [--kind prose|code|think]   (the positions of one kind of text only: spec/text_state.hpp)
//   gru_train --eval MODEL.bgru --dump ... --index ... --gguf ... [--kind K]   (no training: a drafter's held-out
//             simulation on the index's held-out answers, e.g. answers the engine wrote, to set against its decoding)
//
// hidden.bin: what an engine run with BASALT_DUMP_HIDDEN wrote (prompt chunks' rows after the output norm, BF16).
// hidden_index.bin: the answers in it, "HIDX" v1: u32 count, then per answer u32 set (0 held out, 1 training),
// u32 start (where the answer begins in its token ids), u32 n_ids, u32 0, u64 from, u64 to (its byte range of the dump),
// then n_ids int32 token ids of the whole prompt (template and answer).
//
// A training example is an answer position j: input h[j] and F[j+1] (the token h[j] picked), targets F[j+2 .. j+1+K].
// The draft vocabulary is the most frequent answer tokens; the others are UNK. The model's own head rows of the
// vocabulary score the drafts (frozen) and an UNK row is learned. Products on cuBLAS (TF32); everything else here.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/spec/text_state.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/spec/gru_format.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

#define CK(x)                                                                                                       \
    do {                                                                                                            \
        const cudaError_t e_ = (x);                                                                                 \
        if (e_ != cudaSuccess) {                                                                                    \
            std::fprintf(stderr, "CUDA: %s (%s:%d)\n", cudaGetErrorString(e_), __FILE__, __LINE__);                 \
            std::exit(1);                                                                                           \
        }                                                                                                           \
    } while (0)
#define CB(x)                                                                                                       \
    do {                                                                                                            \
        const cublasStatus_t s_ = (x);                                                                              \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                                          \
            std::fprintf(stderr, "cuBLAS: status %d (%s:%d)\n", (int) s_, __FILE__, __LINE__);                      \
            std::exit(1);                                                                                           \
        }                                                                                                           \
    } while (0)

constexpr double kPi = 3.14159265358979323846;

int seek(std::FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (int64_t) off, SEEK_SET);
#else
    return fseeko(f, (off_t) off, SEEK_SET);
#endif
}

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "gru_train: %s\n", m.c_str());
    std::exit(1);
}

// ---------------------------------------------------------------- kernels

constexpr uint32_t kSaltX = 1, kSaltPh = 2, kSaltE = 3, kSaltO = 4;

__device__ __forceinline__ uint32_t mix(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t x = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ c * 0xC2B2AE3Du;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}
// dropout: 0 or 1 / (1 - p), the same for the same (seed, salt, index) in the forward and the backward pass
__device__ __forceinline__ float keep(uint32_t seed, uint32_t salt, uint64_t i, float p) {
    if (p <= 0.0f) return 1.0f;
    const float u = (float) (mix(seed, salt, (uint32_t) i ^ (uint32_t) (i >> 32) * 0x2545F491u) >> 8) * (1.0f / 16777216.0f);
    return u < p ? 0.0f : 1.0f / (1.0f - p);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// out[b][h] = X[idx[b]][h] (BF16) with dropout
__global__ void k_rows_in(const __nv_bfloat16* __restrict__ X, const int* __restrict__ idx, int B, int H, float p, uint32_t seed,
                          float* __restrict__ out) {
    const int64_t n = (int64_t) B * H;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int b = (int) (i / H), h = (int) (i % H);
        out[i] = __bfloat162float(X[(int64_t) idx[b] * H + h]) * keep(seed, kSaltX, (uint64_t) i, p);
    }
}
// Y [B][2R] (no bias yet): PH = drop(Y[:, :R] + b), G0 = tanh(Y[:, R:] + b)
__global__ void k_start(const float* __restrict__ Y, const float* __restrict__ b_in, int B, int R, float p, uint32_t seed,
                        float* __restrict__ PH, float* __restrict__ G0) {
    const int n = B * 2 * R;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int b = i / (2 * R), j = i % (2 * R);
        const float v = Y[i] + b_in[j];
        if (j < R) PH[b * R + j] = v * keep(seed, kSaltPh, (uint64_t) b * R + j, p);
        else G0[b * R + j - R] = tanhf(v);
    }
}
__global__ void k_gather(const float* __restrict__ E, const int* __restrict__ tok, int rows, int H, float* __restrict__ out) {
    const int64_t n = (int64_t) rows * H;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = E[(int64_t) tok[i / H] * H + i % H];
}
// Y = (Y + b) * dropout
__global__ void k_bias_drop(float* __restrict__ Y, const float* __restrict__ b, int rows, int cols, float p, uint32_t seed,
                            uint32_t salt) {
    const int64_t n = (int64_t) rows * cols;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        Y[i] = (Y[i] + b[i % cols]) * keep(seed, salt, (uint64_t) i, p);
}
// U [K*B][2R]: row k B + b is [E[k B + b], PH[b]]
__global__ void k_build_u(const float* __restrict__ Ep, const float* __restrict__ PH, int B, int K, int R, float* __restrict__ U) {
    const int64_t n = (int64_t) K * B * 2 * R;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / (2 * R);
        const int j = (int) (i % (2 * R)), b = (int) (r % B);
        U[i] = j < R ? Ep[r * R + j] : PH[(int64_t) b * R + j - R];
    }
}
// one GRU step for B rows: GI, GH with their biases, Gp the state before
__global__ void k_gru_fwd(const float* __restrict__ GI, const float* __restrict__ GH, const float* __restrict__ Gp, int B, int R,
                          float* __restrict__ G, float* __restrict__ Rs, float* __restrict__ Zs, float* __restrict__ Ns,
                          float* __restrict__ GHn) {
    const int n = B * R;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int b = i / R, j = i % R;
        const float* gi = GI + (int64_t) b * 3 * R;
        const float* gh = GH + (int64_t) b * 3 * R;
        const float r = sigm(gi[j] + gh[j]), z = sigm(gi[R + j] + gh[R + j]), hn = gh[2 * R + j];
        const float nn = tanhf(gi[2 * R + j] + r * hn);
        G[i] = (1.0f - z) * nn + z * Gp[i];
        if (Rs) {
            Rs[i] = r;
            Zs[i] = z;
            Ns[i] = nn;
            GHn[i] = hn;
        }
    }
}
// Oin [K*B][2R] = dropout([G (K*B rows), PH[b]])
__global__ void k_build_oin(const float* __restrict__ Gall, const float* __restrict__ PH, int B, int K, int R, float p,
                            uint32_t seed, float* __restrict__ Oin) {
    const int64_t n = (int64_t) K * B * 2 * R;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / (2 * R);
        const int j = (int) (i % (2 * R)), b = (int) (r % B);
        const float v = j < R ? Gall[r * R + j] : PH[(int64_t) b * R + j - R];
        Oin[i] = v * keep(seed, kSaltO, (uint64_t) i, p);
    }
}
// Softmax cross entropy of each row of L (+ bias) against tgt (negative: no loss, zero gradient); L becomes the
// gradient (p - onehot) * scale. acc[0] += loss, acc[1 + 2k] += right, acc[2 + 2k] += counted for the row's step k.
__global__ void k_ce(float* __restrict__ L, const float* __restrict__ bias, const int* __restrict__ tgt, int V1, int B, float scale,
                     float* __restrict__ acc) {
    const int r = blockIdx.x;
    float* row = L + (int64_t) r * V1;
    const int t = tgt[r];
    __shared__ float sm[32];
    __shared__ int si[32];
    if (t < 0) {
        for (int c = threadIdx.x; c < V1; c += blockDim.x) row[c] = 0.0f;
        return;
    }
    float mx = -3.0e38f;
    int am = 0;
    for (int c = threadIdx.x; c < V1; c += blockDim.x) {
        const float v = row[c] + bias[c];
        row[c] = v;
        if (v > mx) {
            mx = v;
            am = c;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, mx, o);
        const int a2 = __shfl_xor_sync(0xffffffffu, am, o);
        if (m2 > mx || (m2 == mx && a2 < am)) {
            mx = m2;
            am = a2;
        }
    }
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (lane == 0) {
        sm[w] = mx;
        si[w] = am;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < nw; ++k)
            if (sm[k] > sm[0] || (sm[k] == sm[0] && si[k] < si[0])) {
                sm[0] = sm[k];
                si[0] = si[k];
            }
    }
    __syncthreads();
    mx = sm[0];
    am = si[0];
    __syncthreads();
    float s = 0.0f;
    for (int c = threadIdx.x; c < V1; c += blockDim.x) s += expf(row[c] - mx);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) sm[w] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < nw; ++k) tot += sm[k];
        sm[0] = tot;
    }
    __syncthreads();
    const float sum = sm[0], lse = mx + logf(sum);
    const float lt = row[t];
    __syncthreads();
    for (int c = threadIdx.x; c < V1; c += blockDim.x) row[c] = (expf(row[c] - lse) - (c == t ? 1.0f : 0.0f)) * scale;
    if (threadIdx.x == 0) {
        const int k = r / B;
        atomicAdd(&acc[0], lse - lt);
        atomicAdd(&acc[1 + 2 * k], am == t ? 1.0f : 0.0f);
        atomicAdd(&acc[2 + 2 * k], 1.0f);
    }
}
// g_unk[h] += sum over rows of dL[r][V] O[r][h]
__global__ void k_unk_grad(const float* __restrict__ dL, const float* __restrict__ O, int rows, int V1, int H, float* __restrict__ g) {
    for (int h = blockIdx.x * blockDim.x + threadIdx.x; h < H; h += gridDim.x * blockDim.x) {
        float s = 0.0f;
        for (int r = 0; r < rows; ++r) s += dL[(int64_t) r * V1 + V1 - 1] * O[(int64_t) r * H + h];
        g[h] += s;
    }
}
// dOin [K*B][2R] through its dropout: the G part to dG, the PH part summed over the steps into dPH (which it sets)
__global__ void k_split_oin(const float* __restrict__ dOin, int B, int K, int R, float p, uint32_t seed, float* __restrict__ dG,
                            float* __restrict__ dPH) {
    const int64_t nG = (int64_t) K * B * R;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < nG + (int64_t) B * R; i += (int64_t) gridDim.x * blockDim.x) {
        if (i < nG) {
            const int64_t r = i / R;
            const int j = (int) (i % R);
            const int64_t at = r * 2 * R + j;
            dG[i] = dOin[at] * keep(seed, kSaltO, (uint64_t) at, p);
        } else {
            const int64_t q = i - nG;
            const int b = (int) (q / R), j = (int) (q % R);
            float s = 0.0f;
            for (int k = 0; k < K; ++k) {
                const int64_t at = ((int64_t) k * B + b) * 2 * R + R + j;
                s += dOin[at] * keep(seed, kSaltO, (uint64_t) at, p);
            }
            dPH[q] = s;
        }
    }
}
// one GRU step back: dg is the gradient of its output (all paths); writes dGI, dGH (3R each) and dgp = dg z (the
// direct path to the state before; the caller adds dGH W_hh)
__global__ void k_gru_bwd(const float* __restrict__ dg, const float* __restrict__ Rs, const float* __restrict__ Zs,
                          const float* __restrict__ Ns, const float* __restrict__ GHn, const float* __restrict__ Gp, int B, int R,
                          float* __restrict__ dGI, float* __restrict__ dGH, float* __restrict__ dgp) {
    const int n = B * R;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int b = i / R, j = i % R;
        const float r = Rs[i], z = Zs[i], nn = Ns[i], hn = GHn[i], d = dg[i];
        const float dn = d * (1.0f - z), dz = d * (Gp[i] - nn);
        const float dan = dn * (1.0f - nn * nn);
        const float dr = dan * hn;
        const float dar = dr * r * (1.0f - r), daz = dz * z * (1.0f - z);
        float* gi = dGI + (int64_t) b * 3 * R;
        float* gh = dGH + (int64_t) b * 3 * R;
        gi[j] = dar;
        gi[R + j] = daz;
        gi[2 * R + j] = dan;
        gh[j] = dar;
        gh[R + j] = daz;
        gh[2 * R + j] = dan * r;
        dgp[i] = d * z;
    }
}
__global__ void k_add(float* __restrict__ y, const float* __restrict__ x, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) y[i] += x[i];
}
// dU [K*B][2R]: the embedding part through e's dropout to dE; the PH part summed over the steps added to dPH
__global__ void k_split_u(const float* __restrict__ dU, int B, int K, int R, float p, uint32_t seed, float* __restrict__ dE,
                          float* __restrict__ dPH) {
    const int64_t nE = (int64_t) K * B * R;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < nE + (int64_t) B * R; i += (int64_t) gridDim.x * blockDim.x) {
        if (i < nE) {
            const int64_t r = i / R;
            const int j = (int) (i % R);
            dE[i] = dU[r * 2 * R + j] * keep(seed, kSaltE, (uint64_t) i, p);
        } else {
            const int64_t q = i - nE;
            const int b = (int) (q / R), j = (int) (q % R);
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += dU[((int64_t) k * B + b) * 2 * R + R + j];
            dPH[q] += s;
        }
    }
}
// D [B][2R] = [dPH through PH's dropout, dG0 through tanh]
__global__ void k_dstart(const float* __restrict__ dPH, const float* __restrict__ dG0, const float* __restrict__ G0, int B, int R,
                         float p, uint32_t seed, float* __restrict__ D) {
    const int n = B * 2 * R;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int b = i / (2 * R), j = i % (2 * R);
        if (j < R) D[i] = dPH[b * R + j] * keep(seed, kSaltPh, (uint64_t) b * R + j, p);
        else {
            const float g = G0[b * R + j - R];
            D[i] = dG0[b * R + j - R] * (1.0f - g * g);
        }
    }
}
__global__ void k_sumsq(const float* __restrict__ g, int64_t n, float* __restrict__ acc) {
    float s = 0.0f;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) s += g[i] * g[i];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(acc, s);
}
__global__ void k_adamw(float* __restrict__ w, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v, int64_t n,
                        float lr, float wd, float gscale, float bc1, float bc2) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float gi = g[i] * gscale;
        const float mi = 0.9f * m[i] + 0.1f * gi, vi = 0.999f * v[i] + 0.001f * gi * gi;
        m[i] = mi;
        v[i] = vi;
        w[i] = w[i] * (1.0f - lr * wd) - lr * (mi / bc1) / (sqrtf(vi / bc2) + 1e-8f);
    }
}
// each row's argmax of L + bias and its probability
__global__ void k_argmax(const float* __restrict__ L, const float* __restrict__ bias, int V1, int* __restrict__ tok, float* __restrict__ prob) {
    const int r = blockIdx.x;
    const float* row = L + (int64_t) r * V1;
    __shared__ float sm[32];
    __shared__ int si[32];
    float mx = -3.0e38f;
    int am = 0;
    for (int c = threadIdx.x; c < V1; c += blockDim.x) {
        const float v = row[c] + bias[c];
        if (v > mx) {
            mx = v;
            am = c;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, mx, o);
        const int a2 = __shfl_xor_sync(0xffffffffu, am, o);
        if (m2 > mx || (m2 == mx && a2 < am)) {
            mx = m2;
            am = a2;
        }
    }
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    if (lane == 0) {
        sm[w] = mx;
        si[w] = am;
    }
    __syncthreads();
    if (threadIdx.x == 0)
        for (int k = 1; k < nw; ++k)
            if (sm[k] > sm[0] || (sm[k] == sm[0] && si[k] < si[0])) {
                sm[0] = sm[k];
                si[0] = si[k];
            }
    __syncthreads();
    mx = sm[0];
    am = si[0];
    __syncthreads();
    float s = 0.0f;
    for (int c = threadIdx.x; c < V1; c += blockDim.x) s += expf(row[c] + bias[c] - mx);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) sm[w] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < nw; ++k) tot += sm[k];
        tok[r] = am;
        prob[r] = 1.0f / tot;
    }
}

dim3 grid_for(int64_t n) { return dim3((unsigned) std::min<int64_t>((n + 255) / 256, 4096)); }

// ---------------------------------------------------------------- host

cublasHandle_t g_blas;
// C [M][N] = alpha op(A) op(B) + beta C, all row-major; op(A) is M x K (A stored K x M when ta), op(B) K x N (N x K when tb)
void mm(bool ta, bool tb, int M, int N, int K, const float* A, const float* B, float* C, float beta = 0.0f, float alpha = 1.0f) {
    CB(cublasGemmEx(g_blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_32F,
                    tb ? K : N, A, CUDA_R_32F, ta ? M : K, &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_FAST_TF32,
                    CUBLAS_GEMM_DEFAULT));
}

struct Args {
    std::string dump, index, gguf, out;
    std::string eval;   // a drafter to check on the held-out answers, untrained
    std::string drafts_out;   // --drafts-out FILE: each held-out position's drafts (to mix with other drafters offline)
    std::string kind;   // prose, code or think: only the positions of that kind of text (spec/text_state.hpp); empty: all
    int vocab = 8192, rank = 512, steps = 8, epochs = 8, batch = 512;
    float lr = 2e-3f, dropout = 0.3f, wd = 0.1f;
};

struct Item {
    int set = 0, start = 0;
    std::vector<int32_t> ids;
    std::vector<uint8_t> ok;   // the text after token j is of the kind trained (all of it without --kind)
    uint64_t from = 0, to = 0;
    std::unordered_map<int64_t, uint64_t> rows;   // position -> byte offset of its row in the dump
};

template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
    return p;
}

struct Param {
    const char* name;
    float* w;
    float* g;
    float* m;
    float* v;
    int64_t n;
};

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // each epoch line as it ends, into a pipe or log too (MSVC has no line buffering)
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) die(k + " needs a value");
            return argv[++i];
        };
        if (k == "--dump") a.dump = val();
        else if (k == "--index") a.index = val();
        else if (k == "--gguf") a.gguf = val();
        else if (k == "--out") a.out = val();
        else if (k == "--kind") a.kind = val();
        else if (k == "--eval") a.eval = val();
        else if (k == "--drafts-out") a.drafts_out = val();
        else if (k == "--vocab") a.vocab = std::stoi(val());
        else if (k == "--rank") a.rank = std::stoi(val());
        else if (k == "--steps") a.steps = std::stoi(val());
        else if (k == "--epochs") a.epochs = std::stoi(val());
        else if (k == "--batch") a.batch = std::stoi(val());
        else if (k == "--lr") a.lr = std::stof(val());
        else if (k == "--dropout") a.dropout = std::stof(val());
        else if (k == "--wd") a.wd = std::stof(val());
        else die("unknown argument " + k);
    }
    if (a.dump.empty() || a.index.empty() || a.gguf.empty() || (a.out.empty() && a.eval.empty())) die("give --dump, --index, --gguf and --out (or --eval)");
    // --eval: the drafter's shape and vocabulary from its file; its arrays go into the parameters below
    basalt::spec::GruHeader ehd{};
    std::vector<int32_t> evocab;
    std::vector<std::vector<float>> earrays;   // w_in, b_in, emb, w_ih, b_ih, w_hh, b_hh, w_out, b_out, head, bias
    if (!a.eval.empty()) {
        std::FILE* f = std::fopen(a.eval.c_str(), "rb");
        if (!f || std::fread(&ehd, sizeof ehd, 1, f) != 1 || std::memcmp(ehd.magic, basalt::spec::kGruMagic, 4) != 0) die(a.eval + ": not a drafter");
        evocab.resize(ehd.vocab);
        if (std::fread(evocab.data(), 4, evocab.size(), f) != evocab.size()) die(a.eval + ": truncated");
        const basalt::spec::GruSizes z(ehd);
        for (const uint64_t n : {z.w_in, z.b_in, z.emb, z.w_ih, z.b_ih, z.w_hh, z.b_hh, z.w_out, z.b_out}) {
            earrays.emplace_back((size_t) n);
            if (std::fread(earrays.back().data(), 4, (size_t) n, f) != n) die(a.eval + ": truncated");
        }
        std::vector<__nv_bfloat16> hb((size_t) z.head_bf16);
        if (std::fread(hb.data(), 2, hb.size(), f) != hb.size()) die(a.eval + ": truncated");
        earrays.emplace_back(hb.size());
        for (size_t i = 0; i < hb.size(); ++i) earrays.back()[i] = __bfloat162float(hb[i]);
        earrays.emplace_back((size_t) z.bias);
        if (std::fread(earrays.back().data(), 4, (size_t) z.bias, f) != z.bias) die(a.eval + ": truncated");
        std::fclose(f);
        a.rank = (int) ehd.rank;
        a.steps = (int) ehd.steps;
        a.vocab = (int) ehd.vocab;
        a.epochs = 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

    // ---- the answers and their rows
    std::vector<Item> items;
    {
        std::FILE* f = std::fopen(a.index.c_str(), "rb");
        if (!f) die("cannot open " + a.index);
        char magic[4];
        uint32_t ver = 0, n = 0;
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "HIDX", 4) || std::fread(&ver, 4, 1, f) != 1 || ver != 1 ||
            std::fread(&n, 4, 1, f) != 1)
            die(a.index + ": not a HIDX v1 file");
        items.resize(n);
        for (Item& it : items) {
            uint32_t h[4];
            uint64_t r[2];
            if (std::fread(h, 4, 4, f) != 4 || std::fread(r, 8, 2, f) != 2) die(a.index + ": truncated");
            it.set = (int) h[0];
            it.start = (int) h[1];
            it.ids.resize(h[2]);
            it.from = r[0];
            it.to = r[1];
            if (std::fread(it.ids.data(), 4, it.ids.size(), f) != it.ids.size()) die(a.index + ": truncated");
        }
        std::fclose(f);
    }
    // ---- the kind of text after every token, as the session drafts it (spec/text_state.hpp)
    {
        if (!a.kind.empty() && a.kind != "prose" && a.kind != "code" && a.kind != "think") die("--kind is prose, code or think");
        std::vector<uint8_t> cls;
        if (!a.kind.empty()) {
            basalt::GgufFile g(a.gguf);
            const std::vector<std::string> vocab = g.string_array("tokenizer.ggml.tokens");   // all of it, not get()'s sample
            if (vocab.empty()) die(a.gguf + ": no tokenizer.ggml.tokens");
            for (const std::string& v : vocab) cls.push_back(basalt::spec::token_class(v));
        }
        const basalt::spec::TextKind want = a.kind == "code" ? basalt::spec::TextKind::Code
                                            : a.kind == "think" ? basalt::spec::TextKind::Think : basalt::spec::TextKind::Prose;
        int64_t in_kind = 0, all = 0;
        for (Item& it : items) {
            it.ok.assign(it.ids.size(), 1);
            if (a.kind.empty()) continue;
            uint8_t st = 0;
            for (size_t j = 0; j < it.ids.size(); ++j) {
                const int32_t t = it.ids[j];
                if (t >= 0 && t < (int32_t) cls.size()) st = basalt::spec::text_step(st, cls[(size_t) t]);
                it.ok[j] = basalt::spec::text_kind(st) == want;
                if ((int) j >= it.start) {
                    in_kind += it.ok[j];
                    ++all;
                }
            }
        }
        if (!a.kind.empty())
            std::printf("kind %s: %lld of %lld answer positions (%.1f%%)\n", a.kind.c_str(), (long long) in_kind, (long long) all,
                        100.0 * in_kind / std::max<int64_t>(1, all));
    }
    std::FILE* dump = std::fopen(a.dump.c_str(), "rb");
    if (!dump) die("cannot open " + a.dump);
    int H = 0;
    for (Item& it : items) {
        uint64_t off = it.from;
        while (off < it.to) {
            int64_t pos;
            int32_t th[2];
            if (seek(dump, off) || std::fread(&pos, 8, 1, dump) != 1 || std::fread(th, 4, 2, dump) != 2)
                die(a.dump + ": truncated record");
            if (H == 0) H = th[1];
            if (th[1] != H) die(a.dump + ": rows of two widths");
            for (int t = 0; t < th[0]; ++t) it.rows[pos + t] = off + 16 + (uint64_t) t * H * 2;
            off += 16 + (uint64_t) th[0] * H * 2;
        }
    }
    const int R = a.rank, K = a.steps;

    // ---- the draft vocabulary: the most frequent training answer tokens
    std::unordered_map<int32_t, int64_t> freq;
    for (const Item& it : items)
        if (it.set == 1)
            for (size_t j = (size_t) it.start; j < it.ids.size(); ++j)
                if (it.ok[j]) ++freq[it.ids[j]];
    std::vector<std::pair<int64_t, int32_t>> order;
    for (auto& [t, c] : freq) order.push_back({-c, t});
    std::sort(order.begin(), order.end());
    const int V = a.eval.empty() ? std::min<int>(a.vocab, (int) order.size()) : (int) evocab.size(), V1 = V + 1;
    std::vector<int32_t> vocab((size_t) V);
    std::unordered_map<int32_t, int> to_v;
    int64_t covered = 0, total = 0;
    for (int i = 0; i < (int) order.size(); ++i) {
        total -= order[(size_t) i].first;
        if (i < V && a.eval.empty()) {
            vocab[(size_t) i] = order[(size_t) i].second;
            to_v[order[(size_t) i].second] = i;
            covered -= order[(size_t) i].first;
        }
    }
    if (!a.eval.empty()) {   // the drafter's own vocabulary
        vocab = evocab;
        for (int i = 0; i < V; ++i) to_v[vocab[(size_t) i]] = i;
    }
    const auto vid = [&](int32_t t) { const auto it = to_v.find(t); return it == to_v.end() ? V : it->second; };

    // ---- examples: training (95% of the training answers), validation (5%), test (held-out answers, every position)
    std::vector<int> train_items, val_items, test_items;
    for (int i = 0; i < (int) items.size(); ++i)
        if (items[(size_t) i].set != 1) test_items.push_back(i);
        else if (a.eval.empty()) train_items.push_back(i);
    std::mt19937 rng(0);
    std::shuffle(train_items.begin(), train_items.end(), rng);
    const size_t nval = train_items.size() / 20;
    val_items.assign(train_items.begin(), train_items.begin() + (long) nval);
    train_items.erase(train_items.begin(), train_items.begin() + (long) nval);
    struct Set {
        std::vector<uint64_t> off;   // the row's byte offset
        std::vector<int> prev;       // F[j+1] as a vocabulary entry
        std::vector<int> tgt;        // [n][K], -1 past the answer
    };
    const auto examples = [&](const std::vector<int>& which) {
        Set s;
        for (int ii : which) {
            const Item& it = items[(size_t) ii];
            for (int j = it.start; j + 2 < (int) it.ids.size(); ++j) {
                if (!it.ok[(size_t) j + 1]) continue;   // the anchor's text is of another kind
                const auto r = it.rows.find(j);
                if (r == it.rows.end()) continue;
                s.off.push_back(r->second);
                s.prev.push_back(vid(it.ids[(size_t) j + 1]));
                for (int k = 0; k < K; ++k) {
                    const int at = j + 2 + k;
                    s.tgt.push_back(at < (int) it.ids.size() ? vid(it.ids[(size_t) at]) : -1);
                }
            }
        }
        return s;
    };
    Set tr = examples(train_items), va = examples(val_items);
    const int64_t N = (int64_t) tr.off.size(), NV = (int64_t) va.off.size();
    // the rows on the card when they leave room for the training, else in page-locked RAM the kernels read over the bus
    // (a batch of 512 rows is 4 MiB: well under a millisecond a step)
    const auto load_rows = [&](const std::vector<uint64_t>& offs) {
        if (offs.empty()) return (__nv_bfloat16*) nullptr;   // no rows (--eval trains nothing)
        const size_t n = offs.size() * (size_t) H, bytes = std::max<size_t>(2, n * 2);
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const bool on_card = bytes + (2ull << 30) < free_b;
        uint16_t* h = nullptr;
        if (on_card) h = static_cast<uint16_t*>(std::malloc(bytes));
        else CK(cudaHostAlloc((void**) &h, bytes, cudaHostAllocMapped));
        if (!h) die("no memory for the rows");
        for (size_t i = 0; i < offs.size(); ++i)
            if (seek(dump, offs[i]) || std::fread(h + i * H, 2, (size_t) H, dump) != (size_t) H)
                die(a.dump + ": truncated row");
        __nv_bfloat16* d = nullptr;
        if (on_card) {
            d = dalloc<__nv_bfloat16>(n);
            CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
            std::free(h);
        } else {
            CK(cudaHostGetDevicePointer((void**) &d, h, 0));
            std::printf("%.2f GiB of rows in page-locked RAM\n", bytes / 1073741824.0);
        }
        return d;
    };
    __nv_bfloat16* Xtr = load_rows(tr.off);
    __nv_bfloat16* Xva = load_rows(va.off);
    std::printf("width %d, rank %d, steps %d; vocabulary %d (%.1f%% of the answer tokens); train %lld positions, val %lld; "
                "loaded in %.0f s\n", H, R, K, V, 100.0 * covered / std::max<int64_t>(1, total), (long long) N, (long long) NV, secs());

    // ---- the model's head and embedding rows of the vocabulary
    float* head = dalloc<float>((size_t) V1 * H);   // the last row: UNK, learned
    float* embd = dalloc<float>((size_t) V1 * H);   // the last row: UNK, zero
    CK(cudaMemset(head, 0, (size_t) V1 * H * 4));
    CK(cudaMemset(embd, 0, (size_t) V1 * H * 4));
    {
        basalt::GgufFile g(a.gguf);
        const basalt::TensorInfo* te = nullptr;
        const basalt::TensorInfo* to = nullptr;
        for (const auto& t : g.tensors()) {
            if (t.name == "token_embd.weight") te = &t;
            if (t.name == "output.weight") to = &t;
        }
        if (!te) die(a.gguf + ": no token_embd.weight");
        if (!to) to = te;   // a tied head
        for (const auto* t : {te, to}) {
            if (t->shape.size() != 2 || (int) t->shape[0] != H) die(a.gguf + ": " + t->name + " is not [" + std::to_string(H) + " x vocab]");
            if (!basalt::kernels::dequant_bf16_supported((int) t->type)) die(a.gguf + ": " + t->name + " has a type the dequantizer lacks");
            const uint64_t bytes = basalt::tensor_payload_bytes(*t);
            void* q = dalloc<uint8_t>(bytes);
            CK(cudaMemcpy(q, g.tensor_data(*t), bytes, cudaMemcpyHostToDevice));
            float* dst = t == te ? embd : head;
            for (int i = 0; i < V; ++i)
                basalt::kernels::dequant_f32((int) t->type, q, vocab[(size_t) i], 1, H, dst + (size_t) i * H, nullptr);
            CK(cudaDeviceSynchronize());
            CK(cudaFree(q));
            if (to == te) {
                CK(cudaMemcpy(head, embd, (size_t) V * H * 4, cudaMemcpyDeviceToDevice));
                break;
            }
        }
    }

    // ---- parameters (PyTorch's default initialisation of Linear and GRUCell)
    std::vector<Param> P;
    std::mt19937 prng(1234);
    const auto param = [&](const char* name, int64_t n, float bound) {
        Param p{name, dalloc<float>((size_t) n), dalloc<float>((size_t) n), dalloc<float>((size_t) n), dalloc<float>((size_t) n), n};
        std::vector<float> h((size_t) n);
        std::uniform_real_distribution<float> u(-bound, bound);
        for (float& x : h) x = bound > 0 ? u(prng) : 0.0f;
        CK(cudaMemcpy(p.w, h.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(p.m, 0, (size_t) n * 4));
        CK(cudaMemset(p.v, 0, (size_t) n * 4));
        P.push_back(p);
        return P.size() - 1;
    };
    const float bH = 1.0f / std::sqrt((float) H), b2R = 1.0f / std::sqrt(2.0f * R), bR = 1.0f / std::sqrt((float) R);
    const size_t iWin = param("w_in", 2LL * R * H, bH), ibin = param("b_in", 2LL * R, bH);
    const size_t iWpe = param("w_pe", (int64_t) R * H, bH), ibpe = param("b_pe", R, bH);
    const size_t iWih = param("w_ih", 3LL * R * 2 * R, bR), ibih = param("b_ih", 3LL * R, bR);
    const size_t iWhh = param("w_hh", 3LL * R * R, bR), ibhh = param("b_hh", 3LL * R, bR);
    const size_t iWout = param("w_out", (int64_t) H * 2 * R, b2R), ibout = param("b_out", H, b2R);
    const size_t iUnk = param("unk", H, 0.0f), ibias = param("bias", V1, 0.0f);
    const auto W = [&](size_t i) { return P[i].w; };
    const auto G = [&](size_t i) { return P[i].g; };
    {   // the UNK row of the head is the parameter "unk": one buffer, the head's last row
        CK(cudaFree(P[iUnk].w));
        P[iUnk].w = head + (size_t) V * H;
    }
    if (!a.eval.empty()) {   // the drafter's arrays (its head rows are the model's, as bf16, and its UNK row)
        if ((int) ehd.n_embd != H) die(a.eval + ": the drafter's width is not the dump's");
        const size_t into[] = {iWin, ibin, 0, iWih, ibih, iWhh, ibhh, iWout, ibout};
        for (size_t i = 0; i < 9; ++i)
            if (i != 2) CK(cudaMemcpy(P[into[i]].w, earrays[i].data(), earrays[i].size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(head, earrays[9].data(), earrays[9].size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(P[ibias].w, earrays[10].data(), earrays[10].size() * 4, cudaMemcpyHostToDevice));
    }

    // ---- buffers
    const int B = a.batch, BK = B * K;
    float* Xd = dalloc<float>((size_t) B * H);
    float* Y = dalloc<float>((size_t) B * 2 * R);
    float* PH = dalloc<float>((size_t) B * R);
    float* G0 = dalloc<float>((size_t) B * R);
    float* Eall = dalloc<float>((size_t) BK * H);
    float* Ep = dalloc<float>((size_t) BK * R);
    float* U = dalloc<float>((size_t) BK * 2 * R);
    float* GI = dalloc<float>((size_t) BK * 3 * R);
    float* GH = dalloc<float>((size_t) B * 3 * R);
    float* Gall = dalloc<float>((size_t) BK * R);
    float* Rs = dalloc<float>((size_t) BK * R);
    float* Zs = dalloc<float>((size_t) BK * R);
    float* Ns = dalloc<float>((size_t) BK * R);
    float* GHn = dalloc<float>((size_t) BK * R);
    float* Oin = dalloc<float>((size_t) BK * 2 * R);
    float* O = dalloc<float>((size_t) BK * H);
    float* Lg = dalloc<float>((size_t) BK * V1);
    float* dO = dalloc<float>((size_t) BK * H);
    float* dOin = dalloc<float>((size_t) BK * 2 * R);
    float* dG = dalloc<float>((size_t) BK * R);
    float* dPH = dalloc<float>((size_t) B * R);
    float* dg = dalloc<float>((size_t) B * R);
    float* dgp = dalloc<float>((size_t) B * R);
    float* dGI = dalloc<float>((size_t) BK * 3 * R);
    float* dGH = dalloc<float>((size_t) B * 3 * R);
    float* dU = dalloc<float>((size_t) BK * 2 * R);
    float* dE = dalloc<float>((size_t) BK * R);
    float* D = dalloc<float>((size_t) B * 2 * R);
    float* ones = dalloc<float>((size_t) BK);
    float* acc = dalloc<float>(1 + 2 * (size_t) K + 1);
    int* d_idx = dalloc<int>((size_t) B);
    int* d_tok = dalloc<int>((size_t) BK);   // step inputs, k B + b
    int* d_tgt = dalloc<int>((size_t) BK);
    {
        std::vector<float> h((size_t) BK, 1.0f);
        CK(cudaMemcpy(ones, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    }
    CB(cublasCreate(&g_blas));

    // one batch: rows idx of X, inputs and targets from the set; train: dropout and the backward pass into the grads
    std::vector<int> h_tok((size_t) BK), h_tgt((size_t) BK);
    const auto batch = [&](const __nv_bfloat16* X, const Set& s, const std::vector<int>& idx, bool train, uint32_t seed) {
        const int b_n = (int) idx.size();
        const float p = train ? a.dropout : 0.0f;
        for (int k = 0; k < K; ++k)
            for (int b = 0; b < B; ++b) {
                const int e = b < b_n ? idx[(size_t) b] : idx[0];
                const int prev = k == 0 ? s.prev[(size_t) e] : s.tgt[(size_t) e * K + k - 1];
                h_tok[(size_t) k * B + b] = prev < 0 ? V : prev;
                h_tgt[(size_t) k * B + b] = b < b_n ? s.tgt[(size_t) e * K + k] : -1;
            }
        std::vector<int> hi(idx);
        hi.resize((size_t) B, idx[0]);
        CK(cudaMemcpy(d_idx, hi.data(), (size_t) B * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tok, h_tok.data(), (size_t) BK * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tgt, h_tgt.data(), (size_t) BK * 4, cudaMemcpyHostToDevice));
        int counted = 0;
        for (int t : h_tgt) counted += t >= 0;
        // forward
        k_rows_in<<<grid_for((int64_t) B * H), 256>>>(X, d_idx, B, H, p, seed, Xd);
        mm(false, true, B, 2 * R, H, Xd, W(iWin), Y);
        k_start<<<grid_for((int64_t) B * 2 * R), 256>>>(Y, W(ibin), B, R, p, seed, PH, G0);
        k_gather<<<grid_for((int64_t) BK * H), 256>>>(embd, d_tok, BK, H, Eall);
        mm(false, true, BK, R, H, Eall, W(iWpe), Ep);
        k_bias_drop<<<grid_for((int64_t) BK * R), 256>>>(Ep, W(ibpe), BK, R, p, seed, kSaltE);
        k_build_u<<<grid_for((int64_t) BK * 2 * R), 256>>>(Ep, PH, B, K, R, U);
        mm(false, true, BK, 3 * R, 2 * R, U, W(iWih), GI);
        k_bias_drop<<<grid_for((int64_t) BK * 3 * R), 256>>>(GI, W(ibih), BK, 3 * R, 0.0f, 0, 0);
        for (int k = 0; k < K; ++k) {
            const float* gp = k == 0 ? G0 : Gall + (size_t) (k - 1) * B * R;
            mm(false, true, B, 3 * R, R, gp, W(iWhh), GH);
            k_bias_drop<<<grid_for((int64_t) B * 3 * R), 256>>>(GH, W(ibhh), B, 3 * R, 0.0f, 0, 0);
            const size_t o = (size_t) k * B * R;
            k_gru_fwd<<<grid_for((int64_t) B * R), 256>>>(GI + (size_t) k * B * 3 * R, GH, gp, B, R, Gall + o, Rs + o, Zs + o, Ns + o, GHn + o);
        }
        k_build_oin<<<grid_for((int64_t) BK * 2 * R), 256>>>(Gall, PH, B, K, R, p, seed, Oin);
        mm(false, true, BK, H, 2 * R, Oin, W(iWout), O);
        k_bias_drop<<<grid_for((int64_t) BK * H), 256>>>(O, W(ibout), BK, H, 0.0f, 0, 0);
        mm(false, true, BK, V1, H, O, head, Lg);
        CK(cudaMemset(acc, 0, (1 + 2 * (size_t) K) * 4));
        k_ce<<<BK, 256>>>(Lg, W(ibias), d_tgt, V1, B, 1.0f / std::max(1, counted), acc);
        if (!train) return counted;
        // backward
        mm(false, false, 1, V1, BK, ones, Lg, G(ibias), 1.0f);
        k_unk_grad<<<grid_for(H), 256>>>(Lg, O, BK, V1, H, G(iUnk));
        mm(false, false, BK, H, V1, Lg, head, dO);
        mm(true, false, H, 2 * R, BK, dO, Oin, G(iWout), 1.0f);
        mm(false, false, 1, H, BK, ones, dO, G(ibout), 1.0f);
        mm(false, false, BK, 2 * R, H, dO, W(iWout), dOin);
        k_split_oin<<<grid_for((int64_t) BK * R + (int64_t) B * R), 256>>>(dOin, B, K, R, p, seed, dG, dPH);
        CK(cudaMemset(dg, 0, (size_t) B * R * 4));
        for (int k = K - 1; k >= 0; --k) {
            const size_t o = (size_t) k * B * R;
            const float* gp = k == 0 ? G0 : Gall + (size_t) (k - 1) * B * R;
            k_add<<<grid_for((int64_t) B * R), 256>>>(dg, dG + o, (int64_t) B * R);
            k_gru_bwd<<<grid_for((int64_t) B * R), 256>>>(dg, Rs + o, Zs + o, Ns + o, GHn + o, gp, B, R, dGI + (size_t) k * B * 3 * R, dGH, dgp);
            mm(true, false, 3 * R, R, B, dGH, gp, G(iWhh), 1.0f);
            mm(false, false, 1, 3 * R, B, ones, dGH, G(ibhh), 1.0f);
            mm(false, false, B, R, 3 * R, dGH, W(iWhh), dgp, 1.0f);
            std::swap(dg, dgp);
        }
        mm(true, false, 3 * R, 2 * R, BK, dGI, U, G(iWih), 1.0f);
        mm(false, false, 1, 3 * R, BK, ones, dGI, G(ibih), 1.0f);
        mm(false, false, BK, 2 * R, 3 * R, dGI, W(iWih), dU);
        k_split_u<<<grid_for((int64_t) BK * R + (int64_t) B * R), 256>>>(dU, B, K, R, p, seed, dE, dPH);
        mm(true, false, R, H, BK, dE, Eall, G(iWpe), 1.0f);
        mm(false, false, 1, R, BK, ones, dE, G(ibpe), 1.0f);
        k_dstart<<<grid_for((int64_t) B * 2 * R), 256>>>(dPH, dg, G0, B, R, p, seed, D);
        mm(true, false, 2 * R, H, B, D, Xd, G(iWin), 1.0f);
        mm(false, false, 1, 2 * R, B, ones, D, G(ibin), 1.0f);
        return counted;
    };

    // ---- training: AdamW, the gradient norm clipped at 1, one cycle of the rate (cosine up over 5%, then down)
    const int64_t steps_per_epoch = (N + B - 1) / B, total_steps = steps_per_epoch * a.epochs;
    int64_t step = 0;
    std::vector<int> perm((size_t) N);
    std::iota(perm.begin(), perm.end(), 0);
    float* d_norm = acc + 1 + 2 * K;
    for (int ep = 0; ep < a.epochs; ++ep) {
        std::shuffle(perm.begin(), perm.end(), rng);
        double tl = 0.0;
        int nb = 0;
        for (int64_t at = 0; at < N; at += B) {
            std::vector<int> idx(perm.begin() + at, perm.begin() + std::min<int64_t>(N, at + B));
            for (const Param& p : P) CK(cudaMemset(p.g, 0, (size_t) p.n * 4));
            const int counted = batch(Xtr, tr, idx, true, (uint32_t) (step * 2654435761u + 17));
            float h_acc = 0.0f;
            CK(cudaMemcpy(&h_acc, acc, 4, cudaMemcpyDeviceToHost));
            tl += h_acc / std::max(1, counted);
            ++nb;
            CK(cudaMemset(d_norm, 0, 4));
            for (const Param& p : P) k_sumsq<<<grid_for(p.n), 256>>>(p.g, p.n, d_norm);
            float sq = 0.0f;
            CK(cudaMemcpy(&sq, d_norm, 4, cudaMemcpyDeviceToHost));
            const float norm = std::sqrt(sq), gscale = norm > 1.0f ? 1.0f / norm : 1.0f;
            const double t = (double) step / (double) std::max<int64_t>(1, total_steps - 1), warm = 0.05;
            const double lo = a.lr / 25.0, end = lo / 1e4;
            const double lr = t < warm ? lo + (a.lr - lo) * 0.5 * (1.0 - std::cos(kPi * t / warm))
                                       : end + (a.lr - end) * 0.5 * (1.0 + std::cos(kPi * (t - warm) / (1.0 - warm)));
            ++step;
            const float bc1 = 1.0f - std::pow(0.9f, (float) step), bc2 = 1.0f - std::pow(0.999f, (float) step);
            for (const Param& p : P) k_adamw<<<grid_for(p.n), 256>>>(p.w, p.g, p.m, p.v, p.n, (float) lr, a.wd, gscale, bc1, bc2);
        }
        // validation, teacher-forced
        double vl = 0.0;
        std::vector<double> right((size_t) K, 0.0), cnt((size_t) K, 0.0);
        for (int64_t at = 0; at < NV; at += B) {
            std::vector<int> idx((size_t) (std::min<int64_t>(NV, at + B) - at));
            std::iota(idx.begin(), idx.end(), (int) at);
            const int counted = batch(Xva, va, idx, false, 0);
            std::vector<float> h(1 + 2 * (size_t) K);
            CK(cudaMemcpy(h.data(), acc, h.size() * 4, cudaMemcpyDeviceToHost));
            vl += h[0];
            for (int k = 0; k < K; ++k) {
                right[(size_t) k] += h[1 + 2 * (size_t) k];
                cnt[(size_t) k] += h[2 + 2 * (size_t) k];
            }
            (void) counted;
        }
        double ctot = 0.0;
        for (double c : cnt) ctot += c;
        std::printf("epoch %d: train loss %.3f, val loss %.3f, val top-1 by step", ep + 1, tl / std::max(1, nb), vl / std::max(1.0, ctot));
        for (int k = 0; k < K; ++k) std::printf(" %.2f", right[(size_t) k] / std::max(1.0, cnt[(size_t) k]));
        std::printf("  [%.0f s]\n", secs());
    }

    // ---- the held-out answers: greedy drafts after every position, then the drafting loop
    float* EP = dalloc<float>((size_t) V1 * R);   // projected embedding rows (+ bias): the file's emb
    if (a.eval.empty()) {
        mm(false, true, V1, R, H, embd, W(iWpe), EP);
        k_bias_drop<<<grid_for((int64_t) V1 * R), 256>>>(EP, W(ibpe), V1, R, 0.0f, 0, 0);
    } else {
        CK(cudaMemcpy(EP, earrays[2].data(), earrays[2].size() * 4, cudaMemcpyHostToDevice));
    }
    {
        struct Pos { int item, q; };
        std::vector<Pos> pos;
        std::vector<uint64_t> offs;
        std::vector<int> prev;
        for (int ii : test_items) {
            const Item& it = items[(size_t) ii];
            for (int q = it.start + 1; q + 1 < (int) it.ids.size(); ++q) {
                if (!it.ok[(size_t) q]) continue;
                const auto r = it.rows.find(q - 1);
                if (r == it.rows.end()) continue;
                pos.push_back({ii, q});
                offs.push_back(r->second);
                prev.push_back(vid(it.ids[(size_t) q]));
            }
        }
        const int64_t NT = (int64_t) pos.size();
        __nv_bfloat16* Xt = load_rows(offs);
        std::vector<int> dtok((size_t) NT * K);
        std::vector<float> dprob((size_t) NT * K);
        int* d_cur = dalloc<int>((size_t) B);
        float* d_p = dalloc<float>((size_t) B);
        float* Eb = dalloc<float>((size_t) B * H);
        for (int64_t at = 0; at < NT; at += B) {
            const int bn = (int) std::min<int64_t>(B, NT - at);
            std::vector<int> idx((size_t) B), cur((size_t) B);
            for (int b = 0; b < B; ++b) {
                idx[(size_t) b] = (int) (at + std::min(b, bn - 1));
                cur[(size_t) b] = prev[(size_t) idx[(size_t) b]];
            }
            CK(cudaMemcpy(d_idx, idx.data(), (size_t) B * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_cur, cur.data(), (size_t) B * 4, cudaMemcpyHostToDevice));
            k_rows_in<<<grid_for((int64_t) B * H), 256>>>(Xt, d_idx, B, H, 0.0f, 0, Xd);
            mm(false, true, B, 2 * R, H, Xd, W(iWin), Y);
            k_start<<<grid_for((int64_t) B * 2 * R), 256>>>(Y, W(ibin), B, R, 0.0f, 0, PH, G0);
            float* g = G0;
            for (int k = 0; k < K; ++k) {
                k_gather<<<grid_for((int64_t) B * R), 256>>>(EP, d_cur, B, R, Ep);
                k_build_u<<<grid_for((int64_t) B * 2 * R), 256>>>(Ep, PH, B, 1, R, U);
                mm(false, true, B, 3 * R, 2 * R, U, W(iWih), GI);
                k_bias_drop<<<grid_for((int64_t) B * 3 * R), 256>>>(GI, W(ibih), B, 3 * R, 0.0f, 0, 0);
                mm(false, true, B, 3 * R, R, g, W(iWhh), GH);
                k_bias_drop<<<grid_for((int64_t) B * 3 * R), 256>>>(GH, W(ibhh), B, 3 * R, 0.0f, 0, 0);
                float* gn = Gall + (size_t) (k & 1) * B * R;
                k_gru_fwd<<<grid_for((int64_t) B * R), 256>>>(GI, GH, g, B, R, gn, nullptr, nullptr, nullptr, nullptr);
                g = gn;
                k_build_oin<<<grid_for((int64_t) B * 2 * R), 256>>>(g, PH, B, 1, R, 0.0f, 0, Oin);
                mm(false, true, B, H, 2 * R, Oin, W(iWout), O);
                k_bias_drop<<<grid_for((int64_t) B * H), 256>>>(O, W(ibout), B, H, 0.0f, 0, 0);
                mm(false, true, B, V1, H, O, head, Lg);
                k_argmax<<<B, 256>>>(Lg, W(ibias), V1, d_cur, d_p);
                std::vector<int> ht((size_t) B);
                std::vector<float> hp((size_t) B);
                CK(cudaMemcpy(ht.data(), d_cur, (size_t) B * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hp.data(), d_p, (size_t) B * 4, cudaMemcpyDeviceToHost));
                for (int b = 0; b < bn; ++b) {
                    dtok[(size_t) (at + b) * K + k] = ht[(size_t) b];
                    dprob[(size_t) (at + b) * K + k] = hp[(size_t) b];
                }
            }
        }
        std::unordered_map<int64_t, int64_t> at_of;   // (item, q) -> test position
        for (int64_t i = 0; i < NT; ++i) at_of[(int64_t) pos[(size_t) i].item * 1000000 + pos[(size_t) i].q] = i;
        if (!a.drafts_out.empty()) {   // a line a position: its answer, q, then each step's token (-1: none) and chance
            std::FILE* df = std::fopen(a.drafts_out.c_str(), "w");
            if (!df) die("cannot write " + a.drafts_out);
            for (int64_t i = 0; i < NT; ++i) {
                std::fprintf(df, "%d %d", pos[(size_t) i].item, pos[(size_t) i].q);
                for (int k = 0; k < K; ++k) {
                    const int d = dtok[(size_t) i * K + k];
                    std::fprintf(df, " %d:%.4f", d >= 0 && d < V ? vocab[(size_t) d] : -1, dprob[(size_t) i * K + k]);
                }
                std::fputc('\n', df);
            }
            std::fclose(df);
        }
        for (float tau : {0.0f, 0.2f, 0.3f, 0.4f, 0.5f}) {
            int64_t steps_n = 0, kept = 0, drafted = 0;
            for (int ii : test_items) {
                const Item& it = items[(size_t) ii];
                int q = it.start + 1;
                while (q + 1 < (int) it.ids.size()) {
                    if (!it.ok[(size_t) q]) {   // another kind's text: its own drafter's steps
                        ++q;
                        continue;
                    }
                    const auto f = at_of.find((int64_t) ii * 1000000 + q);
                    if (f == at_of.end()) break;
                    const int64_t i = f->second;
                    int L = 0;
                    while (L < K && dprob[(size_t) i * K + L] >= tau && dtok[(size_t) i * K + L] < V) ++L;
                    int k = 0;
                    while (k < L && q + 1 + k < (int) it.ids.size() && vocab[(size_t) dtok[(size_t) i * K + k]] == it.ids[(size_t) q + 1 + k]) ++k;
                    ++steps_n;
                    kept += k;
                    drafted += L;
                    q += k + 1;
                }
            }
            std::printf("held out, tau %.1f: kept per step %.3f, drafted per step %.2f (%lld steps)\n", tau,
                        (double) kept / std::max<int64_t>(1, steps_n), (double) drafted / std::max<int64_t>(1, steps_n), (long long) steps_n);
        }
    }

    // ---- the file
    if (a.eval.empty()) {
        std::FILE* f = std::fopen(a.out.c_str(), "wb");
        if (!f) die("cannot write " + a.out);
        basalt::spec::GruHeader hd{};
        std::memcpy(hd.magic, basalt::spec::kGruMagic, 4);
        hd.version = basalt::spec::kGruVersion;
        hd.n_embd = (uint32_t) H;
        hd.rank = (uint32_t) R;
        hd.vocab = (uint32_t) V;
        hd.steps = (uint32_t) K;
        std::fwrite(&hd, sizeof hd, 1, f);
        std::fwrite(vocab.data(), 4, vocab.size(), f);
        const auto put = [&](const float* d, size_t n) {
            std::vector<float> h(n);
            CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
            std::fwrite(h.data(), 4, n, f);
        };
        const basalt::spec::GruSizes z(hd);
        put(W(iWin), z.w_in);
        put(W(ibin), z.b_in);
        put(EP, z.emb);
        put(W(iWih), z.w_ih);
        put(W(ibih), z.b_ih);
        put(W(iWhh), z.w_hh);
        put(W(ibhh), z.b_hh);
        put(W(iWout), z.w_out);
        put(W(ibout), z.b_out);
        {
            std::vector<float> h(z.head_bf16);
            CK(cudaMemcpy(h.data(), head, h.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<__nv_bfloat16> b16(h.size());
            for (size_t i = 0; i < h.size(); ++i) b16[i] = __float2bfloat16(h[i]);
            std::fwrite(b16.data(), 2, b16.size(), f);
        }
        put(W(ibias), z.bias);
        std::fclose(f);
        std::printf("wrote %s [%.0f s]\n", a.out.c_str(), secs());
    }
    return 0;
}
