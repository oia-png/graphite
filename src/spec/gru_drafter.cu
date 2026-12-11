// src/spec/gru_drafter.cu - the GRU drafter's chain on the GPU (include/basalt/spec/gru_drafter.hpp).
//
// Per chain: ph = W_in[:R] h + b, g = tanh(W_in[R:] h + b), and the parts of the input gates and of the output that
// read ph (c = W_ih[:, R:] ph + b_ih, d = W_out[:, R:] ph + b_out), once. Per step: the cell (each warp one state value:
// its three input-gate dots over the entry's projected embedding and its three state-gate dots over g), the output
// o = W_out[:, :R] g + d, the head's rows over o (+ bias), then one block picks the top entry and its probability and
// stops the chain on the device when it is under the floor or UNK. Weights float32 except the head (bf16).
#include "basalt/spec/gru_drafter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace basalt::spec {
namespace {

constexpr int kMaxSteps = 64;

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float dot_f32(const float* __restrict__ w, const float* __restrict__ x, int n, int lane) {
    float s = 0.0f;
    if ((n & 127) == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(w);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = lane; i < n / 4; i += 32) {
            const float4 a = w4[i], b = x4[i];
            s = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, s))));
        }
    } else {
        for (int i = lane; i < n; i += 32) s = fmaf(w[i], x[i], s);
    }
    return warp_sum(s);
}

// out[r] = act(W[r][0..cols) . x + b[r]), a warp a row; W rows ld floats apart
__global__ void k_rows(const float* __restrict__ W, int ld, const float* __restrict__ x, int cols, const float* __restrict__ b,
                       float* __restrict__ out, int rows, bool tanh_act, const int32_t* __restrict__ stop) {
    if (stop && *stop) return;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float v = dot_f32(W + (size_t) r * ld, x, cols, lane) + b[r];
    if (lane == 0) out[r] = tanh_act ? tanhf(v) : v;
}
// the cell: warp j computes state value j from the entry state[0]'s projected embedding row and the state g_in
__global__ void k_cell(const float* __restrict__ w_ih, const float* __restrict__ w_hh, const float* __restrict__ b_hh,
                       const float* __restrict__ c, const float* __restrict__ emb, const int32_t* __restrict__ state,
                       const float* __restrict__ g_in, float* __restrict__ g_out, int R) {
    if (state[1]) return;
    const int j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (j >= R) return;
    const float* e = emb + (size_t) state[0] * R;
    const size_t ld = 2 * (size_t) R;
    const float ir = dot_f32(w_ih + (size_t) j * ld, e, R, lane) + c[j];
    const float iz = dot_f32(w_ih + (size_t) (R + j) * ld, e, R, lane) + c[R + j];
    const float in = dot_f32(w_ih + (size_t) (2 * R + j) * ld, e, R, lane) + c[2 * R + j];
    const float hr = dot_f32(w_hh + (size_t) j * R, g_in, R, lane) + b_hh[j];
    const float hz = dot_f32(w_hh + (size_t) (R + j) * R, g_in, R, lane) + b_hh[R + j];
    const float hn = dot_f32(w_hh + (size_t) (2 * R + j) * R, g_in, R, lane) + b_hh[2 * R + j];
    if (lane == 0) {
        const float r = 1.0f / (1.0f + expf(-(ir + hr))), z = 1.0f / (1.0f + expf(-(iz + hz)));
        const float n = tanhf(in + r * hn);
        g_out[j] = (1.0f - z) * n + z * g_in[j];
    }
}
// logits[v] = head[v] . o + bias[v] (head bf16), a warp a row
__global__ void k_head(const uint16_t* __restrict__ head, const float* __restrict__ o, const float* __restrict__ bias, int H,
                       int rows, float* __restrict__ logits, const int32_t* __restrict__ stop) {
    if (*stop) return;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    const uint16_t* w = head + (size_t) r * H;
    float s = 0.0f;
    if ((H & 255) == 0) {
        const uint4* w8 = reinterpret_cast<const uint4*>(w);
        for (int i = lane; i < H / 8; i += 32) {
            const uint4 q = w8[i];
            const uint32_t u[4] = {q.x, q.y, q.z, q.w};
            const float* x = o + (size_t) i * 8;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                s = fmaf(__uint_as_float(u[k] << 16), x[2 * k], s);
                s = fmaf(__uint_as_float(u[k] & 0xffff0000u), x[2 * k + 1], s);
            }
        }
    } else {
        for (int i = lane; i < H; i += 32) s = fmaf(__uint_as_float((uint32_t) w[i] << 16), o[i], s);
    }
    s = warp_sum(s);
    if (lane == 0) logits[r] = s + bias[r];
}
// one block: the top entry and its probability; stops the chain at the floor or UNK (entry rows - 1)
__global__ void k_pick(const float* __restrict__ logits, int rows, int step, float floor, int32_t* __restrict__ state,
                       float* __restrict__ probs) {
    if (state[1]) return;
    __shared__ float sm[32];
    __shared__ int si[32];
    float mx = -3.0e38f;
    int am = 0;
    for (int c = threadIdx.x; c < rows; c += blockDim.x)
        if (logits[c] > mx) {
            mx = logits[c];
            am = c;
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
    for (int c = threadIdx.x; c < rows; c += blockDim.x) s += expf(logits[c] - mx);
    s = warp_sum(s);
    if (lane == 0) sm[w] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < nw; ++k) tot += sm[k];
        const float p = 1.0f / tot;
        if (p < floor || am == rows - 1) {
            state[1] = 1;
            return;
        }
        state[0] = am;
        state[2] = step + 1;
        state[3 + step] = am;
        probs[step] = p;
    }
}
__global__ void k_init(int32_t* state, int32_t entry) {
    state[0] = entry;
    state[1] = 0;
    state[2] = 0;
}

size_t up256(size_t n) { return (n + 255) & ~(size_t) 255; }

}  // namespace

GruDrafter::~GruDrafter() {
    if (dev_) cudaFree(dev_);
    if (host_) cudaFreeHost(host_);
    if (host_probs_) cudaFreeHost(host_probs_);
}

bool GruDrafter::load(const std::string& path, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    struct Closer {
        std::FILE* f;
        ~Closer() { std::fclose(f); }
    } closer{f};
    if (std::fread(&h_, sizeof h_, 1, f) != 1 || std::memcmp(h_.magic, kGruMagic, 4) != 0 || h_.version != kGruVersion ||
        h_.n_embd == 0 || h_.rank == 0 || h_.vocab == 0 || h_.n_embd % 4 || h_.rank % 4) {
        err = path + ": not a GRU drafter file (version " + std::to_string(kGruVersion) + ")";
        return false;
    }
    vocab_.resize(h_.vocab);
    if (std::fread(vocab_.data(), 4, vocab_.size(), f) != vocab_.size()) {
        err = path + ": truncated";
        return false;
    }
    for (int i = 0; i < (int) vocab_.size(); ++i) {
        index_[vocab_[(size_t) i]] = i;
        max_token_ = std::max(max_token_, vocab_[(size_t) i]);
    }
    const GruSizes z(h_);
    const size_t H = h_.n_embd, R = h_.rank, V1 = (size_t) h_.vocab + 1;
    const uint64_t floats[] = {z.w_in, z.b_in, z.emb, z.w_ih, z.b_ih, z.w_hh, z.b_hh, z.w_out, z.b_out};
    size_t total = 0;
    for (uint64_t n : floats) total += up256(n * 4);
    total += up256(z.head_bf16 * 2) + up256(z.bias * 4);
    const size_t scratch = up256(R * 4) + up256(2 * R * 4) + up256(3 * R * 4) + up256(H * 4) + up256(H * 4) + up256(V1 * 4) +
                           up256((3 + kMaxSteps) * 4) + up256(kMaxSteps * 4);
    std::vector<uint8_t> host(total);
    size_t at = 0;
    std::vector<size_t> offs;
    for (uint64_t n : floats) {
        offs.push_back(at);
        if (std::fread(host.data() + at, 4, n, f) != n) {
            err = path + ": truncated";
            return false;
        }
        at += up256(n * 4);
    }
    const size_t head_at = at;
    if (std::fread(host.data() + at, 2, z.head_bf16, f) != z.head_bf16) {
        err = path + ": truncated";
        return false;
    }
    at += up256(z.head_bf16 * 2);
    const size_t bias_at = at;
    if (std::fread(host.data() + at, 4, z.bias, f) != z.bias) {
        err = path + ": truncated";
        return false;
    }
    if (cudaMalloc(&dev_, total + scratch) != cudaSuccess) {
        (void) cudaGetLastError();
        dev_ = nullptr;
        err = "no device memory for the GRU drafter (" + std::to_string((total + scratch) >> 20) + " MiB)";
        return false;
    }
    if (cudaMemcpy(dev_, host.data(), total, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMallocHost(&host_, (3 + kMaxSteps) * 4) != cudaSuccess || cudaMallocHost(&host_probs_, kMaxSteps * 4) != cudaSuccess) {
        err = std::string("GRU drafter upload: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const auto F = [&](size_t i) { return reinterpret_cast<const float*>(dev_ + offs[i]); };
    w_in_ = F(0), b_in_ = F(1), emb_ = F(2), w_ih_ = F(3), b_ih_ = F(4), w_hh_ = F(5), b_hh_ = F(6), w_out_ = F(7), b_out_ = F(8);
    head_ = reinterpret_cast<const uint16_t*>(dev_ + head_at);
    bias_ = reinterpret_cast<const float*>(dev_ + bias_at);
    uint8_t* s = dev_ + total;
    const auto take = [&](size_t bytes) {
        uint8_t* p = s;
        s += up256(bytes);
        return p;
    };
    ph_ = (float*) take(R * 4);
    g_ = (float*) take(2 * R * 4);
    c_ = (float*) take(3 * R * 4);
    d_ = (float*) take(H * 4);
    o_ = (float*) take(H * 4);
    logits_ = (float*) take(V1 * 4);
    state_ = (int32_t*) take((3 + kMaxSteps) * 4);
    probs_ = (float*) take(kMaxSteps * 4);
    return true;
}

void GruDrafter::draft(const float* h, int32_t anchor, int n, float floor, void* stream) const {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    n = std::clamp(n, 1, kMaxSteps);
    const int H = (int) h_.n_embd, R = (int) h_.rank, V1 = (int) h_.vocab + 1;
    const auto it = index_.find(anchor);
    const int32_t entry = it == index_.end() ? (int32_t) h_.vocab : it->second;
    const auto blocks = [](int rows) { return (unsigned) ((rows + 7) / 8); };
    k_init<<<1, 1, 0, st>>>(state_, entry);
    k_rows<<<blocks(R), 256, 0, st>>>(w_in_, H, h, H, b_in_, ph_, R, false, nullptr);
    k_rows<<<blocks(R), 256, 0, st>>>(w_in_ + (size_t) R * H, H, h, H, b_in_ + R, g_, R, true, nullptr);
    k_rows<<<blocks(3 * R), 256, 0, st>>>(w_ih_ + R, 2 * R, ph_, R, b_ih_, c_, 3 * R, false, nullptr);
    k_rows<<<blocks(H), 256, 0, st>>>(w_out_ + R, 2 * R, ph_, R, b_out_, d_, H, false, nullptr);
    for (int k = 0; k < n; ++k) {
        float* gin = g_ + (size_t) (k & 1) * R;
        float* gout = g_ + (size_t) ((k + 1) & 1) * R;
        k_cell<<<blocks(R), 256, 0, st>>>(w_ih_, w_hh_, b_hh_, c_, emb_, state_, gin, gout, R);
        k_rows<<<blocks(H), 256, 0, st>>>(w_out_, 2 * R, gout, R, d_, o_, H, false, state_ + 1);
        k_head<<<blocks(V1), 256, 0, st>>>(head_, o_, bias_, H, V1, logits_, state_ + 1);
        k_pick<<<1, 1024, 0, st>>>(logits_, V1, k, floor, state_, probs_);
    }
    cudaMemcpyAsync(host_, state_, (3 + (size_t) n) * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(host_probs_, probs_, (size_t) n * 4, cudaMemcpyDeviceToHost, st);
}

int GruDrafter::read(int32_t* ids, float* conf, int max_n) const {
    const int n = std::min(host_[2], max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = vocab_[(size_t) host_[3 + i]];
        conf[i] = host_probs_[i];
    }
    return std::max(n, 0);
}

}  // namespace basalt::spec
