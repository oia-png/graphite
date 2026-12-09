// src/models/qwen4exp/decode/kvtc_codec.cpp - see include/basalt/models/qwen4exp/decode/kvtc_codec.hpp.
#include "basalt/models/qwen4exp/decode/kvtc_codec.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::core::kvtc {
namespace {

constexpr int kCells = 4, kHeads = 2, kHeadDim = 256;

template <class T>
bool read_vec(std::FILE* f, std::vector<T>& v, size_t n) {
    v.resize(n);
    return n == 0 || std::fread(v.data(), sizeof(T), n, f) == n;
}

bool upload(void** dst, const void* src, size_t bytes) {
    return cudaMalloc(dst, bytes) == cudaSuccess && cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

}  // namespace

basalt::kernels::KvtcQuant Codec::Table::quant() const {
    basalt::kernels::KvtcQuant q;
    q.bits = bits;
    q.lo = lo;
    q.step = step;
    q.kept = kept;
    q.payload_bits = payload;
    return q;
}

Codec::~Codec() { release(); }

void Codec::release() {
    for (Table& t : t_) {
        cudaFree(t.mean);
        cudaFree(t.basis);
        cudaFree(t.bits);
        cudaFree(t.lo);
        cudaFree(t.step);
        t = Table{};
    }
    cudaFree(X_);
    cudaFree(Yk_);
    cudaFree(Yv_);
    cudaFree(Xl_);
    cudaFree(d_rec_);
    cudaFree(d_blocks_);
    cudaFree(d_phys_);
    if (h_rec_) cudaFreeHost(h_rec_);
    X_ = Yk_ = Yv_ = Xl_ = nullptr;
    d_rec_ = h_rec_ = nullptr;
    d_blocks_ = d_phys_ = nullptr;
    ready_ = false;
}

bool Codec::load(const std::string& path, int layers, std::string& err) {
    release();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "KVTC: cannot open " + path;
        return false;
    }
    char magic[8];
    uint32_t head[7];
    double base = 0;
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "KVTCQW40", 8) == 0 &&
              std::fread(head, 4, 7, f) == 7 && std::fread(&base, 8, 1, f) == 1 && head[0] == 1 &&
              (layers <= 0 || (int) head[1] == layers) && head[1] > 0 && head[1] <= 16 && head[2] == kHeads &&
              head[3] == kHeadDim && head[4] == kCells;
    if (!ok) {
        std::fclose(f);
        err = "KVTC: " + path + " is not a calibration for " + std::to_string(layers) + " layers of 2 x 256";
        return false;
    }
    layers_ = (int) head[1];
    layers = layers_;
    int payload = 0;
    for (Table& t : t_) {
        uint32_t dk[2];
        std::vector<float> mean, basis, lo, step;
        std::vector<uint8_t> bits;
        ok = std::fread(dk, 4, 2, f) == 2 && (int) dk[0] == layers * kHeads * kHeadDim && dk[1] > 0 &&
             read_vec(f, mean, dk[0]) && read_vec(f, basis, (size_t) dk[0] * dk[1]) && read_vec(f, bits, dk[1]) &&
             read_vec(f, lo, dk[1]) && read_vec(f, step, dk[1]);
        if (!ok) break;
        t.dims = (int) dk[0];
        t.kept = (int) dk[1];
        for (uint8_t b : bits) t.payload += b;
        payload += t.payload;
        std::vector<uint16_t> half(basis.size());
        for (size_t i = 0; i < basis.size(); ++i) half[i] = basalt::kernels::f16_from_f32(basis[i]);
        ok = upload((void**) &t.mean, mean.data(), mean.size() * 4) &&
             upload((void**) &t.basis, half.data(), half.size() * 2) &&
             upload((void**) &t.bits, bits.data(), bits.size()) && upload((void**) &t.lo, lo.data(), lo.size() * 4) &&
             upload((void**) &t.step, step.data(), step.size() * 4);
        if (!ok) break;
    }
    std::fclose(f);
    if (!ok) {
        (void) cudaGetLastError();
        release();
        err = "KVTC: " + path + " is short or the card has no room for it";
        return false;
    }
    rec_ = ((int64_t) payload * kCells + 7) / 8;
    const int64_t rows = kBatch * kCells, dims = t_[0].dims;
    ok = cudaMalloc((void**) &X_, (size_t) (rows * dims) * 4) == cudaSuccess &&
         cudaMalloc((void**) &Yk_, (size_t) (rows * t_[0].kept) * 4) == cudaSuccess &&
         cudaMalloc((void**) &Yv_, (size_t) (rows * t_[1].kept) * 4) == cudaSuccess &&
         cudaMalloc((void**) &Xl_, (size_t) (rows * kHeads * kHeadDim) * 4) == cudaSuccess &&
         cudaMalloc((void**) &d_rec_, (size_t) (kBatch * rec_)) == cudaSuccess &&
         cudaMalloc((void**) &d_blocks_, (size_t) kBatch * 4) == cudaSuccess &&
         cudaMalloc((void**) &d_phys_, (size_t) (kBatch * layers) * 4) == cudaSuccess &&
         cudaHostAlloc((void**) &h_rec_, (size_t) (kBatch * rec_), cudaHostAllocDefault) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        release();
        err = "KVTC: no room for the codec's buffers";
        return false;
    }
    ready_ = true;
    return true;
}

bool Codec::compress(const basalt::kernels::KvtcPools& kp, const basalt::kernels::KvtcPools& vp, const int32_t* blocks,
                     const int32_t* phys, int64_t n, const float* cos_tab, const float* sin_tab, uint8_t* out,
                     void* stream, std::string& err) {
    namespace k = basalt::kernels;
    const cudaStream_t cs = (cudaStream_t) stream;
    for (int64_t at = 0; at < n; at += kBatch) {
        const int64_t m = std::min(kBatch, n - at), rows = m * kCells;
        if (cudaMemcpyAsync(d_blocks_, blocks + at, (size_t) m * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(d_phys_, phys + at * layers_, (size_t) (m * layers_) * 4, cudaMemcpyHostToDevice, cs) !=
                cudaSuccess)
            break;
        static const bool dbg = std::getenv("BASALT_KVTC_DEBUG") != nullptr;
        const auto step = [&](const char* what) {
            if (!dbg) return true;
            const cudaError_t e = cudaStreamSynchronize(cs);
            if (e == cudaSuccess) return true;
            err = std::string("KVTC: ") + what + " failed: " + cudaGetErrorString(e) + " (blocks " +
                  std::to_string(blocks[at]) + ".." + std::to_string(blocks[at + m - 1]) + ")";
            return false;
        };
        if (!step("staging")) return false;
        for (int t = 0; t < 2; ++t) {
            k::kvtc_gather(t == 0 ? kp : vp, d_blocks_, d_phys_, m, t == 0, cos_tab, sin_tab, t_[t].mean, X_, cs);
            if (!step(t == 0 ? "gather K" : "gather V")) return false;
            k::kvtc_gemm_nt(X_, t_[t].basis, t == 0 ? Yk_ : Yv_, rows, t_[t].kept, t_[t].dims, cs);
            if (!step("projection")) return false;
        }
        k::kvtc_pack(Yk_, Yv_, t_[0].quant(), t_[1].quant(), m, rec_, d_rec_, cs);
        if (!step("pack")) return false;
        if (cudaMemcpyAsync(h_rec_, d_rec_, (size_t) (m * rec_), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess)
            break;
        std::memcpy(out + at * rec_, h_rec_, (size_t) (m * rec_));
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = std::string("KVTC: compressing failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool Codec::decompress(const basalt::kernels::KvtcPools& kp, const basalt::kernels::KvtcPools& vp, int layer,
                       const int32_t* blocks, const int32_t* phys, int64_t n, const float* cos_tab, const float* sin_tab,
                       const uint8_t* in, void* stream, std::string& err) {
    namespace k = basalt::kernels;
    const cudaStream_t cs = (cudaStream_t) stream;
    const int64_t cols = kHeads * kHeadDim, col0 = (int64_t) layer * cols;
    for (int64_t at = 0; at < n; at += kBatch) {
        const int64_t m = std::min(kBatch, n - at), rows = m * kCells;
        std::memcpy(h_rec_, in + at * rec_, (size_t) (m * rec_));
        if (cudaMemcpyAsync(d_rec_, h_rec_, (size_t) (m * rec_), cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(d_blocks_, blocks + at, (size_t) m * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(d_phys_, phys + at, (size_t) m * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess)
            break;
        k::kvtc_unpack(d_rec_, t_[0].quant(), t_[1].quant(), m, rec_, Yk_, Yv_, cs);
        for (int t = 0; t < 2; ++t) {
            k::kvtc_gemm_nn(t == 0 ? Yk_ : Yv_, t_[t].basis, t_[t].dims, col0, t_[t].mean, Xl_, rows, cols, t_[t].kept,
                            cs);
            k::kvtc_scatter(t == 0 ? kp : vp, layer, d_blocks_, d_phys_, m, t == 0, cos_tab, sin_tab, Xl_, cs);
        }
        if (cudaStreamSynchronize(cs) != cudaSuccess) break;
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = std::string("KVTC: decompressing failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace basalt::core::kvtc
