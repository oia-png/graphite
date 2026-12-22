// src/core/kv_tiers/kvtc_codec.cpp - see include/basalt/core/kv_tiers/kvtc_codec.hpp.
#include "basalt/core/kv_tiers/kvtc_codec.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::core::kv_tiers::kvtc {
namespace {

constexpr int kCells = 4, kHeads = 2, kHeadDim = 256;

// a cursor over the file's bytes
struct Reader {
    const std::vector<uint8_t>& b;
    size_t at = 0;
    template <class T>
    bool get(T* out, size_t n) {
        const size_t bytes = n * sizeof(T);
        if (b.size() - at < bytes) return false;
        if (bytes) std::memcpy(out, b.data() + at, bytes);
        at += bytes;
        return true;
    }
    template <class T>
    bool vec(std::vector<T>& v, size_t n) {
        v.resize(n);
        return get(v.data(), n);
    }
};

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    out.clear();
    uint8_t buf[1 << 16];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) out.insert(out.end(), buf, buf + n);
    const bool ok = std::ferror(f) == 0;
    std::fclose(f);
    return ok;
}

uint64_t fnv1a64(const std::vector<uint8_t>& b) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint8_t c : b) {
        h ^= c;
        h *= 0x100000001b3ull;
    }
    return h;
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
    q.grp = grp;
    q.ls = ls;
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
        cudaFree(t.grp);
        cudaFree(t.ls);
        t = Table{};
    }
    cudaFree(X_);
    cudaFree(Yk_);
    cudaFree(Yv_);
    cudaFree(Xl_);
    cudaFree(Xr_);
    cudaFree(d_rec_);
    cudaFree(d_blocks_);
    cudaFree(d_phys_);
    cudaFree(basis_vh_);
    cudaFree(mean_vh_);
    basis_vh_ = nullptr;
    mean_vh_ = nullptr;
    tables_ = basalt::kernels::KvtcTables{};
    if (h_rec_) cudaFreeHost(h_rec_);
    X_ = Yk_ = Yv_ = Xl_ = Xr_ = nullptr;
    d_rec_ = h_rec_ = nullptr;
    d_blocks_ = d_phys_ = nullptr;
    ready_ = false;
}

bool Codec::load(const std::string& path, int layers, std::string& err) {
    release();
    std::vector<uint8_t> file;
    if (!read_file(path, file)) {
        err = "KVTC: cannot read " + path;
        return false;
    }
    id_ = fnv1a64(file);
    Reader in{file};
    char magic[8];
    uint32_t head[7];
    double base = 0;
    bool ok = in.get(magic, 8) && std::memcmp(magic, "KVTCQW40", 8) == 0 && in.get(head, 7) && in.get(&base, 1) &&
              head[0] == 1 && (layers <= 0 || (int) head[1] == layers) && head[1] > 0 && head[1] <= 16 &&
              head[2] == kHeads && head[3] == kHeadDim && head[4] == kCells;
    if (!ok) {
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
        ok = in.get(dk, 2) && (int) dk[0] == layers * kHeads * kHeadDim && dk[1] > 0 && in.vec(mean, dk[0]) &&
             in.vec(basis, (size_t) dk[0] * dk[1]) && in.vec(bits, dk[1]) && in.vec(lo, dk[1]) && in.vec(step, dk[1]);
        if (!ok) break;
        t.dims = (int) dk[0];
        t.kept = (int) dk[1];
        for (uint8_t b : bits) t.payload += b;
        t.h_bits = bits;
        t.h_lo = lo;
        t.h_step = step;
        payload += t.payload;
        std::vector<uint16_t> half(basis.size());
        for (size_t i = 0; i < basis.size(); ++i) half[i] = basalt::kernels::f16_from_f32(basis[i]);
        ok = upload((void**) &t.mean, mean.data(), mean.size() * 4) &&
             upload((void**) &t.basis, half.data(), half.size() * 2) &&
             upload((void**) &t.bits, bits.data(), bits.size()) && upload((void**) &t.lo, lo.data(), lo.size() * 4) &&
             upload((void**) &t.step, step.data(), step.size() * 4);
        if (!ok) break;
    }
    if (!ok) {
        (void) cudaGetLastError();
        release();
        err = "KVTC: " + path + " is short or the card has no room for it";
        return false;
    }
    // the reader's form of both tables (kvtc_unpack and the decode attention read it: one rounding of the levels)
    for (int i = 0; i < 2 && ok; ++i) {
        Table& t = t_[i];
        std::vector<uint2> grp;
        std::vector<float2> ls;
        basalt::kernels::kvtc_reading_groups(t.h_bits.data(), t.h_lo.data(), t.h_step.data(), t.kept,
                                             i == 0 ? 0u : (uint32_t) t_[0].payload, grp, ls);
        ok = upload((void**) &t.grp, grp.data(), grp.size() * sizeof(uint2)) &&
             upload((void**) &t.ls, ls.data(), ls.size() * sizeof(float2));
    }
    if (!ok) {
        (void) cudaGetLastError();
        release();
        err = "KVTC: the card has no room for " + path;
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
    if (ok && measure_) ok = cudaMalloc((void**) &Xr_, (size_t) (rows * dims) * 4) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        release();
        err = "KVTC: no room for the codec's buffers";
        return false;
    }
    ready_ = true;
    return true;
}

bool Codec::prepare_reading(std::string& err) {
    if (!ready_) {
        err = "KVTC: no calibration loaded";
        return false;
    }
    if (tables_.basis_vh != nullptr) return true;
    namespace k = basalt::kernels;
    k::KvtcTables& T = tables_;
    T.dims = t_[0].dims;
    T.payload_bits = t_[0].payload + t_[1].payload;
    bool ok = true;
    for (int i = 0; i < 2; ++i) {   // the reader's form, made by load()
        T.kept[i] = t_[i].kept;
        T.kept_pad[i] = (t_[i].kept + 31) / 32 * 32;
        T.grp[i] = t_[i].grp;
        T.ls[i] = t_[i].ls;
    }
    const int64_t dv = t_[1].dims, kv = t_[1].kept;
    ok = ok && cudaMalloc((void**) &basis_vh_, (size_t) (kv * dv) * 2) == cudaSuccess &&
         cudaMalloc((void**) &mean_vh_, (size_t) dv * 4) == cudaSuccess;
    if (ok) {
        k::kvtc_hadamard_rows(t_[1].basis, basis_vh_, kv, dv, nullptr);
        k::kvtc_hadamard_rows_f32(t_[1].mean, mean_vh_, 1, dv, nullptr);
        ok = cudaDeviceSynchronize() == cudaSuccess;
    }
    if (!ok) {
        (void) cudaGetLastError();
        err = "KVTC: no room on the card for the tables that read records in place";
        return false;
    }
    T.basis_k = t_[0].basis;
    T.mean_k = t_[0].mean;
    T.basis_vh = basis_vh_;
    T.mean_vh = mean_vh_;
    return true;
}

// The batch just packed (d_rec_) decoded again over every layer and compared with its pages read again: the squared
// error and the energy of each value, K and V.
bool Codec::measure_batch(const basalt::kernels::KvtcPools& kp, const basalt::kernels::KvtcPools& vp, int64_t m,
                          const float* cos_tab, const float* sin_tab, void* stream) {
    namespace k = basalt::kernels;
    const cudaStream_t cs = (cudaStream_t) stream;
    const int64_t rows = m * kCells, dims = t_[0].dims;
    k::kvtc_unpack(d_rec_, t_[0].quant(), t_[1].quant(), m, rec_, Yk_, Yv_, cs);
    for (int t = 0; t < 2; ++t) {
        k::kvtc_gather(t == 0 ? kp : vp, d_blocks_, d_phys_, m, t == 0, cos_tab, sin_tab, nullptr, X_, cs);
        k::kvtc_gemm_nn(t == 0 ? Yk_ : Yv_, t_[t].basis, dims, 0, t_[t].mean, Xr_, rows, dims, t_[t].kept, cs);
        h_x_.resize((size_t) (rows * dims));
        h_r_.resize(h_x_.size());
        if (cudaMemcpyAsync(h_x_.data(), X_, h_x_.size() * 4, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaMemcpyAsync(h_r_.data(), Xr_, h_r_.size() * 4, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess)
            return false;
        double e = 0, r = 0;
        for (size_t i = 0; i < h_x_.size(); ++i) {
            const double d = (double) h_r_[i] - (double) h_x_[i];
            e += d * d;
            r += (double) h_x_[i] * (double) h_x_[i];
        }
        (t == 0 ? error_.k_err : error_.v_err) += e;
        (t == 0 ? error_.k_ref : error_.v_ref) += r;
    }
    error_.blocks += m;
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
        for (int t = 0; t < 2; ++t) {
            k::kvtc_gather(t == 0 ? kp : vp, d_blocks_, d_phys_, m, t == 0, cos_tab, sin_tab, t_[t].mean, X_, cs);
            k::kvtc_gemm_nt(X_, t_[t].basis, t == 0 ? Yk_ : Yv_, rows, t_[t].kept, t_[t].dims, cs);
        }
        k::kvtc_pack(Yk_, Yv_, t_[0].quant(), t_[1].quant(), m, rec_, d_rec_, cs);
        if (cudaMemcpyAsync(h_rec_, d_rec_, (size_t) (m * rec_), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess)
            break;
        std::memcpy(out + at * rec_, h_rec_, (size_t) (m * rec_));
        if (measure_ && Xr_ != nullptr && !measure_batch(kp, vp, m, cos_tab, sin_tab, stream)) break;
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
    return decode(kp, vp, layer, blocks, phys, n, cos_tab, sin_tab, in, false, stream, err);
}

bool Codec::decompress_device(const basalt::kernels::KvtcPools& kp, const basalt::kernels::KvtcPools& vp, int layer,
                              const int32_t* blocks, const int32_t* phys, int64_t n, const float* cos_tab,
                              const float* sin_tab, const uint8_t* in, void* stream, std::string& err) {
    return decode(kp, vp, layer, blocks, phys, n, cos_tab, sin_tab, in, true, stream, err);
}

// layer `layer`'s pages phys[i] <- the records of blocks[i], from the host (copied through the page-locked buffer)
// or from the card
bool Codec::decode(const basalt::kernels::KvtcPools& kp, const basalt::kernels::KvtcPools& vp, int layer,
                   const int32_t* blocks, const int32_t* phys, int64_t n, const float* cos_tab, const float* sin_tab,
                   const uint8_t* in, bool on_device, void* stream, std::string& err) {
    namespace k = basalt::kernels;
    const cudaStream_t cs = (cudaStream_t) stream;
    const int64_t cols = kHeads * kHeadDim, col0 = (int64_t) layer * cols;
    for (int64_t at = 0; at < n; at += kBatch) {
        const int64_t m = std::min(kBatch, n - at), rows = m * kCells;
        const uint8_t* recs = d_rec_;
        if (on_device) {
            recs = in + at * rec_;
        } else {
            std::memcpy(h_rec_, in + at * rec_, (size_t) (m * rec_));
            if (cudaMemcpyAsync(d_rec_, h_rec_, (size_t) (m * rec_), cudaMemcpyHostToDevice, cs) != cudaSuccess) break;
        }
        if (cudaMemcpyAsync(d_blocks_, blocks + at, (size_t) m * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(d_phys_, phys + at, (size_t) m * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess)
            break;
        k::kvtc_unpack(recs, t_[0].quant(), t_[1].quant(), m, rec_, Yk_, Yv_, cs);
        for (int t = 0; t < 2; ++t) {
            k::kvtc_gemm_nn(t == 0 ? Yk_ : Yv_, t_[t].basis, t_[t].dims, col0, t_[t].mean, Xl_, rows, cols, t_[t].kept,
                            cs);
            k::kvtc_scatter(t == 0 ? kp : vp, layer, d_blocks_, d_phys_, m, t == 0, cos_tab, sin_tab, Xl_, cs);
        }
        // the host staging is used again by the next batch; records on the card and the lists (copied in stream
        // order) are not, so those batches run back to back
        if (!on_device && cudaStreamSynchronize(cs) != cudaSuccess) break;
    }
    if (on_device) (void) cudaStreamSynchronize(cs);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = std::string("KVTC: decompressing failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace basalt::core::kv_tiers::kvtc
