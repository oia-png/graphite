// include/basalt/core/kv_tiers/kvtc_codec.hpp - the KVTC codec of the K/V tiers' archive (--kv-archive-codec FILE): a
// block's keys (RoPE undone) and values of every layer and head, projected on the calibrated PCA bases and quantized
// per component, one record of fixed size per block. Decoding a block for one layer rebuilds that layer's NVFP4 pages
// (kernels/kvtc.hpp).
//
// The calibration file (KVTCQW40, version 1): the magic, seven u32 (version, layers, KV heads, head width, cells a
// block, rotated dims, reserved), the RoPE base (f64); then for K and for V: dims and kept (u32), the mean [dims], the
// basis [kept][dims], the bits [kept] (u8), lo and step [kept] (f32). The codec's identity is the FNV-1a 64 of the
// file's bytes: the parts a codec writes carry it (part_store.hpp).
#pragma once

#include "basalt/kernels/kvtc.hpp"
#include "basalt/kernels/kvtc_attn.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::kv_tiers::kvtc {

class Codec {
public:
    Codec() = default;
    ~Codec();
    Codec(const Codec&) = delete;
    Codec& operator=(const Codec&) = delete;

    /// Reads the calibration file and allocates the device buffers (before the sessions are used: no allocation later).
    /// layers <= 0: as many as the file has.
    bool load(const std::string& path, int layers, std::string& err);
    bool ready() const { return ready_; }
    int layers() const { return layers_; }
    int64_t record_bytes() const { return rec_; }
    /// The calibration file's FNV-1a 64.
    uint64_t id() const { return id_; }
    /// The largest number of blocks one call takes.
    static constexpr int64_t kBatch = 256;

    /// out [n][record_bytes] (host) <- blocks[i] read from phys [n][layers] of the K and V pools of every layer.
    bool compress(const basalt::kernels::KvtcPools& kp, const basalt::kernels::KvtcPools& vp, const int32_t* blocks,
                  const int32_t* phys, int64_t n, const float* cos_tab, const float* sin_tab, uint8_t* out, void* stream,
                  std::string& err);
    /// The records of the last compress() of at most kBatch blocks, on the card ([n][record_bytes]), until the next call
    /// on the same stream.
    const uint8_t* device_records() const { return d_rec_; }
    /// Layer `layer`'s pages phys[i] (K and V) <- the records in[i] of blocks[i] (host).
    bool decompress(const basalt::kernels::KvtcPools& kp, const basalt::kernels::KvtcPools& vp, int layer,
                    const int32_t* blocks, const int32_t* phys, int64_t n, const float* cos_tab, const float* sin_tab,
                    const uint8_t* in, void* stream, std::string& err);

    /// The same from records already on the card (in [n][record_bytes], device); blocks and phys on the host.
    bool decompress_device(const basalt::kernels::KvtcPools& kp, const basalt::kernels::KvtcPools& vp, int layer,
                           const int32_t* blocks, const int32_t* phys, int64_t n, const float* cos_tab,
                           const float* sin_tab, const uint8_t* in, void* stream, std::string& err);

    /// The tables decode attention reads records in place with (kernels/kvtc_attn.hpp): each component's bit offset and
    /// the value basis and mean through each head's Hadamard, made on the card once (while the layers are built).
    bool prepare_reading(std::string& err);
    const basalt::kernels::KvtcTables& tables() const { return tables_; }

    /// The code's error on what compress() saw (measure(true) before): squared errors and energies of K and V, each
    /// value against its exact page's (a diagnostic: every compressed batch is decoded again on the card).
    void measure(bool on) { measure_ = on; }
    struct Error {
        double k_err = 0, k_ref = 0, v_err = 0, v_ref = 0;
        int64_t blocks = 0;
    };
    const Error& error() const { return error_; }

private:
    struct Table {
        int dims = 0, kept = 0, payload = 0;
        float* mean = nullptr;      // device
        uint16_t* basis = nullptr;  // device, half [kept][dims]
        uint8_t* bits = nullptr;    // device
        float* lo = nullptr;
        float* step = nullptr;
        std::vector<uint8_t> h_bits;   // host copies
        std::vector<float> h_lo, h_step;
        uint2* grp = nullptr;          // device, prepare_reading() (kernels/kvtc_attn.hpp)
        float2* ls = nullptr;
        basalt::kernels::KvtcQuant quant() const;
    };
    void release();
    bool decode(const basalt::kernels::KvtcPools& kp, const basalt::kernels::KvtcPools& vp, int layer, const int32_t* blocks,
                const int32_t* phys, int64_t n, const float* cos_tab, const float* sin_tab, const uint8_t* in,
                bool on_device, void* stream, std::string& err);
    bool measure_batch(const basalt::kernels::KvtcPools& kp, const basalt::kernels::KvtcPools& vp, int64_t m,
                       const float* cos_tab, const float* sin_tab, void* stream);
    Table t_[2];
    int layers_ = 0;
    int64_t rec_ = 0;
    uint64_t id_ = 0;
    bool ready_ = false;
    bool measure_ = false;
    Error error_;
    float* X_ = nullptr;     // [4 * kBatch][dims]
    float* Yk_ = nullptr;    // [4 * kBatch][kept K]
    float* Yv_ = nullptr;
    float* Xl_ = nullptr;    // [4 * kBatch][512]
    float* Xr_ = nullptr;    // measure(): [4 * kBatch][dims]
    uint8_t* d_rec_ = nullptr;
    uint8_t* h_rec_ = nullptr;   // page-locked [kBatch][rec]
    int32_t* d_blocks_ = nullptr;
    int32_t* d_phys_ = nullptr;  // [kBatch][layers]
    std::vector<float> h_x_, h_r_;
    uint16_t* basis_vh_ = nullptr;   // prepare_reading()
    float* mean_vh_ = nullptr;
    basalt::kernels::KvtcTables tables_;
};

}  // namespace basalt::core::kv_tiers::kvtc
