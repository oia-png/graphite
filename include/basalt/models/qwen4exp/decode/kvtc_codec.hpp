// include/basalt/models/qwen4exp/decode/kvtc_codec.hpp - the KVTC codec of the K/V archive (kv_archive.hpp,
// --kv-archive-codec FILE): a block's keys (RoPE undone) and values of every layer and head, projected on the
// calibrated PCA bases and quantized per component (experiments/basalt/kvtc_calibrate.py writes the file), one record
// of fixed size per indexer block. Decoding a block for one layer rebuilds that layer's q4_0 pages.
#pragma once

#include "basalt/models/qwen4exp/kernels/kvtc.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::kvtc {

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
    /// The largest number of blocks one call takes.
    static constexpr int64_t kBatch = 256;

    /// out [n][record_bytes] (host) <- blocks[i] read from phys [n][layers] of the K and V pools of every layer.
    bool compress(const basalt::kernels::KvtcPools& kp, const basalt::kernels::KvtcPools& vp, const int32_t* blocks,
                  const int32_t* phys, int64_t n, const float* cos_tab, const float* sin_tab, uint8_t* out, void* stream,
                  std::string& err);
    /// Layer `layer`'s pages phys[i] (K and V) <- the records in[i] of blocks[i] (host).
    bool decompress(const basalt::kernels::KvtcPools& kp, const basalt::kernels::KvtcPools& vp, int layer,
                    const int32_t* blocks, const int32_t* phys, int64_t n, const float* cos_tab, const float* sin_tab,
                    const uint8_t* in, void* stream, std::string& err);

private:
    struct Table {
        int dims = 0, kept = 0, payload = 0;
        float* mean = nullptr;      // device
        uint16_t* basis = nullptr;  // device, half [kept][dims]
        uint8_t* bits = nullptr;    // device
        float* lo = nullptr;
        float* step = nullptr;
        basalt::kernels::KvtcQuant quant() const;
    };
    void release();
    Table t_[2];
    int layers_ = 0;
    int64_t rec_ = 0;
    bool ready_ = false;
    float* X_ = nullptr;     // [4 * kBatch][dims]
    float* Yk_ = nullptr;    // [4 * kBatch][kept K]
    float* Yv_ = nullptr;
    float* Xl_ = nullptr;    // [4 * kBatch][512]
    uint8_t* d_rec_ = nullptr;
    uint8_t* h_rec_ = nullptr;   // page-locked [kBatch][rec]
    int32_t* d_blocks_ = nullptr;
    int32_t* d_phys_ = nullptr;  // [kBatch][layers]
};

}  // namespace basalt::core::kvtc
