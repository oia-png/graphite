// include/basalt/core/kv_tiers/kvtc_tap.hpp - the KVTC calibration's tap (--exp kvtc_moments=1; docs/design/
// kvtc-native.md): the blocks the archive takes, gathered as the codec's encoder sees them (kernels/kvtc.hpp), summed
// into the moments a fit reads (kvtc_fit.hpp). A sixteenth of the blocks is held out instead: a reservoir of rows on the
// host for the fit's quantizers and its error, never in the sums. A block whose pages are empty (all keys exactly zero:
// nothing wrote them) goes to neither, and is counted.
//
// The sums are taken around a shift (the first batch's mean): sum (x - shift) in fp64 and the upper tiles of
// sum (x - shift)(x - shift)^T in fp32 on the card, added into fp64 on the host every few batches.
#pragma once

#include "basalt/core/kv_tiers/kvtc_fit.hpp"
#include "basalt/kernels/kvtc.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::kv_tiers::kvtc {

class Tap {
public:
    Tap() = default;
    ~Tap();
    Tap(const Tap&) = delete;
    Tap& operator=(const Tap&) = delete;

    /// The device buffers for `layers` layers of 2 heads x 256 (while the layers are built: called again as layers join,
    /// before anything is summed).
    bool reserve(int layers, int n_rot, double rope_base, std::string& err);
    bool ready() const { return ready_; }
    /// The blocks blocks[i] (page phys[i * layers + l] of layer l) into the sums or the held-out rows.
    bool add(const basalt::kernels::KvtcPools& kp, const basalt::kernels::KvtcPools& vp, const int32_t* blocks,
             const int32_t* phys, int64_t n, const float* cos_tab, const float* sin_tab, void* stream, std::string& err);
    int64_t positions() const { return n_; }
    int64_t held_rows() const { return held_count_ * kCells; }
    /// Blocks left out because their pages were empty (every key exactly zero).
    int64_t empty_blocks() const { return empty_; }
    /// The moments so far to `path` (written beside it, then renamed).
    bool write(const std::string& path, void* stream, std::string& err);

    static constexpr int kCells = 4;
    static constexpr int64_t kBatch = 256;        ///< blocks a gather
    static constexpr int64_t kHeldBlocks = 1024;  ///< the reservoir
    static constexpr int kHeldOneIn = 16;         ///< the share of blocks held out
    static constexpr int kFlushBatches = 16;      ///< batches summed in fp32 on the card before the host's fp64

private:
    void release();
    bool flush(void* stream, std::string& err);
    bool gather_host(const basalt::kernels::KvtcPools& pools, bool keys, int64_t m, const float* cos_tab,
                     const float* sin_tab, void* stream, std::vector<float>& out, std::string& err);

    Geometry g_;
    int64_t dims_ = 0, tiles_ = 0;
    bool ready_ = false, shifted_ = false;
    int64_t n_ = 0;                 // positions summed
    int pending_ = 0;               // batches in the card's tiles
    float* d_X_ = nullptr;          // [kBatch * kCells][dims]
    float* d_G_[2] = {};            // [tiles][64 * 64]
    double* d_s1_[2] = {};          // [dims]
    float* d_shift_[2] = {};        // [dims]
    int32_t* d_blocks_ = nullptr;
    int32_t* d_phys_ = nullptr;
    std::vector<float> shift_[2];
    std::vector<double> S2_[2];     // [tiles][64 * 64]
    std::vector<float> tile_;
    std::vector<float> held_[2];    // [kHeldBlocks * kCells][dims]
    int64_t held_count_ = 0, held_seen_ = 0;
    int64_t empty_ = 0, empty_said_ = 0;
    uint64_t rng_ = 0x9e3779b97f4a7c15ull;
};

}  // namespace basalt::core::kv_tiers::kvtc
