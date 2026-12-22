// include/basalt/core/expert_fingerprint.hpp - row fingerprints of the routed experts (--expert-fingerprints): a byte
// per weight row, the row's largest block scale as a half-step log2 (128 = 1.0, 0 = an all-zero or unread row), for
// every expert of every layer. Built once beside the pack (PACK.rowmag) by one pass over the experts section and loaded
// at later starts; the expert planes' policy reads them (docs/design/expert-planes.md). Any model whose experts are in
// a format fingerprint_blob reads gets them through its expert tier, with no code of its own.
//
// PACK.rowmag: FingerprintHeader, then u32 rows[layers] (0 for a layer without experts or in an unread format), then
// for each layer in order its experts' rows, u8 [n_expert][rows].
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::kernels::cpu {
struct NativeFmt;
}

namespace basalt::core {

/// --expert-fingerprints, for the whole process (as the RAM reserve is).
void set_expert_fingerprints(bool on);
bool expert_fingerprints();

/// Weight rows of an expert of format `f` (its gate rows when it has them, then up, then down), or 0 when this does not
/// read the format's scales (MXFP4 and NVFP4 are read).
int fingerprint_rows(const kernels::cpu::NativeFmt& f);
/// One blob's row fingerprints into out[fingerprint_rows(f)]; false for a format it does not read.
bool fingerprint_blob(const kernels::cpu::NativeFmt& f, const uint8_t* blob, uint8_t* out);

struct FingerprintHeader {
    char magic[8];          ///< "ROWMAG01"
    uint32_t version;       ///< 1
    uint32_t layers;
    uint32_t n_expert;
    uint32_t reserved;
    uint64_t pack_bytes;    ///< the pack file's size when built: another size means another pack, so it is rebuilt
};
static_assert(sizeof(FingerprintHeader) == 32, "the fingerprint header is 32 bytes");

class ExpertFingerprints {
public:
    /// Where a layer's expert `e` lives in the pack and how it is laid out; `fmt` null for a layer without experts.
    struct Source {
        std::function<uint64_t(int layer, int e)> offset;
        std::function<uint64_t(int layer, int e)> bytes;
        std::function<const kernels::cpu::NativeFmt*(int layer, int e)> fmt;
    };
    /// PATH loaded when it matches the pack (its size, layers and experts), else built from the pack with unbuffered
    /// sequential reads and written to PATH, then loaded. False (with a reason) when neither works.
    bool open(const std::string& pack, const std::string& path, int layers, int n_expert, const Source& src, std::string& err);
    bool is_open() const { return !rows_.empty(); }
    /// Expert `e` of `layer`: rows(layer) bytes, or null for a layer without fingerprints.
    const uint8_t* rows(int layer, int e) const;
    int rows(int layer) const { return layer < 0 || (size_t) layer >= rows_.size() ? 0 : (int) rows_[(size_t) layer]; }
    uint64_t bytes() const { return data_.size(); }
    /// The share of rows (over every expert) at least `steps` half-steps below their expert's loudest row.
    double quiet_share(int steps) const;
    bool built() const { return built_; }
    double build_seconds() const { return build_s_; }

private:
    bool load(const std::string& path, uint64_t pack_bytes, int layers, int n_expert, std::string& err);
    bool build(const std::string& pack, const std::string& path, uint64_t pack_bytes, int layers, int n_expert,
               const Source& src, std::string& err);
    std::vector<uint32_t> rows_;      ///< per layer
    std::vector<uint64_t> at_;        ///< per layer: its experts' first byte in data_
    std::vector<uint8_t> data_;
    int n_expert_ = 0;
    bool built_ = false;
    double build_s_ = 0;
};

}  // namespace basalt::core
