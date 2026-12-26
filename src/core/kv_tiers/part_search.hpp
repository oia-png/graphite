// src/core/kv_tiers/part_search.hpp - a memory zone's search of the parts' block keys on the card, private to the tiers:
// the keys go up a piece at a time, are scored against the probe rows, and only each row's best come back.
#pragma once
#include "basalt/core/kv_tiers/part_pool.hpp"
#include "basalt/core/kv_tiers/tiers.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core::kv_tiers {

class PartSearch {
public:
    static constexpr int64_t kPiece = 32768;   ///< blocks a scoring pass takes
    static constexpr int64_t kRows = Tiers::kZoneRows;
    static constexpr int64_t kKeep = 512;      ///< blocks a row picks (as its own selection does)

    /// How the keys are turned before they are scored: by RoPE at one position.
    struct Turn {
        const float* cos_tab = nullptr;
        const float* sin_tab = nullptr;
        int n_rot = 0;
        int64_t pos = 0;
    };
    using Picks = std::vector<std::pair<float, int32_t>>;   ///< (score, candidate)

    PartSearch() = default;
    ~PartSearch();
    PartSearch(const PartSearch&) = delete;
    PartSearch& operator=(const PartSearch&) = delete;

    /// The buffers and the stream of the uploads: while the layers are built (an allocation later may wait for the whole
    /// device).
    bool reserve(int64_t key_dim, std::string& err);

    /// The candidates of `pool` scored by `score` in layer `layer` for `rows` probe rows, on `stream`. picks[r]: what row
    /// r holds at the end (kernels/best_rows.hpp), its best kKeep among them. False with `err` on a failure.
    bool run(const PartPool& pool, int64_t layer, int64_t rows, const Turn& turn, const ScoreKeys& score,
             cudaStream_t stream, std::vector<Picks>& picks, std::string& err);

    /// Device room for the FP16 keys of kPiece blocks, free between two searches.
    uint16_t* scratch() const { return d_half_; }

private:
    int64_t dim_ = 0;
    uint16_t* h_keys_ = nullptr;   // page-locked, two pieces: one fills while the other goes up
    uint16_t* d_half_ = nullptr;
    __half* d_keys_ = nullptr;
    float* d_scores_ = nullptr;
    void *d_best_ = nullptr, *h_best_ = nullptr;
    cudaStream_t up_ = nullptr;
    cudaEvent_t sent_[2] = {};     // a piece has left page-locked memory
    cudaEvent_t turned_ = nullptr; // d_half_ is read: the next piece may land in it while this one is scored
};

}  // namespace basalt::core::kv_tiers
