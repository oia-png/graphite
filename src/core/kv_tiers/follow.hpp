// src/core/kv_tiers/follow.hpp - the magnifier's choice under way beside a decode window (Tiers::before_window), private to
// the tiers.
//
// ask(), at the boundary between two windows, queues the scoring of the answer's newest rows on a stream of its own and
// waits for nothing; the worker waits for each layer's scores, chooses (follow_choice.hpp) and has the chosen records read
// into page-locked memory (record_reads.hpp) while the next window runs; the tiers land the result at a later boundary, or
// drop it. In between nobody changes what it reads: the rings, the heat in use, the archive's bounds and its files.
//
// Nothing queued here waits for the host, so a window that does cannot be locked out by it. Every buffer is allocated while
// the layers are built: an allocation later may wait for the whole device.
#pragma once
#include "basalt/core/kv_tiers/follow_choice.hpp"
#include "basalt/core/kv_tiers/record_reads.hpp"
#include "basalt/core/kv_tiers/tiers.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core::kv_tiers {

class Follow {
public:
    /// What a choice reads of a layer.
    struct Source {
        int id = -1;   ///< the tier layer
        const BlockRing* ring = nullptr;
        Magnifier* heat = nullptr;   ///< the plan beside its heat is written
        const __half* keys = nullptr;
        int key_dim = 0;
        std::string path;           ///< its records: block b's at (b - first_block) * rec
        uint64_t rec = 0;
        int64_t first_block = 0;
    };
    /// A layer's result: record i of `choice.in` at records + i * rec, unless lost[i].
    struct Result {
        Choice choice;
        uint8_t* records = nullptr;
        uint64_t rec = 0;
        std::vector<uint8_t> lost;    ///< its record could not be read
        int32_t* slots = nullptr;     ///< page-locked, room for `choice.in`'s slots and for the changed table entries
        int32_t* pairs = nullptr;     ///< [2 * most()][2]
    };
    /// How long the last choice took, in ms after its ask: the last layer's scores there, everything ready; and the
    /// worker's own time for the choosing.
    struct Spent {
        double scored = 0, ready = 0, choosing = 0;
    };

    Follow(const FollowSpec& spec, FollowScore score, int64_t page, int64_t most);
    ~Follow();
    Follow(const Follow&) = delete;
    Follow& operator=(const Follow&) = delete;

    /// The most blocks a layer's choice brings back.
    int64_t most() const { return most_; }
    /// A layer joins: its rows' ring, its page-locked buffers (`record_bytes` for its records). The first one starts the
    /// threads.
    bool add_layer(int id, int64_t blocks, uint64_t record_bytes, std::string& err);
    /// Forgets a layer; the last one ends the threads and frees what the layers share.
    void remove_layer(int id);
    AnswerRows rows(int id) const;
    /// Device room for the changed entries of a table, [2 * most()][2].
    int32_t* device_pairs() const { return d_pairs_; }

    /// A choice is under way: asked and neither landed nor dropped.
    bool busy() const { return state_ != State::kIdle; }
    /// Asks for a choice from the rows of positions [at - rows, at) among the blocks [zone, archived), `keep` of which the
    /// magnifier holds. `settle` orders the stream behind the work that writes the block keys.
    bool ask(const std::vector<Source>& layers, int64_t at, int64_t rows, int64_t zone, int64_t archived, int64_t keep,
             const std::function<bool(void*, std::string&)>& settle, std::string& err);
    /// Waits until the choice is ready to land. `late_ms`: how long that took. False when it failed; it is dropped then.
    bool wait(double& late_ms, std::string& err);
    Result& result(size_t i) { return *results_[i]; }
    int64_t asked_at() const { return at_; }
    int64_t asked_rows() const { return rows_; }
    const Spent& spent() const { return spent_; }
    /// After the landing.
    void done();
    /// The choice under way is forgotten without a trace; returns when nothing of it runs.
    void drop();
    /// Closes the record files, before one of them is renamed, removed or written anew. No choice may be under way.
    void forget_files();
    /// Everything ends, as at the last layer's removal.
    void close();

private:
    enum class State { kIdle, kAsked, kReady };
    struct Layer {
        int id = -1;
        int64_t blocks = 0;
        float* q = nullptr;       // device: the rows' ring [kKept][row_dim]
        int32_t* pos = nullptr;   // and their positions
        int32_t *h_ids = nullptr, *h_best = nullptr, *h_width = nullptr, *h_n_kv = nullptr;   // page-locked, a row each
        uint64_t record_bytes = 0;
        cudaEvent_t scored = nullptr;
        int fd = -1;
        Source src;
        int64_t best_cells = 0;
        Result result;
    };
    Layer* at(int id) const;
    bool start(std::string& err);
    void free_layer(Layer& L);
    void work();
    bool choose_all(std::string& err);
    void mark_lost();
    uint64_t moved() const { return layers_done_.load(std::memory_order_relaxed) + reads_.landed(); }

    const FollowSpec spec_;
    const FollowScore score_;
    const int64_t page_, most_;
    const double slow_ms_;   // --exp kv_follow_slow=MS (tests): the worker sleeps up to that long before each layer
    int device_ = 0;
    std::vector<std::unique_ptr<Layer>> layers_;
    cudaStream_t stream_ = nullptr;
    float* d_q_ = nullptr;           // the asking rows [kRows][row_dim]
    int32_t* d_pairs_ = nullptr;
    Chooser chooser_;
    RecordReads reads_;

    // the choice under way: written by the serving thread while idle and by the worker while asked
    std::vector<Layer*> asked_;
    std::vector<Result*> results_;
    int64_t at_ = 0, rows_ = 0, zone_ = 0, archived_ = 0, keep_ = 0;
    std::chrono::steady_clock::time_point t_ask_;
    Spent spent_;
    std::string error_;
    bool threw_ = false;   // the error is the host's own: the choice is left out, nothing else is wrong
    std::vector<RecordReads::Piece> pieces_;
    uint32_t dice_ = 1;

    std::mutex mu_;
    std::condition_variable wake_, ready_;
    std::atomic<State> state_{State::kIdle};   // only the serving thread leaves idle and comes back to it
    bool quit_ = false;
    std::atomic<bool> stop_{false};            // the worker leaves the choice it is at
    std::atomic<uint64_t> layers_done_{0};
    std::thread worker_;
};

}  // namespace basalt::core::kv_tiers
