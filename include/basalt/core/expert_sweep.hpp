// include/basalt/core/expert_sweep.hpp - a layer's experts brought to the card a group at a time, for a chunk of a prompt.
//
// A chunk of a prompt's rows chooses most of a layer's experts, so the experts pass the card once a chunk rather than the
// rows waiting for them a window at a time. The chunk's (row, expert) pairs are sorted by expert; the chosen experts that no
// card slot holds go to a staging of two halves, a group of them in each: a group's products run on the card while the next
// group comes into the other half. Two small groups are enough, so the card's room goes to the chunk's rows instead.
//
// Where the bytes come from: an expert only the file holds is read into a page-locked buffer (the tier's FileReads), one in a
// RAM place is copied from it. The down matrix of a place that keeps it by hidden unit goes to a part of the staging of its
// own, and the card puts its rows back (kernels::mxfp4_units_to_rows). A pageable place goes through a buffer the pool's
// workers fill. The drive is the slow part, so it never waits: its buffers take the experts of the groups to come, and once a
// layer has none left, those of the next layer, before that layer's rows are routed.
//
// The sweep only reads the tier: its places, copies and recencies stay as they are.
#pragma once

#include "basalt/kernels/mxfp4_units_rows.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

class ExpertTier;

class ExpertSweep {
public:
    ExpertSweep() = default;
    ~ExpertSweep();
    ExpertSweep(const ExpertSweep&) = delete;
    ExpertSweep& operator=(const ExpertSweep&) = delete;

    /// Whether a tier's experts can be swept: one card's (a second card's homes have no bytes on the host).
    static bool fits(const ExpertTier& tier);
    /// The room a group's expert needs beside its slot for the card to put a down matrix by hidden unit back to rows: 0 where
    /// `tier` keeps none. A sweep without that room has the pool's workers do it.
    static uint64_t turn_bytes(const ExpertTier& tier);
    /// The staging's bytes: two halves of `group` slots of `slot` bytes, a page behind them, since the products read past
    /// the last blob, and `turn` bytes a slot (turn_bytes, or 0).
    static uint64_t staging_bytes(int group, uint64_t slot, uint64_t turn = 0) { return 2 * (uint64_t) group * (slot + turn) + 4096; }
    /// `staging`: staging_bytes(group, slot, turn) of zeros on the current device, the caller's until close(). The tier has settled,
    /// and until close() its places change between two layers at most (ExpertTier::follow_ram, after wait()). `first`: the
    /// first layer with experts, which is read ahead for at once.
    bool open(ExpertTier& tier, uint8_t* staging, int group, uint64_t slot, std::string& err, int first = 0, uint64_t turn = 0);
    bool is_open() const { return tier_ != nullptr; }
    /// Ends the reads and copies out and gives the buffers back.
    void close();

    /// Waits for `ev`, the point of the caller's stream where the next layer's bounds are on the host (and so every earlier
    /// product is done), while the reads ahead go on. False when the card failed.
    bool wait(cudaEvent_t ev, std::string& err);
    /// `layer`'s experts with pairs, by the bounds [n_expert + 1] of its sorted pairs: addr[e] is the device address its
    /// products read expert e from (a card slot, or its place in the staging), null when no pair chose it.
    void plan(int layer, const int32_t* bounds, const uint8_t** addr);
    /// Brings the planned experts in. `products(e0, e1)` launches on `st` the products of the experts [e0, e1), which are in
    /// place by then; the calls cover every expert once, in order. `next`: the layer to read ahead for, -1 for none. False
    /// when an expert could not be read or copied; the sweep can only be closed then.
    bool run(cudaStream_t st, int next, const std::function<void(int e0, int e1)>& products, std::string& err);

    /// What the sweep did since open(): experts and bytes from the file and from the RAM places, and the time its caller's
    /// thread waited for them.
    struct Totals {
        int64_t file_experts = 0, ram_experts = 0, unused = 0;   ///< unused: read ahead, and no row chose them
        int64_t turned = 0;                                      ///< of the RAM's: put back to rows on the card
        uint64_t file_bytes = 0, ram_bytes = 0;
        double wait_ms = 0;
    };
    const Totals& totals() const { return totals_; }

private:
    static constexpr int kFileBuffers = 16;
    /// The workers fill kRamBatch buffers at a time; the others are on their way to the card meanwhile, so its copy engine
    /// does not wait for them. Large experts have fewer: kBufferBytes for all the buffers, where that is a batch at least.
    static constexpr int kRamBatch = 16, kRamBuffers = 32;
    static constexpr uint64_t kBufferBytes = 384ull << 20;
    static constexpr int kAhead = -1, kUnused = -2;   ///< Buffer::load besides an index
    struct Load {
        int32_t expert = 0, group = 0;
        uint8_t* to = nullptr;
        bool read = false;       ///< its read is out or done (from the file)
    };
    struct Group {
        int32_t lo = 0, hi = 0;  ///< its experts
        int32_t left = 0;        ///< its loads whose copies are not queued yet
    };
    struct Buffer {
        enum State : uint8_t { idle, filling, full, leaving };   ///< leaving: its copy to the card is queued
        uint8_t* p = nullptr;
        State state = idle;
        int32_t layer = -1, expert = -1, load = kUnused;
        uint64_t ticket = 0;
        cudaEvent_t out = nullptr;
        std::atomic<bool> filled{false};
    };

    bool from_file(int layer, int e) const;
    void drop(Buffer& b);
    /// The copies of `load`, whose bytes are at `from`, queued on its half's stream; `units`: the tiles of its down matrix that
    /// are by hidden unit there.
    void send(Load& load, const uint8_t* from, uint32_t units = 0);
    /// A turn of the file's buffers and of the RAM places' (`launched`: the groups launched); whether anything moved.
    bool serve_file(size_t launched, bool& moved, std::string& err);
    void serve_ram(size_t launched, bool& moved);
    static void fill_job(void* ctx, int job, int workers, const std::atomic<bool>& stop);
    bool open_for(size_t launched, const Load& l) const { return (size_t) l.group <= launched + 1; }

    ExpertTier* tier_ = nullptr;
    uint8_t* staging_ = nullptr;
    int group_ = 0;
    uint64_t slot_ = 0, turn_ = 0;
    std::vector<kernels::UnitsTurn> turns_[2];   ///< a half's down matrices the card puts back once its copies are queued
    uint8_t* pinned_ = nullptr;
    int ram_n_ = kRamBuffers;                ///< the buffers of ram_ in use
    std::unique_ptr<Buffer[]> file_, ram_;
    cudaStream_t copy_[2] = {};              ///< a half's copies
    cudaEvent_t in_[2] = {}, done_[2] = {};  ///< a half's group is in place; its products are done
    bool made_ = false, bad_copy_ = false;
    int layer_ = -1, next_ = -1, ahead_ = 0;
    std::vector<Load> loads_;
    std::vector<Group> groups_;
    std::vector<int32_t> of_file_, of_ram_;  ///< the loads of either kind, in the groups' order
    size_t file_at_ = 0, ram_at_ = 0;
    std::vector<Buffer*> jobs_;              ///< the RAM buffers the workers fill now
    Totals totals_;
};

}  // namespace basalt::core
