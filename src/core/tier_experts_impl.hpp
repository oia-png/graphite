// src/core/tier_experts_impl.hpp - what core::TierExperts holds (basalt/core/tier_experts.hpp), shared by its parts.
#pragma once

#include "basalt/core/near_misses.hpp"
#include "basalt/core/peer_direct.hpp"
#include "basalt/core/route_ahead.hpp"
#include "basalt/core/route_tap.hpp"
#include "basalt/core/tier_experts.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>

namespace basalt::core {

struct TierExperts::Impl {
    ExpertTier* tier = nullptr;
    std::string area, name;              // the log's area; the model, in errors
    int n_layers = 0, n_expert = 0, k = 0, width = 0, learn_layers = 0;
    int rows_cap = 0, pairs = 0;         // a window's rows and (row, slot) pairs at most: the model's batch rows
    bool off = false;
    // placement, written between windows: the device tables and their pinned staging; the host's view of each expert
    unsigned long long* d_tab = nullptr;   // [layer][n_expert] card addresses, then [layer][n_expert] the drafter's ring table
    unsigned long long* h_tab = nullptr;   // (0 for an expert the second card holds: the only ones its doorbell takes)
    std::vector<uint8_t> on_card;        // [layer * n_expert + e]
    std::vector<uint8_t> on_peer;        // [layer * n_expert + e] held by the layer's second card
    std::vector<const uint8_t*> blob;    // [layer * n_expert + e] the host blob of an expert off the card
    bool tables = false;
    // --exp place-time=1: how many of the decode windows rebuilt the tables (place), and the time that took, the look whether
    // they had to and the copies that landed before it
    struct PlaceTime {
        bool on = false;
        int64_t windows = 0, walks = 0;
        double walk_ms = 0, most_ms = 0, look_ms = 0, land_ms = 0;
    } place_time;
    // the tier's own tables as the last rebuild read them. The places an expert has change in them, except the card slots'
    // addresses, which change only where slots are lent or taken back, and the code that does that rebuilds (prompt_begin)
    std::vector<int32_t> seen_res, seen_ram;
    std::vector<std::vector<int32_t>> seen_peer;
    uint64_t seen_arenas = 0;
    bool seen_failed = false;
    std::unique_ptr<PeerDirect> pd;      // the second cards' pairs card to card (null: through the host)
    bool direct_on = false;              // the window being built runs card to card
    // the windows' choices: device [layer][pairs] and pinned host; the rows of the window whose log is pending
    cudaEvent_t log_done = nullptr;
    int32_t* d_log = nullptr;
    int32_t* h_log = nullptr;
    int log_rows = 0;
    NearMisses near;                     // the experts a decode window's routers almost chose
    std::vector<ExpertTier::Recency> before;// [pairs] the uses of a layer's distinct choices before their lookup
    std::vector<uint8_t> row_kept;       // [rows_cap] the pending window's rows its sessions kept (0 until they settle)
    // --diag-route-tap DIR: DIR/NAME-ids.bin, the kept rows' choices (header "MIDS", u32 layers, k, n_expert; then per
    // kept row u8 window rows and i16 ids [layers][k]), for the copy cache's hit ceiling (docs/design/expert-executor.md)
    std::FILE* trace = nullptr;
    std::vector<int16_t> trace_row;
    // ... and the route tap (RouteTap): every MoE layer's router input of a window's rows ([layer][rows_cap][n_in] on
    // the card, read back with the choices' log), with the routers, for the lookahead's predictions
    // (docs/design/expert-lookahead.md)
    RouteTap* rtap = nullptr;
    int tap_in = 0;
    float* tap_x_dev = nullptr;
    float* tap_x_h = nullptr;
    std::vector<int32_t> tap_tokens;
    std::vector<cudaEvent_t> done_ev;    // [layer] behind the layer's merge
    // mapped: the bell, the experts' inputs [rows_cap][width], the choices [pairs], the host's rows [pairs][width]
    kernels::MoeBell* bell = nullptr;
    kernels::MoeBell* bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float* x_m = nullptr;
    float* x_dev = nullptr;
    int32_t* ids_m = nullptr;
    int32_t* ids_dev = nullptr;
    float* out_m = nullptr;
    float* out_dev = nullptr;
    size_t act_stride = 0;
    uint8_t* acts = nullptr;             // [rows_cap][act_stride]
    std::vector<uint8_t> quant;          // [rows_cap] a row with a pair off the card
    std::vector<int32_t> uniq;           // [pairs] a layer's distinct choices
    std::vector<kernels::cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;
    std::vector<kernels::NativeExpertLayout> layout;   // [layer] the card's experts' kernels, which a second card runs too (same bits)
    std::vector<int32_t> kind;              // [pairs] a visit's pairs the second card computes (2)
    // The doorbell's thread and learn() (the window before's lookups, on the serving thread while this window runs) share
    // the tier and the RAM places: `tier_mu` around every tier call of either; a layer's lock around a visit of the layer
    // (the pool reads its places) and around that layer's lookup (whose file reads take places when the visits do not
    // read the file experts themselves)
    std::mutex tier_mu;
    std::unique_ptr<std::mutex[]> layer_mu;
    // the layer locks and the redirect of lost places, for lookups that read file experts into places a window in flight
    // may read; off with visit reads (only the visits take places, on this thread) and with --exp race-lock=0 (the A/B
    // that shows the race)
    bool race_lock = true;
    std::vector<uint8_t> in_ram;            // [layer * n_expert + e] off the card in a RAM place of the tier
    // Where the tier keeps down matrices by hidden unit (ExpertTier::by_units): the RAM place `blob` is in, whose layout a
    // visit reads as it starts. A visit's wait for its reads is when the pool turns the places computed from rows.
    bool by_units = false;
    std::vector<int32_t> home;              // [layer * n_expert + e]
    int64_t n_unit_jobs = 0, n_turns = 0;
    std::vector<uint8_t> registered;        // [layer * n_expert + e] ... and that place is registered with the card
    std::vector<int32_t> ram_before;        // [n_expert] a layer's RAM places before learn's lookup
    std::vector<int32_t> learn_uniq;        // [pairs] learn's distinct choices of a layer (uniq is the doorbell's)
    // The window's copies over the bus (--exp expert-bus=1): of a layer's experts the pool would compute from RAM places,
    // the share the measured split gives goes over the bus, into a card slot the tier gives way (claim_now: the copy
    // stays for the next windows) or into a slot of the bus's own, through a pinned staging slot when the place is not
    // registered; the card computes them (bus_pass) from the plan in mapped memory once the copies' ticket landed, and
    // the merge leaves their pairs.
    bool bus_on = false;
    std::vector<int32_t> cnt;               // [pairs] a layer's distinct RAM experts' pairs (then their bus group)
    std::vector<int32_t> fill;              // [kernels::kBusSlots] the next entry of each bus group
    std::vector<int> order;                 // [pairs]
    uint64_t bus_slot = 0;                  // bytes a slot
    uint8_t* bus_slots = nullptr;           // device [kernels::kBusSlots][bus_slot]
    uint8_t* staging = nullptr;             // pinned [kernels::kBusSlots][bus_slot]
    void* bus_dev = nullptr;                // device: the wires' words and arrays
    uint8_t* bus_host = nullptr;            // mapped: the plan and its arrays
    kernels::MoeBusPlan* bus_plan = nullptr;
    unsigned long long* bus_ptr = nullptr;
    int32_t *bus_start = nullptr, *bus_dst = nullptr, *bus_tok = nullptr;
    uint8_t* bus_pair = nullptr;
    uint8_t* bus_pair_dev = nullptr;
    uint32_t* bus_flags = nullptr;          // pinned [kFlagRing]: the tickets the copies' stream writes behind them
    uint32_t bus_flag_i = 0;
    kernels::MoeBusWires wires;
    cudaStream_t bus_stream = nullptr;
    cudaEvent_t bus_ev = nullptr;
    float bus_share[policy::kBusRegimes] = {policy::kBusShareInit, policy::kBusShareInit};
    uint32_t bus_obs[policy::kBusRegimes] = {};
    uint32_t bus_probe = 0;
    float bus_fixed = -1.0f;                // --exp bus-share=PERCENT: the split stands there, so runs repeat; < 0: measured
    int64_t n_bus = 0, n_bus_pairs = 0, n_bus_layers = 0, n_observed = 0, n_busy = 0, n_claimed = 0, n_own = 0, n_staged = 0;
    uint64_t bus_bytes = 0;
    static constexpr int kFlagRing = 64;
    // a visit's file experts (ExpertTier::visit_reads): the distinct ones (want), the host bytes their reads go to, which
    // round computed them, their current job; the visit's distinct experts (in_use)
    std::vector<int32_t> want, in_use;
    // reads ahead (--exp read-ahead=N with visit reads): at each visit, up to N predicted file experts of each of the next
    // ahead_layers layers queue behind the visits' reads (ExpertTier::read_ahead)
    int ahead_per = 0, ahead_layers = 2;
    std::vector<int32_t> ahead_ids;
    int64_t n_ahead = 0;
    // ... chosen by the learned routers beside the pack (RouteAhead, PACK.route-ahead) where there are any: those whose
    // chance is at least ahead_chance (--exp ahead-chance=PERCENT), of windows of up to kAheadRows rows; else by their use
    static constexpr int kAheadRows = 16;
    RouteAhead routes;
    float ahead_chance = 0.5f;
    std::vector<uint8_t> ahead_have;        // [n_expert] the experts of the layer looked at that need no read
    int64_t n_looks = 0;
    double look_ms = 0;
    // --exp read-landed=1: the pool computes a visit's file experts as they land, not once all of them have
    bool on_landing = false;
    std::vector<int> round_w;               // [pairs] a round's experts as indices of want
    std::vector<uint8_t> round_in;          // [pairs] ... whose bytes are in their places
    int64_t n_read_batches = 0;
    std::vector<const uint8_t*> want_host;
    std::vector<uint8_t> want_done;
    std::vector<int> want_job;
    std::vector<int32_t> want_place;
    // what the doorbell met, for the log at the end: the pairs (on the card, the pool's, of those from the file), the
    // pool's layer batches by window rows (1 to 4, more) and by whether the layer's RAM places are registered with the
    // card (all batches, and the batches with no expert from the file apart), and the visits' file reads (experts,
    // visits with any, ms waited for them, rounds beyond the first)
    struct PoolStat {
        int64_t visits = 0, jobs = 0, pairs = 0, file_jobs = 0;
        double bytes = 0, ms = 0;
        double wake = 0, busy = 0, tail = 0;   // the pool's workers, summed over them (worker_totals)
    };
    PoolStat by_rows[5], by_reg[2], by_ram[2];
    PoolStat by_file[3];   // one-row visits by the file experts they computed: none, one, two or more
    int64_t n_pairs = 0, n_card = 0, n_cpu_pairs = 0, n_file_pairs = 0;
    int64_t n_read = 0, n_read_visits = 0, n_rounds = 0;
    double read_wait_ms = 0, read_span_ms = 0;   // waited for the reads; from their start until they landed
    double read_lock_ms = 0, read_issue_ms = 0;  // from a visit's start until it had the tier's lock, until its reads were out
    std::chrono::steady_clock::time_point read_t0{};
    std::vector<uint64_t> blob_bytes;       // [layer]
    // --exp nan-check=1: each visit's input rows and the pool's rows are checked for a value that is not finite; the
    // first of each is logged with where it came from, and an expert whose rows went bad is compared with the pack
    bool nan_check = false;
    bool nan_in_seen = false, nan_out_seen = false;
    std::string pack_path;
    std::vector<uint64_t> blob_off;         // [layer * n_expert + e] the blob's offset in the pack
    std::thread server;
    std::atomic<bool> stop{false}, napping{false};
    std::atomic<uint32_t> wakes{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;
    mutable std::mutex err_mu;
    std::string error;
    bool lost_read = false;              // ... a file expert the drive could not deliver, and nothing worse: one window's loss
    mutable bool told = false;           // ... which a session has heard of (failed)

    ~Impl();
    // the doorbell's thread (tier_experts_host.cpp)
    void serve();
    void wake();
    void run(int layer, int rows, bool peer_only, uint32_t ticket);
    int compute_read(int layer, int n, int nw, const kernels::cpu::NativeFmt& f, bool bus);
    void look_ahead(int layer, int rows, int nv);
    void note_places(int layer, int nw);
    void drop_evicted();
    void check_rows(int layer, int rows, uint32_t ticket);
    void fail(const std::string& why, bool read = false);
    void reopen();
    void report() const;
    // the experts over the bus (tier_experts_bus.cpp)
    bool open_bus(std::string& err);
    int choose(int rows, int nu);
    void copy_bus(int layer, int ng, int nv, uint32_t ticket);
    // the tables and what the windows chose (tier_experts.cpp)
    size_t tab_n() const { return (size_t) n_layers * n_expert; }
    bool place(cudaStream_t stream, std::string& err);
    bool ready(cudaStream_t stream, std::string& err, bool window = false);
    bool await_merge(int layer, std::string& err);
    void remember();
    bool unchanged() const;
    bool learn(std::string& err);
    // what a model's spec sets up (make)
    bool biases(const TierExpertsSpec& s, std::vector<float>& bias);
    void open_ahead(const TierExpertsSpec& s);
    bool open_near(const TierExpertsSpec& s, std::string& err);
    void open_tap(const TierExpertsSpec& s);
};

}  // namespace basalt::core
