// src/models/mistral5/experts.cpp - see experts.hpp.
#include "models/mistral5/experts.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/route_ahead.hpp"
#include "basalt/core/route_tap.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/peer_direct.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {
namespace cpu = kernels::cpu;

namespace {
// The doorbell's thread spins this long after its last visit or window, then naps a step at a time until the next.
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};
}  // namespace

struct TierExperts::Impl {
    core::ExpertTier* tier = nullptr;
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
    // the tier's own tables as the last rebuild read them. The places an expert has change in them, except the card slots'
    // addresses, which change only where slots are lent or taken back, and the code that does that rebuilds (prompt_begin)
    std::vector<int32_t> seen_res, seen_ram;
    std::vector<std::vector<int32_t>> seen_peer;
    bool seen_failed = false;
    std::unique_ptr<PeerDirect> pd;      // the second cards' pairs card to card (null: through the host)
    bool direct_on = false;              // the window being built runs card to card
    // the windows' choices: device [layer][pairs] and pinned host; the rows of the window whose log is pending
    cudaEvent_t log_done = nullptr;
    int32_t* d_log = nullptr;
    int32_t* h_log = nullptr;
    int log_rows = 0;
    // --exp keep-near=TOKENS: the experts a decode window's routers almost chose keep their RAM places longer, one whose logit
    // lacked 1 as if used that many tokens ago (ExpertTier::near_misses). The routers' logits of a window
    // [layer][kNearRows][n_expert], their biases, and the ages the card makes of them at its end [layer][rows][n_expert].
    static constexpr int kNearRows = 8;
    float near_per = 0.0f;
    kernels::RouterArgs near_args;
    float *near_z = nullptr, *near_bias = nullptr;
    uint8_t *near_d = nullptr, *near_h = nullptr;
    int near_log = 0;                       // the logged window's rows with ages, 0: none
    int64_t n_near = 0;                     // the rows whose ages the tier has noted
    std::vector<uint64_t> before;        // [pairs] the recency of a layer's distinct choices before their lookup
    std::vector<uint8_t> row_kept;       // [rows_cap] the pending window's rows its sessions kept (0 until they settle)
    // --diag-route-tap DIR: DIR/mistral5-ids.bin, the kept rows' choices (header "MIDS", u32 layers, k, n_expert; then per
    // kept row u8 window rows and i16 ids [layers][k]), for the copy cache's hit ceiling (docs/design/expert-executor.md)
    std::FILE* trace = nullptr;
    std::vector<int16_t> trace_row;
    // ... and the route tap (core::RouteTap): every MoE layer's router input of a window's rows ([layer][rows_cap][n_in] on
    // the card, read back with the choices' log), with the routers, for the lookahead's predictions
    // (docs/design/expert-lookahead.md)
    core::RouteTap* rtap = nullptr;
    int tap_in = 0;
    float* tap_x_dev = nullptr;
    float* tap_x_h = nullptr;
    std::vector<int32_t> tap_tokens;
    std::vector<cudaEvent_t> done_ev;    // [layer] behind the layer's merge
    // mapped: the bell, the experts' inputs [rows_cap][width], the choices [pairs], the host's rows [pairs][width]
    MoeBell* bell = nullptr;
    MoeBell* bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float* x_m = nullptr;
    float* x_dev = nullptr;
    int32_t* ids_m = nullptr;
    int32_t* ids_dev = nullptr;
    float* out_m = nullptr;
    float* out_dev = nullptr;
    uint8_t* acts = nullptr;             // [rows_cap][kNativeActBytes]
    std::vector<uint8_t> quant;          // [rows_cap] a row with a pair off the card
    std::vector<int32_t> uniq;           // [pairs] a layer's distinct choices
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;
    kernels::NativeExpertLayout layout{};   // the card's experts' kernels, which a second card runs too (same bits)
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
    std::vector<int32_t> fill;              // [kBusSlots] the next entry of each bus group
    std::vector<int> order;                 // [pairs]
    uint64_t bus_slot = 0;                  // bytes a slot
    uint8_t* bus_slots = nullptr;           // device [kBusSlots][bus_slot]
    uint8_t* staging = nullptr;             // pinned [kBusSlots][bus_slot]
    void* bus_dev = nullptr;                // device: the wires' words and arrays
    uint8_t* bus_host = nullptr;            // mapped: the plan and its arrays
    MoeBusPlan* bus_plan = nullptr;
    unsigned long long* bus_ptr = nullptr;
    int32_t *bus_start = nullptr, *bus_dst = nullptr, *bus_tok = nullptr;
    uint8_t* bus_pair = nullptr;
    uint8_t* bus_pair_dev = nullptr;
    uint32_t* bus_flags = nullptr;          // pinned [kFlagRing]: the tickets the copies' stream writes behind them
    uint32_t bus_flag_i = 0;
    MoeBusWires wires;
    cudaStream_t bus_stream = nullptr;
    cudaEvent_t bus_ev = nullptr;
    float bus_share[core::policy::kBusRegimes] = {core::policy::kBusShareInit, core::policy::kBusShareInit};
    uint32_t bus_obs[core::policy::kBusRegimes] = {};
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
    // ... chosen by the learned routers beside the pack (core::RouteAhead, PACK.route-ahead) where there are any: those whose
    // chance is at least ahead_chance (--exp ahead-chance=PERCENT), of windows of up to kAheadRows rows; else by their use
    static constexpr int kAheadRows = 16;
    core::RouteAhead routes;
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
    void check_rows(int layer, int rows, uint32_t ticket) {
        const int n = rows * k;
        const size_t base = (size_t) layer * n_expert;
        if (!nan_in_seen)
            for (int i = 0; i < rows * width; ++i)
                if (!std::isfinite(x_m[i])) {
                    nan_in_seen = true;
                    basalt::log::warn("basalt mistral5", "nan-check: layer %d's expert input row %d is not finite (visit %u): "
                                      "it came in from the layers before", layer, i / width, ticket);
                    break;
                }
        if (nan_out_seen || nan_in_seen) return;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p];
            if (e < 0 || e >= n_expert || on_card[base + e] || on_peer[base + e]) continue;
            const float* o = out_m + (size_t) p * width;
            int bad = -1;
            for (int c = 0; c < width && bad < 0; ++c)
                if (!std::isfinite(o[c])) bad = c;
            if (bad < 0) continue;
            nan_out_seen = true;
            const uint8_t* b = blob[base + e];
            std::string cmp = "not compared";
            std::vector<uint8_t> held((size_t) blob_bytes[(size_t) layer]);
            if (b && by_units) b = tier->read_host(layer, e, held.data()) ? held.data() : nullptr;
            if (b && !pack_path.empty()) {
                std::vector<uint8_t> f((size_t) blob_bytes[(size_t) layer]);
                const int fd = platform::open_fd_utf8(pack_path);
                if (fd >= 0 && platform::pread_all(fd, f.data(), f.size(), blob_off[base + e])) {
                    size_t diff = 0, first = f.size();
                    for (size_t i = 0; i < f.size(); ++i)
                        if (f[i] != b[i]) {
                            ++diff;
                            if (first == f.size()) first = i;
                        }
                    cmp = diff == 0 ? "the host bytes equal the pack's"
                                    : std::to_string(diff) + " bytes differ from the pack's, the first at " + std::to_string(first);
                }
                if (fd >= 0) platform::close_fd(fd);
            }
            basalt::log::warn("basalt mistral5", "nan-check: layer %d expert %d (pair %d, row %d, column %d) computed by the pool is "
                              "not finite (visit %u; host bytes %s, a RAM place %d, registered %d): %s", layer, e, p, p / k, bad, ticket,
                              b ? "set" : "null", (int) in_ram[base + e], (int) registered[base + e], cmp.c_str());
            return;
        }
    }
    std::thread server;
    std::atomic<bool> stop{false}, napping{false};
    std::atomic<uint32_t> wakes{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;
    mutable std::mutex err_mu;
    std::string error;

    ~Impl() {
        if (trace) std::fclose(trace);
        if (rtap) {
            rtap->close();
            rtap->release();
        }
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            {
                std::lock_guard<std::mutex> lk(nap_mu);
                nap_cv.notify_all();
            }
            server.join();
        }
        report();
        if (bus_stream) cudaStreamSynchronize(bus_stream);
        if (bus_ev) cudaEventDestroy(bus_ev);
        if (bus_stream) cudaStreamDestroy(bus_stream);
        if (bus_slots) cudaFree(bus_slots);
        if (bus_dev) cudaFree(bus_dev);
        for (void* q : {(void*) bus_host, (void*) bus_flags, (void*) staging})
            if (q) cudaFreeHost(q);
        for (cudaEvent_t e : done_ev)
            if (e) cudaEventDestroy(e);
        if (seq) cudaFree(seq);
        if (d_tab) cudaFree(d_tab);
        if (log_done) cudaEventDestroy(log_done);
        if (d_log) cudaFree(d_log);
        for (void* d : {(void*) near_z, (void*) near_bias, (void*) near_d})
            if (d) cudaFree(d);
        if (near_h) cudaFreeHost(near_h);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) h_tab, (void*) h_log, (void*) tap_x_h})
            if (p) cudaFreeHost(p);
        if (tap_x_dev) cudaFree(tap_x_dev);
        if (acts) platform::free_aligned(acts);
    }

    void report() const {
        if (n_pairs <= 0) return;
        const auto pct = [&](int64_t x) { return 100.0 * (double) x / (double) n_pairs; };
        basalt::log::info("basalt mistral5", "doorbell: %lld pairs: %.1f%% on the card, %.1f%% the pool's (file %.1f%%)",
                          (long long) n_pairs, pct(n_card), pct(n_cpu_pairs), pct(n_file_pairs));
        if (bus_on)
            basalt::log::info("basalt mistral5",
                              "expert bus: %lld experts (%.1f%% of the pairs) over the bus, %.1f GB, at %lld layer visits; %lld into "
                              "slots given way, %lld into the bus's own, %lld staged; share %.0f%% / %.0f%%, the bus still busy at "
                              "%lld of %lld pool joins",
                              (long long) n_bus, n_pairs > 0 ? 100.0 * (double) n_bus_pairs / (double) n_pairs : 0.0,
                              (double) bus_bytes / 1e9, (long long) n_bus_layers, (long long) n_claimed, (long long) n_own,
                              (long long) n_staged, 100.0 * bus_share[0], 100.0 * bus_share[1], (long long) n_busy,
                              (long long) n_observed);
        if (n_read_visits > 0)
            basalt::log::info("basalt mistral5", "doorbell reads: %lld file experts read at %lld layer visits with any (%.2f a "
                              "visit, %lld extra rounds, %.2f pool batches a visit); out %.3f ms after a visit's start (%.3f ms for "
                              "the tier's lock), it waited %.3f ms for them, %.3f ms from their start until it met them landed, "
                              "%.2f GB/s",
                              (long long) n_read, (long long) n_read_visits, (double) n_read / (double) n_read_visits,
                              (long long) n_rounds, (double) n_read_batches / (double) n_read_visits,
                              read_issue_ms / (double) n_read_visits, read_lock_ms / (double) n_read_visits,
                              read_wait_ms / (double) n_read_visits, read_span_ms / (double) n_read_visits,
                              read_span_ms > 0 ? (double) n_read * (double) blob_bytes[0] / 1e6 / read_span_ms : 0.0);
        if (by_units)
            basalt::log::info("basalt mistral5", "down matrices by hidden unit: %lld pool jobs; places turned beside %lld waits for reads",
                              (long long) n_unit_jobs, (long long) n_turns);
        if (near_z)
            basalt::log::info("basalt mistral5", "near misses: the ages of %lld rows noted", (long long) n_near);
        if (n_looks > 0)
            basalt::log::info("basalt mistral5", "reads ahead: %lld experts asked for at %lld looks of %.3f ms", (long long) n_ahead,
                              (long long) n_looks, look_ms / (double) n_looks);
        static const char* kRows[5] = {"1 row", "2 rows", "3 rows", "4 rows", "5+ rows"};
        static const char* kKind[7] = {"pageable RAM layers", "registered RAM layers", "no file expert, pageable RAM layers",
                                       "no file expert, registered RAM layers", "1 row, no file expert", "1 row, 1 file expert",
                                       "1 row, 2+ file experts"};
        for (int i = 0; i < 12; ++i) {
            const PoolStat& s = i < 5 ? by_rows[i] : i < 7 ? by_reg[i - 5] : i < 9 ? by_ram[i - 7] : by_file[i - 9];
            if (s.visits == 0) continue;
            const double v = (double) s.visits;
            basalt::log::info("basalt mistral5", "pool, %s: %lld layer batches, %.2f jobs and %.2f pairs a batch (file %.2f), "
                              "%.3f ms a batch (%.0f ms in all), %.1f GB/s of whole blobs; the workers a batch, summed: wake-up %.3f ms, busy "
                              "%.3f ms, idle tail %.3f ms",
                              i < 5 ? kRows[i] : kKind[i - 5], (long long) s.visits,
                              (double) s.jobs / v, (double) s.pairs / v, (double) s.file_jobs / v, s.ms / v, s.ms,
                              s.ms > 0 ? s.bytes / 1e6 / s.ms : 0.0, s.wake / v, s.busy / v, s.tail / v);
        }
    }

    void fail(const std::string& why) {
        {
            std::lock_guard<std::mutex> lk(err_mu);
            if (error.empty()) error = why;
        }
        basalt::log::error("basalt mistral5", "experts off the card: %s", why.c_str());
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }

    // On the doorbell's thread: the pool computes the layer's pairs off the card, each expert's rows in jobs of up to
    // cpu::MAXT, into the mapped rows of their pairs.
    void run(int layer, int rows, bool peer_only, uint32_t ticket) {
        const int n = rows * k;
        const size_t base = (size_t) layer * n_expert;
        // the layer's RAM places stay as they are while the pool reads them (learn's file reads wait)
        std::unique_lock<std::mutex> layer_lk(layer_mu[(size_t) layer], std::defer_lock);
        if (race_lock) layer_lk.lock();
        // the second card's pairs first: it computes them from the same rows while the pool does the RAM ones
        core::PeerExperts* peer = tier->peer_for(layer);
        bool peer_on = false;
        if (peer) {
            for (int p = 0; p < n; ++p) {
                const int e = ids_m[p];
                kind[p] = e >= 0 && e < n_expert && on_peer[base + e] ? 2 : 0;
                peer_on = peer_on || kind[p] == 2;
            }
            std::string err;
            if (peer_on && !peer->launch_layout(layer, layout, x_m, ids_m, rows, k, kind.data(), err, out_m)) {
                fail("the second card: " + err);
                return;
            }
        }
        if (ahead_per > 0 && !peer_only) {   // the experts a read ahead has brought in since are RAM experts from here on
            int nf = 0;
            for (int p = 0; p < n; ++p) {
                const int e = ids_m[p];
                if (e < 0 || e >= n_expert || on_card[base + e] || on_peer[base + e] || blob[base + e]) continue;
                if (std::find(want.begin(), want.begin() + nf, e) == want.begin() + nf) want[(size_t) nf++] = e;
            }
            std::lock_guard<std::mutex> lk(tier_mu);
            tier->take_ahead(layer, want.data(), nf, want_host.data());
            for (int i = 0; i < nf; ++i) {
                if (!want_host[(size_t) i]) continue;
                const size_t o = base + (size_t) want[(size_t) i];
                blob[o] = want_host[(size_t) i];
                home[o] = tier->place_of(layer, want[(size_t) i]);
                in_ram[o] = 1;
                registered[o] = tier->ram_registered(layer, want[(size_t) i]);
            }
        }
        std::fill(job_of.begin(), job_of.end(), -1);
        std::fill(quant.begin(), quant.end(), 0);
        const bool bus_layer = bus_on && !peer_only;
        int ng = 0, m = 0;
        if (bus_layer) {
            // the layer's distinct experts the pool would compute from RAM places (job_of their index for now), then the
            // bus's share of them in groups: group g is order[g], its entries in pair order
            int nu = 0;
            for (int p = 0; p < n; ++p) {
                const int e = ids_m[p];
                bus_pair[p] = 0;
                if (e < 0 || e >= n_expert || on_card[base + e] || on_peer[base + e] || !in_ram[base + e]) continue;
                int& u = job_of[(size_t) e];
                if (u < 0) {
                    u = nu;
                    uniq[(size_t) nu] = e;
                    cnt[(size_t) nu++] = 0;
                }
                ++cnt[(size_t) u];
            }
            ng = nu > 0 ? choose(rows, nu) : 0;
            for (int g = 0; g < ng; ++g) {
                bus_start[g] = m;
                m += cnt[(size_t) order[(size_t) g]];
                cnt[(size_t) order[(size_t) g]] = -1 - g;
            }
            bus_start[ng] = m;
            for (int g = 0; g < ng; ++g) fill[(size_t) g] = bus_start[g];
            for (int p = 0; p < n; ++p) {
                const int e = ids_m[p];
                if (e < 0 || e >= n_expert || job_of[(size_t) e] < 0) continue;
                const int c = cnt[(size_t) job_of[(size_t) e]];
                if (c >= 0) continue;
                const int at = fill[(size_t) (-1 - c)]++;
                bus_dst[at] = p;
                bus_tok[at] = p / k;
                bus_pair[p] = 1;
            }
            std::fill(job_of.begin(), job_of.end(), -1);
        }
        int nj = 0, nw = 0, all_pairs = 0, card_pairs = 0, cpu_pairs = 0, file_pairs = 0, file_jobs = 0, bus_pairs = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p], r = p / k;
            if (e < 0 || e >= n_expert) continue;
            ++all_pairs;
            card_pairs += on_card[base + e];
            if (peer_only || on_card[base + e] || on_peer[base + e]) continue;
            if (bus_layer && bus_pair[p]) {
                ++bus_pairs;
                continue;
            }
            int& j = job_of[(size_t) e];
            // An expert's pairs all go the way its first one went: a prompt's next window may write the tables meanwhile.
            const uint8_t* const from = j >= 0 ? jobs[(size_t) j].blob : j <= -2 ? nullptr
                                      : std::atomic_ref<const uint8_t*>(blob[base + e]).load(std::memory_order_acquire);
            if (!from) {   // only the file holds it: read at this visit, its jobs once the read lands
                if (j == -1) {
                    j = -2 - nw;
                    want[(size_t) nw++] = e;
                }
                quant[(size_t) r] = 1;
                ++cpu_pairs;
                ++file_pairs;
                continue;
            }
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = from;
                file_jobs += !in_ram[base + e];
                if (by_units) {
                    jobs[(size_t) j].units = tier->place_units(home[base + e]);
                    n_unit_jobs += jobs[(size_t) j].units != 0;
                    if (!tier->place_turned(home[base + e])) tier->turn_later((int32_t) (base + (size_t) e));
                }
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) r * cpu::kNativeActBytes;
            job.out[job.nt++] = out_m + (size_t) p * width;
            quant[(size_t) r] = 1;
            ++cpu_pairs;
            file_pairs += !in_ram[base + e];
        }
        const cpu::NativeFmt& f = tier->fmt(layer);
        for (int r = 0; r < rows; ++r)
            if (quant[(size_t) r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * cpu::kNativeActBytes);
        const auto t0 = std::chrono::steady_clock::now();
        const cpu::ExpertPool::WorkerTimes w0 = tier->pool()->worker_totals();
        int nv = 0;   // the visit's distinct experts: their places and slots stay while it runs
        const bool ahead = ahead_per > 0 && !peer_only && layer + 1 < learn_layers;
        if (nw > 0 || ng > 0 || ahead)
            for (int p = 0; p < n; ++p) {
                const int e = ids_m[p];
                if (e < 0 || e >= n_expert) continue;
                bool seen = false;
                for (int i = 0; i < nv && !seen; ++i) seen = in_use[(size_t) i] == e;
                if (!seen) in_use[(size_t) nv++] = e;
            }
        if (nw > 0) {   // the reads first: they land while the pool computes the RAM experts
            std::lock_guard<std::mutex> lk(tier_mu);
            read_t0 = std::chrono::steady_clock::now();
            read_lock_ms += std::chrono::duration<double, std::milli>(read_t0 - t0).count();
            n_read += tier->read_visit(layer, want.data(), nw, in_use.data(), nv, want_host.data());
            drop_evicted();
            note_places(layer, nw);
        }
        if (ahead && !routes.on()) {   // then the next layers' predicted file experts, behind them
            std::lock_guard<std::mutex> lk(tier_mu);
            for (int d = 1; d <= ahead_layers && layer + d < learn_layers; ++d) {
                const int np = tier->predict_reads(layer + d, ahead_per, ahead_ids.data());
                if (np <= 0) continue;
                n_ahead += tier->read_ahead(layer + d, ahead_ids.data(), np, layer, in_use.data(), nv);
                drop_evicted();   // (the next call forgets whose places this one took)
            }
        }
        const bool pooled = nj > 0 && tier->pool()->start_split_multi_native(f, jobs.data(), nj);
        if (nw > 0) {
            tier->drive_reads();
            read_issue_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        if (ahead && routes.on() && rows <= kAheadRows) look_ahead(layer, rows, nv);
        if (bus_layer) {   // the copies while the pool works, the ticket behind them, then the plan for the card's bus pass
            if (ng > 0) copy_bus(layer, ng, nv, ticket);
            bus_plan->groups = (uint32_t) ng;
            bus_plan->entries = (uint32_t) (ng > 0 ? m : 0);
            std::atomic_ref<uint32_t>(bus_plan->decided).store(ticket, std::memory_order_release);
        }
        if (pooled) tier->pool()->finish_split_multi_native();
        if (bus_layer && ng > 0 && pooled) {   // the pool joined: a bus still copying says its share was too big, an idle one too small
            const cudaError_t q = cudaEventQuery(bus_ev);
            if (q == cudaSuccess || q == cudaErrorNotReady) {
                const int reg = core::policy::bus_regime(rows);
                if (bus_fixed < 0)
                    bus_share[reg] = core::policy::update_bus_share(bus_share[reg], q == cudaErrorNotReady, bus_obs[reg]++);
                ++n_observed;
                n_busy += q == cudaErrorNotReady;
            } else {
                (void) cudaGetLastError();
            }
        }
        const int read_jobs = nw > 0 ? compute_read(layer, n, nw, f, bus_layer && ng > 0) : 0;
        if (nan_check && !peer_only) check_rows(layer, rows, ticket);
        // the copies read the RAM places: they are done before the visit ends (the card waits for them before this layer's
        // merge anyway)
        if (bus_layer && ng > 0 && cudaEventSynchronize(bus_ev) != cudaSuccess)
            fail(std::string("bus copy: ") + cudaGetErrorString(cudaGetLastError()));
        if (!peer_only) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            n_pairs += all_pairs;
            n_card += card_pairs;
            n_bus_pairs += bus_pairs;
            n_cpu_pairs += cpu_pairs;
            n_file_pairs += file_pairs;
            const int reg = tier->ram_registered(layer) ? 1 : 0;
            PoolStat* ram_only = file_jobs + read_jobs == 0 ? &by_ram[reg] : nullptr;
            // (a mapped file expert is a job of its own at one row; a read one is one of the visit's nw)
            PoolStat* by_files = rows == 1 ? &by_file[std::min(file_jobs + nw, 2)] : nullptr;
            const cpu::ExpertPool::WorkerTimes w1 = tier->pool()->worker_totals();
            if (nj + read_jobs > 0)
                for (PoolStat* s : {&by_rows[std::min(rows, 5) - 1], &by_reg[reg], ram_only, by_files}) {
                    if (!s) continue;
                    ++s->visits;
                    s->jobs += nj + read_jobs;
                    s->pairs += cpu_pairs;
                    s->file_jobs += file_jobs + read_jobs;
                    s->bytes += (double) (nj + read_jobs) * (double) blob_bytes[(size_t) layer];
                    s->ms += ms;
                    s->wake += w1.wake_ms - w0.wake_ms;
                    s->busy += w1.busy_ms - w0.busy_ms;
                    s->tail += w1.tail_ms - w0.tail_ms;
                }
        }
        std::string err;
        if (peer_on && !peer->finish(out_m, err)) fail("the second card: " + err);
    }

    // The file experts the next visits are likely to choose, by the learned routers on this visit's rows: their reads queue
    // behind the visit's own while the pool works. `nv`: the visit's distinct experts (in_use), whose places stay.
    void look_ahead(int layer, int rows, int nv) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int d = 1; d <= std::min(ahead_layers, routes.distances()) && layer + d < learn_layers; ++d) {
            const size_t base = (size_t) (layer + d) * n_expert;
            for (int e = 0; e < n_expert; ++e) ahead_have[(size_t) e] = on_card[base + e] || on_peer[base + e] || blob[base + e];
            const int np = routes.guess(layer, d, x_m, rows, ahead_chance, ahead_have.data(), ahead_per, ahead_ids.data());
            if (np == 0) continue;
            std::lock_guard<std::mutex> lk(tier_mu);
            n_ahead += tier->read_ahead(layer + d, ahead_ids.data(), np, layer, in_use.data(), nv);
            drop_evicted();
        }
        ++n_looks;
        look_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // The places of the visit's `nw` file experts (under tier_mu). Not all of them were read just now: a window's tables are
    // written while the one before still runs, so an expert its visits brought in counts as the file's here, and its place may
    // have turned since, or turn while this visit waits: how its bytes lie is asked when its job is made.
    void note_places(int layer, int nw) {
        for (int w = 0; w < nw && by_units; ++w) want_place[(size_t) w] = tier->place_of(layer, want[(size_t) w]);
    }

    // The experts whose places the last read_visit took, of any layer: a later visit of this window reads them again
    // (under tier_mu).
    void drop_evicted() {
        for (const int32_t o : tier->visit_evicted()) {
            blob[(size_t) o] = nullptr;
            home[(size_t) o] = -1;
            in_ram[(size_t) o] = 0;
            registered[(size_t) o] = 0;
        }
    }

    // Which of the visit's `nu` distinct RAM experts (uniq, their pairs in cnt) the bus takes: the share the measured split
    // gives, the ones with the most rows first (one copy serves all their rows), at most kBusSlots. order[0 .. the count)
    // are they, in that order.
    int choose(int rows, int nu) {
        for (int u = 0; u < nu; ++u) order[(size_t) u] = u;
        int left = bus_fixed >= 0 ? core::policy::fixed_bus_count(nu, bus_fixed)
                                  : core::policy::adaptive_bus_count(nu, 0, bus_share[core::policy::bus_regime(rows)]);
        // a layer whose every expert goes over the bus pairs no pool batch with it, which measures nothing: now and then
        // one stays on the pool
        if (bus_fixed < 0 && nu >= 2 && left >= nu && (bus_probe++ & 31u) == 0) left = nu - 1;
        std::stable_sort(order.begin(), order.begin() + nu, [&](int a, int b) { return cnt[(size_t) a] > cnt[(size_t) b]; });
        return std::min(std::min(left, nu), kBusSlots);
    }

    // The bus's experts of the layer (groups 0 .. ng of order) to the card while the pool works: each into a slot the tier
    // gives way, or into the bus's own slot g; a place not registered with the card through staging slot g. Then the
    // ticket behind them.
    void copy_bus(int layer, int ng, int nv, uint32_t ticket) {
        const size_t base = (size_t) layer * n_expert;
        const uint64_t bytes = blob_bytes[(size_t) layer];
        {
            std::lock_guard<std::mutex> lk(tier_mu);
            for (int g = 0; g < ng; ++g) {
                const int e = uniq[(size_t) order[(size_t) g]];
                const uint8_t* src = blob[base + (size_t) e];
                uint8_t* st = registered[base + (size_t) e] ? nullptr : staging + (size_t) g * bus_slot;
                const uint8_t* dst = tier->claim_now(layer, e, src, st, bus_stream, in_use.data(), nv);
                if (dst) {
                    ++n_claimed;
                } else {
                    if (st) {
                        std::memcpy(st, src, bytes);
                        src = st;
                    }
                    uint8_t* own = bus_slots + (size_t) g * bus_slot;
                    if (cudaMemcpyAsync(own, src, bytes, cudaMemcpyHostToDevice, bus_stream) != cudaSuccess) {
                        fail(std::string("bus copy: ") + cudaGetErrorString(cudaGetLastError()));
                        return;
                    }
                    dst = own;
                    ++n_own;
                }
                n_staged += st != nullptr;
                bus_ptr[g] = (unsigned long long) dst;
            }
        }
        uint32_t* flag = bus_flags + (bus_flag_i++ % kFlagRing);
        *flag = ticket;
        if (cudaMemcpyAsync(const_cast<uint32_t*>(wires.landed), flag, sizeof(uint32_t), cudaMemcpyHostToDevice, bus_stream) !=
                cudaSuccess ||
            cudaEventRecord(bus_ev, bus_stream) != cudaSuccess) {
            fail(std::string("bus copy: ") + cudaGetErrorString(cudaGetLastError()));
            return;
        }
        (void) cudaStreamQuery(bus_stream);   // submit the copies now
        n_bus += ng;
        ++n_bus_layers;
        bus_bytes += (uint64_t) ng * bytes;
    }

    // The bus's slots, staging, stream, plan (mapped) and the wires of its pass.
    bool open_bus(std::string& err) {
        size_t dev_off = 0, host_off = 0;
        const auto take = [](size_t& off, size_t bytes) {
            const size_t at = off;
            off = (off + bytes + 255) & ~(size_t) 255;
            return at;
        };
        const size_t np = (size_t) pairs;
        const size_t d_gate = take(dev_off, 4), d_landed = take(dev_off, 4), d_ptr = take(dev_off, 8 * kBusSlots),
                     d_start = take(dev_off, 4 * (kBusSlots + 2)), d_ng = take(dev_off, 4), d_dst = take(dev_off, 4 * np),
                     d_tok = take(dev_off, 4 * np);
        const size_t h_plan = take(host_off, sizeof(MoeBusPlan)), h_ptr = take(host_off, 8 * kBusSlots),
                     h_start = take(host_off, 4 * (kBusSlots + 1)), h_dst = take(host_off, 4 * np),
                     h_tok = take(host_off, 4 * np), h_pair = take(host_off, np);
        int lo = 0, hi = 0;
        uint8_t* host_dev = nullptr;
        if (cudaMalloc(&bus_dev, dev_off) != cudaSuccess || cudaMemset(bus_dev, 0, dev_off) != cudaSuccess ||
            cudaHostAlloc((void**) &bus_host, host_off, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &host_dev, bus_host, 0) != cudaSuccess ||
            cudaHostAlloc((void**) &bus_flags, kFlagRing * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &staging, (size_t) kBusSlots * bus_slot, cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&bus_slots, (size_t) kBusSlots * bus_slot) != cudaSuccess ||
            cudaDeviceGetStreamPriorityRange(&lo, &hi) != cudaSuccess ||
            cudaStreamCreateWithPriority(&bus_stream, cudaStreamNonBlocking, hi) != cudaSuccess ||
            cudaEventCreateWithFlags(&bus_ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "mistral5: cannot set up the expert bus";
            return false;
        }
        std::memset(bus_host, 0, host_off);
        uint8_t* d = static_cast<uint8_t*>(bus_dev);
        bus_plan = reinterpret_cast<MoeBusPlan*>(bus_host + h_plan);
        bus_ptr = reinterpret_cast<unsigned long long*>(bus_host + h_ptr);
        bus_start = reinterpret_cast<int32_t*>(bus_host + h_start);
        bus_dst = reinterpret_cast<int32_t*>(bus_host + h_dst);
        bus_tok = reinterpret_cast<int32_t*>(bus_host + h_tok);
        bus_pair = bus_host + h_pair;
        bus_pair_dev = host_dev + h_pair;
        wires.gate = reinterpret_cast<uint32_t*>(d + d_gate);
        wires.plan = reinterpret_cast<const MoeBusPlan*>(host_dev + h_plan);
        wires.h_ptr = reinterpret_cast<const unsigned long long*>(host_dev + h_ptr);
        wires.h_start = reinterpret_cast<const int32_t*>(host_dev + h_start);
        wires.h_dst = reinterpret_cast<const int32_t*>(host_dev + h_dst);
        wires.h_tok = reinterpret_cast<const int32_t*>(host_dev + h_tok);
        wires.h_pair = host_dev + h_pair;
        wires.landed = reinterpret_cast<const uint32_t*>(d + d_landed);
        wires.ptr = reinterpret_cast<unsigned long long*>(d + d_ptr);
        wires.start = reinterpret_cast<int32_t*>(d + d_start);
        wires.n_groups = reinterpret_cast<int32_t*>(d + d_ng);
        wires.dst = reinterpret_cast<int32_t*>(d + d_dst);
        wires.tok = reinterpret_cast<int32_t*>(d + d_tok);
        basalt::log::info("basalt mistral5", "expert bus: %d slots of %.1f MiB on the card and as pinned staging", kBusSlots,
                          (double) bus_slot / 1048576.0);
        return true;
    }

    // The visit's `nw` file experts (want), from the places read_visit gave them once their reads land: all of them in one
    // pool batch, or with on_landing the ones there so far while the drive reads the others. While places run out (the
    // visit's experts hold the others), the ones left get places in another round, after the pool computed the ones
    // before and the bus copied its own (`bus`: bus_ev is behind them). The jobs it ran.
    int compute_read(int layer, int n, int nw, const cpu::NativeFmt& f, bool bus) {
        std::fill(want_done.begin(), want_done.begin() + nw, (uint8_t) 0);
        int ran = 0, left = nw, nr = nw, out = 0;   // left: not computed; nr: the round's experts, out: those of them with a place
        for (int w = 0; w < nw; ++w) {
            round_w[(size_t) w] = w;
            out += want_host[(size_t) w] != nullptr;
        }
        std::fill(round_in.begin(), round_in.begin() + nr, (uint8_t) 0);
        ++n_read_visits;
        while (left > 0) {
            if (out == 0) {   // places for the ones left: the experts computed so far may give theirs
                nr = 0;
                for (int w = 0; w < nw; ++w)
                    if (!want_done[(size_t) w]) {
                        round_w[(size_t) nr] = w;
                        in_use[(size_t) nr++] = want[(size_t) w];
                    }
                if (bus && cudaEventSynchronize(bus_ev) != cudaSuccess) {
                    fail(std::string("bus copy: ") + cudaGetErrorString(cudaGetLastError()));
                    return ran;
                }
                std::lock_guard<std::mutex> lk(tier_mu);
                read_t0 = std::chrono::steady_clock::now();
                n_read += tier->read_visit(layer, in_use.data(), nr, in_use.data(), nr, want_host.data() + nw);
                drop_evicted();
                for (int i = 0; i < nr; ++i) {
                    want_host[(size_t) round_w[(size_t) i]] = want_host[(size_t) (nw + i)];
                    out += want_host[(size_t) (nw + i)] != nullptr;
                }
                note_places(layer, nw);
                std::fill(round_in.begin(), round_in.begin() + nr, (uint8_t) 0);
                ++n_rounds;
                if (out == 0) {
                    fail("no RAM place for a file expert of layer " + std::to_string(layer));
                    return ran;
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            std::string err;
            bool turning = false;   // (the learner may hold the lock for its lookups: then a later wait does it)
            if (by_units && tier_mu.try_lock()) {
                turning = tier->turn_start();
                tier_mu.unlock();
                n_turns += turning;
            }
            const int got = tier->await_visit(round_in.data(), /*all=*/!on_landing, err);
            if (turning) tier->turn_stop();
            if (got <= 0) {
                fail(got < 0 ? err : "a file expert's read is lost at layer " + std::to_string(layer));
                return ran;
            }
            const auto t1 = std::chrono::steady_clock::now();
            read_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            out -= got;
            if (out == 0) read_span_ms += std::chrono::duration<double, std::milli>(t1 - read_t0).count();
            // the experts that landed and are not computed yet: their jobs
            std::fill(want_job.begin(), want_job.begin() + nw, -2);
            for (int i = 0; i < nr; ++i)
                if (round_in[(size_t) i] && !want_done[(size_t) round_w[(size_t) i]]) {
                    want_job[(size_t) round_w[(size_t) i]] = -1;
                    want_done[(size_t) round_w[(size_t) i]] = 1;
                    --left;
                }
            int nj = 0;
            for (int p = 0; p < n; ++p) {
                const int e = ids_m[p];
                if (e < 0 || e >= n_expert || job_of[(size_t) e] > -2) continue;
                const int w = -2 - job_of[(size_t) e];
                if (want_job[(size_t) w] == -2) continue;
                int& j = want_job[(size_t) w];
                if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                    j = nj++;
                    jobs[(size_t) j] = cpu::ExpertJobMulti{};
                    jobs[(size_t) j].blob = want_host[(size_t) w];
                    if (by_units) {
                        jobs[(size_t) j].units = tier->place_units(want_place[(size_t) w]);
                        n_unit_jobs += jobs[(size_t) j].units != 0;
                    }
                }
                cpu::ExpertJobMulti& job = jobs[(size_t) j];
                job.nact[job.nt] = acts + (size_t) (p / k) * cpu::kNativeActBytes;
                job.out[job.nt++] = out_m + (size_t) p * width;
            }
            if (tier->pool()->start_split_multi_native(f, jobs.data(), nj)) tier->pool()->finish_split_multi_native();
            for (int w = 0; w < nw && by_units; ++w)
                if (want_job[(size_t) w] >= 0) tier->turn_later((int32_t) ((size_t) layer * n_expert + (size_t) want[(size_t) w]));
            ran += nj;
            ++n_read_batches;
        }
        return ran;
    }

    void serve() {
        // Stay off the main device: switching away from it can block behind a launch waiting for our merge.
        if (auto* peer = tier->peer()) {
            if (const cudaError_t ce = cudaSetDevice(peer->device()); ce != cudaSuccess) {
                fail(std::string("selecting the peer: ") + cudaGetErrorString(ce));
                return;
            }
        }
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = wakes.load(std::memory_order_relaxed), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                run((int) (w >> 8 & 0xffu), (int) (w >> 16), (w & 2u) != 0, visit);
                fin.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) {
                seen = wk;
                busy = now;
            }
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(nap_mu);
            napping.store(true, std::memory_order_seq_cst);
            nap_cv.wait_for(lk, kNap, [&] {
                return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) ||
                       ring.load(std::memory_order_acquire) != 0;
            });
            napping.store(false, std::memory_order_relaxed);
        }
    }

    void wake() {
        wakes.fetch_add(1, std::memory_order_seq_cst);
        if (napping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(nap_mu);
            nap_cv.notify_one();
        }
    }

    size_t tab_n() const { return (size_t) n_layers * n_expert; }

    // The tier's placement into the tables; false when an expert has no place at all.
    bool place(cudaStream_t stream, std::string& err) {
        bool changed = !tables;
        tables = false;   // a failed rebuild or upload must force a full write on retry
        for (int l = 0; l < n_layers; ++l) {
            const size_t base = (size_t) l * n_expert;
            for (int e = 0; e < n_expert; ++e) {
                const core::ExpertTier::Source s = tier->locate(l, e);
                unsigned long long t = 0;
                const uint8_t* hb = nullptr;
                if (s.dev) t = (unsigned long long) s.dev;
                else if (!s.peer && !(hb = tier->host_blob(l, e)) && !tier->visit_reads()) {   // (visits read the file's)
                    err = "mistral5: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place";
                    return false;
                }
                changed = changed || h_tab[base + e] != t;
                if (pd) pd->set(l, e, s.dev ? nullptr : s.peer);
                h_tab[base + e] = t;
                on_card[base + e] = t != 0;
                on_peer[base + e] = !s.dev && s.peer;
                const unsigned long long r = on_peer[base + e] ? 0 : 1;
                changed = changed || h_tab[tab_n() + base + e] != r;
                h_tab[tab_n() + base + e] = r;
                // (the visits of the window before may still read these: the blob last, once the rest is true of it)
                home[base + e] = tier->place_of(l, e);
                in_ram[base + e] = hb && hb == s.pinned;
                registered[base + e] = in_ram[base + e] && tier->ram_registered(l, e);
                std::atomic_ref<const uint8_t*>(blob[base + e]).store(hb, std::memory_order_release);
            }
        }
        if (pd && !pd->push(stream, stream == nullptr, err)) return false;
        if (changed) {
            const cudaError_t ce = cudaMemcpyAsync(d_tab, h_tab, 2 * tab_n() * sizeof(unsigned long long),
                                                    cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                err = std::string("mistral5: expert tables: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        remember();
        tables = true;
        return true;
    }

    // The copies the window before carried land and the tables take them. That window may still run (a prompt's windows
    // follow each other unsynced): its copies wait for its merges, the merges for the doorbell's visits, and a visit that
    // reads file experts takes tier_mu, so the merges are awaited before the lock.
    bool ready(cudaStream_t stream, std::string& err, bool window = false) {
        if (tier->visit_reads()) {
            int moving = -1;
            {
                std::lock_guard<std::mutex> lk(tier_mu);
                moving = tier->deepest_moving();
            }
            if (moving >= 0 && !await_merge(moving, err)) return false;
        }
        std::lock_guard<std::mutex> lk(tier_mu);
        tier->settle();
        if (window && tables && unchanged()) return true;   // the tables are what the last rebuild left
        return place(stream, err);
    }

    // The window in flight is past `layer`'s merge (never with tier_mu held: a visit before it may need the lock).
    bool await_merge(int layer, std::string& err) {
        const cudaError_t ce = core::window_sync::host_sync(done_ev[(size_t) layer]);
        if (ce != cudaSuccess) err = "merge of layer " + std::to_string(layer) + ": " + cudaGetErrorString(ce);
        return ce == cudaSuccess;
    }

    void remember() {
        seen_res = tier->residency_table();
        seen_ram = tier->ram_table();
        seen_failed = tier->tier_failed();
        const auto& ps = tier->peers();
        seen_peer.resize(ps.size());
        for (size_t i = 0; i < ps.size(); ++i) seen_peer[i] = ps[i]->residency();
    }

    // Whether the tier's tables are what the last rebuild read. A card slot's address is not among them: it changes only
    // where slots are lent or taken back (the prompt path, the image encoder, cache growth, sleep), and every such call
    // is followed by prompt_begin, which rebuilds. A new lend, shrink or take back needs a prompt_begin after it.
    bool unchanged() const {
        if (tier->tier_failed() != seen_failed || tier->residency_table() != seen_res || tier->ram_table() != seen_ram)
            return false;
        const auto& ps = tier->peers();
        if (ps.size() != seen_peer.size()) return false;
        for (size_t i = 0; i < ps.size(); ++i)
            if (ps[i]->residency() != seen_peer[i]) return false;
        return true;
    }

    // The pending window's choices through the tier's lookups and promotions (their copies wait for the next window's
    // merges, issue_copies).
    bool learn(std::string& err) {
        if (log_rows <= 0) return true;
        // Consecutive prompt windows need not sync between launches. Wait only for the preceding read-back.
        if (const cudaError_t ce = core::window_sync::host_sync(log_done); ce != cudaSuccess) {
            err = std::string("choice log fence: ") + cudaGetErrorString(ce);
            return false;
        }
        const int n = log_rows * k;
        if (trace) {   // the kept rows' choices, as the lookups below see them
            for (int r = 0; r < log_rows; ++r) {
                if (!row_kept[(size_t) r]) continue;
                const uint8_t wr = (uint8_t) std::min(log_rows, 255);
                for (int l = 0; l < learn_layers; ++l)
                    for (int j = 0; j < k; ++j)
                        trace_row[(size_t) l * k + j] = (int16_t) h_log[(size_t) l * pairs + (size_t) r * k + j];
                std::fwrite(&wr, 1, 1, trace);
                std::fwrite(trace_row.data(), sizeof(int16_t), trace_row.size(), trace);
            }
            std::fflush(trace);
        }
        if (rtap) {   // the window's router inputs and choices; its kept rows are the ones its sessions settled from row 0
            rtap->window(log_rows, tap_tokens.data(), 0, tap_x_h, h_log, rows_cap, nullptr);
            int kept = 0;
            while (kept < log_rows && row_kept[(size_t) kept]) ++kept;
            rtap->keep(kept);
        }
        {
            std::lock_guard<std::mutex> lk(tier_mu);
            tier->begin_token(log_rows);
        }
        std::unique_lock<std::mutex> tier_lk(tier_mu, std::defer_lock);
        for (int l = 0; l < learn_layers; ++l) {   // the MTP block's experts move with the main layers' only
            const int32_t* ids = h_log + (size_t) l * pairs;
            int nu = 0;
            for (int i = 0; i < n; ++i) {
                const int32_t e = ids[i];
                if (e < 0) continue;
                bool seen = false;
                for (int j = 0; j < nu && !seen; ++j) seen = learn_uniq[j] == e;
                if (!seen) learn_uniq[nu++] = e;
            }
            if (nu == 0) continue;
            // the window running now may be computing this layer from its RAM places: the lookup's file reads take places
            // once that visit is done, and the experts whose places they take are read from the file from then on
            std::unique_lock<std::mutex> layer_lk(layer_mu[(size_t) l], std::defer_lock);
            if (race_lock) layer_lk.lock();
            tier_lk.lock();
            const size_t base = (size_t) l * n_expert;
            const int32_t* ram = tier->ram_table().data() + base;
            std::copy(ram, ram + n_expert, ram_before.begin());
            tier->stamps_of(l, learn_uniq.data(), nu, before.data());
            core::ExpertTier::Lookup lk;
            if (!tier->lookup(l, learn_uniq.data(), nu, lk, err)) return false;
            tier->promote(l, lk);
            tier->stamp_rows(l, ids, log_rows, k, row_kept.data(), learn_uniq.data(), nu, before.data());
            for (int r = 0; r < near_log; ++r)
                if (row_kept[(size_t) r]) {
                    tier->near_misses(l, near_h + ((size_t) l * near_log + (size_t) r) * n_expert);
                    n_near += l == 0;
                }
            ram = tier->ram_table().data() + base;
            for (int e = 0; e < n_expert && race_lock; ++e) {
                if (ram_before[(size_t) e] < 0 || ram[e] >= 0) continue;
                in_ram[base + (size_t) e] = 0;
                registered[base + (size_t) e] = 0;
                // (a place given up to a home leaving the card is written only behind this window's merge of the layer)
                if (const uint8_t* hb = tier->host_blob(l, e); hb && !on_card[base + (size_t) e] && !on_peer[base + (size_t) e])
                    blob[base + (size_t) e] = hb;
            }
            tier_lk.unlock();
            tier->fill_stages();   // the promotions' bytes, without holding up a visit's reads
        }
        log_rows = near_log = 0;
        return true;
    }
};

TierExperts::TierExperts() : impl_(std::make_unique<Impl>()) {}
TierExperts::~TierExperts() = default;

std::unique_ptr<TierExperts> TierExperts::make(const Mistral5Model& m, core::ExpertTier& tier, float* rows, std::string& err) {
    const Geometry& g = m.geo();
    const int n_layers = (int) m.pack().experts.size();
    const int rows_cap = m.window_rows();
    if (rows_cap < kRows || rows_cap > kBatchCap || g.n_used > 16 || n_layers > 0xff + 1) {
        err = "mistral5: the experts off the card do not fit this geometry";
        return nullptr;
    }
    std::unique_ptr<TierExperts> out(new TierExperts());
    Impl& p = *out->impl_;
    p.tier = &tier;
    p.n_layers = n_layers;
    p.n_expert = g.n_expert;
    p.k = g.n_used;
    p.width = g.n_latent;
    p.rows_cap = rows_cap;
    p.pairs = rows_cap * g.n_used;
    p.quant.assign((size_t) rows_cap, 0);
    p.row_kept.assign((size_t) rows_cap, 0);
    p.before.assign((size_t) p.pairs, 0);
    p.kind.assign((size_t) p.pairs, 0);
    p.uniq.assign((size_t) p.pairs, 0);
    const size_t tab_n = (size_t) p.n_layers * p.n_expert;
    p.on_card.assign(tab_n, 0);
    p.on_peer.assign(tab_n, 0);
    p.layout = kernels::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
    kernels::native_expert_gateless(p.layout, g.clamp);
    p.blob.assign(tab_n, nullptr);
    p.in_ram.assign(tab_n, 0);
    p.home.assign(tab_n, -1);
    p.by_units = tier.by_units();
    p.layer_mu = std::make_unique<std::mutex[]>((size_t) n_layers);
    p.race_lock = core::exp_flag("race-lock", 1) > 0 && !tier.visit_reads();
    p.ram_before.assign((size_t) g.n_expert, -1);
    p.registered.assign(tab_n, 0);
    p.learn_uniq.assign((size_t) p.pairs, 0);
    p.cnt.assign((size_t) p.pairs, 0);
    p.fill.assign((size_t) kBusSlots, 0);
    p.order.assign((size_t) p.pairs, 0);
    p.want.assign((size_t) p.pairs, 0);
    p.ahead_per = std::max(0, (int) core::exp_flag("read-ahead", 0));
    p.ahead_layers = std::max(1, (int) core::exp_flag("ahead-layers", 2));
    p.ahead_ids.assign((size_t) std::max(p.ahead_per, 1), 0);
    if (p.ahead_per > 0) {
        p.ahead_have.assign((size_t) g.n_expert, 0);
        p.ahead_chance = std::clamp((float) (core::exp_flag("ahead-chance", 50) / 100.0), 0.01f, 0.99f);
        const std::string path = std::filesystem::path(m.flags().paths.front()).replace_extension(".route-ahead").string();
        std::vector<float> bias((size_t) g.n_moe * (size_t) g.n_expert, 0.0f);
        for (const BlockWeights& b : m.blocks())
            if (b.moe.layer >= 0 && b.moe.layer < g.n_moe)
                cudaMemcpy(bias.data() + (size_t) b.moe.layer * g.n_expert, b.moe.bias, (size_t) g.n_expert * sizeof(float),
                           cudaMemcpyDeviceToHost);
        std::string why;
        std::error_code ec;
        if (!std::filesystem::exists(path, ec))
            basalt::log::info("basalt mistral5", "reads ahead: by the experts' use (no learned routers at %s)", path.c_str());
        else if (cudaGetLastError() != cudaSuccess ||
                 !p.routes.open(path, (uint32_t) g.n_moe, (uint32_t) p.width, (uint32_t) g.n_expert, (uint32_t) g.n_used, bias.data(), why))
            basalt::log::warn("basalt mistral5", "reads ahead: by the experts' use: %s", why.empty() ? "cannot read the biases" : why.c_str());
        else
            basalt::log::info("basalt mistral5", "reads ahead: up to %d experts a visit for each of the next %d, chance %.0f%% or more, by %s",
                              p.ahead_per, std::min(p.ahead_layers, p.routes.distances()), 100.0 * (double) p.ahead_chance, path.c_str());
    }
    p.on_landing = core::exp_flag("read-landed") > 0;
    if ((p.near_per = tier.visit_reads() ? (float) core::exp_flag("keep-near", Mistral5Model::kKeepNear) : 0.0f) > 0.0f) {
        p.near_args.n_expert = g.n_expert, p.near_args.n_embd = g.n_embd, p.near_args.k = g.n_used;
        p.near_args.gate = kernels::RouterGate::Sigmoid;
        const size_t cells = (size_t) g.n_moe * Impl::kNearRows * (size_t) g.n_expert;
        bool ok = cudaMalloc(&p.near_z, cells * sizeof(float)) == cudaSuccess && cudaMalloc(&p.near_d, cells) == cudaSuccess &&
                  cudaMalloc(&p.near_bias, (size_t) g.n_moe * g.n_expert * sizeof(float)) == cudaSuccess &&
                  cudaHostAlloc((void**) &p.near_h, cells, cudaHostAllocDefault) == cudaSuccess;
        for (const BlockWeights& b : m.blocks())
            if (ok && b.moe.layer >= 0 && b.moe.layer < g.n_moe)
                ok = cudaMemcpy(p.near_bias + (size_t) b.moe.layer * g.n_expert, b.moe.bias, (size_t) g.n_expert * sizeof(float),
                                cudaMemcpyDeviceToDevice) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            err = "mistral5: cannot set up the routers' near misses";
            return nullptr;
        }
    }
    p.round_w.assign((size_t) p.pairs, 0);
    p.round_in.assign((size_t) p.pairs, 0);
    if ((p.nan_check = core::exp_flag("nan-check") > 0)) {
        p.pack_path = m.flags().paths.front();
        p.blob_off.assign(tab_n, 0);
        for (int l = 0; l < n_layers; ++l)
            for (int e = 0; e < g.n_expert; ++e) p.blob_off[(size_t) l * g.n_expert + e] = tier.file_offset(l, e);
    }
    p.in_use.assign((size_t) p.pairs, 0);
    p.want_host.assign((size_t) 2 * p.pairs, nullptr);
    p.want_done.assign((size_t) p.pairs, 0);
    p.want_job.assign((size_t) p.pairs, -1);
    p.want_place.assign((size_t) p.pairs, -1);
    for (const ExpertLayer& el : m.pack().experts) {
        p.blob_bytes.push_back(el.blob_bytes);
        p.bus_slot = std::max<uint64_t>(p.bus_slot, (el.blob_bytes + 255) / 256 * 256);
    }
    p.jobs.resize((size_t) p.pairs);
    p.job_of.assign((size_t) g.n_expert, -1);
    p.acts = (uint8_t*) platform::alloc_aligned((size_t) rows_cap * cpu::kNativeActBytes, 64);
    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    if (!p.acts || cudaMalloc(&p.d_tab, 2 * tab_n * sizeof(unsigned long long)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_tab, 2 * tab_n * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess ||
        cudaEventCreateWithFlags(&p.log_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc(&p.d_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &p.bell, sizeof(MoeBell), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.bell_dev, p.bell, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.x_m, (size_t) rows_cap * p.width * sizeof(float), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.x_dev, p.x_m, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.ids_m, (size_t) p.pairs * sizeof(int32_t), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.ids_dev, p.ids_m, 0) != cudaSuccess || !(p.out_m = rows) ||
        cudaHostGetDevicePointer((void**) &p.out_dev, p.out_m, 0) != cudaSuccess ||
        cudaMalloc(&p.seq, sizeof(uint32_t)) != cudaSuccess || cudaMemset(p.seq, 0, sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        err = "mistral5: cannot set up the experts' tables and hand-off";
        return nullptr;
    }
    p.done_ev.assign((size_t) p.n_layers, nullptr);
    for (cudaEvent_t& e : p.done_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "mistral5: cannot create the experts' events";
            return nullptr;
        }
    std::memset(p.h_tab, 0, 2 * tab_n * sizeof(unsigned long long));
    *p.bell = MoeBell{};
    tier.settle();
    if (!tier.peers().empty()) {
        std::string why;
        p.pd = PeerDirect::make(tier, g, why);
        if (!p.pd) basalt::log::warn("basalt mistral5", "peer exchange through the host: %s", why.c_str());
    }
    // --exp expert-bus=1: part of the experts off the card over the bus, computed on the card (not beside a second card,
    // whose device the doorbell's thread runs on)
    if (core::exp_flag("expert-bus") > 0 && tier.peers().empty()) {
        p.bus_on = true;
        if (const double pct = core::exp_flag("bus-share", -1); pct >= 0) {
            p.bus_fixed = (float) (pct / 100.0);
            std::fill(std::begin(p.bus_share), std::end(p.bus_share), p.bus_fixed);
        }
        if (!p.open_bus(err)) return nullptr;
    }
    if (!p.place(nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = "mistral5: cannot write the expert tables";
        return nullptr;
    }
    // the hand-off stays up even with every expert on the card: SLEEP gives the card's copies back
    p.off = true;
    p.learn_layers = g.n_moe;
    if (const std::string& dir = core::diagnostics().route_tap; !dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(dir), ec);
        const std::string path = (std::filesystem::path(dir) / "mistral5-ids.bin").string();
        p.trace = basalt::platform::open_file_utf8(path, "ab");
        if (!p.trace) {
            basalt::log::warn("basalt mistral5", "route trace: cannot open %s", path.c_str());
        } else {
            p.trace_row.assign((size_t) p.learn_layers * p.k, 0);
            std::fseek(p.trace, 0, SEEK_END);
            if (std::ftell(p.trace) == 0) {
                const uint32_t head[4] = {0x5344494Du, (uint32_t) p.learn_layers, (uint32_t) p.k, (uint32_t) p.n_expert};
                std::fwrite(head, sizeof head, 1, p.trace);   // "MIDS"
            }
            basalt::log::info("basalt mistral5", "route trace: the kept rows' choices to %s", path.c_str());
        }
        if (!(p.rtap = core::RouteTap::claim())) {
            basalt::log::warn("basalt mistral5", "route tap: held elsewhere");
        } else {   // the routers (BF16 [n_expert][n_embd]) and their selection biases, read back once
            core::RouteTap::Spec spec;
            spec.dir = dir;
            spec.model = "mistral5";
            spec.visits = p.learn_layers;
            spec.n_in = p.tap_in = g.n_embd;
            spec.n_expert = g.n_expert;
            spec.top_k = g.n_used;
            spec.gate = core::RouteGate::Sigmoid;
            spec.has_bias = true;
            std::vector<uint16_t> routers;
            std::vector<float> bias;
            for (const BlockWeights& b : m.blocks()) {
                if (b.moe.layer < 0 || b.moe.layer >= p.learn_layers) continue;
                const size_t w = (size_t) g.n_expert * (size_t) g.n_embd;
                routers.resize((size_t) (b.moe.layer + 1) * w);
                bias.resize((size_t) (b.moe.layer + 1) * (size_t) g.n_expert);
                cudaMemcpy(routers.data() + (size_t) b.moe.layer * w, b.moe.router.w, w * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                cudaMemcpy(bias.data() + (size_t) b.moe.layer * g.n_expert, b.moe.bias, (size_t) g.n_expert * sizeof(float),
                           cudaMemcpyDeviceToHost);
            }
            for (const ExpertLayer& el : m.pack().experts) spec.blob_bytes.push_back(el.blob_bytes);
            spec.blob_bytes.resize((size_t) p.learn_layers);
            const size_t xb = (size_t) p.learn_layers * (size_t) p.rows_cap * (size_t) p.tap_in * sizeof(float);
            std::string why;
            if (routers.size() != (size_t) p.learn_layers * g.n_expert * g.n_embd || cudaGetLastError() != cudaSuccess ||
                cudaMalloc(&p.tap_x_dev, xb) != cudaSuccess || cudaHostAlloc((void**) &p.tap_x_h, xb, cudaHostAllocDefault) != cudaSuccess ||
                !p.rtap->open(spec, routers.data(), bias.data(), why)) {
                (void) cudaGetLastError();
                basalt::log::warn("basalt mistral5", "route tap off: %s", why.empty() ? "cannot set it up" : why.c_str());
                p.rtap->release();
                p.rtap = nullptr;
            } else {
                p.tap_tokens.assign((size_t) p.rows_cap, 0);
                basalt::log::info("basalt mistral5", "route tap: the router inputs and choices of every window to %s", dir.c_str());
            }
        }
    }
    if (p.off) {
        p.server = std::thread([&p] { p.serve(); });
        basalt::log::info("basalt mistral5", "experts: the card's from its tables, the others through the doorbell (%d pool workers%s)",
                          tier.pool()->workers(), tier.peer() ? ", beside the second card's" : "");
    }
    return out;
}

bool TierExperts::off_card() const { return impl_->off; }
const unsigned long long* TierExperts::tab(int l) const { return impl_->d_tab + (size_t) l * impl_->n_expert; }

bool TierExperts::begin_window(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    p.wake();
    return p.ready(stream, err, true);
}

bool TierExperts::launch_peers(int rows, std::string& err) {
    Impl& p = *impl_;
    if (!p.pd || rows > kPeerRows) return true;
    if (failed(err) || !p.pd->post(rows, err)) return false;   // queued by a thread of its own while this one launches the window
    p.direct_on = true;
    return true;
}

void TierExperts::peer_send(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    if (p.direct_on && l < p.pd->layers()) mistral5::peer_send(p.pd->link(l), ids, x, rows, p.k, p.width, stream);
}

void TierExperts::ring(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, tab(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream, false,
             p.direct_on && l < p.pd->layers() ? p.pd->link(l).has : nullptr, p.bus_on ? p.wires.gate : nullptr);
    if (const cudaError_t ce = cudaMemcpyAsync(p.d_log + (size_t) l * p.pairs, ids, (size_t) rows * p.k * sizeof(int32_t),
                                               cudaMemcpyDeviceToDevice, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log copy: ") + cudaGetErrorString(ce));
}

bool TierExperts::bus() const { return impl_->bus_on; }

void TierExperts::bus_pass(int rows, const void* exq, void* scratch, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_bus_take(p.wires, p.bell_dev, stream);
    kernels::native_expert_grouped(p.layout, p.wires.ptr, p.wires.start, p.wires.n_groups, p.wires.dst, p.wires.tok, kBusSlots,
                                   (int64_t) rows * p.k, exq, scratch, out, stream, kBusSlots / 2);
}

bool TierExperts::peer() const { return impl_->tier->peer() != nullptr; }

void TierExperts::ring_peer(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev,
             p.seq, stream, /*peer_only=*/true);
}

void TierExperts::merge_peer(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, p.out_dev, out, p.width, p.bell_dev, p.seq, stream);
}

void TierExperts::merge(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream, const void* warm,
                        size_t warm_bytes) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, tab(l), p.out_dev, out, p.width, p.bell_dev, p.seq, stream, warm, warm_bytes,
              p.direct_on && l < p.pd->layers() ? p.pd->link(l) : PeerLink{}, p.bus_on ? p.bus_pair_dev : nullptr);
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cs);   // a captured window records the event as its own node
    if (const cudaError_t ce = cudaEventRecordWithFlags(p.done_ev[(size_t) l], stream,
                                                        cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
        ce != cudaSuccess)
        p.fail(std::string("merge event: ") + cudaGetErrorString(ce));
}

void TierExperts::issue_copies() {
    Impl& p = *impl_;
    if (!p.off) return;
    // the window before's choices, read while this window runs (its own log lands after its kernels, end_window)
    if (std::string err; !p.learn(err)) p.fail(err);
    for (int l = 0; l < p.n_layers; ++l) {
        // (a move to a second card waits on the host for the merge: before the lock, as in ready)
        if (p.tier->visit_reads() && p.tier->peer() != nullptr) {
            bool far = false;
            {
                std::lock_guard<std::mutex> lk(p.tier_mu);
                far = p.tier->moving_far(l);
            }
            if (std::string err; far && !p.await_merge(l, err)) p.fail(err);
        }
        std::lock_guard<std::mutex> lk(p.tier_mu);
        p.tier->issue_after(l, p.done_ev[(size_t) l]);
    }
}

void TierExperts::tap(int l, int rows, const float* x, cudaStream_t stream) {
    Impl& p = *impl_;
    if (!p.rtap || l < 0 || l >= p.learn_layers || rows > p.rows_cap) return;
    cudaMemcpyAsync(p.tap_x_dev + (size_t) l * p.rows_cap * p.tap_in, x, (size_t) rows * p.tap_in * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream);
}

float* TierExperts::near_logits(int l, int rows) {
    Impl& p = *impl_;
    if (!p.near_z || rows > Impl::kNearRows || l < 0 || l >= p.learn_layers) return nullptr;
    return p.near_z + (size_t) l * Impl::kNearRows * (size_t) p.n_expert;
}

void TierExperts::end_window(int rows, cudaStream_t stream) {
    Impl& p = *impl_;
    if (!p.off) return;
    p.log_rows = rows;
    // (a window launched from its graph writes the logits as the one it was captured from: near_logits was asked then)
    p.near_log = p.near_z && rows <= Impl::kNearRows ? rows : 0;
    if (p.near_log > 0) {
        kernels::router_near(p.near_z, p.near_bias, p.learn_layers, Impl::kNearRows, rows, p.near_args, p.near_per, p.near_d, stream);
        cudaMemcpyAsync(p.near_h, p.near_d, (size_t) p.learn_layers * rows * p.n_expert, cudaMemcpyDeviceToHost, stream);
    }
    if (p.rtap)
        cudaMemcpyAsync(p.tap_x_h, p.tap_x_dev, (size_t) p.learn_layers * p.rows_cap * p.tap_in * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
    if (p.direct_on) {
        if (std::string e; !p.pd->settle(e)) p.fail(e);
        p.pd->end(stream);
        p.direct_on = false;
    }
    std::fill(p.row_kept.begin(), p.row_kept.end(), (uint8_t) 0);
    if (const cudaError_t ce = cudaMemcpyAsync(p.h_log, p.d_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
    if (const cudaError_t ce = cudaEventRecord(p.log_done, stream); ce != cudaSuccess)
        p.fail(std::string("choice log event: ") + cudaGetErrorString(ce));
}

void TierExperts::settle_rows(int row0, int kept) {
    Impl& p = *impl_;
    if (!p.off || p.log_rows <= 0) return;
    for (int r = row0; r < row0 + kept && r < p.log_rows; ++r) p.row_kept[(size_t) r] = 1;
}

bool TierExperts::prompt_begin(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    return p.ready(stream, err) && p.learn(err);
}

int64_t TierExperts::follow_ram() {
    Impl& p = *impl_;
    if (!p.off || !p.tier || !p.tier->visit_reads()) return -1;
    uint64_t avail = 0, floor = 0;
    (void) platform::ram_guard_level(&avail, &floor);
    std::lock_guard<std::mutex> lk(p.tier_mu);
    p.tier->follow_ram(avail, floor, std::chrono::duration_cast<std::chrono::milliseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch()).count());
    p.drop_evicted();
    return (int64_t) p.tier->visit_evicted().size();
}

bool TierExperts::failed(std::string& err) const {
    if (impl_->pd) {
        if (const int word = impl_->pd->lost(); word != 0) {
            const int layer = (word >> 8) - 1;   // the wait's number in the low byte, its layer plus one above it
            err = "mistral5: a wait for the second card gave up (wait " + std::to_string(word & 255) +
                  (layer >= 0 ? ", layer " + std::to_string(layer) : std::string()) + ")";
            return true;
        }
    }
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "mistral5: experts off the card: " + impl_->error;
    return true;
}

}  // namespace basalt::models::mistral5
