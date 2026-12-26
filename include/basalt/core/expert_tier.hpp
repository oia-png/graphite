// include/basalt/core/expert_tier.hpp - where the routed experts of a pack live while a token runs.
//
// An expert's home is a slot of the main card, a slot of a second card, the pinned RAM tier or the pack file mapped
// read-only (core::policy::Homes); the routing order deals them out at the start. With experts left in the file, the RAM tier
// is also a cache of it: a lookup reads the file experts it routes to into the places of the layer's least recently used
// pinned ones (FileReads), and the CPU computes them from there. The main card's other slots (shared
// core::ExpertCache storage) hold copies of pinned experts; its homes and copies share a per-layer LRU, and a home that
// loses its slot, on either card, goes to RAM, into the place of the expert taking the slot. The GPUs compute the experts they
// hold; the CPU pool computes the rest from RAM or the mapped file while the GPUs work, and the pinned experts it
// computed are copied into the main card's LRU on a side stream so the next token finds them there.
#pragma once
#include <algorithm>
#include <vector>

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_fingerprint.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/program/expert_spill.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/route_lossy.hpp"
#include "basalt/model/peer_hooks.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/core/file_reads.hpp"
#include "basalt/core/tier_policy.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <chrono>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

/// What a model tells the tier about its routed experts and the flags that size it.
struct ExpertTierSpec {
    /// One layer's experts: a blob is [gate | up | down] and the layers' blobs are laid out one expert after another from
    /// `offset` in the experts section.
    struct Layer {
        int gu_type = 0, d_type = 0;
        uint64_t offset = 0, blob_bytes = 0;
        float clamp = 0;          ///< the SwiGLU clamp of the layer's experts (0: none)
        float gate_softcap = 0;   ///< > 0: SiTU-GLU softcap on gate (cg * tanh(g/cg) * sigmoid(g))
        float up_softcap = 0;     ///< > 0: SiTU-GLU softcap on up (cu * tanh(u/cu))
        bool gelu = false;        ///< the GELU gate (tanh form) in place of the SwiGLU
        float relu2 = 0;          ///< > 0: gateless experts, blob [up | down], h = relu(c tanh(u / c))^2 with c = relu2
        /// v8: optional per-expert types, relative offsets inside the layer, and exact blob sizes. Empty for uniform.
        std::vector<int> expert_gu_type{}, expert_up_type{}, expert_d_type{};
        std::vector<uint64_t> expert_offset{}, expert_bytes{};
        bool has_per_expert() const { return !expert_bytes.empty(); }
    };
    std::string area;   ///< log area, "basalt <model>"
    std::string name;   ///< the model's name in refusals
    int n_layers = 0, n_expert = 0, top_k = 0;
    int n_embd = 0;     ///< width of an expert's input (the layer's input, or the latent a model projects it to)
    int n_ff = 0;       ///< width of an expert's hidden layer
    std::vector<Layer> layers;
    std::string path;           ///< the pack
    int fd = -1;                ///< a descriptor of it
    /// Closes `fd` and every other cached descriptor the model has of the pack: called by attach(), when the weights are
    /// in, if the visits read their file experts around the file cache (FileReads::reopen). Null: they stay open.
    std::function<void()> release_fd;
    FileRange range;            ///< the experts section
    /// The cards the load received: in gpu-mode peer the cards after the main one are the second cards, each holding a
    /// block of layers, dealt by model::PeerHooks.
    model::GpuCards gpus;
    int diag_tier_ram = -1, diag_tier_vram = -1;   ///< fixed experts per layer (-1: sized from free memory)
    bool diag_tier_frozen = false;
    int vram_reserve_mib = 0, peer_reserve_mib = 600;
    /// The bytes of a KV floor (--kv-pool full|N) held on the main card before the tier is sized, and of one conversation of
    /// the whole context there. Without a floor a conversation's caches map into the room the base placement leaves for them
    /// (Reserve::caches), so that placement counts the floor free up to one conversation and that room: a floor that fits
    /// leaves the homes or copies as without one, a larger one shrinks them by the rest. The prompt workspaces' room, the
    /// kernel modules' room and the VRAM reserve never count it, and the slots beside the base arena are sized from what
    /// the card has free with the floor held.
    uint64_t kv_floor_bytes = 0, kv_floor_one_conv = 0;
    /// Optional extra peer VRAM held free beside `peer_reserve_mib` for model-specific peer prefill buffers (capped at
    /// 10% of each peer card's free VRAM so small cards never lose their decode tier). 0: none.
    uint64_t peer_prefill_reserve_bytes = 0;
    std::vector<int> peer_reserves_mib;
    int peer_reserve_for(size_t peer) const {
        return peer < peer_reserves_mib.size() ? peer_reserves_mib[peer] : peer_reserve_mib;
    }
    int expert_cache = 0;
    uint64_t resident_budget = 0;
    /// Page-locked host memory the model's sessions take later (rows of a conversation before its window): the tier's own
    /// page-locked spans leave its room in the driver's budget, the spans past that are pageable.
    uint64_t pinned_beside = 0;
    int pool_workers = 0;
    kernels::cpu::PoolAffinity pool_affinity = kernels::cpu::PoolAffinity::All;
    bool pool_affinity_given = false;
    // When set, the tier joins this CPU expert pool instead of starting its own: with a layer split the two cards'
    // tiers share ONE pool (the machine's worker budget once), so both cards' CPU shares take turns on the same
    // workers rather than each holding half of them idle. Default null: every other model starts its own pool, unchanged.
    std::shared_ptr<kernels::cpu::ExpertPool> shared_pool;
    std::string expert_profile;   ///< the routing order of the experts (empty: the file's own)
    /// The profile's MoE layers and this tier's first layer in them, when the tier covers a slice of the layers the
    /// profile ranks (a `--gpu-mode split` card, or a model that leaves a ranked layer out): `load_rank` takes the
    /// tier's slice of the ranking (`core::build_expert_rank`). 0/0: the tier owns every layer the profile ranks.
    int profile_layers = 0;
    int profile_layer_lo = 0;
    /// The tier is one card's stage of a `--gpu-mode split`: it shares the machine's RAM room with the other stages in
    /// proportion to its layers (`core::policy::split_ram_share` of `profile_layers`), and with no budget given its
    /// file refills go around the file cache. Where the visits or the lookups are to read the file, its RAM places are
    /// that share too: a stage that took what RAM there is would leave the next one to map the file both read.
    bool split_stage = false;
    /// RAM this tier leaves for one the model opens after it on the same pack (a drafter's own layer), which has to find
    /// places for the picks of its widest lookup, or it maps the pack. Counts where the visits or the lookups read the file.
    uint64_t leave_ram = 0;
    /// CPU uses that earn a slot (policy::count_use) for every placement; 0: the repeat-miss rule with RAM holding all
    /// experts and kPromoteUses with the file's, the way the first model ran them.
    int admit_uses = 0;
    /// Copies (bus fetches and promotions) a window may claim per row; 0: 128 a window whatever its rows, the way the first
    /// model ran them. A window's rows route to mostly different experts, so a per-row budget keeps their admissions.
    int claims_per_row = 0;
    /// With victim_half_life: an admitted expert is promoted only when its lookup count is at least this much above its
    /// victim's (a promotion moves two experts' bytes through RAM, the victim out and the expert in, so swapping two
    /// experts about as hot costs more reads than it saves); 0: every admitted expert, the way the first model ran them.
    int admit_margin = 0;
    /// Tokens after which the lookup counts that pick the main card's victims halve; 0: the slot used longest ago gives way,
    /// the way the first model ran them. With N, the slot whose expert was looked up least lately gives way (every lookup
    /// counts, hits too, and the counts halve every N tokens), the one used longest ago among equals: an expert that recurs
    /// over hundreds of tokens keeps its slot through a run of experts that come once.
    int victim_half_life = 0;
    /// These three while the visits or the lookups read the file experts (visit_reads, lookup_reads in force); 0:
    /// admit_uses, victim_half_life and admit_margin there too.
    int visit_uses = 0, visit_half_life = 0, visit_margin = 0;
    /// With visit_reads and a card that holds copies only: an expert that leaves the card and has no RAM place takes one of
    /// its layer's, whose expert the card holds or was used longer ago than it, instead of being read from the file again.
    /// The place is one the driver knows, so the slot's bytes go there while the new expert's wait behind them. The experts
    /// that leave with a loan of the card's room take places too, of any layer (bring_home), and come back from them.
    bool card_back = false;
    /// Pinned buffers of one expert through which experts of RAM places the driver does not know go to the card (a host
    /// copy each, off the window's path); 0: only experts of places it knows are promoted.
    int card_stages = 0;
    /// The main card's copies per layer in these proportions (one weight per layer; core::policy::layer_slots spreads the
    /// same total), for a model whose layers miss at different rates. Empty: every layer the same, the way the first model
    /// ran them. Main card homes are always the same in every layer.
    std::vector<float> layer_weights;
    /// The first layers, whose experts lookups name; 0: all. The experts of the ones after them (a drafter's own block, whose
    /// experts count only while the card holds them) have no use to age by: they stay in the profile's order, and every loan of
    /// the card's room gives them their slots back.
    int lookup_layers = 0;
    /// The main card keeps its homes whatever room RAM has: for a model whose prompts stage the RAM experts on the card
    /// and never borrow its slots. False: where RAM is roomy the card holds copies only, which a long prompt borrows. (Where
    /// the visits or the lookups are to read the file, it holds copies whatever this says.)
    bool keep_homes = false;
    /// Bytes of each segment the base arena of copies is mapped in, so a prompt or the caches can borrow part of it
    /// (ExpertTier::lend) and the rest keep their experts; 0: one allocation, which only lend_all gives up.
    uint64_t lend_segment = 0;
    /// Per-tier device scratch blob slots reserved for non-evicting fetch() transfers of cold RAM misses (0: off,
    /// fetch() claims permanent LRU slots as before). When > 0, all pinned RAM misses are eligible for PCIe fetch:
    /// misses that satisfy admit_uses/admit_margin claim a permanent slot, while cold misses stage into scratch
    /// without evicting hot resident experts. Callers must call release_fetch(main) after consuming fetched experts.
    int fetch_scratch = 0;
    /// Unbuffered file reads in flight and the bytes of one (core::FileReads), 0: its defaults.
    int read_depth = 0;
    uint32_t read_piece = 0;
    uint32_t read_later = 0;   ///< ... and the bytes of the reads ahead of need in flight (FileReads::open)
    bool read_own = false;     ///< the visits read by themselves (FileReads' `driven`)
    /// A model whose lookups run a window late and whose visits compute the experts off the card on the host (a doorbell):
    /// the visits read their file experts into RAM places themselves (read_visit), the lookups read nothing, and the
    /// experts section is not mapped, so the reads go around the file cache, which then keeps no floor beside the tier.
    /// False: the lookups read the file experts they route to, and the section is mapped for the others (host_blob).
    /// In force only on one card that holds copies (a home changes places with RAM behind the window in flight, whose visits
    /// must not wait for that) and where a given RAM budget does not leave the file cache room for half of the experts
    /// outside it.
    /// Elsewhere the lookups read, and the settings of the visits' reads (read_piece, read_later, read_own) are not used.
    /// Where the card would hold homes beside experts in the file, it holds copies instead: an expert on the card is the
    /// first to give up its RAM place, so little is held twice.
    bool visit_reads = false;
    /// The same for a model that computes a layer right after its lookup: the lookup is the layer's visit. It reads the file
    /// experts among its picks into places of the one pool (Lookup::reading until await_reads); the host bytes of a lookup's
    /// picks stay where they are until the next lookup of any layer. In force where visit_reads would be, with a card that
    /// has memory of its own, and the places that take an expert of any layer outnumber the picks of the widest window; no
    /// window in flight may read the places from tables of its own. The model's prompts read their file experts through
    /// file_reads() or an ExpertSweep then, not through host_blob() or a ring (Host::set_ring is not asked).
    bool lookup_reads = false;
    /// With lookup_reads: the rows of the model's widest lookup, 0: kMaxRows. Its picks all need places at once, so with fewer
    /// rows the lookups read beside less RAM.
    int lookup_rows = 0;
    /// The experts one lookup may name, of `n_expert` a layer, where the lookups are to read the file's; 0: they are not.
    int lookup_picks(int n_expert) const;
    /// Sets either of the two and what goes with it, tuned for a model whose experts are mostly in the file and the same for
    /// every model: `lookups` for lookup_reads. `batch_rows`: the rows of its widest batch window (several conversations'
    /// rows count an expert once, so the card's use counts halve later). Each setting has its --exp flag, for an A/B.
    void read_file_experts(bool lookups, int batch_rows = 1);
    /// With visit_reads: the RAM places keep their experts' down matrices by hidden unit where the format and this CPU have
    /// that product (kernels::cpu::native_units_fit), which reads only the units whose hidden values are not zero, with the
    /// same bits. A file read or a card's copy fills a place with rows; the pool turns it while a later visit waits for its
    /// reads (turn_start), and a promotion turns the bytes back on their way to the card. No second card's experts.
    bool down_by_unit = false;
    /// With visit_reads and stamp_rows, or lookup_reads: every doubling of an expert's use count (halved every kKeepHalfLife
    /// tokens) keeps its RAM place this many tokens longer than its last use alone would; 0: the last use alone.
    int keep_use = 0;
    /// A/B: the file cache's floor stays beside a tier whose visits read around the cache.
    bool diag_keep_cache_floor = false;
    /// A/B: a visit's file experts take the places of its own layer's experts only, not of the one pool of every layer's.
    bool diag_layer_places = false;
    /// A/B: the RAM places of experts a card holds give way by recency like the others, not before them.
    bool diag_card_places = false;
    /// Tests: every promotion from RAM goes through a buffer (card_stages), as from a place the driver does not know.
    bool diag_stage_all = false;
    /// The RAM places of the layers from here on stay ordinary memory, as past the driver's budget (a test); -1: none.
    int diag_pageable_from = -1;
    /// The prompt path's host buffers, which are allocated before the RAM tier is sized beside them. Each is optional.
    struct Host {
        std::function<bool(std::string&)> open;                 ///< before the RAM tier is sized
        std::function<uint64_t()> bytes;                        ///< what `open` took
        std::function<bool(int, std::string&)> set_ring;        ///< the pinned ring of file reads, `ring_pieces` experts
        std::function<void()> ram_only;                         ///< no expert is left in the file
    } host;
    int ring_pieces = 0;
    uint64_t share_stride = 0;   ///< bytes between experts in a second card's prompt staging (the largest layer's)
    int share_max_tokens = 0;    ///< most tokens of a prompt chunk
    /// --route-tail-skip R and --route-prior LAMBDA (basalt/model/route_flags.hpp; 0 = off): the tier keeps the device
    /// table of the experts the GPUs hold that the model's decode windows route with (ExpertTier::publish_held).
    int route_tail_skip = 0;
    float route_prior = 0.0f;
};

// The word a model's weighted sum waits for on its own stream: armed with the value the sum was queued behind, the
// host writes it once the CPU pool's and any second card's rows landed - or on any way out of the block, so a stream
// never waits for good. The fence matters: what the host wrote before the word must be visible to the work queued
// behind it.
struct JoinWord {
    uint32_t* word = nullptr;
    uint32_t value = 0;
    bool armed = false;
    ~JoinWord() { raise(); }
    void raise() {
        if (!armed) return;
        std::atomic_thread_fence(std::memory_order_release);   // the rows before the word
        *(volatile uint32_t*) word = value;
        armed = false;
    }
};

/// The tier is the peer of every model that runs it (model/peer_hooks.hpp): each second card holds the second-card homes of
/// a block of layers and the prompt share of those layers.
class ExpertTier final : public model::PeerHooks {
public:
    static constexpr int kMaxK = 512;     ///< distinct experts one lookup holds (a window's rows times their routed experts, at most a layer's experts)
    static constexpr int kMaxWindow = 8;  ///< rows a Use names (start_cpu_rows / fetch_rows take wider windows)
    static constexpr int kMaxRows = 64;   ///< rows of the widest window the CPU's share quantizes

    /// The tier lookup of one layer's routed experts.
    struct Lookup {
        int k = 0;
        const uint8_t* dev[kMaxK] = {};    ///< device blob of an expert the VRAM tier holds, else null
        const uint8_t* peer[kMaxK] = {};   ///< device blob of an expert the second card holds or fetched, else null
        const uint8_t* host[kMaxK] = {};   ///< host blob of the others (and of those the second card fetched)
        int experts[kMaxK] = {};
        bool again[kMaxK] = {};            ///< a miss that repeats one from the last kPromoteWindow tokens
        bool fetched[kMaxK] = {};          ///< `dev` or `peer` is being copied in by `fetch`
        bool reading[kMaxK] = {};          ///<  is a RAM place a file read is filling (await_reads)
        bool dropped[kMaxK] = {};          ///< id -1: --route-tail-skip dropped the entry; nothing computes it
    };

    /// The window rows that use one looked-up expert: row i of token tok[i] is `row[i]` of the output rows.
    struct Use {
        int nt = 0;
        int tok[kMaxWindow] = {};
        int row[kMaxWindow] = {};
    };

    /// Which of a wide window's missed experts go over the bus (a row-aware split, model-independent). Missed expert i has
    /// `rows[i]` window rows; `copyable[i]` says its blob can be copied (pinned). The pool takes about as long for a missed
    /// expert whatever its rows (it streams the weights: `cpu_us`), the bus takes the blob's bytes over the link (`bus_us`),
    /// so both finish together when the bus has the share cpu_us / (cpu_us + bus_us) of the misses, counted in groups (all of
    /// them with `all_bus`). The experts with the MOST rows go first: their weights cross once and the card computes all their rows.
    /// An expert of more rows than `group_rows` is several groups of one blob; `groups_cap` bounds the groups the bus
    /// takes (the staging blobs). Sets `to_bus[i]`; returns the groups used.
    static int bus_by_rows(const int* rows, const uint8_t* copyable, int n, double cpu_us, double bus_us, bool all_bus,
                           int group_rows, int groups_cap, uint8_t* to_bus);

    explicit ExpertTier(ExpertTierSpec spec);
    ~ExpertTier();
    ExpertTier(const ExpertTier&) = delete;
    ExpertTier& operator=(const ExpertTier&) = delete;

    /// Main card bytes each arrangement leaves free.
    struct Reserve {
        uint64_t copies = 0;       ///< beside slots that are all copies, which a long prompt borrows
        uint64_t homes = 0;        ///< beside homes, which stay through a prompt at the full context
        /// ... and this much more for each expert a layer leaves off the main card (a keep_homes prompt's staging of it), so
        /// the homes and the staging's room come from one reading of the free memory
        uint64_t per_off = 0;
        uint64_t beside_homes = 0; ///< beside homes and the copies next to them, where a short prompt's workspaces fit
        uint64_t modules = 0;      ///< ... until a first token has loaded the kernel modules
        /// Of `copies` and `homes`, the caches of one whole-context conversation, which grow into that room: what a KV floor
        /// held before the tier stands for (0: the reserves are workspaces alone and the caches grow into the tier's slots).
        uint64_t caches = 0;
    };
    /// The free device memory open() needs on the main card for its least placement: a copy for each of a token's routed
    /// experts in every layer beside `reserve.copies` and the VRAM reserve (more room never opens fewer). What a KV floor held
    /// before the tier opens leaves it (core::kv_floor_room).
    static uint64_t least_free(const ExpertTierSpec& spec, const Reserve& reserve);
    /// Sizes the tiers and queues their experts' reads in `reads` (the start's one pass places them). `h_rows`: the mapped
    /// rows a second card shares with the CPU pool.
    bool open(const Reserve& reserve, float* h_rows, core::LoadPlan& reads, std::string& err);
    /// Once the experts have landed: the RAM tier pinned, the main card's copies seeded, and the slots beside the base arena
    /// planned once (an exact --expert-cache that does not fit stops the start here) and opened.
    bool attach(std::string& err);

    /// The tier's size is planned once, at the start (`attach`); nothing reads the free VRAM afterwards. A prompt
    /// borrows slots inside that total and gives the same number back.
    ///
    /// Gives the VRAM slots that the prompt path's workspaces occupy back to the driver (call before they are
    /// allocated); `grow` opens the planned slots beside the base arena again once they are free, with the experts a
    /// shrink or lend took off the card (most recently used first) and then the profile's ranked ones.
    void shrink();
    void grow();
    /// Splits `grow` into async open/enqueue and final stream sync so multi-card callers can overlap cards.
    void grow_start();
    bool grow_finish();
    /// A long prompt streams every expert to the main card and needs the card for its chunks: the slots that are
    /// copies go back whole, and reclaim() opens the same number again (an error if the card cannot hold them any
    /// more): empty, or with `restore` holding the experts the lend took off the card, the most recently used first,
    /// copied before it returns. Homes stay.
    void lend_all();
    /// On failure no_room distinguishes a lend that can safely stay out from a query, allocation or restore error.
    bool reclaim(std::string& err, bool restore = false, bool* no_room = nullptr);
    /// Whether lend() can give up part of the base arena (ExpertTierSpec::lend_segment, copies, a segmented arena).
    bool partial_lend() const { return !live_.empty(); }
    /// Leaves `bytes` device bytes free above the floor by giving up the fewest slots: the ones beside the base arena,
    /// then each layer's last base slots in proportion to its share (the arena's tail holds every layer's last ones).
    /// First the most recently used experts of each layer move into the slots it keeps. False, with nothing given up,
    /// when all of them would not free that much (or without partial_lend). reclaim() maps them again (refilled with restore).
    bool lend(uint64_t bytes);
    /// An explicit new --vram-reserve-mib (`mib` < 0: the start's): the one time the size is planned again after the
    /// start. The slots that fit above the new reserve are opened; the response reports them.
    bool replan(int64_t mib, std::string& err);
    /// Main card bytes the tier, the caches and the prompt path leave free: --vram-reserve-mib, or `mib` once set
    /// (`mib` < 0: back to the start's). The arena is not resized here.
    void set_free_floor(int64_t mib);
    /// The bytes beyond `free_bytes` (the card's free memory) that the slots a shrink, a lend or a cache's grow closed
    /// need to open again (reclaim, then grow) above the floor; 0 when every planned slot is open.
    uint64_t closed_wanted(uint64_t free_bytes) const;
    /// `bytes` of the planned slots' room the model holds itself for now (0: none): reclaim() opens what fits beside them, and
    /// neither it nor closed_wanted() misses the rest.
    void model_holds(uint64_t bytes) { model_holds_ = bytes; }
    uint64_t free_floor() const { return free_floor_; }
    /// --diag-tier-frozen: the start's placement holds, so a cache that grows never takes the tier's slots.
    bool frozen() const { return s_.diag_tier_frozen; }

    /// Called before each token or window. The copies queued during the previous one (promotions, second card exchanges)
    /// land layer by layer: each before its layer's next lookup (`pump`), so what a lookup finds depends only on the
    /// routing history, as if every copy had landed at the window's start.
    void begin_token(int n_tokens = 1);
    /// A prompt starts, which may change the topic: the use counts that pick the main card's victims start again (with
    /// ExpertTierSpec::victim_half_life; the slots keep their experts).
    void forget_use();
    /// Looks up `ids[0..k)` of `layer` and stamps them as used; `layer`'s queued copies land first. The file experts
    /// among them start reading into the RAM tier (`reading`). An id of -1 (route_tail_skip dropped it) is `dropped`: no
    /// source, no stamp, and fetch, promote and the CPU's share pass it by.
    bool lookup(int layer, const int32_t* ids, int k, Lookup& lk, std::string& err);
    /// What an expert's uses have left on it: its last one, how often it was used until when, and the age that gives.
    struct Recency {
        uint64_t last = 0;
        core::policy::UseWorth::Mark uses;
        bool operator==(const Recency&) const = default;
    };
    /// ... of `n` experts of a layer before its lookup, for stamp_rows to give back.
    void stamps_of(int layer, const int32_t* experts, int n, Recency* out) const;
    /// After the layer's lookup of the window's experts `seen` (their uses before it: `before`): an expert's recency is
    /// the last of the `keep`-marked rows of `ids` ([rows][k]) that chose it, and unchanged when none did, so it follows
    /// the order of the rows kept and not how they were grouped into windows. What the lookup itself counted
    /// (lookup_reads) is taken back: each kept row counts once.
    void stamp_rows(int layer, const int32_t* ids, int rows, int k, const uint8_t* keep, const int32_t* seen, int n_seen,
                    const Recency* before);
    /// The reads the last lookup or read_visit started have landed.
    bool await_reads(std::string& err);
    /// Of the last read_visit's `want` (landed[i] for want[i], 0 at first): waits until one that has a place and is not
    /// marked yet is there whole, or all of them with `all`, and marks those that are, so a visit computes the experts
    /// that landed while the drive reads the others. The count marked now, 0 when none was left to wait for; -1 (with
    /// `err`) when one could not be read. Called by the thread that visits, without holding up other tier calls.
    int await_visit(uint8_t* landed, bool all, std::string& err);
    /// The last read_visit is over and its caller has heard of its end: a read it lost is not told of again.
    void forget_visit();
    /// The visit's reads go out now, where the visits read by themselves (Spec::read_own): once the pool has its batch.
    void drive_reads() { reads_.drive(); }
    /// A visit's host bytes, with ExpertTierSpec::visit_reads: of `n` experts of `layer` the visit computes on the host,
    /// want[i] in a RAM place gets that place in host[i]; one only the file holds takes a free place, else the place of an
    /// expert a card holds, else the least recently used RAM expert's, of any layer (the places are one pool), never one
    /// among `in_use` (the visit's experts) or one a copy reads; its read goes out at once (await_reads waits for them).
    /// host[i] is null when no place may be taken (the visit's experts hold the rest): a later call, once those are
    /// computed, gives one. The reads started; visit_evicted() lists the experts whose places they took.
    int read_visit(int layer, const int32_t* want, int n, const int32_t* in_use, int n_use, const uint8_t** host);
    /// Reads ahead, with visit_reads: the experts of `layer` among `ids` that only the file holds take places as a
    /// visit's do (never one of `in_use`, the experts of `use_layer` a visit computes now, nor one a read is still filling)
    /// and their reads queue behind the visits' (core::FileReads' later lane). A visit that needs one of them waits for
    /// that read alone (read_visit hurries it); visit_evicted() lists the experts whose places they took. The count queued.
    int read_ahead(int layer, const int32_t* ids, int n, int use_layer, const int32_t* in_use, int n_use);
    /// A visit of `layer` that computes `want` on the host begins, before its read_visit: host[i] gets want[i]'s place
    /// when its bytes are there (a read ahead filled it since the model last wrote its view of the places), else null; the
    /// layer's other reads ahead that have not started are taken back and their places are free again.
    void take_ahead(int layer, const int32_t* want, int n, const uint8_t** host);
    /// The RAM places follow what other programs leave, with visit_reads: at a guard's reading `avail` near its `floor` the
    /// least recently used ones that are not pinned for the card go back to the system, their experts to the file, and
    /// they are taken again once there has been room for a while (platform::ElasticRam). The visits do this by themselves;
    /// a model at rest calls it, no visit running. visit_evicted() lists the experts whose places went.
    void follow_ram(uint64_t avail, uint64_t floor, int64_t now_ms);
    /// ... at the guard's reading of this moment, as if the `wanted` bytes the caller is about to take were gone already. The
    /// experts whose places went, -1 without visit_reads: what a model of one tier answers in ModelSession::follow_ram.
    int64_t follow_ram(uint64_t wanted = 0);
    /// Whether follow_ram would give places back at this moment. A prompt whose copies out of the places run beside its layers
    /// asks this between two of them, and only then ends those copies and calls it.
    bool ram_short() const;
    /// The tiers of one pack were opened on the caller's descriptor `fd` (Spec::fd, with no release_fd) and have attached:
    /// once each of them that leaves experts in the file reads those around the file cache, `fd` is closed (-1) and their
    /// reads open the file again (FileReads::reopen). Kept, with false, while one of them does not, or none leaves any.
    static bool release_shared_fd(const std::vector<ExpertTier*>& tiers, int& fd);
    /// The RAM places given back now.
    int64_t places_shut() const { return (int64_t) shut_.size(); }
    /// Whether the RAM places keep down matrices by hidden unit (ExpertTierSpec::down_by_unit in effect). Then a visit asks
    /// for the tiles of the place its blob is in (ExpertJobMulti::units), as they are for the whole visit: only its own
    /// turn_start changes them.
    bool by_units() const { return units_ != nullptr; }
    int32_t place_of(int layer, int e) const { return ram_idx_[(size_t) layer * n_expert_ + (size_t) e]; }
    uint32_t place_units(int32_t place) const { return units_[(size_t) place].load(std::memory_order_acquire); }
    bool place_turned(int32_t place) const { return place_units(place) == units_full_; }
    /// After `layer`'s lookup: how near the router came to its other experts (ages[e]: that many tokens ago counts as the last
    /// use, 0 and 255 say nothing). Their RAM places stay by that age; the card's copies follow the lookups alone.
    void near_misses(int layer, const uint8_t* ages);
    /// The thread that visits: expert `o` (layer * n_expert + e) was computed from rows, its place is worth turning.
    void turn_later(int32_t o);
    /// ... and while its visit waits for reads and the pool has no batch, the workers turn such places until turn_stop.
    /// turn_start is a tier call like the others (one at a time); turn_stop is not: other calls leave those places alone.
    /// False, with nothing to stop, when no place is to be turned.
    bool turn_start();
    /// ... and where nothing is read, a visit without a batch running has the pool turn one of them, whole.
    void turn_one();
    void turn_stop();
    /// Every RAM place turned at once by the whole pool, no window in flight.
    void turn_all();
    /// (layer, e)'s host bytes as the pack has them, whatever its place's layout; false when no place holds it.
    bool read_host(int layer, int e, uint8_t* out) const;
    /// The down matrix in the blobs of `layer`'s experts, `n_out` rows of `n_ff` values: the only bytes whose order depends on
    /// the place's layout.
    struct DownPart {
        uint64_t off = 0, bytes = 0;
        int n_ff = 0, n_out = 0;
    };
    DownPart down_part(int layer) const;
    /// The bytes of the copies the last promotions claimed go into their buffers (card_stages). The thread that promotes
    /// may call it without holding up the tier's other callers: until the copies are out nothing else changes those places.
    void fill_stages();
    /// What a read ahead of `layer` should take, at most `max` into `out`: its experts with no RAM place and no card
    /// slot, the last token's first, then the most looked up. The count.
    int predict_reads(int layer, int max, int32_t* out) const;
    /// Whether (layer, e)'s RAM place is still being filled by a read.
    bool reading_out(int layer, int e) const;
    /// The experts (layer * n_expert + e) whose RAM places the last read_visit took: a model that keeps a view of the
    /// places drops theirs (they are in the file again).
    const std::vector<int32_t>& visit_evicted() const { return evicted_; }
    /// Whether the visits, or the lookups as visits, read the file experts (ExpertTierSpec::visit_reads or lookup_reads with
    /// experts in the file and RAM places): the experts section is not mapped, host_blob knows the RAM places alone.
    bool visit_reads() const { return visit_; }
    /// The first layers, whose experts lookups name (ExpertTierSpec::lookup_layers).
    int lookup_layers() const { return s_.lookup_layers > 0 && s_.lookup_layers < n_layers_ ? s_.lookup_layers : n_layers_; }
    /// Whether it is the lookups (ExpertTierSpec::lookup_reads in force).
    bool lookups_read() const { return lookups_read_; }
    /// Whether some layer's experts have formats of their own (fmt() is one a layer).
    bool mixed_formats() const { return !fmt_at_.empty(); }
    /// The bytes between two tokens' activations (kernels::cpu::native_quant_act), enough for every format of the tier.
    size_t act_stride() const { return act_stride_; }
    /// The deepest layer with a copy claimed and not landed, -1 for none; with `far`, whether `layer` has a move to its
    /// second card under way. A copy waits for its layer's part of the window in flight, and so do settle(), land() and
    /// issue_after() that wait for it on the host: a caller whose lock that part needs waits for the part first, unlocked.
    int deepest_moving() const;
    bool moving_far(int layer) const;
    /// The CPU's share: the experts of `lk` without a device blob, over the activation `x` (n_embd floats, host).
    /// Row i of `rows` (n_embd floats each) gets expert i's output. Started here, it runs on the pool's workers while
    /// the caller launches the GPUs' shares; finish_cpu joins it. `lk` and `rows` stay as they are until then.
    /// `reading` picks the experts being read instead of the others: they start once finish_cpu and await_reads returned.
    void start_cpu(int layer, const float* x, const Lookup& lk, float* rows, bool reading = false);
    /// The same over a window: `x` holds a row per token and each expert i runs over the rows `use[i]` names, into those
    /// rows of `rows`.
    void start_cpu_window(int layer, const float* x, const Lookup& lk, const Use* use, float* rows, bool reading = false);
    /// The same over a window of up to kMaxRows rows: expert i runs over the entries [start[i], start[i + 1]), entry j being
    /// token tok[j]'s row and output row row[j]. An expert of more rows than a CPU job takes is several jobs of one blob.
    void start_cpu_rows(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row, float* rows,
                        bool reading = false);
    void finish_cpu();
    /// The promotions' copies, and the second card's exchanges, wait for the bus to idle: mark_gap notes the point of
    /// `main` (a layer's sum) they start behind, and pump issues up to `pieces` promotion pieces there (and at most
    /// core::policy::kPeerGapPieces exchange pieces on the second card's bus), after the next launches went out (the next
    /// layer's head; at the window's end, its output), so they do not take the host memory's bandwidth from the CPU's
    /// share and the bus copies of a layer's misses. A copy queued after them on another stream (a layer's bus fetch)
    /// waits for one piece at most. With `layer` >= 0 (called before the layer's lookup) that layer's queued copies first
    /// go out whole and land.
    void mark_gap(cudaStream_t main);
    void pump(int layer, int pieces);
    /// `layer`'s queued copies (promotions, second card moves) go out whole once `ev` (an event of any card) is reached:
    /// a model whose windows read the places from tables of their own, which keep the experts where they were until
    /// the copies land, issues them behind the layer's experts in the next window and lands them (settle) after it.
    void issue_after(int layer, cudaEvent_t ev);
    static constexpr int kAllPieces = 1 << 20;
    /// Starts the bus copy of the pinned misses of `lk` beyond the CPU's half (core::policy::bus_count) into the VRAM tier; those
    /// experts get a device blob in `lk`, marked `fetched`, so the GPU computes them while the CPU does the rest. With a
    /// second card, core::policy::peer_bus_count of them cross its own link into its scratch slots instead (`peer`, marked
    /// `fetched`); their VRAM tier copies follow off the token path. How many the main card's link started; `await_fetch`
    /// makes `main` wait for them.
    int fetch(int layer, Lookup& lk, const Use* use = nullptr);
    /// fetch over a window of up to kMaxRows rows: expert i has the rows [start[i], start[i + 1]) of the window's entries.
    int fetch_rows(int layer, Lookup& lk, const int* start);
    void await_fetch(cudaStream_t main);
    /// Marks the point on `main` after which the last fetch()'s non-evicting scratch slots may be overwritten by a
    /// subsequent layer's fetch(). No-op when fetch_scratch is 0 or the last fetch used no scratch slot.
    void release_fetch(cudaStream_t main);
    /// Queues the pinned misses the CPU computed that missed before within kPromoteWindow tokens for a copy into the
    /// VRAM tier (side stream, off the token path, in pieces).
    void promote(int layer, const Lookup& lk);
    /// A copy a running window claims for itself and the windows after it (a doorbell's bus copies): `e` of `layer` takes
    /// the slot that gives way first among those no copy fills and whose expert is not in `in_use` (the window's experts
    /// of the layer, whose slots its tables may still read). Its whole copy from `src` (through `stage`, pinned host
    /// memory of the blob's bytes, when `src` is not registered with the card) goes out on `stream` at once and lands for
    /// the next window as a promotion's does (the layer's next lookup or settle). The slot's device address, for the window
    /// to compute `e` from once the copy is done; the slot of an `e` a copy landed since the window's tables were written;
    /// null when no slot may give way, the window's claims are spent or a copy of `e` is under way.
    const uint8_t* claim_now(int layer, int e, const uint8_t* src, uint8_t* stage, cudaStream_t stream, const int32_t* in_use,
                             int n_use);

    /// The copies under way land: every expert is in its place. A prompt reads the places, so it comes first.
    void settle();
    /// Where a resident copy of (layer, e) lives: a main card slot, a second card slot or the pinned RAM tier; all null
    /// when only the file has it. Read-only: no stamp, no promotion.
    struct Source {
        const uint8_t* dev = nullptr;
        const uint8_t* peer = nullptr;
        const uint8_t* pinned = nullptr;
    };
    Source locate(int layer, int e) const;
    /// The host bytes of (layer, e): its pinned RAM place, else the mapped file when the file holds experts; null when
    /// neither has it (it is on a card).
    const uint8_t* host_blob(int layer, int e) const;
    /// The pinned RAM bytes of (layer, e) when it is page-locked in host RAM (even if also resident on main VRAM), else null.
    const uint8_t* pinned_blob(int layer, int e) const;
    /// Whether `layer`'s RAM places are registered with the driver: a copy from them runs on the copy engine alone (an
    /// unregistered place, pageable, is copied by the host through the driver's staging).
    bool ram_registered(int layer) const { return cuda_pinned(layer); }
    /// Whether (layer, e)'s RAM place is registered with the driver: with the visits' one pool of places an expert's place
    /// may be in another layer's span.
    bool ram_registered(int layer, int e) const;
    /// The absolute file offset of (layer, e)'s blob.
    uint64_t file_offset(int layer, int e) const { return blob_off_at(layer, e); }
    /// Whether the tier maps the experts section: other readers of the file then go through the file cache (NTFS runs the
    /// unbuffered reads of a mapped file one at a time), else around it.
    bool file_mapped() const { return file_.data() != nullptr; }
    /// The first second card (null without any): for "is there a second card" questions; per-layer work takes peer_for.
    core::PeerExperts* peer() const { return peers_.empty() ? nullptr : peers_[0].get(); }
    /// The second card that holds `layer`'s second-card homes (each card owns a block of layers), or null.
    core::PeerExperts* peer_for(int layer) const {
        return peers_.empty() ? nullptr : peers_[(size_t) layer_card_[(size_t) layer]].get();
    }
    /// Every second card, in block order (for work each card does once, such as loading kernel modules).
    const std::vector<std::unique_ptr<core::PeerExperts>>& peers() const { return peers_; }
    /// Index into `peers()` for `layer`, or -1 without peers.
    int peer_card_index(int layer) const { return peers_.empty() ? -1 : layer_card_[(size_t) layer]; }
    /// Measured PCIe/SM rates for `layer`'s peer card, or null when no peer owns `layer`.
    const prefill::ShareRates* share_rates_for(int layer) const {
        return (size_t) layer < rates_.size() ? &rates_[(size_t) layer] : nullptr;
    }
    /// VRAM to keep free on the zero-based peer in peers().
    uint64_t peer_reserve_bytes(size_t peer) const { return (uint64_t) s_.peer_reserve_for(peer) << 20; }
    /// Number of peer homes per layer (0 without peers) and whether v8 compact per-expert peer slots are active.
    int peer_homes() const { return homes_.peer; }
    /// Main card homes per layer (the same in every layer).
    int main_card_homes() const { return homes_.main; }
    /// The tables `locate` and `host_blob` answer from: each [layer * n_expert + e]'s card slot (or -1) and pinned RAM slot
    /// (or -1), and whether the tier failed. A model that keeps its own view of the places compares them with the copy
    /// it took when it last rebuilt that view.
    const std::vector<int32_t>& residency_table() const { return res_; }
    const std::vector<int32_t>& ram_table() const { return ram_idx_; }
    bool tier_failed() const { return tier_failed_; }
    /// How many times slots were allocated on the main card. After one more time (grow, reclaim, a new reserve) an expert may
    /// be back in the slot of the same number at another address, which the tables above do not show.
    uint64_t slot_arenas() const { return slot_arenas_; }
    bool peer_compact() const { return peer_compact_; }
    /// The first second card's share of a prompt chunk's experts; null without a second card.
    prefill::PeerShare* peer_share() const { return shares_.empty() ? nullptr : shares_[0].get(); }
    /// The share of `layer`'s prompt experts, opened on peer_for(layer)'s card; null without a second card.
    prefill::PeerShare* share_for(int layer) const {
        return shares_.empty() ? nullptr : shares_[(size_t) layer_card_[(size_t) layer]].get();
    }
    /// Releases any temporary peer-side prompt reduction buffers across all second cards.
    void release_peer_reduce();
    /// Of a prompt layer's experts in pinned RAM (`ram_rows`, in the order the second card takes them), how many the second
    /// card computes beside its own experts' `peer_rows`, against the main card's `main_rows` and bus bytes `main_bytes`, at
    /// the layer's prices (prefill::peer_take). In a ringed chunk of `tokens` rows the main card's link reads ahead while
    /// the layer's attention runs, `pre_route_cycles` main card SM-cycles a row.
    int peer_take(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                  int tokens, double pre_route_cycles) const;
    kernels::cpu::ExpertPool* pool() const { return pool_.get(); }
    /// What a sweep over a prompt's experts reads the tier by (core::ExpertSweep): a layer's experts, the bytes of one, the
    /// reader of the file (open while the visits read by it).
    int experts_per_layer() const { return n_expert_; }
    int layers() const { return n_layers_; }
    uint64_t expert_bytes(int layer, int e) const { return blob_bytes_at(layer, e); }
    core::FileReads& file_reads() { return reads_; }
    /// The pool itself, shared: a second tier opens with ExpertTierSpec::shared_pool set to this and joins it (the
    /// split's two cards run one CPU worker budget).
    const std::shared_ptr<kernels::cpu::ExpertPool>& pool_shared() const { return pool_; }
    const kernels::cpu::NativeFmt& fmt(int layer) const { return fmt_[(size_t) layer]; }
    /// --expert-fingerprints: every expert's row fingerprints (core/expert_fingerprint.hpp), empty when off.
    const ExpertFingerprints& fingerprints() const { return fp_; }

    /// The VRAM slots open now, every layer's.
    int64_t slots() const { return live_base() + (int64_t) n_layers_ * ext_per_layer_; }
    /// The experts the GPUs hold now: the main card's (the caller's device) and each second card's slots and the VRAM their
    /// slots take; and the slots' sum, what the engine reports as its expert slots.
    struct CardSlots { int device = 0; int64_t slots = 0; uint64_t bytes = 0; };
    std::vector<CardSlots> slots_by_card() const;
    int64_t gpu_slots() const;
    /// The bytes of the pinned RAM tier's places, every layer's.
    uint64_t ram_bytes() const;

    /// The lossy routing flags (ExpertTierSpec::route_*) this tier applies: 0 when off, or when every expert is held by a
    /// GPU (attach switches them off then, as nothing would be skipped and a bonus for every expert changes a biased choice).
    int route_tail_skip() const { return route_tail_skip_; }
    float route_prior() const { return route_prior_; }
    bool route_lossy() const { return route_tail_skip_ > 0 || route_prior_ > 0.0f; }
    /// A decode window starts: the device table of the experts the GPUs hold now (a main card or second card slot) goes
    /// out on `stream` for the window's routers, the layers that changed since the last window. Copies that land during
    /// the window count from the next one. Only with route_lossy().
    void publish_held(cudaStream_t stream);
    /// `layer`'s held table as the routing kernels read it (empty without route_lossy()).
    kernels::ResidentTabs held_tabs(int layer) const;
    /// The tail skip's counters (basalt/kernels/route_lossy.hpp), device; null without route_lossy().
    unsigned long long* route_counts() const { return route_counts_; }
    /// n_embd zeros on the main card: the output row of a dropped entry.
    const float* zero_row() const { return zero_row_; }

    void report(const char* tag) const;
    /// Diagnostics (--exp tier-verify=1, as the tier closes): every expert's bytes in its RAM place and in its card slot
    /// against the pack's, read again.
    void verify();
    /// The routed experts so far: hits of the main card's slots, those plus the CPU's, a bus copy's or the second card's.
    int64_t hits() const { return hits_; }
    int64_t lookups() const { return hits_ + cpu_; }
    int64_t offloaded() const { return fetched_ + peer_hits_; }
    /// Of the CPU's, those read from the file.
    int64_t file_lookups() const { return file_hits_; }
    /// True when every expert of every layer in this tier currently resides on the main card.
    bool all_on_main() const;
    /// The experts only the file holds.
    program::ExpertSpill spill() const;
    /// The tier's pairs (layer-major) with each one's home (core::ExpertHome) and its lookups since the last call (the first
    /// call starts counting them): what core::tier_map joins over a session's tiers into the server's one map.
    void expert_pairs(std::vector<uint8_t>& pair_home, std::vector<uint32_t>& lookups);

private:
    bool plan_ext(std::string& err);
    bool reopen_base(int64_t n, std::string& err);
    /// A slot's copy on its way. `out` >= 0: the home it replaces is on its way to RAM place `place`.
    struct Pending {
        int layer, expert, slot, event;
        int out = -1, place = -1;   ///< the expert that leaves the slot for a RAM place, and the place
        int stage = -1;             ///< the buffer the copy reads (card_stages)
    };
    /// A promotion whose copies wait for an idle bus: the home's bytes out to `home_to` (on the out stream), then `src`
    /// into `dst` once they are out.
    struct Queued {
        Pending p;
        uint8_t* dst;
        const uint8_t* src;
        uint8_t* home_to;
        uint64_t bytes, home_bytes, off = 0, home_off = 0;
    };
    /// `in` on its way into the second card's `slot`, its pieces waiting for an idle bus; `out`, which held it, on its
    /// way to RAM place `place`: the slot's bytes out to `to` first, then `from` in.
    struct PeerMove {
        int layer, in, out, slot, place;
        uint8_t* to;
        const uint8_t* from;
        uint64_t in_bytes, out_bytes, out_off = 0, in_off = 0;
        int64_t in_mark = -1;   ///< the second card's mark behind its last piece
    };
    /// Issues what is left of `layer`'s queued copies (>= 0), then up to `pieces` pieces of the others, oldest first:
    /// the main card's and the second card's.
    void issue(int layer, int pieces);
    void issue_peer(int layer, int pieces);
    /// The copies queued for `layer` (or every layer) land: the experts take their places.
    void land(int layer);
    void land_all();
    void apply(const Pending& p);
    void apply(const PeerMove& m);
    /// A layer split's stage: each stage opens a tier of its own on the card that runs its layers.
    bool split_stage() const { return s_.split_stage && peers_.empty(); }
    bool load_ram(core::LoadPlan& reads, std::string& err);
    bool land_ram(std::string& err);
    bool open_share(size_t card, std::string& err);
    void fill_share_rates();
    // model::PeerHooks: each second card's plain slots and prompt share, the blocks dealt by the rooms they leave
    bool peer_card(size_t card, int device, std::string& err) override;
    uint64_t peer_room(size_t card) const override;
    model::PeerSpec peer_spec() const override;
    bool peer_place(const model::PeerPlacement& p, std::string& err) override;
    std::string peer_main() const override;
    float* peer_rows_ = nullptr;            ///< the mapped rows the second cards share with the CPU pool, while open() runs
    int main_homes_ = 0;                    ///< the homes the main card can hold, while open() runs
    int ranked(int layer, int r) const;
    bool load_rank(std::string& err);
    /// `n` copies in each layer, or with `base_shares` each layer's base arena share (base_n).
    bool seed_copies(int64_t n, bool base_shares = false);
    void seed_copies_enqueue(int64_t n, bool base_shares);
    /// [layer] the experts a shrink, lend or lend_all took off the card that no restore has put back, the most recently used
    /// first; `recall` adds the owners of slots [lo, lo + n) of `layer` (call before they are cleared).
    std::vector<std::vector<int32_t>> recall_;
    void recall(int layer, int64_t lo, int64_t n);
    void recall(int layer, const std::vector<int32_t>& experts);
    bool recalled() const;
    /// Fills each layer's empty slots with its recall_ experts, then with `ranked_too` the profile's order, and waits for
    /// the copies (a placement the next lookup sees whatever the timing).
    bool restore(bool ranked_too);
    void restore_enqueue(bool ranked_too);
    bool bulk_place(int layer, int e);
    bool bulk_copy(int layer, int e, int32_t slot);
    bool base_ready();
    bool finish_bulk();
    bool pinned(int layer, int e) const { return ram_idx_[(size_t) layer * n_expert_ + e] >= 0; }
    bool cuda_pinned(int layer) const {
        return layer >= 0 && (size_t) layer < ram_pins_.size() && ram_pins_[(size_t) layer].registered_bytes > 0;
    }
    /// Whether `layer` carries per-expert formats/sizes (from ExpertTierSpec::Layer or global expert_layout).
    bool has_per_expert(int layer) const;
    /// The layer's exact expert bytes: the sum of a v8 layer's per-expert sizes, else the slot size times the count.
    uint64_t layer_bytes(int layer) const;
    /// The blob's exact bytes, relative offset inside the layer, and absolute offset in the pack file.
    uint64_t blob_bytes_at(int layer, int e) const;
    uint64_t blob_rel_off_at(int layer, int e) const;
    uint64_t blob_off_at(int layer, int e) const;
    /// Pointer to expert `e`'s pinned RAM bytes in `layer` (compact offset or slot-strided place).
    uint8_t* ram_ptr(int layer, int e) const;
    /// v8: the CPU share of a per-expert layer, in jobs grouped by their format (the uniform path above stays untouched).
    /// `start` null: one entry per expert, token 0, output row i; else entries [start[i], start[i + 1)).
    void cpu_start_grouped(int layer, const float* x, const Lookup& lk, const int* start, const int* tok, const int* row,
                           float* rows, bool reading);
    /// Gives the file experts of `ids` the RAM places of the layer's least recently used pinned experts outside `ids`
    /// and starts reading them there; `reading[i]` marks those of `ids`.
    bool read_misses(int layer, const int32_t* ids, int k, bool* reading, std::string& err);
    /// With lookup_reads: the picks of the lookup `lk` that no memory holds get places, and their reads go out. The places
    /// follow the RAM other programs leave, as before a visit.
    bool read_picks(int layer, const int32_t* ids, int k, Lookup& lk, std::string& err);
    const uint8_t* blob_of(int layer, int e) const;
    const uint8_t* slot_ptr(int32_t slot) const;
    uint64_t slot_total() const { return (uint64_t) (base_slots() + (int64_t) n_layers_ * ext_per_layer_); }   ///< slot numbers in use
    /// Copies (layer, e) from `src` into the least recently used free slot of the layer; the slot, or -1. With `homes_too`
    /// that slot may be a home's, when the layer has a free RAM place for it. `whole`: one copy, for a layer that waits
    /// on it; else pieces, which let a waited copy pass. With `later` the pieces wait in the queue for pump.
    int32_t claim(int layer, int e, const uint8_t* src, cudaStream_t stream, bool homes_too = false, bool whole = false,
                  bool later = false);
    /// The free slot of the layer's main card share that gives way first (the least recently used; with victim_half_life the
    /// least looked up, skipping experts this very lookup uses), or -1; `best` gets its last use (the current tick when
    /// every slot is in use by this lookup). When `need_bytes > 0`, only slots with capacity >= `need_bytes` qualify.
    /// With `skip`, the slots of those `n_skip` experts are passed over too.
    int32_t oldest_slot(int layer, bool homes_too, uint64_t& best, uint64_t need_bytes = 0, const int32_t* skip = nullptr,
                        int n_skip = 0) const;
    /// Byte capacity of a main-card slot (exact multi-class size when base_cap_ is active, else layer max blob_bytes).
    uint64_t slot_cap(int layer, int32_t slot) const;
    /// Computes per-layer base slot counts (weighted by layer_weights when copies-only + weighted, else uniform per_layer).
    std::vector<int64_t> base_counts_for(int64_t per_layer, bool allow_weighted) const;
    /// One capacity class of a v8 mixed-rate layer's base VRAM slots (256B-aligned `cap`, `count` slots).
    struct SlotClass {
        uint64_t cap = 0;
        int64_t count = 0;
    };
    /// Plans a multi-class VRAM slot split for a v8 mixed-rate layer with `N` slots; falls back to uniform {{max_b, N}}.
    void plan_layer_classes(int layer, int64_t N, std::vector<SlotClass>& out) const;
    /// Total 256B-aligned VRAM bytes of a multi-class base arena with `per_layer` average slots per layer.
    uint64_t tiered_base_bytes(int64_t per_layer, bool allow_weighted = true) const;
    /// True iff any layer in this tier has per-expert v8 sizes.
    bool any_per_expert() const;
    /// Maximum average base slots per layer (<= cap) fitting into `free_b - room_reserve - floor_b` under multi-class sizing.
    int64_t fit_tiered_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap,
                             bool allow_weighted = true) const;
    /// Plans a multi-class slot split for `N` ext_ slots of a v8 mixed-rate layer (over the experts beyond homes_.main).
    void plan_ext_classes(int layer, int64_t N, std::vector<SlotClass>& out) const;
    /// Total 256B-aligned VRAM bytes of a multi-class ext_ arena with `ext_per_layer` slots per layer (plus kReadPast).
    uint64_t tiered_ext_bytes(int64_t ext_per_layer) const;
    /// Maximum ext_ slots per layer fitting into `free_b - room_reserve - floor_b` under multi-class sizing.
    int64_t fit_tiered_ext_slots(uint64_t free_b, uint64_t room_reserve, uint64_t floor_b, int64_t cap) const;
    /// Moves (layer, e) into the second card when the expert it replaces there was last used core::policy::kPeerMoveAge
    /// lookups before the main card's oldest.
    bool move_to_peer(int layer, int e, const uint8_t* src);

    ExpertTierSpec s_;                      ///< open() settles in it what depends on who reads the file experts (visit_)
    core::ExpertCache cache_;
    int device_ = -1;                       ///< CUDA device open() bound this tier's primary cache to (-1 before open)
    int n_layers_ = 0, n_expert_ = 0;
    int64_t per_layer_ = 0;                 ///< VRAM slots per layer in the base arena (their mean, with layer_weights)
    std::vector<int64_t> base_lo_;          ///< [layer] its first base arena slot; [n_layers] the arena's size
    /// The base arena's layout for `per_layer` slots a layer on average: the layers' shares (set_base), each layer's, all.
    void set_base(int64_t per_layer);
    int64_t base_n(int layer) const { return base_lo_[(size_t) layer + 1] - base_lo_[(size_t) layer]; }
    int64_t base_slots() const { return base_lo_.empty() ? 0 : base_lo_.back(); }
    /// Opens the base arena for `per_layer` slots a layer on average (set_base), segmented with ExpertTierSpec::lend_segment.
    bool open_base(int64_t per_layer, std::string& err);
    /// With a segmented arena: [base slot] its place in the arena, each layer's k-th slot at depth (k + 1/2) / base_n, so
    /// cutting the arena's tail leaves every layer a prefix of its slots in proportion to its share. Empty: the slot's own.
    std::vector<int32_t> phys_;
    /// [base slot] byte capacity of each base slot when multi-class mixed-rate VRAM sizing is active (empty = uniform max_blob).
    std::vector<uint64_t> base_cap_;
    /// With a segmented arena: [layer] its base slots mapped now (a prefix); empty without one (all of base_n).
    std::vector<int64_t> live_;
    int64_t live_n(int layer) const { return live_.empty() ? base_n(layer) : live_[(size_t) layer]; }
    int64_t live_base() const;
    void count_live();
    /// Moves the most recently used experts of each layer into its first keep[layer] base slots and clears the rest.
    void keep_hottest(const std::vector<int64_t>& keep);
    core::ExpertCache ext_;                 ///< slots beside the base arena, open only while no prompt workspace is
    int64_t ext_per_layer_ = 0;             ///< slots each layer owns in `ext_`
    /// [ext slot] byte capacity of each ext_ slot when multi-class mixed-rate sizing is active (empty = uniform max_blob).
    std::vector<uint64_t> ext_cap_;
    bool ram_queued_ = false;               ///< the RAM tier's reads are in the start's pass
    std::chrono::steady_clock::time_point ram_t0_{};
    int64_t ext_n_ = 0;                     ///< the slots per layer `grow` opens in `ext_`: planned at the start (and by replan)
    int64_t exact_per_layer_ = 0;           ///< an exact --expert-cache, per layer; 0 when auto
    int64_t lent_per_layer_ = 0;            ///< base slots given up by lend_all(), 0 when none
    int64_t planned_per_layer_ = 0;         ///< the base slots a reclaim opens again when they fit (the largest lent)
    uint64_t model_holds_ = 0;
    std::vector<int32_t> res_;              ///< [layer * n_expert + e] VRAM slot or -1
    std::vector<uint64_t> stamp_;           ///< [layer * n_expert + e] last use
    std::vector<uint16_t> looks_;           ///< [layer * n_expert + e] lookups, halved every victim_half_life tokens (empty when 0)
    std::vector<int32_t> owner_;            ///< [slot] expert it holds or is receiving, or -1
    std::vector<uint8_t> busy_;             ///< [slot] a promotion is copying into it
    struct BulkPending {
        int layer = 0;
        int expert = 0;
        int32_t slot = -1;
    };
    bool bulk_later_ = false;               ///< restore() queues the copies itself, once the pool has turned the places back
    std::vector<BulkPending> bulk_pending_; ///< whole-expert bulk copies queued on copy_stream_ by restore/seed_copies
    uint64_t slot_arenas_ = 0;              ///< the times base or extension slots were allocated
    bool base_zero_pending_ = false;        ///< base arena zeroed on stream 0, not yet synced against copy_stream_
    bool ext_zero_pending_ = false;         ///< ext_ arena memset queued on copy_stream_ awaiting sync
    bool bulk_submit_failed_ = false;
    bool tier_failed_ = false;              ///< a failed zero/drain could not be recovered safely
    std::vector<Pending> pending_;          ///< issued copies not landed yet
    std::vector<Queued> queue_;             ///< promotions not yet fully issued, oldest first
    std::vector<PeerMove> peer_moves_;      ///< second card exchanges not landed yet, oldest first
    std::vector<int32_t> peer_owner_;       ///< [second card slot] expert it holds or is receiving
    std::vector<cudaEvent_t> events_;       ///< [event] behind a copy's last piece in
    std::vector<cudaEvent_t> out_events_;   ///< [event] behind the last piece out of the home a promotion replaces
    std::vector<int> free_events_;
    int claims_ = 0;                        ///< copies claimed since the last begin_token (at most claim_cap_)
    int claim_cap_ = 0;                     ///< what this window may claim
    std::atomic<int> window_tokens_{1};     ///< the rows of the window being fetched (begin_token), at least one
    /// [bus_regime] the bus's share of the misses (core::policy::kBusShare*): where the PCIe bus(es) and the CPU experts
    /// split a window, learned without a sync from finish_cpu's non-blocking query of fetch_ev_ (and peer fetch_ev_)
    std::atomic<float> bus_share_[core::policy::kBusRegimes] = {{core::policy::kBusShareInit}, {core::policy::kBusShareInit}};
    /// [bus_regime] paired CPU+bus observations the share has learned from (the fast ramp's first kBusShareFastObs).
    std::atomic<uint32_t> bus_obs_[core::policy::kBusRegimes]{};
    /// Multi-miss layers that sent every miss over the bus, counted to re-probe the split every 32nd one.
    std::atomic<uint32_t> bus_probe_tick_{0};
    std::atomic<bool> fetch_active_{false}; ///< the last fetch started bus copies; finish_cpu observes their events once
    bool fetch_main_ = false;               ///< the last active fetch recorded fetch_ev_ on the main card
    core::PeerExperts* fetch_peer_ = nullptr; ///< the last active fetch started copies on this peer card (or null)
    cudaStream_t copy_stream_ = nullptr;    ///< promotions, off the token path
    cudaStream_t out_stream_ = nullptr;     ///< the homes they replace, out to RAM beside them
    cudaStream_t fetch_stream_ = nullptr;   ///< copies a layer waits for (high priority)
    cudaEvent_t fetch_ev_ = nullptr;
    cudaEvent_t fetch_done_ev_[2] = {nullptr, nullptr}; ///< recorded on main after each scratch bank is consumed
    uint8_t* fetch_scratch_ = nullptr;      ///< non-evicting flat byte-packed scratch arena (1 or 2 banks, allocated in attach())
    uint64_t fetch_scratch_bank_bytes_ = 0; ///< usable byte capacity per bank (256-byte aligned)
    uint64_t fetch_scratch_max_blob_ = 0;   ///< largest aligned layer blob_bytes (for attach() sizing)
    int fetch_scratch_banks_ = 0;           ///< 0 (off), 1 (single-buffered), or 2 (double-buffered)
    int fetch_scratch_bank_ = 0;            ///< active bank for current fetch() -> release_fetch()
    bool fetch_scratch_used_ = false;
    bool fetch_scratch_released_[2] = {false, false};
    cudaEvent_t gap_ev_ = nullptr;          ///< the main stream's point the pumped pieces start behind
    bool gap_marked_ = false;               ///< gap_ev_ was recorded for the next pump
    uint64_t tick_ = 0;
    core::policy::UseWorth worth_;          ///< [layer * n_expert + e] what keep_use and near_misses add to a place's age
    uint64_t age_of(size_t o) const { return worth_.age(o, stamp_[o]); }
    uint64_t one_each_ = 0, reserve_ = 0, modules_ = 0;
    uint64_t start_floor_ = 0, free_floor_ = 0;
    int64_t cap_per_layer_ = -1;            ///< --expert-cache or the diagnostic's slots per layer, -1 when neither

    std::vector<core::RamAllocation> ram_allocations_;
    std::vector<core::RamPin> ram_pins_;    ///< [layer] what each span's pin got
    std::vector<uint8_t*> ram_;             ///< [layer] cover_ + 1 pinned expert slots (or exact compact bytes when ram_compact_[layer])
    std::vector<uint8_t> ram_compact_;      ///< [layer] 1 when v8 compact packing is active for this layer (homes_.file == 0)
    std::vector<uint64_t> ram_compact_span_;///< [layer] exact byte span of compact-packed RAM experts in this layer
    std::vector<uint64_t> ram_compact_off_; ///< [layer * n_expert + e] byte offset in ram_[layer] when ram_compact_[layer]
    core::policy::Homes homes_;
    std::vector<int32_t> rank_;             ///< [layer * n_expert + rank] expert; empty: the file's order
    int cover_ = 0;                         ///< experts per layer in the RAM tier
    std::vector<int32_t> ram_idx_;          ///< [layer * n_expert + e] pinned slot or -1
    std::vector<int32_t> spare_;            ///< [layer] pinned slot free for a home leaving the main card, or -1
    std::vector<uint64_t> last_miss_;       ///< [layer * n_expert + e] token + 1 of the last miss
    uint64_t token_ = 0;
    platform::MappedFile file_;             ///< the experts section
    core::FileReads reads_;                       ///< open when the file holds experts and the RAM tier caches them
    std::vector<core::FileReads::Blob> blobs_;    ///< the reads of the last lookup
    std::vector<uint16_t> uses_;            ///< [layer * n_expert + e] CPU uses toward a promotion, with reads_ open
    int64_t read_ = 0;                      ///< experts read into the RAM tier
    uint64_t host_bytes_ = 0;               ///< what the model's host buffers took
    std::vector<std::unique_ptr<core::PeerExperts>> peers_;   ///< [card] the second cards, each holding blocks_'s layers
    std::vector<std::unique_ptr<prefill::PeerShare>> shares_; ///< [card] the prompt share on the same card
    std::vector<uint64_t> peer_init_room_;                    ///< [card] free peer VRAM before open_slots
    bool peer_compact_ = false;                               ///< true when peer slots use exact v8 per-expert sizes
    uint64_t peer_prefill_keep(uint64_t room) const {
        if (s_.peer_prefill_reserve_bytes == 0) return 0;
        return std::min<uint64_t>(s_.peer_prefill_reserve_bytes, room / 10);
    }
    core::policy::PeerBlocks blocks_;             ///< card c holds the second-card homes of layers [lo[c], hi[c])
    std::vector<int> layer_card_;           ///< [layer] its card in peers_ / shares_
    std::vector<prefill::ShareRates> rates_;    ///< [layer]
    std::vector<kernels::cpu::NativeFmt> fmt_;   ///< [layer]
    ExpertFingerprints fp_;
    std::vector<kernels::cpu::NativeFmt> fmt_at_;   ///< v8: [layer * n_expert + expert], empty for a uniform model
    std::shared_ptr<kernels::cpu::ExpertPool> pool_;   // the tier's own, or ExpertTierSpec::shared_pool with a layer split
    uint8_t* act_ = nullptr;                ///< the quantized activation the CPU jobs share, kMaxRows rows of act_stride_
    size_t act_stride_ = 0;                 ///< bytes per token's activation (native_act_stride)
    static constexpr int kMaxJobs = kMaxK + kMaxRows * 8 / kernels::cpu::MAXT;   ///< a window's experts, split in jobs of MAXT rows
    kernels::cpu::ExpertJobMulti cpu_jobs_[kMaxJobs];   ///< the CPU share started and not yet joined
    bool cpu_batch_active_ = false;         ///< true iff this tier's start_cpu* holds pool_'s batch gate

    int route_tail_skip_ = 0;
    float route_prior_ = 0.0f;
    bool open_route(std::string& err);
    void open_fetch_scratch(bool after_reclaim = false);
    void close_fetch_scratch();
    int fetch_impl(int layer, Lookup& lk, const Use* use, const int* start);
    bool held(int layer, int e) const;
    int32_t* held_dev_ = nullptr;            ///< [layer * n_expert + e] 0 when a GPU holds it, else -1 (device)
    int32_t* held_pin_ = nullptr;            ///< its staging (pinned host)
    std::vector<int32_t> held_pub_;          ///< what was published last
    cudaEvent_t held_ev_ = nullptr;          ///< behind the last publish's copies
    unsigned long long* route_counts_ = nullptr;
    float* zero_row_ = nullptr;

    core::ExpertMapTally map_;              ///< the expert map's cells, counted from the first expert_pairs()
    int64_t hits_ = 0, cpu_ = 0, ram_hits_ = 0, promoted_ = 0, fetched_ = 0, dropped_ = 0, peer_hits_ = 0, file_hits_ = 0;
    int64_t claimed_now_ = 0;
    bool visit_ = false;                    ///< ExpertTierSpec::visit_reads or lookup_reads in effect
    bool lookups_read_ = false;             ///< ... the latter
    std::vector<int32_t> picks_;            ///< read_picks: the lookup's experts to compute on the host, -1 for the others
    /// The RAM places as one pool: place p is slot p % span_places_ of layer p / span_places_'s span (each span holds
    /// cover_ + 1 places, the last one the layer's spare at the start). An expert's ram_idx_ is its place; place_owner_
    /// the place's expert (layer * n_expert + e), -1 free, -2 a spare. A packed layer (ram_compact_) numbers its own.
    int32_t span_places_ = 0;
    std::vector<int32_t> place_owner_;
    /// The experts whose places stay whatever else is taken (keep_): `in_use` of `use_layer`, every copy's source, those a
    /// read still fills, and the experts no lookup names while a loan has their slots.
    void mark_kept(int use_layer, const int32_t* in_use, int n_use);
    /// The order in which places are taken from their experts, the smallest first.
    uint64_t place_age(int32_t p) const;
    /// follow_ram's step, with keep_ marked: a place given back is nobody's (place_owner_ -2) and in shut_.
    void shift_ram(uint64_t avail, uint64_t floor, int64_t now_ms);
    /// The experts of the widest window's lookup, at most.
    int most_picks() const { return s_.lookup_picks(n_expert_); }
    /// What stays open however little RAM is free: the experts of two windows of one row, and with lookup_reads a lookup's.
    int64_t least_places() const {
        const int64_t rows = 2 * (int64_t) n_layers_ * std::max(s_.top_k, 1);
        return lookups_read_ ? std::max<int64_t>(rows, most_picks() + 1) : rows;
    }
    platform::ElasticRam elastic_;
    std::vector<int32_t> shut_;             ///< the places given back, the last one first to return
    int64_t shut_n_ = 0, reopened_ = 0;     ///< given back and taken again so far
    uint8_t* place_ptr(int32_t p) const;
    uint8_t* stage_pin_ = nullptr;          ///< card_stages buffers of stage_bytes_ (pinned host)
    uint64_t stage_bytes_ = 0;
    std::vector<int> free_stages_;
    /// A buffer a claimed copy will read, still to be filled from the expert's RAM place.
    struct StageFill {
        int stage, layer, expert;
    };
    std::vector<StageFill> fills_;
    /// The buffers of the copies that are over, before a lookup of their layers lands them.
    void take_stages_back();
    static constexpr int kUnitStages = 16;  ///< the least buffers with down_by_unit, whose promotions all go through one
    static constexpr uint64_t kStageRoom = 64ull << 20;   ///< the bytes card_stages may take, but for a first few buffers
    void open_units();
    /// One tile of place `p`'s down matrix to units, or back to rows; with `stop` it may give up (mxfp4_turn_tile).
    void turn_tile(int32_t p, int tile, bool to_units, const std::atomic<bool>* stop);
    /// The whole place back in rows (no window in flight).
    void turn_back(int32_t p);
    /// These places by hidden unit, by the whole pool (no window in flight, no copy or read of them either).
    void turn_places(const std::vector<int32_t>& places, bool to_units = true);
    /// The next expert of turn_want_ whose place can be turned now, -1 for none; `looks` is how many entries it may pass.
    int32_t next_turn(size_t& looks);
    std::unique_ptr<std::atomic<uint32_t>[]> units_;     ///< [place] the tiles by unit now; null without down_by_unit
    std::unique_ptr<std::atomic<uint8_t>[]> turning_;    ///< [place] the pool may be turning it (turn_start .. turn_stop)
    uint32_t units_full_ = 0;
    std::deque<int32_t> turn_want_;         ///< the experts of turn_later, oldest first
    std::vector<uint8_t> turn_noted_;       ///< [layer * n_expert + e] in turn_want_ or being turned
    struct TurnJob {
        int32_t place;
        int tile;
    };
    std::vector<TurnJob> turn_jobs_;        ///< the running turn's tiles
    std::vector<std::pair<int32_t, int32_t>> turn_now_;   ///< ... and its experts, each with its place
    int64_t turned_ = 0;
    double turn_ms_ = 0;                    ///< of turn_one, which the visits wait for
    int64_t staged_ = 0, backs_ = 0;
    /// The RAM place `out`, which leaves the card, takes in its layer (card_back), or -1; the place's expert loses it.
    int32_t place_back(int layer, int out);
    /// Before card slots go (a shrink, a lend): the experts on them (layer * n_expert + e) that no RAM place holds take one
    /// each, a free place, else that of an expert the card keeps or of one used before them. So a loan sends the experts used
    /// longest ago to the file, and its end finds the card's own in RAM. Those no lookup names (lookup_layers) come first,
    /// whatever was used since. The tier has settled.
    void bring_home(std::vector<int32_t> leaving);
    std::vector<uint8_t> keep_;             ///< [layer * n_expert + e] read_visit: the places that stay
    std::vector<int32_t> victims_;          ///< read_visit: the places that may give way, free first, then least recently used
    std::vector<uint64_t> victim_age_;      ///< ... and their ages (place_age)
    std::vector<int32_t> evicted_;          ///< read_visit: the experts whose places it took
    /// read_visit or read_ahead: the visit's reads join the batch (urgent), the reads ahead queue behind them.
    int read_into(int layer, const int32_t* want, int n, int use_layer, const int32_t* in_use, int n_use, const uint8_t** host,
                  bool urgent);
    /// Whether the read filling expert `o`'s place is over (with `wait`, once it is): without its bytes the place is free
    /// again and the expert in the file.
    bool end_read(int32_t o, bool wait);
    /// `o` (layer * n_expert + e) gives its RAM place back: free, the expert in the file.
    void free_place(int32_t o);
    std::vector<uint64_t> visit_tickets_;   ///< [i] the read of the last read_visit's want[i]: 0 in place already, kNone no place
    std::atomic<bool> visit_lost_{false};   ///< one of them failed and end_read heard of it first: await_visit still says so
    std::vector<uint64_t> landing_;         ///< [layer * n_expert + e] the stream ticket filling its place, 0 once landed
    std::vector<int32_t> landing_list_;     ///< the experts with a landing_ ticket
    std::vector<uint8_t> ahead_;            ///< [layer * n_expert + e] read ahead, no visit has used it yet
    std::vector<uint64_t> last_tick_;       ///< [layer] the tick of its last lookup
    int64_t ahead_n_ = 0, ahead_used_ = 0, ahead_lost_ = 0, ahead_back_ = 0;
    mutable std::vector<std::pair<uint32_t, int32_t>> ahead_rank_;   ///< predict_reads' scratch
};

// (inline: the models that do not link the tier's other code call it too)
inline int ExpertTier::bus_by_rows(const int* rows, const uint8_t* copyable, int n, double cpu_us, double bus_us, bool all_bus,
                            int group_rows, int groups_cap, uint8_t* to_bus) {
    std::vector<int> cand;
    for (int i = 0; i < n; ++i) {
        to_bus[i] = 0;
        if (copyable[i]) cand.push_back(i);
    }
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return rows[a] > rows[b]; });
    const double share = all_bus ? 1.0 : cpu_us / (cpu_us + bus_us);
    const int want = (int) ((double) n * share + 0.5);
    int used = 0;
    for (const int i : cand) {
        if (used >= want) break;
        const int parts = (rows[i] + group_rows - 1) / group_rows;
        if (used + parts > groups_cap) continue;
        to_bus[i] = 1;
        used += parts;
    }
    return used;
}

}  // namespace basalt::core
