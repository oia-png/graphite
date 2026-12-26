// include/basalt/core/tier_experts.hpp - the routed experts of a model whose decode windows launch whole, where
// core::ExpertTier keeps them: the main card's from a device table of blobs, the others computed by the CPU pool beside
// the card's, read from the pack first where only the pack holds them.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_bell.hpp"
#include "basalt/kernels/router.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

/// What a model tells of its routed experts.
struct TierExpertsSpec {
    std::string area;                   ///< the log's area ("basalt NAME")
    std::string name;                   ///< the model's name, in errors
    /// The tier's layers: the model's own, whose choices go through the tier's lookups (ExpertTierSpec::lookup_layers), then a
    /// drafter's, which takes the places as they are.
    int n_layers = 0;
    int n_expert = 0;
    int top_k = 0;
    int width = 0;                      ///< an expert's input and output values
    int rows = 0;                       ///< the widest window's rows, at most kernels::kBellRows
    float* host_rows = nullptr;         ///< mapped [rows * top_k][width]: where the pairs the host brings land
    std::vector<kernels::NativeExpertLayout> layout;   ///< [n_layers] the card's kernels of a layer's experts, which a second card runs too
    std::vector<uint64_t> blob_bytes;   ///< [n_layers]
    /// The hand-off stays up even while every expert is on the card: the model gives card slots back later (a long prompt,
    /// SLEEP, a growing context). Without it a card that holds every expert for good runs its windows without any hand-off.
    bool moves = true;
    /// A second card's pairs go from card to card without the host (PeerDirect): the windows call launch_peers and peer_send,
    /// their rows are the experts' input as it is, and every layer has the same layout.
    bool card_to_card = false;
    bool over_bus = false;              ///< the windows run bus_pass where bus() says so (--exp expert-bus=1; else it stays off)
    std::string pack;                   ///< the pack's path (the learned routers beside it, --exp nan-check)
    /// The routers of the model's own layers, for what is learned from them: the near misses (near_logits), the reads ahead
    /// and the route tap (--diag-route-tap). None: all of that stays off.
    struct Router {
        const float* bias = nullptr;    ///< device [n_expert]: the selection's bias
        const void* gate = nullptr;     ///< device BF16 [n_expert][n_embd], null where it has another form (no tap)
    };
    std::vector<Router> routers;        ///< [the model's own layers]
    int n_embd = 0;                     ///< a router's input values
    kernels::RouterGate gate = kernels::RouterGate::Softmax;
    bool near_misses = false;           ///< the windows' routers leave their logits where near_logits says
};

/// The placement is the tier's: each layer's device table holds the card address of every expert on the card and 0 for
/// the others. A decode window's grouped kernel computes the pairs whose expert has an address (moe_plan leaves the others
/// out); when any pair's expert is off the card the layer rings a doorbell in mapped memory (moe_ring) and a host thread
/// spinning on it has the CPU pool compute those pairs from the RAM tier into mapped rows, which the card's merge
/// (moe_merge) takes once the ticket is done. A layer without such a pair neither rings nor waits; with every expert on the
/// card (off_card() false) the windows hold no hand-off at all.
///
/// With the bus on (--exp expert-bus=1), the doorbell's host sends part of a layer's experts in RAM places over the bus
/// into card slots, as many as the measured split gives (the bus and the pool finishing about together), and the card
/// computes them on the side stream once they land (bus_pass); the pool computes the rest, and the merge leaves the bus's
/// pairs.
///
/// When the tier's visits read the file experts (ExpertTier::visit_reads), an expert only the file holds has no host bytes
/// in the tables: the visit reads it into a RAM place (ExpertTier::read_visit) while the pool computes the layer's RAM
/// experts, and the pool computes it from there once the read lands. Nothing reads the file through a mapping.
///
/// The tables follow the placement a window late: a window's choices go through the tier's lookups and promotions once
/// the next window is launched (issue_copies, on the host while that window runs), the promotions' copies go out behind
/// each layer's experts in that window (after the layer's recorded event) and land before the one after it, so no copy
/// sits between two windows and a window never reads a slot being written. A prompt settles every copy first
/// (prompt_begin).
class TierExperts {
public:
    ~TierExperts();
    /// `tier`: attached, of the same layers and experts; it outlives this.
    static std::unique_ptr<TierExperts> make(const TierExpertsSpec& spec, ExpertTier& tier, std::string& err);

    /// Some expert is (or may be) off the card: windows hand those pairs off and prompts stage them.
    bool off_card() const;
    /// Layer l's device table: n_expert blob addresses on the card, 0 off it.
    const unsigned long long* tab(int l) const;
    /// Where layer l's router leaves a window's choices [rows * top_k] when the layer rings: the window's choice log itself,
    /// so ring and merge read them there and nothing copies them.
    int32_t* choices(int l) const;

    /// Before a window: the copies the one before carried land and the tables are written again (on `stream`) when the
    /// placement moved. The doorbell's thread spins from here.
    bool begin_window(cudaStream_t stream, std::string& err);
    /// After begin_window, when a second card can be reached card to card: has its chain for a window of `rows` rows queued
    /// (by a thread of its own, the launches may wait on the card), so the window's second-card pairs skip the host. Rows
    /// beyond kernels::kPeerRows, or no such card, leave the window on the doorbell.
    bool launch_peers(int rows, std::string& err);
    /// After layer l's router and its experts' input rows `x` (before the card's own experts): the choices and `x` to the
    /// second card that holds layer l's experts, when the window runs card to card.
    void peer_send(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream);
    /// After layer l's router, which wrote choices(l): the rows and choices of the pairs off the card to the host (the experts
    /// read `x`, or x * `scale` where one is given). `early`: kernels::MoeRing::early.
    void ring(int l, int rows, const float* x, cudaStream_t stream, const float* scale = nullptr, bool early = false);
    /// A drafter's layer (no log, no CPU pool): only the pairs of the experts a second card holds go through the doorbell,
    /// and merge_peer lays their rows in; the rows of the others off the cards are left as they were (zeroed).
    bool peer() const;
    void ring_peer(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream);
    void merge_peer(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream);
    /// Whether the doorbell sends part of the experts off the card over the bus (--exp expert-bus=1; bus_pass computes them).
    bool bus() const;
    /// After the card's own pairs of layer l, which just rang, on the same stream: once the host's bus copies of the layer
    /// landed, the card computes their pairs from `exq` (the rows' q8_1 codes) into `out` (row r * k + slot), with the grouped
    /// kernel's `scratch`. A plain launch (no programmatic dependence on the kernels before it).
    void bus_pass(int l, int rows, const void* exq, void* scratch, float* out, cudaStream_t stream);
    /// After the card's own pairs of layer l, which rang: the host's rows into `out` (row r * k + slot); then the layer's
    /// event. While it waits on the host, `warm_bytes` at `warm` (the next weights the window reads) come into L2.
    void merge(int l, int rows, float* out, cudaStream_t stream, const void* warm = nullptr, size_t warm_bytes = 0, bool early = false);
    /// Once the window is launched: the window before's choices through the tier's lookups and promotions, then each
    /// layer's queued copies go out behind its event.
    void issue_copies();
    /// With the route tap (--diag-route-tap): layer l's router input `x` [rows][n_embd], kept for the tap at end_window.
    void tap(int l, int rows, const float* x, cudaStream_t stream);
    /// Where layer l's router logits [rows][n_expert] of a decode window go when the tier learns the router's near misses
    /// (TierExpertsSpec::near_misses, --exp keep-near=TOKENS), null when it does not.
    float* near_logits(int l, int rows);
    /// At the window's end (before its sync): the choices' log to the host, for the next window's issue_copies.
    void end_window(int rows, cudaStream_t stream);
    /// A session settled at a position: of the last window's rows, the `kept` from `row0` are tokens it kept. Only kept rows
    /// are learned (the tier's recency is a function of the accepted tokens, not of the window shapes); the rows of a window
    /// nobody settles are never learned.
    void settle_rows(int row0, int kept);
    /// Before a prompt: every queued copy lands, the tables follow (the prompt reads the places as they are) and the last
    /// window's choices go through the lookups.
    bool prompt_begin(cudaStream_t stream, std::string& err);
    /// At rest: the experts' RAM places follow what other programs leave (ExpertTier::follow_ram). The experts whose places
    /// went; -1 where the experts stay whatever happens.
    /// `wanted`: ... with that many bytes about to be taken by the caller.
    int64_t follow_ram(uint64_t wanted = 0);
    /// Whether the doorbell's thread hit an error: the bell is aborted, for good unless a file expert's read was lost. That
    /// costs the windows launched so far: ask at a window's end, before its rows are used, for the first window or prompt
    /// begun after a call that told of it opens the bell again.
    bool failed(std::string& err) const;

private:
    struct Impl;
    TierExperts();
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::core
