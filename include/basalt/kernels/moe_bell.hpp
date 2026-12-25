// include/basalt/kernels/moe_bell.hpp - a decode window's hand-off of the experts off the card: a layer's kernel rings a bell
// in mapped memory with the rows and choices the host computes, and the merge waits for the host's rows; the plan of the
// experts the host sends over the bus instead; the exchange with a second card that holds some of them.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

// ---- the bell ----------------------------------------------------------------------------------------------------------

constexpr int kBellRows = 128;                ///< rows of a window at most
constexpr int kBellPairs = 16 * kBellRows;    ///< its (row, slot) pairs at most

/// The hand-off's words (mapped host memory): `ring` is 1 | layer << 8 | rows << 16 once a layer's rows and choices are
/// out, `ticket` its sequence number; the host sets `done` to the ticket once the rows of the pairs off the card are in;
/// `abort` (non-zero) releases every wait.
struct MoeBell {
    alignas(64) uint32_t ring;
    uint32_t ticket;
    alignas(64) uint32_t done;
    uint32_t abort;
};

// ---- the experts over the bus --------------------------------------------------------------------------------------------

constexpr int kBusSlots = 16;           ///< card slots a layer's bus copies land in at most

/// The experts of a layer that the card computes from bus copies, as the bell's host chose them (mapped host memory,
/// written before `decided`): `groups` copies, group g's blob at the card address ptr[g] and its entries
/// [start[g], start[g + 1]) writing pair dst[i] from row tok[i] (in the wires below); pair[p] is 1 where the bus computes
/// pair p, so the merge leaves that pair's row.
struct MoeBusPlan {
    alignas(64) uint32_t decided;   ///< the ticket of the plan
    uint32_t groups;
    uint32_t entries;
};
/// What the bus pass reads and writes: the plan's arrays (mapped, device addresses), the words that gate it and the grouped
/// kernel's plan on the card.
struct MoeBusWires {
    uint32_t* gate = nullptr;                  ///< device: the layer's ticket once its ring went out, 0 when it did not ring
    const MoeBusPlan* plan = nullptr;
    const unsigned long long* h_ptr = nullptr; ///< [kBusSlots]
    const int32_t* h_start = nullptr;          ///< [kBusSlots + 1]
    const int32_t* h_dst = nullptr;            ///< [pairs]
    const int32_t* h_tok = nullptr;            ///< [pairs]
    const uint8_t* h_pair = nullptr;           ///< [pairs]
    const uint32_t* landed = nullptr;          ///< device: the ticket whose copies landed last (written by the copies' stream)
    unsigned long long* ptr = nullptr;         ///< device [kBusSlots]
    int32_t* start = nullptr;                  ///< device [kBusSlots + 2]
    int32_t* n_groups = nullptr;               ///< device [1]
    int32_t* dst = nullptr;                    ///< device [pairs]
    int32_t* tok = nullptr;                    ///< device [pairs]
};

// ---- a second card's experts without the host: flags and rows go card to card
//
// A layer's choices and input rows are stored into the peer card's memory by a kernel on this card, which then raises the
// peer's flag for the layer; the peer's chain for the window (queued ahead, a spin on that flag first) computes the
// experts it holds and stores their rows into this card's `rows` and raises this card's `done` flag; the merge waits for
// that flag. Both flags count the layer's windows (`sent` is this card's count), so neither side needs the other's epoch.
// Every wait gives up after kPeerWaitNs and sets `lost` (mapped host memory), which releases every other wait.

constexpr int kPeerRows = 64;                         ///< rows of a window the exchange takes (wider windows use the host)
constexpr int kPeerPairs = kPeerRows * 16;            ///< its (row, slot) pairs at most
constexpr int kPeerFlagStride = 16;                   ///< u64 words between two layers' flags
constexpr unsigned long long kPeerWaitNs = 10000000000ull;
/// One layer's wires as the main card's kernels see them.
struct PeerLink {
    unsigned long long* go = nullptr;           ///< the peer's flag for the layer
    int32_t* ids = nullptr;                     ///< the peer's [kPeerPairs] choices
    float* lat = nullptr;                       ///< the peer's [kPeerRows][width] input rows
    unsigned long long* sent = nullptr;         ///< this card's count of the layer's sends
    unsigned* arrive = nullptr;                 ///< this card's block counter of the send
    const unsigned long long* done = nullptr;   ///< this card's flag, raised by the peer to the send count
    const float* rows = nullptr;                ///< this card's [kPeerPairs][width], the peer's rows by pair
    const uint8_t* has = nullptr;               ///< this card's [n_expert]: non-zero where the peer computes the expert
    volatile int32_t* lost = nullptr;           ///< mapped: non-zero once a wait gave up
};
/// One layer's wires as the peer card's kernels see them.
struct PeerChain {
    const unsigned long long* go = nullptr;     ///< this card's flag for the layer
    unsigned long long* last = nullptr;         ///< the go value the last window took
    unsigned long long* done = nullptr;         ///< the main card's flag
    volatile int32_t* lost = nullptr;
    int layer = 0;
    int live = 0;                               ///< 0: no waits and no stores (a warm-up launch loads the kernels)
};
/// Main card: stores ids [rows * k] and x [rows][width] into the peer and raises its flag for the layer.
void peer_send(const PeerLink& link, const int32_t* ids, const float* x, int rows, int k, int width, void* stream);
/// Main card: waits for the peer's flag of the layer's last send (the last layer's, once the window is done). With `warm`,
/// more blocks pull `warm_bytes` from it into L2 while the flag is awaited (the next weights to read).
void peer_wait(const PeerLink& link, void* stream, const void* warm = nullptr, size_t warm_bytes = 0);
/// Peer card: waits for the layer's next go and takes it.
void peer_take(const PeerChain& c, void* stream);
/// Peer card: `bytes` of `out` (the grouped kernels' rows by pair) to `rows` on the main card (device `to`) through the copy
/// engines (a kernel storing across the link is several times slower), then the main card's flag. `from`: this card.
void peer_return(const PeerChain& c, const float* out, float* rows, size_t bytes, int to, int from, void* stream);

// ---- the window's kernels -------------------------------------------------------------------------------------------------

/// How a ring asks: all but `scale` and `early` are for a second card or the bus.
struct MoeRing {
    const float* scale = nullptr;       ///< device [width]: the experts read x * scale (null: x as it is)
    bool peer_only = false;             ///< the second card's pairs alone (a drafter's layer, whose table marks only those)
    /// device [n_expert], non-zero: the peer card computes the expert (PeerLink; not with `peer_only`): its pairs are neither
    /// rung nor published (their ids_m entries are -1), so the host only sees the pairs the CPU computes
    const uint8_t* peer_has = nullptr;
    uint32_t* gate = nullptr;           ///< device: the ring's ticket, 0 when the layer does not ring (the bus pass's gate)
    bool early = false;                 ///< launch_pdl (kernels/pdl.hpp): it may start while the kernels before it finish
};
/// Rows at most kBellRows, rows * k at most kBellPairs. When a pair's expert is off the card (tab[e] == 0): advances `seq`
/// (device), publishes the choices to ids_m and the experts' inputs x[r] of the rows with such a pair to x_m (width floats
/// each, mapped), then the ticket and the ring.
void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream, const MoeRing& how = MoeRing{});

/// What a merge does beside taking the host's rows.
struct MoeMerge {
    const void* warm = nullptr;         ///< while some pair waits on the host, more blocks pull `warm_bytes` from it into L2
    size_t warm_bytes = 0;              ///< (the next weights to read)
    PeerLink link;                      ///< link.has set: a pair the peer card computes takes its row from link.rows
    const uint8_t* bus_pair = nullptr;  ///< mapped [pairs], read once the ticket is done: a pair the bus pass computes keeps its row
    bool early = false;                 ///< as MoeRing::early
};
/// Pair p off the card takes row p of `host_rows` (mapped) into row p of `out` once the bell's done matches `seq`; the
/// card's pairs stay.
void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out,
               int width, MoeBell* bell, const uint32_t* seq, void* stream, const MoeMerge& how = MoeMerge{});

/// The bus pass's plan for the layer whose ring left `w.gate`: once the host decided (plan->decided is the ticket) and,
/// when it chose any copies, once they landed (`landed` is the ticket), the plan goes to the card's arrays for
/// native_expert_grouped; a layer that did not ring, or an aborted bell, plans no group.
void moe_bus_take(const MoeBusWires& w, MoeBell* bell, void* stream);

}  // namespace basalt::kernels
