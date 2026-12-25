// include/basalt/core/peer_direct.hpp - a decode window's pairs on the peer cards without the host: the main card's kernels
// store each layer's choices and input rows into the peer's memory and raise its flag (kernels/moe_bell.hpp, PeerLink); the peer's
// chain for the window, queued before the window runs, takes the flag, computes the experts the peer holds and stores their
// rows and its own flag into the main card's memory.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_bell.hpp"

#include <cuda_runtime.h>

#include <memory>
#include <string>

namespace basalt::core {

class PeerDirect {
public:
    /// The layers that go card to card and their experts, all of one layout.
    struct Shape {
        std::string area, name;   ///< the log's area and the model's name in errors
        int layers = 0, n_expert = 0, top_k = 0, width = 0;
        kernels::NativeExpertLayout layout{};
    };
    /// Null (with `why`) when the cards cannot do it: the host's doorbell then carries the peers' pairs.
    static std::unique_ptr<PeerDirect> make(ExpertTier& tier, const Shape& shape, std::string& why);
    ~PeerDirect();
    /// The layers 0 .. layers() - 1 go card to card.
    int layers() const;
    /// The peer card's blob of (layer, e), null when it does not hold the expert (or the main card does); true when that changed.
    bool set(int layer, int e, const uint8_t* blob);
    /// The tables set so far to the cards, once they changed (`sync`: and wait for them).
    bool push(cudaStream_t main, bool sync, std::string& err);
    /// Has every peer card's chain for a window of `rows` rows queued by a thread of its own (the launches may wait on the
    /// cards, which the caller's thread must not: it serves the doorbell); `settle` waits until they are queued.
    bool post(int rows, std::string& err);
    bool settle(std::string& err);
    kernels::PeerLink link(int layer) const;
    /// After a window's launch: waits (on `main`) for each peer's last layer, so the next window finds the buffers free.
    void end(cudaStream_t main);
    /// A wait gave up: its number, else 0.
    int lost() const;

private:
    PeerDirect();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::core
