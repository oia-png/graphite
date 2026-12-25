// include/basalt/core/near_misses.hpp - the experts a window's routers almost chose, for the ages of the RAM places.
//
// Where some experts stay in the file, an expert whose score came near the chosen ones is likely to be chosen by a token to
// come: its RAM place is worth keeping (ExpertTier::near_misses). The routers of a decode window leave their logits in one
// buffer, and at the window's end one kernel turns them into an age for every expert, a byte each, that goes to the host.
// A model's host notes them for the rows its session kept, before the next window ends. --exp keep-near=TOKENS: an expert
// whose logit lacked 1 counts as used that many tokens ago; 0: off.
#pragma once

#include "basalt/kernels/router.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

class ExpertTier;

class NearMisses {
public:
    static constexpr int kRows = 8;   ///< the rows of the widest window whose near misses count

    struct Gates {
        int layers = 0;                            ///< the first of the tier's, in its order
        int n_expert = 0, n_embd = 0, k = 0;
        kernels::RouterGate gate = kernels::RouterGate::Sigmoid;
        std::vector<const float*> bias;            ///< [layers] a router's selection bias [n_expert] on the card, null: none
    };

    NearMisses() = default;
    ~NearMisses() { close(); }
    NearMisses(const NearMisses&) = delete;
    NearMisses& operator=(const NearMisses&) = delete;

    /// On the current card, for a tier whose visits or lookups read the file. True with the class off when the flag says so,
    /// or for a number of experts that is no multiple of 32.
    bool open(const Gates& g, std::string& err);
    void close();
    bool on() const { return z_ != nullptr; }
    int layers() const { return layers_; }

    /// Where layer l's logits [rows][n_expert] of a decode window go, null when they do not count (the class is off, or the
    /// window is wider than kRows). A layer never asked for (a dense one) has no ages.
    float* logits(int l, int rows);
    /// The window's work is queued on `stream`: its ages follow, and are on the host with whatever the caller waits for behind
    /// this. Not inside a captured graph (a replayed window writes the logits where the captured one did).
    void end_window(int rows, cudaStream_t stream);
    /// The rows of the last window with ages, until done().
    int rows() const { return rows_; }
    /// Row `row` of it was kept: layer l's ages go to the tier.
    void note(ExpertTier& tier, int l, int row);
    void done() { rows_ = 0; }

    /// The rows noted so far.
    int64_t noted() const { return noted_; }

private:
    int layers_ = 0, rows_ = 0;
    float per_ = 0.0f;                       ///< the tokens a missing 1 of the logit stands for
    kernels::RouterArgs args_;
    float *z_ = nullptr, *bias_ = nullptr;   ///< [layers][kRows][n_expert], [layers][n_expert]
    uint8_t *d_ = nullptr, *h_ = nullptr;    ///< [layers][rows][n_expert] the ages, on the card and on the host
    std::vector<uint8_t> asked_;             ///< [layers] its logits were asked for
    int first_ = 0;                          ///< the first of those
    int64_t noted_ = 0;
};

}  // namespace basalt::core
