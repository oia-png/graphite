// include/basalt/spec/gru_drafter.hpp - the GRU drafter (gru_format.hpp) on the GPU: after a verify step, from the
// model's final hidden row of the row that picked the bonus token and that token, a greedy chain of drafts. The chain
// runs on the device and stops there at the first draft under the confidence floor or outside the draft vocabulary,
// so the steps after it cost a launch each and read nothing.
#pragma once

#include "basalt/spec/gru_format.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::spec {

class GruDrafter {
public:
    GruDrafter() = default;
    ~GruDrafter();
    GruDrafter(const GruDrafter&) = delete;
    GruDrafter& operator=(const GruDrafter&) = delete;

    /// Reads the file and puts it on the current device; false with `err` on a bad file or no memory.
    bool load(const std::string& path, std::string& err);
    bool loaded() const { return dev_ != nullptr; }
    int n_embd() const { return (int) h_.n_embd; }
    int vocab() const { return (int) h_.vocab; }
    /// The largest token id it drafts (for checking it against the model's vocabulary).
    int32_t max_token() const { return max_token_; }

    /// Queues a chain of up to n drafts after `anchor` on `stream`; `h` is the model's final hidden row on the device
    /// (n_embd floats, after the output norm). Not reentrant: one chain at a time (the scratch is shared).
    void draft(const float* h, int32_t anchor, int n, float floor, void* stream) const;
    /// After the stream has finished the chain: the drafts made (token ids) and their probabilities; returns how many.
    int read(int32_t* ids, float* conf, int max_n) const;

private:
    GruHeader h_{};
    std::vector<int32_t> vocab_;
    std::unordered_map<int32_t, int> index_;
    int32_t max_token_ = 0;
    uint8_t* dev_ = nullptr;   // one allocation: the weights, then the scratch
    const float *w_in_ = nullptr, *b_in_ = nullptr, *emb_ = nullptr, *w_ih_ = nullptr, *b_ih_ = nullptr, *w_hh_ = nullptr,
                *b_hh_ = nullptr, *w_out_ = nullptr, *b_out_ = nullptr, *bias_ = nullptr;
    const uint16_t* head_ = nullptr;   // bf16
    float *ph_ = nullptr, *g_ = nullptr, *c_ = nullptr, *d_ = nullptr, *o_ = nullptr, *logits_ = nullptr;
    int32_t* state_ = nullptr;   // [0] the current entry, [1] stopped, [2] drafts made, then the drafts' entries
    float* probs_ = nullptr;
    int32_t* host_ = nullptr;    // page-locked: the state as it lands
    float* host_probs_ = nullptr;
};

}  // namespace basalt::spec
