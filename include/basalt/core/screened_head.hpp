// include/basalt/core/screened_head.hpp - a session's windows through a 2-bit copy of the model's output head
// (kernels/head_screen.hpp): which of them run so, and when the whole head has to follow.
//
// The session asks begin() before a window's launches, puts logits() in the place of the head's product and counts() behind
// the draw, and once the stream is synced held() says whether the picks stand; if not it runs the whole head over the same
// rows and draws again. A screened window's logits hold only what its own draw could reach: before anything else reads
// them (a draw under a grammar mask, log probabilities, a copy) the session runs the whole head as well (on(), whole()).
#pragma once

#include "basalt/kernels/head_screen.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::core {

/// A model's output head with its copy, which every session of the model reads (one window at a time: the scratch is theirs
/// together).
struct HeadCopy {
    kernels::HeadFormat format = kernels::HeadFormat::Mxfp8;
    const void* head = nullptr;
    const void* copy = nullptr;   ///< null: every window reads the whole head
    int n_in = 0;
    int64_t n_rows = 0;
    int cap = 0;                  ///< the rows scored exactly for one draw at most
    void* scratch = nullptr;      ///< kernels::head_screen_scratch_bytes(n_rows, ScreenedHead::kRows, cap)

    /// The most rows of a head of `n_rows` worth scoring one by one: a sixteenth, in whole blocks.
    static int cap_of(int64_t n_rows) { return (int) ((n_rows / 16 + 15) / 16 * 16); }
};

class ScreenedHead {
public:
    static constexpr int kRows = 16;            ///< a window's head rows at most
    static constexpr int kWords = kRows + 2;    ///< what init's buffers hold: the counts, the rule

    /// `dev` on the card and `host` page-locked, kWords words each, the session's own. Nothing on the card has to outlive a
    /// window: `dev` may lie in memory a session gives back between two of them.
    void init(const HeadCopy& head, int32_t* dev, int32_t* host) {
        h_ = head;
        dev_ = dev;
        host_ = host;
    }

    /// Before a window whose head rows are drawn with `p`: whether it runs screened, its rule on the card behind what
    /// `stream` holds. `whole`: something but the draw reads its logits. The stream has been synced since the last begin()
    /// that returned true.
    bool begin(const kernels::SamplerParams& p, bool whole, cudaStream_t stream);
    /// The logits of `rows` rows of q8_1 activations. Capturable: a graph of it serves any rule.
    void logits(const void* x_q8_1, int rows, float* logits, cudaStream_t stream) const;
    /// The rows each draw needed, to the host on `stream`.
    void counts(int rows, cudaStream_t stream);
    /// ... synced: whether they were all scored. False: the picks do not stand.
    bool held(int rows);

    /// Whether the last window's logits lack the rows its draws could not reach.
    bool on() const { return on_; }
    /// The whole head ran over the last window's rows. A request that often needs it reads the whole head at once for a
    /// while.
    void whole();
    /// The window was another kind (a batch window's rows came from the whole head).
    void clear() { on_ = false; }

private:
    void tell();
    HeadCopy h_;
    int32_t *dev_ = nullptr, *host_ = nullptr;
    bool on_ = false;
    int missed_ = 0;   // whole heads after a screened window, less the windows that needed none
    int rest_ = 0;     // windows left before the next try
    struct {
        int64_t windows = 0, screened = 0, again = 0, draws = 0, rows = 0;
        int32_t most = 0;
    } seen_;           // since the last line of --exp head-screen-log
};

}  // namespace basalt::core
