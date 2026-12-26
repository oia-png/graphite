// src/core/screened_head.cpp - see include/basalt/core/screened_head.hpp.
#include "basalt/core/screened_head.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core {

namespace {
// A whole head behind a screened one costs a little more than the screened one saves: a request whose windows need it as
// often as not is better off without the screen, and is tried again now and then.
constexpr int kMissesMost = 6;
constexpr int kRest = 64;
}  // namespace

// --exp head-screen-log=N: a line every N windows with head rows.
void ScreenedHead::tell() {
    static const int64_t every = (int64_t) exp_flag("head-screen-log", 0);
    if (every <= 0 || seen_.windows < every) return;
    basalt::log::info("basalt", "output head: %lld of %lld windows through its copy (%.1f rows a draw scored exactly, %d at most), %lld of them "
                      "read the whole head after all", (long long) seen_.screened, (long long) seen_.windows,
                      (double) seen_.rows / (double) std::max<int64_t>(seen_.draws, 1), (int) seen_.most, (long long) seen_.again);
    seen_ = {};
}

bool ScreenedHead::begin(const kernels::SamplerParams& p, bool whole, cudaStream_t stream) {
    if (on_) missed_ = std::max(0, missed_ - 1);   // the last window needed nothing more
    on_ = false;
    tell();
    ++seen_.windows;
    kernels::HeadScreenRule rule;
    if (h_.copy == nullptr || whole || !kernels::head_screen_rule(p, (int) h_.n_rows, rule)) return false;
    static_assert(sizeof(rule) == (kWords - kRows) * sizeof(int32_t));
    if (std::memcmp(host_ + kRows, &rule, sizeof(rule)) != 0) {   // another request's draws
        std::memcpy(host_ + kRows, &rule, sizeof(rule));
        missed_ = rest_ = 0;
    }
    if (rest_ > 0) {
        --rest_;
        return false;
    }
    // with every window, not once a request: the card's words go with the session's memory when its conversation leaves the
    // card, and come back as zeros, which are a rule too
    if (cudaMemcpyAsync(dev_ + kRows, host_ + kRows, sizeof(rule), cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
    ++seen_.screened;
    return on_ = true;
}

void ScreenedHead::logits(const void* x_q8_1, int rows, float* logits, cudaStream_t stream) const {
    kernels::head_screen_logits(h_.format, h_.copy, h_.head, x_q8_1, h_.n_in, h_.n_rows, rows,
                                reinterpret_cast<const kernels::HeadScreenRule*>(dev_ + kRows), h_.cap, h_.scratch, logits, dev_, stream);
}

void ScreenedHead::counts(int rows, cudaStream_t stream) {
    std::fill_n(host_, rows, 0);   // (what a failed copy leaves does not hold)
    (void) cudaMemcpyAsync(host_, dev_, (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
}

bool ScreenedHead::held(int rows) {
    bool all = true;
    for (int i = 0; i < rows; ++i) {
        const int32_t n = host_[i];
        all = all && n > 0 && n <= h_.cap;
        ++seen_.draws;
        seen_.rows += std::min(n, h_.cap);
        seen_.most = std::max(seen_.most, n);
    }
    return all;
}

void ScreenedHead::whole() {
    if (!on_) return;
    on_ = false;
    ++seen_.again;
    if (++missed_ < kMissesMost) return;
    missed_ = kMissesMost - 1;   // the next try has one chance
    rest_ = kRest;
}

}  // namespace basalt::core
