// tests/support/tiny_run.hpp - runs a model on a small pack of random weights (tiny_pack.hpp) through the interface the engine
// uses: its start, a prompt read in chunks, windows of tokens, batches. Every token is given, none is the model's own pick, so
// two runs of one script over two settings of the engine must leave the same logits, bit for bit. (Who computes an expert, the
// card or the pool, rounds its own way: such runs hold the placement fixed, LoadRequest::diag_tier_ram, diag_tier_vram and
// diag_tier_frozen.)
#pragma once

#include "basalt/core/diag.hpp"
#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace basalt::testing {

/// What a run reads, from position 0 on: a step of n > 0 is a prompt chunk of n tokens, one of n < 0 a window of -n rows.
struct TinyScript {
    std::vector<int32_t> tokens;
    std::vector<int> steps;
};

/// Random tokens below `n_vocab` for the steps.
inline TinyScript tiny_script(std::vector<int> steps, int32_t n_vocab, uint32_t seed = 1) {
    TinyScript s;
    size_t n = 0;
    for (const int k : steps) n += (size_t) std::abs(k);
    for (; n > 0; --n) {
        seed = seed * 1664525u + 1013904223u;
        s.tokens.push_back((int32_t) ((seed >> 8) % (uint32_t) n_vocab));
    }
    s.steps = std::move(steps);
    return s;
}

struct TinyRun {
    std::string error;                           ///< empty: the run came to its end
    int64_t n_vocab = 0;
    std::vector<std::vector<float>> logits;      ///< what each window wrote, in a batch each session's in turn
    std::vector<int32_t> picks;                  ///< the greedy pick after every row of the windows
    model::ModelSession::ExpertCounts experts;   ///< the first session's, over the windows
};

/// What a caller looks at: the model and its sessions.
using TinyLook = std::function<void(model::LoadedModel&, const std::vector<model::ModelSession*>&)>;

/// One run. `exp`: --exp settings in force during it alone ("file-path=0"). `look`: called once the sessions have started, before
/// anything is read, `last`: once the script has been read to its end. With req.sessions > 1 every session reads the script, its tokens turned by the
/// session's number, and the windows run as batches of all of them.
inline TinyRun tiny_run(const model::ModelAdapter& adapter, const model::LoadRequest& req, const TinyScript& s,
                        const std::string& exp = "", const TinyLook& look = {}, const TinyLook& last = {}) {
    TinyRun out;
    struct Settings {
        std::map<std::string, double> was = core::diagnostics().exp;
        ~Settings() { core::diagnostics().exp = was; }
    } settings;
    if (!exp.empty() && !core::parse_exp(exp, out.error)) return out;
    const auto bad = [&](const char* what, const model::Result& r) {
        if (r.ok()) return false;
        out.error = std::string(what) + ": " + (r.message.empty() ? "status " + std::to_string((int) r.status) : r.message);
        return true;
    };
    model::Started m;
    if (bad("start", adapter.start(req, m))) return out;
    const int64_t vocab = out.n_vocab = m.model->desc().n_vocab;
    const int n = (int) m.sessions.size();
    std::vector<model::ModelSession*> ss;
    std::vector<std::vector<int32_t>> text((size_t) n, s.tokens);
    for (int i = 0; i < n; ++i) {
        ss.push_back(m.sessions[(size_t) i].get());
        std::rotate(text[(size_t) i].begin(), text[(size_t) i].begin() + i % (ptrdiff_t) std::max<size_t>(s.tokens.size(), 1),
                    text[(size_t) i].end());
        if (bad("kv_back", ss.back()->kv_back((int64_t) s.tokens.size() + 16)) || bad("prepare", ss.back()->prepare())) return out;
    }
    if (look) look(*m.model, ss);
    int64_t pos = 0;
    for (size_t at = 0; at < s.steps.size();) {
        if (s.steps[at] > 0) {   // the prompt steps up to the next window: a session reads them all before the next one does
            size_t end = at;
            int all = 0;
            for (; end < s.steps.size() && s.steps[end] > 0; ++end) all += s.steps[end];
            for (int i = 0; i < n; ++i) {
                int read = 0;
                for (size_t k = at; k < end; ++k) {
                    model::PrefillRequest p;
                    p.tokens = text[(size_t) i].data() + pos + read;
                    p.n_tokens = s.steps[k];
                    p.pos = pos + read;
                    p.total_tokens = all - read;
                    p.more = k + 1 < end;
                    if (bad("prefill_chunk", ss[(size_t) i]->prefill_chunk(p))) return out;
                    read += s.steps[k];
                }
                ss[(size_t) i]->end_prompt();
            }
            pos += all;
            at = end;
            continue;
        }
        const int rows = -s.steps[at++];
        if (rows <= 0) continue;
        std::vector<std::vector<float>> z((size_t) n, std::vector<float>((size_t) rows * (size_t) vocab));   // (a model may write every row's)
        std::vector<std::vector<int32_t>> picks((size_t) n, std::vector<int32_t>((size_t) rows, -1));
        std::vector<model::DecodeRequest> r((size_t) n);
        for (int i = 0; i < n; ++i) {
            r[(size_t) i].tokens = text[(size_t) i].data() + pos;
            r[(size_t) i].n_tokens = rows;
            r[(size_t) i].pos = pos;
            r[(size_t) i].row_tokens = picks[(size_t) i].data();
            r[(size_t) i].logits = z[(size_t) i].data();
        }
        if (n == 1) {
            if (bad("decode_window", ss[0]->decode_window(r[0]))) return out;
        } else if (bad("round_begin", ss[0]->round_begin(n)) || bad("decode_batch", ss[0]->decode_batch(ss.data(), r.data(), n))) {
            return out;
        }
        const std::vector<int> kept((size_t) n, rows);
        if (bad("decode_kept", ss[0]->decode_kept(ss.data(), kept.data(), n))) return out;
        for (int i = 0; i < n; ++i) {
            out.logits.push_back(std::move(z[(size_t) i]));
            out.picks.insert(out.picks.end(), picks[(size_t) i].begin(), picks[(size_t) i].end());
        }
        pos += rows;
    }
    out.experts = ss[0]->expert_counts();
    if (last) last(*m.model, ss);
    return out;
}

/// Whether the run came to its end with numbers worth comparing: all finite, and no window's logits all alike.
inline bool tiny_sane(const char* what, const TinyRun& r) {
    if (!r.error.empty()) {
        std::fprintf(stderr, "%s: %s\n", what, r.error.c_str());
        return false;
    }
    for (size_t w = 0; w < r.logits.size(); ++w) {
        const auto [lo, hi] = std::minmax_element(r.logits[w].begin(), r.logits[w].begin() + (ptrdiff_t) r.n_vocab);
        const bool finite = std::all_of(r.logits[w].begin(), r.logits[w].end(), [](float v) { return std::isfinite(v); });
        if (finite && *lo < *hi) continue;
        std::fprintf(stderr, "%s: window %zu has %s\n", what, w, finite ? "one value for every token" : "a logit that is no number");
        return false;
    }
    return !r.logits.empty();
}

/// Whether two runs of a script left the same bits; prints what differs.
inline bool tiny_same(const char* what, const TinyRun& a, const TinyRun& b) {
    size_t differ = 0, first = 0;
    double most = 0;
    if (a.logits.size() == b.logits.size())
        for (size_t w = 0; w < a.logits.size(); ++w) {
            const std::vector<float>&x = a.logits[w], &y = b.logits[w];
            if (x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0) continue;
            if (differ++ == 0) first = w;
            for (size_t i = 0; i < std::min(x.size(), y.size()); ++i) most = std::max(most, (double) std::fabs(x[i] - y[i]));
        }
    const bool same = a.error == b.error && a.logits.size() == b.logits.size() && differ == 0 && a.picks == b.picks;
    std::printf("%s: %zu and %zu windows, %zu differ", what, a.logits.size(), b.logits.size(), differ);
    if (differ > 0) std::printf(" (the first: %zu, by at most %g)", first, most);
    std::printf(", the picks %s; experts looked up %lld and %lld, on the card %lld and %lld, from the file %lld and %lld\n",
                a.picks == b.picks ? "are the same" : "differ", (long long) a.experts.lookups, (long long) b.experts.lookups,
                (long long) a.experts.hits, (long long) b.experts.hits, (long long) a.experts.files, (long long) b.experts.files);
    return same;
}

/// Whether two runs of a script agree though the card computed other experts in one than in the other, each side rounding its
/// own way: in three windows of four every logit is within `most` of the window's span. (Random routers leave near ties. A
/// rounding that turns one of them gives other experts to a row, and to the rows that read what it left in the K/V.)
inline bool tiny_near(const char* what, const TinyRun& a, const TinyRun& b, double most) {
    std::vector<double> far;   // [windows] the farthest logit
    bool same = a.error == b.error && !a.logits.empty() && a.logits.size() == b.logits.size();
    for (size_t w = 0; same && w < a.logits.size(); ++w) {
        const std::vector<float>&x = a.logits[w], &y = b.logits[w];
        const size_t n = (size_t) a.n_vocab;   // (the last row's: a model may write every row's)
        same = x.size() == y.size() && x.size() >= n;
        if (!same) break;
        const auto [lo, hi] = std::minmax_element(x.begin(), x.begin() + (ptrdiff_t) n);
        double d = 0;
        for (size_t i = 0; i < n; ++i) d = std::max(d, std::fabs((double) x[i] - y[i]) / std::max(1e-30, (double) *hi - *lo));
        far.push_back(d);
    }
    std::sort(far.begin(), far.end());
    const auto within = [&far](size_t quarters) { return far.empty() ? 0.0 : far[(far.size() - 1) * quarters / 4]; };
    std::printf("%s: %zu windows, the farthest logit within %.4f of the window's span in half of them, %.4f in three of four, "
                "%.4f in all\n", what, a.logits.size(), within(2), within(3), within(4));
    if (same && within(3) <= most) return true;
    std::fprintf(stderr, "%s: the two runs disagree\n", what);
    return false;
}

}  // namespace basalt::testing
