// tests/support/tiny_tier.hpp - what the tests of the families with routed experts (tests/models/file_experts) ask of a tier
// whose visits or lookups read the file: that a window's dropped rows count no use, that its places hold the experts they are
// said to hold, and that a read the drive cannot deliver ends a request and nothing more.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/near_misses.hpp"
#include "basalt/core/window_uses.hpp"
#include "basalt/platform/file.hpp"
#include "support/tiny_run.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <numeric>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace basalt::testing {

/// A decode window of which the sessions keep some rows, as a draft cut short leaves it (core::WindowUses): what the kept rows
/// chose counts as used, what the others chose alone counts as before the window. It has three rows a session at position 0, of
/// which the first session keeps one and a second one two. `tier` has `layers` layers, `uses` is its record and `near_misses`
/// what its routers almost chose (null: the family counts none).
inline bool tiny_counts_kept(const char* what, const core::ExpertTier& tier, int layers, const core::WindowUses& uses,
                             const core::NearMisses* near_misses, const std::vector<model::ModelSession*>& ss, int32_t n_vocab) {
    constexpr int kRows = 3;
    const int n = (int) ss.size(), experts = tier.experts_per_layer();
    const auto fails = [what](const char* why) {
        std::fprintf(stderr, "%s: %s\n", what, why);
        return false;
    };
    std::vector<int32_t> all((size_t) experts);
    std::iota(all.begin(), all.end(), 0);
    using Uses = std::vector<core::ExpertTier::Recency>;
    const auto count = [&] {
        Uses u((size_t) layers * (size_t) experts);
        for (int l = 0; l < layers; ++l) tier.stamps_of(l, all.data(), experts, u.data() + (size_t) l * (size_t) experts);
        return u;
    };
    const std::vector<int32_t> text = tiny_script({-n * kRows}, n_vocab, 13).tokens;
    std::vector<int32_t> picks(text.size());
    std::vector<model::DecodeRequest> r((size_t) n);
    std::vector<int> kept((size_t) n);
    int all_kept = 0;
    for (int i = 0; i < n; ++i) {
        r[(size_t) i].tokens = text.data() + i * kRows;
        r[(size_t) i].n_tokens = kRows;
        r[(size_t) i].row_tokens = picks.data() + i * kRows;
        all_kept += kept[(size_t) i] = 1 + i % 2;
    }
    const Uses before = count();
    const bool ran = n == 1 ? ss[0]->decode_window(r[0]).ok()
                            : ss[0]->round_begin(n).ok() && ss[0]->decode_batch(ss.data(), r.data(), n).ok();
    if (!ran) return fails("a window of rows to drop failed");
    std::vector<std::vector<int32_t>> chosen;
    for (int l = 0; l < layers; ++l) chosen.push_back(uses.picks(l));
    const int64_t noted = near_misses ? near_misses->noted() : 0;
    if (!ss[0]->decode_kept(ss.data(), kept.data(), n).ok()) return fails("the kept rows failed");
    const Uses after = count();
    int64_t used = 0, dropped = 0, wrong = 0;
    for (int l = 0; l < layers; ++l) {
        const std::vector<int32_t>& ids = chosen[(size_t) l];
        const size_t k = ids.size() / text.size();
        if (k == 0 || ids.size() % text.size() != 0) return fails("a layer's record is not the window's");
        std::vector<uint8_t> named((size_t) experts, 0), keeps((size_t) experts, 0);
        for (size_t i = 0; i < ids.size(); ++i) {
            const int row = (int) (i / k);
            if (ids[i] < 0) continue;
            named[(size_t) ids[i]] = 1;
            if (row % kRows < kept[(size_t) (row / kRows)]) keeps[(size_t) ids[i]] = 1;
        }
        for (int e = 0; e < experts; ++e) {
            const size_t at = (size_t) l * (size_t) experts + (size_t) e;
            used += keeps[(size_t) e];
            dropped += named[(size_t) e] && !keeps[(size_t) e];
            wrong += (after[at].last > before[at].last) != (keeps[(size_t) e] != 0);
        }
    }
    std::printf("%s: of a window's experts %lld count as used, %lld of dropped rows alone do not, %lld are wrong\n", what,
                (long long) used, (long long) dropped, (long long) wrong);
    if (used == 0 || dropped == 0 || wrong != 0) return fails("the uses are not those of the kept rows");
    if (near_misses && near_misses->noted() - noted != all_kept) return fails("the near misses are not those of the kept rows");
    return true;
}

/// Every RAM place and card slot of a tier at rest holds the bytes of the expert it is said to hold, and at least `least` slots
/// hold one: `at(l, e)` says where the file `path` has that expert, its offset and its bytes.
inline bool tiny_places_hold(const char* what, core::ExpertTier& tier, int layers, const std::string& path,
                             const std::function<std::pair<uint64_t, uint64_t>(int l, int e)>& at, int64_t least = 1) {
    tier.settle();
    const int fd = platform::open_fd_utf8(path);
    std::vector<uint8_t> want, got;
    int64_t in_ram = 0, on_card = 0, wrong = fd < 0;
    for (int l = 0; l < layers && fd >= 0; ++l)
        for (int e = 0; e < tier.experts_per_layer(); ++e) {
            const auto [off, bytes] = at(l, e);
            want.resize((size_t) bytes);
            got.resize((size_t) bytes);
            wrong += !platform::pread_all(fd, want.data(), bytes, off);
            if (tier.read_host(l, e, got.data())) {
                ++in_ram;
                wrong += got != want;
            }
            if (const uint8_t* dev = tier.locate(l, e).dev) {
                ++on_card;
                wrong += cudaMemcpy(got.data(), dev, (size_t) bytes, cudaMemcpyDeviceToHost) != cudaSuccess || got != want;
            }
        }
    if (fd >= 0) platform::close_fd(fd);
    std::printf("%s: %lld experts in RAM and %lld on the card, %lld not what the pack holds\n", what, (long long) in_ram,
                (long long) on_card, (long long) wrong);
    if (in_ram > 0 && on_card >= least && wrong == 0) return true;
    std::fprintf(stderr, "%s: %s\n", what, wrong ? "a place holds another expert" : "the tier holds too few experts");
    return false;
}

/// `req` for a card so short of room that a long prompt borrows the experts' slots: its reserve is what a start with `req`
/// leaves free, but for `spare` bytes.
inline model::LoadRequest tiny_short_of_room(const model::ModelAdapter& adapter, model::LoadRequest req, uint64_t spare) {
    size_t left = 0, total = 0;
    (void) tiny_run(adapter, req, {}, "", [&](model::LoadedModel&, const std::vector<model::ModelSession*>&) {
        if (core::gpu_mem_info(&left, &total) != cudaSuccess) left = 0;
    });
    req.vram_reserve_given = true;
    req.vram_reserve_mib = left > spare ? (int) ((left - spare) >> 20) : 0;
    return req;
}

/// Experts the drive cannot deliver: a chunk with more to come and a window that need them end with an error, and the session
/// reads `script` once the file has its bytes. The pack at `path` is cut short at `cut`, ahead of some layer's experts, which
/// are zeros from here on: a test's last run. `look`: called with the model before that.
inline bool tiny_lost_reads(const char* what, const model::ModelAdapter& adapter, const model::LoadRequest& req,
                            const std::string& path, uint64_t cut, const TinyScript& script,
                            const std::function<void(model::LoadedModel&)>& look = {}) {
    // A writer holds the pack from before the start, so that it can be cut short: where the system lets nobody change a file
    // that is read around its cache, the experts and the token rows come through the cache here.
    std::FILE* const writer = platform::open_file_utf8(path, "r+b");
    bool refused = false;
    const TinyRun run = tiny_run(adapter, req, script, "", [&](model::LoadedModel& m, const std::vector<model::ModelSession*>& ss) {
        if (look) look(m);
        const std::vector<int32_t> text = tiny_script({300, -8}, (int32_t) m.desc().n_vocab, 7).tokens;
        std::error_code whole_err, cut_err, back_err;
        const uintmax_t whole = std::filesystem::file_size(path, whole_err);
        std::filesystem::resize_file(path, cut, cut_err);
        model::PrefillRequest p;
        p.tokens = text.data();
        p.n_tokens = p.total_tokens = 300;
        p.more = true;
        const model::Result chunk = ss[0]->prefill_chunk(p);
        std::vector<int32_t> picks(8);
        model::DecodeRequest r;
        r.tokens = text.data() + 300;
        r.n_tokens = 8;
        r.row_tokens = picks.data();
        const model::Result rows = ss[0]->decode_window(r);
        std::filesystem::resize_file(path, whole, back_err);
        refused = !whole_err && !cut_err && !back_err && chunk.status == model::Status::Error && rows.status == model::Status::Error;
        std::printf("%s: a chunk: %s; a window: %s\n", what, chunk.message.c_str(), rows.message.c_str());
    });
    if (writer) std::fclose(writer);
    if (!refused) std::fprintf(stderr, "%s: a request went on without its experts\n", what);
    return tiny_sane(what, run) && refused && writer != nullptr && run.experts.files > 0;
}

}  // namespace basalt::testing
