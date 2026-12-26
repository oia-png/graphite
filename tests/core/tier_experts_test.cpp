// tests/core/tier_experts_test.cpp - core::TierExperts over synthetic packs: whatever the placement did in between, a window's
// pairs hold the rows the pack's own bytes give, bit for bit: the card's kernels' for an expert on the card, the pool's for
// the others. File experts read by the visits or through the mapped file, places the driver does not know, down matrices by
// hidden unit, windows launched one behind the other, RAM given back in between, reads the drive cannot deliver, and a card
// that holds every expert (needs a GPU).
#include "basalt/core/tier_experts.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            if (++g_fail <= 20) std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
        }                                                                     \
    } while (0)

namespace {
constexpr int kLayers = 4, kExperts = 64, kTopK = 4, kRam = 12, kSlots = 5, kFf = 256, kRows = 8, kPairs = kRows * kTopK;

template <class T>
T* device(size_t n) {
    T* p = nullptr;
    CHECK(cudaMalloc(&p, n * sizeof(T)) == cudaSuccess);
    return p;
}
template <class T>
T* pinned(size_t n) {
    T* p = nullptr;
    CHECK(cudaHostAlloc((void**) &p, n * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    return p;
}

/// The experts of one format in a pack of their own, on disk and whole on the card.
struct Pack {
    int type, width;
    float relu2;   // > 0: gateless
    kernels::NativeExpertLayout layout;
    std::string path, cut;   // cut: without the last expert
    std::vector<uint8_t> data;
    uint8_t* card = nullptr;

    Pack(const char* name, int type_, int width_, float relu2_) : type(type_), width(width_), relu2(relu2_) {
        layout = kernels::native_expert_layout(type, type, width, kFf);
        if (relu2 > 0) kernels::native_expert_gateless(layout, relu2);
        data.resize((size_t) kLayers * kExperts * layout.bytes);
        std::mt19937 rng(7);
        if (type == 39)   // MXFP4: an exponent byte and 32 four-bit values
            for (size_t i = 0; i + 17 <= data.size(); i += 17) {
                data[i] = (uint8_t) (119 + rng() % 3);
                for (int j = 1; j < 17; ++j) data[i + (size_t) j] = (uint8_t) rng();
            }
        else   // Q8_0: an FP16 scale and 32 codes
            for (size_t i = 0; i + 34 <= data.size(); i += 34) {
                const uint16_t scale = (uint16_t) (0x2C00 + rng() % 0x400);
                std::memcpy(&data[i], &scale, 2);
                for (int j = 0; j < 32; ++j) data[i + 2 + (size_t) j] = (uint8_t) rng();
            }
        path = std::string(BASALT_TEST_TMPDIR) + "/tier_experts_test_" + name + ".bin";
        cut = path + ".cut";
        std::ofstream(path, std::ios::binary | std::ios::trunc).write((const char*) data.data(), (std::streamsize) data.size());
        std::ofstream(cut, std::ios::binary | std::ios::trunc).write((const char*) data.data(), (std::streamsize) (data.size() - layout.bytes));
        card = device<uint8_t>(data.size());
        CHECK(cudaMemcpy(card, data.data(), data.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    }
    ~Pack() { cudaFree(card); }
    const uint8_t* expert(int l, int e) const { return data.data() + ((size_t) l * kExperts + (size_t) e) * layout.bytes; }
};

struct Arm {
    const char* name;
    bool units;          // the gateless pack
    bool visits;         // the visits read the file experts (else the pool reads the mapped file)
    int pageable_from;   // the layers from here on have places the driver does not know (-1: none)
    bool scaled;         // the rows go to the host times a scale, as the card's own experts get them
    bool early;          // the hand-off's kernels as programmatic dependents
    bool all;            // every expert at home on the card, for good
};

/// One window's rows, choices and results: two of them, as a window may be launched while the one before still runs.
struct Window {
    int rows = 0, width;
    float *h_x, *h_in, *x, *in, *out, *h_out, *ref, *h_ref, *h_z;
    int32_t *h_ids, *ids;
    unsigned long long *tab, *h_tab;
    cudaEvent_t late = nullptr;   // all its layers but the last are done

    explicit Window(int w) : width(w) {
        CHECK(cudaEventCreate(&late) == cudaSuccess);
        const size_t x_n = (size_t) kLayers * kRows * w, out_n = (size_t) kLayers * kPairs * w, tab_n = (size_t) kLayers * kExperts;
        h_x = pinned<float>(x_n), h_in = pinned<float>(x_n), x = device<float>(x_n), in = device<float>(x_n);
        out = device<float>(out_n), h_out = pinned<float>(out_n), ref = device<float>(out_n), h_ref = pinned<float>(out_n);
        h_ids = pinned<int32_t>((size_t) kLayers * kPairs), ids = device<int32_t>((size_t) kLayers * kPairs);
        tab = device<unsigned long long>(tab_n), h_tab = pinned<unsigned long long>(tab_n);
        h_z = pinned<float>((size_t) kLayers * 8 * kExperts);
    }
    ~Window() {
        cudaEventDestroy(late);
        for (void* p : {(void*) x, (void*) in, (void*) out, (void*) ref, (void*) ids, (void*) tab}) cudaFree(p);
        for (void* p : {(void*) h_x, (void*) h_in, (void*) h_out, (void*) h_ref, (void*) h_ids, (void*) h_tab, (void*) h_z}) cudaFreeHost(p);
    }
};

/// The card's own experts of a layer's pairs, by the addresses in `tab`.
struct CardExperts {
    const kernels::NativeExpertLayout& L;
    void *xq, *scratch;
    unsigned long long* ptr;
    int32_t *start, *n_groups, *dst, *tok;

    explicit CardExperts(const kernels::NativeExpertLayout& layout) : L(layout) {
        xq = device<uint8_t>((size_t) kRows * (size_t) L.n_embd / 32 * 36);
        scratch = device<uint8_t>(kernels::native_expert_scratch_bytes(L, kPairs));
        ptr = device<unsigned long long>(kPairs);
        start = device<int32_t>(kPairs + 2), n_groups = device<int32_t>(1), dst = device<int32_t>(kPairs), tok = device<int32_t>(kPairs);
    }
    ~CardExperts() {
        for (void* p : {xq, scratch, (void*) ptr, (void*) start, (void*) n_groups, (void*) dst, (void*) tok}) cudaFree(p);
    }
    void run(const float* in, const int32_t* ids, int rows, const unsigned long long* tab, float* out, cudaStream_t s) const {
        kernels::quantize_q8_1_rows(in, rows, L.n_embd, xq, s);
        kernels::moe_plan(ids, rows, kTopK, kExperts, tab, ptr, start, n_groups, dst, tok, s);
        kernels::native_expert_grouped(L, ptr, start, n_groups, dst, tok, (int64_t) rows * kTopK, (int64_t) rows * kTopK, xq, scratch, out, s);
    }
};

struct Counts {
    int64_t card = 0, host = 0, wrong = 0;
};

/// The window's pairs against the pack's own bytes: the card's kernels' rows for the experts its tables had on the card, the
/// pool's for the others.
void verify(const Window& w, const Pack& pack, core::ExpertTier& tier, const CardExperts& card, const unsigned long long* full,
            cudaStream_t s, Counts& c) {
    namespace cpu = kernels::cpu;
    const size_t W = (size_t) w.width;
    for (int l = 0; l < kLayers; ++l)
        card.run(w.in + (size_t) l * kRows * W, w.ids + (size_t) l * kPairs, w.rows, full + (size_t) l * kExperts,
                 w.ref + (size_t) l * kPairs * W, s);
    CHECK(cudaMemcpyAsync(w.h_ref, w.ref, (size_t) kLayers * kPairs * W * sizeof(float), cudaMemcpyDeviceToHost, s) == cudaSuccess);
    CHECK(cudaStreamSynchronize(s) == cudaSuccess);
    std::vector<uint8_t> act_mem((size_t) kRows * cpu::kNativeActBytes + 64);
    uint8_t* const acts = (uint8_t*) (((uintptr_t) act_mem.data() + 63) / 64 * 64);
    std::vector<float> want((size_t) kPairs * W);
    for (int l = 0; l < kLayers; ++l) {
        const cpu::NativeFmt& f = tier.fmt(l);
        const int32_t* ids = w.h_ids + (size_t) l * kPairs;
        const unsigned long long* tab = w.h_tab + (size_t) l * kExperts;
        for (int r = 0; r < w.rows; ++r)
            cpu::native_quant_act(f, w.h_in + ((size_t) l * kRows + (size_t) r) * W, acts + (size_t) r * cpu::kNativeActBytes);
        std::vector<cpu::ExpertJobMulti> jobs;
        for (int p = 0; p < w.rows * kTopK; ++p) {
            if (tab[ids[p]]) continue;
            jobs.emplace_back();
            jobs.back().blob = pack.expert(l, ids[p]);
            jobs.back().nact[0] = acts + (size_t) (p / kTopK) * cpu::kNativeActBytes;
            jobs.back().out[0] = want.data() + (size_t) p * W;
            jobs.back().nt = 1;
        }
        if (!jobs.empty() && tier.pool()->start_split_multi_native(f, jobs.data(), (int) jobs.size())) tier.pool()->finish_split_multi_native();
        for (int p = 0; p < w.rows * kTopK; ++p) {
            const bool on_card = tab[ids[p]] != 0;
            ++(on_card ? c.card : c.host);
            const float* ref = on_card ? w.h_ref + ((size_t) l * kPairs + (size_t) p) * W : want.data() + (size_t) p * W;
            if (std::memcmp(w.h_out + ((size_t) l * kPairs + (size_t) p) * W, ref, W * sizeof(float)) != 0) {
                if (++c.wrong <= 5) std::fprintf(stderr, "layer %d pair %d expert %d (%s) differs\n", l, p, ids[p], on_card ? "card" : "host");
            }
        }
    }
}

void run(const Arm& arm, const Pack& pack, cudaStream_t s) {
    const size_t W = (size_t) pack.width;
    const std::string& path = arm.visits ? pack.cut : pack.path;
    int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "test";
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.top_k = kTopK;
    spec.n_embd = pack.width;
    spec.n_ff = kFf;
    for (int l = 0; l < kLayers; ++l) {
        spec.layers.push_back({pack.type, pack.type, (uint64_t) l * kExperts * pack.layout.bytes, pack.layout.bytes, 0.f});
        spec.layers.back().relu2 = pack.relu2;
    }
    spec.path = path;
    spec.fd = fd;
    if (arm.visits)
        spec.release_fd = [&] {
            platform::close_fd(fd);
            fd = -1;
        };
    spec.range = core::FileRange(path, 0, pack.data.size());
    spec.diag_tier_ram = arm.all ? 0 : kRam;   // the rest of the experts stay in the file
    spec.diag_tier_vram = arm.all ? kExperts : kSlots;
    spec.admit_uses = 2;
    spec.claims_per_row = 8;
    if (arm.visits) spec.read_file_experts(/*lookups=*/false, kRows);
    spec.diag_pageable_from = arm.pageable_from;
    core::ExpertTier tier(spec);
    float* const h_rows = pinned<float>((size_t) kPairs * W);
    core::LoadPlan plan;
    std::string err;
    core::ExpertTier::Reserve reserve;
    if (arm.visits) reserve.homes = (uint64_t) 1 << 40;   // no room for homes through a prompt: the slots are copies
    bool ok = tier.open(reserve, h_rows, plan, err);
    if (ok) {
        core::Loader loader;
        ok = loader.run(plan, err) && tier.attach(err);
    }
    if (!ok) std::fprintf(stderr, "open: %s\n", err.c_str());
    CHECK(ok);
    if (!ok) return;
    CHECK(tier.visit_reads() == arm.visits);

    core::TierExpertsSpec ts;
    ts.area = spec.area, ts.name = spec.name;
    ts.n_layers = kLayers;
    ts.n_expert = kExperts, ts.top_k = kTopK, ts.width = pack.width, ts.rows = kRows;
    ts.host_rows = h_rows;
    ts.layout.assign(kLayers, pack.layout);
    ts.blob_bytes.assign(kLayers, pack.layout.bytes);
    ts.moves = !arm.all;
    ts.n_embd = pack.width;
    ts.near_misses = true;
    std::unique_ptr<core::TierExperts> ex = core::TierExperts::make(ts, tier, err);
    if (!ex) std::fprintf(stderr, "make: %s\n", err.c_str());
    CHECK(ex != nullptr);
    if (!ex) return;
    CHECK(ex->off_card() == !arm.all);
    CHECK((ex->near_logits(0, kRows) != nullptr) == arm.visits && ex->near_logits(0, kRows + 1) == nullptr);

    std::vector<unsigned long long> addr((size_t) kLayers * kExperts);
    for (size_t i = 0; i < addr.size(); ++i) addr[i] = (unsigned long long) (pack.card + i * pack.layout.bytes);
    unsigned long long* const full = device<unsigned long long>(addr.size());
    CHECK(cudaMemcpy(full, addr.data(), addr.size() * 8, cudaMemcpyHostToDevice) == cudaSuccess);
    std::mt19937 rng(11);
    std::vector<float> scale(W, 1.f);
    if (arm.scaled)
        for (float& v : scale) v = 0.5f + (float) (rng() % 1000) / 1000.f;
    float* const d_scale = device<float>(W);
    CHECK(cudaMemcpy(d_scale, scale.data(), W * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    const CardExperts card(pack.layout);
    Window wins[2] = {Window(pack.width), Window(pack.width)};
    Counts counts;

    const auto pick = [&] { return (int32_t) std::min<double>(kExperts - 1, kExperts * std::pow((double) (rng() % 10000) / 10000.0, 2.5)); };
    bool lose = false;   // the last layer's first row picks the expert that is not in the file; no other row may
    const auto fill = [&](Window& w, int rows) {
        w.rows = rows;
        for (int l = 0; l < kLayers; ++l)
            for (int t = 0; t < rows; ++t) {
                int32_t* had = w.h_ids + (size_t) l * kPairs + (size_t) t * kTopK;
                for (int j = 0; j < kTopK; ++j) {   // most picks from a few experts, the rest from anywhere
                    int32_t e = pick();
                    while (std::find(had, had + j, e) != had + j || (l == kLayers - 1 && e == kExperts - 1)) e = (e + 1) % kExperts;
                    had[j] = e;
                }
                if (lose && l == kLayers - 1 && t == 0) had[0] = kExperts - 1;
                for (size_t c = 0; c < W; ++c) {
                    const size_t at = ((size_t) l * kRows + (size_t) t) * W + c;
                    w.h_x[at] = (float) ((int) (rng() % 2001) - 1000) / 500.0f;
                    w.h_in[at] = w.h_x[at] * scale[c];
                }
                for (int e = 0; e < kExperts; ++e)   // logits that make those choices, the others less and less near
                    w.h_z[((size_t) l * 8 + (size_t) t) * kExperts + (size_t) e] =
                        std::find(had, had + kTopK, e) != had + kTopK ? 9.0f : -(float) (rng() % 1000) / 100.f;
            }
    };
    // `beside`: begun once that window, still running, is at its last layer. False when the window is refused.
    const auto launch = [&](Window& w, const Window* beside = nullptr) {
        const int rows = w.rows;
        const size_t x_b = (size_t) kLayers * kRows * W * sizeof(float);
        cudaMemcpyAsync(w.x, w.h_x, x_b, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(w.in, w.h_in, x_b, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(w.ids, w.h_ids, (size_t) kLayers * kPairs * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        if (beside) CHECK(cudaEventSynchronize(beside->late) == cudaSuccess);
        if (!ex->begin_window(s, err)) return false;
        for (int l = 0; l < kLayers; ++l) {
            const float *x = w.x + (size_t) l * kRows * W, *in = w.in + (size_t) l * kRows * W;
            const int32_t* ids = w.ids + (size_t) l * kPairs;
            if (ex->off_card()) {   // the router's place for them
                cudaMemcpyAsync(ex->choices(l), ids, (size_t) rows * kTopK * sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
                ids = ex->choices(l);
            }
            float* const out = w.out + (size_t) l * kPairs * W;
            if (float* z = ex->near_logits(l, rows))
                cudaMemcpyAsync(z, w.h_z + (size_t) l * 8 * kExperts, (size_t) rows * kExperts * sizeof(float), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(w.tab + (size_t) l * kExperts, ex->tab(l), kExperts * 8, cudaMemcpyDeviceToDevice, s);
            if (ex->off_card()) ex->ring(l, rows, x, s, arm.scaled ? d_scale : nullptr, arm.early);
            card.run(in, ids, rows, ex->tab(l), out, s);
            if (ex->off_card()) ex->merge(l, rows, out, s, in, (size_t) rows * W * sizeof(float), arm.early);
            if (l == kLayers - 2) CHECK(cudaEventRecord(w.late, s) == cudaSuccess);
        }
        ex->issue_copies();
        ex->end_window(rows, s);
        cudaMemcpyAsync(w.h_out, w.out, (size_t) kLayers * kPairs * W * sizeof(float), cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(w.h_tab, w.tab, (size_t) kLayers * kExperts * 8, cudaMemcpyDeviceToHost, s);
        return true;
    };
    const auto windows = [&](int n) {
        for (int i = 0; i < n; ++i) {
            const bool two = i % 4 == 2;   // the next one behind it, as a prompt's windows go
            const int rows = i % 5 == 4 || i % 8 == 2 ? kRows : 1 + i % 3;
            fill(wins[0], rows);
            if (two) fill(wins[1], kRows);
            CHECK(launch(wins[0]));
            if (two) {
                ex->settle_rows(0, rows);
                CHECK(launch(wins[1], i % 8 == 6 ? &wins[0] : nullptr));
            }
            CHECK(cudaStreamSynchronize(s) == cudaSuccess);
            ex->settle_rows(0, (int) (rng() % (unsigned) (rows + 1)));
            const bool lost = ex->failed(err);
            if (lost) std::fprintf(stderr, "%s\n", err.c_str());
            CHECK(!lost);
            verify(wins[0], pack, tier, card, full, s, counts);
            if (two) verify(wins[1], pack, tier, card, full, s, counts);
            if (i % 13 == 12) CHECK(ex->prompt_begin(s, err));
        }
        CHECK(counts.wrong == 0);
    };
    const std::vector<int32_t> placed = tier.residency_table();
    windows(arm.all ? 10 : 50);
    CHECK(counts.card > 0 && (counts.host > 0) == !arm.all);
    CHECK(arm.all || tier.residency_table() != placed);   // the windows' choices moved experts to the card
    CHECK(arm.all || tier.file_lookups() > 0);
    if (arm.visits) {   // a read the drive cannot deliver costs its own window and none after a call that told of it
        for (int i = 0; i < 12; ++i) {
            lose = true;
            fill(wins[0], i % 3 == 0 ? 3 : kRows);
            lose = false;
            fill(wins[1], kRows);
            CHECK(launch(wins[0]));
            const bool told = i % 2 == 1 && !launch(wins[1], &wins[0]);   // (begun beside the visit that waits for the read)
            CHECK(cudaStreamSynchronize(s) == cudaSuccess);
            ex->settle_rows(0, 0);
            CHECK(told || (i % 4 < 2 ? ex->failed(err) : !ex->begin_window(s, err)));
            CHECK(!err.empty());
            err.clear();
            windows(i < 4 ? 20 : 3);
        }
    }
    if (arm.visits && arm.pageable_from >= 0) {   // other programs take RAM, then leave it again
        const uint64_t floor = 8ull << 30;
        CHECK(ex->prompt_begin(s, err));
        tier.follow_ram(floor, floor, 1000);
        const int64_t shut = tier.places_shut();
        CHECK(shut > 0);
        windows(20);
        CHECK(ex->prompt_begin(s, err));
        tier.follow_ram(floor + (4ull << 30), floor, 2000);
        tier.follow_ram(floor + (4ull << 30), floor, 2000 + platform::ElasticRam::kSteadyMs);
        CHECK(tier.places_shut() == 0);
        windows(20);
    }
    ex.reset();
    std::printf("tier_experts_test: %s: %lld pairs on the card, %lld by the host, %lld wrong\n", arm.name, (long long) counts.card,
                (long long) counts.host, (long long) counts.wrong);
    for (void* p : {(void*) full, (void*) d_scale}) cudaFree(p);
    tier.settle();
    cudaFreeHost(h_rows);
    if (fd >= 0) platform::close_fd(fd);
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("tier_experts_test: no GPU, skipped\n");
        return 77;
    }
    cudaStream_t s = nullptr;
    CHECK(cudaStreamCreate(&s) == cudaSuccess);
    {
        const Pack gated("gated", 8, 256, 0.f), gateless("gateless", 39, 768, 16.f);
        CHECK(kernels::native_expert_supported(8, 8, 256, kFf) && kernels::native_expert_supported(39, 39, 768, kFf));
        for (const Arm& arm : {Arm{"visits read the file", false, true, -1, false, false, false},
                               Arm{"by hidden unit, pageable places", true, true, 1, false, false, false},
                               Arm{"a scale, programmatic dependents", false, true, 0, true, true, false},
                               Arm{"the mapped file", false, false, -1, true, true, false},
                               Arm{"every expert on the card", true, false, -1, false, false, true}})
            run(arm, arm.units ? gateless : gated, s);
    }
    cudaStreamDestroy(s);
    if (g_fail) std::fprintf(stderr, "tier_experts_test: %d failed\n", g_fail);
    return g_fail ? 1 : 0;
}
