// tests/core/expert_tier_lookup_reads_test.cpp - with ExpertTierSpec::lookup_reads a lookup is its layer's visit: the picks
// only the file holds are read into places of the one pool, no pick of the lookup and no copy's source loses its place,
// and the CPU computes the same rows as from the pack itself, whether the places are known to the driver or not, RAM is
// given back to other programs in between, or a read failed before (needs a GPU).
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/window_uses.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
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
constexpr int kLayers = 4, kExperts = 40, kTopK = 4, kRam = 12, kSlots = 5, kDim = 256, kQ8 = 8, kMaxT = 8;

struct Arm {
    const char* name;
    int ram, pageable_from;
    bool homes, by_cache;   // the card has room for homes; --resident-budget-gib leaves the file cache room, so the file stays mapped
    int slots = kSlots;     // the card's experts a layer
};
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_lookup_reads_test: no GPU, skipped\n");
        return 77;
    }
    if (core::current_device_unified_memory()) {
        std::printf("expert_tier_lookup_reads_test: a card without memory of its own keeps the file mapped, skipped\n");
        return 77;
    }
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kQ8, kQ8, kDim, kDim);
    const uint64_t blob = L.bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_lookup_reads_test.bin";
    // Q8_0 rows: blocks of an FP16 scale and 32 codes; every expert its own numbers
    std::vector<uint8_t> data((size_t) kLayers * kExperts * blob);
    std::mt19937 rng(7);
    for (size_t i = 0; i + 34 <= data.size(); i += 34) {
        const uint16_t scale = (uint16_t) (0x2C00 + rng() % 0x400);   // 0.07 to 0.14
        std::memcpy(&data[i], &scale, 2);
        for (int j = 0; j < 32; ++j) data[i + 2 + (size_t) j] = (uint8_t) rng();
    }
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) (data.size() - blob));   // the last expert is lost: no window picks it
    }
    const auto expected = [&](int l, int e) { return data.data() + ((size_t) l * kExperts + (size_t) e) * blob; };

    for (const Arm& arm : {Arm{"copies", kRam, -1, false, false}, Arm{"homes", kRam, -1, true, false},
                           Arm{"copies, pageable places", kRam, 1, false, false}, Arm{"homes, pageable places", kRam, 0, true, false},
                           Arm{"places for no whole window", 4, -1, false, true},
                           Arm{"a card with less than a token's experts", kRam, -1, true, true, kTopK - 1}}) {
        int fd = platform::open_fd_utf8(path);
        CHECK(fd >= 0);
        if (fd < 0) return 1;
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = kTopK;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ8, kQ8, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        bool released = false;
        spec.release_fd = [&] {
            platform::close_fd(fd);
            fd = -1;
            released = true;
        };
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = arm.ram;   // the rest of the experts stay in the file
        spec.diag_tier_vram = arm.slots;
        spec.admit_uses = 2;
        spec.claims_per_row = 8;
        spec.read_file_experts(/*lookups=*/true);
        spec.diag_pageable_from = arm.pageable_from;
        core::ExpertTier tier(spec);
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, kMaxT * kTopK * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        if (!arm.homes) reserve.homes = (uint64_t) 1 << 40;   // no room for homes through a prompt: the slots are copies
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "open: %s\n", err.c_str());
        CHECK(ok);
        if (!ok) return 1;
        // where there is room for homes too, the lookups have the card hold copies, if it can hold a token's
        CHECK(tier.main_card_homes() == (arm.slots < kTopK ? arm.slots : 0));
        CHECK(tier.visit_reads() == !arm.by_cache);
        if (tier.visit_reads()) {   // the card starts with other experts than the places
            int64_t slots = 0, twice = 0;
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e)
                    if (tier.locate(l, e).dev) ++slots, twice += tier.place_of(l, e) >= 0;
            CHECK(slots == kLayers * kSlots && twice == 0);
        }
        CHECK(tier.file_mapped() == arm.by_cache);
        CHECK(released == (tier.visit_reads() && tier.file_reads().unbuffered()));

        const auto places_hold = [&] {   // every expert with a RAM place or a card slot has its own bytes there
            std::vector<uint8_t> got(blob);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    if (tier.place_of(l, e) >= 0 && std::memcmp(tier.host_blob(l, e), expected(l, e), blob) != 0) return false;
                    if (const uint8_t* dev = tier.locate(l, e).dev)
                        if (cudaMemcpy(got.data(), dev, blob, cudaMemcpyDeviceToHost) != cudaSuccess ||
                            std::memcmp(got.data(), expected(l, e), blob) != 0)
                            return false;
                }
            return true;
        };
        CHECK(places_hold());

        kernels::cpu::NativeFmt fmt = tier.fmt(0);
        std::vector<uint8_t> act((size_t) kMaxT * ((fmt.act_bytes + 63) / 64 * 64) + 64);
        uint8_t* const acts = (uint8_t*) (((uintptr_t) act.data() + 63) / 64 * 64);
        const size_t act_stride = (fmt.act_bytes + 63) / 64 * 64;
        std::vector<float> x((size_t) kMaxT * kDim), rows((size_t) kMaxT * kTopK * kDim), want((size_t) kMaxT * kTopK * kDim);
        // most picks from a few experts, the rest from anywhere
        const auto pick = [&](int n) { return (int32_t) std::min<double>(n - 1, n * std::pow((double) (rng() % 10000) / 10000.0, 2.5)); };
        int64_t from_file = 0, on_card = 0, wrong = 0;
        const auto window = [&](int T) {
            tier.begin_token(T);
            for (int l = 0; l < kLayers; ++l) {
                const int n = l + 1 == kLayers ? kExperts - 1 : kExperts;
                for (float& v : x) v = (float) ((int) (rng() % 2001) - 1000) / 500.0f;
                // the window's distinct experts, each with its (token, output row) entries
                std::vector<int32_t> ids;
                std::vector<std::vector<std::pair<int, int>>> uses;
                for (int t = 0; t < T; ++t)
                    for (int j = 0, had[kTopK]; j < kTopK; ++j) {
                        int32_t e = pick(n);
                        while (std::find(had, had + j, e) != had + j) e = (e + 1) % n;
                        had[j] = e;
                        const size_t at = (size_t) (std::find(ids.begin(), ids.end(), e) - ids.begin());
                        if (at == ids.size()) {
                            ids.push_back(e);
                            uses.emplace_back();
                        }
                        uses[at].push_back({t, t * kTopK + j});
                    }
                std::vector<int> start{0}, tok, row;
                for (const auto& u : uses) {
                    for (const auto& [t, r] : u) {
                        tok.push_back(t);
                        row.push_back(r);
                    }
                    start.push_back((int) tok.size());
                }
                core::ExpertTier::Lookup lk;
                if (!tier.lookup(l, ids.data(), (int) ids.size(), lk, err)) {
                    std::fprintf(stderr, "lookup: %s\n", err.c_str());
                    CHECK(false);
                    return;
                }
                std::fill(rows.begin(), rows.end(), 0.0f);
                std::fill(want.begin(), want.end(), 0.0f);
                for (size_t i = 0; i < ids.size(); ++i) {
                    CHECK((lk.dev[i] != nullptr) != (lk.host[i] != nullptr));   // a card slot or host bytes
                    CHECK(!lk.reading[i] || lk.host[i]);
                    from_file += lk.reading[i];
                    on_card += lk.dev[i] != nullptr;
                    if (lk.host[i] && !lk.reading[i]) wrong += std::memcmp(lk.host[i], expected(l, ids[i]), blob) != 0;
                }
                tier.start_cpu_rows(l, x.data(), lk, start.data(), tok.data(), row.data(), rows.data());
                tier.finish_cpu();
                CHECK(tier.await_reads(err));
                tier.start_cpu_rows(l, x.data(), lk, start.data(), tok.data(), row.data(), rows.data(), /*reading=*/true);
                tier.finish_cpu();
                // the same rows from the pack's bytes
                std::vector<kernels::cpu::ExpertJobMulti> jobs;
                for (int t = 0; t < T; ++t) kernels::cpu::native_quant_act(fmt, x.data() + (size_t) t * kDim, acts + (size_t) t * act_stride);
                for (size_t i = 0; i < ids.size(); ++i) {
                    if (lk.dev[i]) continue;
                    CHECK(std::memcmp(lk.host[i], expected(l, ids[i]), blob) == 0);   // in its place until the next lookup
                    for (int j = start[i]; j < start[i + 1]; ++j) {
                        if ((j - start[i]) % kernels::cpu::MAXT == 0) {
                            jobs.emplace_back();
                            jobs.back().blob = expected(l, ids[i]);
                        }
                        kernels::cpu::ExpertJobMulti& jb = jobs.back();
                        jb.nact[jb.nt] = acts + (size_t) tok[(size_t) j] * act_stride;
                        jb.out[jb.nt++] = want.data() + (size_t) row[(size_t) j] * kDim;
                    }
                }
                if (!jobs.empty() && tier.pool()->start_split_multi_native(fmt, jobs.data(), (int) jobs.size()))
                    tier.pool()->finish_split_multi_native();
                wrong += std::memcmp(rows.data(), want.data(), rows.size() * sizeof(float)) != 0;
                tier.promote(l, lk);
            }
        };
        const auto windows = [&](int n) {
            for (int w = 0; w < n; ++w) window(w % 5 == 4 ? kMaxT : 1 + w % 3);
            CHECK(wrong == 0);
        };
        {   // a row nobody kept leaves no use behind, a kept one counts once
            const int32_t ids[3] = {1, 7, 11};
            const uint8_t none = 0, one = 1;
            const auto uses = [&] {
                std::vector<core::ExpertTier::Recency> u(3);
                tier.stamps_of(0, ids, 3, u.data());
                return u;
            };
            core::ExpertTier::Lookup lk;
            const auto before = uses();
            tier.begin_token(1);
            CHECK(tier.lookup(0, ids, 3, lk, err) && tier.await_reads(err));
            const auto counted = uses();
            CHECK(!(counted == before));
            tier.stamp_rows(0, ids, 1, 3, &none, ids, 3, before.data());
            CHECK(uses() == before);
            tier.stamp_rows(0, ids, 1, 3, &one, ids, 3, before.data());
            CHECK(uses() == counted);
        }
        if (tier.visit_reads()) {   // the same for a window of two conversations' rows, over every layer (core::WindowUses)
            const int32_t ids[4 * 2] = {3, 9, 9, 14, 3, 20, 26, -1}, distinct[6] = {3, 9, 14, 20, 26, -1};
            int two[2] = {};   // two sessions (never looked into): rows 0 to 2 are the first one's, row 3 the other's
            model::ModelSession* const both[2] = {reinterpret_cast<model::ModelSession*>(&two[0]),
                                                  reinterpret_cast<model::ModelSession*>(&two[1])};
            core::WindowUses w;
            const auto window_of_four = [&](int kept_a, int kept_b, std::vector<core::ExpertTier::Recency>* was) {
                std::vector<core::ExpertTier::Recency> now((size_t) kLayers * 5);
                const auto look = [&](std::vector<core::ExpertTier::Recency>& out) {
                    for (int l = 0; l < kLayers; ++l) tier.stamps_of(l, distinct, 5, out.data() + (size_t) l * 5);
                };
                was->resize(now.size());
                look(*was);
                w.begin();
                for (int r = 0; r < 3; ++r) w.add(both[0], r);
                w.add(both[1], 0);
                tier.begin_token(4);
                for (int l = 0; l < kLayers; ++l) {
                    core::ExpertTier::Lookup lk;
                    w.before(tier, l, ids, 4, 2, distinct, 6);
                    CHECK(w.picks(l) == std::vector<int32_t>(ids, ids + 8));
                    CHECK(tier.lookup(l, distinct, 5, lk, err) && tier.await_reads(err));   // (the last one names no expert)
                }
                const int kept[2] = {kept_a, kept_b};
                w.keep(tier, nullptr, both, kept, 2);
                CHECK(w.rows() == 0);
                look(now);
                return now;
            };
            std::vector<core::ExpertTier::Recency> was;
            std::vector<core::ExpertTier::Recency> now = window_of_four(1, 1, &was);   // rows 0 and 3
            for (int l = 0; l < kLayers; ++l) {
                const core::ExpertTier::Recency *o = &was[(size_t) l * 5], *n = &now[(size_t) l * 5];
                CHECK(n[0].last > o[0].last && n[1].last == n[0].last && n[4].last > n[0].last);   // 3 and 9, then the other's 26
                CHECK(n[2] == o[2] && n[3] == o[3]);                                               // 14 and 20: of rows not kept
            }
            now = window_of_four(0, 0, &was);
            CHECK(now == was);
            now = window_of_four(3, 1, &was);
            for (int i = 0; i < kLayers * 5; ++i) CHECK(now[(size_t) i].last > was[(size_t) i].last);
        }
        windows(60);
        CHECK(from_file > 0 && on_card > 0);
        tier.settle();
        CHECK(places_hold());
        windows(60);

        // a read that fails costs its own window, whether that waits for it or not, and none after it
        if (tier.visit_reads()) {
            for (const bool waits : {true, false}) {
                const int32_t lost[2] = {0, kExperts - 1};
                core::ExpertTier::Lookup lk;
                tier.begin_token(1);
                CHECK(tier.lookup(kLayers - 1, lost, 2, lk, err) && lk.reading[1]);
                if (waits) CHECK(!tier.await_reads(err));
                else tier.settle();
                windows(10);
                CHECK(tier.place_of(kLayers - 1, kExperts - 1) < 0);
            }
            CHECK(tier.file_reads().unbuffered());
        }

        // other programs take RAM: the places the driver does not know go back, the lookups go on in what is left
        if (arm.pageable_from >= 0) {
            const uint64_t floor = 8ull << 30;
            tier.settle();
            {   // ... also while the workers still compute from places
                const int32_t ids[2] = {2, 5};
                const int start[3] = {0, 1, 2}, tok[2] = {0, 0}, row[2] = {0, 1};
                core::ExpertTier::Lookup lk;
                tier.begin_token(1);
                CHECK(tier.lookup(0, ids, 2, lk, err) && tier.await_reads(err));
                std::fill(lk.reading, lk.reading + 2, false);
                std::fill(rows.begin(), rows.end(), 0.0f);
                tier.start_cpu_rows(0, x.data(), lk, start, tok, row, rows.data());
                tier.follow_ram(floor, floor, 1000);
                std::vector<kernels::cpu::ExpertJobMulti> jobs;
                kernels::cpu::native_quant_act(fmt, x.data(), acts);
                std::fill(want.begin(), want.end(), 0.0f);
                for (int i = 0; i < 2; ++i) {
                    if (lk.dev[i]) continue;
                    jobs.emplace_back();
                    jobs.back().blob = expected(0, ids[i]);
                    jobs.back().nact[0] = acts;
                    jobs.back().out[0] = want.data() + (size_t) i * kDim;
                    jobs.back().nt = 1;
                }
                if (!jobs.empty() && tier.pool()->start_split_multi_native(fmt, jobs.data(), (int) jobs.size()))
                    tier.pool()->finish_split_multi_native();
                CHECK(std::memcmp(rows.data(), want.data(), rows.size() * sizeof(float)) == 0);
            }
            const int64_t shut = tier.places_shut();
            CHECK(shut > 0 && kLayers * (kRam + 1) - shut > kExperts);
            windows(40);
            tier.settle();
            CHECK(places_hold());
            tier.follow_ram(floor + (4ull << 30), floor, 2000);
            tier.follow_ram(floor + (4ull << 30), floor, 2000 + platform::ElasticRam::kSteadyMs);
            CHECK(tier.places_shut() == 0);
            windows(40);
            std::printf("expert_tier_lookup_reads_test: %lld places given back and taken again\n", (long long) shut);
        }
        tier.settle();
        CHECK(places_hold());
        std::printf("expert_tier_lookup_reads_test: %s: %lld picks read from the file, %lld on the card\n", arm.name, (long long) from_file,
                    (long long) on_card);
        cudaFreeHost(h_rows);
        if (fd >= 0) platform::close_fd(fd);
    }
    // two tiers on one descriptor: the one with every expert in memory does not keep it open for the other's reads
    {
        int fd = platform::open_fd_utf8(path);
        const auto spec_of = [&](int lo, int ram) {
            core::ExpertTierSpec s;
            s.area = "basalt test";
            s.name = "test";
            s.n_layers = kLayers / 2;
            s.n_expert = kExperts;
            s.top_k = kTopK;
            s.n_embd = s.n_ff = kDim;
            for (int l = lo; l < lo + kLayers / 2; ++l) s.layers.push_back({kQ8, kQ8, (uint64_t) l * kExperts * blob, blob, 0.f});
            s.path = path;
            s.fd = fd;
            s.range = core::FileRange(path, 0, data.size());
            s.diag_tier_ram = ram;
            s.diag_tier_vram = kSlots;
            s.read_file_experts(/*lookups=*/true);
            s.lookup_rows = 1;   // a window of one row: its picks fit the places of two layers
            return s;
        };
        core::ExpertTier whole(spec_of(0, kExperts)), part(spec_of(kLayers / 2, kRam));
        core::ExpertTier::Reserve reserve;
        reserve.homes = (uint64_t) 1 << 40;
        core::LoadPlan plan;
        core::Loader loader;
        std::string err;
        const bool ok = whole.open(reserve, nullptr, plan, err) && part.open(reserve, nullptr, plan, err) && loader.run(plan, err) &&
                        whole.attach(err) && part.attach(err);
        if (!ok) std::fprintf(stderr, "two tiers: %s\n", err.c_str());
        CHECK(ok);
        if (ok) {
            loader.close_files();
            CHECK(!whole.visit_reads() && part.visit_reads() && plan.planned_expert_layers == kLayers);
            CHECK(!core::ExpertTier::release_shared_fd({&whole}, fd) && fd >= 0);   // (nothing to gain)
            CHECK(core::ExpertTier::release_shared_fd({&whole, &part}, fd) && fd < 0);
            CHECK(part.file_reads().unbuffered());
            for (core::ExpertTier* t : {&whole, &part})
                for (int l = 0; l < kLayers / 2; ++l)
                    for (int32_t e = 0; e + 1 < kExperts; ++e) {
                        core::ExpertTier::Lookup lk;
                        t->begin_token(1);
                        CHECK(t->lookup(l, &e, 1, lk, err) && t->await_reads(err));
                        CHECK(lk.dev[0] || (lk.host[0] && std::memcmp(lk.host[0], expected(l + (t == &part ? kLayers / 2 : 0), e), blob) == 0));
                    }
        }
        if (fd >= 0) platform::close_fd(fd);
    }
    std::printf("expert_tier_lookup_reads_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
