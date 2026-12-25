// tests/core/expert_sweep_test.cpp - a sweep brings every expert the rows chose to the card with its own bytes, a group at
// a time, from the file, from RAM places of every kind and from the card's own slots, whatever the size of a group; the
// tier's places stay as they were (needs a GPU).
#include "basalt/core/expert_sweep.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {
constexpr int kLayers = 4, kExperts = 96, kRam = 20, kSlots = 4, kDim = 256, kQ4K = 12, kMxfp4 = 39;
constexpr int kWide = 768;     // a gateless expert's outputs: three tiles by hidden unit
constexpr float kCap = 16.f;

/// The experts of one format in a pack of their own.
struct Pack {
    int type, embd;
    float relu2;
    uint64_t blob = 0;
    std::string path;
    std::vector<uint8_t> data;
    int fd = -1;

    bool write(const char* name) {
        kernels::NativeExpertLayout L = kernels::native_expert_layout(type, type, embd, kDim);
        if (relu2 > 0) kernels::native_expert_gateless(L, relu2);
        blob = L.bytes;
        path = std::string(BASALT_TEST_TMPDIR) + "/expert_sweep_test_" + name + ".bin";
        data.resize((size_t) kLayers * kExperts * blob);
        for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) (i / blob * 7 + i % 251);   // each blob its own bytes
        {
            std::ofstream f(path, std::ios::binary | std::ios::trunc);
            f.write((const char*) data.data(), (std::streamsize) data.size());
        }
        fd = platform::open_fd_utf8(path);
        return fd >= 0;
    }
    const uint8_t* expected(int l, int e) const { return data.data() + ((size_t) l * kExperts + (size_t) e) * blob; }
};

/// Ends the test when what it guards does not come back.
struct Guard {
    std::atomic<bool> done{false};
    std::thread t{[this] {
        for (int i = 0; i < 300 && !done; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (done) return;
        std::fprintf(stderr, "FAIL: a sweep that never ends\n");
        std::_Exit(1);
    }};
    ~Guard() {
        done = true;
        t.join();
    }
};
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_sweep_test: no GPU, skipped\n");
        return 77;
    }
    Pack gated{kQ4K, kDim, 0.f}, gateless{kMxfp4, kWide, kCap};
    CHECK(gated.write("gated"));
    CHECK(gateless.write("gateless"));
    if (g_fail) return 1;
    struct Arm {
        bool visits;         // the visits read the file experts (the pack not mapped), else the lookups
        bool own;            // the reads issued by the waiting thread
        int pageable_from;   // the layers from here on have places the card does not know
        bool units;          // gateless experts, their down matrices by hidden unit in the RAM places
        int group;
        bool card;           // ... which the card puts back to rows, else the pool's workers
    };
    for (const auto [visits, own, pageable_from, units, group, card] :
         {Arm{true, false, -1, false, 8, false}, Arm{true, true, 2, false, 1, false}, Arm{true, true, 2, true, 7, true},
          Arm{true, true, -1, true, 200, true}, Arm{true, true, -1, true, 3, false}, Arm{false, false, 2, false, 5, false}}) {
        const Pack& pack = units ? gateless : gated;
        const uint64_t blob = pack.blob, slot = (blob + 255) / 256 * 256;
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 1;
        spec.n_embd = pack.embd;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) {
            spec.layers.push_back({pack.type, pack.type, (uint64_t) l * kExperts * blob, blob, 0.f});
            spec.layers.back().relu2 = pack.relu2;
        }
        spec.down_by_unit = units;
        spec.path = pack.path;
        spec.fd = pack.fd;
        spec.range = core::FileRange(pack.path, 0, pack.data.size());
        spec.diag_tier_ram = kRam;   // the rest of the experts stay in the file
        spec.diag_tier_vram = kSlots;
        spec.visit_reads = visits;
        spec.read_own = own;
        spec.diag_pageable_from = pageable_from;
        core::ExpertTier tier(spec);
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kWide * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        reserve.homes = (uint64_t) 1 << 40;   // no room for homes through a prompt: the slots are copies
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "open: %s\n", err.c_str());
        CHECK(ok);
        if (!ok) return 1;
        CHECK(tier.visit_reads() == visits);
        const std::vector<int32_t> before = tier.ram_table();

        cudaStream_t st = nullptr;
        cudaEvent_t routed = nullptr;
        uint8_t *staging = nullptr, *got = nullptr;
        CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
        CHECK(cudaEventCreateWithFlags(&routed, cudaEventDisableTiming) == cudaSuccess);
        const uint64_t turn = card ? core::ExpertSweep::turn_bytes(tier) : 0;
        const bool turns = card && tier.by_units();   // (not every CPU computes experts by hidden unit)
        CHECK((turn > 0) == turns);
        CHECK(cudaMalloc((void**) &staging, (size_t) core::ExpertSweep::staging_bytes(group, slot, turn)) == cudaSuccess);
        CHECK(cudaMalloc((void**) &got, (size_t) kExperts * blob) == cudaSuccess);
        core::ExpertSweep sweep;
        CHECK(core::ExpertSweep::fits(tier));
        CHECK(sweep.open(tier, staging, group, slot, err, 0, turn));
        std::mt19937 rng(7);
        std::vector<int32_t> bounds((size_t) kExperts + 1);
        std::vector<const uint8_t*> addr((size_t) kExperts);
        std::vector<uint8_t> back((size_t) kExperts * blob);
        int64_t from_file = 0, from_ram = 0;
        for (int pass = 0; pass < 3 && !g_fail; ++pass) {
            for (int l = 0; l < kLayers; ++l) {
                // most of the experts, a few of them, or (the last layer of the last pass) none
                const unsigned odds = pass == 2 && l == kLayers - 1 ? 0u : pass == 1 ? 15u : 85u;
                bounds[0] = 0;
                for (int e = 0; e < kExperts; ++e) bounds[(size_t) e + 1] = bounds[(size_t) e] + (rng() % 100 < odds ? 1 + (int) (rng() % 9) : 0);
                CHECK(cudaEventRecord(routed, st) == cudaSuccess);
                CHECK(sweep.wait(routed, err));
                sweep.plan(l, bounds.data(), addr.data());
                int next = 0;
                const bool run = sweep.run(st, l + 1 < kLayers ? l + 1 : -1, [&](int e0, int e1) {
                    CHECK(e0 == next && e1 > e0);   // every expert once, in order
                    next = e1;
                    for (int e = e0; e < e1; ++e)
                        if (addr[(size_t) e]) cudaMemcpyAsync(got + (size_t) e * blob, addr[(size_t) e], blob, cudaMemcpyDeviceToDevice, st);
                }, err);
                if (!run) std::fprintf(stderr, "run: %s\n", err.c_str());
                CHECK(run && next == kExperts);
                CHECK(cudaMemcpyAsync(back.data(), got, back.size(), cudaMemcpyDeviceToHost, st) == cudaSuccess);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess);
                for (int e = 0; e < kExperts; ++e) {
                    const bool chosen = bounds[(size_t) e + 1] > bounds[(size_t) e];
                    CHECK((addr[(size_t) e] != nullptr) == chosen);
                    if (!chosen) continue;
                    CHECK(std::memcmp(back.data() + (size_t) e * blob, pack.expected(l, e), blob) == 0);
                    if (tier.locate(l, e).dev) CHECK(addr[(size_t) e] == tier.locate(l, e).dev);
                    else ++(tier.host_blob(l, e) ? from_ram : from_file);
                }
            }
        }
        CHECK(sweep.totals().file_experts == from_file && sweep.totals().ram_experts == from_ram);
        CHECK(visits ? from_file > 0 : from_file == 0);   // (a mapped pack is memory)
        CHECK(from_ram > 0);
        CHECK((sweep.totals().turned > 0) == turns);
        std::printf("expert_sweep_test: group %d: %lld experts from the file, %lld from RAM, %lld read ahead for nothing\n", group,
                    (long long) from_file, (long long) from_ram, (long long) sweep.totals().unused);
        sweep.close();
        CHECK(!sweep.is_open());
        CHECK(tier.ram_table() == before);
        // closed with reads out, and opened again
        CHECK(sweep.open(tier, staging, group, slot, err, 0, turn));
        CHECK(cudaEventRecord(routed, st) == cudaSuccess);
        CHECK(sweep.wait(routed, err));
        sweep.close();
        // Places go back to the system between two layers: experts of the next layer's first groups are in the file now, while
        // the buffers hold later ones, read ahead.
        if (visits && pageable_from > 0) {
            const Guard guard;
            const int l = pageable_from;
            CHECK(sweep.open(tier, staging, group, slot, err, 0, turn));
            std::fill(bounds.begin(), bounds.end(), 0);
            CHECK(cudaEventRecord(routed, st) == cudaSuccess && sweep.wait(routed, err));
            sweep.plan(l - 1, bounds.data(), addr.data());
            CHECK(sweep.run(st, l, [](int, int) {}, err));   // (no row chose any: it only reads ahead)
            CHECK(cudaEventRecord(routed, st) == cudaSuccess && sweep.wait(routed, err));
            const std::vector<int32_t> had = tier.ram_table();
            tier.follow_ram(1, (uint64_t) 1 << 30, 1);
            int first = 0, early = 0;   // the first expert the file had before, the ones it has now in front of that
            while (first < kExperts && (had[(size_t) (l * kExperts + first)] >= 0 || tier.locate(l, first).dev)) ++first;
            for (int e = 0; e < first; ++e) early += !tier.locate(l, e).dev && !tier.host_blob(l, e);
            CHECK(tier.places_shut() > 0 && early > 0);
            for (int e = 0; e < kExperts; ++e) bounds[(size_t) e + 1] = bounds[(size_t) e] + 1;
            sweep.plan(l, bounds.data(), addr.data());
            CHECK(sweep.run(st, -1, [&](int e0, int e1) {
                for (int e = e0; e < e1; ++e) cudaMemcpyAsync(got + (size_t) e * blob, addr[(size_t) e], blob, cudaMemcpyDeviceToDevice, st);
            }, err));
            CHECK(cudaMemcpyAsync(back.data(), got, back.size(), cudaMemcpyDeviceToHost, st) == cudaSuccess);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            for (int e = 0; e < kExperts; ++e) CHECK(std::memcmp(back.data() + (size_t) e * blob, pack.expected(l, e), blob) == 0);
            std::printf("expert_sweep_test: group %d: %lld places given back between two layers, %d experts in front of the reads ahead\n",
                        group, (long long) tier.places_shut(), early);
            sweep.close();
        }
        std::vector<uint8_t> one(blob);   // the tier still reads by itself
        if (visits) {
            int32_t w = -1;
            for (int e = 0; e < kExperts && w < 0; ++e)
                if (tier.ram_table()[(size_t) e] < 0 && !tier.locate(0, e).dev) w = e;
            const uint8_t* h = nullptr;
            CHECK(w >= 0 && tier.read_visit(0, &w, 1, &w, 1, &h) == 1);
            tier.drive_reads();
            CHECK(tier.await_reads(err));
            CHECK(h && std::memcmp(h, pack.expected(0, w), blob) == 0);
        }
        tier.settle();
        cudaFree(staging);
        cudaFree(got);
        cudaEventDestroy(routed);
        cudaStreamDestroy(st);
    }
    for (const Pack* p : {&gated, &gateless}) std::remove(p->path.c_str());
    std::printf("expert_sweep_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
