// tests/core/expert_tier_visit_reads_test.cpp - with ExpertTierSpec::visit_reads the visits own the RAM places: a lookup
// moves no place, read_visit never takes the place of an expert the visit uses, and every expert read lands its own bytes
// in its place, whether the places keep the pack's rows or the down matrices by hidden unit (down_by_unit); the pack is not
// mapped (needs a GPU).
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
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
constexpr int kLayers = 3, kExperts = 48, kRam = 8, kSlots = 4, kDim = 256, kQ4K = 12, kMxfp4 = 39;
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
        path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_visit_reads_test_" + name + ".bin";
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
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_visit_reads_test: no GPU, skipped\n");
        return 77;
    }
    Pack gated{kQ4K, kDim, 0.f}, gateless{kMxfp4, kWide, kCap};
    CHECK(gated.write("gated"));
    CHECK(gateless.write("gateless"));
    if (g_fail) return 1;

    struct Arm {
        bool pool, copies, back;   // one pool of places; the card holds copies, not homes; an expert leaving it goes back to RAM
        bool own;                  // the visits read by themselves
        int pageable_from;         // the layers from here on have places the card does not know (past the driver's budget)
        bool units;                // gateless experts, their down matrices by hidden unit in the RAM places
    };
    for (const auto [pool, copies, back_too, own, pageable_from, units] :
         {Arm{false, true, false, false, -1, false}, Arm{true, false, false, true, -1, false}, Arm{true, true, false, false, -1, false},
          Arm{true, true, true, true, -1, false}, Arm{true, true, false, true, 1, false}, Arm{true, true, true, true, 1, true},
          Arm{true, true, false, true, -1, true}}) {
        const Pack& pack = units ? gateless : gated;
        const uint64_t blob = pack.blob;
        const auto expected = [&](int l, int e) { return pack.expected(l, e); };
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
        spec.visit_reads = true;
        spec.keep_use = pool ? 32 : 0;
        spec.diag_layer_places = !pool;
        spec.card_back = spec.diag_stage_all = back_too;
        spec.card_stages = back_too ? 2 : 0;
        spec.read_own = own;
        if (own) {
            spec.read_piece = 32u << 10;
            spec.read_depth = 4;   // fewer pieces in flight than a visit has
        }
        spec.diag_pageable_from = pageable_from;
        core::ExpertTier tier(spec);
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kWide * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        if (copies) reserve.homes = (uint64_t) 1 << 40;   // no room for homes through a prompt: the slots are copies
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "open: %s\n", err.c_str());
        CHECK(ok);
        if (!ok) return 1;
        CHECK(tier.main_card_homes() == (copies ? 0 : kSlots));
        CHECK(tier.visit_reads() == copies);   // homes: the lookups read the file experts, the pack mapped beside them
        CHECK(tier.file_mapped() == !copies);
        if (!copies) {
            cudaFreeHost(h_rows);
            continue;
        }

        // the bytes at the place `p` a visit of (l, e) would read are the expert's own: its rows, or the place's layout
        std::vector<uint8_t> as_rows(blob);
        const auto place_holds = [&](const uint8_t* p, int32_t place, int l, int e) {
            if (!p) return false;
            if (tier.by_units() && place >= 0) {
                kernels::cpu::native_blob_rows(tier.fmt(l), p, tier.place_units(place), as_rows.data());
                p = as_rows.data();
            }
            return std::memcmp(p, expected(l, e), blob) == 0;
        };
        // every expert of `l` with a RAM place holds its own bytes there
        const auto places_hold = [&](int l) {
            std::vector<uint8_t> got(blob);
            for (int e = 0; e < kExperts; ++e) {
                if (tier.ram_table()[(size_t) l * kExperts + e] < 0) continue;
                if (!place_holds(tier.host_blob(l, e), tier.place_of(l, e), l, e)) return false;
                if (!tier.read_host(l, e, got.data()) || std::memcmp(got.data(), expected(l, e), blob) != 0) return false;
            }
            return true;
        };
        const auto turned = [&](int l, int e) { return tier.place_turned(tier.place_of(l, e)); };
        CHECK(!tier.by_units() || units);
        if (units && !tier.by_units()) std::printf("expert_tier_visit_reads_test: this CPU computes no expert by hidden unit\n");
        for (int l = 0; l < kLayers && tier.by_units(); ++l)
            for (int e = 0; e < kExperts; ++e) CHECK(tier.place_of(l, e) < 0 || turned(l, e));   // (attach turned every place)
        for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));
        const int layer = 1;
        std::vector<int32_t> file_ids, ram_ids;
        for (int e = 0; e < kExperts; ++e) {
            if (tier.locate(layer, e).dev) continue;
            (tier.ram_table()[(size_t) layer * kExperts + e] < 0 ? file_ids : ram_ids).push_back(e);
        }
        CHECK(file_ids.size() >= 4 && ram_ids.size() >= 4);
        file_ids.resize(4);
        // a lookup (a window late) reads nothing and moves no place; a file expert has no host bytes
        const std::vector<int32_t> before = tier.ram_table();
        tier.begin_token(1);
        core::ExpertTier::Lookup lk;
        CHECK(tier.lookup(layer, file_ids.data(), (int) file_ids.size(), lk, err));
        CHECK(tier.await_reads(err));
        CHECK(tier.ram_table() == before);
        CHECK(tier.host_blob(layer, file_ids[0]) == nullptr);
        // a visit using two of the layer's RAM experts beside the four file ones
        std::vector<int32_t> in_use(file_ids);
        in_use.push_back(ram_ids[0]);
        in_use.push_back(ram_ids[1]);
        struct Used {   // the places the visit computes from
            const uint8_t* p;
            int e;
            int32_t place;
        };
        std::vector<Used> used;
        for (int i = 4; i < 6; ++i)
            used.push_back({tier.host_blob(layer, in_use[(size_t) i]), in_use[(size_t) i], tier.place_of(layer, in_use[(size_t) i])});
        std::vector<const uint8_t*> host(file_ids.size(), nullptr);
        const int started = tier.read_visit(layer, file_ids.data(), (int) file_ids.size(), in_use.data(), (int) in_use.size(), host.data());
        tier.drive_reads();
        CHECK(started == 4);
        CHECK(tier.await_reads(err));
        for (size_t i = 0; i < file_ids.size(); ++i)
            CHECK(host[i] && std::memcmp(host[i], expected(layer, file_ids[i]), blob) == 0);
        for (const auto& [p, e, at] : used) CHECK(place_holds(p, at, layer, e));   // never a used place
        CHECK(tier.visit_evicted().size() == 4);
        for (const int32_t o : tier.visit_evicted()) {
            CHECK(std::find(in_use.begin(), in_use.end(), o % kExperts) == in_use.end() || o / kExperts != layer);
            CHECK(tier.ram_table()[(size_t) o] < 0);
            if (!pool) CHECK(o / kExperts == layer);
        }
        for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));

        // the places just read hold rows; computed, they turn while a later visit waits. Stopped at any moment, every tile
        // is in the layout the place says, and what had no time turns the next time
        if (tier.by_units()) {
            for (const int32_t e : file_ids) {
                CHECK(tier.place_units(tier.place_of(layer, e)) == 0);
                tier.turn_later(layer * kExperts + e);
                tier.turn_later(layer * kExperts + e);
            }
            CHECK(tier.turn_start());
            tier.turn_stop();
            for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));
            for (int i = 0; i < 50 && tier.turn_start(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                tier.turn_stop();
            }
            for (const int32_t e : file_ids) CHECK(turned(layer, e));
            CHECK(!tier.turn_start());
            for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));
        }

        // reads ahead of layer 0 while the visit of `layer` runs, then layer 0's visit, which wants one of them and one that
        // was not read ahead: each expert's bytes are in its place the moment await_visit marks it, and the visit in
        // between lost none of its own
        std::vector<int32_t> ahead;
        for (int e = 0; e < kExperts && ahead.size() < 3; ++e)
            if (tier.ram_table()[(size_t) e] < 0 && !tier.locate(0, e).dev) ahead.push_back(e);
        CHECK(ahead.size() == 3);
        const int queued = tier.read_ahead(0, ahead.data(), 2, layer, in_use.data(), (int) in_use.size());
        CHECK(queued >= 0 && queued <= 2);
        for (const auto& [p, e, at] : used) CHECK(place_holds(p, at, layer, e));
        const int32_t want[2] = {ahead[0], ahead[2]};
        const uint8_t* got_host[2] = {};
        tier.take_ahead(0, want, 2, got_host);
        for (int i = 0; i < 2; ++i) CHECK(!got_host[i] || std::memcmp(got_host[i], expected(0, want[i]), blob) == 0);
        tier.read_visit(0, want, 2, want, 2, got_host);
        uint8_t landed[2] = {}, checked[2] = {};
        int total = 0;
        for (int n = 0; (n = tier.await_visit(landed, /*all=*/false, err)) > 0; total += n)
            for (int i = 0; i < 2; ++i)
                if (landed[i] && !checked[i]) {
                    checked[i] = 1;
                    CHECK(got_host[i] && std::memcmp(got_host[i], expected(0, want[i]), blob) == 0);
                }
        CHECK(total == 2);
        tier.settle();
        for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));
        std::printf("expert_tier_visit_reads_test: %d experts read ahead (pool %d)\n", queued, (int) pool);

        // a promotion and a visit's reads want the same place: a RAM expert of layer 2 earns a card slot, its copy queued
        // behind the window (the place is its source); a visit's reads that need every place then must leave that one,
        // and once the copy goes out the card holds the expert's own bytes
        const int lp = 2;
        if (tier.by_units()) {   // while the pool may be turning a place, nothing is copied from it
            int32_t fresh = -1;
            for (int e = 0; e < kExperts && fresh < 0; ++e)
                if (tier.ram_table()[(size_t) lp * kExperts + e] < 0 && !tier.locate(lp, e).dev) fresh = e;
            CHECK(fresh >= 0 && tier.read_visit(lp, &fresh, 1, &fresh, 1, host.data()) == 1);
            CHECK(tier.await_reads(err));
            tier.turn_later(lp * kExperts + fresh);
            CHECK(tier.turn_start());
            for (int u = 0; u < 12; ++u) {
                tier.begin_token(1);
                CHECK(tier.lookup(lp, &fresh, 1, lk, err));
                tier.promote(lp, lk);
            }
            CHECK(tier.deepest_moving() == -1);
            tier.turn_stop();
            for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));
        }
        int src = -1;
        for (int e = 0; e < kExperts && src < 0; ++e)
            if (tier.ram_table()[(size_t) lp * kExperts + e] >= 0 && !tier.locate(lp, e).dev) src = e;
        CHECK(src >= 0);
        const int32_t src_place = tier.ram_table()[(size_t) lp * kExperts + (size_t) src];
        CHECK(tier.deepest_moving() == -1 && !tier.moving_far(lp));
        for (int u = 0; u < 12; ++u) {   // policy::kPromoteUses CPU uses earn the slot
            tier.begin_token(1);
            CHECK(tier.lookup(lp, &src, 1, lk, err));
            tier.promote(lp, lk);
        }
        const int moving = tier.deepest_moving();   // the layer of the claimed copy, until it lands
        std::vector<int32_t> all_file;
        for (int e = 0; e < kExperts; ++e)
            if (tier.ram_table()[(size_t) lp * kExperts + e] < 0 && !tier.locate(lp, e).dev) all_file.push_back(e);
        std::vector<const uint8_t*> hosts(all_file.size(), nullptr);
        tier.read_visit(lp, all_file.data(), (int) all_file.size(), all_file.data(), (int) all_file.size(), hosts.data());
        CHECK(tier.await_reads(err));
        if (moving == lp) {   // the copy's source kept its place (without room or pinning on the card no copy is under way)
            CHECK(tier.ram_table()[(size_t) lp * kExperts + (size_t) src] == src_place);
            for (const int32_t o : tier.visit_evicted()) CHECK(o != lp * kExperts + src);
        }
        cudaEvent_t ev = nullptr;
        CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess);
        CHECK(cudaEventRecord(ev, nullptr) == cudaSuccess);
        tier.issue_after(lp, ev);
        CHECK(tier.deepest_moving() == moving);
        tier.settle();
        CHECK(tier.deepest_moving() == -1);
        CHECK(moving == (tier.locate(lp, src).dev ? lp : -1));
        if (const uint8_t* dev = tier.locate(lp, src).dev) {
            std::vector<uint8_t> back(blob);
            CHECK(cudaMemcpy(back.data(), dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(back.data(), expected(lp, src), blob) == 0);
        } else {
            std::printf("expert_tier_visit_reads_test: no promotion (pool %d): the card copy not checked\n", (int) pool);
        }
        for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));

        // an expert that leaves the card after the reads took its RAM place: a home goes back to RAM, a copy only with
        // card_back (the promotion that pushes it out then reads a buffer), with its own bytes
        const auto in_ram = [&](int e) { return tier.ram_table()[(size_t) lp * kExperts + (size_t) e] >= 0; };
        std::vector<int32_t> on_card;
        int next = -1;
        for (int e = 0; e < kExperts; ++e) {
            if (tier.locate(lp, e).dev) on_card.push_back(e);
            else if (next < 0 && in_ram(e)) next = e;
        }
        std::stable_partition(on_card.begin(), on_card.end(), [&](int32_t e) { return !in_ram(e); });
        if (!on_card.empty() && !in_ram(on_card[0]) && next >= 0 && tier.ram_registered(lp, next)) {
            const int leaves = on_card[0];
            for (const int32_t e : on_card) {   // used after everything in RAM, `leaves` first
                tier.begin_token(1);
                CHECK(tier.lookup(lp, &e, 1, lk, err));
            }
            for (int u = 0; u < 12 && !tier.locate(lp, next).dev; ++u) {
                tier.begin_token(1);
                CHECK(tier.lookup(lp, &next, 1, lk, err));
                tier.promote(lp, lk);
                tier.issue_after(lp, ev);
            }
            tier.settle();
            CHECK(tier.locate(lp, next).dev != nullptr && tier.locate(lp, leaves).dev == nullptr);
            CHECK(in_ram(leaves) == (back_too || !copies));
            if (const uint8_t* dev = tier.locate(lp, next).dev) {
                std::vector<uint8_t> back(blob);
                CHECK(cudaMemcpy(back.data(), dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), expected(lp, next), blob) == 0);
            }
            std::printf("expert_tier_visit_reads_test: an expert left the card, %s\n", in_ram(leaves) ? "back in RAM" : "to the file");
        } else {
            std::printf("expert_tier_visit_reads_test: no expert to push off the card (pool %d, copies %d)\n", (int) pool, (int) copies);
        }
        cudaEventDestroy(ev);
        for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));

        // the router's near misses keep places: of the experts in RAM alone one was not a near miss lately, and its place goes
        // next, whatever the others' last use
        if (pool) {
            const auto alone = [&](int l, int e) { return tier.place_of(l, e) >= 0 && !tier.locate(l, e).dev; };
            int gives = -1;
            for (int e = 0; e < kExperts; ++e)
                if (e != ram_ids[0] && alone(lp, e)) gives = e;   // (the last one: not the one used longest ago)
            for (int u = 0; u < 4; ++u) {   // a few tokens go by without it
                tier.begin_token(1);
                for (int l = 0; l < kLayers; ++l) CHECK(tier.lookup(l, &ram_ids[0], 1, lk, err));
            }
            for (int l = 0; l < kLayers; ++l) {
                std::vector<uint8_t> ages((size_t) kExperts, 1);
                if (l == lp && gives >= 0) ages[(size_t) gives] = 255;
                tier.near_misses(l, ages.data());
            }
            int32_t first = -1;
            for (int turn = 0; turn < 3 * kRam && first < 0 && gives >= 0; ++turn) {
                int32_t w = -1;
                for (int e = 0; e < kExperts && w < 0; ++e)
                    if (tier.place_of(0, e) < 0 && !tier.locate(0, e).dev) w = e;
                const uint8_t* h = nullptr;
                CHECK(w >= 0 && tier.read_visit(0, &w, 1, &w, 1, &h) == 1);
                CHECK(tier.await_reads(err));
                for (const int32_t o : tier.visit_evicted())
                    if (first < 0 && !tier.locate(o / kExperts, o % kExperts).dev) first = o;   // (free places and the card's go before)
            }
            CHECK(gives < 0 || first == lp * kExperts + gives);
            for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));

            // an expert used over and over keeps its place longer than one used once a little later (keep_use)
            int often = -1, once = -1;
            for (int e = 0; e < kExperts; ++e)
                if (e != ram_ids[0] && alone(lp, e)) (often < 0 ? often : once) = e;
            const auto use = [&](int e) {   // a token: `e` in layer lp, the same old expert in the others
                tier.begin_token(1);
                for (int l = 0; l < kLayers; ++l) {
                    const int32_t id = l == lp ? e : ram_ids[0];
                    const uint8_t kept = 1;
                    uint64_t was = 0;
                    tier.stamps_of(l, &id, 1, &was);
                    CHECK(tier.lookup(l, &id, 1, lk, err));
                    tier.stamp_rows(l, &id, 1, 1, &kept, &id, 1, &was);
                }
            };
            if (often >= 0 && once >= 0) {
                for (int u = 0; u < 8; ++u) use(often);
                use(once);
                for (int u = 0; u < 4; ++u) use(ram_ids[0]);
                for (int l = 0; l < kLayers; ++l) {   // the others were all near misses since
                    std::vector<uint8_t> ages((size_t) kExperts, 1);
                    if (l == lp) ages[(size_t) often] = ages[(size_t) once] = 255;
                    tier.near_misses(l, ages.data());
                }
                first = -1;
                for (int turn = 0; turn < 3 * kRam && first < 0; ++turn) {
                    int32_t w = -1;
                    for (int e = 0; e < kExperts && w < 0; ++e)
                        if (tier.place_of(0, e) < 0 && !tier.locate(0, e).dev) w = e;
                    const uint8_t* h = nullptr;
                    CHECK(w >= 0 && tier.read_visit(0, &w, 1, &w, 1, &h) == 1);
                    CHECK(tier.await_reads(err));
                    for (const int32_t o : tier.visit_evicted())
                        if (first < 0 && !tier.locate(o / kExperts, o % kExperts).dev) first = o;
                }
                CHECK(first == lp * kExperts + once);
                CHECK(tier.place_of(lp, often) >= 0);
                std::printf("expert_tier_visit_reads_test: the expert used often stayed, the one used once went first\n");
            }
            for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));
        }

        // the RAM places follow what other programs leave: near the guard's floor the ones that are not pinned go back to
        // the system, their experts to the file; visits go on in what is left; with room for a while they come back
        if (pageable_from >= 0) {
            const uint64_t floor = 8ull << 30;
            const auto held = [&] { return std::count_if(tier.ram_table().begin(), tier.ram_table().end(), [](int32_t p) { return p >= 0; }); };
            const auto visit = [&](int l, int n) {   // a visit of n file experts of layer l
                std::vector<int32_t> w;
                for (int e = 0; e < kExperts && (int) w.size() < n; ++e)
                    if (tier.ram_table()[(size_t) l * kExperts + e] < 0 && !tier.locate(l, e).dev) w.push_back(e);
                std::vector<const uint8_t*> h(w.size(), nullptr);
                tier.read_visit(l, w.data(), (int) w.size(), w.data(), (int) w.size(), h.data());
                tier.drive_reads();
                CHECK(tier.await_reads(err));
                for (size_t i = 0; i < w.size(); ++i) CHECK(h[i] && std::memcmp(h[i], expected(l, w[i]), blob) == 0);
            };
            const auto had = held();
            int64_t now = 1000;
            tier.follow_ram(floor + platform::ElasticRam::kGive, floor, now);
            CHECK(tier.places_shut() == 0 && held() == had);
            tier.follow_ram(floor, floor, now);
            const int64_t shut = tier.places_shut();
            CHECK(shut >= kRam && held() == had - (int64_t) tier.visit_evicted().size());
            for (const int32_t o : tier.visit_evicted()) CHECK(tier.ram_table()[(size_t) o] < 0 && !tier.host_blob(o / kExperts, o % kExperts));
            for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));
            for (int l = 0; l < kLayers; ++l) visit(l, 4);
            CHECK(tier.places_shut() == shut);
            now += 1000;
            tier.follow_ram(floor + (4ull << 30), floor, now);   // room, not for long enough yet
            CHECK(tier.places_shut() == shut);
            tier.follow_ram(floor + (4ull << 30), floor, now + platform::ElasticRam::kSteadyMs);
            CHECK(tier.places_shut() == 0);
            for (int turn = 0; turn < 3; ++turn)
                for (int l = 0; l < kLayers; ++l) visit(l, 6);
            CHECK(held() >= had);
            for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));
            std::printf("expert_tier_visit_reads_test: %lld places given back and taken again\n", (long long) shut);
        }
        cudaFreeHost(h_rows);
    }
    platform::close_fd(gated.fd);
    platform::close_fd(gateless.fd);
    std::printf("expert_tier_visit_reads_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
