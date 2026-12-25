// tests/core/expert_tier_visit_reads_test.cpp - with ExpertTierSpec::visit_reads the visits own the RAM places: a lookup
// moves no place, read_visit never takes the place of an expert the visit uses, and every expert read lands its own bytes
// in its place, whether the places keep the pack's rows or the down matrices by hidden unit (down_by_unit); the pack is not
// mapped; a settle beside a visit that waits for its reads takes nothing from it; the experts of a layer no lookup names
// are back on the card after every loan; a tier whose RAM holds every expert works the same way and reads nothing until a
// place goes back to the system (needs a GPU).
#include "basalt/core/diag.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"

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

/// The experts of one format in a pack of their own, whose file ends before the last layer's last expert.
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
            f.write((const char*) data.data(), (std::streamsize) (data.size() - blob));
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
    if (core::current_device_unified_memory()) {
        std::printf("expert_tier_visit_reads_test: a card without memory of its own keeps the file mapped, skipped\n");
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
        CHECK(tier.main_card_homes() == 0);   // (where there is room for homes too, the visits have the card hold copies)
        CHECK(tier.visit_reads());
        CHECK(!tier.file_mapped());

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
        // the start leaves every layer one free place, and a read takes a free place before any expert's
        for (int l = 0; l < kLayers; ++l) {
            int32_t e = 0;
            while (e < kExperts && (tier.locate(l, e).dev || tier.ram_table()[(size_t) l * kExperts + e] >= 0)) ++e;
            const uint8_t* at = nullptr;
            CHECK(e < kExperts && tier.read_visit(l, &e, 1, &e, 1, &at) == 1);
            CHECK(tier.visit_evicted().empty());
            CHECK(tier.await_reads(err) && at && std::memcmp(at, expected(l, e), blob) == 0);
        }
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

        // a prompt's next window begins, and settles the tier, while a visit computes and has yet to ask for its reads: it
        // hears of their end all the same
        std::vector<int32_t> late;
        for (int e = 0; e < kExperts && late.size() < 2; ++e)
            if (tier.ram_table()[(size_t) e] < 0 && !tier.locate(0, e).dev) late.push_back(e);
        CHECK(late.size() == 2 && tier.read_visit(0, late.data(), 2, late.data(), 2, got_host) == 2);
        tier.drive_reads();
        tier.settle();
        uint8_t in[2] = {};
        CHECK(tier.await_visit(in, /*all=*/true, err) == 2 && in[0] && in[1]);
        for (int i = 0; i < 2; ++i) CHECK(got_host[i] && std::memcmp(got_host[i], expected(0, late[(size_t) i]), blob) == 0);
        // ... also when the file does not have the expert, which has no place then; and that is told once
        const int32_t gone = kExperts - 1;
        CHECK(tier.read_visit(kLayers - 1, &gone, 1, &gone, 1, got_host) == 1);
        tier.drive_reads();
        tier.settle();
        in[0] = 0;
        CHECK(tier.await_visit(in, /*all=*/true, err) < 0 && !err.empty());
        CHECK(tier.ram_table()[(size_t) (kLayers - 1) * kExperts + (size_t) gone] < 0);
        tier.forget_visit();
        CHECK(tier.await_reads(err));
        for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));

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
        for (int e = 0; e < kExperts - 1; ++e)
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
            CHECK(in_ram(leaves) == back_too);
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
                    core::ExpertTier::Recency was;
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

        // a loan of the card's room: what the card holds alone takes RAM places (with card_back), of the experts used longest
        // ago, and is on the card again after it
        {
            const std::vector<int32_t> slots = tier.residency_table();
            for (int32_t o = 0; o < kLayers * kExperts; ++o)
                if (slots[(size_t) o] >= 0) {   // used last, after everything in RAM
                    const int32_t e = o % kExperts;
                    tier.begin_token(1);
                    CHECK(tier.lookup(o / kExperts, &e, 1, lk, err));
                }
            tier.lend_all();
            int home = 0, had = 0;
            for (size_t o = 0; o < slots.size(); ++o) {
                CHECK(tier.residency_table()[o] < 0);
                if (slots[o] < 0) continue;
                ++had;
                home += tier.ram_table()[o] >= 0;
            }
            CHECK(had > 0 && (!back_too || home == had));
            for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));
            CHECK(tier.reclaim(err, /*restore=*/true));
            std::vector<uint8_t> back(blob);
            for (int32_t o = 0; o < kLayers * kExperts; ++o) {
                const uint8_t* dev = tier.locate(o / kExperts, o % kExperts).dev;
                CHECK(!back_too || (dev != nullptr) == (slots[(size_t) o] >= 0));
                if (!dev) continue;
                CHECK(cudaMemcpy(back.data(), dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(back.data(), expected(o / kExperts, o % kExperts), blob) == 0);
            }
            for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));
            std::printf("expert_tier_visit_reads_test: a loan of the card: %d of its %d experts waited in RAM\n", home, had);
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

            // the tier of a part of a split answers the same reading with its layers' share of the step alone
            constexpr int kParts = 4096;
            core::ExpertTierSpec part = spec;
            part.split_stage = true;
            part.profile_layers = kLayers * kParts;
            core::ExpertTier stage(part);
            core::LoadPlan start;
            core::Loader loader;
            CHECK(stage.open(reserve, h_rows, start, err) && loader.run(start, err) && stage.attach(err) && stage.visit_reads());
            stage.follow_ram(floor, floor, 1000);
            const uint64_t share = platform::ElasticRam::kKeep / kParts;
            CHECK(stage.places_shut() > 0 && (uint64_t) stage.places_shut() * blob < share + 2 * blob);
        }

        // before anything was looked up the start's own order holds (no profile: the order of the experts' numbers): the reads
        // take the places of each layer's last expert, and what a loan takes off the card waits in RAM
        if (pool && back_too) {
            core::ExpertTier fresh(spec);
            core::LoadPlan start;
            core::Loader loader;
            CHECK(fresh.open(reserve, h_rows, start, err) && loader.run(start, err) && fresh.attach(err) && fresh.visit_reads());
            std::vector<int32_t> w;   // as many reads as there are free places (one a layer) and one more a layer
            for (int e = kExperts - 1; (int) w.size() < 2 * kLayers; --e) w.push_back(e);
            std::vector<const uint8_t*> h(w.size(), nullptr);
            CHECK(fresh.read_visit(0, w.data(), (int) w.size(), w.data(), (int) w.size(), h.data()) == 2 * kLayers);
            fresh.drive_reads();
            CHECK(fresh.await_reads(err) && fresh.visit_evicted().size() == (size_t) kLayers);
            std::vector<int> per(kLayers, 0);
            for (const int32_t o : fresh.visit_evicted()) {
                CHECK(o % kExperts == kSlots + kRam - 1);
                ++per[(size_t) (o / kExperts)];
            }
            for (const int n : per) CHECK(n == 1);
            const std::vector<int32_t> slots = fresh.residency_table();
            fresh.lend_all();
            int home = 0, had = 0;
            for (size_t o = 0; o < slots.size(); ++o) {
                if (slots[o] < 0) continue;
                ++had;
                home += fresh.ram_table()[o] >= 0;
            }
            CHECK(had == kLayers * kSlots && home == had);
            const auto all_back = [&] {
                for (size_t o = 0; o < slots.size(); ++o)
                    if ((fresh.residency_table()[o] >= 0) != (slots[o] >= 0)) return false;
                return true;
            };
            CHECK(fresh.reclaim(err, /*restore=*/true) && all_back());
            CHECK(fresh.replan(-1, err) && all_back());   // the size planned again: the same slots, and not left empty
            std::printf("expert_tier_visit_reads_test: a loan right after a start: %d of the card's %d experts waited in RAM\n", home, had);
        }

        // a drafter's own block: the card computes its experts while it holds them, and no lookup names them. Every other
        // expert in RAM is used after them, so a tier not told of it (lookup_layers) has lost them by the end of a loan
        if (pool && back_too) {
            constexpr int kOwn = kLayers - 1;
            int left[2] = {0, 0};
            for (const int told : {0, 1}) {
                core::ExpertTierSpec with = spec;
                with.lookup_layers = told ? kOwn : 0;
                core::ExpertTier drafts(with);
                core::LoadPlan start;
                core::Loader loader;
                CHECK(drafts.open(reserve, h_rows, start, err) && loader.run(start, err) && drafts.attach(err) && drafts.visit_reads());
                const auto own_on_card = [&] {
                    int n = 0;
                    std::vector<uint8_t> got(blob);
                    for (int e = 0; e < kExperts; ++e) {
                        const uint8_t* dev = drafts.locate(kOwn, e).dev;
                        if (!dev) continue;
                        CHECK(cudaMemcpy(got.data(), dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                        CHECK(std::memcmp(got.data(), expected(kOwn, e), blob) == 0);
                        ++n;
                    }
                    return n;
                };
                const auto use_others = [&] {   // a visit and a lookup of every other expert off the card: more than there are places
                    for (int l = 0; l < kOwn; ++l)
                        for (int32_t e = 0; e < kExperts; ++e) {
                            if (drafts.locate(l, e).dev) continue;
                            const uint8_t* h = nullptr;
                            drafts.begin_token(1);
                            drafts.read_visit(l, &e, 1, &e, 1, &h);
                            drafts.drive_reads();
                            CHECK(drafts.await_reads(err) && h);
                            CHECK(drafts.lookup(l, &e, 1, lk, err));
                        }
                };
                CHECK(own_on_card() == kSlots);
                for (int loan = 0; loan < 2; ++loan) {
                    use_others();
                    drafts.lend_all();
                    if (pageable_from >= 0) {   // RAM falls short in the middle of it
                        drafts.follow_ram(8ull << 30, 8ull << 30, 1000 * (loan + 1));
                        CHECK(drafts.places_shut() > 0);
                    }
                    use_others();
                    CHECK(drafts.reclaim(err, /*restore=*/true));
                }
                left[told] = own_on_card();
            }
            CHECK(left[1] == kSlots && left[0] < kSlots);
            std::printf("expert_tier_visit_reads_test: a layer no lookup names has %d of its %d experts on the card after two loans, %d "
                        "where the tier is not told\n", left[1], kSlots, left[0]);
        }

        // RAM holds every expert (the layers whose experts the file has whole): the visits' way all the same, the card's
        // share included, and the file is read for nothing but the experts whose places went back to the system
        if (pool && back_too) {
            constexpr int kWhole = kLayers - 1;
            core::ExpertTierSpec all = spec;
            all.n_layers = kWhole;
            all.layers.pop_back();
            all.diag_tier_ram = kExperts;
            all.diag_pageable_from = 0;
            for (const bool visits : {false, true}) {
                core::diagnostics().exp["ram-visits"] = visits;
                core::ExpertTier whole(all);
                core::LoadPlan start;
                core::Loader loader;
                CHECK(whole.open(reserve, h_rows, start, err) && loader.run(start, err) && whole.attach(err));
                core::diagnostics().exp.erase("ram-visits");
                CHECK(whole.visit_reads() == visits && !whole.file_mapped() && whole.main_card_homes() == 0);
                CHECK(whole.spill().experts == 0);
                if (!visits) continue;
                CHECK(!units || whole.by_units() == tier.by_units());
                const auto in_memory = [&] {   // each expert's own bytes, on the card or in its RAM place
                    std::vector<uint8_t> got(blob), rows(blob);
                    int n = 0;
                    for (int l = 0; l < kWhole; ++l)
                        for (int e = 0; e < kExperts; ++e) {
                            const uint8_t* at = whole.host_blob(l, e);
                            if (const uint8_t* dev = whole.locate(l, e).dev; dev != nullptr) {
                                CHECK(cudaMemcpy(got.data(), dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
                                CHECK(std::memcmp(got.data(), expected(l, e), blob) == 0);
                            } else if (at == nullptr) {
                                continue;
                            }
                            if (at != nullptr && whole.by_units()) {
                                kernels::cpu::native_blob_rows(whole.fmt(l), at, whole.place_units(whole.place_of(l, e)), rows.data());
                                at = rows.data();
                            }
                            CHECK(at == nullptr || std::memcmp(at, expected(l, e), blob) == 0);
                            ++n;
                        }
                    return n;
                };
                const auto own_places = [&] {   // every expert has its own, by hidden unit where the pool computes so
                    for (int l = 0; l < kWhole; ++l)
                        for (int e = 0; e < kExperts; ++e)
                            if (whole.place_of(l, e) < 0 || (whole.by_units() && !whole.place_turned(whole.place_of(l, e)))) return false;
                    return true;
                };
                CHECK(in_memory() == kWhole * kExperts && own_places());
                for (int loan = 0; loan < 2; ++loan) {
                    for (int l = 0; l < kWhole; ++l)
                        for (int32_t e = loan; e < kExperts; e += 5) {
                            whole.begin_token(1);
                            CHECK(whole.lookup(l, &e, 1, lk, err));
                        }
                    whole.lend_all();
                    CHECK(in_memory() == kWhole * kExperts);
                    CHECK(whole.reclaim(err, /*restore=*/true));
                    CHECK(in_memory() == kWhole * kExperts && own_places());
                }
                CHECK(whole.file_reads().blobs_read() == 0);
                const uint64_t floor = 8ull << 30;
                int32_t lost = -1;   // an expert no longer in memory (the card's give their places first)
                for (int step = 1; step <= 100 && lost < 0; ++step) {
                    whole.follow_ram(floor, floor, 1000 * step);
                    for (const int32_t o : whole.visit_evicted())
                        if (whole.residency_table()[(size_t) o] < 0) lost = o;
                }
                CHECK(whole.places_shut() > 0 && lost >= 0);
                if (lost < 0) continue;
                const int l = lost / kExperts;
                const int32_t e = lost % kExperts;
                const uint8_t* h = nullptr;
                CHECK(whole.host_blob(l, e) == nullptr);
                CHECK(whole.read_visit(l, &e, 1, &e, 1, &h) == 1);
                whole.drive_reads();
                CHECK(whole.await_reads(err) && h != nullptr && std::memcmp(h, expected(l, e), blob) == 0);
                std::printf("expert_tier_visit_reads_test: every expert in RAM: nothing read through two loans, %lld places given back "
                            "after them\n", (long long) whole.places_shut());
            }
        }
        cudaFreeHost(h_rows);
    }
    platform::close_fd(gated.fd);
    platform::close_fd(gateless.fd);
    std::printf("expert_tier_visit_reads_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
