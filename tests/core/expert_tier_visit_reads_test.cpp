// tests/core/expert_tier_visit_reads_test.cpp - with ExpertTierSpec::visit_reads the visits own the RAM places: a lookup
// moves no place, read_visit never takes the place of an expert the visit uses, and every expert read lands its own bytes
// in its place; the pack is not mapped (needs a GPU).
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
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
constexpr int kLayers = 3, kExperts = 48, kRam = 8, kSlots = 4, kDim = 256, kQ4K = 12;
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_visit_reads_test: no GPU, skipped\n");
        return 77;
    }
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const uint64_t blob = L.bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_visit_reads_test.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * blob);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) (i / blob * 7 + i % 251);   // each blob its own bytes
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;
    const auto expected = [&](int l, int e) { return data.data() + ((size_t) l * kExperts + (size_t) e) * blob; };

    for (const bool pool : {false, true}) {
        core::ExpertTierSpec spec;
        spec.area = "basalt test";
        spec.name = "test";
        spec.n_layers = kLayers;
        spec.n_expert = kExperts;
        spec.top_k = 1;
        spec.n_embd = kDim;
        spec.n_ff = kDim;
        for (int l = 0; l < kLayers; ++l) spec.layers.push_back({kQ4K, kQ4K, (uint64_t) l * kExperts * blob, blob, 0.f});
        spec.path = path;
        spec.fd = fd;
        spec.range = core::FileRange(path, 0, data.size());
        spec.diag_tier_ram = kRam;   // the rest of the experts stay in the file
        spec.diag_tier_vram = kSlots;
        spec.visit_reads = true;
        spec.diag_layer_places = !pool;
        core::ExpertTier tier(spec);
        float* h_rows = nullptr;
        CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
        core::LoadPlan plan;
        std::string err;
        core::ExpertTier::Reserve reserve;
        bool ok = tier.open(reserve, h_rows, plan, err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(plan, err) && tier.attach(err);
        }
        if (!ok) std::fprintf(stderr, "open: %s\n", err.c_str());
        CHECK(ok);
        if (!ok) return 1;
        CHECK(tier.visit_reads());
        CHECK(!tier.file_mapped());

        // every expert of `l` with a RAM place holds its own bytes there
        const auto places_hold = [&](int l) {
            for (int e = 0; e < kExperts; ++e) {
                if (tier.ram_table()[(size_t) l * kExperts + e] < 0) continue;
                const uint8_t* p = tier.host_blob(l, e);
                if (!p || std::memcmp(p, expected(l, e), blob) != 0) return false;
            }
            return true;
        };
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
        std::vector<std::pair<const uint8_t*, int>> used;   // the places the visit computes from
        for (int i = 4; i < 6; ++i) used.push_back({tier.host_blob(layer, in_use[(size_t) i]), in_use[(size_t) i]});
        std::vector<const uint8_t*> host(file_ids.size(), nullptr);
        const int started = tier.read_visit(layer, file_ids.data(), (int) file_ids.size(), in_use.data(), (int) in_use.size(), host.data());
        CHECK(started == 4);
        CHECK(tier.await_reads(err));
        for (size_t i = 0; i < file_ids.size(); ++i)
            CHECK(host[i] && std::memcmp(host[i], expected(layer, file_ids[i]), blob) == 0);
        for (const auto& [p, e] : used) CHECK(std::memcmp(p, expected(layer, e), blob) == 0);   // never a used place
        CHECK(tier.visit_evicted().size() == 4);
        for (const int32_t o : tier.visit_evicted()) {
            CHECK(std::find(in_use.begin(), in_use.end(), o % kExperts) == in_use.end() || o / kExperts != layer);
            CHECK(tier.ram_table()[(size_t) o] < 0);
            if (!pool) CHECK(o / kExperts == layer);
        }
        for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));

        // reads ahead of layer 0 while the visit of `layer` runs, then layer 0's visit, which wants one of them and one that
        // was not read ahead: each expert's bytes are in its place the moment await_visit marks it, and the visit in
        // between lost none of its own
        std::vector<int32_t> ahead;
        for (int e = 0; e < kExperts && ahead.size() < 3; ++e)
            if (tier.ram_table()[(size_t) e] < 0 && !tier.locate(0, e).dev) ahead.push_back(e);
        CHECK(ahead.size() == 3);
        const int queued = tier.read_ahead(0, ahead.data(), 2, layer, in_use.data(), (int) in_use.size());
        CHECK(queued >= 0 && queued <= 2);
        for (const auto& [p, e] : used) CHECK(std::memcmp(p, expected(layer, e), blob) == 0);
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
        int src = -1;
        for (int e = 0; e < kExperts && src < 0; ++e)
            if (tier.ram_table()[(size_t) lp * kExperts + e] >= 0 && !tier.locate(lp, e).dev) src = e;
        CHECK(src >= 0);
        const int32_t src_place = tier.ram_table()[(size_t) lp * kExperts + (size_t) src];
        for (int u = 0; u < 12; ++u) {   // policy::kPromoteUses CPU uses earn the slot
            tier.begin_token(1);
            CHECK(tier.lookup(lp, &src, 1, lk, err));
            tier.promote(lp, lk);
        }
        std::vector<int32_t> all_file;
        for (int e = 0; e < kExperts; ++e)
            if (tier.ram_table()[(size_t) lp * kExperts + e] < 0 && !tier.locate(lp, e).dev) all_file.push_back(e);
        std::vector<const uint8_t*> hosts(all_file.size(), nullptr);
        tier.read_visit(lp, all_file.data(), (int) all_file.size(), all_file.data(), (int) all_file.size(), hosts.data());
        CHECK(tier.await_reads(err));
        CHECK(tier.ram_table()[(size_t) lp * kExperts + (size_t) src] == src_place);   // the copy's source kept its place
        for (const int32_t o : tier.visit_evicted()) CHECK(o != lp * kExperts + src);
        cudaEvent_t ev = nullptr;
        CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess);
        CHECK(cudaEventRecord(ev, nullptr) == cudaSuccess);
        tier.issue_after(lp, ev);
        tier.settle();
        if (const uint8_t* dev = tier.locate(lp, src).dev) {
            std::vector<uint8_t> back(blob);
            CHECK(cudaMemcpy(back.data(), dev, blob, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(back.data(), expected(lp, src), blob) == 0);
        } else {
            std::printf("expert_tier_visit_reads_test: no promotion (pool %d): the card copy not checked\n", (int) pool);
        }
        cudaEventDestroy(ev);
        for (int l = 0; l < kLayers; ++l) CHECK(places_hold(l));
        cudaFreeHost(h_rows);
    }
    platform::close_fd(fd);
    std::printf("expert_tier_visit_reads_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
