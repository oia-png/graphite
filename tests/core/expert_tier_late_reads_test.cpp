// tests/core/expert_tier_late_reads_test.cpp - with ExpertTierSpec::reads_after_window a lookup's file reads leave every
// RAM place as it is until the window in flight is done with the layer (issue_after's event), then land: the bytes a
// window computes from by its tables never change under it (needs a GPU).
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <atomic>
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

constexpr int kLayers = 2, kExperts = 48, kRam = 8, kSlots = 4, kDim = 256, kQ4K = 12;

// A host function on a stream that holds it until `open` is set: the event behind it stands for the window in flight.
void CUDART_CB hold(void* open) {
    while (!static_cast<std::atomic<bool>*>(open)->load(std::memory_order_acquire)) std::this_thread::yield();
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_late_reads_test: no GPU, skipped\n");
        return 77;
    }
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    const uint64_t blob = L.bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_late_reads_test.bin";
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
    spec.diag_tier_frozen = true;   // no promotion: only the reads move bytes
    spec.reads_after_window = true;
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

    // every expert with a RAM place holds its own bytes there
    const auto places_hold = [&](int l) {
        int n = 0;
        for (int e = 0; e < kExperts; ++e) {
            if (tier.ram_table()[(size_t) l * kExperts + e] < 0) continue;
            const uint8_t* p = tier.host_blob(l, e);
            if (!p || std::memcmp(p, expected(l, e), blob) != 0) return -1;
            ++n;
        }
        return n;
    };
    const int layer = 1;
    CHECK(places_hold(layer) == kRam);
    // a lookup of experts only the file holds: their reads are promised, nothing moves yet
    std::vector<int32_t> file_ids;
    for (int e = 0; e < kExperts && (int) file_ids.size() < 3; ++e)
        if (tier.ram_table()[(size_t) layer * kExperts + e] < 0 && !tier.locate(layer, e).dev) file_ids.push_back(e);
    CHECK(file_ids.size() == 3);
    const std::vector<int32_t> ram_before = tier.ram_table();
    // what the window in flight computes from: each RAM expert's place, as its tables took it before the lookup
    std::vector<std::pair<const uint8_t*, int>> window_view;
    for (int e = 0; e < kExperts; ++e)
        if (ram_before[(size_t) layer * kExperts + e] >= 0) window_view.push_back({tier.host_blob(layer, e), e});
    const auto view_holds = [&] {
        for (const auto& [p, e] : window_view)
            if (std::memcmp(p, expected(layer, e), blob) != 0) return false;
        return true;
    };
    tier.begin_token(1);
    core::ExpertTier::Lookup lk;
    CHECK(tier.lookup(layer, file_ids.data(), (int) file_ids.size(), lk, err));
    CHECK(tier.await_reads(err));
    CHECK(tier.ram_table() == ram_before);   // no place changed hands
    CHECK(view_holds());                     // and the window's places hold the experts it computes from them

    // the window in flight: issue_after waits for it on the host
    cudaStream_t st = nullptr;
    cudaEvent_t ev = nullptr;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess);
    std::atomic<bool> open{false};
    CHECK(cudaLaunchHostFunc(st, hold, &open) == cudaSuccess);
    CHECK(cudaEventRecord(ev, st) == cudaSuccess);
    std::thread issuer([&] { tier.issue_after(layer, ev); });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    CHECK(tier.ram_table() == ram_before);   // still the window's: issue_after is waiting
    CHECK(view_holds());
    open.store(true, std::memory_order_release);
    issuer.join();
    CHECK(tier.await_reads(err));
    // the window is done with the layer: the experts read hold their own bytes in the places they took
    int moved = 0;
    for (const int32_t e : file_ids) moved += tier.ram_table()[(size_t) layer * kExperts + e] >= 0;
    CHECK(moved == 3);
    CHECK(places_hold(layer) == kRam);
    // the other layer was never touched
    CHECK(places_hold(0) == kRam);

    // promised reads with no window in flight go out at settle
    std::vector<int32_t> more;
    for (int e = 0; e < kExperts && (int) more.size() < 2; ++e)
        if (tier.ram_table()[(size_t) layer * kExperts + e] < 0 && !tier.locate(layer, e).dev) more.push_back(e);
    tier.begin_token(1);
    CHECK(tier.lookup(layer, more.data(), (int) more.size(), lk, err));
    tier.settle();
    for (const int32_t e : more) CHECK(tier.ram_table()[(size_t) layer * kExperts + e] >= 0);
    CHECK(places_hold(layer) == kRam);

    cudaEventDestroy(ev);
    cudaStreamDestroy(st);
    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::printf("expert_tier_late_reads_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
