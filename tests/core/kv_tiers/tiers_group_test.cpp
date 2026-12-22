// tests/core/kv_tiers/tiers_group_test.cpp - a layered prompt read prepares a group of chunks before any layer writes
// them (prefill/run.cpp): the K/V tiers must never archive a block of the group. Exact records, a small window, one
// layer of plain byte slots: a read chunk by chunk archives only what it has written; a group that fits
// (read_group_fits) is prepared whole with nothing of it archived; a group too long is refused before any of it is
// archived (never archived with whatever its slots held). A decode window that goes back into the archive brings the
// window below it back.
//   kv_tiers_group_test
#include "basalt/core/kv_tiers/tiers.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace basalt::core::kv_tiers;

namespace {
int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                       \
        }                                                                     \
    } while (0)
constexpr int64_t kPage = 4, kWindow = 4096, kChunk = 4096, kBlocks = 32768, kSlotBytes = 16;
}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("kv_tiers_group_test: no GPU: skipped\n");
        return 77;
    }
    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::temp_directory_path(ec) / "kv_tiers_group_test";
    std::filesystem::create_directories(dir, ec);
    Tiers t;
    Config c;
    c.window_cells = kWindow;
    c.magnifier_cells = 0;
    c.block_cells = kPage;
    c.dir = dir.string();
    t.configure(c);
    const int64_t ring = t.ring_slots();
    uint8_t* arr = nullptr;
    int32_t* table = nullptr;
    if (cudaMalloc(&arr, (size_t) (ring * kSlotBytes)) != cudaSuccess ||
        cudaMalloc(&table, (size_t) kBlocks * 4) != cudaSuccess) {
        std::fprintf(stderr, "no device memory\n");
        return 2;
    }
    cudaMemset(arr, 0, (size_t) (ring * kSlotBytes));
    LayerSpec spec;
    spec.table = table;
    spec.blocks = kBlocks;
    spec.arrays = {{arr, (uint64_t) kSlotBytes}};
    std::string err;
    const int layer = t.add_layer(spec, err);
    if (layer < 0) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    const std::vector<int> layers = {layer};
    const Drain drain = [](std::string&) { return true; };
    // a read chunk by chunk: only what it has written goes to the archive
    int64_t pos = 0;
    for (; pos < 10 * kChunk; pos += kChunk) {
        CHECK(t.prepare(layers, pos, pos + kChunk, drain, err));
        CHECK(t.archived() * kPage <= pos);
    }
    CHECK(t.archived() > 0);
    // a group of two chunks fits: prepared whole, nothing of it archived
    CHECK(t.read_group_fits(kChunk, 2) && !t.read_group_fits(kChunk, 6) && !t.read_group_fits(t.read_chunk_max() + 4, 1));
    const int64_t g1 = pos;
    for (int i = 0; i < 2; ++i, pos += kChunk) {
        CHECK(t.prepare(layers, pos, pos + kChunk, drain, err, g1));
        CHECK(t.archived() * kPage <= g1);
    }
    // a group of six does not: refused before any block of it is archived
    const int64_t g2 = pos;
    bool refused = false;
    for (int i = 0; i < 6 && !refused; ++i, pos += kChunk) {
        err.clear();
        refused = !t.prepare(layers, pos, pos + kChunk, drain, err, g2);
        CHECK(t.archived() * kPage <= g2);
    }
    CHECK(refused && err.find("no layer has written") != std::string::npos);
    std::printf("group of 6 x %lld cells over a window of %lld (ring %lld cells): %s\n", (long long) kChunk,
                (long long) kWindow, (long long) (ring * kPage), err.c_str());
    t.close();
    {   // a decode window that goes back into what the archive holds (a short read folded into the windows): the stale
        // records go and the window below it comes back, as a prompt chunk from there would have it
        Tiers u;
        u.configure(c);
        const int ul = u.add_layer(spec, err);
        CHECK(ul >= 0);
        const std::vector<int> ls = {ul};
        for (int64_t p = 0; p < 10 * kChunk; p += kChunk) CHECK(u.prepare(ls, p, p + kChunk, drain, err));
        const int64_t back = u.archived() * kPage - 2048;
        CHECK(back > 0);
        CHECK(u.rewind_window(ls, back, back + 8, drain, err));
        CHECK(u.archived() * kPage <= back);
        const int64_t a0 = u.archived();   // the next window, after that one: nothing moves
        CHECK(u.rewind_window(ls, back + 8, back + 16, drain, err) && u.archived() == a0);
        u.close();
    }
    cudaFree(arr);
    cudaFree(table);
    std::filesystem::remove_all(dir, ec);
    if (failures == 0) std::printf("kv_tiers_group_test: ok\n");
    return failures == 0 ? 0 : 1;
}
