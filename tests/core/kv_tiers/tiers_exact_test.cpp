// tests/core/kv_tiers/tiers_exact_test.cpp - exact records kept beside a codec's (--exp kv_exact=1): a block that the
// magnifier brings back holds the bytes it had before it was archived, bit for bit; without them it comes back from the
// KVTC record and differs. Random NVFP4 pages in every layer of a calibration file.
//   kv_tiers_exact_test CALIBRATION.kvtc 0|1
#include "basalt/core/diag.hpp"
#include "basalt/core/kv_tiers/kvtc_codec.hpp"
#include "basalt/core/kv_tiers/tiers.hpp"
#include "basalt/kernels/kv_blocks.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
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
constexpr int64_t kPage = 4, kWindow = 4096, kChunk = 4096, kBlocks = 32768, kSlotBytes = 1152;
constexpr int kRot = 64;

// block b's page of array a in layer l: bytes of its own; both the scales and the codes stay ordinary NVFP4 values
void page_of(int l, int a, int64_t b, std::vector<uint8_t>& out) {
    std::mt19937 rng((uint32_t) (b * 64 + l * 2 + a));
    out.resize((size_t) kSlotBytes);
    for (auto& x : out) x = (uint8_t) (0x30 + rng() % 0x20);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || !std::filesystem::exists(argv[1])) {
        std::printf("kv_tiers_exact_test: no calibration file given: skipped\n");
        return 77;
    }
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("kv_tiers_exact_test: no GPU: skipped\n");
        return 77;
    }
    const bool beside = argc < 3 || std::atoi(argv[2]) != 0;
    basalt::core::diagnostics().exp["kv_exact"] = beside ? 1 : 0;
    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::temp_directory_path(ec) / (beside ? "kv_tiers_exact_1" : "kv_tiers_exact_0");
    std::filesystem::create_directories(dir, ec);
    int n_layers = 0;
    {
        kvtc::Codec probe;
        std::string e;
        if (!probe.load(argv[1], 0, e)) {
            std::fprintf(stderr, "%s\n", e.c_str());
            return 2;
        }
        n_layers = probe.layers();
    }
    Tiers t;
    Config c;
    c.window_cells = kWindow;
    c.magnifier_cells = 1024;
    c.block_cells = kPage;
    c.dir = dir.string();
    c.codec = argv[1];
    t.configure(c);
    const int64_t ring = t.ring_slots(), bytes = ring * kSlotBytes;
    std::vector<float> cs((size_t) (kBlocks * kPage * kRot / 2)), sn(cs.size());
    for (int64_t p = 0; p < kBlocks * kPage; ++p)
        for (int i = 0; i < kRot / 2; ++i) {
            const double a = (double) p * std::pow(1e7, -2.0 * i / kRot);
            cs[(size_t) (p * kRot / 2 + i)] = (float) std::cos(a);
            sn[(size_t) (p * kRot / 2 + i)] = (float) std::sin(a);
        }
    float *d_cos = nullptr, *d_sin = nullptr;
    std::vector<uint8_t*> K((size_t) n_layers), V((size_t) n_layers);
    std::vector<int32_t*> table((size_t) n_layers);
    bool room = cudaMalloc(&d_cos, cs.size() * 4) == cudaSuccess && cudaMalloc(&d_sin, sn.size() * 4) == cudaSuccess;
    for (int l = 0; l < n_layers; ++l)
        room = room && cudaMalloc(&K[l], (size_t) bytes) == cudaSuccess && cudaMalloc(&V[l], (size_t) bytes) == cudaSuccess &&
               cudaMalloc(&table[l], (size_t) kBlocks * 4) == cudaSuccess;
    if (!room) {
        std::fprintf(stderr, "no device memory\n");
        return 2;
    }
    cudaMemcpy(d_cos, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sin, sn.data(), sn.size() * 4, cudaMemcpyHostToDevice);
    // the card's table as the tiers expect to find it: block b in slot b, those past the ring hidden
    std::vector<int32_t> first((size_t) kBlocks);
    for (int64_t b = 0; b < kBlocks; ++b) first[(size_t) b] = b < ring ? (int32_t) b : basalt::kernels::kKvBlockHidden;
    for (int l = 0; l < n_layers; ++l)
        cudaMemcpy(table[(size_t) l], first.data(), (size_t) kBlocks * 4, cudaMemcpyHostToDevice);
    std::vector<int> layers;
    std::string err;
    for (int l = 0; l < n_layers; ++l) {
        LayerSpec spec;
        spec.table = table[l];
        spec.blocks = kBlocks;
        spec.arrays = {{K[l], (uint64_t) kSlotBytes}, {V[l], (uint64_t) kSlotBytes}};
        spec.nvfp4 = true;
        spec.key_dim = 512;
        spec.cos_tab = d_cos;
        spec.sin_tab = d_sin;
        spec.n_rot = kRot;
        spec.rope_base = 1e7;
        spec.packed = true;
        const int id = t.add_layer(spec, err);
        if (id < 0) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
        layers.push_back(id);
    }
    const Drain drain = [](std::string&) { return cudaDeviceSynchronize() == cudaSuccess; };
    std::vector<uint8_t> want;
    std::vector<int32_t> tab((size_t) kBlocks);
    const auto entry = [&](int l, int64_t b) {
        cudaMemcpy(tab.data(), table[l], (size_t) kBlocks * 4, cudaMemcpyDeviceToHost);
        return tab[(size_t) b];
    };
    const int64_t end = 16 * kChunk;   // past the ring: the oldest blocks have no slot left
    CHECK(end < kBlocks * kPage && ring * kPage < end);
    for (int64_t pos = 0; pos < end; pos += kChunk) {
        CHECK(t.prepare(layers, pos, pos + kChunk, drain, err));
        for (int l = 0; l < n_layers; ++l) {
            entry(l, 0);
            for (int64_t b = pos / kPage; b < (pos + kChunk) / kPage; ++b) {
                const int64_t slot = tab[(size_t) b];
                if (slot < 0) {
                    CHECK(slot >= 0);
                    continue;
                }
                for (int a = 0; a < 2; ++a) {
                    page_of(l, a, b, want);
                    CHECK(cudaMemcpy((a == 0 ? K[l] : V[l]) + slot * kSlotBytes, want.data(), (size_t) kSlotBytes,
                                     cudaMemcpyHostToDevice) == cudaSuccess);
                }
            }
        }
        cudaDeviceSynchronize();
    }
    const int64_t arch = t.archived();
    // the blocks that never left the ring still hold what was written to them
    int64_t kept = 0, whole = 0;
    for (int l = 0; l < n_layers; ++l) {
        std::vector<uint8_t> got((size_t) kSlotBytes);
        entry(l, 0);
        for (int64_t b = arch; b < end / kPage; b += 7)
            for (int a = 0; a < 2 && tab[(size_t) b] >= 0; ++a) {
                CHECK(cudaMemcpy(got.data(), (a == 0 ? K[l] : V[l]) + (int64_t) tab[(size_t) b] * kSlotBytes,
                                 (size_t) kSlotBytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                page_of(l, a, b, want);
                ++kept;
                whole += got == want;
            }
    }
    std::printf("the window: %lld of %lld pages hold their bytes\n", (long long) whole, (long long) kept);
    CHECK(kept > 0 && whole == kept);
    CHECK(arch > 0);
    // the magnifier asks for hidden blocks strewn over the archive: they come back with the bytes they had
    int64_t asked = 0, same = 0, hidden = 0, shown = 0;
    for (int l = 0; l < n_layers; ++l) {
        std::vector<int32_t> ids;
        entry(l, 0);
        for (int64_t b = 1; b < arch && ids.size() < 200 * (size_t) kPage; b += 3)
            if (tab[(size_t) b] < 0) {
                ++hidden;
                for (int64_t i = 0; i < kPage; ++i) ids.push_back((int32_t) (b * kPage + i));
            }
        const int32_t width = (int32_t) ids.size(), n_kv = (int32_t) end;
        CHECK(t.magnify(layers[l], ids.data(), 1, width, &width, &n_kv, end, 1, 0.0, false, err));
        entry(l, 0);
        std::vector<uint8_t> got((size_t) kSlotBytes);
        for (size_t i = 0; i < ids.size(); i += (size_t) kPage) {
            const int64_t b = ids[i] / kPage, slot = tab[(size_t) b];
            CHECK(slot >= 0);
            if (slot < 0) continue;
            for (int a = 0; a < 2; ++a) {
                CHECK(cudaMemcpy(got.data(), (a == 0 ? K[l] : V[l]) + slot * kSlotBytes, (size_t) kSlotBytes,
                                 cudaMemcpyDeviceToHost) == cudaSuccess);
                ++asked;
                page_of(l, a, b, want);
                same += got == want;
                if (beside && got != want && shown < 4) {   // where the first pages that differ part from their bytes
                    ++shown;
                    size_t at = 0, n = 0;
                    for (size_t x = 0; x < want.size(); ++x)
                        if (got[x] != want[x] && n++ == 0) at = x;
                    std::printf("layer %d array %d block %lld slot %lld: %lld of %lld bytes differ, the first at %lld: "
                                "%02x for %02x\n", l, a, (long long) b, (long long) slot, (long long) n,
                                (long long) want.size(), (long long) at, got[at], want[at]);
                }
            }
        }
    }
    std::printf("%d layers, %lld blocks archived, %lld hidden ones asked for: %lld of %lld pages came back bit for bit\n",
                n_layers, (long long) arch, (long long) hidden, (long long) same, (long long) asked);
    CHECK(asked > 0 && hidden > 0);
    CHECK(beside ? same == asked : same < asked / 100);
    if (!err.empty()) std::fprintf(stderr, "%s\n", err.c_str());
    t.close();
    std::filesystem::remove_all(dir, ec);
    if (failures == 0) std::printf("kv_tiers_exact_test %d: ok\n", beside ? 1 : 0);
    return failures == 0 ? 0 : 1;
}
