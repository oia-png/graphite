// tests/core/kv_tiers/tiers_union_test.cpp - the MEMORY mode's prompt path (Tiers::prompt_union): ten layers of NVFP4
// pages coded by a real calibration, read past the window so blocks are archived and packed on the card. A prompt
// chunk's selection over packed blocks: they are decoded into the layer's reserved slots bit for bit as the
// magnifier's path decodes the same records (Codec::decompress), their entries point there, no packed entry is left
// for the prompt kernels, and prompt_union_end puts every entry back. More blocks than the slots hold: the most chosen
// are decoded, every other packed block is hidden and the caller is told to select again (asked to: else nothing changes).
//   kv_tiers_union_test CALIBRATION.kvtc   (77: no file or no GPU)
#include "basalt/core/kv_tiers/kvtc_codec.hpp"
#include "basalt/core/kv_tiers/tiers.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace basalt::core::kv_tiers;
namespace k = basalt::kernels;

namespace {
int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                       \
        }                                                                     \
    } while (0)
constexpr int64_t kPage = 4, kWindow = 4096, kChunk = 4096, kPageBytes = 1152, kKeyDim = 128;
constexpr int kLayers = 10, kStepStride = 4, kWidthAt = 3, kNkvAt = 1;
}  // namespace

int main(int argc, char** argv) {
    int dev = 0;
    if (argc < 2 || !std::filesystem::exists(argv[1]) || cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("kv_tiers_union_test: no calibration file or no GPU: skipped\n");
        return 77;
    }
    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::temp_directory_path(ec) / "kv_tiers_union_test";
    std::filesystem::create_directories(dir, ec);
    Tiers t;
    Config c;
    c.window_cells = kWindow;
    c.block_cells = kPage;
    c.dir = dir.string();
    c.codec = argv[1];
    c.memory_cells = 1 << 20;
    t.configure(c);
    const int64_t ring = t.ring_slots(), used = t.ring_blocks(), U = t.union_slots();
    const int64_t positions = (used + U + 600) * kPage, blocks = positions / kPage + 64;
    CHECK(U > 0 && used + U == ring);
    // the RoPE tables, the layers' pages (every slot valid NVFP4: random records decoded into them), tables, keys
    std::vector<float> cosv((size_t) (blocks * kPage * 32)), sinv(cosv.size());
    for (int64_t p = 0; p < blocks * kPage; ++p)
        for (int i = 0; i < 32; ++i) {
            const double ang = (double) p * std::pow(1e7, -2.0 * i / 64);
            cosv[(size_t) (p * 32 + i)] = (float) std::cos(ang);
            sinv[(size_t) (p * 32 + i)] = (float) std::sin(ang);
        }
    float *d_cos = nullptr, *d_sin = nullptr;
    cudaMalloc(&d_cos, cosv.size() * 4);
    cudaMalloc(&d_sin, sinv.size() * 4);
    cudaMemcpy(d_cos, cosv.data(), cosv.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sin, sinv.data(), sinv.size() * 4, cudaMemcpyHostToDevice);
    std::vector<uint8_t*> karr(kLayers), varr(kLayers);
    std::vector<int32_t*> tables(kLayers);
    __half* keys = nullptr;
    cudaMalloc(&keys, (size_t) (blocks + 2) * kKeyDim * 2);
    for (int l = 0; l < kLayers; ++l) {
        if (cudaMalloc(&karr[l], (size_t) (ring * kPageBytes)) != cudaSuccess ||
            cudaMalloc(&varr[l], (size_t) (ring * kPageBytes)) != cudaSuccess ||
            cudaMalloc(&tables[l], (size_t) blocks * 4) != cudaSuccess) {
            std::fprintf(stderr, "no device memory\n");
            return 2;
        }
    }
    kvtc::Codec fill;
    std::string err;
    if (!fill.load(argv[1], 0, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    {
        k::KvtcPools kp, vp;
        kp.layers = vp.layers = kLayers;
        for (int l = 0; l < kLayers; ++l) {
            kp.base[l] = karr[(size_t) l];
            vp.base[l] = varr[(size_t) l];
            kp.mul[l] = vp.mul[l] = 1;
        }
        std::mt19937_64 rng(3);
        std::vector<uint8_t> recs((size_t) (ring * fill.record_bytes()));
        for (auto& b : recs) b = (uint8_t) (rng() & 0xff);
        std::vector<int32_t> slot(ring);
        for (int64_t i = 0; i < ring; ++i) slot[(size_t) i] = (int32_t) i;
        for (int l = 0; l < kLayers; ++l)
            if (!fill.decompress(kp, vp, l, slot.data(), slot.data(), ring, d_cos, d_sin, recs.data(), nullptr, err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 2;
            }
    }
    std::vector<int> layers;
    for (int l = 0; l < kLayers; ++l) {
        std::vector<int32_t> tab((size_t) blocks, -3);
        for (int64_t b = 0; b < used && b < blocks; ++b) tab[(size_t) b] = (int32_t) b;
        cudaMemcpy(tables[(size_t) l], tab.data(), tab.size() * 4, cudaMemcpyHostToDevice);
        LayerSpec spec;
        spec.table = tables[(size_t) l];
        spec.blocks = blocks;
        spec.arrays = {{karr[(size_t) l], (uint64_t) kPageBytes}, {varr[(size_t) l], (uint64_t) kPageBytes}};
        spec.nvfp4 = true;
        spec.keys = keys;
        spec.key_dim = kKeyDim;
        spec.cos_tab = d_cos;
        spec.sin_tab = d_sin;
        spec.n_rot = 64;
        spec.rope_base = 1e7;
        spec.packed = true;
        spec.prompt_packed = true;
        const int id = t.add_layer(spec, err);
        if (id < 0) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
        layers.push_back(id);
    }
    CHECK(t.prompt_reads_packed());
    const Drain drain = [](std::string&) { return true; };
    for (int64_t p = 0; p < positions; p += kChunk) CHECK(t.prepare(layers, p, std::min(p + kChunk, positions), drain, err));
    const Tiers::Packed pk = t.packed();
    const int64_t archived = t.archived();
    std::printf("read %lld positions: %lld blocks archived, the pool holds records of %lld bytes\n", (long long) positions,
                (long long) archived, (long long) pk.rec_bytes);
    CHECK(pk.pool != nullptr && archived > U + 200);
    // the device table of layer 3 and the packed blocks in it
    const int L = 3;
    auto table_now = [&]() {
        std::vector<int32_t> h((size_t) blocks);
        cudaMemcpy(h.data(), tables[(size_t) L], h.size() * 4, cudaMemcpyDeviceToHost);
        return h;
    };
    const std::vector<int32_t> before = table_now();
    std::vector<int32_t> packed_blocks;
    for (int64_t b = 0; b < blocks; ++b)
        if (before[(size_t) b] <= -16) packed_blocks.push_back((int32_t) b);
    CHECK((int64_t) packed_blocks.size() > U);
    // a chunk of 3 rows: each selects some packed and some exact cells
    const int64_t rows = 3, cap = 2048;
    auto run = [&](int64_t want, bool or_hide, bool& fits, bool& reselect, std::vector<int32_t>& chosen_cells) {
        std::vector<int32_t> ids((size_t) (rows * cap), 0), steps((size_t) (rows * kStepStride), 0);
        chosen_cells.clear();
        for (int64_t r = 0; r < rows; ++r) {
            std::vector<int32_t> cells;
            for (int64_t i = 0; i < want / rows + (r == 0 ? want % rows : 0); ++i) {
                const int64_t b = packed_blocks[(size_t) ((r * 97 + i * 3) % (int64_t) packed_blocks.size())];
                cells.push_back((int32_t) (b * kPage + (i % kPage)));
            }
            for (int64_t i = 0; i < 64; ++i) cells.push_back((int32_t) ((archived + i) * kPage));   // exact ones
            std::sort(cells.begin(), cells.end());
            cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
            if ((int64_t) cells.size() > cap) cells.resize((size_t) cap);
            std::copy(cells.begin(), cells.end(), ids.begin() + r * cap);
            steps[(size_t) (r * kStepStride + kWidthAt)] = (int32_t) cells.size();
            steps[(size_t) (r * kStepStride + kNkvAt)] = (int32_t) positions;
            chosen_cells.insert(chosen_cells.end(), cells.begin(), cells.end());
        }
        int32_t *d_ids = nullptr, *d_steps = nullptr;
        cudaMalloc(&d_ids, ids.size() * 4);
        cudaMalloc(&d_steps, steps.size() * 4);
        cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_steps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice);
        const bool ok = t.prompt_union(layers[(size_t) L], d_ids, d_steps, rows, cap, kStepStride, kWidthAt, kNkvAt, U,
                                       nullptr, or_hide, fits, reselect, err);
        cudaDeviceSynchronize();
        cudaFree(d_ids);
        cudaFree(d_steps);
        return ok;
    };
    // 1. fewer than the slots: every chosen packed block decoded into a reserved slot, as Codec::decompress decodes it
    {
        bool reselect = true, fits = false;
        std::vector<int32_t> cells;
        CHECK(run(900, false, fits, reselect, cells));
        CHECK(fits && !reselect);
        const std::vector<int32_t> during = table_now();
        int64_t pointed = 0, still_packed = 0, bad = 0;
        std::vector<int32_t> sel_blocks;
        for (int32_t cell : cells) sel_blocks.push_back(cell / (int32_t) kPage);
        std::sort(sel_blocks.begin(), sel_blocks.end());
        sel_blocks.erase(std::unique(sel_blocks.begin(), sel_blocks.end()), sel_blocks.end());
        for (int32_t b : sel_blocks) {
            const int32_t e = during[(size_t) b];
            if (before[(size_t) b] <= -16) {
                if (e >= used && e < ring) ++pointed;
                else if (e <= -16) ++still_packed;
                else ++bad;
            }
        }
        for (int64_t b = 0; b < blocks; ++b)   // nothing else moved
            if (std::find(sel_blocks.begin(), sel_blocks.end(), (int32_t) b) == sel_blocks.end() &&
                during[(size_t) b] != before[(size_t) b])
                ++bad;
        std::printf("1. %zu blocks selected: %lld packed ones pointed at reserved slots, %lld left packed, %lld wrong\n",
                    sel_blocks.size(), (long long) pointed, (long long) still_packed, (long long) bad);
        CHECK(pointed > 0 && still_packed == 0 && bad == 0);
        // the reserved slots' pages against the same records decoded by Codec::decompress into a page of their own
        kvtc::Codec ref;
        CHECK(ref.load(argv[1], 0, err));
        uint8_t *rk = nullptr, *rv = nullptr;
        cudaMalloc(&rk, (size_t) kPageBytes);
        cudaMalloc(&rv, (size_t) kPageBytes);
        k::KvtcPools kp, vp;
        kp.layers = vp.layers = kLayers;
        for (int l = 0; l < kLayers; ++l) {
            kp.base[l] = rk;
            vp.base[l] = rv;
            kp.mul[l] = vp.mul[l] = 1;
        }
        std::vector<uint8_t> rec((size_t) pk.rec_bytes), a1(kPageBytes), a2(kPageBytes), b1(kPageBytes), b2(kPageBytes);
        int64_t diff = 0, checked = 0;
        for (int32_t b : sel_blocks) {
            if (before[(size_t) b] > -16) continue;
            const int64_t slot = -16 - (int64_t) before[(size_t) b], page = during[(size_t) b];
            cudaMemcpy(rec.data(), pk.pool + slot * pk.rec_bytes, rec.size(), cudaMemcpyDeviceToHost);
            const int32_t zero = 0;
            CHECK(ref.decompress(kp, vp, L, &b, &zero, 1, d_cos, d_sin, rec.data(), nullptr, err));
            cudaMemcpy(a1.data(), rk, kPageBytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(b1.data(), rv, kPageBytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(a2.data(), karr[(size_t) L] + page * kPageBytes, kPageBytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(b2.data(), varr[(size_t) L] + page * kPageBytes, kPageBytes, cudaMemcpyDeviceToHost);
            diff += a1 != a2 || b1 != b2;
            if (++checked == 64) break;
        }
        std::printf("   %lld decoded pages against Codec::decompress: %lld differ\n", (long long) checked, (long long) diff);
        CHECK(checked > 0 && diff == 0);
        t.prompt_union_end(layers[(size_t) L], nullptr);
        cudaDeviceSynchronize();
        CHECK(table_now() == before);
        cudaFree(rk);
        cudaFree(rv);
    }
    // 2. more than the slots: the most chosen decoded, every other packed block hidden, select again; then all back
    {
        bool reselect = false, fits = true;
        std::vector<int32_t> cells;
        // without or_hide nothing changes (a smaller row group may fit)
        CHECK(run(3 * 2040, false, fits, reselect, cells));
        CHECK(!fits && !reselect);
        CHECK(table_now() == before);
        CHECK(run(3 * 2040, true, fits, reselect, cells));
        CHECK(fits && reselect);
        const std::vector<int32_t> during = table_now();
        int64_t pointed = 0, packed_left = 0, hidden = 0;
        for (int64_t b = 0; b < blocks; ++b) {
            const int32_t e = during[(size_t) b];
            if (before[(size_t) b] <= -16) {
                if (e >= used && e < ring) ++pointed;
                else if (e == -3) ++hidden;
                else ++packed_left;
            }
        }
        std::printf("2. over the slots: %lld decoded, %lld hidden, %lld packed left\n", (long long) pointed,
                    (long long) hidden, (long long) packed_left);
        CHECK(pointed == U && packed_left == 0 && hidden == (int64_t) packed_blocks.size() - U);
        t.prompt_union_end(layers[(size_t) L], nullptr);
        cudaDeviceSynchronize();
        CHECK(table_now() == before);
    }
    t.close();
    for (int l = 0; l < kLayers; ++l) {
        cudaFree(karr[(size_t) l]);
        cudaFree(varr[(size_t) l]);
        cudaFree(tables[(size_t) l]);
    }
    std::filesystem::remove_all(dir, ec);
    if (failures == 0) std::printf("kv_tiers_union_test: ok\n");
    return failures == 0 ? 0 : 1;
}
