// tests/core/kv_tiers/tiers_parts_test.cpp - conversations that become parts, one after another, in the tiers: a part's
// file holds the records of its own conversation and nothing of the one before or of text it was cut back from, a
// conversation that repeats keeps nothing, a new one's zone is filled whole from the parts whatever number of probe rows
// asks, and a conversation cut back out of an earlier one is told to begin anew only when that gives it a larger zone.
// NVFP4 pages of one byte pattern in every layer of a calibration file.
//   kv_tiers_parts_test CALIBRATION.kvtc
#include "basalt/core/kv_tiers/kvtc_codec.hpp"
#include "basalt/core/kv_tiers/part_store.hpp"
#include "basalt/core/kv_tiers/tiers.hpp"
#include "basalt/kernels/kv_blocks.cuh"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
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
constexpr int64_t kPage = 4, kWindow = 4096, kChunk = 4096, kBlocks = 16384, kSlotBytes = 1152;
constexpr int kRot = 64, kDim = 512;

std::vector<int32_t> words(int32_t of, int64_t n) {
    std::vector<int32_t> out((size_t) n);
    for (int64_t i = 0; i < n; ++i) out[(size_t) i] = (int32_t) (of * 100000 + i);
    return out;
}
std::vector<int32_t> then(std::vector<int32_t> a, int64_t keep, const std::vector<int32_t>& b) {
    a.resize((size_t) keep);
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

struct Run {
    Tiers t;
    std::vector<int> layers;
    std::string dir, err;
    __half* keys = nullptr;
    int64_t zone = 0, end = 0, rec = 0;   // the conversation's zone and end, in cells
    int64_t asked = 0;                    // the rows the last scoring was asked for
    Drain drain = [](std::string&) { return cudaDeviceSynchronize() == cudaSuccess; };

    void read(const std::vector<int32_t>& ids, int64_t from) {
        t.prompt_tokens(ids.data(), (int64_t) ids.size(), from);
        if (from == 0) {
            zone = t.begin_conversation(layers, end, drain, err);
            CHECK(zone >= 0);
        }
        for (int64_t pos = from; pos < (int64_t) ids.size(); pos += kChunk)
            CHECK(t.prepare(layers, zone + pos, zone + std::min(pos + kChunk, (int64_t) ids.size()), drain, err));
        end = zone + (int64_t) ids.size();
    }
    void probe(int64_t rows) {
        const ScoreKeys score = [this](const __half*, int64_t n, int64_t r, float* scores, int64_t stride, void* zs,
                                       std::string&) {
            asked = r;
            std::vector<float> h((size_t) (r * stride), -1.0f);
            for (int64_t i = 0; i < r; ++i)
                for (int64_t b = 0; b < n; ++b) h[(size_t) (i * stride + b)] = (float) ((b * 7919 + i * 104729) % 65537);
            return cudaMemcpyAsync(scores, h.data(), h.size() * 4, cudaMemcpyHostToDevice, (cudaStream_t) zs) == cudaSuccess &&
                   cudaStreamSynchronize((cudaStream_t) zs) == cudaSuccess;
        };
        for (int layer : layers) CHECK(t.zone_probe(layer, rows, score, err));
    }
    int64_t zero_keys(int64_t blocks) const {
        std::vector<uint16_t> k((size_t) (blocks * kDim));
        CHECK(cudaMemcpy(k.data(), keys, k.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        int64_t n = 0;
        for (int64_t b = 0; b < blocks; ++b)
            n += std::all_of(k.begin() + b * kDim, k.begin() + (b + 1) * kDim, [](uint16_t x) { return (x & 0x7fff) == 0; });
        return n;
    }
    std::vector<int64_t> parts() const {   // the records in each part's file
        std::vector<int64_t> out;
        for (const auto& f : std::filesystem::directory_iterator(dir + "/parts"))
            if (f.path().extension() == ".kvtc") out.push_back((int64_t) f.file_size() / rec);
        std::sort(out.begin(), out.end());
        return out;
    }
};
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || !std::filesystem::exists(argv[1])) {
        std::printf("kv_tiers_parts_test: no calibration file given: skipped\n");
        return 77;
    }
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("kv_tiers_parts_test: no GPU: skipped\n");
        return 77;
    }
    std::error_code ec;
    Run r;
    r.dir = (std::filesystem::temp_directory_path(ec) / "kv_tiers_parts_test").string();
    std::filesystem::remove_all(r.dir, ec);
    int n_layers = 0;
    {
        kvtc::Codec probe;
        if (!probe.load(argv[1], 0, r.err)) {
            std::fprintf(stderr, "%s\n", r.err.c_str());
            return 2;
        }
        n_layers = probe.layers();
        r.rec = probe.record_bytes();
    }
    Config c;
    c.window_cells = kWindow;
    c.magnifier_cells = 1024;
    c.block_cells = kPage;
    c.dir = r.dir;
    c.codec = argv[1];
    r.t.configure(c);
    const int64_t ring = r.t.ring_slots(), most = r.t.zone_max();
    std::vector<float> cs((size_t) (kBlocks * kPage * kRot / 2)), sn(cs.size());
    for (int64_t p = 0; p < kBlocks * kPage; ++p)
        for (int i = 0; i < kRot / 2; ++i) {
            const double a = (double) p * std::pow(1e7, -2.0 * i / kRot);
            cs[(size_t) (p * kRot / 2 + i)] = (float) std::cos(a);
            sn[(size_t) (p * kRot / 2 + i)] = (float) std::sin(a);
        }
    // the layers' tables are their own; their pages and keys may be the same memory, since only their sizes are looked at
    float *d_cos = nullptr, *d_sin = nullptr;
    uint8_t *K = nullptr, *V = nullptr;
    const size_t key_bytes = (size_t) (kBlocks * kDim) * 2;
    std::vector<int32_t*> table((size_t) n_layers);
    bool room = cudaMalloc(&d_cos, cs.size() * 4) == cudaSuccess && cudaMalloc(&d_sin, sn.size() * 4) == cudaSuccess &&
                cudaMalloc(&K, (size_t) (ring * kSlotBytes)) == cudaSuccess &&
                cudaMalloc(&V, (size_t) (ring * kSlotBytes)) == cudaSuccess && cudaMalloc(&r.keys, key_bytes) == cudaSuccess;
    for (int32_t*& p : table) room = room && cudaMalloc(&p, (size_t) kBlocks * 4) == cudaSuccess;
    if (!room) {
        std::fprintf(stderr, "no device memory\n");
        return 2;
    }
    cudaMemcpy(d_cos, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sin, sn.data(), sn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(K, 0x35, (size_t) (ring * kSlotBytes));
    cudaMemset(V, 0x42, (size_t) (ring * kSlotBytes));
    std::vector<int32_t> first((size_t) kBlocks);
    for (int64_t b = 0; b < kBlocks; ++b) first[(size_t) b] = b < ring ? (int32_t) b : basalt::kernels::kKvBlockHidden;
    for (int l = 0; l < n_layers; ++l) {
        cudaMemcpy(table[(size_t) l], first.data(), (size_t) kBlocks * 4, cudaMemcpyHostToDevice);
        LayerSpec spec;
        spec.table = table[(size_t) l];
        spec.blocks = kBlocks;
        spec.arrays = {{K, (uint64_t) kSlotBytes}, {V, (uint64_t) kSlotBytes}};
        spec.nvfp4 = true;
        spec.keys = r.keys;
        spec.key_dim = kDim;
        spec.cos_tab = d_cos;
        spec.sin_tab = d_sin;
        spec.n_rot = kRot;
        spec.rope_base = 1e7;
        spec.packed = true;
        const int id = r.t.add_layer(spec, r.err);
        if (id < 0) {
            std::fprintf(stderr, "%s\n", r.err.c_str());
            return 2;
        }
        r.layers.push_back(id);
    }
    const auto live_records = [&] {   // (of an open file: from its end, not from the folder's listing)
        std::FILE* f = basalt::platform::open_file_utf8(live_records_path(r.dir), "rb");
        CHECK(f != nullptr && basalt::platform::fseek64(f, 0, SEEK_END) == 0);
        const int64_t bytes = f != nullptr ? (int64_t) std::ftell(f) : -1;
        if (f) std::fclose(f);
        return bytes / r.rec;
    };
    r.t.enable_parts();

    // the first conversation has no earlier one; it is longer than the ring's window, so its records are in the live file
    constexpr int64_t kLong = 40960;
    const std::vector<int32_t> a = words(1, kLong), b = words(2, 6144);
    cudaMemset(r.keys, 0x3c, key_bytes);
    r.read(a, 0);
    CHECK(r.zone == 0 && r.t.archived() > 0 && live_records() == r.t.archived());
    // the same again: none of it is memory
    r.read(a, 0);
    CHECK(r.parts() == std::vector<int64_t>{kLong / kPage} && r.zone == 0 && live_records() > 0);
    // it goes on from a checkpoint: no reason to begin anew, nor when it is cut back a little, or by less than is read again
    const auto anew = [&](const std::vector<int32_t>& ids, int64_t from) {
        return r.t.begins_anew(ids.data(), (int64_t) ids.size(), from);
    };
    CHECK(!anew(then(a, kLong, b), 2000));
    CHECK(!anew(then(a, kLong - kPage * 1023, b), 2000));
    CHECK(anew(then(a, kLong - kPage * 1024, b), 2000));
    CHECK(anew(then(a, kLong - 20000, b), 20000));   // (what is read again, and what can be searched for it)
    CHECK(!anew(then(a, kLong - 20000, b), 20001));

    // a new one that has all but its end: that end is its memory, every block of the zone filled
    r.read(then(a, kLong - 8000, b), 0);
    CHECK(r.parts() == std::vector<int64_t>{kLong / kPage} && r.zone == 8000);
    cudaMemset(r.keys, 0, (size_t) (r.zone / kPage * kDim) * 2);
    r.probe(200);
    CHECK(r.asked == Tiers::kZoneRows && r.zero_keys(r.zone / kPage) == 0 && r.t.consistent());
    cudaMemset(r.keys, 0x3c, key_bytes);
    CHECK(anew(then(a, 2000, b), 2000));

    // cut back to its first tokens it is begun anew with a whole zone, and nothing of what was read before in the live
    // file; its own ending is a part by itself
    const std::vector<int32_t> cut = then(a, 2000, b);
    r.read(cut, 0);
    CHECK(r.parts() == (std::vector<int64_t>{6144 / kPage, kLong / kPage}) && live_records() == 0);
    CHECK(r.zone == most && !anew(cut, 2000));

    // it reads on, is cut back and ends there: its part has the blocks it ended with and no more, those of the first one's
    // beginning too (moved with the file)
    r.read(then(cut, (int64_t) cut.size(), words(3, 16384)), (int64_t) cut.size());
    CHECK(live_records() > 8192 / kPage);
    r.read(then(cut, 8000, words(4, 192)), 8000);
    CHECK(r.end - r.zone == 8192);
    r.read(words(5, 4096), 0);
    CHECK(r.parts() == (std::vector<int64_t>{6144 / kPage, 8192 / kPage, kLong / kPage}));
    CHECK(r.zone == most);
    r.probe(3);
    CHECK(r.asked == 3 && r.t.consistent());
    // kept at the end, once
    CHECK(r.t.keep_conversation(r.layers, r.end, r.drain, r.err) && r.t.keep_conversation(r.layers, r.end, r.drain, r.err));
    CHECK(r.parts() == (std::vector<int64_t>{4096 / kPage, 6144 / kPage, 8192 / kPage, kLong / kPage}));

    if (!r.err.empty()) std::fprintf(stderr, "%s\n", r.err.c_str());
    r.t.close();
    std::filesystem::remove_all(r.dir, ec);
    if (failures == 0) std::printf("kv_tiers_parts_test: ok\n");
    return failures == 0 ? 0 : 1;
}
