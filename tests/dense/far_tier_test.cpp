// The dense far tier over a pool that holds one conversation's exact cells, no more: long prompts, going back to any
// earlier position, a shorter new conversation; a page of whole and of split allocation granules, with the magnifier's probe
// and without, the cells' memory from the driver and from a held KV floor. After every step the cells the attention reads
// exact must be the ones written at their positions. Needs a CUDA device; skips (77) without.
#include "dense/far_tier.hpp"

#include "basalt/dense/model.hpp"

#include "basalt/core/vmm.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using basalt::core::PooledKv;
using basalt::core::SharedKvPool;
using basalt::dense::FarTier;

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL %s\n", what.c_str());
    ++fails;
}

constexpr int kHeads = 8, kDim = 128;
constexpr int64_t kContext = 16384, kWindow = 512, kChunk = 4096;
constexpr uint64_t kRow = (uint64_t) kHeads * kDim * 2;                   // one layer's K (or V) of a position, fp16

// finite fp16 values that tell positions, layers and conversations apart
uint16_t cell_value(int64_t pos, int64_t i, int talk) {
    const uint64_t h = ((uint64_t) pos * 1000003u + (uint64_t) i * 7919u + (uint64_t) talk * 104729u) * 0x9e3779b97f4a7c15ull;
    return (uint16_t) (0x3800u + (h >> 54) + ((h >> 40 & 1u) << 15));
}

struct Bench {
    int layers = 0;
    int64_t exact = 0;      // the cells a session counts on (dense::exact_positions)
    uint64_t budget = 0;    // what the engine's pool holds at least for them (dense::pool_positions), in whole granules
    SharedKvPool shared;
    PooledKv kv;
    FarTier far;
    cudaStream_t s = nullptr;
    uint8_t* cells = nullptr;
    int64_t stride = 0;
    std::vector<int> talk;   // the conversation each held position is of
    std::string err;

    bool open(int n_layers, int64_t mag, bool floor) {
        layers = n_layers;
        basalt::dense::Options o;
        o.max_context = kContext;
        o.far_window = kWindow;
        o.far_mag = mag;
        exact = basalt::dense::exact_positions(o);
        cudaStreamCreate(&s);
        std::vector<void*> at;
        stride = kv.add_cells(std::vector<uint64_t>((size_t) (2 * layers), kRow), kContext, at, err, true);
        if (stride == 0) return false;
        cells = (uint8_t*) at[0];
        const uint64_t gran = basalt::core::vmm::granularity();
        budget = ((uint64_t) basalt::dense::pool_positions(o) * (uint64_t) stride + gran - 1) / gran * gran;
        shared.pool.set_budget(budget);
        if (floor && !shared.hold_floor(budget / 2, err)) return false;
        std::vector<int64_t> k_off, v_off;
        for (int l = 0; l < layers; ++l) {
            k_off.push_back((uint8_t*) at[(size_t) (2 * l)] - cells);
            v_off.push_back((uint8_t*) at[(size_t) (2 * l + 1)] - cells);
        }
        const std::string dir = (std::filesystem::temp_directory_path() / "basalt_far_tier_test").string();
        return far.init(kWindow, mag, dir, layers, kHeads, kHeads, kDim, kContext, cells, stride, kv.granule(), k_off, v_off, err);
    }
    ~Bench() {
        kv.trim(0, shared);
        if (s) cudaStreamDestroy(s);
    }
    std::vector<uint16_t> rows(int64_t from, int64_t to) const {
        const int64_t w = stride / 2;
        std::vector<uint16_t> h((size_t) ((to - from) * w));
        for (int64_t p = from; p < to; ++p)
            for (int64_t i = 0; i < w; ++i) h[(size_t) ((p - from) * w + i)] = cell_value(p, i, talk[(size_t) p]);
        return h;
    }
    // a session's kv_back (dense/session_state.cpp)
    bool back(int64_t positions, bool& refused) {
        return kv.back(std::min(far.backable(positions, exact, kv), kContext), shared, s, refused, err);
    }
    // a request of n tokens that goes on from `pos`, in a session's order: its room at admission, the trim, the rewind or
    // the reset, then its chunks, each written, coded and probed
    bool request(int64_t pos, int64_t n, int which, const std::string& what) {
        bool refused = false;
        const int64_t room = std::min(n + 8, kContext);
        if (!back(room, refused)) return check(false, what + ": admission: " + err), false;
        if (room <= kv.front() && !far.unmagnify(kv, shared, err)) return check(false, what + ": " + err), false;
        kv.trim(room, shared);
        const bool ok = pos == 0 ? far.reset(kv, shared, s, err)
                                 : !far.behind(pos, kv) || far.rewind(pos, kv, shared, s, refused, err);
        if (!ok) return check(false, what + (refused ? ": refused: " : ": failed: ") + err), false;
        talk.resize((size_t) n);
        std::fill(talk.begin() + pos, talk.end(), which);
        same(pos, what + ", before the read");
        if (!back(n, refused)) return check(false, what + ": the read's room: " + err), false;
        for (int64_t p = pos; p < n;) {
            const int64_t m = std::min<int64_t>(kChunk, n - p);
            if (!back(p + m, refused)) return check(false, what + ": a chunk's room: " + err), false;
            check(kv.backed() >= p + m, what + ": the chunk's cells are backed");
            const std::vector<uint16_t> h = rows(p, p + m);
            check(cudaMemcpy(cells + p * stride, h.data(), h.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess, what + ": write a chunk");
            far.set_probe(true);
            std::vector<float> q((size_t) FarTier::kProbeRows * kHeads * kDim);
            for (size_t i = 0; i < q.size(); ++i) q[i] = (float) ((i * 2654435761u + (size_t) p) % 2001) / 1000.0f - 1.0f;
            float* dq = nullptr;
            cudaMalloc(&dq, q.size() * 4);
            cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
            for (int l = 0; l < layers; ++l) far.probe_layer(l, dq, FarTier::kProbeRows, s);
            far.set_probe(false);
            const bool moved = far.advance(p + m, kv, shared, s, err) && far.magnify(kv, shared, s, err);
            cudaFree(dq);
            if (!moved) return check(false, what + ": the chunk's pages: " + err), false;
            p += m;
        }
        same(n, what + ", after the read");
        return true;
    }
    // positions [floor, end) are exact in the run and cover the window; the pages the residency map calls exact below the
    // floor (the magnifier's) hold their cells too
    void same(int64_t end, const std::string& what) {
        const int64_t from = far.floor();
        check(from <= std::max<int64_t>(0, end - kWindow), what + ": the window behind the end is exact");
        check(kv.cell_backing() <= budget, what + ": no more is mapped than the pool holds");
        if (end > from) {
            check(kv.front() <= from && kv.backed() >= end, what + ": the exact cells are mapped");
            if (kv.front() <= from && kv.backed() >= end) {
                const std::vector<uint16_t> want = rows(from, end);
                std::vector<uint16_t> got(want.size());
                check(cudaMemcpy(got.data(), cells + from * stride, got.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess && got == want,
                      what + ": the exact cells are those written");
            }
        }
        std::vector<uint8_t> res((size_t) (kContext / FarTier::kPage));
        cudaMemcpy(res.data(), far.res(), res.size(), cudaMemcpyDeviceToHost);
        for (int64_t p = 0; p < std::min(from, end) / FarTier::kPage; ++p) {
            if (!res[(size_t) p]) continue;
            ++magnified;
            const std::vector<uint16_t> want = rows(p * FarTier::kPage, (p + 1) * FarTier::kPage);
            std::vector<uint16_t> got(want.size());
            check(cudaMemcpy(got.data(), cells + p * FarTier::kPage * stride, got.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess && got == want,
                  what + ": magnified page " + std::to_string(p) + " holds its cells");
        }
    }
    int magnified = 0;
};

void run(int layers, int64_t mag, bool probed, bool floor) {
    const std::string setup = " (" + std::to_string(layers) + " layers, magnifier " + std::to_string((long long) mag) + (floor ? ", a held floor)" : ")");
    Bench b;
    if (!b.open(layers, mag, floor)) return check(false, "open" + setup + ": " + b.err);
    b.request(0, 9000, 1, "a long prompt" + setup);
    check((b.magnified > 0) == probed, "the magnifier holds pages only with a probe" + setup);
    const int64_t most = kWindow + FarTier::kPage + mag;
    check(b.far.rewind_cost(8000) <= most && b.far.rewind_cost(3000) <= most, "a rewind costs the window it brings back" + setup);
    b.request(8990, 9000, 1, "back within the window" + setup);
    for (const int64_t pos : {8400, 8300, 8200, 8100})
        b.request(pos, 9000, 1, "back to " + std::to_string((long long) pos) + " near the floor" + setup);
    b.request(6000, 6001, 1, "the prompt again after a long answer" + setup);
    b.request(6001, 9500, 2, "on from there" + setup);
    b.request(3000, 9400, 3, "an edit in the middle" + setup);
    b.request(100, 9000, 4, "an edit near the start" + setup);
    b.request(0, 7000, 5, "a shorter new conversation" + setup);
    b.request(0, 1500, 6, "a short new conversation" + setup);
    b.request(1500, 9000, 6, "a long turn after it" + setup);
    b.request(0, 400, 7, "a new conversation inside the window" + setup);
    b.request(0, 9000, 8, "a long prompt again" + setup);
    // no room for a rewind: refused, nothing lost, and the same rewind works once there is room
    for (const int64_t pos : {8200, 4000}) {
        bool refused = false;
        std::string err;
        b.shared.pool.set_budget(b.budget / 16);
        check(!b.far.rewind(pos, b.kv, b.shared, b.s, refused, err) && refused, "a rewind without room is refused" + setup);
        b.shared.pool.set_budget(b.budget);
        b.request(pos, 9000, 9, "the refused rewind again" + setup);
    }
    b.far.reset(b.kv, b.shared, b.s, b.err);
    b.kv.trim(0, b.shared);
    check(b.shared.pool.free() == b.budget && b.kv.backing() == 0, "everything went back to the pool" + setup);
}
}  // namespace

// the archives of ended runs go, those of running ones, new unnamed ones and other files stay
void stale_archives() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "basalt_far_tier_stale_test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::string own = "graphite-far-" + std::to_string(basalt::platform::process_id()) + "-1f.bin";
    const std::string dead = "graphite-far-2147483644-1f.bin", fresh = "graphite-far-1f.bin", old = "graphite-far-2f.bin", other = "kept.bin";
    for (const std::string& n : {own, dead, fresh, old, other}) std::ofstream(dir / n) << "x";
    fs::last_write_time(dir / old, fs::file_time_type::clock::now() - std::chrono::hours(1));
    basalt::dense::remove_stale_archives(dir.string());
    for (const std::string& n : {own, fresh, other}) check(fs::exists(dir / n), n + " was removed");
    for (const std::string& n : {dead, old}) check(!fs::exists(dir / n), n + " was left");
    fs::remove_all(dir);
}

int main() {
    stale_archives();
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || !basalt::core::vmm::supported()) {
        cudaGetLastError();
        std::puts("no CUDA device with virtual memory management: skipped");
        return 77;
    }
    for (const bool floor : {false, true}) {
        run(4, 256, true, floor);    // a page is one granule
        run(3, 512, true, floor);    // four pages are three granules: the front lies inside a page
        run(3, 256, false, floor);   // fewer magnifier pages than such a unit: the newest coded pages stay exact
    }
    std::printf(fails == 0 ? "far_tier_test: ok\n" : "far_tier_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
