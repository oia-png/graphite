// FileExpertSource::open_places: the experts neither the card nor the RAM copy holds, read by the engine itself instead of
// through the mapping. Every way to an expert's bytes gives the file's, a verify window computes the same rows as over the
// mapping, also with more experts than places, and a refused opening leaves the mapping. An expert whose slot another one takes
// comes back to a place with its own bytes, and is read from the file until then. A synthetic pack of small experts
// at an odd offset and a small expert cache; needs a CUDA device (exits 77 without one).
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/file_places.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/decode/expert_dispatch.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;
namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int64_t kLayers = 2, kExperts = 128, kWidth = 256, kFf = 128;
constexpr int64_t kHeld = 20;       // the card holds experts [0, kHeld) of each layer
constexpr uint64_t kHead = 1000;    // what the file holds before the experts

/// (`err` by reference: the call that writes it may be the first argument)
void require(bool ok, const std::string& what, const std::string& err = {}) {
    if (!ok) throw std::runtime_error(err.empty() ? what : what + ": " + err);
}

struct TempDirectory {
    fs::path path;
    TempDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("basalt-places-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

struct Pack {
    std::string file;
    uint64_t blob = 0;
    std::vector<uint8_t> bytes;   // every expert's
    const uint8_t* expert(int64_t l, int64_t e) const { return bytes.data() + (size_t) (l * kExperts + e) * (size_t) blob; }
};

Pack make_pack(const TempDirectory& dir) {
    Pack p;
    p.file = (dir.path / "experts.bin").string();
    cpu::NativeFmt fmt;
    std::string err;
    require(cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, kWidth, kFf, fmt, err), "the format", err);
    p.blob = (uint64_t) fmt.bytes;
    p.bytes.resize((size_t) (kLayers * kExperts) * (size_t) p.blob);
    for (int64_t i = 0; i < kLayers * kExperts; ++i) {
        uint8_t* const b = p.bytes.data() + (size_t) i * (size_t) p.blob;
        uint32_t x = (uint32_t) (i * 2654435761u + 1);
        for (uint64_t k = 0; k < p.blob; ++k) {
            x = x * 1664525u + 1013904223u;
            b[k] = (uint8_t) ((x >> 24) % 0x70);   // (codes of any value, and scales that are finite numbers)
        }
        const float scales[4] = {0.01f, 0.02f, 0.015f, 0.0f};
        std::memcpy(b + fmt.tail, scales, sizeof scales);
    }
    std::ofstream out(p.file, std::ios::binary);
    const std::vector<char> head((size_t) kHead, 'h');
    out.write(head.data(), (std::streamsize) head.size());
    out.write((const char*) p.bytes.data(), (std::streamsize) p.bytes.size());
    out.close();
    require((bool) out, "could not write the synthetic pack");
    std::ostringstream text;
    for (int64_t l = 0; l < kLayers; ++l)
        text << l << ' ' << GGML_TYPE_NVFP4 << ' ' << GGML_TYPE_NVFP4 << ' ' << (uint64_t) (l * kExperts) * p.blob << ' ' << p.blob
             << '\n';
    require(cpu::expert_layout_load_text(text.str(), kLayers, kExperts, err, kWidth, kFf), "the layout", err);
    return p;
}

FileRange experts_of(const Pack& p) { return FileRange(p.file, kHead, p.bytes.size()); }

/// A window of `rows` tokens with 10 experts each, over the experts `src` serves: its rows, the card's left at zero.
std::vector<float> window(ExpertSource& src, cpu::ExpertPool& pool, const std::vector<int32_t>& on_card, int64_t layer, int64_t rows,
                          int32_t first) {
    std::vector<float> x((size_t) (rows * kWidth));
    for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((int) (i * 37 % 201) - 100) * 0.01f;
    std::vector<int32_t> ids((size_t) rows * 10);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) ((first + (int64_t) i * 5 / 4) % kExperts);   // (some of them twice)
    std::vector<float> out((size_t) (rows * 10 * kWidth), -1.0f);
    ExpertDispatch d;
    d.pool = &pool;
    d.src = &src;
    d.n_expert = kExperts;
    d.layers = layer;
    d.host_res = on_card.data();
    expert_pool_dispatch_multi(d, x.data(), ids.data(), rows, 10, out.data());
    require(!d.failed, std::string("the window failed: ") + (d.fail != nullptr ? d.fail : ""));
    require(std::all_of(d.job_of.begin(), d.job_of.end(), [](int16_t j) { return j == -1; }) &&
                std::all_of(d.file.of.begin(), d.file.of.end(), [](int16_t j) { return j == -1; }),
            "a window left its maps filled");
    return out;
}

/// A stream that runs nothing until open() is called.
struct Gate {
    std::atomic<bool> passed{false};
    cudaStream_t stream = nullptr;
    Gate() {
        require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaLaunchHostFunc(stream, [](void* p) {
                        while (!((std::atomic<bool>*) p)->load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }, &passed) == cudaSuccess,
                "a stream that waits");
    }
    ~Gate() {
        (void) open();
        (void) cudaStreamDestroy(stream);
    }
    bool open() {
        passed = true;
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }
};

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int run() {
    TempDirectory dir;
    const Pack pack = make_pack(dir);
    std::string err;
    FileExpertSource mapped, src;
    require(mapped.open(experts_of(pack), kLayers, kExperts, err), "the mapped source", err);
    require(src.open(experts_of(pack), kLayers, kExperts, err), "the source", err);
    ExpertCache cache;
    require(cache.open_sized(std::vector<int64_t>((size_t) (kLayers * kHeld), (int64_t) pack.blob), kLayers, kExperts, err), "the cache", err);
    std::vector<int32_t> on_card((size_t) (kLayers * kExperts), -1);
    for (int64_t l = 0; l < kLayers; ++l)
        for (int64_t e = 0; e < kHeld; ++e) {
            const int32_t slot = cache.admit(l, e);
            require(slot >= 0 && cache.fill_slot_blocking(slot, src.blob(l, e), err, (int64_t) pack.blob), "a cache fill", err);
            on_card[(size_t) (l * kExperts + e)] = slot;
        }
    const auto held = [&](int32_t l, int32_t e) { return on_card[(size_t) l * (size_t) kExperts + (size_t) e] >= 0; };
    std::vector<std::pair<int32_t, int32_t>> rank;
    for (int32_t e = 0; e < kExperts; ++e)
        for (int32_t l = 0; l < kLayers; ++l) rank.emplace_back(l, e);

    // without room nothing changes: the mapping serves on
    require(!src.open_places(pack.blob, rank, held, err) && !err.empty() && src.file_places() == nullptr, "places without room");
    int fd = -1;
    uint64_t off = 0;
    require(src.blob(1, 100) != nullptr && src.equals_file(1, 100, src.blob(1, 100)) && src.file_extent(1, 100, fd, off) &&
                !src.file_only(1, 100),
            "the mapping after a refused opening");

    // room for the fewest places a pool has; the first of the rank lie in them
    const uint64_t each = (pack.blob + 2 * 4096 - 2) / 4096 * 4096;
    require(src.open_places(FilePlaces::kLeast * each, rank, held, err), "open_places", err);
    FilePlaces* const places = src.file_places();
    require(places != nullptr && places->places() == FilePlaces::kLeast, "the places");
    require(places->holds(0, (int) kHeld) && places->holds(1, (int) kHeld + 31) && !places->holds(0, (int) kHeld + 32) &&
                !places->holds(0, 0),
            "the most used experts no card holds are in the places first");
    require(!src.file_extent(1, 100, fd, off), "the descriptor is gone");

    // every way to the bytes, of an expert in its place and of one in the file
    std::vector<uint8_t> got((size_t) pack.blob);
    for (const int64_t e : {kHeld, kExperts - 1}) {
        require(src.file_only(1, e), "file_only");
        const uint8_t* b = src.blob(1, e);
        require(b != nullptr && std::memcmp(b, pack.expert(1, e), got.size()) == 0, "blob");
        std::fill(got.begin(), got.end(), (uint8_t) 0);
        require(src.copy_blob(1, e, got.data()) && std::memcmp(got.data(), pack.expert(1, e), got.size()) == 0, "copy_blob");
    }

    // windows: the same rows as over the mapping, whichever experts lie in places, also where a layer's are more than those
    cpu::ExpertPool pool(4);
    for (int pass = 0; pass < 3; ++pass)
        for (int64_t l = 0; l < kLayers; ++l)
            for (const int64_t rows : {1, 4, 12})   // up to 96 experts of one layer in 64 places
                require(same(window(src, pool, on_card, l, rows, 30 + 17 * pass), window(mapped, pool, on_card, l, rows, 30 + 17 * pass)),
                        "a window of " + std::to_string(rows) + " rows");
    const FilePlaces::Counts c = places->counts();
    require(c.served > 0 && c.read > 0 && c.read_bytes == (uint64_t) c.read * pack.blob && src.file_reads() == c.read,
            "the counts");

    // beside a RAM copy of the most used ones the places take only the rest
    FileExpertSource both;
    require(both.open(experts_of(pack), kLayers, kExperts, err), "the source of both", err);
    require(both.pin_cache_complement(cache, err, false, {}, -1, 0, 50 * pack.blob, &rank), "the RAM copy", err);
    require(both.open_places(~0ull >> 8, rank, held, err), "places beside the copy", err);
    int64_t in_copy = 0, in_file = 0;
    for (int64_t l = 0; l < kLayers; ++l)
        for (int64_t e = 0; e < kExperts; ++e) {
            require(both.has_resident(l, e) != both.file_only(l, e), "an expert of the copy is the file's too");
            in_copy += both.has_resident(l, e);
            in_file += both.file_places()->holds((int) l, (int) e);
        }
    require(in_copy == 50 && in_file == both.file_places()->places() && in_file == kLayers * (kExperts - kHeld) - 50,
            "room for all the rest: every expert has one home");
    require(same(window(both, pool, on_card, 1, 12, 25), window(mapped, pool, on_card, 1, 12, 25)), "a window over both");
    require(both.file_reads() == 0, "a window over both read the file");

    // a limit on the RAM is the copy's and the places' together
    FileExpertSource capped;
    require(capped.open(experts_of(pack), kLayers, kExperts, err), "the source under a limit", err);
    require(capped.pin_cache_complement(cache, err, false, {}, -1, 0, 50 * pack.blob, &rank), "the RAM copy", err);
    capped.plan_places(capped.resident_bytes() + 70 * each + each / 2);
    require(capped.open_places(~0ull >> 8, rank, held, err), "places under a limit", err);
    require(capped.file_places()->places() == 70, "the places take what the copy leaves of the limit");

    // more experts to the card than the source has buffers for them, over the slots of others
    for (int32_t i = 0; i < (int32_t) (kLayers * kHeld); ++i)
        require(fill_slot_queued(cache, i, src, i % kLayers, kHeld + 20 + i, err), "fill_slot_queued", err);
    require(sync_queued(cache, src, err), "sync_queued", err);
    for (int32_t i = 0; i < (int32_t) (kLayers * kHeld); ++i) {
        require(cudaMemcpy(got.data(), cache.device_slot(i), got.size(), cudaMemcpyDeviceToHost) == cudaSuccess, "reading a slot");
        require(std::memcmp(got.data(), pack.expert(i % kLayers, kHeld + 20 + i), got.size()) == 0, "an expert on the card");
    }
    require(src.blob(0, kHeld) != nullptr, "blob");
    src.release(0, kHeld);
    require(!places->holds(0, (int) kHeld), "release");

    // the slots change hands: what leaves them comes to the places, copied out before the newcomers are copied in
    (void) places->visit(0, nullptr, 0, nullptr, nullptr);   // (the last window's places are free to go)
    for (int64_t l = 0; l < kLayers; ++l)
        for (int64_t e = 0; e < kExperts; ++e) src.release(l, e);
    constexpr int kMoves = 12;
    const auto layer = [](int i) { return i % (int) kLayers; };
    const auto leaver = [](int i) { return (int) kHeld + 20 + i; };   // (as the slots were filled above)
    const auto newcomer = [](int i) { return (int) kHeld + 80 + i; };
    {
        Gate gate;
        for (int i = 0; i < kMoves; ++i)
            require(src.bring_home(layer(i), leaver(i), cache.device_slot(i), gate.stream) &&
                        src.queue_card_copy(layer(i), newcomer(i), cache.device_slot(i), gate.stream, err),
                    "a swap", err);
        require(src.flush_card_copies(err), "the newcomers' copies", err);
        // nothing has left the card yet: the file serves them, and what a window reads of them keeps the place it got
        for (int i = 0; i < kMoves; ++i)
            require(!places->holds(layer(i), leaver(i)) && src.copy_blob(layer(i), leaver(i), got.data()) &&
                        std::memcmp(got.data(), pack.expert(layer(i), leaver(i)), got.size()) == 0,
                    "an expert on its way home");
        require(same(window(src, pool, on_card, 0, 1, 40), window(mapped, pool, on_card, 0, 1, 40)), "a window beside the way home");
        int64_t read = 0;
        for (int i = 0; i < kMoves; ++i) read += places->holds(layer(i), leaver(i));
        require(read > 0 && read < kMoves && places->counts().came_home == 0, "the window read some of them");
        require(gate.open(), "the swaps");
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (places->counts().came_home < kMoves - read && std::chrono::steady_clock::now() < until)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(places->counts().came_home == kMoves - read, "the others came home");
    }
    const uint64_t from_file = places->counts().copied_bytes;
    for (int i = 0; i < kMoves; ++i) {
        require(src.copy_blob(layer(i), leaver(i), got.data()) &&
                    std::memcmp(got.data(), pack.expert(layer(i), leaver(i)), got.size()) == 0,
                "an expert back from the card");
        require(cudaMemcpy(got.data(), cache.device_slot(i), got.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                    std::memcmp(got.data(), pack.expert(layer(i), newcomer(i)), got.size()) == 0,
                "the expert that took its slot");
    }
    require(places->counts().copied_bytes == from_file, "an expert back from the card was read from the file");
    return 0;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    try {
        run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
    std::puts("file expert places: ok");
    return 0;
}
