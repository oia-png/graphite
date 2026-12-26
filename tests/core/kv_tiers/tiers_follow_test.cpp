// tests/core/kv_tiers/tiers_follow_test.cpp - the magnifier following an answer beside its windows (Tiers::before_window)
// against tiers that get the same choices between two windows, through magnify(): at every boundary the same blocks are
// visible, whatever the scores, the choosing and the reads take. Exact records, three layers of byte slots whose every cell
// says which position it is and when it was written, scripted selections, no model.
//
// Two worlds run one random script: prompt reads with their probes, decode windows with refused drafts, windows tried
// again, rewinds inside the window and into the archive, reads folded into windows, batch windows, answers long enough to
// archive while a choice is under way, new conversations, calls that drop the choice, asks that fail. A mirror of the
// tiers' positions says when a choice is asked for, lands or is dropped. After every step: the same visible blocks, the
// right cells in them, no hole written, ring and table in agreement; and the rows a choice was given are the accepted
// positions', though the next window writes its own while they are being copied.
// Then by hand: records that cannot be read, a limit on what one choice brings back, layers and tiers that go while a
// choice is under way, following switched off.
//   kv_tiers_follow_test [events a pair]
#include "basalt/core/diag.hpp"
#include "basalt/core/kv_tiers/follow_choice.hpp"
#include "basalt/core/kv_tiers/part_store.hpp"
#include "basalt/core/kv_tiers/tiers.hpp"
#include "basalt/kernels/kv_blocks.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace basalt::core::kv_tiers;

namespace {

constexpr int64_t kPage = 4, kWindow = 4096, kChunk = 4096, kBlocks = 16384, kCells = kBlocks * kPage, kMagnifier = 1024;
constexpr int64_t kAhead = 1024, kFar = 4096;   // Tiers::ensure: the slots past a window's end, an end it leaves to a read
constexpr int64_t kRowDim = 6, kCap = 256, kBestCells = 8;
constexpr int64_t kLongest = 48;                // the longest window whose rows leave the asked ones alone
constexpr int kLayers = 3, kArrays = 2;
constexpr uint64_t kSlotBytes[kArrays] = {64, 32}, kRecord = 96;
constexpr uint64_t kGuard = 64;                 // bytes around the arrays nobody writes
constexpr uint8_t kHole = 0xa5;
constexpr uint64_t kHoleWord = 0xa5a5a5a5a5a5a5a5ull;
const char* const kRefused = "the test refuses";

int failures = 0;
std::string where;   // what the test is at, for a failure's line

void fail(const std::string& what) {
    if (++failures <= 20) std::fprintf(stderr, "FAIL (%s): %s\n", where.c_str(), what.c_str());
}
#define CHECK(c)                                                                      \
    do {                                                                              \
        if (!(c)) fail(std::string("line ") + std::to_string(__LINE__) + ": " + #c);  \
    } while (0)

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s (%s): %s\n", what, where.c_str(), cudaGetErrorString(e));
    std::fflush(stderr);
    std::_Exit(2);
}
template <class T>
T* on_card(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T)), "device memory");
    return p;
}
template <class T>
T* pinned(size_t n) {
    T* p = nullptr;
    ck(cudaHostAlloc((void**) &p, n * sizeof(T), cudaHostAllocDefault), "page-locked memory");
    return p;
}
cudaStream_t io = nullptr;   // the test's own copies: a stream no other one waits for

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
void spin(int ms) {   // (a sleep would last as long as the system's timer likes)
    const auto t0 = std::chrono::steady_clock::now();
    while (ms_since(t0) < ms) std::this_thread::yield();
}

double& flag(const char* name) { return basalt::core::diagnostics().exp[name]; }
void no_flag(const char* name) { basalt::core::diagnostics().exp.erase(name); }

// What every cell and every row should hold: bytes that follow from its layer, its place and the write that made it.
struct Truth {
    std::vector<uint32_t> version = std::vector<uint32_t>((size_t) kCells, 0);   // the last write of each position
    uint32_t last = 0;

    void write(int64_t lo, int64_t hi) {
        ++last;
        for (int64_t p = lo; p < hi; ++p) version[(size_t) p] = last;
    }
    uint64_t word(int layer, int array, int64_t pos, int w) const {
        uint64_t x = ((uint64_t) version[(size_t) pos] << 32) + ((uint64_t) pos << 8) + (uint64_t) (layer * 16 + array * 4 + w);
        x = (x + 0x9e3779b97f4a7c15ull) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 29)) * 0x94d049bb133111ebull;
        return x ^ (x >> 32);
    }
    float row(int layer, int64_t pos, int64_t d) const {
        return (float) (word(layer, 2, pos, 0) % 4096) * 16.0f + (float) d + (float) (version[(size_t) pos] % 1024) * 65536.0f;
    }
};

// One layer of a world: its arrays on the card, `mul` pages a slot (the pages between are holes), its block table, and
// both as read last.
struct Pool {
    int id = -1;       // the tier layer
    int number = 0;    // the layer's own number: Truth's
    uint64_t mul = 1, bytes = 0, base[kArrays] = {};
    uint8_t *card = nullptr, *host = nullptr;
    int32_t *table = nullptr, *entries = nullptr;
    float* rows = nullptr;       // page-locked: the answer's rows on their way to the card
    int32_t* positions = nullptr;

    uint64_t* cell(int array, int32_t entry, int64_t pos) const {
        const uint64_t cell_bytes = kSlotBytes[array] / (uint64_t) kPage;
        return reinterpret_cast<uint64_t*>(host + base[array] + (uint64_t) entry * kSlotBytes[array] +
                                           (uint64_t) (pos % kPage) * cell_bytes);
    }
    static int words(int array) { return (int) (kSlotBytes[array] / (uint64_t) kPage / 8); }
    __half* keys() const { return reinterpret_cast<__half*>(table); }   // (never read here: only handed on)
    int key_dim() const { return 3 + number; }
};

class World {
public:
    std::unique_ptr<Tiers> tiers = std::make_unique<Tiers>();
    std::vector<Pool> pools;   // the layers that are there
    std::filesystem::path dir;

    World(const std::filesystem::path& folder, int64_t every, const FollowScore& score) : dir(folder) {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        Config c;
        c.window_cells = kWindow;
        c.magnifier_cells = kMagnifier;
        c.block_cells = kPage;
        c.dir = dir.string();
        c.follow_every = every;
        tiers->configure(c);
        tiers->follow({kRowDim, kCap, kBestCells}, score);
        CHECK(tiers->following() == (every > 0));
        for (int l = 0; l < kLayers; ++l) join(l);
    }
    ~World() {
        tiers.reset();
        for (Pool& p : pools) free_pool(p);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    World(const World&) = delete;
    World& operator=(const World&) = delete;

    void join(int number) {
        Pool p;
        p.number = number;
        p.mul = number % 2 != 0 ? 2 : 1;
        const uint64_t ring = (uint64_t) tiers->ring_slots();
        p.base[0] = kGuard;
        p.base[1] = p.base[0] + ring * p.mul * kSlotBytes[0] + kGuard;
        p.bytes = p.base[1] + ring * p.mul * kSlotBytes[1] + kGuard;
        p.card = on_card<uint8_t>(p.bytes);
        p.host = pinned<uint8_t>(p.bytes);
        p.table = on_card<int32_t>((size_t) kBlocks);
        p.entries = pinned<int32_t>((size_t) kBlocks);
        p.rows = pinned<float>((size_t) (FollowRule::kKept * kRowDim));
        p.positions = pinned<int32_t>((size_t) FollowRule::kKept);
        std::memset(p.host, kHole, p.bytes);
        for (int64_t b = 0; b < kBlocks; ++b)   // the table as the tiers expect to find it
            p.entries[b] = b < tiers->ring_blocks() ? (int32_t) (b * (int64_t) p.mul) : basalt::kernels::kKvBlockHidden;
        ck(cudaMemcpyAsync(p.card, p.host, p.bytes, cudaMemcpyHostToDevice, io), "a layer's arrays");
        ck(cudaMemcpyAsync(p.table, p.entries, (size_t) kBlocks * 4, cudaMemcpyHostToDevice, io), "a layer's table");
        ck(cudaStreamSynchronize(io), "a layer");
        LayerSpec spec;
        spec.table = p.table;
        spec.blocks = kBlocks;
        spec.slot_mul = (int64_t) p.mul;
        for (int a = 0; a < kArrays; ++a) spec.arrays.push_back({p.card + p.base[a], kSlotBytes[a]});
        spec.keys = p.keys();
        spec.key_dim = p.key_dim();
        std::string err;
        p.id = tiers->add_layer(spec, err);
        if (p.id < 0) fail("add_layer: " + err);
        pools.push_back(p);
    }
    void leave(size_t i) {
        tiers->remove_layer(pools[i].id);
        free_pool(pools[i]);
        pools.erase(pools.begin() + (std::ptrdiff_t) i);
    }
    std::vector<int> layers() const {
        std::vector<int> out;
        for (const Pool& p : pools) out.push_back(p.id);
        return out;
    }
    const Pool* of(int id) const {
        for (const Pool& p : pools)
            if (p.id == id) return &p;
        return nullptr;
    }

    // the card's tables and arrays as they are now
    void read() {
        for (Pool& p : pools) {
            ck(cudaMemcpyAsync(p.entries, p.table, (size_t) kBlocks * 4, cudaMemcpyDeviceToHost, io), "reading a table");
            ck(cudaMemcpyAsync(p.host, p.card, p.bytes, cudaMemcpyDeviceToHost, io), "reading the arrays");
        }
        ck(cudaStreamSynchronize(io), "reading a world");
    }
    // A window or a chunk writes positions [lo, hi) where the table says, and with `rows` its rows. Whole arrays go back to
    // the card: a page that moved behind the tiers' calls would be seen as lost.
    void write(const Truth& truth, int64_t lo, int64_t hi, bool rows) {
        for (Pool& p : pools) {
            for (int64_t pos = lo; pos < hi; ++pos) {
                const int32_t e = p.entries[pos / kPage];
                if (e < 0) {
                    fail("layer " + std::to_string(p.number) + ": no slot to write position " + std::to_string(pos));
                    return;
                }
                for (int a = 0; a < kArrays; ++a)
                    for (int w = 0; w < Pool::words(a); ++w) p.cell(a, e, pos)[w] = truth.word(p.number, a, pos, w);
            }
            ck(cudaMemcpyAsync(p.card, p.host, p.bytes, cudaMemcpyHostToDevice, io), "writing the arrays");
            const AnswerRows kept = tiers->answer_rows(p.id);
            if (!rows || kept.q == nullptr) continue;
            const int64_t K = kept.rows;
            for (int64_t pos = lo; pos < hi; ++pos) {
                for (int64_t d = 0; d < kRowDim; ++d) p.rows[(pos % K) * kRowDim + d] = truth.row(p.number, pos, d);
                p.positions[pos % K] = (int32_t) pos;
            }
            const int64_t first = lo % K, run = std::min(hi - lo, K - first);
            for (const auto& [at, n] : {std::pair<int64_t, int64_t>{first, run}, std::pair<int64_t, int64_t>{0, hi - lo - run}})
                if (n > 0) {
                    ck(cudaMemcpyAsync(kept.q + at * kRowDim, p.rows + at * kRowDim, (size_t) (n * kRowDim) * sizeof(float),
                                       cudaMemcpyHostToDevice, io), "writing rows");
                    ck(cudaMemcpyAsync(kept.pos + at, p.positions + at, (size_t) n * 4, cudaMemcpyHostToDevice, io),
                       "writing the rows' positions");
                }
        }
        ck(cudaStreamSynchronize(io), "writing a world");
    }
    // What is wrong with the world as read last, where positions [0, end) are written; empty: nothing.
    std::string wrong(const Truth& truth, int64_t end) const {
        const int64_t arch = tiers->archived(), ring = tiers->ring_slots();
        if (!tiers->consistent()) return "ring and table differ";
        for (const Pool& p : pools) {
            const auto at = [&p](int64_t b) { return "layer " + std::to_string(p.number) + ", block " + std::to_string(b); };
            for (int64_t b = 0; b < kBlocks; ++b) {
                const int32_t e = p.entries[b];
                if (e < 0) {
                    if (e != basalt::kernels::kKvBlockHidden) return at(b) + ": entry " + std::to_string(e);
                    if (b >= arch && b * kPage < end) return at(b) + " is hidden and not archived";
                    continue;
                }
                if (e % (int32_t) p.mul != 0 || e / (int64_t) p.mul >= ring) return at(b) + ": entry " + std::to_string(e);
                for (int64_t pos = b * kPage; pos < std::min(end, (b + 1) * kPage); ++pos)
                    for (int a = 0; a < kArrays; ++a)
                        for (int w = 0; w < Pool::words(a); ++w)
                            if (p.cell(a, e, pos)[w] != truth.word(p.number, a, pos, w))
                                return at(b) + " (entry " + std::to_string(e) + ", archived below " + std::to_string(arch) +
                                       "): position " + std::to_string(pos) + " does not hold its bytes in array " + std::to_string(a);
            }
            const auto untouched = [&p](uint64_t from, uint64_t n) {
                const uint64_t* w = reinterpret_cast<const uint64_t*>(p.host + from);
                return std::all_of(w, w + n / 8, [](uint64_t x) { return x == kHoleWord; });
            };
            bool holes = untouched(0, kGuard) && untouched(p.base[1] - kGuard, kGuard) && untouched(p.bytes - kGuard, kGuard);
            for (int a = 0; a < kArrays; ++a)
                for (uint64_t page = 0; page < (uint64_t) ring * p.mul; ++page)
                    if (page % p.mul != 0) holes = holes && untouched(p.base[a] + page * kSlotBytes[a], kSlotBytes[a]);
            if (!holes) return "layer " + std::to_string(p.number) + ": bytes between the slots are written";
        }
        return {};
    }

private:
    static void free_pool(Pool& p) {
        cudaFree(p.card);
        cudaFree(p.table);
        for (void* h : {(void*) p.host, (void*) p.entries, (void*) p.rows, (void*) p.positions}) cudaFreeHost(h);
    }
};

// Rows' selections, as an indexer gives them.
struct Picks {
    int64_t rows = 0, best_cells = 0;
    std::vector<int32_t> ids, width, n_kv, best;
};

// The selections of the rows of positions [first, first + rows): whole blocks in ascending order out of all a row sees,
// half of them in one region, or the blocks of `named`; behind a row's width other archived cells (nobody may read them);
// now and then a row whose selection is the identity.
Picks pick_rows(std::mt19937& rng, int64_t first, int64_t rows, int64_t archived, const std::vector<int32_t>& named) {
    const auto below = [&rng](int64_t n) { return (int32_t) (rng() % (uint32_t) std::max<int64_t>(n, 1)); };
    Picks p;
    p.rows = rows;
    p.best_cells = named.empty() && archived >= 64 && below(5) != 0 ? kBestCells : 0;
    p.ids.resize((size_t) (rows * kCap));
    p.best.assign((size_t) (rows * kBestCells), 0);
    for (int32_t& id : p.ids) id = below(archived * kPage);
    const int32_t region = below(archived);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t seen = first + r + 1, blocks = std::max<int64_t>(seen / kPage, 1);
        std::vector<int32_t> b = named;
        for (int i = 0; named.empty() && i < kCap / kPage; ++i)
            b.push_back(below(2) != 0 ? (int32_t) std::min<int64_t>(region + below(300), blocks - 1) : below(blocks));
        std::sort(b.begin(), b.end());
        b.erase(std::unique(b.begin(), b.end()), b.end());
        for (size_t i = 0; i < b.size(); ++i)
            for (int64_t k = 0; k < kPage; ++k) p.ids[(size_t) (r * kCap + (int64_t) i * kPage + k)] = (int32_t) (b[i] * kPage + k);
        p.width.push_back((int32_t) ((int64_t) b.size() * kPage));
        p.n_kv.push_back(named.empty() && below(8) == 0 ? p.width.back() : (int32_t) seen);
        if (p.best_cells > 0) {
            const int32_t x = below(archived - 1), y = x + 1 + below(archived - x - 1);
            for (int64_t k = 0; k < kPage; ++k) {
                p.best[(size_t) (r * kBestCells + k)] = (int32_t) (x * kPage + k);
                p.best[(size_t) (r * kBestCells + kPage + k)] = (int32_t) (y * kPage + k);
            }
        }
    }
    return p;
}

// One layer's part of a choice: its answer, and what it was asked with.
struct Part {
    int id = -1;
    Picks picks;
    std::vector<float> want;                   // the rows of the asked positions
    float* seen = nullptr;                     // page-locked: the rows the choice was given
    int32_t *ids = nullptr, *best = nullptr;   // where its selections go
    int hold_ms = 0;
};
struct Asked {
    int64_t first = 0, rows = 0, archived = 0;
    int layers = 0;
    Part parts[kLayers];
};

void CUDART_CB hold_stream(void* ms) { spin((int) reinterpret_cast<intptr_t>(ms)); }
void CUDART_CB deliver(void* p) {   // the card's scores and selections, some time later
    const Part& part = *static_cast<const Part*>(p);
    spin(part.hold_ms);
    std::copy(part.picks.ids.begin(), part.picks.ids.end(), part.ids);
    if (part.picks.best_cells > 0) std::copy(part.picks.best.begin(), part.picks.best.end(), part.best);
}

// What a model brings to the tiers, scripted: the scoring of its rows and the order behind the work that writes the keys.
class Model {
public:
    static constexpr int kNone = -2, kSettle = -1;
    int refuse = kNone;           // what fails at the next ask: kSettle, or the scoring of its layer 0, 1, ...; once
    int hold_ms = 0;              // the longest a step on the stream takes longer than it must
    std::vector<int32_t> named;   // the blocks every row names (empty: at random)
    int scored = 0, settled = 0;

    Model(const Truth& truth, uint32_t seed) : truth_(truth), rng_(seed) {
        for (Asked& a : asked_)
            for (Part& p : a.parts) p.seen = pinned<float>((size_t) (FollowRule::kRows * kRowDim));
    }
    ~Model() {
        for (Asked& a : asked_)
            for (Part& p : a.parts) cudaFreeHost(p.seen);
    }
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    void bind(const World* w) { world_ = w; }
    const Asked& latest() const { return asked_[last_]; }

    bool settle(void* stream, std::string& err) {
        ++settled;
        if (refuse == kSettle) {
            refuse = kNone;
            err = kRefused;
            return false;
        }
        const int ms = delay(2);
        return ms == 0 || cudaLaunchHostFunc((cudaStream_t) stream, hold_stream, reinterpret_cast<void*>((intptr_t) ms)) == cudaSuccess;
    }
    int64_t score(const FollowAsk& a, std::string& err) {
        ++scored;
        if (a.index == 0) {
            last_ ^= 1;   // the choice before this one may still have to be given to the reference
            asked_[last_].first = a.first;
            asked_[last_].rows = a.rows;
            asked_[last_].archived = a.archived;
            asked_[last_].layers = 0;
        }
        Asked& q = asked_[last_];
        const Pool* pool = world_->of(a.layer);
        if (pool == nullptr || a.index != q.layers || a.index >= kLayers || a.first != q.first || a.rows != q.rows ||
            a.archived != q.archived || a.rows < 1 || a.rows > FollowRule::kRows || a.keys != pool->keys() ||
            a.key_dim != pool->key_dim() || a.stream == nullptr) {
            fail("an ask that makes no sense");
            err = "the ask makes no sense";
            return -1;
        }
        if (refuse == a.index) {
            refuse = kNone;
            err = kRefused;
            return -1;
        }
        Part& p = q.parts[q.layers++];
        p.id = a.layer;
        p.picks = pick_rows(rng_, a.first, a.rows, a.archived, named);
        p.want.clear();
        for (int64_t r = 0; r < a.rows; ++r)
            for (int64_t d = 0; d < kRowDim; ++d) p.want.push_back(truth_.row(pool->number, a.first + r, d));
        p.ids = a.ids;
        p.best = a.best;
        p.hold_ms = delay(4);
        std::copy(p.picks.width.begin(), p.picks.width.end(), a.width);
        std::copy(p.picks.n_kv.begin(), p.picks.n_kv.end(), a.n_kv);
        const cudaStream_t s = (cudaStream_t) a.stream;
        if (cudaMemcpyAsync(p.seen, a.q, p.want.size() * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaLaunchHostFunc(s, deliver, &p) != cudaSuccess) {
            err = "the test's stream";
            return -1;
        }
        return p.picks.best_cells;
    }

private:
    int delay(uint32_t one_in) { return hold_ms > 0 && rng_() % one_in == 0 ? 1 + (int) (rng_() % (uint32_t) hold_ms) : 0; }

    const Truth& truth_;
    const World* world_ = nullptr;
    std::mt19937 rng_;
    Asked asked_[2];
    int last_ = 0;
};

struct Setup {
    int64_t every = 8, lag = 1;
    int readers = 15;
    int slow_ms = 0;   // kv_follow_slow: before each layer's choosing
    int hold_ms = 0;   // Model::hold_ms
    int fresh = 0;     // kv_follow_fresh (0: the tiers' own)
};

struct Counts {
    int64_t windows = 0, asks = 0, lands = 0, at_once = 0, in_ensure = 0, dropped = 0, refused = 0, back = 0;
};
Counts total;

std::filesystem::path folder(const char* name) {
    std::error_code ec;
    return std::filesystem::temp_directory_path(ec) / "kv_tiers_follow_test" / name;
}

// The tiers that follow and, beside them, those that are told; the script's steps for both.
class Pair {
public:
    Pair(const Setup& s, uint32_t seed, bool with_reference)
        : setup_(set_flags(s)), model_(truth_, seed * 7 + 1), rng_(seed),
          follows_(folder("follows"), s.every, [this](const FollowAsk& a, std::string& e) { return model_.score(a, e); }) {
        model_.bind(&follows_);
        model_.hold_ms = s.hold_ms;
        if (with_reference) told_ = std::make_unique<World>(folder("told"), 0, FollowScore{});
        rule_.init(s.every, s.lag);
    }

    bool ok() const { return failures == 0; }
    bool busy() const { return busy_; }
    int64_t position() const { return pos_; }
    int64_t archived() const { return follows_.tiers->archived(); }
    World& world() { return follows_; }
    Model& model() { return model_; }
    const Counts& counts() const { return n_; }
    bool shown(size_t layer, int64_t b) const { return follows_.pools[layer].entries[b] >= 0; }

    void run(int events) {
        fresh();
        for (int e = 0; e < events && ok(); ++e) {
            event_ = e;
            event();
        }
    }

    // a new conversation in the sequence
    void begin() {
        step("a new conversation");
        both([this](World& w, std::string& e) { return w.tiers->begin_conversation(w.layers(), pos_, drain(), e) == 0; });
        forgotten();
        rule_.restart(0);
        pos_ = end_ = disk_hi_ = 0;
        look();
    }

    // a prompt of n tokens, chunk by chunk, each layer's probe before its cells
    void read(int64_t n) {
        const int64_t pos0 = pos_, stop = pos_ + n;
        ensure(stop);   // its admission
        while (pos_ < stop && ok()) {
            const int64_t lo = pos_, hi = std::min(stop, lo + kChunk);
            step("a chunk");
            both([&](World& w, std::string& e) { return w.tiers->prepare(w.layers(), lo, hi, drain(), e); });
            prepared(lo, hi);
            look();
            bool probed = false;
            for (size_t l = 0; l < follows_.pools.size(); ++l) {
                const ProbeSchedule::Due due = follows_.tiers->probe_due(follows_.pools[l].id, pos0, stop, lo, hi - lo);
                if (told_ != nullptr)
                    CHECK(told_->tiers->probe_due(told_->pools[l].id, pos0, stop, lo, hi - lo).own == due.own);
                if (!due.own || told_ == nullptr) continue;   // (a script alone keeps the heat to its own choices)
                choose(l, hi);
                probed = true;
            }
            if (probed) look();
            write(lo, hi, false);
            pos_ = hi;
        }
    }

    // a decode window of T positions behind the accepted end, `taken` of them accepted
    void window(int64_t T, int64_t taken, bool keeps, bool reading, bool twice = false) {
        ++n_.windows;
        const int64_t lo = pos_, hi = lo + T;
        for (int i = 0; i < (twice ? 2 : 1) && ok(); ++i) {   // (the second time: the window is tried again)
            ensure(hi);
            rewind(lo, hi);
            boundary(lo, hi, keeps, reading);
        }
        if (!ok()) return;
        write(lo, hi, keeps);
        pos_ += taken;
    }

    // windows of eight accepted positions until a choice has landed
    void follow_once() {
        const int64_t before = n_.lands;
        for (int i = 0; i < 16 && n_.lands == before && ok(); ++i) window(8, 8, true, false);
        CHECK(n_.lands == before + 1);
    }

    void remove(size_t layer) {
        step("a layer goes");
        follows_.leave(layer);
        forgotten();
    }

    // n blocks hidden in every layer, no two of them neighbours, strewn over the archive
    std::vector<int32_t> hidden(int64_t n) const {
        std::vector<int32_t> all, out;
        for (int64_t b = 1; b < archived(); ++b) {
            bool every = all.empty() || b > all.back() + 1;
            for (size_t l = 0; l < follows_.pools.size(); ++l) every = every && !shown(l, b);
            if (every) all.push_back((int32_t) b);
        }
        for (int64_t i = 0; i < n && (int64_t) all.size() >= n; ++i) out.push_back(all[(size_t) (i * (int64_t) all.size() / n)]);
        return out;
    }

private:
    static Setup set_flags(const Setup& s) {
        where = "a pair's start";
        flag("kv_follow_lag") = (double) s.lag;
        flag("kv_follow_readers") = s.readers;
        flag("kv_follow_slow") = s.slow_ms;
        if (s.fresh > 0) flag("kv_follow_fresh") = s.fresh;
        else no_flag("kv_follow_fresh");
        return s;
    }
    static Drain drain() {
        return [](std::string&) { return true; };   // the test's own copies have ended at every call
    }
    int64_t pick(int64_t lo, int64_t hi) { return lo + (int64_t) (rng_() % (uint32_t) (hi - lo + 1)); }

    void step(const char* what) {
        where = "every " + std::to_string(setup_.every) + ", lag " + std::to_string(setup_.lag) + ", readers " +
                std::to_string(setup_.readers) + ", slow " + std::to_string(setup_.slow_ms) + ", event " +
                std::to_string(event_) + ", position " + std::to_string(pos_) + ": " + what;
    }
    template <class F>
    void both(F call) {
        for (World* w : {&follows_, told_.get()})
            if (std::string err; w != nullptr && !call(*w, err)) fail(std::string(w == &follows_ ? "following" : "told") + ": " + err);
    }

    // --- the mirror: what the tiers' positions become
    void prepared(int64_t lo, int64_t hi) {
        forgotten();
        rule_.restart(hi);
        const int64_t arch = archived();
        disk_hi_ = lo == 0 ? arch : lo < end_ ? std::max(arch, std::min(disk_hi_, lo / kPage)) : std::max(disk_hi_, arch);
        end_ = hi;
    }
    // the choice under way, if there is one, was dropped by the last call
    void forgotten() {
        if (!busy_) return;
        busy_ = false;
        ++n_.dropped;
        rows_right(model_.latest());
    }

    void ensure(int64_t hi) {
        step("ensure");
        const bool moves = hi > end_ && hi <= end_ + kFar, lands = moves && busy_;
        if (lands) tell(model_.latest());   // before the reference archives anything
        both([&](World& w, std::string& e) { return w.tiers->ensure(w.layers(), hi, drain(), e); });
        if (lands) {
            busy_ = false;
            ++n_.in_ensure;
            rows_right(model_.latest());
        }
        if (!moves) return;
        end_ = hi + kAhead;
        disk_hi_ = std::max(disk_hi_, archived());
        look();
    }
    void rewind(int64_t lo, int64_t hi) {
        step("a rewind");
        const bool back = lo > 0 && lo < end_ && lo / kPage < disk_hi_;
        both([&](World& w, std::string& e) { return w.tiers->rewind_window(w.layers(), lo, hi, drain(), e); });
        if (!back) return;
        prepared(lo, std::max(hi, lo + 1));
        look();
    }
    void boundary(int64_t lo, int64_t hi, bool keeps, bool reading) {
        step(reading ? "a reading window" : keeps ? "a window" : "a batch window");
        const FollowRule::Step s = rule_.window(lo, hi, keeps, reading, busy_, archived() > 0);
        const Asked& before = model_.latest();   // one boundary may land it and ask for the next
        const int refuse = s.rows > 0 ? model_.refuse : Model::kNone, layers = (int) follows_.pools.size();
        const int scored = model_.scored, settled = model_.settled;
        NextWindow w;
        w.lo = lo;
        w.hi = hi;
        w.keeps_rows = keeps;
        w.reading = reading;
        w.settle = [this](void* stream, std::string& e) { return model_.settle(stream, e); };
        std::string err;
        const bool done = follows_.tiers->before_window(follows_.layers(), w, err);
        if (refuse == Model::kNone ? !done : done || err != kRefused) fail("before_window: " + (done ? "true" : err));
        CHECK(model_.settled - settled == (s.rows > 0 ? 1 : 0));
        CHECK(model_.scored - scored == (s.rows == 0 ? 0 : refuse == Model::kNone ? layers : refuse + 1));
        if (s.land || s.drop) rows_right(before);
        if (s.land) tell(before);
        n_.dropped += s.drop;
        busy_ = busy_ && !s.land && !s.drop;
        if (refuse != Model::kNone) {
            ++n_.refused;
        } else if (s.rows > 0) {
            ++n_.asks;
            const Asked& q = model_.latest();
            CHECK(q.first == lo - s.rows && q.rows == s.rows && q.archived == archived() && q.layers == layers);
            busy_ = !s.land_now;
            if (s.land_now) {
                n_.at_once += setup_.lag != 0;
                rows_right(q);
                tell(q);
            }
        }
        look();
    }
    // --- the end of the mirror

    // the reference gets the choice now
    void tell(const Asked& q) {
        ++n_.lands;
        landed_ = true;
        if (told_ == nullptr) return;
        for (int i = 0; i < q.layers; ++i) magnify(*told_, (size_t) i, q.parts[i].picks, q.first + q.rows);
    }
    // the rows the choice was given are those of the positions it was asked of
    void rows_right(const Asked& q) {
        for (int i = 0; i < q.layers; ++i)
            if (std::memcmp(q.parts[i].seen, q.parts[i].want.data(), q.parts[i].want.size() * sizeof(float)) != 0)
                fail("the choice of layer " + std::to_string(i) + " was given other rows than [" + std::to_string(q.first) + ", " +
                     std::to_string(q.first + q.rows) + ")");
    }
    void magnify(World& w, size_t layer, const Picks& p, int64_t at) {
        std::string err;
        if (!w.tiers->magnify(w.pools[layer].id, p.ids.data(), p.rows, kCap, p.width.data(), p.n_kv.data(), at, 0, 0.0, false, err,
                              p.best_cells > 0 ? p.best.data() : nullptr, p.best_cells))
            fail("magnify: " + err);
    }
    // a prompt's choice in one layer, the same in both worlds
    void choose(size_t layer, int64_t hi) {
        const int64_t rows = pick(1, FollowRule::kRows);
        const Picks p = pick_rows(rng_, hi - rows, rows, archived(), {});
        magnify(follows_, layer, p, hi);
        if (told_ != nullptr) magnify(*told_, layer, p, hi);
    }

    void write(int64_t lo, int64_t hi, bool rows) {
        if (!ok()) return;
        truth_.write(lo, hi);
        follows_.write(truth_, lo, hi, rows);
        if (told_ != nullptr) told_->write(truth_, lo, hi, false);
    }

    // both worlds as they are now: right in themselves, and the same blocks visible
    void look() {
        if (!ok()) return;
        std::vector<uint8_t> was;
        if (landed_)
            for (int64_t b = 0; b < kBlocks; ++b) was.push_back(shown(0, b));
        for (World* w : {&follows_, told_.get()}) {
            if (w == nullptr) continue;
            w->read();
            if (const std::string bad = w->wrong(truth_, pos_); !bad.empty()) fail(std::string(w == &follows_ ? "following" : "told") + ": " + bad);
        }
        if (landed_)
            for (int64_t b = 0; b < archived(); ++b) n_.back += shown(0, b) && !was[(size_t) b];
        landed_ = false;
        if (told_ == nullptr) return;
        CHECK(told_->tiers->archived() == archived());
        for (size_t l = 0; l < follows_.pools.size(); ++l) {
            int64_t differ = 0, first = -1;
            for (int64_t b = 0; b < kBlocks; ++b)
                if (shown(l, b) != (told_->pools[l].entries[b] >= 0) && differ++ == 0) first = b;
            if (differ > 0)
                fail("layer " + std::to_string(l) + ": " + std::to_string(differ) + " blocks visible in one world alone, the first " +
                     std::to_string(first) + (shown(l, first) ? " (following)" : " (told)") + ", archived below " +
                     std::to_string(archived()));
        }
    }

    // --- the script
    void fresh() {
        begin();
        if (pick(0, 1) != 0) fold(pick(1, 200));   // a short first question, read in windows
        read(pick(4, 6) * kChunk + (pick(0, 1) != 0 ? pick(0, 700) : 0));
    }
    void fold(int64_t n) {
        while (n > 0 && ok()) {
            const int64_t T = std::min(n, pick(1, kLongest));
            window(T, T, true, true);
            n -= T;
        }
    }
    void answer() {
        const int64_t T = pick(0, 1) != 0 ? pick(1, 8) : pick(9, kLongest);
        window(T, pick(0, 29) == 0 ? 0 : pick(1, T), true, false, pick(0, 11) == 0);
    }
    void stray() {   // another use of the tiers while a choice may be under way
        step("a call that drops the choice");
        const int64_t how = pick(0, 2);
        const size_t layer = (size_t) pick(0, kLayers - 1);
        const ScoreKeys never = [](const __half*, int64_t, int64_t, float*, int64_t, void*, std::string&) {
            return false;
        };
        if (how == 0) choose(layer, pos_);
        else if (how == 1) both([this](World& w, std::string& e) { return w.tiers->keep_conversation(w.layers(), pos_, drain(), e); });
        else both([&](World& w, std::string& e) { return w.tiers->zone_probe(w.pools[layer].id, 1, never, e); });
        forgotten();
        look();
    }
    void event() {
        const int64_t d = pick(0, 999);
        if (d < 8 || pos_ > kCells - 4 * kChunk) {
            fresh();
        } else if (d < 30) {
            read(pick(0, 2) != 0 ? pick(1, 3000) : pick(1, 2) * kChunk);
        } else if (d < 70) {
            fold(pick(1, 150));
        } else if (d < 95) {
            for (int64_t i = pick(1, 3); i > 0; --i) {
                const int64_t T = pick(1, 16);
                const bool reading = pick(0, 3) == 0;
                window(T, reading ? T : pick(1, T), false, reading);
            }
        } else if (d < 135) {
            pos_ -= std::min(pos_ - 1, pick(1, 60));
        } else if (d < 150) {
            pos_ -= std::min(pos_ - 1, pick(60, 3000));
        } else if (d < 165 && archived() > 0) {
            pos_ = pick(1, archived() * kPage);
        } else if (d < 190 && pos_ > kWindow) {
            stray();
        } else if (d < 200) {
            model_.refuse = (int) pick(Model::kSettle, kLayers - 1);
        } else if (d < 210) {   // an answer that archives as it goes
            for (const int64_t stop = pos_ + pick(1100, 1500); pos_ < stop && ok();) window(kLongest, pick(36, kLongest), true, false);
        } else {
            answer();
        }
    }

    const Setup setup_;   // (its flags are set before the tiers below read them)
    Truth truth_;
    Model model_;
    std::mt19937 rng_;
    World follows_;
    std::unique_ptr<World> told_;
    FollowRule rule_;
    bool busy_ = false, landed_ = false;
    int64_t pos_ = 0;                 // the end of what was accepted
    int64_t end_ = 0, disk_hi_ = 0;   // the tiers' own: the slots reach this position, the records below this block are valid
    int event_ = 0;
    Counts n_;
};

void pairs(int events) {
    struct Case {
        Setup setup;
        int share;   // of the events, in tenths: a slow worker takes its time at every choice
    };
    const Case cases[] = {{{8, 0, 15, 0, 0, 0}, 10}, {{8, 1, 15, 0, 3, 0}, 10}, {{4, 3, 15, 0, 2, 0}, 10},
                          {{8, 40, 0, 0, 3, 0}, 10}, {{8, 1, 0, 3, 1, 0}, 2},   {{16, 3, 15, 5, 2, 0}, 2}};
    uint32_t seed = 100;
    for (const Case& c : cases) {
        const auto t0 = std::chrono::steady_clock::now();
        Pair p(c.setup, ++seed, true);
        p.run(std::max(1, events * c.share / 10));
        const Counts& n = p.counts();
        std::printf("every %lld, lag %lld, %d readers, slow %d ms, held %d ms: %lld windows, %lld choices asked, %lld landed (%lld "
                    "after a read at once, %lld before archiving), %lld dropped, %lld refused, %lld blocks back a layer, %.1f s\n",
                    (long long) c.setup.every, (long long) c.setup.lag, c.setup.readers, c.setup.slow_ms, c.setup.hold_ms,
                    (long long) n.windows, (long long) n.asks, (long long) n.lands, (long long) n.at_once, (long long) n.in_ensure,
                    (long long) n.dropped, (long long) n.refused, (long long) n.back, ms_since(t0) / 1000.0);
        if (events >= 300) CHECK(n.asks > 0 && n.lands > 0 && n.back > 0);
        total.at_once += n.at_once;
        total.in_ensure += n.in_ensure;
        total.dropped += n.dropped;
        total.refused += n.refused;
        if (failures > 0) return;
    }
    where = "all pairs";
    if (events >= 300) CHECK(total.at_once > 0 && total.in_ensure > 0 && total.dropped > 0 && total.refused > 0);
}

std::vector<char> bytes_from(const std::string& path, uint64_t at) {
    std::ifstream f(path, std::ios::binary);
    f.seekg((std::streamoff) at);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// One layer's file is cut short: its lost blocks stay hidden and take no page, the others and the other layers' come back;
// once the records are there again so are the blocks.
void lost_records() {
    Pair p({8, 1, 3, 0, 0, 0}, 11, false);
    p.begin();
    p.read(7 * kChunk);
    p.window(1, 1, true, false);   // the slots ahead are there: nothing is archived during what follows
    const std::vector<int32_t> want = p.hidden(40);
    CHECK(want.size() == 40);
    if (!p.ok()) return;
    std::vector<uint8_t> was;
    for (int64_t b = 0; b < kBlocks; ++b) was.push_back(p.shown(1, b));
    const std::string path = live_layer_path(p.world().dir.string(), 1);
    const uint64_t cut = (uint64_t) want[20] * kRecord + kRecord / 2;
    const std::vector<char> tail = bytes_from(path, cut);
    std::error_code ec;
    CHECK(cut + tail.size() == (uint64_t) p.archived() * kRecord && std::filesystem::file_size(path, ec) == cut + tail.size());
    std::filesystem::resize_file(path, cut, ec);
    CHECK(!ec);
    p.model().named = want;
    p.follow_once();
    for (size_t i = 0; i < want.size(); ++i) {
        CHECK(p.shown(0, want[i]) && p.shown(2, want[i]));
        CHECK(p.shown(1, want[i]) == (i < 20));
    }
    int64_t gone = 0;
    for (int64_t b = 0; b < p.archived(); ++b) gone += was[(size_t) b] && !p.shown(1, b);
    CHECK(gone <= 20);
    {
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp((std::streamoff) cut);
        f.write(tail.data(), (std::streamsize) tail.size());
        CHECK(f.good());
    }
    p.follow_once();   // (asked at the boundary that landed the one before, with the file still short)
    p.follow_once();
    for (size_t l = 0; l < (size_t) kLayers; ++l)
        for (int32_t b : want) CHECK(p.shown(l, b));
}

// At most sixteen blocks a choice: the hottest first, equal heat the newer, the rest at the next choices.
void a_few_at_a_time() {
    Pair p({8, 1, 15, 0, 0, 16}, 12, false);
    p.begin();
    p.read(7 * kChunk);
    const std::vector<int32_t> want = p.hidden(40);
    CHECK(want.size() == 40);
    if (!p.ok()) return;
    p.model().named = want;
    for (const size_t still : {size_t{24}, size_t{8}, size_t{0}}) {
        p.follow_once();
        for (size_t l = 0; l < (size_t) kLayers; ++l)
            for (size_t i = 0; i < want.size(); ++i) CHECK(p.shown(l, want[i]) == (i >= still));
    }
}

// A layer, or all of the tiers, go while a choice is under way: soon, and what stays works on.
void ends() {
    enum { kLayer, kClose, kDestroy, kDestroyNoReaders, kWays };
    for (int way = 0; way < kWays; ++way) {
        Pair p({8, 40, way == kDestroyNoReaders ? 0 : 15, 300, 3, 0}, 20 + (uint32_t) way, false);
        p.begin();
        p.read(5 * kChunk);
        for (int i = 0; i < 4; ++i) p.window(8, 8, true, false);
        CHECK(p.busy());
        if (!p.ok()) return;
        const auto t0 = std::chrono::steady_clock::now();
        if (way == kLayer) p.remove(1);
        else if (way == kClose) p.world().tiers->close();
        else p.world().tiers.reset();
        const double ms = ms_since(t0);
        std::printf("the end %d with a choice under way: %.0f ms\n", way, ms);
        CHECK(ms < 2000);
        std::string err;
        const NextWindow w{p.position(), p.position() + 8, true, false, {}};
        if (way == kClose) {
            Tiers& t = *p.world().tiers;
            CHECK(!t.following() && t.answer_rows(p.world().pools[0].id).q == nullptr && t.before_window(p.world().layers(), w, err));
        }
        if (way != kLayer) continue;
        p.follow_once();   // the two layers left
        for (int i = 0; i < 12 && !p.busy(); ++i) p.window(8, 8, true, false);
        CHECK(p.busy());
        const int gone = p.world().pools[0].id;
        p.remove(0);
        p.remove(0);   // the last one: the threads end
        Tiers& t = *p.world().tiers;
        CHECK(t.answer_rows(gone).q == nullptr && t.before_window({}, w, err));
        for (int l = 0; l < kLayers; ++l) p.world().join(l);   // and begin again
        CHECK(t.answer_rows(p.world().pools[0].id).q != nullptr);
        p.begin();
        p.read(5 * kChunk);
        p.follow_once();
        if (!p.ok()) return;
    }
}

// No magnifier, no distance, or --exp kv_refocus: nothing follows.
void switched_off() {
    where = "switched off";
    for (int how = 0; how < 3; ++how) {
        flag("kv_refocus") = how == 2 ? 4 : 0;
        Tiers t;
        Config c;
        c.window_cells = kWindow;
        c.magnifier_cells = how == 0 ? 0 : kMagnifier;
        c.dir = folder("off").string();
        c.follow_every = how == 1 ? 0 : 8;
        t.configure(c);
        t.follow({kRowDim, kCap, kBestCells}, [](const FollowAsk&, std::string&) -> int64_t { return -1; });
        std::string err;
        CHECK(!t.following() && t.answer_rows(0).q == nullptr && t.before_window({}, NextWindow{100, 108, true, false, {}}, err));
    }
    no_flag("kv_refocus");
}

}  // namespace

int main(int argc, char** argv) {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("kv_tiers_follow_test: no GPU: skipped\n");
        return 77;
    }
    const int events = argc > 1 ? std::max(1, std::atoi(argv[1])) : 600;
    where = "the start";
    ck(cudaStreamCreateWithFlags(&io, cudaStreamNonBlocking), "a stream");
    flag("kv_follow_check") = 1;   // (read once, at the first landing)
    switched_off();
    pairs(events);
    if (failures == 0) lost_records();
    if (failures == 0) a_few_at_a_time();
    if (failures == 0) ends();
    cudaStreamDestroy(io);
    std::error_code ec;
    std::filesystem::remove_all(folder("").parent_path(), ec);
    std::printf(failures == 0 ? "kv_tiers_follow_test: ok\n" : "kv_tiers_follow_test: FAILED\n");
    return failures == 0 ? 0 : 1;
}
