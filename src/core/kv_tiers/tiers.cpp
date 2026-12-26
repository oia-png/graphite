// src/core/kv_tiers/tiers.cpp - see include/basalt/core/kv_tiers/tiers.hpp.
#include "basalt/core/kv_tiers/tiers.hpp"
#include "follow.hpp"
#include "part_search.hpp"
#include "basalt/core/kv_tiers/kvtc_tap.hpp"
#include "basalt/core/kv_tiers/part_pool.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/kv_votes.hpp"
#include "basalt/kernels/kvtc.hpp"
#include "basalt/kernels/kvtc_union.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <map>
#include <set>

namespace basalt::core::kv_tiers {
namespace {

constexpr int64_t kBatch = 4096;          // slots a staging pass of exact records
constexpr int64_t kMarginCells = 8192;    // ring slots past the window and the magnifier: the writes ahead
constexpr int64_t kAheadCells = 1024;     // a decode window's slots are assigned this far ahead
constexpr float kDecay = 0.5f;            // the share of the earlier probes' heat a probe keeps
constexpr float kHold = 0.0f;             // a held block's margin against a newcomer

constexpr int64_t kZoneCells = 16384;          // the most cells a conversation's memory zone takes
constexpr int64_t kUnionSlots = 2048;          // MEMORY: a layer's slots for the packed blocks a prompt chunk decodes
constexpr int64_t kUnionList = 65536;          // the packed blocks a chunk's rows choose, listed at most
constexpr int64_t kMinPartCells = 4096;        // a conversation shorter than this is not kept as a part
constexpr int64_t kPartsSearched = 1048576;    // the parts' blocks the zone searches at most, the newest
constexpr int64_t kPartsSearchedLeast = 262144;   // and however little RAM is free
constexpr int64_t kSearchRamShare = 4;         // between the two their keys take up to 1/N of the free RAM
constexpr uint64_t kPartsDiskBytes = 20ull << 30;   // the parts on disk at most (the ones longest without use go first)
constexpr int64_t kRowFirst = 16;              // of a probe row's picks its best, that no common vote pushes out of the zone
// the most blocks of the zone a probe replaces (the coldest, by the hottest newcomers): a few probes converge on the same
// zone without reading a whole zone from disk at each. Empty slots are filled whatever their number: the first question
// of a new conversation has no earlier probe to lean on.
constexpr int64_t kZoneSwapMax = 1024;
constexpr int64_t kFollowBlocks = 2048;        // the most blocks a layer's choice brings back while the model answers
constexpr uint64_t kFollowCoded = 8ull << 20;  // and its room for records where only the codec's are kept

int seek(std::FILE* f, int64_t at) {
#ifdef _WIN32
    return _fseeki64(f, at, SEEK_SET);
#else
    return fseeko(f, (off_t) at, SEEK_SET);
#endif
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct Layer {
    int id = -1;                       // its number in Tiers' calls
    int index = 0;                     // its place among the layers (the codec's layer order)
    basalt::kernels::KvPages pages;
    int64_t blocks = 0;
    BlockRing ring;                    // which blocks hold a VRAM slot
    TierTable table;                   // what the kernels read
    Magnifier heat;                    // the archived blocks' heat
    ProbeSchedule schedule;
    std::FILE* f = nullptr;            // exact records (no codec, or beside the codec's: State::exact_beside)
    std::string path;
    int64_t loaded = 0;
    __half* keys = nullptr;
    int key_dim = 0;
    const float* cos_tab = nullptr;
    const float* sin_tab = nullptr;
    int n_rot = 0;
    double rope_base = 0;
    std::vector<int32_t> zone_src;     // the searched part block each zone slot holds (-1: none that is known)
    std::vector<uint16_t> zone_half;   // the zone's block keys, RoPE removed [slot][key_dim]
    Magnifier part_heat;               // per searched part block
    uint32_t* d_votes = nullptr;       // --exp kv_refocus: the decode windows' picks since the last choice
};

// a key's RoPE at `pos` removed, in place (NEOX pairs over the first n_rot dimensions), with the rope table's angles in
// float64 in the same order, so a key turned back here and turned again through the table comes back as stored
void unrope_row(float* x, int64_t pos, int n_rot, double base) {
    const int half = n_rot / 2;
    for (int i = 0; i < half; ++i) {
        const double ang = -(double) pos * std::pow(base, -2.0 * (double) i / (double) n_rot);
        const double c = std::cos(ang), sn = std::sin(ang);
        const double x0 = x[i], x1 = x[i + half];
        x[i] = (float) (x0 * c - x1 * sn);
        x[i + half] = (float) (x0 * sn + x1 * c);
    }
}

}  // namespace

// The blocks [0, arch_hi) of every layer are in the archive: one boundary for all layers, since the codec codes a
// block's layers together.
struct Tiers::State {
    int64_t window = 0, magnifier = 0, ring = 0, page = 4;
    int64_t zone_cells = 0;   // the ring's room for a conversation's memory zone (0: no parts)
    std::string dir, codec_path;
    int64_t end = 0, arch_hi = 0, written = 0;
    int64_t disk_hi = 0;   // the records are valid below this block (>= arch_hi): a deep rewind brings blocks back from
                           // them without making them stale, and they are not coded a second time
    std::vector<std::unique_ptr<Layer>> layers;   // by id (null: removed)
    std::vector<Layer*> order;                    // the live layers, in registration order
    kvtc::Codec codec;
    bool coded = false, measured = false;
    // Config::exact: with a codec, each layer's exact records are kept beside the codec's, and a block that comes back
    // (the magnifier, a rewind) is read from them. The parts of earlier conversations and the pool stay coded.
    bool exact_beside = false;
    std::FILE* cf = nullptr;     // the codec's live records
    std::string cpath;
    std::vector<uint8_t> recs;   // host records, kvtc::Codec::kBatch of them
    uint8_t* d_buf = nullptr;
    uint8_t* h_buf = nullptr;
    int32_t* d_phys = nullptr;
    uint64_t buf_bytes = 0;
    cudaStream_t stream = nullptr;   // the copies: a stream of their own (a device-wide wait could meet a stream that
                                     // waits for the host)
    int32_t* h_table = nullptr;      // page-locked: the block table uploads
    int64_t h_cap = 0;
    // parts and the zone
    int key_dim = 0;
    bool parts_on = false;
    bool skip_part = false;                    // the conversation in the sequence is the start's warm-up, not a part
    int64_t zone = 0;                          // the current conversation's zone, blocks
    int64_t epoch = 0;                         // conversations begun
    PartStore store;                           // the parts folder: earlier conversations
    PartPool pool;                             // the searched blocks' keys (RoPE removed)
    std::unique_ptr<PartSearch> search;        // and their scoring on the card
    std::set<int64_t> bad_parts;               // parts whose records could not be read: left out of the zone
    std::vector<uint8_t> zrecs;                // records of the blocks a zone takes
    // the tokens in the sequence, one a position from the conversation's start (its prompt's before they are read; fewer
    // than there are cells: the rest are not known), and their chain as far as it was asked for
    std::vector<int32_t> tokens;
    std::vector<uint64_t> chain;
    std::vector<int32_t> next_tokens;          // the prompt that begins the next conversation
    // --memory: the coded blocks' second copy, in a pool of records on the card that decode attention reads
    int64_t memory_cells = 0;
    uint8_t* d_pool = nullptr;   // [packed.slots()][record]
    PackedRing packed;
    bool readers = true;          // every layer's decode attention reads packed blocks
    bool prompt_readers = true;   // and every layer's prompt path (prompt_union)
    int64_t union_slots = 0;      // the ring's last slots, reserved for prompt_union
    // prompt_union's device state (kernels/kvtc_union.hpp), one set for the layers in turn
    int32_t *d_votes = nullptr, *d_saved = nullptr, *d_ulist = nullptr, *d_ucount = nullptr, *d_uchosen = nullptr,
            *d_uvotes = nullptr;
    uint8_t* d_urecs = nullptr;
    std::vector<int32_t> h_ulist, h_uvotes;
    // what prompt_union did since the last prepare (logged there): layer chunks with packed blocks, blocks decoded,
    // the most a chunk, chunks over the slots, host time
    int64_t u_chunks = 0, u_groups = 0, u_most = 0, u_blocks = 0, u_max = 0, u_over = 0;
    double u_ms = 0;
    void log_union() {
        if (u_chunks == 0 && u_groups == 0) return;
        basalt::log::info("basalt", "K/V memory: the prompt path read %lld packed blocks in %lld layer chunks, %lld row "
                          "groups (at most %lld a chunk; the most a call chose %lld, %lld groups hid blocks past the "
                          "%lld slots and chose again), %.0f ms",
                          (long long) u_blocks, (long long) u_chunks, (long long) u_groups, (long long) u_most,
                          (long long) u_max, (long long) u_over, (long long) union_slots, u_ms);
        u_chunks = u_groups = u_most = u_blocks = u_max = u_over = 0;
        u_ms = 0;
    }
    bool shown = false;    // the tables show the packed blocks (decode) or hide them (prompts)
    // --exp kv_refocus=N: while the model answers, every N windows the blocks its rows chose become the magnifier's
    // next votes, and at most refocus_max blocks a layer come back exact (decode sees the packed blocks, so its own
    // selections name them). A new choice serves the rows after it only.
    int64_t refocus_every = 0, refocus_max = 256, windows = 0;
    uint32_t* h_votes = nullptr;
    // --exp kvtc_moments=1: the calibration's tap over the blocks the archive takes (kvtc_tap.hpp)
    kvtc::Tap tap;
    bool tapping = false;
    int64_t tap_saved = 0;   // positions in the moments file last written
    // the magnifier following the answer (follow.hpp): from a choice's ask to its landing nothing else changes the rings,
    // the tables, the heat, the archive's bounds or its files
    int64_t follow_every = 0;
    std::unique_ptr<Follow> follow;   // null: only prompts choose
    FollowRule rule;
    std::vector<Layer*> followed;     // the layers of the choice under way
    bool landing = false;
    ReadOf read_of = ReadOf::Text;    // what the read under way is
    double ask_ms = 0;
    int64_t unread = 0;               // blocks this conversation's choices could not read back

    ~State();
    void close_live();
    Layer* at(int id) { return id >= 0 && id < (int) layers.size() ? layers[(size_t) id].get() : nullptr; }
    std::vector<Layer*> of(const std::vector<int>& ids) {
        std::vector<Layer*> out;
        for (int id : ids)
            if (Layer* L = at(id)) out.push_back(L);
        return out;
    }
    bool staging(uint64_t rec, int64_t blocks, std::string& err);
    bool upload(Layer& L, std::string& err);
    basalt::kernels::KvtcPools pools_of(int array) const;
    bool write_exact(Layer& L, int64_t b0, int64_t b1, std::string& err);
    void drop_exact(const std::string& why);
    bool archive_to(int64_t b1, std::string& err);
    bool tap_blocks(int64_t b0, int64_t b1, std::string& err);
    void tap_write(bool always);
    PackedView pview() const { return {d_pool != nullptr ? &packed : nullptr, shown}; }
    void refresh_all(int64_t b) {
        for (Layer* L : order) L->table.refresh(b, L->ring, pview());
    }
    bool pack_copies(int64_t at, int64_t n, std::string& err);
    void drop_packed_from(int64_t b0);
    bool show_packed(bool on, const Drain& drain, std::string& err);
    bool read_blocks(Layer& L, const std::vector<int32_t>& blocks, const std::vector<int32_t>& slots, std::string& err);
    int64_t count_clean(const Layer& L) const { return L.ring.resident_in(std::max<int64_t>(1, zone), arch_hi); }
    std::vector<int32_t> clean_candidates(const Layer& L, const std::vector<uint8_t>* keep, int64_t k) const {
        return L.ring.coldest(std::max<int64_t>(1, zone), arch_hi, &L.heat.heat(), keep, k);
    }
    bool bring_back(Layer& L, std::vector<int32_t>& blocks, std::string& err);
    bool place(const std::vector<Layer*>& Ls, int64_t lo, int64_t b_lo, int64_t b_hi, int64_t b_keep, const Drain& drain,
               bool& synced, std::string& err);
    void tokens_from(int64_t pos, const int32_t* ids, int64_t n);
    const std::vector<uint64_t>& live_chain() {
        extend_chain(chain, tokens.data(), (int64_t) tokens.size(), page);
        return chain;
    }
    void search_parts(int64_t id = 0, std::vector<uint16_t> keys = {});
    std::string searched_line() const;
    bool empty_records(std::string& why);
    bool keep_part(int64_t first, int64_t end_b, const std::vector<uint64_t>& of, int64_t& id, std::string& why);
    bool keep_current(const std::vector<Layer*>& Ls, int64_t cells, const Drain& drain, std::string& err);
    bool magnify_blocks(Layer& L, const int32_t* blocks, int64_t n, std::string& err, int64_t max_new = INT64_MAX);
    uint64_t vote_bytes(const Layer& L) const { return (uint64_t) (L.blocks + basalt::kernels::kVoteSums) * 4; }
    bool clear_votes(std::string& err);
    bool refocus(const std::vector<Layer*>& Ls, const Drain& drain, std::string& err);
    bool nothing_asked(std::string& err) const;
    void drop_choice() {
        if (follow != nullptr) follow->drop();
    }
    void end_follow();
    bool ask(const std::vector<Layer*>& Ls, const NextWindow& w, int64_t rows, std::string& err);
    bool land(std::string& err);
    bool land_layer(Layer& L, Follow::Result& r, std::string& err);
    bool landed_right(std::string& err);
};

// what a choice under way reads may change only at its landing: a caller that forgot to land or drop it is told, instead
// of pages with other blocks' cells
bool Tiers::State::nothing_asked(std::string& err) const {
    if (follow == nullptr || landing || !follow->busy()) return true;
    err = "K/V archive: internal error: the slots move while the magnifier's choice is under way";
    return false;
}

void Tiers::State::end_follow() {
    // a card that did not finish its work ends the process: no call that waits for it, and no thread that does
    if (follow != nullptr && basalt::core::gpu_left_running()) (void) follow.release();
    follow.reset();
}

// the run's live files closed and removed (its records of the conversation in progress; parts stay)
void Tiers::State::close_live() {
    for (auto& L : layers)
        if (L && L->f) {
            std::fclose(L->f);
            L->f = nullptr;
        }
    if (cf) std::fclose(cf);
    cf = nullptr;
    if (!dir.empty()) remove_own_live_files(dir);
}

Tiers::State::~State() {
    end_follow();
    if (basalt::core::gpu_left_running()) (void) search.release();
    close_live();
    cudaFree(d_pool);
    for (auto& L : layers)
        if (L) cudaFree(L->d_votes);
    if (h_votes) cudaFreeHost(h_votes);
    for (int32_t* p : {d_votes, d_saved, d_ulist, d_ucount, d_uchosen, d_uvotes}) cudaFree(p);
    cudaFree(d_urecs);
}

// Every buffer is allocated while the layers are built: an allocation later (a device or page-locked one) may wait for
// the whole device, and a verify window's stream can be waiting for the host then.
bool Tiers::State::staging(uint64_t rec, int64_t blocks, std::string& err) {
    if (h_cap < blocks) {
        if (h_table) cudaFreeHost(h_table);
        h_table = nullptr;
        h_cap = 0;
        if (cudaHostAlloc((void**) &h_table, (size_t) blocks * 4, cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "K/V archive: no page-locked RAM for the block tables";
            return false;
        }
        h_cap = blocks;
    }
    if (stream == nullptr && cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        stream = nullptr;
        err = "K/V archive: no stream for its copies";
        return false;
    }
    const uint64_t need = rec * (uint64_t) kBatch;
    if ((coded && !exact_beside) || buf_bytes >= need) return true;
    if (d_buf) cudaFree(d_buf);
    if (h_buf) cudaFreeHost(h_buf);
    if (d_phys) cudaFree(d_phys);
    d_buf = nullptr;
    h_buf = nullptr;
    d_phys = nullptr;
    buf_bytes = 0;
    if (cudaMalloc((void**) &d_buf, (size_t) need) != cudaSuccess ||
        cudaHostAlloc((void**) &h_buf, (size_t) need, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc((void**) &d_phys, (size_t) kBatch * sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "K/V archive: no room for the staging buffers";
        return false;
    }
    buf_bytes = need;
    return true;
}

// the block table's changed entries, from the ring's view, to the card
bool Tiers::State::upload(Layer& L, std::string& err) {
    L.table.sync(L.ring, pview());
    if (!L.table.changed()) return true;
    if (!nothing_asked(err)) return false;
    const int64_t lo = L.table.changed_lo(), n = L.table.changed_hi() - lo + 1;
    if (stream == nullptr || h_cap < n) {
        err = "K/V archive: its buffers are missing";
        return false;
    }
    std::copy(L.table.host() + lo, L.table.host() + lo + n, h_table);
    if (cudaMemcpyAsync(L.table.device() + lo, h_table, (size_t) n * 4, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        err = std::string("K/V archive: the block table could not be written: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    L.table.mark_uploaded();
    return true;
}

basalt::kernels::KvtcPools Tiers::State::pools_of(int array) const {
    basalt::kernels::KvtcPools p;
    for (const Layer* L : order) {
        p.base[p.layers] = L->pages.base[array];
        p.mul[p.layers] = L->pages.mul;
        ++p.layers;
    }
    return p;
}

// exact records: one layer's resident blocks [b0, b1) to its file
bool Tiers::State::write_exact(Layer& L, int64_t b0, int64_t b1, std::string& err) {
    std::vector<int32_t> slots;
    for (int64_t at = b0; at < b1; at += kBatch) {
        const int64_t n = std::min(kBatch, b1 - at);
        slots.resize((size_t) n);
        for (int64_t i = 0; i < n; ++i) slots[(size_t) i] = L.ring.page_of(at + i);
        const size_t bytes = (size_t) n * (size_t) L.pages.rec;
        if (cudaMemcpyAsync(d_phys, slots.data(), (size_t) n * 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) break;
        basalt::kernels::kv_pages_gather(L.pages, d_phys, n, d_buf, stream);
        if (cudaMemcpyAsync(h_buf, d_buf, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess)
            break;
        if (seek(L.f, at * (int64_t) L.pages.rec) != 0 || std::fwrite(h_buf, 1, bytes, L.f) != bytes) {
            err = "K/V archive: writing " + L.path + " failed";
            return false;
        }
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = std::string("K/V archive: copying slots to the host failed: ") + cudaGetErrorString(e);
        return false;
    }
    if (std::fflush(L.f) != 0) {   // (the records are also read through a descriptor of their own: follow.cpp)
        err = "K/V archive: writing " + L.path + " failed";
        return false;
    }
    return true;
}

// the exact records beside a codec's are given up (the disk is full, say): from here on blocks come back from the
// codec's records, which hold every archived block
void Tiers::State::drop_exact(const std::string& why) {
    basalt::log::warn("basalt", "%s: the exact copies are given up, archived blocks come back from the KVTC records",
                      why.c_str());
    exact_beside = false;
    if (follow != nullptr) follow->forget_files();
    for (Layer* L : order) {
        if (L->f) std::fclose(L->f);
        L->f = nullptr;
        std::error_code ec;
        std::filesystem::remove(L->path, ec);
    }
}

// the calibration's tap over resident blocks [b0, b1): the attention sinks (block 0) and the zone are left out
bool Tiers::State::tap_blocks(int64_t b0, int64_t b1, std::string& err) {
    b0 = std::max<int64_t>(b0, std::max<int64_t>(1, zone));
    if (!tapping || b1 <= b0 || order.empty()) return true;
    const int64_t nl = (int64_t) order.size();
    const basalt::kernels::KvtcPools kp = pools_of(0), vp = pools_of(1);
    std::vector<int32_t> blocks, slots;
    for (int64_t at = b0; at < b1; at += kvtc::Tap::kBatch) {
        const int64_t n = std::min(kvtc::Tap::kBatch, b1 - at);
        blocks.resize((size_t) n);
        slots.resize((size_t) (n * nl));
        for (int64_t i = 0; i < n; ++i) {
            blocks[(size_t) i] = (int32_t) (at + i);
            for (int64_t l = 0; l < nl; ++l) slots[(size_t) (i * nl + l)] = order[(size_t) l]->ring.page_of(at + i);
        }
        if (!tap.add(kp, vp, blocks.data(), slots.data(), n, order[0]->cos_tab, order[0]->sin_tab, stream, err))
            return false;
    }
    tap_write(false);
    return true;
}

// the tap's moments to the archive folder, every 64K positions (always: now)
void Tiers::State::tap_write(bool always) {
    if (!tapping || tap.positions() < 2 || (!always && tap.positions() - tap_saved < 65536)) return;
    const std::string path = (std::filesystem::path(dir) / "kvtc-moments.bin").string();
    std::string err;
    if (!tap.write(path, stream, err)) {
        basalt::log::warn("basalt", "K/V archive: %s", err.c_str());
        return;
    }
    tap_saved = tap.positions();
    basalt::log::info("basalt", "K/V archive: KVTC moments of %lld positions (%lld held out) written to %s",
                      (long long) tap.positions(), (long long) tap.held_rows(), path.c_str());
}

// the batch just coded, blocks [at, at + n), into the packed pool as well: the same record bytes, copied on the card in
// runs of consecutive slots; a block whose copy leaves the card for the newest is hidden again
bool Tiers::State::pack_copies(int64_t at, int64_t n, std::string& err) {
    const int64_t rec = codec.record_bytes();
    const uint8_t* src = codec.device_records();
    std::vector<int32_t> slots((size_t) n), evicted;
    for (int64_t i = 0; i < n; ++i) {
        int32_t ev = -1;
        slots[(size_t) i] = packed.put(at + i, ev);
        if (ev >= 0) evicted.push_back(ev);
    }
    for (int64_t i = 0; i < n;) {
        int64_t j = i + 1;
        while (j < n && slots[(size_t) j] == slots[(size_t) (j - 1)] + 1) ++j;
        if (slots[(size_t) i] >= 0 &&
            cudaMemcpyAsync(d_pool + (int64_t) slots[(size_t) i] * rec, src + i * rec, (size_t) ((j - i) * rec),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            err = std::string("K/V memory: copying records to the pool failed: ") +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }
        i = j;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = std::string("K/V memory: copying records to the pool failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int64_t i = 0; i < n; ++i) refresh_all(at + i);   // still resident now: their entries stay exact
    for (int32_t b : evicted) refresh_all(b);
    return true;
}

// the pool's copies of blocks from b0 on are stale (a rewind): they leave it
void Tiers::State::drop_packed_from(int64_t b0) {
    if (d_pool == nullptr) return;
    std::vector<int32_t> dropped;
    packed.drop_from(b0, dropped);
    for (int32_t b : dropped) refresh_all(b);
}

// The packed blocks shown in the tables (decode reads them) or hidden (the prompt path does not); the changed entries
// go to the card after the queued work that reads them.
bool Tiers::State::show_packed(bool on, const Drain& drain, std::string& err) {
    on = on && d_pool != nullptr && readers;
    if (on == shown) return true;
    if (!nothing_asked(err) || !drain(err)) return false;
    shown = on;
    for (Layer* L : order) {
        for (int64_t s = 0; s < packed.slots(); ++s)
            if (const int32_t b = packed.block_on(s); b >= 0) L->table.refresh(b, L->ring, pview());
        if (!upload(*L, err)) return false;
    }
    return true;
}

// blocks [arch_hi, b1) of every layer to the archive (they stay resident, now clean copies); arch_hi moves to b1.
// Blocks whose records are valid already (below disk_hi, after a deep rewind) are not coded again: a lossy codec would
// code its own output a second time.
bool Tiers::State::archive_to(int64_t b1, std::string& err) {
    const int64_t b0 = arch_hi;
    if (b1 <= b0) return true;
    if (!nothing_asked(err)) return false;
    const int64_t c0 = std::max(b0, std::min(disk_hi, b1));   // [b0, c0) are in the archive
    for (Layer* L : order)
        for (int64_t b = b0; b < b1; ++b)
            if (!L->ring.resident(b)) {
                err = "K/V archive: a window block is not resident (layer " + std::to_string(L->index) + ", block " +
                      std::to_string(b) + ")";
                return false;
            }
    if (c0 < b1 && !tap_blocks(c0, b1, err)) return false;
    if (c0 < b1 && exact_beside)
        for (Layer* L : order)
            if (std::string why; !write_exact(*L, c0, b1, why)) {
                drop_exact(why);
                break;
            }
    if (c0 >= b1) {
        // all of them in the archive already
    } else if (!coded) {
        for (Layer* L : order)
            if (!write_exact(*L, c0, b1, err)) return false;
    } else {
        const int64_t rec = codec.record_bytes(), nl = (int64_t) order.size();
        const basalt::kernels::KvtcPools kp = pools_of(0), vp = pools_of(1);
        std::vector<int32_t> blocks, slots;
        for (int64_t at = c0; at < b1; at += kvtc::Codec::kBatch) {
            const int64_t n = std::min(kvtc::Codec::kBatch, b1 - at);
            blocks.resize((size_t) n);
            slots.resize((size_t) (n * nl));
            for (int64_t i = 0; i < n; ++i) {
                blocks[(size_t) i] = (int32_t) (at + i);
                for (int64_t l = 0; l < nl; ++l) slots[(size_t) (i * nl + l)] = order[(size_t) l]->ring.page_of(at + i);
            }
            if (!codec.compress(kp, vp, blocks.data(), slots.data(), n, order[0]->cos_tab, order[0]->sin_tab,
                                recs.data(), stream, err))
                return false;
            if (d_pool != nullptr && !pack_copies(at, n, err)) return false;
            const size_t bytes = (size_t) (n * rec);
            if (seek(cf, (at - zone) * rec) != 0 || std::fwrite(recs.data(), 1, bytes, cf) != bytes) {
                err = "K/V archive: writing " + cpath + " failed";
                return false;
            }
        }
        if (std::fflush(cf) != 0) {
            err = "K/V archive: writing " + cpath + " failed";
            return false;
        }
    }
    written += b1 - c0;
    disk_hi = std::max(disk_hi, b1);
    arch_hi = b1;
    return true;
}

// archived blocks (ascending) of one layer into the given slots
bool Tiers::State::read_blocks(Layer& L, const std::vector<int32_t>& blocks, const std::vector<int32_t>& slots,
                               std::string& err) {
    if (blocks.empty()) return true;
    const bool from_code = L.f == nullptr;   // the codec's records; else the layer's exact ones
    const uint64_t rec = from_code ? (uint64_t) codec.record_bytes() : L.pages.rec;
    const size_t batch = from_code ? (size_t) kvtc::Codec::kBatch : (size_t) kBatch;
    std::FILE* f = from_code ? cf : L.f;
    uint8_t* buf = from_code ? recs.data() : h_buf;
    for (size_t at = 0; at < blocks.size(); at += batch) {
        const size_t n = std::min(batch, blocks.size() - at);
        for (size_t i = 0; i < n;) {   // consecutive blocks in one read
            size_t j = i + 1;
            while (j < n && blocks[at + j] == blocks[at + j - 1] + 1) ++j;
            const size_t bytes = (j - i) * (size_t) rec;
            const int64_t first = from_code ? zone : 0;   // the codec's sit from the conversation's first own block
            if (seek(f, ((int64_t) blocks[at + i] - first) * (int64_t) rec) != 0 ||
                std::fread(buf + i * rec, 1, bytes, f) != bytes) {
                err = "K/V archive: reading block " + std::to_string(blocks[at + i]) + " failed";
                return false;
            }
            i = j;
        }
        if (from_code) {
            if (!codec.decompress(pools_of(0), pools_of(1), L.index, blocks.data() + at, slots.data() + at,
                                  (int64_t) n, L.cos_tab, L.sin_tab, buf, stream, err))
                return false;
        } else {
            if (cudaMemcpyAsync(d_buf, h_buf, n * (size_t) rec, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(d_phys, slots.data() + at, n * 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                err = std::string("K/V archive: copying records to the card failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            basalt::kernels::kv_pages_scatter(L.pages, d_phys, (int64_t) n, d_buf, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                err = std::string("K/V archive: writing slots failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        L.loaded += (int64_t) n;
    }
    return true;
}

// archived blocks of one layer back into VRAM slots, as many as the ring has free slots for (the first ones of
// `blocks`, which must be ascending); false when the read fails, the slots then go back to the free list
bool Tiers::State::bring_back(Layer& L, std::vector<int32_t>& blocks, std::string& err) {
    if ((int64_t) blocks.size() > L.ring.free_pages()) blocks.resize((size_t) L.ring.free_pages());
    const std::vector<int32_t> slots = L.ring.pop_free(blocks.size());
    if (!read_blocks(L, blocks, slots, err)) {
        L.ring.put_back(slots);
        return false;
    }
    for (size_t i = 0; i < blocks.size(); ++i) L.ring.assign(blocks[i], slots[i]);
    return true;
}

// slots for blocks [b_lo, b_hi) in every layer: the window's blocks older than lo - window go to the archive first,
// then the coldest archived blocks give their slots up; a chunk larger than the margin archives more of the window.
// Nothing from block b_keep on is archived: no layer has written it yet (a group of chunks prepared before its layers)
bool Tiers::State::place(const std::vector<Layer*>& Ls, int64_t lo, int64_t b_lo, int64_t b_hi, int64_t b_keep,
                         const Drain& drain, bool& synced, std::string& err) {
    bool short_any = false;
    for (Layer* L : Ls) short_any |= L->ring.free_pages() < L->ring.missing(b_lo, b_hi);
    if (short_any) {
        if (!synced) {
            if (!drain(err)) return false;
            synced = true;
        }
        const int64_t lo_b = std::min(lo / page, b_keep);
        const int64_t boundary = std::min(lo_b, std::max<int64_t>(0, lo - window) / page);
        if (!archive_to(boundary, err)) return false;
        int64_t extra = 0;
        for (Layer* L : Ls) {
            const int64_t avail = L->ring.free_pages() + count_clean(*L);
            extra = std::max(extra, L->ring.missing(b_lo, b_hi) - avail);
        }
        if (extra > 0 && !archive_to(std::min(lo_b, arch_hi + extra), err)) return false;
    }
    for (Layer* L : Ls) {
        const int64_t need = L->ring.missing(b_lo, b_hi);
        if (need == 0) continue;
        if (!nothing_asked(err)) return false;
        if (L->ring.free_pages() < need) {
            const std::vector<int32_t> cand = clean_candidates(*L, nullptr, need - L->ring.free_pages());
            for (int32_t b : cand) L->ring.give_up(b);
        }
        if (L->ring.free_pages() < need) {
            // slots of blocks past this write: nothing of this sequence is there yet (a longer one's left, or the
            // look-ahead's), written again when the sequence gets there
            for (int64_t b = b_hi; b < L->blocks && L->ring.free_pages() < need; ++b) L->ring.give_up(b);
        }
        if (L->ring.free_pages() < need) {
            err = "K/V archive: the ring of " + std::to_string(ring) + " slots cannot hold " + std::to_string(need) +
                  " more blocks" + (b_keep < b_lo ? " (a group of prompt chunks that no layer has written yet)" : "");
            return false;
        }
        for (int64_t b = b_lo; b < b_hi; ++b)
            if (!L->ring.resident(b)) L->ring.take(b);
    }
    return true;
}

// `n` tokens at `pos` and nothing after them; the same tokens as those known already change nothing
void Tiers::State::tokens_from(int64_t pos, const int32_t* ids, int64_t n) {
    const int64_t have = (int64_t) tokens.size();
    if (pos > have || (pos + n <= have && std::equal(ids, ids + n, tokens.begin() + pos))) return;
    tokens.resize((size_t) pos);
    tokens.insert(tokens.end(), ids, ids + n);
    chain.resize(std::min(chain.size(), (size_t) (pos / page)));
}

// the searched set: the newest blocks of the parts, as many as the RAM allows; `keys` are part `id`'s, just kept
void Tiers::State::search_parts(int64_t id, std::vector<uint16_t> keys) {
    pool.init((int64_t) order.size(), key_dim);
    const uint64_t taken = (uint64_t) pool.blocks() * pool.block_bytes(), free = basalt::platform::available_memory(),
                   reserve = basalt::platform::ram_reserve();
    const uint64_t room = (std::max(free, reserve) - reserve + taken) / (uint64_t) kSearchRamShare;
    const int64_t most = std::clamp((int64_t) (room / pool.block_bytes()), kPartsSearchedLeast, kPartsSearched);
    pool.refresh(store, most, id, std::move(keys));
    for (Layer* L : order) {   // the blocks have new numbers
        L->part_heat.init(pool.blocks(), kDecay, kHold);
        std::fill(L->zone_src.begin(), L->zone_src.end(), -1);
    }
    bad_parts.clear();
}

std::string Tiers::State::searched_line() const {
    int64_t all = 0;
    for (const PartInfo& p : store.parts()) all += p.end - p.first;
    char s[200];
    std::snprintf(s, sizeof s, "%lld blocks searched (%.0f MiB of RAM)", (long long) pool.blocks(),
                  (double) ((uint64_t) pool.blocks() * pool.block_bytes()) / 1048576.0);
    std::string line = s;
    if (const int64_t left = all - pool.blocks() - pool.unread(); left > 0) {
        std::snprintf(s, sizeof s, ", the %lld oldest blocks not searched: %s", (long long) left,
                      pool.blocks() >= kPartsSearched ? "the most a search takes" : "the RAM free leaves no room");
        line += s;
    }
    if (pool.unread() > 0) {
        std::snprintf(s, sizeof s, ", %lld blocks left out: their keys cannot be read", (long long) pool.unread());
        line += s;
    }
    return line;
}

// the codec's live records file, open and empty: nothing of a conversation that ended stays in the next one's
bool Tiers::State::empty_records(std::string& why) {
    if (follow != nullptr) follow->forget_files();
    if (cf) std::fclose(cf);
    cf = std::fopen(cpath.c_str(), "w+b");
    if (cf == nullptr) why = "K/V archive: cannot create " + cpath;
    return cf != nullptr;
}

// The blocks [first, end_b) of the conversation that ends, as a part: its window coded to the live records, its block
// keys with RoPE removed, both handed to the parts folder (meta last). False with `why` when any step fails; the live
// records file is open again either way.
bool Tiers::State::keep_part(int64_t first, int64_t end_b, const std::vector<uint64_t>& of, int64_t& id, std::string& why) {
    if (!archive_to(zone + end_b, why)) return false;
    const int64_t n = end_b - first;
    std::vector<uint16_t> keys((size_t) (n * key_dim) * order.size());   // layer-major, as the parts folder keeps them
    std::vector<uint16_t> bits((size_t) (n * key_dim));                  // the card's FP16 keys
    std::vector<float> rows((size_t) (n * key_dim));
    bool ok = true;
    for (size_t l = 0; l < order.size() && ok; ++l) {
        Layer* L = order[l];
        ok = cudaMemcpyAsync(bits.data(), L->keys + (zone + first) * key_dim, bits.size() * 2, cudaMemcpyDeviceToHost,
                             stream) == cudaSuccess &&
             cudaStreamSynchronize(stream) == cudaSuccess;
        for (size_t j = 0; ok && j < bits.size(); ++j) rows[j] = basalt::kernels::f32_from_f16(bits[j]);
        for (int64_t i = 0; i < n && ok; ++i) {
            float* r = rows.data() + i * key_dim;
            unrope_row(r, (zone + first + i) * page, L->n_rot, L->rope_base);
            for (int d = 0; d < key_dim; ++d)
                keys[l * rows.size() + (size_t) (i * key_dim + d)] = basalt::kernels::f16_from_f32(r[d]);
        }
    }
    if (!ok) {
        why = "reading the block keys from the card failed";
        return false;
    }
    if (follow != nullptr) follow->forget_files();
    std::fclose(cf);
    cf = nullptr;
    ok = store.keep(first, end_b, of, keys, id, why);
    if (!empty_records(why)) return false;   // in both cases: the records were moved or dropped
    if (ok) search_parts(id, std::move(keys));
    return ok;
}

// The conversation in the sequence, [zone, cells), becomes a part when it is long enough and not kept already: whole, or
// what follows the beginning it has from a part that stays (PartStore::plan). Keeping it is best effort: a failure is a
// warning. False only when the card's work could not be waited for.
bool Tiers::State::keep_current(const std::vector<Layer*>& Ls, int64_t cells, const Drain& drain, std::string& err) {
    const int64_t end_b = std::min(cells / page, Ls[0]->blocks) - zone;
    const bool keep = !skip_part;
    skip_part = true;   // kept, or not worth keeping: not again
    if (!keep || !coded || !parts_on || end_b * page < kMinPartCells) return true;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint64_t> of = live_chain();
    of.resize(std::min(of.size(), (size_t) end_b));
    const int64_t first = store.plan(of, end_b);
    if (first > 0) store.touch(of);
    if (first == end_b) {
        search_parts();   // (in the order of use now)
        basalt::log::info("basalt", "K/V archive: the conversation of %lld positions is in the parts already (a new ending "
                          "under %lld is not kept); %zu parts, %s", (long long) (end_b * page), (long long) kMinPartCells,
                          store.parts().size(), searched_line().c_str());
        return true;
    }
    if (!drain(err)) return false;
    std::string why;
    int64_t id = 0;
    if (keep_part(first, end_b, of, id, why)) {
        const std::string rest = first > 0 ? ", but for the first " + std::to_string(first * page) + " an earlier one holds" : "";
        basalt::log::info("basalt", "K/V archive: the conversation of %lld positions became part %lld%s (%.0f ms); "
                          "%zu parts, %s", (long long) (end_b * page), (long long) id, rest.c_str(), ms_since(t0),
                          store.parts().size(), searched_line().c_str());
    } else {
        basalt::log::warn("basalt", "K/V archive: the conversation was not kept as a part: %s", why.c_str());
    }
    return true;
}

// the choice for one layer (archived blocks, most wanted first): those not resident come back in place of the least
// wanted resident archived blocks, and the block table follows
bool Tiers::State::magnify_blocks(Layer& L, const int32_t* blocks, int64_t n, std::string& err, int64_t max_new) {
    if (n <= 0) return true;
    std::vector<uint8_t> want((size_t) L.blocks, 0);
    std::vector<int32_t> miss;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = blocks[i];
        if (b < 0 || b >= arch_hi) continue;
        want[(size_t) b] = 1;
        if (!L.ring.resident(b) && (int64_t) miss.size() < max_new) miss.push_back(b);
    }
    if (!miss.empty() && L.ring.free_pages() < (int64_t) miss.size()) {
        const std::vector<int32_t> cand = clean_candidates(L, &want, (int64_t) miss.size() - L.ring.free_pages());
        for (int32_t b : cand) L.ring.give_up(b);
    }
    // the most wanted first, if the ring has less room than the choice
    if (L.ring.free_pages() < (int64_t) miss.size()) miss.resize((size_t) L.ring.free_pages());
    std::sort(miss.begin(), miss.end());
    if (!bring_back(L, miss, err)) return false;
    return upload(L, err);
}

// the counters of every layer to zero: a new answer starts without the last one's picks
bool Tiers::State::clear_votes(std::string& err) {
    windows = 0;
    for (Layer* L : order)
        if (L->d_votes != nullptr && cudaMemsetAsync(L->d_votes, 0, (size_t) vote_bytes(*L), stream) != cudaSuccess) break;
    if (cudaStreamSynchronize(stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        err = "magnifier: the picks' counters could not be cleared";
        return false;
    }
    return true;
}

// The magnifier's choice while the model answers: the picks its windows counted since the last one, as a probe's votes.
bool Tiers::State::refocus(const std::vector<Layer*>& Ls, const Drain& drain, std::string& err) {
    if (arch_hi <= zone) return clear_votes(err);
    const auto t0 = std::chrono::steady_clock::now();
    if (!drain(err)) return false;
    const double drain_ms = ms_since(t0);
    double choose_ms = 0, back_ms = 0;
    int64_t rows = 0, picks = 0, faint = 0, fresh = 0;
    for (Layer* L : Ls) {
        if (L->d_votes == nullptr) continue;
        const auto t1 = std::chrono::steady_clock::now();
        if (cudaMemcpyAsync(h_votes, L->d_votes, (size_t) vote_bytes(*L), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            err = std::string("magnifier: the picks could not be read: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        const uint32_t* sum = h_votes + L->blocks;
        rows += sum[basalt::kernels::kVoteRows];
        picks += sum[basalt::kernels::kVotePicks];
        faint += sum[basalt::kernels::kVotePacked];
        if (sum[basalt::kernels::kVoteRows] == 0) continue;
        const int64_t A = std::min(arch_hi, L->blocks);
        std::vector<int32_t> votes((size_t) L->blocks, 0);
        for (int64_t b = zone; b < A; ++b) votes[(size_t) b] = (int32_t) h_votes[b];
        L->heat.add(votes, sum[basalt::kernels::kVoteRows]);
        const std::vector<int32_t> want = L->heat.hottest(zone, A, std::min<int64_t>(A - zone, magnifier));
        choose_ms += ms_since(t1);
        const auto t2 = std::chrono::steady_clock::now();
        const int64_t had = L->loaded;
        if (!magnify_blocks(*L, want.data(), (int64_t) want.size(), err, refocus_max)) return false;
        fresh += L->loaded - had;
        back_ms += ms_since(t2);
    }
    basalt::log::info("basalt", "magnifier: chosen again after %lld windows: %lld rows a layer, %.1f%% of their picks read "
                      "from the packed blocks, %lld blocks a layer back (wait %.1f ms, choice %.1f ms, bring back %.1f ms)",
                      (long long) windows, (long long) (rows / (int64_t) Ls.size()),
                      picks > 0 ? 100.0 * (double) faint / (double) picks : 0.0, (long long) (fresh / (int64_t) Ls.size()),
                      drain_ms, choose_ms, back_ms);
    return clear_votes(err);
}

// The next choice, asked of the rows before the window about to run.
bool Tiers::State::ask(const std::vector<Layer*>& Ls, const NextWindow& w, int64_t rows, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Follow::Source> src;
    followed.clear();
    for (Layer* L : Ls) {
        if (follow->rows(L->id).q == nullptr) continue;
        const bool from_code = L->f == nullptr;   // as read_blocks()
        Follow::Source s;
        s.id = L->id;
        s.ring = &L->ring;
        s.heat = &L->heat;
        s.keys = L->keys;
        s.key_dim = L->key_dim;
        s.path = from_code ? cpath : L->path;
        s.rec = from_code ? (uint64_t) codec.record_bytes() : L->pages.rec;
        s.first_block = from_code ? zone : 0;
        src.push_back(std::move(s));
        followed.push_back(L);
    }
    const bool ok = follow->ask(src, w.lo, rows, zone, arch_hi, magnifier, w.settle, err);
    ask_ms = ms_since(t0);
    return ok;
}

// One layer's part of a landing: pages go from the blocks nobody wants to the chosen ones, whose records and table entries
// are queued on the tiers' stream (the codec's records are decoded at once).
bool Tiers::State::land_layer(Layer& L, Follow::Result& r, std::string& err) {
    if (!upload(L, err)) return false;   // (what changed before this landing: the entries below are all that is new)
    L.heat.take_planned();
    const std::vector<int32_t>&in = r.choice.in, &out = r.choice.out;
    int64_t n = 0;
    const auto changed = [&](int32_t b) {
        L.table.refresh(b, L.ring, pview());
        r.pairs[2 * n] = b;
        r.pairs[2 * n + 1] = L.table.entry(b);
        ++n;
    };
    size_t given = 0;
    for (size_t i = 0; i < in.size(); ++i) {
        r.slots[i] = -1;
        if (r.lost[i]) continue;   // it stays hidden
        if (L.ring.free_pages() > 0) {
            r.slots[i] = L.ring.take(in[i]);
        } else {
            const int32_t from = out[given++];
            r.slots[i] = L.ring.hand_over(from, in[i]);
            changed(from);
        }
        changed(in[i]);
    }
    if (n == 0) return true;
    if (L.f == nullptr) {
        std::vector<int32_t> blocks, slots;
        const size_t rec = (size_t) r.rec, batch = (size_t) kvtc::Codec::kBatch;
        for (size_t i = 0, m = 0; i < in.size(); ++i) {   // the readable ones moved down in turn
            if (r.slots[i] < 0) continue;
            if (m != i) std::copy_n(r.records + i * rec, rec, r.records + m * rec);
            blocks.push_back(in[i]);
            slots.push_back(r.slots[i]);
            ++m;
        }
        for (size_t at = 0; at < blocks.size(); at += batch)
            if (!codec.decompress(pools_of(0), pools_of(1), L.index, blocks.data() + at, slots.data() + at,
                                  (int64_t) std::min(batch, blocks.size() - at), L.cos_tab, L.sin_tab, r.records + at * rec,
                                  stream, err))
                return false;
    } else {
        if (cudaMemcpyAsync(d_buf, r.records, in.size() * (size_t) r.rec, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(d_phys, r.slots, in.size() * 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            err = std::string("magnifier: copying records to the card failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        basalt::kernels::kv_pages_scatter(L.pages, d_phys, (int64_t) in.size(), d_buf, stream);
    }
    if (cudaMemcpyAsync(follow->device_pairs(), r.pairs, (size_t) n * 8, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = std::string("magnifier: the block table could not be written: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    basalt::kernels::kv_table_set(L.table.device(), follow->device_pairs(), n, stream);
    return true;
}

// The choice under way lands, between two windows: one wait for all layers.
bool Tiers::State::land(std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    double late = 0;
    if (!follow->wait(late, err)) return false;
    landing = true;
    struct Over {
        bool& landing;
        ~Over() { landing = false; }
    } over{landing};
    bool ok = true;
    if (!follow->busy()) return true;   // the choice failed on the host: nothing in use changed
    for (size_t i = 0; ok && i < followed.size(); ++i) ok = land_layer(*followed[i], follow->result(i), err);
    cudaError_t e = cudaStreamSynchronize(stream);
    if (const cudaError_t launch = cudaGetLastError(); e == cudaSuccess) e = launch;   // a launch that never reached the stream
    if (ok && e == cudaSuccess) {
        for (Layer* L : followed) {
            L->ring.mark_clean();
            L->table.mark_uploaded();
        }
        static const bool check = basalt::core::exp_flag("kv_follow_check", 0) != 0;
        ok = !check || landed_right(err);
    }
    if (!ok || e != cudaSuccess) {
        if (err.empty()) err = std::string("magnifier: the chosen blocks could not land: ") + cudaGetErrorString(e);
        for (size_t i = 0; i < followed.size(); ++i)   // nothing sure in their pages; the next upload hides them
            for (int32_t b : follow->result(i).choice.in) followed[i]->ring.give_up(b);
        follow->done();
        return false;
    }
    int64_t back = 0, most = 0, left = 0, lost = 0;
    uint64_t bytes = 0;
    for (size_t i = 0; i < followed.size(); ++i) {
        const Follow::Result& r = follow->result(i);
        const int64_t n = (int64_t) r.choice.in.size(), bad = std::count(r.lost.begin(), r.lost.end(), uint8_t{1});
        back += n - bad;
        most = std::max(most, n - bad);
        left += r.choice.left;
        lost += bad;
        bytes += (uint64_t) (n - bad) * r.rec;
        followed[i]->loaded += n - bad;
    }
    if (lost > 0 && unread == 0)
        basalt::log::warn("basalt", "magnifier: %lld archived blocks cannot be read back: they stay hidden", (long long) lost);
    unread += lost;
    const Follow::Spent& t = follow->spent();
    const double landed_ms = ms_since(t0);
    basalt::log::info("basalt", "magnifier: followed the answer to %lld (%lld rows a layer) in %.1f ms: late %.1f ms, asked in "
                      "%.1f ms, the scores after %.1f, ready after %.1f, choosing %.1f; %lld blocks back (%.1f MB, %lld a layer "
                      "at most), %lld left out", (long long) follow->asked_at(), (long long) follow->asked_rows(),
                      ask_ms + landed_ms, late, ask_ms, t.scored, t.ready, t.choosing, (long long) back, (double) bytes / 1e6,
                      (long long) most, (long long) left);
    follow->done();
    return true;
}

// --exp kv_follow_check=1: after a landing the card's tables are the host's, and the pages of the blocks that came back hold
// their records.
bool Tiers::State::landed_right(std::string& err) {
    std::vector<int32_t> table;
    for (size_t i = 0; i < followed.size(); ++i) {
        const Layer& L = *followed[i];
        const Follow::Result& r = follow->result(i);
        table.resize((size_t) L.table.blocks());
        const size_t n = r.choice.in.size(), bytes = n * (size_t) r.rec;
        bool ok = cudaMemcpyAsync(table.data(), L.table.device(), table.size() * 4, cudaMemcpyDeviceToHost, stream) ==
                  cudaSuccess;
        if (n > 0 && L.f != nullptr) {
            ok = ok && cudaMemcpyAsync(d_phys, r.slots, n * 4, cudaMemcpyHostToDevice, stream) == cudaSuccess;
            basalt::kernels::kv_pages_gather(L.pages, d_phys, (int64_t) n, d_buf, stream);
            ok = ok && cudaMemcpyAsync(h_buf, d_buf, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess || !ok) {
            err = "magnifier: the check of a landing could not read the card";
            return false;
        }
        for (size_t b = 0; b < table.size(); ++b)
            if (table[b] != L.table.entry((int64_t) b)) {
                err = "magnifier: layer " + std::to_string(L.index) + ": the card's entry of block " + std::to_string(b) +
                      " is " + std::to_string(table[b]) + ", not " + std::to_string(L.table.entry((int64_t) b));
                return false;
            }
        for (size_t k = 0; k < n && L.f != nullptr; ++k)
            if (r.slots[k] >= 0 && !std::equal(h_buf + k * r.rec, h_buf + (k + 1) * r.rec, r.records + k * r.rec)) {
                err = "magnifier: layer " + std::to_string(L.index) + ": the page of block " +
                      std::to_string(r.choice.in[k]) + " does not hold its record";
                return false;
            }
    }
    return true;
}

Tiers::Tiers() : s_(std::make_unique<State>()) {}
Tiers::~Tiers() = default;

void Tiers::follow(const FollowSpec& spec, FollowScore score) {
    State& a = *s_;
    if (!on() || a.follow_every <= 0 || a.magnifier <= 0 || a.follow != nullptr || !a.order.empty()) return;
    if (basalt::core::exp_flag("kv_refocus", 0) != 0) {
        basalt::log::info("basalt", "magnifier: --exp kv_refocus chooses while the model answers, --kv-magnifier-follow is off");
        a.follow_every = 0;
        return;
    }
    const int64_t most = std::min((int64_t) basalt::core::exp_flag("kv_follow_fresh", (double) kFollowBlocks), a.magnifier);
    a.follow = std::make_unique<Follow>(spec, std::move(score), a.page, std::clamp<int64_t>(most, 1, kBatch));
    a.rule.init(a.follow_every, (int64_t) basalt::core::exp_flag("kv_follow_lag", 1));
}

bool Tiers::following() const { return s_->follow != nullptr; }

AnswerRows Tiers::answer_rows(int layer) const {
    return s_->follow != nullptr ? s_->follow->rows(layer) : AnswerRows{};
}

bool Tiers::before_window(const std::vector<int>& layers, const NextWindow& w, std::string& err) {
    State& a = *s_;
    if (a.follow == nullptr) return true;
    const FollowRule::Step s = a.rule.window(w.lo, w.hi, w.keeps_rows, w.reading, a.follow->busy(), a.arch_hi > a.zone);
    if (s.drop) a.follow->drop();
    if (s.land && !a.land(err)) return false;
    if (s.rows > 0 && !a.ask(a.of(layers), w, s.rows, err)) return false;
    return !s.land_now || !a.follow->busy() || a.land(err);
}

bool Tiers::consistent() const {
    for (const Layer* L : s_->order) {
        if (!L->ring.consistent()) return false;
        TierTable t = L->table;
        for (int64_t b = 0; b < t.blocks(); ++b) {
            t.refresh(b, L->ring, s_->pview());
            if (t.entry(b) != L->table.entry(b)) return false;
        }
    }
    return true;
}

void Tiers::close() {
    s_->end_follow();
    s_->tap_write(true);
    s_->close_live();
    s_->window = 0;   // off from here on
}

void Tiers::configure(const Config& c) {
    State& a = *s_;
    a.window = std::max<int64_t>(c.window_cells, 0);
    if (a.window == 0) return;
    a.page = std::max<int64_t>(c.block_cells, 1);
    a.magnifier = std::max<int64_t>(c.magnifier_cells, 0) / a.page;
    a.codec_path = c.codec == "none" ? std::string() : c.codec;
    a.memory_cells = a.codec_path.empty() ? 0 : std::max<int64_t>(c.memory_cells, 0);
    a.exact_beside = c.exact && !a.codec_path.empty();
    a.follow_every = std::max<int64_t>(c.follow_every, 0);
    a.union_slots = a.memory_cells > 0 ? kUnionSlots : 0;
    a.zone_cells = c.parts && !a.codec_path.empty() ? kZoneCells : 0;
    a.ring = (a.window + kMarginCells) / a.page + a.magnifier + a.zone_cells / a.page +
             a.union_slots;
    std::error_code ec;
    std::filesystem::path d = c.dir.empty() ? std::filesystem::temp_directory_path(ec) / "basalt-kv-archive"
                                            : std::filesystem::path(c.dir);
    std::filesystem::create_directories(d, ec);
    a.dir = d.string();
    remove_stale_live_files(a.dir);   // the live files of runs that ended without their exit
    basalt::log::info("basalt", "K/V archive: %lld cells per layer in VRAM (ring of %lld slots: window %lld, magnifier "
                      "%lld blocks, %lld for the packed blocks a prompt chunk reads), the rest in %s%s",
                      (long long) (a.ring * a.page), (long long) a.ring, (long long) a.window, (long long) a.magnifier,
                      (long long) a.union_slots, a.dir.c_str(),
                      a.codec_path.empty() ? " as exact records" : (", coded with " + a.codec_path).c_str());
}

bool Tiers::on() const { return s_->window > 0; }
int64_t Tiers::ring_slots() const { return s_->ring; }
int64_t Tiers::ring_blocks() const { return s_->ring - s_->union_slots; }
int64_t Tiers::union_slots() const { return s_->union_slots; }
bool Tiers::prompt_reads_packed() const { return s_->d_pool != nullptr && s_->prompt_readers; }
int64_t Tiers::read_chunk_max() const { return kMarginCells; }
bool Tiers::read_group_fits(int64_t chunk, int64_t group) const {
    return chunk <= kMarginCells && (group - 1) * chunk <= s_->window;
}
int64_t Tiers::magnifier_blocks() const { return s_->magnifier; }
int64_t Tiers::archived() const { return s_->arch_hi; }

Tiers::Packed Tiers::packed() const {
    Packed p;
    if (s_->d_pool == nullptr) return p;
    p.pool = s_->d_pool;
    p.rec_bytes = s_->codec.record_bytes();
    p.blocks = s_->packed.blocks();
    p.tables = s_->codec.tables();
    return p;
}

uint32_t* Tiers::votes(int layer) const {
    const Layer* L = s_->at(layer);
    return L != nullptr ? L->d_votes : nullptr;
}

int Tiers::layer_index(int layer) const {
    const Layer* L = s_->at(layer);
    return L != nullptr ? L->index : -1;
}

int Tiers::add_layer(const LayerSpec& spec, std::string& err) {
    State& a = *s_;
    if (spec.arrays.empty() || (int) spec.arrays.size() > basalt::kernels::KvPages::kMax || spec.table == nullptr) {
        err = "K/V archive: unexpected pool arrays";
        return -1;
    }
    a.key_dim = spec.key_dim;
    if (!a.codec_path.empty() && !a.coded) {
        // the codec reads NVFP4 pages: two arrays, K and V, of 2 heads x 4 cells x 144 bytes
        if (spec.arrays.size() != 2 || spec.arrays[0].second != 1152 || spec.arrays[1].second != 1152 || !spec.nvfp4) {
            err = "K/V archive: --kv-archive-codec needs --kv nvfp4";
            return -1;
        }
        a.measured = basalt::core::exp_flag("kvtc_error", 0) != 0;   // --exp kvtc_error=1: the code's error logged
        a.codec.measure(a.measured);
        if (!a.codec.load(a.codec_path, 0, err)) return -1;
        a.coded = true;
        a.recs.assign((size_t) (kvtc::Codec::kBatch * a.codec.record_bytes()), 0);
        if (a.memory_cells > 0) {
            // the MEMORY mode's pool: a record for each block of up to --memory cells, on the card
            const int64_t slots = std::min((a.memory_cells + a.page - 1) / a.page, spec.blocks);
            const uint64_t bytes = (uint64_t) slots * (uint64_t) a.codec.record_bytes();
            if (cudaMalloc((void**) &a.d_pool, (size_t) bytes + basalt::kernels::kKvtcPoolTail) != cudaSuccess) {
                (void) cudaGetLastError();
                a.d_pool = nullptr;
                size_t fr = 0, total = 0;
                (void) cudaMemGetInfo(&fr, &total);
                const size_t spare = (size_t) 64 << 20;   // the start's later buffers
                const int64_t fits = fr > spare ? (int64_t) ((fr - spare) / (size_t) a.codec.record_bytes()) * a.page : 0;
                err = "K/V memory: no room on the card for " + std::to_string(bytes >> 20) + " MiB of records (" +
                      std::to_string(slots * a.page) + " cells): at most --memory " + std::to_string(fits);
                return -1;
            }
            a.packed.init(spec.blocks, slots);
            // prompt_union's state: votes and saved entries a block, the listed and chosen blocks, their records
            const size_t nb = (size_t) spec.blocks * 4;
            if (cudaMalloc((void**) &a.d_votes, nb) != cudaSuccess || cudaMalloc((void**) &a.d_saved, nb) != cudaSuccess ||
                cudaMalloc((void**) &a.d_ulist, (size_t) kUnionList * 4) != cudaSuccess ||
                cudaMalloc((void**) &a.d_uvotes, (size_t) kUnionList * 4) != cudaSuccess ||
                cudaMalloc((void**) &a.d_ucount, 16) != cudaSuccess ||
                cudaMalloc((void**) &a.d_uchosen, (size_t) kUnionSlots * 4) != cudaSuccess ||
                cudaMalloc((void**) &a.d_urecs, (size_t) (kUnionSlots * a.codec.record_bytes())) != cudaSuccess ||
                cudaMemset(a.d_votes, 0, nb) != cudaSuccess || cudaMemset(a.d_ucount, 0, 16) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "K/V memory: no room for the prompt path's decoding of packed blocks";
                return -1;
            }
            if (!a.codec.prepare_reading(err)) return -1;
            // the rate: the calibration's bits a K or V value (one record holds both tables of every layer)
            const basalt::kernels::KvtcTables& t = a.codec.tables();
            const double rate = (double) t.payload_bits / (2.0 * (double) t.dims);
            basalt::log::info("basalt", "K/V memory: %lld cells past the window coded on the card at %.2f bits a value, "
                              "%lld records of %lld bytes (%.0f MiB; %.0f MiB per 1M cells)", (long long) (slots * a.page),
                              rate, (long long) slots, (long long) a.codec.record_bytes(), (double) bytes / 1048576.0,
                              (double) a.codec.record_bytes() * (1048576.0 / (double) a.page) / 1048576.0);
        }
        a.zrecs.assign((size_t) (kvtc::Codec::kBatch * a.codec.record_bytes()), 0);
        if (a.zone_cells > 0) {
            a.search = std::make_unique<PartSearch>();
            if (!a.search->reserve(spec.key_dim, err)) return -1;
        }
        a.cpath = live_records_path(a.dir);
        a.cf = std::fopen(a.cpath.c_str(), "w+b");
        if (a.cf == nullptr) {
            err = "K/V archive: cannot create " + a.cpath;
            return -1;
        }
        basalt::log::info("basalt", "K/V archive: KVTC records of %lld bytes a block (codec %016llx)",
                          (long long) a.codec.record_bytes(), (unsigned long long) a.codec.id());
        if (a.exact_beside)
            basalt::log::info("basalt", "K/V archive: exact records beside the KVTC ones, %.1f KB a cell on disk; blocks "
                              "come back exact", (double) (a.codec.layers() * (spec.arrays[0].second + spec.arrays[1].second)) /
                              (double) a.page / 1000.0);
    }
    if (basalt::core::exp_flag("kvtc_moments", 0) != 0) {
        // the calibration's tap reads the pages as the codec does
        if (spec.arrays.size() != 2 || spec.arrays[0].second != 1152 || spec.arrays[1].second != 1152 || !spec.nvfp4) {
            err = "K/V archive: --exp kvtc_moments=1 needs --kv nvfp4";
            return -1;
        }
        if (!a.tap.reserve((int) a.order.size() + 1, spec.n_rot, spec.rope_base, err)) return -1;
        if (!a.tapping)
            basalt::log::info("basalt", "K/V archive: the KVTC tap sums the blocks the archive takes into %s",
                              (std::filesystem::path(a.dir) / "kvtc-moments.bin").string().c_str());
        a.tapping = true;
    }
    auto L = std::make_unique<Layer>();
    L->id = (int) a.layers.size();
    L->index = (int) a.order.size();
    for (const auto& [base, pb] : spec.arrays) {
        if (pb % 16 != 0) {
            err = "K/V archive: a slot of " + std::to_string(pb) + " bytes is not a multiple of 16";
            return -1;
        }
        L->pages.base[L->pages.n] = base;
        L->pages.pb[L->pages.n] = pb;
        ++L->pages.n;
        L->pages.rec += pb;
    }
    L->pages.mul = (uint64_t) std::max<int64_t>(spec.slot_mul, 1);
    if (!a.staging(L->pages.rec, spec.blocks, err)) return -1;
    L->blocks = spec.blocks;
    L->keys = spec.keys;
    L->key_dim = spec.key_dim;
    L->cos_tab = spec.cos_tab;
    L->sin_tab = spec.sin_tab;
    L->n_rot = spec.n_rot;
    L->rope_base = spec.rope_base;
    L->ring.init(spec.blocks, a.ring, a.union_slots);
    a.readers = a.readers && spec.packed;
    a.prompt_readers = a.prompt_readers && spec.prompt_packed;
    if (a.d_pool != nullptr && !spec.packed) {
        err = "K/V memory: --memory needs every attention layer to read packed blocks in decode; this one does not";
        return -1;
    }
    L->table.init(spec.table, spec.blocks, spec.slot_mul, L->ring);   // the card's table starts as this
    L->heat.init(spec.blocks, kDecay, kHold);
    if (a.d_pool != nullptr && a.magnifier > 0 && (a.refocus_every = (int64_t) basalt::core::exp_flag("kv_refocus", 0)) > 0) {
        a.refocus_max = (int64_t) basalt::core::exp_flag("kv_refocus_max", (double) a.refocus_max);
        const size_t bytes = (size_t) a.vote_bytes(*L);
        if (cudaMalloc((void**) &L->d_votes, bytes) != cudaSuccess || cudaMemset(L->d_votes, 0, bytes) != cudaSuccess ||
            (a.h_votes == nullptr && cudaHostAlloc((void**) &a.h_votes, bytes, cudaHostAllocDefault) != cudaSuccess)) {
            (void) cudaGetLastError();
            err = "K/V archive: no room for the magnifier's counters";
            return -1;
        }
    }
    if (!a.coded || a.exact_beside) {
        L->path = live_layer_path(a.dir, L->index);
        L->f = std::fopen(L->path.c_str(), "w+b");
        if (L->f == nullptr) {
            err = "K/V archive: cannot create " + L->path;
            return -1;
        }
    }
    if (a.follow != nullptr) {
        L->heat.reserve_plan();
        const uint64_t records = L->f != nullptr ? (uint64_t) a.follow->most() * L->pages.rec : kFollowCoded;
        if (!a.follow->add_layer(L->id, spec.blocks, records, err)) {
            if (L->f != nullptr) std::fclose(L->f);
            return -1;
        }
    }
    a.order.push_back(L.get());
    a.layers.push_back(std::move(L));
    return (int) a.layers.size() - 1;
}

void Tiers::remove_layer(int layer) {
    State& a = *s_;
    Layer* L = a.at(layer);
    if (L == nullptr) return;
    if (a.follow != nullptr) a.follow->remove_layer(layer);
    a.order.erase(std::remove(a.order.begin(), a.order.end(), L), a.order.end());
    for (size_t i = 0; i < a.order.size(); ++i) a.order[i]->index = (int) i;
    if (L->f) std::fclose(L->f);
    cudaFree(L->d_votes);
    a.layers[(size_t) layer].reset();
}

bool Tiers::prepare(const std::vector<int>& layers, int64_t lo, int64_t hi, const Drain& drain, std::string& err,
                    int64_t unwritten) {
    State& a = *s_;
    if (!on() || hi <= lo) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<Layer*> Ls = a.of(layers);
    if (Ls.empty()) return true;
    a.drop_choice();
    a.rule.restart(hi);   // an answer starts after what is read
    a.log_union();
    if (a.coded && (Ls.size() != a.order.size() || (int) a.order.size() != a.codec.layers())) {
        err = "K/V archive: the codec's " + std::to_string(a.codec.layers()) + " layers are not this sequence's " +
              std::to_string(Ls.size());
        return false;
    }
    const int64_t n_blocks = Ls[0]->blocks;
    const int64_t b_lo = std::min(lo / a.page, n_blocks), b_hi = std::min((hi + a.page - 1) / a.page, n_blocks);
    const int64_t w0 = a.written;
    bool synced = false;
    // a rewind (the sequence goes on from lo, below where the last one ended, a cancelled read's or a longer turn's):
    // the blocks past lo's own block hold that sequence's cells, stale now. Their slots go back to the ring (the read
    // writes them again when it gets there); kept, they held as much as a window's worth of slots that the read after
    // the rewind then lacked.
    if (lo != 0 && lo < a.end) {
        const int64_t top_r = std::min(n_blocks, lo % a.page != 0 ? b_lo + 1 : b_lo);
        const int64_t old_hi = std::min(n_blocks, (a.end + a.page - 1) / a.page);
        for (Layer* L : Ls)
            for (int64_t b = std::max(top_r, a.arch_hi); b < old_hi; ++b) L->ring.give_up(b);
    }
    // the prompt path reads packed blocks where every layer's calls prompt_union, else they are hidden from it
    if (!a.show_packed(a.prompt_readers, drain, err)) return false;
    if (lo == 0) {
        for (Layer* L : Ls) L->ring.reset();
        a.packed.reset();
        a.zone = 0;
        a.arch_hi = 0;
        a.disk_hi = 0;
    } else if (lo < a.end && b_lo < a.arch_hi) {
        // the sequence goes on from lo, inside the archive: what is archived from lo's block on is stale, and the
        // window below lo comes back from the archive (lo's own block keeps its first cells)
        if (!drain(err)) return false;
        synced = true;
        const int64_t keep_from = std::min(a.arch_hi, std::max<int64_t>(a.zone * a.page, lo - a.window) / a.page);
        const int64_t top = std::min(a.arch_hi, lo % a.page != 0 ? b_lo + 1 : b_lo);
        int64_t new_arch = keep_from;
        std::vector<uint8_t> keep((size_t) n_blocks, 0);
        for (int64_t b = keep_from; b < top; ++b) keep[(size_t) b] = 1;
        for (Layer* L : Ls) {
            for (int64_t b = top; b < a.arch_hi; ++b) L->ring.give_up(b);   // stale copies
            std::vector<int32_t> back;
            for (int64_t b = top - 1; b >= keep_from; --b)   // the newest first, should the ring have less room
                if (!L->ring.resident(b)) back.push_back((int32_t) b);
            if (L->ring.free_pages() < (int64_t) back.size()) {
                const std::vector<int32_t> cand =
                    a.clean_candidates(*L, &keep, (int64_t) back.size() - L->ring.free_pages());
                for (int32_t b : cand) L->ring.give_up(b);
            }
            if (L->ring.free_pages() < (int64_t) back.size()) back.resize((size_t) L->ring.free_pages());
            std::sort(back.begin(), back.end());
            if (!a.bring_back(*L, back, err)) return false;
            int64_t h = top;   // the resident run below lo
            while (h > keep_from && L->ring.resident(h - 1)) --h;
            new_arch = std::max(new_arch, h);
        }
        a.arch_hi = new_arch;
    }
    // a sequence that goes on from lo (a rewind): the records from lo's block on are stale (that block's first cells
    // came back above, its later ones change)
    if (lo != 0 && lo < a.end) {
        a.disk_hi = std::max(a.arch_hi, std::min(a.disk_hi, b_lo));
        a.drop_packed_from(a.disk_hi);
    }
    const int64_t b_keep = unwritten >= 0 && unwritten < lo ? unwritten / a.page : b_lo;
    if (!a.place(Ls, lo, b_lo, b_hi, b_keep, drain, synced, err)) return false;
    for (Layer* L : Ls)
        if (!a.upload(*L, err)) return false;
    a.end = hi;
    if (a.written > w0) {
        basalt::log::info("basalt", "K/V archive: %lld blocks went to the archive before positions [%lld, %lld) "
                          "(%.0f ms); blocks below %lld are archived", (long long) (a.written - w0), (long long) lo,
                          (long long) hi, ms_since(t0), (long long) a.arch_hi);
        if (a.measured) {
            const kvtc::Codec::Error& e = a.codec.error();
            basalt::log::info("basalt", "K/V archive: KVTC error (rel. RMS against the exact pages) K %.4f V %.4f over "
                              "%lld blocks", e.k_ref > 0 ? std::sqrt(e.k_err / e.k_ref) : 0.0,
                              e.v_ref > 0 ? std::sqrt(e.v_err / e.v_ref) : 0.0, (long long) e.blocks);
        }
    }
    return true;
}

bool Tiers::rewind_window(const std::vector<int>& layers, int64_t lo, int64_t hi, const Drain& drain,
                          std::string& err) {
    State& a = *s_;
    if (!on() || lo <= 0 || lo >= a.end || lo / a.page >= a.disk_hi) return true;
    if (!prepare(layers, lo, std::max(hi, lo + 1), drain, err)) return false;
    return a.show_packed(true, drain, err);   // prepare() hid them for a prompt; decode reads them
}

bool Tiers::prompt_union(int layer, const int32_t* ids, const int32_t* steps, int64_t rows, int64_t cap,
                         int step_stride, int width_at, int nkv_at, int64_t slots, void* stream, bool or_hide, bool& fits,
                         bool& reselect, std::string& err) {
    namespace k = basalt::kernels;
    State& a = *s_;
    reselect = false;
    fits = true;
    Layer* L = a.at(layer);
    if (L == nullptr || a.d_pool == nullptr || !a.shown || rows <= 0) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const cudaStream_t cs = (cudaStream_t) stream;
    int32_t* table = L->table.device();
    k::kvtc_union_votes(table, (int) a.page, ids, steps, rows, cap, step_stride, width_at, nkv_at, a.d_votes, a.d_saved,
                        a.d_ulist, kUnionList, a.d_ucount, cs);
    int32_t count = 0;
    if (cudaMemcpyAsync(&count, a.d_ucount, 4, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaStreamSynchronize(cs) != cudaSuccess) {
        err = std::string("K/V memory: counting a chunk's packed blocks failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (count == 0) return true;
    // the blocks to decode: all of them when the slots hold them, else (or_hide) the most chosen of those listed
    slots = std::min(std::max<int64_t>(slots, 0), a.union_slots);
    a.u_max = std::max<int64_t>(a.u_max, count);
    if (count > slots && !or_hide) {   // nothing changes: the votes go back to zero, every entry stays
        k::kvtc_union_restore(table, L->blocks, a.d_votes, a.d_saved, a.d_ucount, cs);
        fits = false;
        return true;
    }
    const int64_t listed = std::min<int64_t>(count, kUnionList);
    a.h_ulist.resize((size_t) listed);
    if (cudaMemcpyAsync(a.h_ulist.data(), a.d_ulist, (size_t) listed * 4, cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
        err = "K/V memory: reading a chunk's packed blocks failed";
        return false;
    }
    std::vector<int32_t> chosen = a.h_ulist;
    if (count > slots) {
        a.h_uvotes.resize((size_t) listed);
        k::kvtc_union_votes_of(a.d_votes, a.d_ulist, listed, a.d_uvotes, cs);
        if (cudaMemcpyAsync(a.h_uvotes.data(), a.d_uvotes, (size_t) listed * 4, cudaMemcpyDeviceToHost, cs) !=
                cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "K/V memory: reading a chunk's packed blocks failed";
            return false;
        }
        std::vector<int32_t> order((size_t) listed);
        for (int64_t i = 0; i < listed; ++i) order[(size_t) i] = (int32_t) i;
        std::stable_sort(order.begin(), order.end(), [&](int32_t x, int32_t y) {
            return a.h_uvotes[(size_t) x] > a.h_uvotes[(size_t) y];
        });
        chosen.clear();
        for (int64_t i = 0; i < slots; ++i) chosen.push_back(a.h_ulist[(size_t) order[(size_t) i]]);
        std::sort(chosen.begin(), chosen.end());
        reselect = true;
    } else if (cudaStreamSynchronize(cs) != cudaSuccess) {
        err = "K/V memory: reading a chunk's packed blocks failed";
        return false;
    }
    const int64_t n = (int64_t) chosen.size(), first = ring_blocks();
    if (n > 0) {
        // their records from the pool, decoded into the layer's reserved slots as the magnifier restores a block
        std::vector<int32_t> phys((size_t) n);
        for (int64_t i = 0; i < n; ++i) phys[(size_t) i] = (int32_t) (first + i);
        if (cudaMemcpyAsync(a.d_uchosen, chosen.data(), (size_t) n * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            err = "K/V memory: copying a chunk's packed blocks failed";
            return false;
        }
        k::kvtc_union_gather(a.d_pool, a.codec.record_bytes(), a.d_saved, a.d_uchosen, n, a.d_urecs, cs);
        if (!a.codec.decompress_device(a.pools_of(0), a.pools_of(1), L->index, chosen.data(), phys.data(), n,
                                       L->cos_tab, L->sin_tab, a.d_urecs, cs, err))
            return false;
        k::kvtc_union_point(table, a.d_uchosen, n, first, (int64_t) L->pages.mul, cs);
    }
    if (reselect) k::kvtc_union_hide(table, L->blocks, a.d_votes, a.d_saved, cs);
    ++a.u_groups;
    a.u_blocks += n;
    a.u_over += reselect ? 1 : 0;
    a.u_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

void Tiers::prompt_union_chunk(int64_t groups) {
    State& a = *s_;
    ++a.u_chunks;
    a.u_most = std::max(a.u_most, groups);
}

void Tiers::prompt_union_end(int layer, void* stream) {
    State& a = *s_;
    Layer* L = a.at(layer);
    if (L == nullptr || a.d_pool == nullptr) return;
    basalt::kernels::kvtc_union_restore(L->table.device(), L->blocks, a.d_votes, a.d_saved, a.d_ucount, stream);
}

bool Tiers::ensure(const std::vector<int>& layers, int64_t hi, const Drain& drain, std::string& err) {
    State& a = *s_;
    if (!on() || hi > a.end + 4096) return true;
    const std::vector<Layer*> Ls = a.of(layers);
    if (Ls.empty()) return true;
    const bool first = !a.shown;
    a.log_union();   // the prompt read before this decode
    if (!a.show_packed(true, drain, err)) return false;   // decode reads the packed blocks
    if (a.refocus_every > 0 && a.shown) {
        if (first) {
            if (!a.clear_votes(err)) return false;
        } else if (++a.windows >= a.refocus_every && !a.refocus(Ls, drain, err)) {
            return false;
        }
    }
    if (hi <= a.end) return true;
    const int64_t n_blocks = Ls[0]->blocks, lo = a.end, to = hi + kAheadCells;
    const int64_t b_lo = std::min(lo / a.page, n_blocks), b_hi = std::min((to + a.page - 1) / a.page, n_blocks);
    bool synced = false;
    if (a.follow != nullptr && a.follow->busy()) {   // it lands first: it chose from the ring as it is
        if (!drain(err) || !a.land(err)) return false;
        synced = true;
    }
    if (!a.place(Ls, lo, b_lo, b_hi, b_lo, drain, synced, err)) return false;
    for (Layer* L : Ls)
        if (!a.upload(*L, err)) return false;
    a.end = to;
    return true;
}

ProbeSchedule::Due Tiers::probe_due(int layer, int64_t pos0, int64_t end, int64_t p0, int64_t T) {
    State& a = *s_;
    Layer* L = a.at(layer);
    if (L == nullptr || !on()) return {};
    const bool has_zone = a.zone > 0, has_own = a.arch_hi > a.zone;
    if (!has_zone && !has_own) {
        L->heat.clear();   // a new conversation: nothing archived
        return {};
    }
    return L->schedule.at(pos0, end, p0, T, a.epoch, has_zone, has_own, a.read_of);
}

void Tiers::read_is(ReadOf of) { s_->read_of = of; }

bool Tiers::magnify(int layer, const int32_t* ids, int64_t rows, int64_t stride, const int32_t* width,
                    const int32_t* n_kv, int64_t p0, int64_t T, double probe_ms, bool log, std::string& err,
                    const int32_t* best, int64_t best_cells) {
    State& a = *s_;
    Layer* L = a.at(layer);
    if (L == nullptr) return true;
    a.drop_choice();
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t A = std::min(a.arch_hi, L->blocks), zone = a.zone;
    std::vector<int32_t> votes;
    const VoteCount c = count_votes(ids, rows, stride, width, n_kv, a.page, zone, A, votes);
    const std::vector<int32_t> shared = votes;   // the picks alone, for the line below
    const int64_t firsts = best != nullptr ? add_row_best(best, rows, best_cells, a.page, zone, A, votes) : 0;
    L->heat.add(votes, c.probed);
    const int64_t keep = std::min<int64_t>(std::max<int64_t>(0, A - zone), a.magnifier);
    const std::vector<int32_t> order = L->heat.hottest(zone, A, keep);
    int64_t kept_votes = 0;
    for (int32_t b : order) kept_votes += shared[(size_t) b];
    const double choose_ms = ms_since(t0);
    const auto t1 = std::chrono::steady_clock::now();
    if (!a.magnify_blocks(*L, order.data(), (int64_t) order.size(), err)) return false;
    if (log)
        basalt::log::info("basalt", "magnifier: layer %d chunk @%lld+%lld: archive %lld blocks, %lld probe rows wanted "
                          "%.1f%% of their picks from it, %lld blocks back hold %.1f%% of those, %lld of them a row's "
                          "best (probe %.1f ms, bring back %.1f ms)", L->index, (long long) p0, (long long) T, (long long) a.arch_hi,
                          (long long) c.probed, c.picks > 0 ? 100.0 * (double) c.wanted / (double) c.picks : 0.0,
                          (long long) keep, c.wanted > 0 ? 100.0 * (double) kept_votes / (double) c.wanted : 100.0,
                          (long long) firsts, probe_ms + choose_ms, ms_since(t1));
    return true;
}

int64_t Tiers::zone_max() const { return on() ? s_->zone_cells : 0; }
int64_t Tiers::zone_blocks() const { return s_->zone; }

void Tiers::enable_parts() {
    State& a = *s_;
    if (!a.coded || a.parts_on) return;
    std::string err;
    const PartLayout layout{(uint64_t) a.codec.record_bytes(), (int64_t) a.order.size(), (int64_t) a.key_dim,
                            a.codec.id(), kMinPartCells / a.page};
    if (!a.store.open(a.dir, layout, kPartsDiskBytes, err)) {
        basalt::log::warn("basalt", "%s: no parts", err.c_str());
        return;
    }
    a.search_parts();
    a.parts_on = true;
    a.skip_part = true;
    int64_t blocks = 0;
    for (const PartInfo& p : a.store.parts()) blocks += p.end - p.first;
    basalt::log::info("basalt", "K/V archive: %zu parts of earlier conversations on disk (%lld positions); %s",
                      a.store.parts().size(), (long long) (blocks * a.page), a.searched_line().c_str());
}

void Tiers::prompt_tokens(const int32_t* ids, int64_t n, int64_t from) {
    State& a = *s_;
    if (!a.parts_on) return;
    if (from == 0) {
        a.next_tokens.assign(ids, ids + n);
        return;
    }
    a.next_tokens.clear();
    a.tokens_from(0, ids, n);
    a.tokens.resize((size_t) n);
    a.chain.resize(std::min(a.chain.size(), (size_t) (n / a.page)));
}

bool Tiers::begins_anew(const int32_t* ids, int64_t n, int64_t from) {
    State& a = *s_;
    const int64_t most = a.zone_cells / a.page;
    if (!a.parts_on || a.zone >= most) return false;
    std::vector<uint64_t> of;
    extend_chain(of, ids, n, a.page);
    a.pool.beside(of);
    const int64_t now = a.pool.candidates();
    if (std::min(most, now) - a.zone < kMinPartCells / a.page || (now - a.zone) * a.page < from) return false;
    basalt::log::info("basalt", "K/V archive: begun anew instead of going on from token %lld: the parts hold %lld positions "
                      "besides this prompt, the zone has room for %lld", (long long) from, (long long) (now * a.page),
                      (long long) (a.zone * a.page));
    return true;
}

void Tiers::window_tokens(int64_t pos, const int32_t* ids, int64_t n) {
    if (s_->parts_on) s_->tokens_from(pos, ids, n);
}

bool Tiers::keep_conversation(const std::vector<int>& layers, int64_t cells, const Drain& drain, std::string& err) {
    if (!on()) return true;
    const std::vector<Layer*> Ls = s_->of(layers);
    s_->drop_choice();
    return Ls.empty() || s_->keep_current(Ls, cells, drain, err);
}

int64_t Tiers::begin_conversation(const std::vector<int>& layers, int64_t cells, const Drain& drain, std::string& err) {
    State& a = *s_;
    ++a.epoch;
    if (!on()) return 0;
    const std::vector<Layer*> Ls = a.of(layers);
    if (Ls.empty()) return 0;
    a.drop_choice();
    a.unread = 0;
    // keeping the old conversation is best effort: when it fails the new one still starts, without that part
    if (!a.keep_current(Ls, cells, drain, err)) return -1;
    if (a.coded && !a.empty_records(err)) return -1;
    a.skip_part = false;   // the new conversation is kept when it ends
    // the new conversation: a zone as large as what the searched parts hold besides its own prompt allows
    a.tokens = std::exchange(a.next_tokens, {});
    a.chain.clear();
    a.pool.beside(a.live_chain());
    a.end = 0;
    a.zone = a.coded && a.parts_on ? std::min<int64_t>(a.zone_cells / a.page, a.pool.candidates()) : 0;
    a.arch_hi = a.zone;
    a.packed.reset();
    a.disk_hi = a.zone;
    for (Layer* L : Ls) {
        L->ring.reset();
        L->heat.clear();        // the last conversation's votes are not this one's
        L->part_heat.clear();
        L->zone_src.assign((size_t) a.zone, -1);
        L->zone_half.assign((size_t) (a.zone * a.key_dim), 0);
        if (!a.upload(*L, err)) return -1;
    }
    a.rule.restart(a.zone * a.page);
    return a.zone * a.page;
}

bool Tiers::zone_probe(int layer, int64_t R, const ScoreKeys& score, std::string& err) {
    State& a = *s_;
    a.drop_choice();
    Layer* L = a.at(layer);
    if (L == nullptr || a.zone == 0) return true;
    // what the conversation holds itself is no memory: its prompt's blocks, and those it has written since
    a.pool.beside(a.live_chain());
    const int64_t nS = a.pool.candidates();
    if (nS == 0) return true;
    R = std::min(R, kZoneRows);
    const int dim = a.key_dim;
    // --exp prefill_profile=1: a line a probe, its scoring, picking and loading times
    static const bool prof = basalt::core::exp_flag("prefill_profile", 0) != 0;
    const auto pt0 = std::chrono::steady_clock::now();
    std::vector<PartSearch::Picks> cand;
    // (the parts are scored as if in mid-zone)
    const PartSearch::Turn turn{L->cos_tab, L->sin_tab, L->n_rot, a.zone * a.page / 2 / a.page * a.page};
    if (!a.search->run(a.pool, L->index, R, turn, score, a.stream, cand, err)) return false;
    const auto pt1 = std::chrono::steady_clock::now();
    // heat: the earlier probes' share halved, this probe's rows' picks added, each row's own best before the common ones
    std::vector<int32_t> votes((size_t) a.pool.blocks(), 0), firsts((size_t) (R * kRowFirst), -1);
    for (size_t r = 0; r < cand.size(); ++r) {
        auto& c = cand[r];
        if ((int64_t) c.size() > PartSearch::kKeep) {
            std::nth_element(c.begin(), c.begin() + PartSearch::kKeep, c.end(), std::greater<>());
            c.resize((size_t) PartSearch::kKeep);
        }
        for (auto& pick : c) {
            pick.second = (int32_t) a.pool.number(pick.second);
            ++votes[(size_t) pick.second];
        }
        const size_t few = std::min<size_t>((size_t) kRowFirst, c.size());
        std::partial_sort(c.begin(), c.begin() + few, c.end(), std::greater<>());
        for (size_t j = 0; j < few; ++j) firsts[r * (size_t) kRowFirst + j] = c[j].second;
    }
    add_row_best(firsts.data(), R, kRowFirst, 1, 0, a.pool.blocks(), votes);
    L->part_heat.clear_outside(a.pool.open());
    L->part_heat.add(votes, R);
    const int64_t Z = a.zone;
    const std::vector<int32_t> order = L->part_heat.hottest(a.pool.open(), Z);
    ZoneSwap swap = zone_swap(order, L->zone_src, L->part_heat.heat(), kZoneSwapMax);
    std::vector<int32_t>& incoming = swap.incoming;
    const std::vector<int32_t>& free_slots = swap.slots;
    const auto pt2 = std::chrono::steady_clock::now();
    const int64_t rec = a.codec.record_bytes();
    // a part whose records cannot be read (deleted or cut while the engine runs) is left out of the zone, said once:
    // never an error of the request
    incoming.erase(std::remove_if(incoming.begin(), incoming.end(),
                                  [&](int32_t g) { return a.bad_parts.count(a.pool.place(g).part->id) != 0; }),
                   incoming.end());
    size_t next_slot = 0;
    for (size_t at = 0; at < incoming.size(); at += (size_t) kvtc::Codec::kBatch) {
        const size_t m = std::min<size_t>((size_t) kvtc::Codec::kBatch, incoming.size() - at);
        std::vector<uint8_t> ok(m, 1);
        // the batch's records, one read pass per part
        std::map<int64_t, std::vector<size_t>> by_part;
        for (size_t i = 0; i < m; ++i) by_part[a.pool.place(incoming[at + i]).part->id].push_back(i);
        for (const auto& [part, idx] : by_part) {
            const PartInfo& p = *a.pool.place(incoming[at + idx[0]]).part;
            std::vector<int64_t> blocks(idx.size());
            std::vector<uint8_t> got(idx.size() * (size_t) rec);
            for (size_t k = 0; k < idx.size(); ++k) blocks[k] = a.pool.place(incoming[at + idx[k]]).block;
            if (!a.store.read_records(p, blocks.data(), (int64_t) blocks.size(), got.data())) {
                if (a.bad_parts.insert(p.id).second)
                    basalt::log::warn("basalt", "K/V archive: the records of part %lld cannot be read: left out of the "
                                      "memory zone", (long long) p.id);
                for (size_t k : idx) ok[k] = 0;
                continue;
            }
            for (size_t k = 0; k < idx.size(); ++k)
                std::copy(got.begin() + k * rec, got.begin() + (k + 1) * rec, a.zrecs.begin() + idx[k] * rec);
        }
        // the readable blocks, their records moved down in turn, into the next free slots
        std::vector<int32_t> slots, phys;
        for (size_t i = 0; i < m; ++i) {
            if (!ok[i]) continue;
            const size_t n = slots.size();
            if (n != i) std::copy(a.zrecs.begin() + i * rec, a.zrecs.begin() + (i + 1) * rec, a.zrecs.begin() + n * rec);
            const int32_t g = incoming[at + i], z = free_slots[next_slot++];
            slots.push_back(z);
            phys.push_back(L->ring.page_of(z));
            L->zone_src[(size_t) z] = g;
            const PartPool::Place from = a.pool.place(g);
            std::copy_n(from.keys + L->index * from.stride, dim, L->zone_half.begin() + (int64_t) z * dim);
        }
        if (!slots.empty() && !a.codec.decompress(a.pools_of(0), a.pools_of(1), L->index, slots.data(), phys.data(),
                                                  (int64_t) slots.size(), L->cos_tab, L->sin_tab, a.zrecs.data(),
                                                  a.stream, err))
            return false;
    }
    if (!incoming.empty()) {
        // the zone's block keys, each turned to its slot's position
        uint16_t* const d_half = a.search->scratch();
        if (cudaMemcpyAsync(d_half, L->zone_half.data(), L->zone_half.size() * 2, cudaMemcpyHostToDevice, a.stream) !=
            cudaSuccess) {
            err = std::string("K/V archive: uploading the zone's keys failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        basalt::kernels::kvtc_pooled_rope(d_half, Z, dim, L->n_rot, L->cos_tab, L->sin_tab, 0, a.page, L->keys, a.stream);
        if (cudaStreamSynchronize(a.stream) != cudaSuccess) {
            err = std::string("K/V archive: filling the zone failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        L->loaded += (int64_t) incoming.size();
    }
    if (prof) {
        const auto ms = [](auto a0, auto a1) { return std::chrono::duration<double, std::milli>(a1 - a0).count(); };
        basalt::log::info("basalt kv-archive", "zone probe (layer %d): %lld part blocks scored in %.1f ms, picked in "
                          "%.1f ms, %zu blocks in from the parts in %.1f ms", L->index, (long long) nS, ms(pt0, pt1),
                          ms(pt1, pt2), incoming.size(), ms(pt2, std::chrono::steady_clock::now()));
    }
    return true;
}

}  // namespace basalt::core::kv_tiers
