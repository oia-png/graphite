// src/models/qwen4exp/decode/kv_archive.cpp - see include/basalt/models/qwen4exp/decode/kv_archive.hpp.
#include "basalt/models/qwen4exp/decode/kv_archive.hpp"
#include "basalt/models/qwen4exp/decode/kvtc_codec.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/lupa_sim.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/lupa_mask.hpp"
#include "basalt/models/qwen4exp/kernels/kvtc.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>
#include <cstdio>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::core::kv_archive {
namespace {

constexpr float kHidden = -1e30f;
constexpr int64_t kBatch = 4096;          // pages per staging pass (raw pages)
constexpr int64_t kMarginCells = 16384;   // ring pages past the window and the magnifier: the writes ahead
constexpr int64_t kAheadCells = 1024;     // a decode window's pages are assigned this far ahead

int seek(std::FILE* f, int64_t at) {
#ifdef _WIN32
    return _fseeki64(f, at, SEEK_SET);
#else
    return fseeko(f, (off_t) at, SEEK_SET);
#endif
}

struct Layer {
    int index = 0;
    basalt::kernels::KvPages pages;
    int64_t n_pages = 0;
    int32_t* table = nullptr;
    float* bias = nullptr;
    const float* heat_key = nullptr;
    const float* cos_tab = nullptr;
    const float* sin_tab = nullptr;
    std::vector<int32_t> phys_of;      // logical block -> physical page, -1: not resident
    std::vector<int32_t> logical_of;   // physical page -> logical block, -1: free
    std::vector<int32_t> free;
    std::FILE* f = nullptr;            // raw pages (no codec)
    std::string path;
    int64_t dirty_lo = INT64_MAX, dirty_hi = -1;
    int64_t loaded = 0;
    float* pooled = nullptr;           // the indexer's pooled keys (device, [block][idx_dim])
    std::vector<int32_t> zone_src;     // the searched part block each zone slot holds (-1: none)
    std::vector<uint16_t> zone_half;   // the zone's pooled keys, RoPE removed [slot][idx_dim]
    std::vector<float> part_heat;      // per searched part block
};

// one conversation kept on disk: KVTC records of blocks [first, end) (by block index) and their indexer keys
struct Part {
    int64_t id = 0, first = 0, end = 0;
    std::string rec_path, pool_path;
    std::FILE* rf = nullptr;
    uint64_t bytes = 0;
};

// The blocks [0, arch_hi) of every layer are on disk: one boundary for all layers, since the codec codes a block's
// layers together.
struct Archive {
    int64_t window = 0, magnifier = 0, ring = 0, page = 4;
    std::string dir, codec_path;
    int64_t end = 0, arch_hi = 0, written = 0;
    std::unordered_map<const QsaState*, Layer> layers;
    std::vector<Layer*> order;   // by QSA ordinal
    kvtc::Codec codec;
    bool coded = false;
    std::FILE* cf = nullptr;     // the codec's records
    std::string cpath;
    std::vector<uint8_t> recs;   // host records, kvtc::Codec::kBatch of them
    uint8_t* d_buf = nullptr;
    uint8_t* h_buf = nullptr;
    int32_t* d_phys = nullptr;
    uint64_t buf_bytes = 0;
    cudaStream_t stream = nullptr;   // the archive's copies: its own stream (a device-wide wait could meet a stream that
                                     // waits for the host)
    int32_t* h_table = nullptr;      // page-locked: the page table and bias uploads
    float* h_bias = nullptr;
    int64_t h_cap = 0;
    // parts and the zone
    int idx_dim = 128, n_rot = 64;
    bool parts_on = false;
    bool skip_part = false;                 // the conversation in the slot is the start's warm-up, not a part
    int64_t zone = 0;                       // the current conversation's zone, blocks
    std::vector<Part> parts;                // oldest first
    int64_t next_id = 1;                    // above every part-<id> file in the folder, readable or not
    std::vector<std::vector<uint16_t>> pool;   // searched blocks' pooled keys per layer [n][idx_dim] (RoPE removed)
    std::vector<int32_t> src_part, src_block;  // each searched block's part (index into parts) and block
    uint16_t* d_half = nullptr;             // device scratch of the parts' scoring
    float* d_pooled = nullptr;
    float* d_scores = nullptr;
    int32_t* d_steps = nullptr;
    std::vector<float> h_scores;
    std::vector<uint8_t> zrecs;             // records of the blocks a zone takes
};

Archive& A() {
    static Archive a;
    return a;
}

Layer* find(const QsaState& st) {
    auto it = A().layers.find(&st);
    return it == A().layers.end() ? nullptr : &it->second;
}

// Every buffer is allocated while the session is built: an allocation later (a device or page-locked one) may wait for
// the whole device, and a verify window's stream can be waiting for the host then.
bool staging(uint64_t rec, int64_t n_pages, std::string& err) {
    Archive& a = A();
    if (a.h_cap < n_pages) {
        if (a.h_table) cudaFreeHost(a.h_table);
        if (a.h_bias) cudaFreeHost(a.h_bias);
        a.h_table = nullptr;
        a.h_bias = nullptr;
        a.h_cap = 0;
        if (cudaHostAlloc((void**) &a.h_table, (size_t) n_pages * 4, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &a.h_bias, (size_t) n_pages * 4, cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "K/V archive: no page-locked RAM for the page tables";
            return false;
        }
        a.h_cap = n_pages;
    }
    if (a.stream == nullptr && cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        a.stream = nullptr;
        err = "K/V archive: no stream for its copies";
        return false;
    }
    const uint64_t need = rec * (uint64_t) kBatch;
    if (a.coded || a.buf_bytes >= need) return true;
    if (a.d_buf) cudaFree(a.d_buf);
    if (a.h_buf) cudaFreeHost(a.h_buf);
    if (a.d_phys) cudaFree(a.d_phys);
    a.d_buf = nullptr;
    a.h_buf = nullptr;
    a.d_phys = nullptr;
    a.buf_bytes = 0;
    if (cudaMalloc((void**) &a.d_buf, (size_t) need) != cudaSuccess ||
        cudaHostAlloc((void**) &a.h_buf, (size_t) need, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc((void**) &a.d_phys, (size_t) kBatch * sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "K/V archive: no room for the staging buffers";
        return false;
    }
    a.buf_bytes = need;
    return true;
}

void touch(Layer& L, int64_t b) {
    L.dirty_lo = std::min(L.dirty_lo, b);
    L.dirty_hi = std::max(L.dirty_hi, b);
}

// the page table and the bias of the touched blocks, from the host's view
bool upload(Layer& L, std::string& err) {
    if (L.dirty_hi < L.dirty_lo) return true;
    Archive& a = A();
    const int64_t lo = L.dirty_lo, n = L.dirty_hi - L.dirty_lo + 1;
    if (a.stream == nullptr || a.h_cap < L.n_pages) {
        err = "K/V archive: its buffers are missing";
        return false;
    }
    for (int64_t i = 0; i < n; ++i) {
        const int64_t b = lo + i;
        const int32_t p = L.phys_of[(size_t) b];
        // a block with no page points into the ring anyway (a stray write lands in VRAM that is backed)
        a.h_table[(size_t) i] = (int32_t) ((p >= 0 ? (int64_t) p : b % a.ring) * (int64_t) L.pages.mul);
        a.h_bias[(size_t) i] = p >= 0 ? 0.0f : kHidden;
    }
    if (cudaMemcpyAsync(L.table + lo, a.h_table, (size_t) n * 4, cudaMemcpyHostToDevice, a.stream) != cudaSuccess ||
        (L.bias && cudaMemcpyAsync(L.bias + lo, a.h_bias, (size_t) n * 4, cudaMemcpyHostToDevice, a.stream) !=
                       cudaSuccess) ||
        cudaStreamSynchronize(a.stream) != cudaSuccess) {
        err = std::string("K/V archive: the page table could not be written: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    L.dirty_lo = INT64_MAX;
    L.dirty_hi = -1;
    return true;
}

basalt::kernels::KvtcPools pools_of(int array) {
    basalt::kernels::KvtcPools p;
    for (Layer* L : A().order) {
        p.base[p.layers] = L->pages.base[array];
        p.mul[p.layers] = L->pages.mul;
        ++p.layers;
    }
    return p;
}

// raw: one layer's resident blocks [b0, b1) to its file
bool write_raw(Layer& L, int64_t b0, int64_t b1, std::string& err) {
    Archive& a = A();
    std::vector<int32_t> phys;
    for (int64_t at = b0; at < b1; at += kBatch) {
        const int64_t n = std::min(kBatch, b1 - at);
        phys.resize((size_t) n);
        for (int64_t i = 0; i < n; ++i) phys[(size_t) i] = L.phys_of[(size_t) (at + i)];
        const size_t bytes = (size_t) n * (size_t) L.pages.rec;
        if (cudaMemcpyAsync(a.d_phys, phys.data(), (size_t) n * 4, cudaMemcpyHostToDevice, a.stream) != cudaSuccess) break;
        basalt::kernels::kv_pages_gather(L.pages, a.d_phys, n, a.d_buf, a.stream);
        if (cudaMemcpyAsync(a.h_buf, a.d_buf, bytes, cudaMemcpyDeviceToHost, a.stream) != cudaSuccess ||
            cudaStreamSynchronize(a.stream) != cudaSuccess)
            break;
        if (seek(L.f, at * (int64_t) L.pages.rec) != 0 || std::fwrite(a.h_buf, 1, bytes, L.f) != bytes) {
            err = "K/V archive: writing " + L.path + " failed";
            return false;
        }
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = std::string("K/V archive: copying pages to the host failed: ") + cudaGetErrorString(e);
        return false;
    }
    std::fflush(L.f);
    return true;
}

// blocks [arch_hi, b1) of every layer to disk (they stay resident, now clean copies); arch_hi moves to b1
bool archive_to(int64_t b1, std::string& err) {
    Archive& a = A();
    const int64_t b0 = a.arch_hi;
    if (b1 <= b0) return true;
    for (Layer* L : a.order)
        for (int64_t b = b0; b < b1; ++b)
            if (L->phys_of[(size_t) b] < 0) {
                err = "K/V archive: a window block is not resident (layer " + std::to_string(L->index) + ", block " +
                      std::to_string(b) + ")";
                return false;
            }
    if (!a.coded) {
        for (Layer* L : a.order)
            if (!write_raw(*L, b0, b1, err)) return false;
    } else {
        const int64_t rec = a.codec.record_bytes(), nl = (int64_t) a.order.size();
        const basalt::kernels::KvtcPools kp = pools_of(0), vp = pools_of(1);
        std::vector<int32_t> blocks, phys;
        for (int64_t at = b0; at < b1; at += kvtc::Codec::kBatch) {
            const int64_t n = std::min(kvtc::Codec::kBatch, b1 - at);
            blocks.resize((size_t) n);
            phys.resize((size_t) (n * nl));
            for (int64_t i = 0; i < n; ++i) {
                blocks[(size_t) i] = (int32_t) (at + i);
                for (int64_t l = 0; l < nl; ++l) phys[(size_t) (i * nl + l)] = a.order[(size_t) l]->phys_of[(size_t) (at + i)];
            }
            if (!a.codec.compress(kp, vp, blocks.data(), phys.data(), n, a.order[0]->cos_tab, a.order[0]->sin_tab,
                                  a.recs.data(), a.stream, err))
                return false;
            const size_t bytes = (size_t) (n * rec);
            if (seek(a.cf, at * rec) != 0 || std::fwrite(a.recs.data(), 1, bytes, a.cf) != bytes) {
                err = "K/V archive: writing " + a.cpath + " failed";
                return false;
            }
        }
        std::fflush(a.cf);
    }
    a.written += b1 - b0;
    a.arch_hi = b1;
    return true;
}

// archived blocks (ascending) of one layer into the given physical pages
bool read_blocks(Layer& L, const std::vector<int32_t>& blocks, const std::vector<int32_t>& phys, std::string& err) {
    Archive& a = A();
    if (blocks.empty()) return true;
    const bool coded = a.coded;
    const uint64_t rec = coded ? (uint64_t) a.codec.record_bytes() : L.pages.rec;
    const size_t batch = coded ? (size_t) kvtc::Codec::kBatch : (size_t) kBatch;
    std::FILE* f = coded ? a.cf : L.f;
    uint8_t* buf = coded ? a.recs.data() : a.h_buf;
    for (size_t at = 0; at < blocks.size(); at += batch) {
        const size_t n = std::min(batch, blocks.size() - at);
        for (size_t i = 0; i < n;) {   // consecutive blocks in one read
            size_t j = i + 1;
            while (j < n && blocks[at + j] == blocks[at + j - 1] + 1) ++j;
            const size_t bytes = (j - i) * (size_t) rec;
            if (seek(f, (int64_t) blocks[at + i] * (int64_t) rec) != 0 || std::fread(buf + i * rec, 1, bytes, f) != bytes) {
                err = "K/V archive: reading block " + std::to_string(blocks[at + i]) + " failed";
                return false;
            }
            i = j;
        }
        if (coded) {
            if (!a.codec.decompress(pools_of(0), pools_of(1), L.index, blocks.data() + at, phys.data() + at,
                                    (int64_t) n, L.cos_tab, L.sin_tab, buf, a.stream, err))
                return false;
        } else {
            if (cudaMemcpyAsync(a.d_buf, a.h_buf, n * (size_t) rec, cudaMemcpyHostToDevice, a.stream) != cudaSuccess ||
                cudaMemcpyAsync(a.d_phys, phys.data() + at, n * 4, cudaMemcpyHostToDevice, a.stream) != cudaSuccess) {
                err = std::string("K/V archive: copying pages to the card failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
            basalt::kernels::kv_pages_scatter(L.pages, a.d_phys, (int64_t) n, a.d_buf, a.stream);
            if (cudaStreamSynchronize(a.stream) != cudaSuccess) {
                err = std::string("K/V archive: writing pages failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        L.loaded += (int64_t) n;
    }
    return true;
}

void give_up(Layer& L, int64_t b) {
    const int32_t p = L.phys_of[(size_t) b];
    if (p < 0) return;
    L.phys_of[(size_t) b] = -1;
    L.logical_of[(size_t) p] = -1;
    L.free.push_back(p);
    touch(L, b);
}

void take(Layer& L, int64_t b) {
    const int32_t p = L.free.back();
    L.free.pop_back();
    L.phys_of[(size_t) b] = p;
    L.logical_of[(size_t) p] = (int32_t) b;
    touch(L, b);
}

// the archived resident blocks a layer may give up (not block 0, the attention sinks, nor those in `keep`): how many,
// and the `k` coldest of them, coldest first
int64_t count_clean(const Layer& L) {
    int64_t n = 0;
    for (int64_t b = std::max<int64_t>(1, A().zone); b < A().arch_hi; ++b) n += L.phys_of[(size_t) b] >= 0;
    return n;
}

std::vector<int32_t> clean_candidates(const Layer& L, const std::vector<uint8_t>* keep, int64_t k) {
    const std::vector<float>* heat = lupa_sim::heat(L.heat_key);
    std::vector<int32_t> cand;
    for (int64_t b = std::max<int64_t>(1, A().zone); b < A().arch_hi; ++b)
        if (L.phys_of[(size_t) b] >= 0 && !(keep && (*keep)[(size_t) b])) cand.push_back((int32_t) b);
    const auto colder = [&](int32_t x, int32_t y) {
        const float hx = heat && (size_t) x < heat->size() ? (*heat)[(size_t) x] : 0.0f;
        const float hy = heat && (size_t) y < heat->size() ? (*heat)[(size_t) y] : 0.0f;
        if (hx != hy) return hx < hy;
        return x < y;
    };
    if (k < (int64_t) cand.size()) {
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), colder);
        cand.resize((size_t) k);
    } else {
        std::sort(cand.begin(), cand.end(), colder);
    }
    return cand;
}

int64_t missing(const Layer& L, int64_t b_lo, int64_t b_hi) {
    int64_t m = 0;
    for (int64_t b = b_lo; b < b_hi; ++b) m += L.phys_of[(size_t) b] < 0;
    return m;
}

void reset(Layer& L) {
    Archive& a = A();
    std::fill(L.phys_of.begin(), L.phys_of.end(), -1);
    std::fill(L.logical_of.begin(), L.logical_of.end(), -1);
    L.free.clear();
    const int64_t n = std::min(a.ring, L.n_pages);
    for (int64_t i = 0; i < n; ++i) {
        L.phys_of[(size_t) i] = (int32_t) i;
        L.logical_of[(size_t) i] = (int32_t) i;
    }
    for (int64_t p = a.ring - 1; p >= n; --p) L.free.push_back((int32_t) p);
    L.dirty_lo = 0;
    L.dirty_hi = L.n_pages - 1;
}

std::vector<Layer*> layers_of(SessionState& s) {
    std::vector<Layer*> out;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        const QsaState& st = s.qsa_states[s.qsa_ord0 + j];
        if (Layer* L = find(st)) {
            if (L->bias == nullptr) L->bias = st.lupa_bias;
            out.push_back(L);
        }
    }
    return out;
}

// pages for blocks [b_lo, b_hi) in every layer: the window's blocks older than lo - window go to disk first, then the
// coldest archived blocks give their pages up; a chunk larger than the margin archives more of the window below lo
bool place(const std::vector<Layer*>& Ls, int64_t lo, int64_t b_lo, int64_t b_hi, const Drain& drain, bool& synced,
           std::string& err) {
    Archive& a = A();
    bool short_any = false;
    for (Layer* L : Ls) short_any |= (int64_t) L->free.size() < missing(*L, b_lo, b_hi);
    if (short_any) {
        if (!synced) {
            if (!drain(err)) return false;
            synced = true;
        }
        const int64_t lo_b = lo / a.page;
        const int64_t boundary = std::min(lo_b, std::max<int64_t>(0, lo - a.window) / a.page);
        if (!archive_to(boundary, err)) return false;
        int64_t extra = 0;
        for (Layer* L : Ls) {
            const int64_t avail = (int64_t) L->free.size() + count_clean(*L);
            extra = std::max(extra, missing(*L, b_lo, b_hi) - avail);
        }
        if (extra > 0 && !archive_to(std::min(lo_b, a.arch_hi + extra), err)) return false;
    }
    for (Layer* L : Ls) {
        const int64_t need = missing(*L, b_lo, b_hi);
        if (need == 0) continue;
        if ((int64_t) L->free.size() < need) {
            const std::vector<int32_t> cand = clean_candidates(*L, nullptr, need - (int64_t) L->free.size());
            for (int32_t b : cand) give_up(*L, b);
        }
        if ((int64_t) L->free.size() < need) {
            err = "K/V archive: the ring of " + std::to_string(a.ring) + " pages cannot hold " + std::to_string(need) +
                  " more blocks";
            return false;
        }
        for (int64_t b = b_lo; b < b_hi; ++b)
            if (L->phys_of[(size_t) b] < 0) take(*L, b);
    }
    return true;
}

constexpr int64_t kZoneCells = 16384;          // the most cells a conversation's memory zone takes
constexpr int64_t kMinPartCells = 4096;        // a conversation shorter than this is not kept as a part
constexpr int64_t kPartsSearched = 262144;     // the newest parts' blocks the magnifier searches (~1M positions)
constexpr uint64_t kPartsDiskBytes = 20ull << 30;   // the parts on disk at most (the oldest go first)
constexpr int64_t kScoreRows = 32768;          // part blocks a scoring pass takes
constexpr int64_t kProbeRows = 64;
constexpr int64_t kRowTop = 512;               // blocks a probe row picks among the parts (as its own selection does)

std::string parts_dir() { return (std::filesystem::path(A().dir) / "parts").string(); }

// an indexer key's RoPE at `pos` removed, in place (NEOX pairs over the first n_rot dimensions)
void unrope_row(float* x, int64_t pos, int n_rot) {
    const int half = n_rot / 2;
    const double base = basalt::kernels::qsa_freq_base();
    for (int i = 0; i < half; ++i) {
        const double ang = -(double) pos * std::pow(base, -2.0 * (double) i / (double) n_rot);
        const double c = std::cos(ang), sn = std::sin(ang);
        const double x0 = x[i], x1 = x[i + half];
        x[i] = (float) (x0 * c - x1 * sn);
        x[i + half] = (float) (x0 * sn + x1 * c);
    }
}

uint64_t file_size(const std::string& p) {
    std::error_code ec;
    const uintmax_t n = std::filesystem::file_size(p, ec);
    return ec ? 0 : (uint64_t) n;
}

// the searched set: the newest parts whose blocks fit kPartsSearched (their indexer keys read into RAM)
bool search_parts(std::string& err) {
    Archive& a = A();
    const size_t nl = a.order.size();
    a.pool.assign(nl, {});
    a.src_part.clear();
    a.src_block.clear();
    int64_t total = 0;
    size_t from = a.parts.size();
    while (from > 0 && total + (a.parts[from - 1].end - a.parts[from - 1].first) <= kPartsSearched) {
        --from;
        total += a.parts[from].end - a.parts[from].first;
    }
    for (size_t pi = from; pi < a.parts.size(); ++pi) {
        const Part& p = a.parts[pi];
        const int64_t n = p.end - p.first;
        // a part that cannot be read (a power cut, a full disk) is left out of the search, not an error of the request
        std::FILE* f = std::fopen(p.pool_path.c_str(), "rb");
        std::vector<std::vector<uint16_t>> rows(nl);
        bool ok = f != nullptr;
        for (size_t l = 0; l < nl && ok; ++l) {
            rows[l].resize((size_t) (n * a.idx_dim));
            ok = std::fread(rows[l].data(), 2, rows[l].size(), f) == rows[l].size();
        }
        if (f) std::fclose(f);
        if (!ok) {
            basalt::log::warn("basalt", "K/V archive: %s cannot be read in full: part %lld left out", p.pool_path.c_str(),
                              (long long) p.id);
            continue;
        }
        for (size_t l = 0; l < nl; ++l) a.pool[l].insert(a.pool[l].end(), rows[l].begin(), rows[l].end());
        for (int64_t b = p.first; b < p.end; ++b) {
            a.src_part.push_back((int32_t) pi);
            a.src_block.push_back((int32_t) b);
        }
    }
    for (Layer* L : a.order) L->part_heat.assign(a.src_part.size(), 0.0f);
    return true;
}

// the parts on disk (part-<id>.meta: "first end rec_bytes layers idx_dim"); the oldest go past the disk budget
bool scan_parts(std::string& err) {
    Archive& a = A();
    std::error_code ec;
    std::filesystem::create_directories(parts_dir(), ec);
    // the open record files first: Windows does not delete a file that is open
    for (Part& p : a.parts)
        if (p.rf) {
            std::fclose(p.rf);
            p.rf = nullptr;
        }
    // every part-<id>.* file counts against the disk budget, also those this run cannot read (another calibration,
    // a .kvtc or .pool whose .meta is missing): those are kept out of the search and go first
    struct Stem {
        int64_t id = 0;
        uint64_t bytes = 0;
        bool has_meta = false;   // without one the files are leftovers of a write that did not finish: deleted
        bool usable = false;     // this run's calibration and complete files: searched
        Part part;
    };
    std::map<int64_t, Stem> stems;
    for (const auto& e : std::filesystem::directory_iterator(parts_dir(), ec)) {
        const std::string name = e.path().filename().string();
        if (name.rfind("part-", 0) != 0) continue;
        const int64_t id = std::atoll(name.c_str() + 5);
        if (id <= 0) continue;
        Stem& s = stems[id];
        s.id = id;
        s.bytes += file_size(e.path().string());
    }
    for (auto& [id, s] : stems) {
        a.next_id = std::max(a.next_id, id + 1);
        const std::filesystem::path stem = std::filesystem::path(parts_dir()) / ("part-" + std::to_string(id));
        long long first = 0, end = 0, rec = 0, layers = 0, dim = 0;
        std::FILE* f = std::fopen((stem.string() + ".meta").c_str(), "r");
        s.has_meta = f != nullptr;
        const bool ok = f && std::fscanf(f, "%lld %lld %lld %lld %lld", &first, &end, &rec, &layers, &dim) == 5;
        if (f) std::fclose(f);
        if (!ok || rec != a.codec.record_bytes() || layers != (long long) a.order.size() || dim != a.idx_dim || end <= first)
            continue;
        Part& p = s.part;
        p.id = id;
        p.first = first;
        p.end = end;
        p.rec_path = stem.string() + ".kvtc";
        p.pool_path = stem.string() + ".pool";
        p.bytes = s.bytes;
        // the records sit at their blocks' own offsets: a shorter file was cut by a power cut or a full disk
        s.usable = file_size(p.rec_path) >= (uint64_t) end * (uint64_t) rec &&
                   file_size(p.pool_path) >= (uint64_t) (end - first) * (uint64_t) dim * 2 * (uint64_t) layers;
    }
    uint64_t bytes = 0;
    for (const auto& [id, s] : stems) bytes += s.bytes;
    auto remove_stem = [&](const Stem& s) {
        bool gone = true;
        for (const char* ext : {".kvtc", ".pool", ".meta"}) {
            const std::filesystem::path f = std::filesystem::path(parts_dir()) / ("part-" + std::to_string(s.id) + ext);
            if (std::filesystem::exists(f, ec) && !std::filesystem::remove(f, ec)) gone = false;
        }
        if (gone) bytes -= std::min(bytes, s.bytes);
        else basalt::log::warn("basalt", "K/V archive: part %lld could not be deleted (%s)", (long long) s.id, ec.message().c_str());
    };
    // over the budget, in id order: first what this run cannot search (another calibration, cut files), then the oldest
    std::vector<const Stem*> order;
    for (const auto& [id, s] : stems)
        if (!s.has_meta) remove_stem(s);
        else if (!s.usable) order.push_back(&s);
    for (const auto& [id, s] : stems)
        if (s.usable) order.push_back(&s);
    std::vector<Part> found;
    for (const Stem* s : order) {
        if (bytes > kPartsDiskBytes) {
            remove_stem(*s);
            continue;
        }
        if (s->usable) found.push_back(s->part);
    }
    a.parts.clear();
    for (Part& p : found) {
        p.rf = std::fopen(p.rec_path.c_str(), "rb");
        if (p.rf == nullptr) {
            basalt::log::warn("basalt", "K/V archive: %s cannot be opened: part %lld left out", p.rec_path.c_str(),
                              (long long) p.id);
            continue;
        }
        a.parts.push_back(p);
    }
    return search_parts(err);
}

}  // namespace

void configure(int64_t window_cells, int64_t magnifier_cells, int64_t page_cells, const std::string& dir,
               const std::string& codec) {
    Archive& a = A();
    a.window = std::max<int64_t>(window_cells, 0);
    if (a.window == 0) return;
    a.page = std::max<int64_t>(page_cells, 1);
    a.magnifier = std::max<int64_t>(magnifier_cells, 0) / a.page;
    a.ring = (a.window + kMarginCells) / a.page + a.magnifier + (codec.empty() ? 0 : kZoneCells / a.page);
    a.codec_path = codec;
    std::error_code ec;
    std::filesystem::path d = dir.empty() ? std::filesystem::temp_directory_path(ec) / "basalt-kv-archive"
                                          : std::filesystem::path(dir);
    std::filesystem::create_directories(d, ec);
    a.dir = d.string();
    basalt::log::info("basalt", "K/V archive: %lld cells per layer in VRAM (ring of %lld pages: window %lld, magnifier "
                      "%lld blocks), the rest in %s%s", (long long) (a.ring * a.page), (long long) a.ring,
                      (long long) a.window, (long long) a.magnifier, a.dir.c_str(),
                      codec.empty() ? " as q4_0 pages" : (", coded with " + codec).c_str());
}

bool on() { return A().window > 0; }
int64_t ring_pages() { return A().ring; }
int64_t magnifier_blocks() { return A().magnifier; }

bool add_layer(const QsaState& st, const std::vector<std::pair<uint8_t*, uint64_t>>& arrays, int64_t mul,
               int64_t n_pages, int idx_dim, int n_rot, std::string& err) {
    Archive& a = A();
    a.idx_dim = idx_dim;
    a.n_rot = n_rot;
    if (arrays.empty() || (int) arrays.size() > basalt::kernels::KvPages::kMax) {
        err = "K/V archive: unexpected pool arrays";
        return false;
    }
    if (!a.codec_path.empty() && !a.coded) {
        // the codec reads q4_0 pages (two arrays, K and V, of 2 heads x 4 cells x 144 bytes)
        if (arrays.size() != 2 || arrays[0].second != 1152 || arrays[1].second != 1152) {
            err = "K/V archive: --kv-archive-codec needs --kv q4_0";
            return false;
        }
        if (!a.codec.load(a.codec_path, 0, err)) return false;
        a.coded = true;
        a.recs.assign((size_t) (kvtc::Codec::kBatch * a.codec.record_bytes()), 0);
        a.zrecs.assign((size_t) (kvtc::Codec::kBatch * a.codec.record_bytes()), 0);
        // the parts' scoring scratch (allocated while the session is built)
        if (cudaMalloc((void**) &a.d_half, (size_t) (kScoreRows * idx_dim) * 2) != cudaSuccess ||
            cudaMalloc((void**) &a.d_pooled, (size_t) ((kScoreRows + 2) * idx_dim) * 4) != cudaSuccess ||
            cudaMalloc((void**) &a.d_scores, (size_t) (kProbeRows * (kScoreRows + 2)) * 4) != cudaSuccess ||
            cudaMalloc((void**) &a.d_steps, (size_t) (kProbeRows * basalt::kernels::kStepCount) * 4) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "K/V archive: no room for the parts' scratch";
            return false;
        }
        a.cpath = (std::filesystem::path(a.dir) / "kv-archive.kvtc").string();
        a.cf = std::fopen(a.cpath.c_str(), "w+b");
        if (a.cf == nullptr) {
            err = "K/V archive: cannot create " + a.cpath;
            return false;
        }
        basalt::log::info("basalt", "K/V archive: KVTC records of %lld bytes a block (q4_0 pages: 23040 for 10 layers)",
                          (long long) a.codec.record_bytes());
    }
    Layer L;
    L.index = (int) a.layers.size();
    for (const auto& [base, pb] : arrays) {
        if (pb % 16 != 0) {
            err = "K/V archive: a page of " + std::to_string(pb) + " bytes is not a multiple of 16";
            return false;
        }
        L.pages.base[L.pages.n] = base;
        L.pages.pb[L.pages.n] = pb;
        ++L.pages.n;
        L.pages.rec += pb;
    }
    L.pages.mul = (uint64_t) std::max<int64_t>(mul, 1);
    if (!staging(L.pages.rec, n_pages, err)) return false;
    L.n_pages = n_pages;
    L.table = st.page_table;
    L.bias = st.lupa_bias;
    L.heat_key = st.lupa_bias;
    L.cos_tab = st.cos_tab;
    L.sin_tab = st.sin_tab;
    L.pooled = st.idx_pooled;
    L.phys_of.assign((size_t) n_pages, -1);
    L.logical_of.assign((size_t) a.ring, -1);
    reset(L);
    L.dirty_lo = INT64_MAX;
    L.dirty_hi = -1;   // the state's table starts as this (qsa_state_init)
    if (!a.coded) {
        L.path = (std::filesystem::path(a.dir) / ("kv-archive-L" + std::to_string(L.index) + ".bin")).string();
        L.f = std::fopen(L.path.c_str(), "w+b");
        if (L.f == nullptr) {
            err = "K/V archive: cannot create " + L.path;
            return false;
        }
    }
    auto it = a.layers.emplace(&st, std::move(L)).first;
    a.order.push_back(&it->second);
    return true;
}

bool prepare(SessionState& s, int64_t lo, int64_t hi, const Drain& drain, std::string& err) {
    Archive& a = A();
    if (!on() || hi <= lo) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<Layer*> Ls = layers_of(s);
    if (Ls.empty()) return true;
    if (a.coded && (Ls.size() != a.order.size() || (int) a.order.size() != a.codec.layers())) {
        err = "K/V archive: the codec's " + std::to_string(a.codec.layers()) + " layers are not this session's " +
              std::to_string(Ls.size());
        return false;
    }
    const int64_t n_pages = Ls[0]->n_pages;
    const int64_t b_lo = std::min(lo / a.page, n_pages), b_hi = std::min((hi + a.page - 1) / a.page, n_pages);
    const int64_t w0 = a.written;
    bool synced = false;
    if (lo == 0) {
        for (Layer* L : Ls) reset(*L);
        a.zone = 0;
        a.arch_hi = 0;
    } else if (lo < a.end && b_lo < a.arch_hi) {
        // the sequence goes on from lo, inside the archive: what is on disk from lo's block on is stale, and the window
        // below lo comes back from disk (lo's own block keeps its first cells)
        if (!drain(err)) return false;
        synced = true;
        const int64_t keep_from = std::min(a.arch_hi, std::max<int64_t>(a.zone * a.page, lo - a.window) / a.page);
        const int64_t top = std::min(a.arch_hi, lo % a.page != 0 ? b_lo + 1 : b_lo);
        int64_t new_arch = keep_from;
        std::vector<uint8_t> keep((size_t) n_pages, 0);
        for (int64_t b = keep_from; b < top; ++b) keep[(size_t) b] = 1;
        for (Layer* L : Ls) {
            for (int64_t b = top; b < a.arch_hi; ++b) give_up(*L, b);   // stale copies
            std::vector<int32_t> back;
            for (int64_t b = top - 1; b >= keep_from; --b)   // the newest first, should the ring have less room
                if (L->phys_of[(size_t) b] < 0) back.push_back((int32_t) b);
            if ((int64_t) L->free.size() < (int64_t) back.size()) {
                const std::vector<int32_t> cand = clean_candidates(*L, &keep, (int64_t) (back.size() - L->free.size()));
                for (int32_t b : cand) give_up(*L, b);
            }
            if (L->free.size() < back.size()) back.resize(L->free.size());
            std::sort(back.begin(), back.end());
            std::vector<int32_t> phys(back.size());
            for (size_t i = 0; i < back.size(); ++i) {
                phys[i] = L->free.back();
                L->free.pop_back();
            }
            if (!read_blocks(*L, back, phys, err)) return false;
            for (size_t i = 0; i < back.size(); ++i) {
                L->phys_of[(size_t) back[i]] = phys[i];
                L->logical_of[(size_t) phys[i]] = back[i];
                touch(*L, back[i]);
            }
            int64_t h = top;   // the resident run below lo
            while (h > keep_from && L->phys_of[(size_t) (h - 1)] >= 0) --h;
            new_arch = std::max(new_arch, h);
        }
        a.arch_hi = new_arch;
    }
    if (!place(Ls, lo, b_lo, b_hi, drain, synced, err)) return false;
    for (Layer* L : Ls)
        if (!upload(*L, err)) return false;
    a.end = hi;
    if (a.written > w0)
        basalt::log::info("basalt", "K/V archive: %lld blocks went to disk before positions [%lld, %lld) (%.0f ms); "
                          "blocks below %lld are archived", (long long) (a.written - w0), (long long) lo, (long long) hi,
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                          (long long) a.arch_hi);
    return true;
}

bool ensure(SessionState& s, int64_t hi, const Drain& drain, std::string& err) {
    Archive& a = A();
    if (!on() || hi <= a.end || hi > a.end + 4096) return true;
    const std::vector<Layer*> Ls = layers_of(s);
    if (Ls.empty()) return true;
    const int64_t n_pages = Ls[0]->n_pages, lo = a.end, to = hi + kAheadCells;
    const int64_t b_lo = std::min(lo / a.page, n_pages), b_hi = std::min((to + a.page - 1) / a.page, n_pages);
    bool synced = false;
    if (!place(Ls, lo, b_lo, b_hi, drain, synced, err)) return false;
    for (Layer* L : Ls)
        if (!upload(*L, err)) return false;
    a.end = to;
    return true;
}

int64_t archived(const QsaState& st) { return find(st) ? A().arch_hi : 0; }

bool magnify(const QsaState& st, const int32_t* blocks, int64_t n, std::string& err) {
    Layer* L = find(st);
    if (L == nullptr || n <= 0) return true;
    if (L->bias == nullptr) L->bias = st.lupa_bias;
    std::vector<uint8_t> want((size_t) L->n_pages, 0);
    std::vector<int32_t> miss;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t b = blocks[i];
        if (b < 0 || b >= A().arch_hi) continue;
        want[(size_t) b] = 1;
        if (L->phys_of[(size_t) b] < 0) miss.push_back(b);
    }
    if (!miss.empty() && L->free.size() < miss.size()) {
        const std::vector<int32_t> cand = clean_candidates(*L, &want, (int64_t) (miss.size() - L->free.size()));
        for (int32_t b : cand) give_up(*L, b);
    }
    // the most wanted first, if the ring has less room than the choice
    if (L->free.size() < miss.size()) miss.resize(L->free.size());
    std::sort(miss.begin(), miss.end());
    std::vector<int32_t> phys(miss.size());
    for (size_t i = 0; i < miss.size(); ++i) {
        phys[i] = L->free.back();
        L->free.pop_back();
    }
    if (!read_blocks(*L, miss, phys, err)) return false;
    for (size_t i = 0; i < miss.size(); ++i) {
        L->phys_of[(size_t) miss[i]] = phys[i];
        L->logical_of[(size_t) phys[i]] = miss[i];
        touch(*L, miss[i]);
    }
    return upload(*L, err);
}

int64_t zone_max() { return on() && !A().codec_path.empty() ? kZoneCells : 0; }
int64_t zone_blocks() { return A().zone; }

void enable_parts() {
    Archive& a = A();
    if (!a.coded || a.parts_on) return;
    std::string err;
    if (!scan_parts(err)) {
        basalt::log::warn("basalt", "%s: no parts", err.c_str());
        a.parts.clear();
        return;
    }
    a.parts_on = true;
    a.skip_part = true;
    int64_t blocks = 0;
    for (const Part& p : a.parts) blocks += p.end - p.first;
    basalt::log::info("basalt", "K/V archive: %zu parts of earlier conversations on disk (%lld positions), %zu blocks "
                      "searched", a.parts.size(), (long long) (blocks * a.page), a.src_part.size());
}

// The conversation that ends as part-<id>: its window coded to the records (renamed from the live archive file), its
// indexer keys with RoPE removed beside it, then the meta that makes the part visible (written last). False with `why`
// when any step fails; the live archive file is open again either way.
static bool keep_part(int64_t first, int64_t end_b, int64_t& id, std::string& why) {
    Archive& a = A();
    if (!archive_to(end_b, why)) return false;
    const int64_t n = end_b - first;
    id = a.next_id++;
    const std::filesystem::path stem = std::filesystem::path(parts_dir()) / ("part-" + std::to_string(id));
    const std::string rec_path = stem.string() + ".kvtc", pool_path = stem.string() + ".pool";
    std::FILE* pf = std::fopen(pool_path.c_str(), "wb");
    if (pf == nullptr) {
        why = "cannot create " + pool_path;
        return false;
    }
    std::vector<float> rows((size_t) (n * a.idx_dim));
    std::vector<uint16_t> half(rows.size());
    bool ok = true;
    for (Layer* L : a.order) {
        ok = cudaMemcpyAsync(rows.data(), L->pooled + first * a.idx_dim, rows.size() * 4, cudaMemcpyDeviceToHost,
                             a.stream) == cudaSuccess &&
             cudaStreamSynchronize(a.stream) == cudaSuccess;
        if (!ok) break;
        for (int64_t i = 0; i < n; ++i) {
            float* r = rows.data() + i * a.idx_dim;
            unrope_row(r, (first + i) * a.page, a.n_rot);
            for (int d = 0; d < a.idx_dim; ++d) half[(size_t) (i * a.idx_dim + d)] = basalt::kernels::f16_from_f32(r[d]);
        }
        ok = std::fwrite(half.data(), 2, half.size(), pf) == half.size();
        if (!ok) break;
    }
    ok = (std::fclose(pf) == 0) && ok;
    if (!ok) {
        why = "writing " + pool_path + " failed";
        return false;
    }
    std::fclose(a.cf);
    a.cf = nullptr;
    std::error_code ec;
    std::filesystem::rename(a.cpath, rec_path, ec);
    a.cf = std::fopen(a.cpath.c_str(), "w+b");   // a fresh live file in both cases: the records were moved or kept
    if (ec || a.cf == nullptr) {
        why = "keeping the conversation as " + rec_path + " failed" + (ec ? " (" + ec.message() + ")" : "");
        return false;
    }
    std::FILE* mf = std::fopen((stem.string() + ".meta").c_str(), "w");
    ok = mf != nullptr && std::fprintf(mf, "%lld %lld %lld %zu %d\n", (long long) first, (long long) end_b,
                                       (long long) a.codec.record_bytes(), a.order.size(), a.idx_dim) > 0;
    ok = (mf == nullptr || std::fclose(mf) == 0) && ok;
    if (!ok) {
        why = "writing the meta of part " + std::to_string(id) + " failed";
        return false;
    }
    return scan_parts(why);
}

int64_t begin_conversation(SessionState& s, int64_t cells, const Drain& drain, std::string& err) {
    Archive& a = A();
    if (!on()) return 0;
    const std::vector<Layer*> Ls = layers_of(s);
    if (Ls.empty()) return 0;
    const int64_t first = a.zone;
    const int64_t end_b = std::min(cells / a.page, Ls[0]->n_pages);
    const bool keep = !a.skip_part;
    a.skip_part = false;
    if (keep && a.coded && a.parts_on && (end_b - first) * a.page >= kMinPartCells) {
        // the conversation that ends becomes a part: its window to the records, its indexer keys (RoPE removed) beside
        const auto t0 = std::chrono::steady_clock::now();
        if (std::getenv("BASALT_KVTC_DEBUG")) {
            int32_t lo = INT32_MAX, hi = -1;
            for (Layer* L : a.order)
                for (int64_t b = a.arch_hi; b < end_b; ++b) {
                    lo = std::min(lo, L->phys_of[(size_t) b]);
                    hi = std::max(hi, L->phys_of[(size_t) b]);
                }
            basalt::log::info("basalt", "K/V archive: part from %lld cells: blocks [%lld, %lld) to code, pages %d..%d of %lld",
                              (long long) cells, (long long) a.arch_hi, (long long) end_b, lo, hi, (long long) a.ring);
        }
        if (!drain(err)) return -1;
        // keeping the old conversation is best effort: when it fails the new one still starts, without that part
        std::string why;
        int64_t id = 0;
        const bool kept = keep_part(first, end_b, id, why);
        if (kept) {
            basalt::log::info("basalt", "K/V archive: the conversation of %lld positions became part %lld (%.0f ms); "
                              "%zu parts, %zu blocks searched", (long long) ((end_b - first) * a.page), (long long) id,
                              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                              a.parts.size(), a.src_part.size());
        } else {
            basalt::log::warn("basalt", "K/V archive: the conversation was not kept as a part: %s", why.c_str());
        }
    }
    // the new conversation: a zone as large as the searched parts allow
    a.end = 0;
    a.zone = a.coded && a.parts_on ? std::min<int64_t>(kZoneCells / a.page, (int64_t) a.src_part.size()) : 0;
    a.arch_hi = a.zone;
    for (Layer* L : Ls) {
        reset(*L);
        L->zone_src.assign((size_t) a.zone, -1);
        L->zone_half.assign((size_t) (a.zone * a.idx_dim), 0);
        if (!upload(*L, err)) return -1;
    }
    return a.zone * a.page;
}

bool zone_probe(const QsaState& st, const float* q, int64_t R, const basalt::kernels::QsaShapes& s, std::string& err) {
    Archive& a = A();
    Layer* L = find(st);
    const int64_t nS = (int64_t) a.src_part.size();
    if (L == nullptr || a.zone == 0 || nS == 0) return true;
    R = std::min(R, kProbeRows);
    const int dim = a.idx_dim;
    const std::vector<uint16_t>& pool = a.pool[(size_t) L->index];
    const int64_t nominal = a.zone * a.page / 2 / a.page * a.page;   // the parts are scored as if in mid-zone
    std::vector<std::vector<std::pair<float, int32_t>>> cand((size_t) R);
    std::vector<int32_t> steps((size_t) (R * basalt::kernels::kStepCount));
    for (int64_t i0 = 0; i0 < nS; i0 += kScoreRows) {
        const int64_t n = std::min(kScoreRows, nS - i0), stride = n + 2;
        for (int64_t r = 0; r < R; ++r) {
            int32_t* st4 = steps.data() + r * basalt::kernels::kStepCount;
            st4[basalt::kernels::kStepPos] = (int32_t) (n * a.page);
            st4[basalt::kernels::kStepNKv] = (int32_t) (n * a.page + 1);
            st4[basalt::kernels::kStepNBid] = (int32_t) n;
            st4[basalt::kernels::kStepWidth] = (int32_t) s.idx_top_k;
        }
        if (cudaMemcpyAsync(a.d_half, pool.data() + i0 * dim, (size_t) (n * dim) * 2, cudaMemcpyHostToDevice, a.stream) !=
                cudaSuccess ||
            cudaMemcpyAsync(a.d_steps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice, a.stream) != cudaSuccess ||
            cudaMemsetAsync(a.d_pooled + n * dim, 0, (size_t) (2 * dim) * 4, a.stream) != cudaSuccess)
            break;
        basalt::kernels::kvtc_pooled_rope(a.d_half, n, dim, a.n_rot, L->cos_tab, L->sin_tab, nominal, 0, a.d_pooled, a.stream);
        basalt::kernels::qsa_block_scores(a.d_pooled, a.d_pooled + (n + 1) * dim, q, a.d_steps, R, stride, s, a.d_scores,
                                          a.stream, n + 1);
        a.h_scores.resize((size_t) (R * stride));
        if (cudaMemcpyAsync(a.h_scores.data(), a.d_scores, a.h_scores.size() * 4, cudaMemcpyDeviceToHost, a.stream) !=
                cudaSuccess ||
            cudaStreamSynchronize(a.stream) != cudaSuccess)
            break;
        for (int64_t r = 0; r < R; ++r) {
            auto& c = cand[(size_t) r];
            const float* sc = a.h_scores.data() + r * stride;
            for (int64_t j = 0; j < n; ++j) c.emplace_back(sc[j], (int32_t) (i0 + j));
            if ((int64_t) c.size() > 2 * kRowTop) {
                std::nth_element(c.begin(), c.begin() + kRowTop, c.end(), std::greater<>());
                c.resize((size_t) kRowTop);
            }
        }
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = std::string("K/V archive: scoring the parts failed: ") + cudaGetErrorString(e);
        return false;
    }
    // heat: the earlier probes' share halved, this probe's rows' picks added
    for (float& h : L->part_heat) h *= 0.5f;
    for (auto& c : cand) {
        if ((int64_t) c.size() > kRowTop) {
            std::nth_element(c.begin(), c.begin() + kRowTop, c.end(), std::greater<>());
            c.resize((size_t) kRowTop);
        }
        for (const auto& pick : c) L->part_heat[(size_t) pick.second] += 1.0f / (float) R;
    }
    std::vector<int32_t> order((size_t) nS);
    for (int64_t g = 0; g < nS; ++g) order[(size_t) g] = (int32_t) g;
    const int64_t Z = a.zone;
    std::partial_sort(order.begin(), order.begin() + Z, order.end(), [&](int32_t x, int32_t y) {
        if (L->part_heat[(size_t) x] != L->part_heat[(size_t) y]) return L->part_heat[(size_t) x] > L->part_heat[(size_t) y];
        return x > y;   // the newer part block
    });
    std::vector<uint8_t> want((size_t) nS, 0), held((size_t) nS, 0);
    for (int64_t i = 0; i < Z; ++i) want[(size_t) order[(size_t) i]] = 1;
    std::vector<int32_t> free_slots, incoming;
    for (int64_t z = 0; z < Z; ++z) {
        const int32_t g = L->zone_src[(size_t) z];
        if (g >= 0 && want[(size_t) g]) held[(size_t) g] = 1;
        else free_slots.push_back((int32_t) z);
    }
    for (int64_t i = 0; i < Z; ++i)
        if (!held[(size_t) order[(size_t) i]]) incoming.push_back(order[(size_t) i]);
    const int64_t rec = a.codec.record_bytes();
    for (size_t at = 0; at < incoming.size(); at += (size_t) kvtc::Codec::kBatch) {
        const size_t m = std::min<size_t>((size_t) kvtc::Codec::kBatch, incoming.size() - at);
        std::vector<int32_t> slots(m), phys(m);
        for (size_t i = 0; i < m; ++i) {
            const int32_t g = incoming[at + i];
            const Part& p = a.parts[(size_t) a.src_part[(size_t) g]];
            if (p.rf == nullptr || seek(p.rf, (int64_t) a.src_block[(size_t) g] * rec) != 0 ||
                std::fread(a.zrecs.data() + i * rec, 1, (size_t) rec, p.rf) != (size_t) rec) {
                err = "K/V archive: reading " + p.rec_path + " failed";
                return false;
            }
            slots[i] = free_slots[at + i];
            phys[i] = L->phys_of[(size_t) slots[i]];
            L->zone_src[(size_t) slots[i]] = g;
            std::copy(pool.begin() + (int64_t) g * dim, pool.begin() + ((int64_t) g + 1) * dim,
                      L->zone_half.begin() + (int64_t) slots[i] * dim);
        }
        if (!a.codec.decompress(pools_of(0), pools_of(1), L->index, slots.data(), phys.data(), (int64_t) m, L->cos_tab,
                                L->sin_tab, a.zrecs.data(), a.stream, err))
            return false;
    }
    if (!incoming.empty()) {
        // the zone's indexer keys, each rotated to its slot's position
        if (cudaMemcpyAsync(a.d_half, L->zone_half.data(), L->zone_half.size() * 2, cudaMemcpyHostToDevice, a.stream) !=
            cudaSuccess) {
            err = std::string("K/V archive: uploading the zone's keys failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        basalt::kernels::kvtc_pooled_rope(a.d_half, Z, dim, a.n_rot, L->cos_tab, L->sin_tab, 0, a.page, L->pooled,
                                          a.stream);
        if (cudaStreamSynchronize(a.stream) != cudaSuccess) {
            err = std::string("K/V archive: filling the zone failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        L->loaded += (int64_t) incoming.size();
    }
    return true;
}

}  // namespace basalt::core::kv_archive
