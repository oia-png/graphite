// src/models/qwen4exp/decode/kv_tiers.cpp - see include/basalt/models/qwen4exp/decode/kv_tiers.hpp.
#include "basalt/models/qwen4exp/decode/kv_tiers.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"
#include "basalt/core/kv_tiers/follow_choice.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <vector>

namespace basalt::core::qsa_tiers {
namespace {

// probe rows a prompt chunk (--exp kv_probe_rows=N), and the archived blocks each of them is sure to get back
// (--exp kv_row_best=N, 0: the common vote alone): the vote alone loses what one row of many looks for
int64_t probe_rows() {
    static const int64_t n = std::clamp<int64_t>((int64_t) basalt::core::exp_flag("kv_probe_rows", 64), 1, 256);
    return n;
}
constexpr int64_t kZoneRowStep = 2;   // rows between two that choose the memory zone at the end of a read
constexpr int64_t kScoreRows = 8;     // rows a call of the parts' scoring: they share the reads of the keys
int64_t row_best() {
    static const int64_t n = std::clamp<int64_t>((int64_t) basalt::core::exp_flag("kv_row_best", 16), 0, 128);
    return n;
}

// the probe's device rows (allocated while the session is built: a device allocation during a read may wait for the
// whole device, and a verify window's stream can be waiting for the host)
struct Probe {
    float* q = nullptr;
    int32_t* steps = nullptr;
    int32_t* zsteps = nullptr;   // the zone's scoring rows
    int32_t* ids = nullptr;
    int64_t rows = 0, idxq = 0, cap = 0;
    std::vector<int32_t> h_ids, h_steps, h_best, h_rows, width, n_kv;
};

Probe& probe_buf() {
    static Probe p;
    return p;
}

bool probe_alloc(int64_t rows, int64_t idxq, int64_t cap) {
    Probe& P = probe_buf();
    if (P.rows >= rows && P.idxq >= idxq && P.cap >= cap) return true;
    cudaFree(P.q);
    cudaFree(P.steps);
    cudaFree(P.zsteps);
    cudaFree(P.ids);
    P = Probe{};
    if (cudaMalloc((void**) &P.q, (size_t) (rows * idxq) * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &P.steps, (size_t) (rows * basalt::kernels::kStepCount) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**) &P.zsteps, (size_t) (rows * basalt::kernels::kStepCount) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**) &P.ids, (size_t) (rows * cap) * sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    P.rows = rows;
    P.idxq = idxq;
    P.cap = cap;
    return true;
}

// The magnifier following an answer (--kv-magnifier-follow N): the scoring of its rows in every layer in turn, on the
// tiers' stream for it (kv_tiers::FollowScore).
struct FollowScratch {
    basalt::kernels::QsaShapes shapes;
    int64_t stride = 0, cap = 0, best_cells = 0;
    bool bf16 = false;           // the prompt path's first scorer runs here; one arithmetic for the whole run
    float* scores = nullptr;     // device [kRows][stride]
    int32_t* ids = nullptr;      // device [kRows][cap]
    int32_t* steps = nullptr;    // device: the rows' step records, then those of their best archived blocks
    int32_t* h_steps = nullptr;  // page-locked: the same
    struct Keys {
        const __half* dead = nullptr;
        int64_t stride = 0;
    };
    std::vector<Keys> layers;   // by tier layer
};
constexpr int64_t kFollowRows = kv_tiers::FollowRule::kRows;

FollowScratch& follow_scratch() {
    static FollowScratch f;
    return f;
}

bool follow_room(int64_t pages, const basalt::kernels::QsaShapes& s, const kv_tiers::FollowSpec& spec) {
    FollowScratch& F = follow_scratch();
    const size_t steps = (size_t) (2 * kFollowRows * basalt::kernels::kStepCount) * sizeof(int32_t);
    F.shapes = s;
    F.cap = spec.cap;
    F.best_cells = spec.best_cells;
    F.bf16 = basalt::kernels::qsa_block_scores_bf16_ready(s);
    if (F.ids == nullptr && (cudaMalloc((void**) &F.ids, (size_t) (kFollowRows * F.cap) * sizeof(int32_t)) != cudaSuccess ||
                             cudaMalloc((void**) &F.steps, steps) != cudaSuccess ||
                             cudaHostAlloc((void**) &F.h_steps, steps, cudaHostAllocDefault) != cudaSuccess))
        return false;
    if (F.stride >= pages + 1) return true;
    cudaFree(F.scores);
    F.scores = nullptr;
    F.stride = pages + 1;
    return cudaMalloc((void**) &F.scores, (size_t) (kFollowRows * F.stride) * sizeof(float)) == cudaSuccess;
}

int64_t follow_score(const kv_tiers::FollowAsk& a, std::string& err) {
    namespace k = basalt::kernels;
    FollowScratch& F = follow_scratch();
    const cudaStream_t cs = (cudaStream_t) a.stream;
    const int64_t R = a.rows, cells = F.shapes.idx_block, seen = a.first + R;   // the last row sees `seen` cells
    const int64_t active = std::min(F.stride, seen / cells + 1), arch = std::min(a.archived, active);
    const bool best = F.best_cells > 0 && F.best_cells <= F.cap && arch * cells > F.best_cells;
    int32_t* const bsteps = F.steps + kFollowRows * k::kStepCount;
    if (a.index == 0) {
        const auto step = [&F](int64_t at, int64_t n_kv, int64_t n_bid, int64_t width) {
            int32_t* s = F.h_steps + at * k::kStepCount;
            std::fill_n(s, (size_t) k::kStepCount, 0);
            s[k::kStepPos] = (int32_t) (n_kv - 1);
            s[k::kStepNKv] = (int32_t) n_kv;
            s[k::kStepNBid] = (int32_t) n_bid;
            s[k::kStepWidth] = (int32_t) width;
        };
        for (int64_t r = 0; r < R; ++r) {
            const int64_t n_kv = a.first + r + 1;
            step(r, n_kv, n_kv / cells, k::qsa_selection_width(n_kv, F.shapes));
            step(kFollowRows + r, std::max<int64_t>(arch, 1) * cells, std::max<int64_t>(arch, 1) - 1, F.best_cells);
        }
        if (cudaMemcpyAsync(F.steps, F.h_steps, (size_t) (2 * kFollowRows * k::kStepCount) * 4, cudaMemcpyHostToDevice, cs) !=
            cudaSuccess) {
            err = "magnifier: the answer's rows could not be described to the card";
            return -1;
        }
    }
    for (int64_t r = 0; r < R; ++r) {
        a.n_kv[r] = (int32_t) (a.first + r + 1);
        a.width[r] = (int32_t) k::qsa_selection_width(a.first + r + 1, F.shapes);
    }
    // every block scored, archived ones too: no block table
    const FollowScratch::Keys& key = F.layers[(size_t) a.layer];
    if (!(F.bf16 && k::qsa_block_scores_bf16(a.keys, key.stride, key.dead, a.q, F.steps, R, F.stride, F.shapes, F.scores,
                                             a.stream, active)) &&
        !k::qsa_block_scores_tc(a.keys, key.stride, key.dead, a.q, F.steps, R, F.stride, F.shapes, F.scores, a.stream, active))
        k::qsa_block_scores(a.keys, key.stride, key.dead, a.q, F.steps, R, F.stride, F.shapes, F.scores, a.stream, active);
    k::qsa_block_topk(F.scores, F.steps, R, F.stride, F.cap, F.shapes, F.ids, a.stream, active);
    bool ok = cudaMemcpyAsync(a.ids, F.ids, (size_t) (R * F.cap) * 4, cudaMemcpyDeviceToHost, cs) == cudaSuccess;
    if (ok && best) {   // each row's few best archived blocks, from the same scores (choose_own)
        k::qsa_block_topk(F.scores, bsteps, R, F.stride, F.cap, F.shapes, F.ids, a.stream, arch);
        ok = cudaMemcpy2DAsync(a.best, (size_t) F.best_cells * 4, F.ids, (size_t) F.cap * 4, (size_t) F.best_cells * 4,
                               (size_t) R, cudaMemcpyDeviceToHost, cs) == cudaSuccess;
    }
    if (!ok) {
        err = "magnifier: the answer's selections could not be read";
        return -1;
    }
    return best ? F.best_cells : 0;
}

// the session's layers on the tiers, in QSA order
std::vector<int> layers_of(SessionState& s) {
    std::vector<int> out;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        const QsaState& st = s.qsa_states[s.qsa_ord0 + j];
        if (st.tier_layer >= 0) out.push_back(st.tier_layer);
    }
    return out;
}

}  // namespace

kv_tiers::Tiers& tiers() {
    static kv_tiers::Tiers t;
    return t;
}

void configure(int64_t window_cells, int64_t magnifier_cells, int64_t page_cells, const std::string& dir,
               const std::string& codec, int64_t memory_cells, bool exact, bool parts, int64_t follow_every) {
    kv_tiers::Config c;
    c.window_cells = window_cells;
    c.magnifier_cells = magnifier_cells;
    c.block_cells = page_cells;
    c.dir = dir;
    c.codec = codec;
    c.memory_cells = memory_cells;
    c.parts = parts;
    c.exact = exact;
    c.follow_every = follow_every;
    tiers().configure(c);
}

bool on() { return tiers().on(); }
int64_t ring_pages() { return tiers().ring_slots(); }
int64_t ring_blocks() { return tiers().ring_blocks(); }
bool prompt_reads_packed() { return tiers().prompt_reads_packed(); }

bool prompt_union(const QsaState& st, const int32_t* ids, const int32_t* steps, int64_t rows, int64_t cap, void* stream,
                  bool or_hide, bool& fits, bool& reselect, std::string& err) {
    // the reserved slots are the ring's last ones: decoded into only when the ring's arena reaches them (a context
    // shorter than the ring has fewer pages) and every slot of it is backed; else the chunk hides its packed blocks
    const KvArena* ring = st.kv_group;
    const bool room = ring != nullptr && ring->page_cells() > 0 &&
                      ring->max_cells() / ring->page_cells() >= tiers().ring_slots() && ring->cells() >= ring->max_cells();
    const int64_t slots = room ? tiers().union_slots() : 0;
    return tiers().prompt_union(st.tier_layer, ids, steps, rows, cap, basalt::kernels::kStepCount,
                                basalt::kernels::kStepWidth, basalt::kernels::kStepNKv, slots, stream, or_hide, fits,
                                reselect, err);
}

void prompt_union_end(const QsaState& st, void* stream) { tiers().prompt_union_end(st.tier_layer, stream); }
void prompt_union_chunk(int64_t groups) { tiers().prompt_union_chunk(groups); }

bool attach(QsaState& st, const std::vector<std::pair<uint8_t*, uint64_t>>& arrays, int64_t pages,
            const basalt::kernels::QsaShapes& s, std::string& err) {
    if (s.page_size != s.idx_block) {
        err = "K/V archive: a page is not one indexer block";
        return false;
    }
    if (st.idx_pooled_stride != s.idx_dim) {   // the parts and the zone read and write a layer's keys contiguously
        err = "K/V archive: the layer's pooled keys are interleaved with other layers'";
        return false;
    }
    // the codec takes the rotation off a stored key and puts it back through the rope table: right for a plain
    // rotation, not for a scaled one (YaRN also scales the magnitude, which the reverse rotation does not undo)
    const auto& rs = basalt::kernels::rope_scaling();
    kv_tiers::LayerSpec spec;
    spec.table = st.page_table;
    spec.blocks = pages;
    spec.slot_mul = st.page_mul;
    spec.arrays = arrays;
    spec.nvfp4 = st.kv_fp4;
    spec.keys = st.idx_pooled;
    spec.key_dim = (int) s.idx_dim;
    spec.cos_tab = st.cos_tab;
    spec.sin_tab = st.sin_tab;
    spec.n_rot = (int) s.n_rot;
    spec.rope_base = rs.freq_base;
    spec.packed = true;   // the verify window's attention reads packed cells (decode/verify/record_qsa.cpp)
    spec.prompt_packed = true;   // the prompt path decodes the packed blocks it selects (prefill/qsa.cpp, prompt_union)
    // generous: an indexer query row is at most 4096 floats, a selection at most 8192 cells
    if (!probe_alloc(probe_rows(), 4096, 8192)) {
        err = "K/V archive: no room for the magnifier's buffers";
        return false;
    }
    const kv_tiers::FollowSpec fs{s.idx_n_head * s.idx_dim, s.idx_top_k + s.idx_block, row_best() * s.idx_block};
    tiers().follow(fs, follow_score);
    if (tiers().following() && !follow_room(pages, s, fs)) {
        (void) cudaGetLastError();
        err = "K/V archive: no room for scoring the answer's rows";
        return false;
    }
    const int id = tiers().add_layer(spec, err);
    if (id < 0) return false;
    std::vector<FollowScratch::Keys>& keys = follow_scratch().layers;
    if ((size_t) id >= keys.size()) keys.resize((size_t) id + 1);
    keys[(size_t) id] = {st.idx_dead, st.idx_pooled_stride};
    if (tiers().zone_max() > 0 && rs.type != basalt::kernels::RopeScalingType::None) {
        tiers().remove_layer(id);
        err = "K/V archive: --kv-archive-codec does not handle RoPE scaling yet (drop --rope-scaling, or the codec)";
        return false;
    }
    st.tier_layer = id;
    st.tier_blocks = st.page_table;   // the selection reads the hidden blocks from the page table
    return true;
}

void release(QsaState& st) {
    if (st.tier_layer >= 0) tiers().remove_layer(st.tier_layer);
    st.tier_layer = -1;
    st.tier_blocks = nullptr;
}

bool prepare(SessionState& s, int64_t lo, int64_t hi, const kv_tiers::Drain& drain, std::string& err,
             int64_t unwritten) {
    return tiers().prepare(layers_of(s), lo, hi, drain, err, unwritten);
}

int64_t read_chunk_max() { return tiers().read_chunk_max(); }
bool read_group_fits(int64_t chunk, int64_t group) { return tiers().read_group_fits(chunk, group); }

bool rewind_window(SessionState& s, int64_t lo, int64_t hi, const kv_tiers::Drain& drain, std::string& err) {
    return tiers().rewind_window(layers_of(s), lo, hi, drain, err);
}

kv_tiers::AnswerRows answer_rows(int tier_layer) { return tiers().answer_rows(tier_layer); }

bool following() { return tiers().following(); }

bool before_window(SessionState& s, const kv_tiers::NextWindow& w, std::string& err) {
    return tiers().before_window(layers_of(s), w, err);
}

int64_t zone_max() { return tiers().zone_max(); }
void read_is(kv_tiers::ReadOf of) { tiers().read_is(of); }
void enable_parts() { tiers().enable_parts(); }
void prompt_tokens(const int32_t* ids, int64_t n, int64_t from) { tiers().prompt_tokens(ids, n, from); }
bool begins_anew(const int32_t* ids, int64_t n, int64_t from) { return tiers().begins_anew(ids, n, from); }
void window_tokens(int64_t pos, const int32_t* ids, int64_t n) { tiers().window_tokens(pos, ids, n); }
void close() { tiers().close(); }

int64_t begin_conversation(SessionState& s, int64_t cells, const kv_tiers::Drain& drain, std::string& err) {
    return tiers().begin_conversation(layers_of(s), cells, drain, err);
}

bool keep_conversation(SessionState& s, int64_t cells, const kv_tiers::Drain& drain, std::string& err) {
    return tiers().keep_conversation(layers_of(s), cells, drain, err);
}

namespace {
// The own archive's choice from the R queries in the probe's buffer (P.q, their step rows in P.steps and on the host in
// `rows`): each row's selection over every block, archived ones included (no block table), and its few best archived
// blocks from the same scores.
bool choose_own(const QsaState& st, int64_t R, const int32_t* rows, float* scratch, int64_t max_blocks, int64_t cap,
                const basalt::kernels::QsaShapes& s, void* stream, int64_t p0, int64_t T, bool log, std::string& err) {
    namespace k = basalt::kernels;
    const cudaStream_t cs = (cudaStream_t) stream;
    Probe& P = probe_buf();
    const auto mt0 = std::chrono::steady_clock::now();
    const int64_t last_bid = rows[(size_t) ((R - 1) * k::kStepCount + k::kStepNBid)];
    const int64_t active = std::min(max_blocks, last_bid + 1);
    k::qsa_block_scores(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, P.q, P.steps, R, max_blocks, s, scratch, stream,
                        active);
    k::qsa_block_topk(scratch, P.steps, R, max_blocks, cap, s, P.ids, stream, active);
    P.h_ids.resize((size_t) (R * cap));
    if (cudaMemcpyAsync(P.h_ids.data(), P.ids, P.h_ids.size() * 4, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaStreamSynchronize(cs) != cudaSuccess) {
        err = "magnifier: the probe's selection could not be read";
        return false;
    }
    P.width.resize((size_t) R);
    P.n_kv.resize((size_t) R);
    for (int64_t i = 0; i < R; ++i) {
        const int32_t* sh = rows + i * k::kStepCount;
        P.width[(size_t) i] = sh[k::kStepWidth];
        P.n_kv[(size_t) i] = sh[k::kStepNKv];
    }
    // each row's few best archived blocks, from the same scores
    const int64_t arch = std::min(tiers().archived(), active), best_cells = row_best() * s.idx_block;
    const bool best = best_cells > 0 && best_cells <= cap && arch * s.idx_block > best_cells;
    if (best) {
        P.h_steps.assign((size_t) (R * k::kStepCount), 0);
        for (int64_t r = 0; r < R; ++r) {
            int32_t* sr = P.h_steps.data() + r * k::kStepCount;
            sr[k::kStepPos] = (int32_t) (arch * s.idx_block - 1);
            sr[k::kStepNKv] = (int32_t) (arch * s.idx_block);
            sr[k::kStepNBid] = (int32_t) (arch - 1);
            sr[k::kStepWidth] = (int32_t) best_cells;
        }
        P.h_best.resize((size_t) (R * best_cells));
        if (cudaMemcpyAsync(P.zsteps, P.h_steps.data(), P.h_steps.size() * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            err = "magnifier: the rows' settings could not be written";
            return false;
        }
        // the kernel wants a full selection's room a row and fills the width
        k::qsa_block_topk(scratch, P.zsteps, R, max_blocks, cap, s, P.ids, stream, arch);
        if (cudaMemcpy2DAsync(P.h_best.data(), (size_t) best_cells * 4, P.ids, (size_t) cap * 4, (size_t) best_cells * 4,
                              (size_t) R, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "magnifier: the rows' best blocks could not be read";
            return false;
        }
    }
    const double probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mt0).count();
    // one line per chunk: the first attention layer's numbers
    return tiers().magnify(st.tier_layer, P.h_ids.data(), R, cap, P.width.data(), P.n_kv.data(), p0, T, probe_ms,
                           log, err, best ? P.h_best.data() : nullptr, best_cells);
}
}  // namespace

bool ensure(SessionState& s, int64_t hi, const kv_tiers::Drain& drain, std::string& err) {
    return tiers().ensure(layers_of(s), hi, drain, err);
}

bool probe(const QsaState& st, int qsa_index, int64_t pos0, int64_t end, int64_t p0, int64_t T, const float* q_idx,
           int64_t idxq, const int32_t* steps_dev, const int32_t* steps_host, float* scratch, int64_t scratch_rows,
           int64_t max_blocks, int64_t cap, const basalt::kernels::QsaShapes& s, void* stream, std::string& err) {
    namespace k = basalt::kernels;
    if (st.tier_layer < 0 || T <= 0) return true;
    const kv_tiers::ProbeSchedule::Due due = tiers().probe_due(st.tier_layer, pos0, end, p0, T);
    if (!due.zone && !due.own) return true;
    const cudaStream_t cs = (cudaStream_t) stream;
    // the probe rows: R rows `step` apart, ending at the chunk's last row
    const int64_t R = std::max<int64_t>(1, std::min({probe_rows(), T, scratch_rows}));
    const auto step_of = [T](int64_t rows) { return rows > 1 ? std::max<int64_t>(1, (T - 1) / (rows - 1)) : 1; };
    Probe& P = probe_buf();
    if (P.rows < R || P.idxq < idxq || P.cap < cap) {
        err = "magnifier: the probe's buffers are too small";
        return false;
    }
    const auto gather = [&](int64_t rows, int64_t apart) {
        const int64_t from = (T - 1) - (rows - 1) * apart;
        if (cudaMemcpy2DAsync(P.q, (size_t) idxq * 4, q_idx + from * idxq, (size_t) (apart * idxq) * 4, (size_t) idxq * 4,
                              (size_t) rows, cudaMemcpyDeviceToDevice, cs) == cudaSuccess &&
            cudaMemcpy2DAsync(P.steps, (size_t) k::kStepCount * 4, steps_dev + from * k::kStepCount,
                              (size_t) (apart * k::kStepCount) * 4, (size_t) k::kStepCount * 4, (size_t) rows,
                              cudaMemcpyDeviceToDevice, cs) == cudaSuccess)
            return true;
        err = "magnifier: the probe rows could not be gathered";
        return false;
    };
    if (due.zone) {
        // the memory zone at a read's end is the question's: its rows are the last ones, not a document's or a recalled
        // page's before it
        const int64_t Z = std::min(R, kv_tiers::Tiers::kZoneRows), step = step_of(Z);
        if (!gather(Z, p0 + T >= end ? std::min(step, kZoneRowStep) : step)) return false;
        if (const cudaError_t e = cudaStreamSynchronize(cs); e != cudaSuccess) {
            err = std::string("magnifier: the prompt path failed before the zone: ") + cudaGetErrorString(e);
            return false;
        }
        // the indexer's scores of the parts' block keys: the rows over n blocks, the tail and spare keys zero
        const int64_t page = s.idx_block;
        int64_t stepped = -1;   // the blocks a pass has by the step rows on the card
        const kv_tiers::ScoreKeys score = [&](const __half* keys, int64_t n, int64_t rows, float* scores, int64_t stride,
                                              void* zs, std::string& e) {
            if (n != stepped) {
                P.h_steps.assign((size_t) (rows * k::kStepCount), 0);
                for (int64_t r = 0; r < rows; ++r) {
                    int32_t* st4 = P.h_steps.data() + r * k::kStepCount;
                    st4[k::kStepPos] = (int32_t) (n * page);
                    st4[k::kStepNKv] = (int32_t) (n * page + 1);
                    st4[k::kStepNBid] = (int32_t) n;
                    st4[k::kStepWidth] = (int32_t) s.idx_top_k;
                }
                if (cudaMemcpyAsync(P.zsteps, P.h_steps.data(), P.h_steps.size() * 4, cudaMemcpyHostToDevice,
                                    (cudaStream_t) zs) != cudaSuccess) {
                    e = "K/V archive: the zone's step rows could not be written";
                    return false;
                }
                stepped = n;
            }
            for (int64_t r = 0; r < rows; r += kScoreRows)
                k::qsa_block_scores(keys, s.idx_dim, keys + (n + 1) * s.idx_dim, P.q + r * idxq, P.zsteps + r * k::kStepCount,
                                    std::min(kScoreRows, rows - r), stride, s, scores + r * stride, zs);
            return true;
        };
        if (!tiers().zone_probe(st.tier_layer, Z, score, err)) {
            if (err.empty()) err = std::string("magnifier: the zone failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (!due.own) return true;
    const int64_t step = step_of(R), t0 = (T - 1) - (R - 1) * step;
    if (!gather(R, step)) return false;
    P.h_rows.resize((size_t) (R * k::kStepCount));
    for (int64_t i = 0; i < R; ++i)
        std::copy_n(steps_host + (size_t) ((t0 + i * step) * k::kStepCount), (size_t) k::kStepCount,
                    P.h_rows.data() + i * k::kStepCount);
    return choose_own(st, R, P.h_rows.data(), scratch, max_blocks, cap, s, stream, p0, T, qsa_index == 0, err);
}

}  // namespace basalt::core::qsa_tiers
