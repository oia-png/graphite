// src/models/qwen4exp/decode/kv_tiers.cpp - see include/basalt/models/qwen4exp/decode/kv_tiers.hpp.
#include "basalt/models/qwen4exp/decode/kv_tiers.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <vector>

namespace basalt::core::qsa_tiers {
namespace {

constexpr int64_t kProbeRows = 64;   // probe rows a prompt chunk

// the probe's device rows (allocated while the session is built: a device allocation during a read may wait for the
// whole device, and a verify window's stream can be waiting for the host)
struct Probe {
    float* q = nullptr;
    int32_t* steps = nullptr;
    int32_t* zsteps = nullptr;   // the zone's scoring rows
    int32_t* ids = nullptr;
    int64_t rows = 0, idxq = 0, cap = 0;
    std::vector<int32_t> h_ids, h_steps, width, n_kv;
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
               const std::string& codec, int64_t memory_cells, bool exact) {
    kv_tiers::Config c;
    c.window_cells = window_cells;
    c.magnifier_cells = magnifier_cells;
    c.block_cells = page_cells;
    c.dir = dir;
    c.codec = codec;
    c.memory_cells = memory_cells;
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
    if (!probe_alloc(kProbeRows, 4096, 8192)) {
        err = "K/V archive: no room for the magnifier's buffers";
        return false;
    }
    const int id = tiers().add_layer(spec, err);
    if (id < 0) return false;
    if (tiers().zone_max() > 0 && rs.type != basalt::kernels::RopeScalingType::None) {
        tiers().remove_layer(id);
        err = "K/V archive: --kv-archive-codec does not handle RoPE scaling yet (drop --rope-scaling, or the codec)";
    c.exact = exact;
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

bool ensure(SessionState& s, int64_t hi, const kv_tiers::Drain& drain, std::string& err) {
    return tiers().ensure(layers_of(s), hi, drain, err);
}

int64_t zone_max() { return tiers().zone_max(); }
void enable_parts() { tiers().enable_parts(); }
void close() { tiers().close(); }

int64_t begin_conversation(SessionState& s, int64_t cells, const kv_tiers::Drain& drain, std::string& err) {
    return tiers().begin_conversation(layers_of(s), cells, drain, err);
}

bool keep_conversation(SessionState& s, int64_t cells, const kv_tiers::Drain& drain, std::string& err) {
    return tiers().keep_conversation(layers_of(s), cells, drain, err);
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
    const int64_t R = std::max<int64_t>(1, std::min({kProbeRows, T, scratch_rows}));
    const int64_t step = R > 1 ? std::max<int64_t>(1, (T - 1) / (R - 1)) : 1;
    const int64_t t0 = (T - 1) - (R - 1) * step;
    Probe& P = probe_buf();
    if (P.rows < R || P.idxq < idxq || P.cap < cap) {
        err = "magnifier: the probe's buffers are too small";
        return false;
    }
    if (cudaMemcpy2DAsync(P.q, (size_t) idxq * 4, q_idx + t0 * idxq, (size_t) (step * idxq) * 4, (size_t) idxq * 4,
                          (size_t) R, cudaMemcpyDeviceToDevice, cs) != cudaSuccess ||
        cudaMemcpy2DAsync(P.steps, (size_t) k::kStepCount * 4, steps_dev + t0 * k::kStepCount,
                          (size_t) (step * k::kStepCount) * 4, (size_t) k::kStepCount * 4, (size_t) R,
                          cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
        err = "magnifier: the probe rows could not be gathered";
        return false;
    }
    if (due.zone) {
        if (const cudaError_t e = cudaStreamSynchronize(cs); e != cudaSuccess) {
            err = std::string("magnifier: the prompt path failed before the zone: ") + cudaGetErrorString(e);
            return false;
        }
        // the indexer's scores of the parts' block keys: R rows over n blocks, the tail and spare rows zero
        const int64_t page = s.idx_block;
        const kv_tiers::ScoreKeys score = [&](const __half* keys, int64_t n, float* scores, int64_t stride, void* zs,
                                              std::string& e) {
            P.h_steps.assign((size_t) (R * k::kStepCount), 0);
            for (int64_t r = 0; r < R; ++r) {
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
            k::qsa_block_scores(keys, s.idx_dim, keys + (n + 1) * s.idx_dim, P.q, P.zsteps, R, stride, s, scores, zs,
                                n + 1);
            return true;
        };
        if (!tiers().zone_probe(st.tier_layer, R, score, err)) {
            if (err.empty()) err = std::string("magnifier: the zone failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (!due.own) return true;
    // each probe row's own selection over every block, archived ones included (no block table)
    const auto mt0 = std::chrono::steady_clock::now();
    const int64_t last_bid = steps_host[(size_t) ((T - 1) * k::kStepCount + k::kStepNBid)];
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
        const int32_t* sh = steps_host + (size_t) ((t0 + i * step) * k::kStepCount);
        P.width[(size_t) i] = sh[k::kStepWidth];
        P.n_kv[(size_t) i] = sh[k::kStepNKv];
    }
    const double probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mt0).count();
    // one line per chunk: the first attention layer's numbers
    return tiers().magnify(st.tier_layer, P.h_ids.data(), R, cap, P.width.data(), P.n_kv.data(), p0, T, probe_ms,
                           qsa_index == 0, err);
}

}  // namespace basalt::core::qsa_tiers
