// src/models/qwen4exp/decode/magnifier.cpp - the K/V archive's magnifier (magnifier.hpp).
#include "basalt/models/qwen4exp/decode/magnifier.hpp"
#include "basalt/models/qwen4exp/decode/kv_archive.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::core::magnifier {
namespace {

// per layer (keyed by its bias buffer): the archived blocks' heat, the share of probe rows that wanted each block,
// decayed at every probe, so the blocks a question wanted stay while the turn's later parts (the assistant header, a
// wrap-up the server inserts) add theirs
struct Heat {
    std::vector<float> heat;
    int64_t zone_at = -1;   // the position the memory zone was last chosen at (-1: not yet)
    int64_t epoch = -1;     // the conversation it was chosen in (kv_archive::conversation_epoch)
    int64_t own_at = -1;    // the position the conversation's own archived blocks were last chosen at
    int64_t own_epoch = -1;
};
// The memory zone (earlier conversations' blocks) is chosen at a conversation's first read, then every kZoneEvery
// tokens read and at the last chunk of a read that long (its question), for reads of kZoneMinRead tokens or more: not at
// every chunk of every layer, nor at every turn. A choice scores every block of the earlier conversations and reads the
// ones it brings in from disk (about 2 s over the layers with 110K blocks): at every chunk it made a long prompt's read
// several times slower (50K tokens: 20 of 35 s), at every turn it added that to each turn of a conversation.
constexpr int64_t kZoneEvery = 16384;
// The conversation's own archived blocks are chosen at a read's first and last chunk (the question) and every
// kOwnEvery tokens between, not at every chunk: between two choices the blocks brought back stay, and the ones the window
// just left are still on the card (the placement before each chunk hides only blocks whose pages it took). At every
// chunk it was 22 of 109 s of a 300K-token read with chunks of 2048.
constexpr int64_t kOwnEvery = 8192;
constexpr int64_t kZoneMinRead = 64;

std::unordered_map<const float*, Heat>& heats() {
    static std::unordered_map<const float*, Heat> m;
    return m;
}

Heat& heat_of(const float* key) { return heats()[key]; }

// device staging of the probe rows (the prompt path is not captured: allocated on first use)
struct Probe {
    float* q = nullptr;
    int32_t* steps = nullptr;
    int32_t* ids = nullptr;
    int64_t rows = 0, idxq = 0, cap = 0;
    std::vector<int32_t> h_ids;
    std::vector<int32_t> votes;
    std::vector<int32_t> order;
    std::vector<float> bias;
};

Probe& probe_buf() {
    static Probe p;
    return p;
}

// the probe's device buffers, for `rows` rows of up to idxq floats and cap ids: allocated while the session is built (a
// device allocation during a read may wait for the whole device, and a verify window's stream can be waiting for the host)
bool probe_alloc(int64_t rows, int64_t idxq, int64_t cap) {
    Probe& P = probe_buf();
    if (P.rows >= rows && P.idxq >= idxq && P.cap >= cap) return true;
    if (P.q) cudaFree(P.q);
    if (P.steps) cudaFree(P.steps);
    if (P.ids) cudaFree(P.ids);
    P.q = nullptr;
    P.steps = nullptr;
    P.ids = nullptr;
    P.rows = P.idxq = P.cap = 0;
    if (cudaMalloc((void**) &P.q, (size_t) (rows * idxq) * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &P.steps, (size_t) (rows * basalt::kernels::kStepCount) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**) &P.ids, (size_t) (rows * cap) * sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    P.rows = rows;
    P.idxq = idxq;
    P.cap = cap;
    return true;
}

}  // namespace

const std::vector<float>* heat(const float* key) {
    auto it = heats().find(key);
    return it == heats().end() || it->second.heat.empty() ? nullptr : &it->second.heat;
}

bool attach(QsaState& st, int64_t max_blocks) {
    if (!kv_archive::on() || max_blocks <= 0) return true;
    if (cudaMalloc((void**) &st.archive_bias, (size_t) max_blocks * sizeof(float)) != cudaSuccess) {
        st.archive_bias = nullptr;
        return false;
    }
    st.archive_bias_blocks = max_blocks;
    // generous: an indexer query row is at most 4096 floats, a selection at most 8192 cells
    if (!probe_alloc(kProbeRows, 4096, 8192)) return false;
    return cudaMemset(st.archive_bias, 0, (size_t) max_blocks * sizeof(float)) == cudaSuccess;
}

void release(QsaState& st) {
    if (st.archive_bias != nullptr) {
        heats().erase(st.archive_bias);
        cudaFree(st.archive_bias);
    }
    st.archive_bias = nullptr;
    st.archive_bias_blocks = 0;
}

bool probe(const QsaState& st, int qsa_index, int64_t pos0, int64_t end, int64_t p0, int64_t T, const float* q_idx, int64_t idxq,
           const int32_t* steps_dev, const int32_t* steps_host, float* scratch, int64_t scratch_rows,
           int64_t max_blocks, int64_t cap, const basalt::kernels::QsaShapes& s, void* stream, std::string& err) {
    namespace k = basalt::kernels;
    if (st.archive_bias == nullptr || T <= 0 || !kv_archive::on()) return false;
    const cudaStream_t cs = (cudaStream_t) stream;
    const int64_t nb = std::min(max_blocks, st.archive_bias_blocks);
    const int64_t archive = kv_archive::archived(st);   // the conversation's blocks on disk, below the window
    const int64_t zone = kv_archive::zone_blocks();      // memory zone: blocks of earlier conversations
    Heat& H = heat_of(st.archive_bias);
    if (archive <= zone && zone == 0) {
        H.heat.assign(H.heat.size(), 0.0f);
        return false;
    }
    if ((int64_t) H.heat.size() != st.archive_bias_blocks) H.heat.assign((size_t) st.archive_bias_blocks, 0.0f);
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
    if (zone > 0) {
        const bool counts = end - pos0 >= kZoneMinRead;
        const bool fresh = H.zone_at < 0 || H.epoch != kv_archive::conversation_epoch() || p0 + T < H.zone_at;   // a new conversation
        const bool due = !fresh && p0 + T - H.zone_at >= kZoneEvery;
        const bool long_end = p0 + T >= end && end - pos0 >= kZoneEvery;
        if (counts && (fresh || due || long_end)) {
            if (const cudaError_t e = cudaStreamSynchronize(cs); e != cudaSuccess) {
                err = std::string("magnifier: the prompt path failed before the zone: ") + cudaGetErrorString(e);
                return false;
            }
            if (!kv_archive::zone_probe(st, P.q, R, s, err)) {
                if (err.empty()) err = std::string("magnifier: the zone failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            H.zone_at = p0 + T;
            H.epoch = kv_archive::conversation_epoch();
        }
        if (archive <= zone) return true;   // nothing of this conversation is archived yet
    }
    {
        const bool fresh = H.own_at < 0 || H.own_epoch != kv_archive::conversation_epoch() || p0 + T < H.own_at;
        if (!fresh && p0 != pos0 && p0 + T < end && p0 + T - H.own_at < kOwnEvery) return true;
        H.own_at = p0 + T;
        H.own_epoch = kv_archive::conversation_epoch();
    }
    // each probe row's own selection over every block, archived ones included (no bias)
    const auto mt0 = std::chrono::steady_clock::now();
    const int64_t last_bid = steps_host[(size_t) ((T - 1) * k::kStepCount + k::kStepNBid)];
    const int64_t active = std::min(nb, last_bid + 1);
    k::qsa_block_scores(st.idx_pooled, st.idx_pooled_stride, st.idx_dead, P.q, P.steps, R, max_blocks, s, scratch, stream, active);
    k::qsa_block_topk(scratch, P.steps, R, max_blocks, cap, s, P.ids, stream, active);
    P.h_ids.resize((size_t) (R * cap));
    if (cudaMemcpyAsync(P.h_ids.data(), P.ids, P.h_ids.size() * 4, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaStreamSynchronize(cs) != cudaSuccess) {
        err = "magnifier: the probe's selection could not be read";
        return false;
    }
    // votes: the archived blocks in each probe row's selection
    const int64_t A = std::min(archive, active);
    P.votes.assign((size_t) A, 0);
    int64_t wanted = 0, picks = 0, probed = 0;
    for (int64_t i = 0; i < R; ++i) {
        const int32_t* sh = steps_host + (size_t) ((t0 + i * step) * k::kStepCount);
        const int64_t n_kv = sh[k::kStepNKv], width = std::min<int64_t>(sh[k::kStepWidth], cap);
        if (n_kv <= width) continue;   // the identity selection: nothing is chosen
        ++probed;
        const int32_t* ids = P.h_ids.data() + (size_t) (i * cap);
        int64_t prev = -1;
        for (int64_t j = 0; j < width; ++j) {
            const int64_t b = ids[j] / s.idx_block;
            if (b == prev || b < 0) continue;
            prev = b;
            ++picks;
            if (b >= zone && b < A) {
                ++P.votes[(size_t) b];
                ++wanted;
            }
        }
    }
    // heat: the earlier probes' share decayed, this probe's share of rows added
    for (float& h : H.heat) h *= kDecay;
    if (probed > 0)
        for (int64_t b = 0; b < A; ++b)
            if (P.votes[(size_t) b] > 0) H.heat[(size_t) b] += (float) P.votes[(size_t) b] / (float) probed;
    const int64_t own = std::max<int64_t>(0, A - zone);
    const int64_t keep = std::min<int64_t>(own, kv_archive::magnifier_blocks());
    P.order.resize((size_t) own);
    std::iota(P.order.begin(), P.order.end(), (int32_t) zone);
    const auto hotter = [&](int32_t a, int32_t b) {
        if (H.heat[(size_t) a] != H.heat[(size_t) b]) return H.heat[(size_t) a] > H.heat[(size_t) b];
        return a > b;   // the newer block
    };
    if (keep > 0 && keep < own) std::partial_sort(P.order.begin(), P.order.begin() + keep, P.order.end(), hotter);
    else std::sort(P.order.begin(), P.order.end(), hotter);
    int64_t kept_votes = 0;
    for (int64_t j = 0; j < keep; ++j) kept_votes += P.votes[(size_t) P.order[(size_t) j]];
    const auto mt1 = std::chrono::steady_clock::now();
    if (!kv_archive::magnify(st, P.order.data(), keep, err)) return false;
    const auto mt2 = std::chrono::steady_clock::now();
    const auto ms = [](auto a0, auto a1) { return std::chrono::duration<double, std::milli>(a1 - a0).count(); };
    if (qsa_index == 0)   // one line per chunk: the first attention layer's numbers
        basalt::log::info("basalt", "magnifier: layer %d chunk @%lld+%lld: archive %lld blocks, %lld probe rows wanted "
                      "%.1f%% of their picks from it, %lld blocks back hold %.1f%% of those (probe %.1f ms, bring back %.1f ms)",
                      qsa_index, (long long) p0, (long long) T, (long long) archive, (long long) probed,
                      picks > 0 ? 100.0 * (double) wanted / (double) picks : 0.0, (long long) keep,
                      wanted > 0 ? 100.0 * (double) kept_votes / (double) wanted : 100.0, ms(mt0, mt1), ms(mt1, mt2));
    return true;
}

}  // namespace basalt::core::magnifier
