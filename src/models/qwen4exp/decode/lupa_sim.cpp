// src/models/qwen4exp/decode/lupa_sim.cpp - see include/basalt/models/qwen4exp/decode/lupa_sim.hpp.
#include "basalt/models/qwen4exp/decode/lupa_sim.hpp"
#include "basalt/models/qwen4exp/decode/kv_archive.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::core::lupa_sim {
namespace {

constexpr float kHidden = -1e30f;

Config read_env() {
    Config c;
    const char* v = std::getenv("BASALT_LUPA_SIM");
    if (!v || !*v) return c;
    c.on = true;
    std::string t(v);
    size_t at = 0;
    while (at < t.size()) {
        const size_t end = t.find(',', at);
        const std::string kv = t.substr(at, end == std::string::npos ? std::string::npos : end - at);
        const size_t eq = kv.find('=');
        if (eq != std::string::npos) {
            const std::string k = kv.substr(0, eq);
            const int64_t n = std::atoll(kv.c_str() + eq + 1);
            if (k == "decay") c.decay = std::min(1.0, std::max(0.0, std::atof(kv.c_str() + eq + 1)));
            else if (k == "win") c.win = std::max<int64_t>(n, 0);
            else if (k == "pages") c.pages = std::max<int64_t>(n, 0);
            else if (k == "rows") c.rows = std::max<int64_t>(n, 1);
            else if (k == "from") c.from = std::max<int64_t>(n, 0);
        }
        if (end == std::string::npos) break;
        at = end + 1;
    }
    basalt::log::info("basalt", "magnifier experiment: window %lld cells, %lld cells back per layer, %lld probe rows, "
                      "prompts from %lld, heat decay %.2f", (long long) c.win, (long long) c.pages, (long long) c.rows,
                      (long long) c.from, c.decay);
    return c;
}

// per layer (keyed by its bias buffer): the archived blocks' heat, the share of probe rows that wanted each block,
// decayed at every probe, so the blocks a question wanted stay while the turn's later parts (the assistant header, a
// wrap-up the server inserts) add theirs
struct Heat {
    std::vector<float> heat;
};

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

const Config& config() {
    static const Config c = read_env();
    return c;
}

const std::vector<float>* heat(const float* key) {
    auto it = heats().find(key);
    return it == heats().end() || it->second.heat.empty() ? nullptr : &it->second.heat;
}

bool attach(QsaState& st, int64_t max_blocks) {
    if ((!config().on && !kv_archive::on()) || max_blocks <= 0) return true;
    if (cudaMalloc((void**) &st.lupa_bias, (size_t) max_blocks * sizeof(float)) != cudaSuccess) {
        st.lupa_bias = nullptr;
        return false;
    }
    st.lupa_blocks = max_blocks;
    // generous: an indexer query row is at most 4096 floats, a selection at most 8192 cells
    if (!probe_alloc(std::max<int64_t>(config().rows, 64), 4096, 8192)) return false;
    return cudaMemset(st.lupa_bias, 0, (size_t) max_blocks * sizeof(float)) == cudaSuccess;
}

void release(QsaState& st) {
    if (st.lupa_bias != nullptr) {
        heats().erase(st.lupa_bias);
        cudaFree(st.lupa_bias);
    }
    st.lupa_bias = nullptr;
    st.lupa_blocks = 0;
}

bool probe(const QsaState& st, int qsa_index, int64_t pos0, int64_t p0, int64_t T, const float* q_idx, int64_t idxq,
           const int32_t* steps_dev, const int32_t* steps_host, float* scratch, int64_t scratch_rows,
           int64_t max_blocks, int64_t cap, const basalt::kernels::QsaShapes& s, void* stream, std::string& err) {
    namespace k = basalt::kernels;
    const Config& c = config();
    const bool arch = kv_archive::on();
    if (st.lupa_bias == nullptr || T <= 0) return false;
    const cudaStream_t cs = (cudaStream_t) stream;
    const int64_t nb = std::min(max_blocks, st.lupa_blocks);
    // the archive: blocks on disk (kv_archive.hpp); the experiment: blocks older than the window
    const int64_t archive = arch ? kv_archive::archived(st)
                                 : pos0 >= c.from ? std::max<int64_t>(0, p0 - c.win) / s.idx_block : 0;
    const int64_t zone = arch ? kv_archive::zone_blocks() : 0;   // memory zone: blocks of earlier conversations
    Heat& H = heat_of(st.lupa_bias);
    if (archive <= zone && zone == 0) {
        if (!arch) cudaMemsetAsync(st.lupa_bias, 0, (size_t) st.lupa_blocks * sizeof(float), cs);
        H.heat.assign(H.heat.size(), 0.0f);
        return false;
    }
    if ((int64_t) H.heat.size() != st.lupa_blocks) H.heat.assign((size_t) st.lupa_blocks, 0.0f);
    // the probe rows: R rows `step` apart, ending at the chunk's last row
    const int64_t R = std::max<int64_t>(1, std::min({c.rows, T, scratch_rows}));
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
        if (const cudaError_t e = cudaStreamSynchronize(cs); e != cudaSuccess) {
            err = std::string("magnifier: the prompt path failed before the zone: ") + cudaGetErrorString(e);
            return false;
        }
        if (!kv_archive::zone_probe(st, P.q, R, s, err)) {
            if (err.empty()) err = std::string("magnifier: the zone failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (archive <= zone) return true;   // nothing of this conversation is archived yet
    }
    // each probe row's own selection over every block, archived ones included (no bias)
    const int64_t last_bid = steps_host[(size_t) ((T - 1) * k::kStepCount + k::kStepNBid)];
    const int64_t active = std::min(nb, last_bid + 1);
    k::qsa_block_scores(st.idx_pooled, st.idx_dead, P.q, P.steps, R, max_blocks, s, scratch, stream, active);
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
    const float decay = (float) c.decay;
    for (float& h : H.heat) h *= decay;
    if (probed > 0)
        for (int64_t b = 0; b < A; ++b)
            if (P.votes[(size_t) b] > 0) H.heat[(size_t) b] += (float) P.votes[(size_t) b] / (float) probed;
    const int64_t own = std::max<int64_t>(0, A - zone);
    const int64_t keep = std::min<int64_t>(own, arch ? kv_archive::magnifier_blocks() : c.pages / s.idx_block);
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
    if (arch) {
        if (!kv_archive::magnify(st, P.order.data(), keep, err)) return false;
    } else {
        P.bias.assign((size_t) st.lupa_blocks, 0.0f);
        std::fill(P.bias.begin(), P.bias.begin() + std::min(archive, st.lupa_blocks), kHidden);
        for (int64_t j = 0; j < keep; ++j) P.bias[(size_t) P.order[(size_t) j]] = 0.0f;
        if (cudaMemcpyAsync(st.lupa_bias, P.bias.data(), P.bias.size() * sizeof(float), cudaMemcpyHostToDevice, cs) !=
                cudaSuccess ||
            cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "magnifier: the bias could not be written";
            return false;
        }
    }
    basalt::log::info("basalt", "magnifier: layer %d chunk @%lld+%lld: archive %lld blocks, %lld probe rows wanted "
                      "%.1f%% of their picks from it, %lld blocks back hold %.1f%% of those",
                      qsa_index, (long long) p0, (long long) T, (long long) archive, (long long) probed,
                      picks > 0 ? 100.0 * (double) wanted / (double) picks : 0.0, (long long) keep,
                      wanted > 0 ? 100.0 * (double) kept_votes / (double) wanted : 100.0);
    return true;
}

}  // namespace basalt::core::lupa_sim
