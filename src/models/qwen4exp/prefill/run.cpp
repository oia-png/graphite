#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/kv_tiers.hpp"
#include <algorithm>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>

namespace basalt::prefill {
using namespace detail;

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    Run run(*this, tokens, n, pos0, err);
    const bool ok = run.execute();
    if (!ok) {
        // Early return skips Run::finish(); Chunk has already unwound and joined the
        // issuer thread while Run's OnDevice guard is still active. Drain all prefill
        // streams so callers can safely refill borrowed cache slots, preserving the first error.
        auto drain = [&](cudaStream_t stream) {
            const cudaError_t st = cudaStreamSynchronize(stream);
            if (st != cudaSuccess) {
                if (err.empty()) err = std::string("prefill: ") + cudaGetErrorString(st);
                (void) cudaGetLastError();
            }
        };
        drain(run.m.cs);
        if (run.m.copy != nullptr) drain(run.m.copy);
        if (run.m.cpu_s != nullptr) drain(run.m.cpu_s);
        if (run.m.dq_s != nullptr) drain(run.m.dq_s);
    }
    return ok;
}

bool Prefill::Run::execute() {
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    owner.rows_in_place_ = false;
    if (m.hist_on && !rows_in_place) m.hist_tokens += n;   // a kept chunk's tokens counted in the run that kept it
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    // cuBLAS's PLE products load a kernel on their first launch at a new row count: the sub-batch sizes this prompt reaches
    // that the start did not warm (a chunk's short last sub-batch) are warmed here, on this thread: a warm-up running
    // beside the prompt path's own launches can stall the driver's submission path
    if (ple_batch) {
        const int64_t hd = basalt::kernels::ple_hc_dim();
        const int64_t sb_max = (int64_t) (m.region_bytes / ((uint64_t) (3 * hd + N + 4) * 4 + (uint64_t) N * 2 + 4096));
        for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
            const int64_t cl = chunk_len(c0), sb = std::min(cl, sb_max);
            for (const int64_t rows : {sb, cl % sb})
                if (rows > 0 && rows != 4096 && rows != 16384 && rows != 32768) basalt::prefill::Gemm::warm_ple_products(rows);
        }
    }
    layered = can_layer();
    if (layered) return execute_layered() && finish();
    if (m.group > 1 && n > m.T)   // a group was laid out but the read cannot use it: say why
        basalt::log::info("basalt prefill", "%lld tokens read chunk by chunk although a group of %d was laid out: first stage %d, "
                                            "head %lld, next %d, hand-in %d, keep last %d, layers [%lld, %lld) of %lld, own "
                                            "sources %d, peer %d/%d/%d, ring %lld",
                          (long long) n, m.group, first_stage ? 1 : 0, (long long) head, owner.next_ != nullptr ? 1 : 0,
                          owner.hand_in_ != nullptr ? 1 : 0, owner.keep_last_ ? 1 : 0, (long long) LB, (long long) LE,
                          (long long) g.n_layers, m.src != nullptr ? 1 : 0, m.pp != nullptr ? 1 : 0, m.ring_peer != nullptr ? 1 : 0,
                          m.remote_dev, (long long) m.ring);
    for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
        // The drain names an error at the boundary it was first seen at, and fails the read on it; a clean drain
        // proves nothing on its own - a queued kernel may not have faulted yet.
        if (!core::cuda_drain_error("an error was first seen between the prompt read's chunks")) {
            err = "prefill: a CUDA error was pending between chunks";
            return false;
        }
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        Chunk chunk(*this, c0);
        if (!chunk.execute()) return false;
        const int flow = chunk.finish();
        if (flow < 0) return false;
        if (flow > 0) break;
    }
    return finish();
}

// A layered read (the default; --exp prefill_layered=0 reads chunk by chunk) needs a layout of a group, a prompt of
// several chunks on one card in one stage that streams its experts from this card's own sources, and a ring that holds
// every streamed expert of a layer at once (the slots stay taken until the group's last chunk has read them).
bool Prefill::Run::can_layer() const {
    static const bool on = basalt::core::exp_flag("prefill_layered", 1) != 0;
    if (!on || m.group < 2 || n <= m.T || !first_stage || head > 0 || owner.next_ != nullptr || owner.hand_in_ != nullptr ||
        owner.keep_last_ || LB != 0 || LE != g.n_layers || m.src == nullptr || m.pp != nullptr || m.ring_peer != nullptr ||
        m.remote_dev >= 0)
        return false;
    int64_t most = 0;
    for (int64_t l = LB; l < LE; ++l) {
        int64_t streamed = 0;
        for (int32_t e = 0; e < g.n_expert; ++e)
            if (!(m.host_res && m.cache && m.host_res[(size_t) l * g.n_expert + e] >= 0)) ++streamed;
        most = std::max(most, streamed);
    }
    return most <= m.ring;
}

// The prompt in groups of the layout's group of chunks: each group's chunks embedded first (and their K/V archive pages
// placed), then layer by layer every chunk of the group, the first chunk's stream of the experts serving all of them,
// then each chunk finished in order.  Every chunk's layer runs in the layout's own R: its BF16 rows are copied in before
// and out after (gres), and steps_dev points at its own step records (gsteps); the per-chunk arithmetic is the
// chunk-by-chunk path's, in the same order per layer.
bool Prefill::Run::execute_layered() {
    const auto rows_in = [&](Chunk& c) {
        m.steps_dev = c.own_steps;
        return cudaMemcpyAsync(m.Rb, c.own_R, (size_t) c.T * D * sizeof(uint16_t), cudaMemcpyDeviceToDevice, m.cs) == cudaSuccess;
    };
    const auto rows_out = [&](Chunk& c) {
        return cudaMemcpyAsync(c.own_R, m.Rb, (size_t) c.T * D * sizeof(uint16_t), cudaMemcpyDeviceToDevice, m.cs) == cudaSuccess;
    };
    struct Restore {   // the layout's own step records again, however the run ends
        Impl& m;
        ~Restore() { m.steps_dev = m.steps_own; }
    } restore{m};
    const auto copy_failed = [&] {
        err = std::string("prefill: a layered chunk's rows: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    };
    for (int64_t g0 = 0; g0 < n;) {
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        std::vector<std::unique_ptr<Chunk>> group;
        int64_t c0 = g0;
        for (; c0 < n && (int) group.size() < m.group; c0 += chunk_len(c0)) group.push_back(std::make_unique<Chunk>(*this, c0));
        g0 = c0;
        for (size_t i = 0; i < group.size(); ++i) {
            Chunk& c = *group[i];
            c.own_R = m.gres[i];
            c.own_steps = m.gsteps[i];
            m.steps_dev = c.own_steps;
            core::progress_at("reading the prompt (batched): preparing the chunk from token", c.p0);
            ++owner.stats_.chunks;
            // the K/V tiers: no layer has written the group yet, so nothing from its first position on is archived
            if (core::qsa_tiers::on() &&
                !core::qsa_tiers::prepare(ss, c.p0, c.p0 + c.T, [this](std::string& e) {
                    if (cudaStreamSynchronize((cudaStream_t) m.cs) == cudaSuccess) return true;
                    e = std::string("K/V archive: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }, err, group[0]->p0))
                return false;
            if (!c.inputs()) return false;
            if (!rows_out(c)) return copy_failed();
            c.own_steps_host = m.steps_host;   // its step records on the host (the QSA layers read them)
        }
        Chunk& lead = *group[0];
        if (!lead.start_stream()) return false;
        for (size_t i = 1; i < group.size(); ++i) {
            group[i]->lead = &lead;
            group[i]->seq = lead.seq;
            group[i]->seq_start = lead.seq_start;
        }
        m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
        for (int64_t l = LB; l < LE; ++l) {
            if (!core::cuda_drain_error("an error was first seen between the prompt read's layers")) {
                err = "prefill: a CUDA error was pending between layers";
                return false;
            }
            if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
            for (size_t i = 0; i < group.size(); ++i) {
                Chunk& c = *group[i];
                if (!rows_in(c)) return copy_failed();
                std::swap(m.steps_host, c.own_steps_host);
                c.hold = i + 1 < group.size();
                const bool ok = c.layer(l);
                std::swap(m.steps_host, c.own_steps_host);
                if (!ok) return false;
                if (!rows_out(c)) return copy_failed();
            }
        }
        for (size_t i = 0; i < group.size(); ++i) {   // in order: the chunk callbacks see each chunk's own rows
            if (!rows_in(*group[i])) return copy_failed();
            if (group[i]->finish() < 0) return false;
        }
    }
    return true;
}

bool Prefill::Run::finish() {
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    // The drains run at the top of a chunk or layer: after the last layer's work, nothing else would.
    if (!core::cuda_drain_error("an error was first seen after the prompt read's last layer")) {
        err = "prefill: a CUDA error was pending after the last layer";
        return false;
    }
    static const bool tp_check = basalt::core::exp_flag("qsa_two_pass_check", 0) != 0 &&
                                 basalt::core::exp_flag("qsa_select_3x", 0) == 0;
    if (tp_check) log_two_pass_counts(m.cs);
    owner.stats_.ms_total += ms_since(t_start);
    return true;
}

bool Prefill::Run::Chunk::execute() {
    core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);
    ++owner.stats_.chunks;
    // --kv-window: the chunk's blocks get pages in the ring (older ones go to disk) before any layer writes them
    // (pages move only after this stream's work: the earlier chunks' reads of them)
    if (core::qsa_tiers::on() &&
        !core::qsa_tiers::prepare(ss, p0, p0 + T, [this](std::string& e) {
            if (cudaStreamSynchronize((cudaStream_t) m.cs) == cudaSuccess) return true;
            e = std::string("K/V archive: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }, err))
        return false;
    if (!inputs()) return false;
    if (!start_stream()) return false;
    m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
    for (int64_t l = LB; l < LE; ++l) {
        // As at the chunk boundaries, and without it a one-chunk read's layers have no bounded interval - the
        // chunk loop's drain ran before any of them.
        if (!core::cuda_drain_error("an error was first seen between the prompt read's layers")) {
            err = "prefill: a CUDA error was pending between layers";
            return false;
        }
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        if (!layer(l)) return false;
        if (c0 == 0) {   // this run's first chunk: c0 is the offset within it, pos0 the absolute one
            static const bool per_layer = [] {
                const char* v = std::getenv("BASALT_PREFILL_CHECKPOINT");
                return v != nullptr && std::string(v) == "layers";
            }();
            if (per_layer || l == LB) {
                char what[96];
                if (per_layer)
                    std::snprintf(what, sizeof what, "a prompt layer (layer %lld) of the first chunk", (long long) l);
                else
                    std::snprintf(what, sizeof what, "the first prompt layer's kernels");
                // the checkpoint logs the error under `what`; a sticky failure poisons the context, so end the
                // process - the server restarts it on the next request, as after any error exit
                if (!core::cuda_checkpoint(what)) core::end_engine(1);
            }
        }
    }
    return true;
}

}  // namespace basalt::prefill
