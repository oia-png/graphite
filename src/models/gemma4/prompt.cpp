// src/models/gemma4/prompt.cpp - the prompt path of a Gemma 4 session (prompt.hpp).
#include "models/gemma4/prompt.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/model/beside.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/gemma4/experts.hpp"
#include "models/gemma4/model.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::models::gemma4 {

namespace bk = basalt::kernels;
namespace fp8 = basalt::prefill::fp8;
namespace fp4 = basalt::prefill::fp4;
namespace mx8 = basalt::prefill::mxfp8;
namespace fp4d = basalt::prefill::fp4_dense;

constexpr int kTypeMxfp8 = 46;
constexpr int kSweepGroup = 16;   // the experts of a swept group

namespace {

// (A/B: the bits do not depend on it)
int sweep_group() { return std::max(1, (int) core::exp_flag("sweep-group", kSweepGroup)); }

// What brings the experts in goes through this: a copy or an event that fails leaves bytes the products may not read.
void ck(cudaError_t e) {
    if (e == cudaSuccess) return;
    cudaGetLastError();
    throw std::runtime_error(std::string("the copies of the experts off the card: ") + cudaGetErrorString(e));
}

// The most GEMM blocks `pairs` rows of `n` experts make, in either format.
int64_t most_blocks(int64_t pairs, int n) { return std::max(fp4::max_blocks(pairs, n), mx8::max_blocks(pairs, n)); }

}  // namespace

// One allocation carved into the chunk\x27s buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g, int64_t F, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8) {
    const size_t C = kChunk, E = (size_t) g.n_embd;
    size_t qmax = 0, kmax = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        const LayerShape s = g.shape(l);
        qmax = std::max(qmax, (size_t) s.n_head * s.hd);
        kmax = std::max(kmax, (size_t) s.n_kv * s.hd);
    }
    io_ = c.take<int32_t>(2 * C);
    x_ = c.take<float>(C * E), tmp_ = c.take<float>(C * E), mlp_ = c.take<float>(C * E), xn_ = c.take<float>(C * E);
    q_ = c.take<float>(C * qmax), qp_ = c.take<float>(C * qmax), k_ = c.take<float>(C * kmax), v_ = c.take<float>(C * kmax);
    g_ = c.take<float>(C * (size_t) F), u_ = c.take<float>(C * (size_t) F);
    act_ = c.take<uint8_t>(fp8::act_bytes((int64_t) C, (int64_t) std::max({E, qmax, (size_t) F})));
    if (mlp_nvfp4) a4m_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, (size_t) F))), gsm_ = c.take<float>(C);
    size_t one = 0;   // a full layer's cache cell whose keys are its values
    for (int l = 0; l < g.n_layers; ++l)
        if (g.shape(l).one) one = std::max(one, (size_t) g.shape(l).n_kv * g.shape(l).hd);
    k16_ = one ? c.take<uint16_t>((size_t) context * one) : nullptr;
    v16_ = one && kv == KvType::F8 ? c.take<uint16_t>((size_t) context * one) : nullptr;
    if (!g.moe()) return;
    const size_t NE = (size_t) g.n_expert, P = C * (size_t) g.n_used, Fe = (size_t) g.n_ff_exp;
    tabs_ = c.take<unsigned long long>((size_t) g.n_layers * NE);
    rlog_ = c.take<float>(C * NE), rw_ = c.take<float>(P), ids_ = c.take<int32_t>(P);
    bounds_ = c.take<int32_t>(NE + 1), rel_ = c.take<int32_t>(NE + 1);
    tile_off_ = c.take<int32_t>(NE + 1), blk_off_ = c.take<int32_t>(NE + 1);
    tok_ = c.take<int32_t>(P), dst_ = c.take<int32_t>(P), exp_ = c.take<int32_t>(P);
    sort_scr_ = c.take<uint8_t>(bk::moe_sort_scratch((int) P, (int) NE));
    a4x_ = c.take<uint8_t>(fp4::token_bytes((int64_t) C, 2 * (int64_t) E)), gsx_ = c.take<float>(C);
    a4h_ = c.take<uint8_t>(fp4::a4_bytes((int64_t) P, 2 * (int64_t) ((Fe + 127) / 128 * 128), (int) NE));
    gsh_ = c.take<float>(fp4::scale_count((int64_t) P, (int) NE));
    h_ = c.take<float>(P * Fe), ex_ = c.take<float>(P * E);
    if (!mxfp8) return;
    const size_t Fk = (Fe + 127) / 128 * 128;   // an MXFP8 down reads whole 128-value blocks: H's columns past Fe stay zero
    mxx_ = c.take<uint8_t>(mx8::act_bytes((int64_t) C, (int64_t) E));
    mxh_ = c.take<uint8_t>(mx8::act_bytes((int64_t) P, (int64_t) Fk));
    h16_ = c.take<uint16_t>(P * Fk), mx_blk_ = c.take<int32_t>(NE + 1);
}

uint64_t PromptPath::bytes(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8) {
    PromptPath p;
    Carve c;
    p.layout(c, g, n_ff_pad, mlp_nvfp4, context, kv, mxfp8);
    return c.at;
}

uint64_t PromptPath::sweep_bytes(uint64_t slot) { return core::ExpertSweep::staging_bytes(sweep_group(), slot); }

PromptPath::~PromptPath() {
    end();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], pace_[0], pace_[1], routed_})
        if (e) cudaEventDestroy(e);
    if (copy_) cudaStreamDestroy(copy_);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    if (io_h_) cudaFreeHost(io_h_);
    if (bounds_h_) cudaFreeHost(bounds_h_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const Gemma4Model& m, std::string& err) {
    m_ = &m;
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&copied_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&copied_[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&done_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&done_[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&routed_, cudaEventDisableTiming) != cudaSuccess ||
        cudaMallocHost((void**) &bounds_h_, ((size_t) m.geo().n_expert + 1) * 4) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path\x27s staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path\x27s stream";
        return false;
    }
    return unpark(err);
}

void PromptPath::park() {
    if (!base_) return;
    cudaFree(base_);
    base_ = nullptr;
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    const Gemma4Model& m = *m_;
    Carve c;
    layout(c, m.geo(), m.n_ff_pad(), m.mlp_nvfp4(), m.context(), m.kv_type(), m.mxfp8_experts());
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path\x27s buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m.geo(), m.n_ff_pad(), m.mlp_nvfp4(), m.context(), m.kv_type(), m.mxfp8_experts());
    if (h16_) cudaMemset(h16_, 0, (size_t) kChunk * m.geo().n_used * ((m.geo().n_ff_exp + 127) / 128 * 128) * 2);   // the pad columns stay zero
    return true;
}

bool PromptPath::take_staging(uint64_t bytes) {
    // a system that pages the card's memory would take what the card does not have out of RAM and the page file
    size_t left = 0, card = 0;
    if (cudaMemGetInfo(&left, &card) != cudaSuccess || bytes > card) {
        cudaGetLastError();
        return false;
    }
    if (cudaMalloc((void**) &staging_, (size_t) bytes) != cudaSuccess) staging_ = nullptr;
    if (staging_ && cudaMemsetAsync(staging_, 0, (size_t) bytes, copy_) == cudaSuccess &&
        cudaStreamSynchronize(copy_) == cudaSuccess)
        return true;
    cudaGetLastError();
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    return false;
}

bool PromptPath::begin(cudaStream_t st, bool& windows, std::string& err) {
    const Gemma4Model& m = *m_;
    const Geometry& g = m.geo();
    core::ExpertTier* tier = m.tier();
    if (!tier || sweep_.is_open()) return true;
    if (!m.experts()->prompt_begin(st, err)) return false;
    // every copy lands (the promotions the last window queued too); with experts off the card, the copies beside the
    // homes give the staging its room
    began_ = true;
    if (m.stage_experts() > 0) tier->shrink();
    tier->settle();
    if (m.swept()) return begin_swept(st, windows, err);
    const int NE = g.n_expert;
    ram_.assign((size_t) g.n_layers, {});
    int most = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        int n = 0;
        for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
        most = std::max(most, n);
    }
    if (most > m.stage_experts()) {
        end();
        err = "the prompt's staging holds " + std::to_string(m.stage_experts()) + " experts a layer, a layer has " +
              std::to_string(most) + " off the card";
        return false;
    }
    if (most > 0) {
        const uint64_t bytes = 2 * (uint64_t) most * m.stage_slot() + 4096;
        if (!take_staging(bytes)) {
            end();
            err = "no device memory for the prompt's staging of the experts off the card (" + std::to_string(bytes >> 20) + " MiB)";
            return false;
        }
        stage_n_ = most;
    }
    std::vector<unsigned long long> tab((size_t) g.n_layers * NE);
    for (int l = 0; l < g.n_layers; ++l) {
        int k = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source s = tier->locate(l, e);
            if (s.dev) {
                tab[(size_t) l * NE + e] = (unsigned long long) s.dev;
                continue;
            }
            tab[(size_t) l * NE + e] = (unsigned long long) (staging_ + ((size_t) (l & 1) * stage_n_ + k) * m.stage_slot());
            ram_[(size_t) l].push_back({k++, tier->host_blob(l, e), m.layer(l).blob_bytes});
        }
    }
    if (cudaMemcpyAsync(tabs_, tab.data(), tab.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        end();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    return true;
}

// Other programs can take the card's room at any moment: a sweep without its staging is no error, decode windows need none.
bool PromptPath::begin_swept(cudaStream_t st, bool& windows, std::string& err) {
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        end();
        err = "the prompt's stream failed";
        return false;
    }
    const uint64_t slot = m_->stage_slot(), bytes = sweep_bytes(slot);
    // where other programs took the staging's room since the start, the copies give theirs for the prompt (a system that
    // pages the card's memory would put the staging in RAM without a word)
    if (size_t left = 0, card = 0; core::gpu_mem_info(&left, &card) == cudaSuccess && left < bytes) m_->tier()->lend_all();
    std::string why = "no device memory for the staging of the experts (" + std::to_string(bytes >> 20) + " MiB)";
    if (!take_staging(bytes) || !sweep_.open(*m_->tier(), staging_, sweep_group(), slot, why)) {
        basalt::log::warn("basalt gemma4", "prompt path: %s, reading in decode windows", why.c_str());
        end();
        windows = true;
        return true;
    }
    on_ = st;
    addr_.assign((size_t) m_->geo().n_expert, nullptr);
    return true;
}

void PromptPath::end() {
    if (!began_) return;
    began_ = false;
    if (sweep_.is_open()) {
        cudaStreamSynchronize(on_);   // its products read the staging
        const core::ExpertSweep::Totals& t = sweep_.totals();
        basalt::log::info("basalt gemma4", "prompt path: %lld experts from the file (%.1f GiB), %lld from RAM (%.1f GiB) "
                          "in %.2f s, %lld read ahead for nothing", (long long) t.file_experts,
                          (double) t.file_bytes / 1073741824.0, (long long) t.ram_experts,
                          (double) t.ram_bytes / 1073741824.0, t.wait_ms / 1000.0, (long long) t.unused);
        sweep_.close();
    }
    if (staging_) {
        cudaStreamSynchronize(copy_);
        cudaFree(staging_);
        staging_ = nullptr;
        stage_n_ = 0;
    }
    if (m_->stage_experts() == 0) return;
    core::ExpertTier& tier = *m_->tier();
    if (std::string err; m_->swept() && !tier.reclaim(err, /*restore=*/true))
        basalt::log::warn("basalt gemma4", "a prompt's loan of the card's experts: %s", err.c_str());
    tier.grow();
}

void PromptPath::issue(int l) {
    const int b = l & 1;
    ck(cudaStreamWaitEvent(copy_, done_[b], 0));
    uint8_t* const half = staging_ + (size_t) b * stage_n_ * m_->stage_slot();
    for (const Staged& x : ram_[(size_t) l])
        ck(cudaMemcpyAsync(half + (size_t) x.k * m_->stage_slot(), x.host, x.bytes, cudaMemcpyHostToDevice, copy_));
    ck(cudaEventRecord(copied_[b], copy_));
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    if (std::string err; tokens && !m_->embedding().place(tokens, rows, io_h_, st, err)) throw std::runtime_error(err);
    for (int i = 0; i < rows; ++i) io_h_[kChunk + i] = (int32_t) (pos0 + i);
    if (tokens) cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

// The products of a layer's experts [e0, e0 + n) over their pairs: gate and up from the token planes, the GELU gate, down.
void PromptPath::products(int l, int e0, int n, const int32_t* bounds, int64_t r0, int64_t pairs, int64_t blocks, int rows,
                          cudaStream_t st) {
    const Geometry& g = m_->geo();
    const LayerWeights& w = m_->layer(l);
    const int E = g.n_embd, Fe = g.n_ff_exp;
    const unsigned long long* blobs = tabs_ + (size_t) l * g.n_expert + e0;
    const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, Fe);
    if (w.gu_type == kTypeMxfp8) {   // E4M3 activations per 32 values; H rounded to fp16 between the products
        const int64_t Fk = (Fe + 127) / 128 * 128;   // the down rows' padded width: H's columns past Fe stay zero
        mx8::plan_blocks(bounds, n, mx_blk_, st);
        mx8::Product gu;
        gu.blobs = blobs, gu.w_off = 0, gu.w_rows = 2 * Fe, gu.w_cols = E, gu.n = n;
        gu.act = mxx_, gu.act_rows = rows, gu.bounds = bounds, gu.blk_off = mx_blk_, gu.blocks = blocks;
        gu.ids = tok_ + r0, gu.dst_f16 = h16_, gu.ld_dst = Fk, gu.swiglu = true, gu.gelu = true;
        mx8::run(gu, st);
        mx8::quantize_f16(h16_, pairs, Fk, Fk, mxh_, st);
        mx8::Product dn = gu;
        dn.swiglu = false, dn.gelu = false, dn.ids = nullptr, dn.w_off = L.down_off, dn.w_rows = E, dn.w_cols = Fk;
        dn.act = mxh_, dn.act_rows = pairs, dn.dst_f16 = nullptr, dn.dst = ex_, dn.dst_ids = dst_ + r0, dn.ld_dst = E;
        mx8::run(dn, st);
        return;
    }
    fp4::plan_blocks(bounds, n, tile_off_, blk_off_, st);   // NVFP4
    fp4::Product up;
    up.blobs = blobs, up.blk_off = blk_off_, up.blocks = blocks, up.n = n;
    up.w_rows = 2 * Fe, up.w_cols = E, up.a4 = a4x_, up.gs = gsx_, up.bounds = bounds, up.ids = tok_ + r0, up.tokens = rows;
    up.swiglu = true, up.gelu = true, up.tail_off = L.bytes - 16, up.dst = h_, up.ld_dst = Fe, up.two = true;
    fp4::run(up, st);
    fp4::quantize(h_, nullptr, bounds, tile_off_, n, a4h_, gsh_, Fe, Fe, pairs, st, true);
    fp4::Product dn = up;
    dn.swiglu = false, dn.gelu = false, dn.ids = nullptr, dn.w_off = L.down_off, dn.w_rows = E, dn.w_cols = Fe;
    dn.a4 = a4h_, dn.gs = gsh_, dn.tile_off = tile_off_, dn.dst = ex_, dn.dst_ids = dst_ + r0, dn.ld_dst = E;
    fp4::run(dn, st);
}

// The host waits here until the card has sorted the layer's pairs, so it reads no expert that no row chose, and writes where
// each chosen one is for this layer: between two layers the tier may give places back.
void PromptPath::sweep(int l, int rows, cudaStream_t st) {
    const Geometry& g = m_->geo();
    const int NE = g.n_expert;
    std::string err;
    const auto need = [&](bool ok) {
        if (!ok) throw std::runtime_error(err);
    };
    ck(cudaMemcpyAsync(bounds_h_, bounds_, (size_t) (NE + 1) * 4, cudaMemcpyDeviceToHost, st));
    ck(cudaEventRecord(routed_, st));
    need(sweep_.wait(routed_, err));
    (void) m_->experts()->follow_ram();   // a long prompt too leaves other programs their RAM
    sweep_.plan(l, bounds_h_, addr_.data());
    // (pageable memory: the call takes the addresses at once)
    ck(cudaMemcpyAsync(tabs_ + (size_t) l * NE, addr_.data(), (size_t) NE * 8, cudaMemcpyHostToDevice, st));
    need(sweep_.run(st, l + 2 < g.n_layers ? l + 1 : -1, [&](int e0, int e1) {   // (the last layer is not swept)
        const int64_t r0 = bounds_h_[e0], pairs = bounds_h_[e1] - r0;
        if (pairs < 1) return;
        int64_t blocks = 0;
        for (int e = e0; e < e1; ++e) blocks += most_blocks(bounds_h_[e + 1] - bounds_h_[e], 0);
        fp4::rebase(bounds_ + e0, e1 - e0, rel_, st);
        products(l, e0, e1 - e0, rel_, r0, pairs, blocks, rows, st);
        core::progress_beat();
    }, err));
}

bool PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st,
                       const std::function<bool()>& stop, bool paced) {
    const Geometry& g = m_->geo();
    stage(tokens, rows, pos0, st);
    embed_rows(m_->embedding().dev(), io_, rows, g.n_embd, g.embed_scale, x_, st);
    return layers(rows, pos0, false, caches, st, stop, paced);
}

void PromptPath::picture(const float* emb, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st) {
    stage(nullptr, rows, pos0, st);
    cudaMemcpyAsync(x_, emb, (size_t) rows * m_->geo().n_embd * sizeof(float), cudaMemcpyHostToDevice, st);
    layers(rows, pos0, true, caches, st, {});
}

bool PromptPath::layers(int rows, int64_t pos0, bool span, const std::vector<SegKv>& caches, cudaStream_t st,
                        const std::function<bool()>& stop, bool paced) {
    const Gemma4Model& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t F = m.n_ff_pad();
    const float eps = g.rms_eps;
    const int32_t* pos = io_ + kChunk;
    const bool swept = sweep_.is_open(), staged = staging_ && !swept;
    if (staged)
        for (int l = 0; l < std::min(2, g.n_layers); ++l) issue(l);
    constexpr int kSlice = 4;   // layers a paced slice launches
    for (int l = 0; l < g.n_layers; ++l) {
        if (swept && stop && stop()) return false;
        if (paced && l % kSlice == 0) {   // the slice's share of the step budget: its rows times its part of the layers
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);   // the slice before the last has run
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        const int64_t qd = (int64_t) s.n_head * s.hd, kd = (int64_t) s.n_kv * s.hd;
        // attention
        fp8::rms_norm_quantize(x_, w.attn_norm, eps, rows, E, act_, nullptr, st);
        const fp8::Segment qkv[3] = {{w.q.w, w.q.rows, w.q.scale, q_, qd}, {w.k.w, w.k.rows, w.k.scale, k_, kd},
                                     {w.v.w, w.v.rows, w.v.scale, v_, kd}};
        fp8::gemm_segmented(qkv, s.one ? 2 : 3, E, act_, rows, fp8::Epilogue::Store, st);
        Prep p;
        p.q = q_, p.k = k_, p.v = v_, p.ldq = qd, p.ldk = kd, p.ldv = kd, p.pos = pos;
        p.q_norm = w.q_norm, p.k_norm = w.k_norm, p.rope = w.rope, p.eps = eps, p.sh = s, p.kv_type = m.kv_type();
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        if (swept && l + 1 == g.n_layers) {   // a chunk leaves only its keys and values here: no expert is read for its rows
            if (paced) cudaEventRecord(pace_[(l / kSlice) % 2], st);
            break;
        }
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.span = span, a.k_norm = w.k_norm, a.rope = w.rope, a.sh = s, a.kv_type = m.kv_type();
        a.kv = caches[(size_t) l];
        if (s.one) {   // its keys rotated once into fp16, read in place with the values
            const bool f8 = m.kv_type() == KvType::F8;
            derive_keys(a.kv, w.k_norm, w.rope, s, m.kv_type(), pos0 + rows, k16_, f8 ? v16_ : nullptr, st);
            a.kv = {k16_, f8 ? v16_ : a.kv.k, a.kv.cap, 0, f8 ? 0 : a.kv.cs};
            a.sh.one = false;
            a.kv_type = KvType::F16;
        }
        a.out = q_;   // the projections are spent
        attn_prompt(a, rows, st);
        fp8::quantize(q_, rows, qd, qd, act_, st);
        fp8::gemm(w.o.w, E, qd, w.o.scale, act_, rows, tmp_, E, fp8::Epilogue::Store, st);
        add_norm(x_, tmp_, w.post_attn, eps, rows, E, st);
        // the MLP
        if (m.mlp_nvfp4()) {
            fp4d::rms_norm_quantize(x_, w.ffn_norm, eps, rows, E, a4m_, gsm_, nullptr, st);
            fp4d::product(w.gate.w, w.gate.scale, F, E, a4m_, gsm_, rows, g_, F, false, st);
            fp4d::product(w.up.w, w.up.scale, F, E, a4m_, gsm_, rows, u_, F, false, st);
            gelu_mul(g_, u_, rows, g.n_ff, F, F, g_, st);
            fp4d::quantize(g_, rows, F, F, a4m_, gsm_, st);
            fp4d::product(w.down.w, w.down.scale, E, F, a4m_, gsm_, rows, mlp_, E, false, st);
        } else {
            fp8::rms_norm_quantize(x_, w.ffn_norm, eps, rows, E, act_, nullptr, st);
            const fp8::Segment gu[2] = {{w.gate.w, w.gate.rows, w.gate.scale, g_, F}, {w.up.w, w.up.rows, w.up.scale, u_, F}};
            fp8::gemm_segmented(gu, 2, E, act_, rows, fp8::Epilogue::Store, st);
            gelu_mul(g_, u_, rows, g.n_ff, F, F, g_, st);
            fp8::quantize(g_, rows, F, F, act_, st);
            fp8::gemm(w.down.w, E, F, w.down.scale, act_, rows, mlp_, E, fp8::Epilogue::Store, st);
        }
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.scalar = w.scalar, fe.eps = eps;
        if (g.moe()) {   // the router reads the residual unweighted-normed, the experts its pre_ffw2 norm
            const int NE = g.n_expert, k = g.n_used, P = rows * k;
            bk::rms_norm_rows(x_, m.ones(), rows, E, eps, xn_, st);
            bk::f32_rows_dot(xn_, w.router, rlog_, rows, NE, E, st);
            bk::RouterArgs ra;
            ra.n_expert = NE, ra.n_embd = E, ra.k = k, ra.weight_scale = 1.f, ra.gate = bk::RouterGate::Softmax;
            bk::router_select(rlog_, nullptr, rows, ra, ids_, rw_, st);
            bk::rms_norm_rows(x_, w.pre_ffw2, rows, E, eps, xn_, st);
            bk::moe_sort(ids_, rows, k, NE, sort_scr_, bounds_, tok_, dst_, exp_, st);
            if (w.gu_type == kTypeMxfp8) mx8::quantize_tokens(xn_, rows, E, E, mxx_, st);
            else fp4::quantize_tokens(xn_, rows, E, E, a4x_, gsx_, st, true);
            if (swept) {
                sweep(l, rows, st);
            } else {
                if (staged) ck(cudaStreamWaitEvent(st, copied_[l & 1], 0));
                products(l, 0, NE, bounds_, 0, P, most_blocks(P, NE), rows, st);
                if (staged) {   // the buffer is free for the layer after the next
                    ck(cudaEventRecord(done_[l & 1], st));
                    if (l + 2 < g.n_layers) issue(l + 2);
                }
            }
            fe.experts = ex_, fe.weights = rw_, fe.k = k, fe.n1 = w.post_ffw1, fe.n2 = w.post_ffw2;
        }
        ffn_end(fe, rows, E, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == g.n_layers)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
    return true;
}

}  // namespace basalt::models::gemma4
