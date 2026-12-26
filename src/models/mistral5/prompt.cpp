// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_, routed_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (bounds_h_) cudaFreeHost(bounds_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches, and the other way: its experts are copied card to card in one hop in
    // place of two through the bounce. Peer access is enabled here for each pair that allows it.
    direct_.assign(peers.size(), 0);
    const auto reach = [&](int from, int to) {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) {
            cudaGetLastError();
            return false;
        }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(from);
        const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
        cudaGetLastError();
        cudaSetDevice(cur);
        return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
    };
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = reach(m_.device(), peers[c]->device()) && reach(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    basalt::log::info("basalt mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    return true;
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_, &routed_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    if (cudaHostAlloc((void**) &bounds_h_, (size_t) (m_.geo().n_expert + 1) * 4, cudaHostAllocDefault) != cudaSuccess) {
        bounds_h_ = nullptr;
        err = "cannot pin the prompt's bounds";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    return open_bounce(err);
}

// The bytes of the buffers alloc_all takes (the staging apart).
uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows, bool far, uint64_t keys, int together) {
    const int64_t R = rows, T = R * together, P = T * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, context, nullptr, &sum, far, keys);
    sum += std::max<uint64_t>(mx::act_bytes(R, wide), (uint64_t) R * g.n_embd * 2);
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += mx::act_bytes(T, LT);
    if (together > 1) sum += (uint64_t) (together - 1) * (uint64_t) R * pass_row_bytes(g) + (uint64_t) P * (8 + (uint64_t) LT * 4) + (uint64_t) T * LT * 4;
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += kBlasWorkspace;
    return sum + 32 * kMiB;   // the allocations' granules
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context, bool far) {
    return buffer_bytes(g, context, kHomeChunk, far) + kMargin;
}

uint64_t PromptPath::work_bytes(int rows, int together) const {
    return buffer_bytes(m_.geo(), m_.context(), rows, m_.kv_window() > 0, keys_, together);
}

cudaError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, T = R * pass_, P = T * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    bool ok = work_layout(*w_, g, rows_, m_.context(), &bufs_, nullptr, m_.kv_window() > 0, keys_);
    const auto a = [&](size_t b) { return core::device_take(bufs_, b, ok); };
    xq_ = a(std::max(mx::act_bytes(R, wide), (size_t) R * g.n_embd * 2));
    xb_ = (uint16_t*) xq_;   // a product of either kind rounds its rows right before it runs
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4), eb_.exp = (int32_t*) a((size_t) P * 4);
    eb_.xq_h = w_->proj;
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    xq_lat_ = a(mx::act_bytes(T, LT));
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    if (pass_ > 1) {
        pass_ids_ = (int32_t*) a((size_t) P * 4), pass_rw_ = (float*) a((size_t) P * 4);
        pass_lat_ = (float*) a((size_t) T * LT * 4), pass_ex_ = (float*) a((size_t) P * LT * 4);
        for (int s = 1; s < pass_; ++s) {
            pass_streams_.push_back((float*) a((size_t) R * kStreams * g.n_embd * 4));
            pass_io_.push_back((int32_t*) a((size_t) 2 * R * 4));
        }
    }
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    blas_ws_ = a(kBlasWorkspace);
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    plan_rows_ = 0;
    return cudaSuccess;
}

void PromptPath::free_all() {
    sweep_.close();
    for (void* p : bufs_) cudaFree(p);
    bufs_.clear();
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    pass_streams_.clear();
    pass_io_.clear();
    pass_ = 1;
    pass_ids_ = nullptr;
    pass_rw_ = pass_lat_ = pass_ex_ = nullptr;
    hold_ = false;
}

int PromptPath::pass_limit() const { return kPassChunks; }

void PromptPath::use(int s) {
    now_ = s;
    w_->streams = pass_streams_[(size_t) s];
    w_->io = pass_io_[(size_t) s];
    if (!together()) return;
    const Geometry& g = m_.geo();
    const size_t at = (size_t) s * rows_;
    w_->ids = pass_ids_ + at * g.n_used, w_->rw = pass_rw_ + at * g.n_used;
    w_->lat = pass_lat_ + at * g.n_latent, w_->ex_rows = pass_ex_ + at * g.n_used * g.n_latent;
}

void PromptPath::pass_experts(int l, int rows, cudaStream_t st) {
    latent(pass_lat_, rows, st);
    experts(l, pass_ids_, rows, pass_ex_, st);
}

bool PromptPath::fall_back(cudaStream_t st, bool& windows, std::string& err) {
    free_all();
    if (!restore_tier(st, err)) return false;
    windows = true;
    return true;
}

// Every byte beside the two groups goes to the chunk's rows: a pass over the experts takes about as long however many rows it
// serves.
bool PromptPath::begin_swept(cudaStream_t st, int rows, int all, bool& windows, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    const int group = std::max(1, (int) core::exp_flag("sweep-group", kSweepGroup));   // (A/B: the bits do not depend on it)
    uint64_t turn = core::exp_flag("card-turn", 1) != 0 ? core::ExpertSweep::turn_bytes(*tier) : 0;
    const uint64_t slot = m_.stage_slot();
    const auto staging = [&] { return core::ExpertSweep::staging_bytes(group, slot, turn); };
    const auto room = [&](uint64_t need) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return (free_b > tier->free_floor() && free_b - tier->free_floor() >= need) || tier->lend(need);
    };
    const auto no_room = [&] {
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        return fall_back(st, windows, err);
    };
    // The pass that serves the most of the read's `all` rows: one wide chunk, or several of a width whose fixed buffers are small,
    // each more for its streams and its rows of the experts alone. An expert's rows of a pass fit the hidden planes of one chunk.
    struct Shape {
        int rows, chunks, served;
        uint64_t need;
    };
    std::vector<Shape> shapes;
    const auto shape = [&](int r, int s) { shapes.push_back({r, s, std::min(all, r * s), work_bytes(r, s) + kMargin}); };
    const int only = (int) core::exp_flag("chunk-rows", 0), most = (int) core::exp_flag("pass-chunks", kMaxPass);   // (A/B)
    for (int r = rows; r >= kMinChunk; r -= kMinChunk)
        if (only == 0 || r == only || rows < only) shape(r, 1);
    for (const int r : {2048, 1024})
        for (int s = 2; s <= most && (s - 1) * r < all && s * r <= r * m_.geo().n_used - mx::kBlockTokens; ++s)
            if (only == 0 || r == only) shape(r, s);
    std::stable_sort(shapes.begin(), shapes.end(), [](const Shape& a, const Shape& b) { return a.served != b.served ? a.served > b.served : a.need < b.need; });
    const uint64_t turned = turn;
    const auto widest = [&] {
        for (const uint64_t t : {turned, (uint64_t) 0}) {   // a sweep without the card's turning needs less, and is still far faster than windows
            turn = t;
            for (const Shape& s : shapes) {
                rows_ = s.rows, pass_ = s.chunks;
                if (room(s.need + staging())) return true;
            }
            if (turned == 0) break;
        }
        return false;
    };
    bool fits = widest();
    // Nothing reads the output head before the prompt's last row: a read that its room saves a pass has it too.
    head_stuck_ = false;
    const auto count = [&](int rows) { return (all + rows - 1) / rows; };
    const auto passes = [&] { return fits ? count(rows_ * pass_) : INT_MAX; };
    if (const int before = passes(); !shapes.empty() && before > count(shapes.front().rows * shapes.front().chunks) && m_.head_room() > 0) {
        const int r = rows_, p = pass_;
        const uint64_t t = turn;
        tier->settle();
        (void) m_.experts()->follow_ram(m_.head_room());
        const bool ram = platform::ram_room(m_.head_room()).has(m_.head_room());
        if (std::string why; ram && m_.head_aside(true, 0, why)) fits = widest();
        else if (!m_.head_usable()) return (err = why, false);
        if (passes() >= before) {   // it did not help
            if (!head_back(err)) return false;
            fits = before != INT_MAX, rows_ = r, pass_ = p, turn = t;
        }
    }
    if (!fits) return no_room();
    fit_ = rows_ * pass_ < all ? rows_ : kMaxChunk;   // (narrower only when the card was short: a longer piece opens the path wider)
    tier->settle();
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    cudaError_t status = alloc_all();
    stage_n_ = group;
    if (status == cudaSuccess) status = cudaMalloc((void**) &staging_, (size_t) staging());
    if (status == cudaSuccess) status = cudaMemsetAsync(staging_, 0, (size_t) staging(), copy_);
    if (status == cudaSuccess) status = cudaStreamSynchronize(copy_);
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return no_room();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    if (std::string why; !sweep_.open(*tier, staging_, group, slot, why, /*first=*/0, turn)) {
        basalt::log::warn("basalt mistral5", "prompt path: %s", why.c_str());
        return no_room();
    }
    addr_.assign((size_t) m_.geo().n_expert, nullptr);
    ptrs_h_.assign((size_t) 2 * m_.geo().n_expert, nullptr);
    basalt::log::info("basalt mistral5", "prompt path: passes of up to %d x %d rows (%llu MiB), the experts off the card %d at a time%s", pass_, rows_,
                      (unsigned long long) (work_bytes(rows_, pass_) >> 20), group, m_.head_bytes_aside() > 0 ? ", the output head in RAM meanwhile" : "");
    began_ = true;
    return true;
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && (rows_ >= want || rows_ * pass_ >= rows)) return true;
    if (began_) {   // wider buffers for the same read: what waits for the path's room (on_room) waits on
        auto f = std::exchange(room_, nullptr);
        const bool ended = end(st, err);
        room_ = std::move(f);
        if (!ended) return false;
    }
    profile_ = core::exp_flag("prefill_profile") != 0;
    tick_at_ = std::chrono::steady_clock::now();
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto fallback = [&] {
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        return fall_back(st, windows, err);
    };
    const bool sweeps = core::ExpertSweep::fits(*tier);
    // --exp prompt-windows=1: in decode windows always, to compare the two ways to read a prompt
    if ((tier->visit_reads() && !sweeps) || core::exp_flag("prompt-windows") > 0) {
        static std::atomic<bool> told{false};
        if (!told.exchange(true))
            basalt::log::info("basalt mistral5", "prompt path: prompts read in decode windows (%s)",
                              core::exp_flag("prompt-windows") > 0 ? "--exp prompt-windows" : "the visits read the file experts");
        return fall_back(st, windows, err);
    }
    if (tier->visit_reads()) return begin_swept(st, want, rows, windows, err);   // the pack is not mapped: nothing to stage a layer from
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return most;
    };
    // the room: the buffers, and two layers' staging of the experts off the card, which grows as the tier lends
    uint64_t own = work_bytes(rows_) + kMargin;
    int most = most_off();
    // the streams of the chunks beside the first one of a pass (a pass copies each layer's experts in once for all of them)
    uint64_t extra = most > 0 ? (uint64_t) (std::min(pass_limit(), (rows + rows_ - 1) / rows_) - 1) * rows_ * pass_row_bytes(g) : 0;
    for (int round = 0;; ++round) {
        const uint64_t need = own + extra + 2 * (uint64_t) most * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) break;
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(need);
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them
            extra = 0;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {   // narrower buffers: more chunks, each with the same copies
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::info("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return sweeps ? begin_swept(st, want, rows, windows, err) : fallback();
        }
        tier->settle();
        most = most_off();
    }
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    if (most > 0 && rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        const uint64_t need = tier->free_floor() + own + 2 * (uint64_t) most * slot;
        const uint64_t spare = free_b > need ? free_b - need : 0;
        pass = (int) std::min<uint64_t>({(uint64_t) kMaxPass, 1 + spare / (rows_ * pass_row_bytes(g)),
                                        (uint64_t) ((rows + rows_ - 1) / rows_)});
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    cudaError_t status = alloc_all();
    stage_n_ = most;
    if (status == cudaSuccess && most > 0) {
        const size_t bytes = 2 * (size_t) most * slot + 4096;   // zeroed past the last blob: the products read past it
        status = cudaMalloc((void**) &staging_, bytes);
        if (status == cudaSuccess) status = cudaMemsetAsync(staging_, 0, bytes, copy_);
    }
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) core::device_take(bufs_, (size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) core::device_take(bufs_, (size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    if (pass_cap() > 1)
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_);
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                dev = staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot;
                Staged x{k++, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                if (!x.host) {   // a second card's home
                    if (!src.peer || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->peer_card_index(l), x.bk = nb++;
                }
                ram_[(size_t) l].push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
    }
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    began_ = true;
    return true;
}

void PromptPath::tick_now(Part part, cudaStream_t st) {
    cudaStreamSynchronize(st);
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - tick_at_).count();
    if (began_) part_ms_[part] += ms;
    const size_t n_moe = (size_t) m_.geo().n_moe;
    if (began_ && part == kExperts && layer_ms_.size() >= n_moe) layer_ms_[layer_ms_.size() - n_moe + (size_t) tick_layer_] += ms;
    tick_at_ = now;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return !room_ && (m_.head_bytes_aside() == 0 || m_.head_in_ram() || head_stuck_) ? head_back(err) : restore_tier(st, err);
    began_ = false;
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(copy_);
    if (far_passes_ > 0) {
        basalt::log::info("basalt mistral5", "prompt path: old attention rows read in %llu passes, %.1f GiB", (unsigned long long) far_passes_,
                          (double) far_bytes_ / 1073741824.0);
        far_passes_ = far_bytes_ = 0;
    }
    if (picked_left_ > 0)
        basalt::log::info("basalt mistral5", "prompt path: %llu of %llu rows' keys picked from the scores of the whole past, a sample of it misjudged them",
                          (unsigned long long) picked_left_, (unsigned long long) picked_);
    picked_ = picked_left_ = 0;
    if (profile_) {
        static const char* const names[kParts] = {"streams", "mixer", "keys", "scores", "top-k", "old rows", "attention", "attention out", "route",
                                                  "sort", "experts", "combine", "shared", "mlp", "rest"};
        std::string line;
        for (int p = 0; p < kParts; ++p) {
            char s[48];
            std::snprintf(s, sizeof s, "%s%s %.0f", p ? ", " : "", names[p], part_ms_[p]);
            line += s;
            part_ms_[p] = 0;
        }
        basalt::log::info("basalt mistral5", "prompt path, ms: %s", line.c_str());
        const size_t n_moe = (size_t) m_.geo().n_moe;
        for (size_t p = 0; p < layer_ms_.size(); p += n_moe) {
            line.clear();
            for (size_t l = p; l < p + n_moe; ++l) line += " " + std::to_string((int64_t) layer_ms_[l]);
            basalt::log::info("basalt mistral5", "prompt path, ms of a pass's experts by layer:%s", line.c_str());
        }
        layer_ms_.clear();
    }
    if (sweep_.is_open()) {
        const core::ExpertSweep::Totals& t = sweep_.totals();
        basalt::log::info("basalt mistral5", "prompt path: %lld experts from the file (%.1f GiB), %lld from RAM (%.1f GiB) in %.2f s, "
                          "%lld read ahead for nothing", (long long) t.file_experts, (double) t.file_bytes / 1073741824.0,
                          (long long) t.ram_experts, (double) t.ram_bytes / 1073741824.0, t.wait_ms / 1000.0, (long long) t.unused);
    }
    free_all();
    return restore_tier(st, err);
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_, pass_) + (staging_ ? 2 * (uint64_t) stage_n_ * m_.stage_slot() + 4096 : 0);
}

// The output head back on the card, before the keys and the experts' copies take the room. One the card had no room for waits
// in RAM, where the answers read it, until the card has it free.
bool PromptPath::head_back(std::string& err) {
    if (!m_.head_usable()) return (err = "the output head's memory was lost in a move", false);
    const uint64_t need = m_.head_bytes_aside();
    if (need == 0 || m_.head_in_ram()) return true;
    core::ExpertTier* const tier = m_.tier();
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
    if (free_b < tier->free_floor() + need) {
        if (head_stuck_) return true;
        (void) tier->lend(need);
        tier->settle();
    }
    std::string why;
    if (m_.head_aside(false, tier->free_floor(), why)) return (head_stuck_ = false, true);
    if (!m_.head_usable() || cudaDeviceSynchronize() != cudaSuccess) return (err = why, false);
    if (!std::exchange(head_stuck_, true))
        basalt::log::warn("basalt mistral5", "%llu MiB of the output head stay in RAM, answers are slower: %s",
                          (unsigned long long) (m_.head_bytes_aside() >> 20), why.c_str());
    return true;
}

bool PromptPath::head_home(bool ram, cudaStream_t st, std::string& err) {
    core::ExpertTier* const tier = m_.tier();
    if (began_ || m_.head_in_ram() == ram) return true;
    if (!ram && tier->frozen()) {   // its slots stay as they are: the head comes back into free room alone
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
        if (free_b < tier->free_floor() + m_.head_bytes_aside()) return true;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto t0 = std::chrono::steady_clock::now();
    if (ram) {
        const uint64_t bytes = m_.head_mapped();
        (void) m_.experts()->follow_ram(bytes);
        if (!platform::ram_room(bytes).has(bytes)) return true;
        if (std::string why; !m_.head_aside(true, 0, why)) return m_.head_usable() ? head_back(err) : (err = why, false);
    }
    m_.head_in_ram(ram);
    head_stuck_ = false;
    if (!restore_tier(st, err)) return false;
    if (ram || m_.head_bytes_aside() == 0)   // (else head_back has told that it stays)
        basalt::log::info("basalt mistral5", "output head: %s (%.0f ms)", ram ? "in page-locked RAM again, its room on the card for experts"
                                                                              : "back on the card for draws that need it whole",
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!head_back(err)) return false;
    if (m_.head_moves()) tier->model_holds(m_.head_mapped());   // (planned with the head in RAM)
    if (const auto f = std::exchange(room_, nullptr)) {
        keys_ = 0;
        if (!f(err)) return false;
    }
    // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
    bool no_room = false;
    if (!tier->reclaim(err, true, &no_room)) {
        if (!no_room) return false;
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
        err.clear();
    }
    tier->grow();
    if (!m_.experts()->prompt_begin(st, err)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

bool PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st, std::string& err) {
    cudaEventSynchronize(staged_);
    if (tokens && !m_.embedding().place(tokens, rows, io_h_, st, err)) return false;
    for (int i = 0; i < rows; ++i) {
        if (!tokens) io_h_[i] = 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    pass_first_[now_] = pos0;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return true;
}

void PromptPath::issue(int l) {
    const int b = l & 1;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are all on one card; where it reaches the main card they go card to card (below)
    int card = -1;
    for (const Staged& x : ram_[(size_t) l])
        if (!x.host) {
            card = x.card;
            break;
        }
    const bool direct = card >= 0 && !direct_.empty() && direct_[(size_t) card];
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    if (card >= 0 && !direct) {
        cudaSetDevice(m_.tier()->peers()[(size_t) card]->device());
        cudaStreamWaitEvent(bounce_.st[(size_t) card], copied_[b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[(size_t) card]);
        cudaEventRecord(bounce_.out[(size_t) card * 2 + b], bounce_.st[(size_t) card]);
        cudaSetDevice(m_.device());
    }
    // the RAM homes: the page-locked ones in one call, any other (a file's memory) a call each
    for (const Staged& x : ram_[(size_t) l]) {
        if (!x.host) continue;
        uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
        if (x.batch) {
            batch_dst_.push_back(to);
            batch_src_.push_back(x.host);
            batch_len_.push_back(x.bytes);
        } else {
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    if (direct) {   // one hop: the second card's memory into the staging, on the main card's copy stream
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToDevice, copy_);
    } else if (card >= 0) {
        cudaStreamWaitEvent(copy_, bounce_.out[(size_t) card * 2 + b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(bounce_slot(b, x.bk));
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
    }
    cudaEventRecord(copied_[b], copy_);
    core::progress_beat();   // the serve watchdog: experts of a mapped file were read from the drive just now
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    if (!(ok && core::memcpy_batch_async(batch_dst_, batch_src_, batch_len_, st))) {
        ok = false;
        for (size_t i = 0; i < batch_dst_.size(); ++i) cudaMemcpyAsync(batch_dst_[i], batch_src_[i], batch_len_[i], kind, st);
    }
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
}

void PromptPath::start(cudaStream_t st) {
    if (!staging_ || sweep_.is_open()) return;
    cudaEventRecord(done_[0], st);   // the chunk before's last reads of the staging come first
    cudaEventRecord(done_[1], st);
    for (int l = 0; l < std::min(2, m_.geo().n_moe); ++l) issue(l);
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, m.K, m.K, xq_, st);
    mx::Product p = one(m, xq_, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, up.K, up.K, xq_, st);
    mx::Product u = one(up, xq_, rows);
    u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
    u.relu2_rows = rows;
    u.relu2_cap = m_.geo().clamp;
    mx::run(u, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= xb_ [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, bool accumulate,
                         cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          xb_, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    bk::f32_to_bf16_bulk(x, xb_, n, st);
    gemm_xb(lat_down, g.n_latent, E, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, false, st);
    bf16_lo(x, xb_, n, st);
    gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

namespace {

// The products of the experts [e0, e1) over their sorted pairs, in at most `blocks` GEMM blocks (expert_products). `from`, a multiple
// of 128 at most their first pair: the hidden planes, of `max_pairs` rows, begin at that pair.
void range_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                    const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, int64_t max_pairs, int e0, int e1,
                    int64_t blocks, float* out, cudaStream_t st, int64_t from = 0) {
    if (blocks < 1) return;
    const int n = e1 - e0, LT = g.n_latent, F = g.n_ff_exp;
    // pair i's codes lie at i * F and its scales at rows * F + i * F / 32 from the planes' start: both land `from` rows earlier so
    void* const hidden = (uint8_t*) b.xq_h - from * F;
    const int64_t hidden_rows = max_pairs + from - from / 32;
    mx::plan_blocks(b.bounds + e0, n, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs + e0;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = n;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds + e0;
    up.blk_off = b.blk;
    up.blocks = blocks;
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = hidden;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = hidden_rows;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.blobs = dn_blobs + e0;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = hidden;
    dn.act_rows = hidden_rows;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

}  // namespace

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st) {
    bk::moe_sort(ids, rows, g.n_used, g.n_expert, b.sort_scr, b.bounds, b.tok, b.dst, b.exp, st);
    range_products(g, b, up_blobs, dn_blobs, xq_lat, lat_rows, max_pairs, 0, g.n_expert, mx::max_blocks(max_pairs, g.n_expert), out, st);
}

// A swept layer: its pairs sorted by expert, then the experts they chose a group at a time. The host waits here until the
// card has routed the layer's rows, so it reads no expert that no row chose.
void PromptPath::sweep(int l, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    std::string err;
    const auto need = [&](bool ok) {
        if (!ok) throw std::runtime_error("mistral5 prompt: " + err);
    };
    stopped_ = stopped_ || (stop_ && *stop_ && (*stop_)());
    if (stopped_) {
        cudaMemsetAsync(out, 0, (size_t) rows * g.n_used * g.n_latent * sizeof(float), st);
        return;
    }
    bk::moe_sort(ids, rows, g.n_used, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, eb_.exp, st);
    cudaMemcpyAsync(bounds_h_, eb_.bounds, (size_t) (NE + 1) * 4, cudaMemcpyDeviceToHost, st);
    cudaEventRecord(routed_, st);
    need(sweep_.wait(routed_, err));
    tick(kSort, st);
    if (profile_ && l == 0) layer_ms_.resize(layer_ms_.size() + (size_t) g.n_moe);
    tick_layer_ = l;
    (void) m_.experts()->follow_ram();   // a long prompt too leaves other programs their RAM
    sweep_.plan(l, bounds_h_, addr_.data());
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    for (int e = 0; e < NE; ++e) {
        const uint8_t* const a = addr_[(size_t) e];
        ptrs_h_[(size_t) e] = a;
        ptrs_h_[(size_t) (NE + e)] = a ? a + L.down_off : nullptr;
    }
    const void** const up = up_ptrs_ + (size_t) l * NE;
    const void** const dn = dn_ptrs_ + (size_t) l * NE;
    cudaMemcpyAsync((void*) up, ptrs_h_.data(), (size_t) NE * sizeof(void*), cudaMemcpyHostToDevice, st);   // (pageable: taken at once)
    cudaMemcpyAsync((void*) dn, ptrs_h_.data() + NE, (size_t) NE * sizeof(void*), cudaMemcpyHostToDevice, st);
    const int64_t cap = (int64_t) rows_ * g.n_used;   // the pairs the hidden planes hold: one chunk's
    need(sweep_.run(st, l + 1 < g.n_moe ? l + 1 : -1, [&](int e0, int e1) {
        for (int a = e0, z; a < e1; a = z) {
            const int64_t from = bounds_h_[a] / mx::kBlockTokens * mx::kBlockTokens;
            int64_t blocks = mx::max_blocks(bounds_h_[a + 1] - bounds_h_[a], 0);
            for (z = a + 1; z < e1 && bounds_h_[z + 1] - from <= cap; ++z) blocks += mx::max_blocks(bounds_h_[z + 1] - bounds_h_[z], 0);
            range_products(g, eb_, reinterpret_cast<const unsigned long long*>(up), reinterpret_cast<const unsigned long long*>(dn), xq_lat_,
                           rows, cap, a, z, blocks, out, st, from);
        }
        core::progress_beat();   // the serve watchdog: a group is in, the drive is slow and not stuck
    }, err));
}

void PromptPath::latent(const float* lat, int rows, cudaStream_t st) {
    const int LT = m_.geo().n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, xq_lat_, st);
}

void PromptPath::experts(int l, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    if (sweep_.is_open()) return sweep(l, ids, rows, out, st);
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), xq_lat_, rows, ids, rows,
                    (int64_t) rows * g.n_used, out, st);
    if (staging_ && !hold_) {   // only the last chunk releases the layer's staging
        cudaEventRecord(done_[l & 1], st);
        if (l + 2 < g.n_moe) issue(l + 2);
    }
}

}  // namespace basalt::models::mistral5
