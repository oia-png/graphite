// src/models/mistral5/prompt.hpp - the Mistral 5 prompt path (one for every session; one read at a time): a read of more rows than a window runs in chunks of
// up to kMaxChunk rows (fewer for a shorter read: the buffers are sized to it), each one forward of the session's blocks
// over chunk-wide buffers (the DeltaProduct states kept as the rows go). The MXFP8 products run on the FP8 block-scaled
// tensor cores (prefill/moe_mxfp8.hpp), the BF16 ones on cuBLAS with the rows rounded to BF16, the routed experts' MXFP4
// codes widened to E4M3 against MXFP8 rows on the same tensor cores (W4A8), grouped by expert and read in place: the
// card's from the tier, the others copied from the RAM tier into a staging two layers ahead. The squared ReLU of the MLPs
// and the routed experts runs in the up product's epilogue, which writes the down product's MXFP8 rows. The path's
// buffers and the staging are borrowed from the tier's copies while prompts are read (ExpertTier::lend) and given back
// when the conversation decodes again (end). Where the card has no room to stage two layers whole, or the pack is not mapped
// (ExpertTier::visit_reads), a layer's experts pass a small staging a group at a time instead (core::ExpertSweep).
#pragma once

#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "basalt/core/expert_sweep.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

namespace basalt::kernels {
struct RouterArgs;
}

namespace basalt::models::mistral5 {

class Session;
struct Work;

/// The device buffers of a run of routed-expert products over up to max_pairs (row, slot) pairs.
struct ExpertBufs {
    void* sort_scr = nullptr;
    int32_t *bounds = nullptr, *tok = nullptr, *dst = nullptr, *exp = nullptr, *blk = nullptr;   // [n_expert + 1], [max_pairs] x 3, [n_expert + 1]
    void* xq_h = nullptr;   // MXFP8 planes of H [max_pairs][n_ff_exp]
    /// The MXFP8 hidden planes shared with the dense MLP and the mixer's projection.
    static size_t hidden_bytes(const Geometry& g, int rows);
};

/// The routed experts of `rows` rows' choices ids [rows][n_used] (a negative id: a pair another card computes, left out)
/// over the layer's blobs (device tables [n_expert] of the up and down matrices' addresses): the pairs sorted by expert,
/// the up product (W4A8) on the rows of xq_lat (MXFP8 planes of lat_rows latent rows, gathered by token) with the
/// squared ReLU into H's MXFP8 planes in its epilogue, the down product's FP32 rows to out [pair = row * n_used + slot]
/// [n_latent]. The buffers hold max_pairs pairs (rows * n_used at least) and size the products' grids.
void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st);

class PromptPath {
public:
    static constexpr int kMaxChunk = 16384;
    static constexpr int kHomeChunk = 8192;   // the chunk held beside the tier and elastic KV (as DeepSeek/ERNIE hold 8192)
    static constexpr int kMinChunk = 512;

    explicit PromptPath(Mistral5Model& m);
    ~PromptPath();
    bool init(std::string& err);
    /// The device bytes it keeps for good (the rest is borrowed while prompts are read).
    static uint64_t bytes(const Geometry&, int64_t) { return 0; }
    /// The device bytes of the prompt path's work buffers for a chunk of `rows` rows, beside its margin.
    /// `together`: a swept pass of that many chunks, whose experts run once for all of them.
    static uint64_t buffer_bytes(const Geometry& g, int64_t context, int rows, bool far, uint64_t keys = 0, int together = 1);
    /// The free device bytes held for at least kHomeChunk rows' buffers and margin (wider chunks use extra room).
    static uint64_t reserve_bytes(const Geometry& g, int64_t context, bool far);

    /// The experts a group of a swept layer holds (two groups are staged at a time).
    static constexpr int kSweepGroup = 16;

    /// Before a read of `rows` more rows: the tier lends the room, the buffers (for up to kMaxChunk of them) and the
    /// staging open and the experts' tables are written. Nothing when already begun with buffers that wide.
    /// On a memory shortage, restore the tier and set windows for the rest of this read.
    bool begin(cudaStream_t st, int rows, bool& windows, std::string& err);
    /// The rows a chunk of the open buffers takes.
    int chunk_rows() const { return rows_; }
    /// A pass: up to pass_cap() chunks of chunk_rows() rows, each with its own streams and rows (use), run block by
    /// block, so every chunk of the pass reads each layer's staged experts and those off the card are copied in once a
    /// pass rather than once a chunk. 1 when no expert is off the card or there is no room beside the buffers.
    int pass_cap() const { return (int) pass_streams_.size(); }
    /// The most chunks of a read handed to the path at once, so at most that many rows (times kMaxChunk) to begin().
    int pass_limit() const;
    /// The work's streams and rows to chunk `s` of the pass.
    void use(int s);
    /// The first position of that chunk's rows, as stage() took them.
    int64_t first() const { return pass_first_[now_]; }
    /// Whether a pass's chunks share one sweep of each layer's experts: every chunk of it routes first (its choices, weights and
    /// latent rows are kept beside each other), then pass_experts runs the pass's rows, then every chunk goes on with its outputs.
    bool together() const { return pass_ex_ != nullptr; }
    void pass_experts(int l, int rows, cudaStream_t st);
    /// Keep each layer's staging after its experts run: every chunk of a pass but its last.
    void hold(bool h) { hold_ = h; }
    /// The room back to the tier (its copies refilled); before a window decodes.
    bool end(cudaStream_t st, std::string& err);
    /// The output head's place for the answers that follow (--exp head-ram): `ram`, in page-locked RAM, its room on the card
    /// the expert tier's; else on the card, where the tier lends it the room. Between windows. It may stay where it was when
    /// there is no room. False with `err` when the head's bytes or the tier's tables are lost.
    bool head_home(bool ram, cudaStream_t st, std::string& err);
    bool began() const { return began_; }
    /// `f` runs once, when the path's room is free again and before the tier takes it (null: forgotten); until then buffers that
    /// open hold `keys` bytes of indexer keys.
    void on_room(std::function<bool(std::string&)> f, uint64_t keys = 0) {
        room_ = std::move(f);
        keys_ = keys;
    }
    /// A swept pass asks `stop` (null: nobody) once a layer; after a yes the rest of the pass reads no expert and its rows
    /// are worth nothing (stopped()).
    void stop_on(const std::function<bool()>* stop) {
        stop_ = stop;
        stopped_ = false;
    }
    bool stopped() const { return stopped_; }
    /// The device bytes the open buffers and staging hold (0 when not begun): room the prompt already took.
    uint64_t held_bytes() const;
    Work& work() { return *w_; }

    /// The chunk's tokens (null: picture rows) and positions pos0.. to the work's io.
    bool stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st, std::string& err);
    /// The first two MoE layers' staging copies, at a chunk's start.
    void start(cudaStream_t st);
    /// y [rows][m.rows] = x [rows][m.K] . m^T on the FP8 tensor cores.
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][down.rows] = relu2(x . up^T) . down^T (the squared ReLU with the model's soft clamp): H goes from the up
    /// product's epilogue to MXFP8 planes, never to FP32 rows.
    void mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][ld_y] = x [rows][K] . w^T (w BF16 [n_out][K], K at most the model width) on the BF16 tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The router and the latent projection of the rows' normed inputs `x` [rows][n_embd]: x rounded to BF16 once for
    /// both products (lat [rows][n_latent] = x . lat_down^T); the router's scores from x's BF16 split hi + lo (two
    /// products, near-FP32), then its choice (ids, rw) as kernels::router_select makes it.
    void route(const float* x, int rows, const uint16_t* router, const float* bias, const basalt::kernels::RouterArgs& ra,
               const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st);
    /// A MoE layer's latent rows `lat` [rows][n_latent] rounded to its experts' MXFP8 input planes (lat_planes()).
    void latent(const float* lat, int rows, cudaStream_t st);
    const void* lat_planes() const { return xq_lat_; }
    /// The routed experts of MoE layer `l` on the planes latent() wrote: choices `ids` [rows][k] (expert_products) into
    /// `out` [rows * k][n_latent] (row r * k + slot); then the layer's staging is free for the layer two after it.
    void experts(int l, const int32_t* ids, int rows, float* out, cudaStream_t st);

    /// --exp prefill_profile=1: the wall time since the last tick goes to `part`, the stream drained first (the parts then no
    /// longer overlap: their sum is more than a read without it takes). end() logs the read's sums.
    enum Part { kStep, kMixer, kKeys, kScores, kTopK, kFetch, kAttend, kAttnOut, kRoute, kSort, kExperts, kCombine, kShared, kMlp, kRest, kParts };
    /// Rows of the past brought to the card for a chunk's attention (Session::attend_far); end() logs their sum.
    void fetched(uint64_t bytes) { ++far_passes_, far_bytes_ += bytes; }
    /// A pass whose keys idx_select chose: its rows, and those it left to a full scan.
    void picked(int rows, int left) { picked_ += (uint64_t) rows, picked_left_ += (uint64_t) left; }
    void tick(Part part, cudaStream_t st) {
        if (profile_) tick_now(part, st);
    }

private:
    void tick_now(Part part, cudaStream_t st);
    bool profile_ = false;
    double part_ms_[kParts] = {};
    int tick_layer_ = 0;
    std::vector<double> layer_ms_;   ///< of kExperts, by pass and the experts' layer
    uint64_t far_passes_ = 0, far_bytes_ = 0;
    uint64_t picked_ = 0, picked_left_ = 0;
    std::chrono::steady_clock::time_point tick_at_;
    void gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, bool accumulate,
                 cudaStream_t st);
    void plan_rows(int rows, cudaStream_t st);
    prefill::mxfp8::Product one(const Mx8& m, const void* act, int rows) const;
    void issue(int l);
    bool head_back(std::string& err);
    bool head_stuck_ = false;   // the card had no room for the head's return
    /// begin() where a layer's experts pass the staging in groups: the chunk takes all the room the tier can lend beside it.
    bool begin_swept(cudaStream_t st, int rows, int all, bool& windows, std::string& err);
    void sweep(int l, const int32_t* ids, int rows, float* out, cudaStream_t st);
    /// No room for a chunk: the tier takes its slots back and the read goes on in decode windows.
    bool fall_back(cudaStream_t st, bool& windows, std::string& err);
    cudaError_t alloc_all();
    bool restore_tier(cudaStream_t st, std::string& err);
    std::function<bool(std::string&)> room_;
    uint64_t keys_ = 0;
    void free_all();
    uint64_t work_bytes(int R, int together = 1) const;

    Mistral5Model& m_;
    std::unique_ptr<Work> w_;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {}, staged_ = nullptr;
    int32_t* io_h_ = nullptr;           // pinned [2][kMaxChunk]
    std::vector<void*> bufs_;
    bool began_ = false;
    int rows_ = 0;                      // the open buffers' rows
    int fit_ = kMaxChunk;               // the widest buffers the card had room for in this read
    // the buffers of the products
    int32_t *bounds1_ = nullptr, *blk1_ = nullptr;   // {0, rows} and its GEMM blocks, for plan_rows_ rows
    int plan_rows_ = 0;
    void* xq_ = nullptr;                             // MXFP8 planes of a product's input
    uint16_t* xb_ = nullptr;                         // a BF16 product's input rows (the same bytes)
    void* blas_ = nullptr;                           // cublasHandle_t
    void* blas_ws_ = nullptr;
    ExpertBufs eb_;
    void* xq_lat_ = nullptr;
    // the experts: [n_moe][n_expert] up and down matrix addresses; the staging of two layers' experts off the card
    const void** up_ptrs_ = nullptr;
    const void** dn_ptrs_ = nullptr;
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;
    struct Staged {
        int k;
        const uint8_t* host;      // null: homed on a second card (gpu-mode peer), copied in through bounce_
        uint64_t bytes;
        const uint8_t* peer = nullptr;
        int card = -1, bk = -1;   // its second card (ExpertTier::peers) and slot in the bounce
        bool batch = false;       // `host` is page-locked memory: copied in with the layer's others in one batched call
    };
    // A second card's homes have no RAM place: each crosses to page-locked memory on that card's own link, then to the
    // staging on the main card's, as the RAM tier's do (no peer access between the cards; cudaMemcpyPeer through the
    // host runs one leg after the other, slower). Pinned at init for two layers of the most homes a card holds.
    struct Bounce {
        std::vector<cudaStream_t> st;   // [card] on that card
        std::vector<cudaEvent_t> out;   // [card * 2 + layer parity] its copies out landed
        uint8_t* host = nullptr;        // [2][n] slots
        int n = 0;
    } bounce_;
    bool open_bounce(std::string& err);
    uint8_t* bounce_slot(int b, int j) const { return bounce_.host + ((size_t) b * bounce_.n + j) * m_.stage_slot(); }
    std::vector<std::vector<Staged>> ram_;           // [moe layer] the experts copied in, by staging slot
    // a swept read: the layer's bounds on the host once its rows are routed, its experts' addresses
    core::ExpertSweep sweep_;
    const std::function<bool()>* stop_ = nullptr;
    bool stopped_ = false;
    int32_t* bounds_h_ = nullptr;                    // pinned [n_expert + 1]
    cudaEvent_t routed_ = nullptr;
    std::vector<const uint8_t*> addr_;               // [n_expert]
    std::vector<const void*> ptrs_h_;                // [2][n_expert] up, down
    // the pass: each chunk's streams [rows_][kStreams][E] and rows [2][rows_] (chunk 0's are the work's own)
    static constexpr int kMaxPass = 64;
    static constexpr int kPassChunks = 3;   // the chunks of a pass at most: a stop waits for the pass in hand
    int pass_ = 1;                          // the chunks of a swept pass; with several, their rows of the experts one after the other:
    int32_t* pass_ids_ = nullptr;           // the choices [rows][n_used]
    float *pass_rw_ = nullptr, *pass_lat_ = nullptr, *pass_ex_ = nullptr;   // weights, latent rows, the experts' outputs [rows * n_used][n_latent]
    std::vector<float*> pass_streams_;
    std::vector<int32_t*> pass_io_;
    int64_t pass_first_[kMaxPass] = {};
    int now_ = 0;                           // the chunk the work points at
    bool hold_ = false;
    // the copies of one layer in one direction, queued by issue() as one batched call (flush_copies)
    std::vector<void*> batch_dst_;
    std::vector<const void*> batch_src_;
    std::vector<size_t> batch_len_;
    bool batch_ok_[3] = {true, true, true};          // [0 out to the bounce, 1 in to the staging, 2 card to card] the runtime took a batched copy
    std::vector<char> direct_;                       // [second card] its experts go card to card: each card reaches the other
    void flush_copies(cudaMemcpyKind kind, cudaStream_t st);
};

}  // namespace basalt::models::mistral5
