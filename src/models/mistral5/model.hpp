// src/models/mistral5/model.hpp - a loaded Mistral 5 pack: the dense weights on the main card (MXFP8 products as released
// or rounded once from BF16, the router, the latent projections and the small products BF16), the token embedding in
// mapped host memory, the routed experts (MXFP4 as released) where core::ExpertTier places them.
#pragma once

#include "basalt/core/elastic_array.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/screened_head.hpp"
#include "basalt/core/token_table.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/spec/draft_ctx.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {
class TierExperts;
}

namespace basalt::models::mistral5 {
using core::TierExperts;

constexpr int64_t kDefaultContext = 32768;
constexpr int kMaxSecondCards = 5;   // --gpu-mode peer: the experts' blocks of layers on up to five cards beside the main one
/// MTP drafts after an anchor at most (the pack's depth caps it).
constexpr int kMaxDrafts = 3;
// a subset draft head's spare rows (spec::DraftCtx), of which a prompt may take kDraftCtxPromptRows; the target's picks
// are given rows kDraftCtxMin at a time
constexpr int64_t kDraftCtxRows = 512, kDraftCtxPromptRows = 384, kDraftCtxMin = 4;

/// An MXFP8 matrix (type 46) [rows][K] on the card.
struct Mx8 {
    const uint8_t* w = nullptr;
    int64_t rows = 0, K = 0;
};
/// A BF16 matrix [rows][K] on the card.
struct Bf16 {
    const uint16_t* w = nullptr;
    int64_t rows = 0, K = 0;
};
/// A block's port on the residual streams: its read logits, its write logits and its retention logits (kStreams each).
struct Ports {
    const float *read = nullptr, *write = nullptr, *retain = nullptr;
};

struct SdsaWeights {
    Mx8 qkv, out, idx_q;
    Bf16 idx_kw;   ///< the indexer's key projection (kIdxDim rows), its head weights, zero rows to a multiple of 16
    const float *q_norm = nullptr, *q_norm_b = nullptr, *k_norm = nullptr, *k_norm_b = nullptr;
};
struct GdpWeights {
    Mx8 in, out;
    Bf16 ab;       ///< the decay inputs (heads) and the steps' betas (heads x n)
    const float *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *norm = nullptr;
};
struct MoeWeights {
    int layer = -1;   ///< the experts' layer (the tier's index)
    const float *read = nullptr, *norm = nullptr, *bias = nullptr, *lat_norm = nullptr;
    Bf16 router, lat_down, lat_up;
    Mx8 sh_up, sh_down;
};
struct BlockWeights {
    Block b;
    int state = -1;   ///< the DeltaProduct's state index, or the sparse attention's cache index
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    Ports attn, ffn;
    GdpWeights gdp;
    SdsaWeights sdsa;
    Mx8 up, down;     ///< a dense MLP block's
    MoeWeights moe;   ///< layer -1: none
};
/// The MTP block: its input projection of [rms(embedding) | rms(hidden)], a sparse attention with BF16 caches, the
/// routed and shared experts, and its final norm before the model's head.
struct MtpWeights {
    const float *enorm = nullptr, *hnorm = nullptr, *norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    Mx8 eh;
    SdsaWeights sdsa;
    MoeWeights moe;
};

class PromptPath;
struct BatchScratch;

class Mistral5Model final : public model::LoadedModel {
public:
    Mistral5Model();
    ~Mistral5Model() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    model::PeerHooks* peer() const override;

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const std::vector<BlockWeights>& blocks() const { return blocks_; }
    const MtpWeights* mtp() const { return mtp_ ? &mtp_w_ : nullptr; }
    /// The token embedding: a window gathers from dev() by the numbers place() gives its tokens.
    core::TokenTable& embedding() const { return embd_; }
    const Mx8& head() const { return head_; }
    /// ... and its 2-bit copy, through which a draw reads only the rows it can reach (no copy: --exp head-screen=0).
    const core::HeadCopy& head_copy() const { return head_copy_; }
    /// Only an answer's rows read the head whole, so a long prompt has its room: aside, its bytes lie in page-locked RAM at the
    /// same addresses, where what reads them meanwhile reads them over the link. False with `err` when some stayed where they
    /// were; `keep_free`: the device bytes a return leaves free.
    bool head_aside(bool aside, uint64_t keep_free, std::string& err);
    uint64_t head_bytes_aside() const { return head_mem_.host_bytes(); }
    uint64_t head_mapped() const { return head_mem_.mapped(); }   ///< ... and on the card
    /// The head's place between prompts (--exp head-ram): in RAM while the draws read few of its rows, its room on the card the
    /// expert tier's; on the card for a request that needs it whole (PromptPath::head_home).
    bool head_moves() const { return head_moves_; }
    bool head_in_ram() const { return head_in_ram_; }
    void head_in_ram(bool ram) { head_in_ram_ = ram; }
    /// False once a move could not be undone: the head's bytes are not known to be anywhere, and nothing may read them.
    bool head_usable() const { return head_mem_.usable(); }
    /// The device bytes head_aside gives: 0 with several slots, whose answers go on between a prompt's chunks, and with
    /// --exp head-aside=0.
    uint64_t head_room() const;
    /// The MTP block's head: the rows of the draft vocabulary's tokens (draft_map: a row's token), else the whole head
    /// (draft_map null).
    const Mx8& draft_head() const { return dmap_ ? dhead_ : head_; }
    const int32_t* draft_map() const { return dmap_; }
    const uint8_t* head_screen() const { return head_screen_; }
    /// The draft head's context rows (a subset head): a request's prompt (`prompt`, may be null) and the target's pick
    /// (`pick`, -1 none) noted, the tokens the subset lacks given spare rows (their head rows, their 2-bit copy and their
    /// map entries rewritten on `stream`). Rows only ever hold a token's own row, so a slot's draft read alongside picks
    /// from rows that are some token's.
    void draft_ctx(const int32_t* prompt, int64_t n, int32_t pick, void* stream);
    const float* readout() const { return readout_; }
    const float* output_norm() const { return output_norm_; }
    KvFmt kv_fmt() const { return kv_; }
    /// --kv-window: the newest positions whose attention rows stay on the card; the older ones' lie in page-locked RAM at the
    /// same addresses (core::PooledKv::keep_window). 0: every position's on the card.
    int64_t kv_window() const { return window_; }
    int device() const { return device_; }
    const model::LoadRequest& flags() const { return flags_; }
    int drafts() const { return drafts_; }   ///< the MTP's drafts after an anchor (0: no drafting)
    core::ExpertTier* tier() const { return tier_.get(); }
    TierExperts* experts() const { return experts_.get(); }
    /// The experts a prompt stages a layer (0: every expert is on the card) and the bytes of each slot.
    int stage_experts() const { return stage_experts_; }
    uint64_t stage_slot() const { return stage_slot_; }
    bool experts_off() const;
    uint64_t weight_bytes() const { return weight_bytes_; }
    ImageEncoder& encoder() const { return vis_; }
    /// The slots a start runs (--max-running): each a session; with more than one, their windows batch.
    int slots() const { return slots_; }
    /// The rows of a batch window (every running slot's draft window side by side, at least a session window's kRows, at
    /// most kBatchCap); 0 with one slot. The experts' hand-off (TierExperts) and the peer's take this many rows.
    int batch_rows() const { return batch_rows_; }
    /// The rows a window of any kind holds at most: the hand-off's size.
    int window_rows() const { return batch_rows_ > kRows ? batch_rows_ : kRows; }
    /// What every session shares: one stream (so a slot's work never runs beside another's on the shared buffers), the
    /// prompt path, the batch window's scratch and graphs. Made with the first session.
    cudaStream_t stream() const { return stream_; }
    /// A window's routed experts run beside its mixer on side() (forked and joined with these events, one window at a time).
    cudaStream_t side() const { return side_; }
    cudaEvent_t fork_ev() const { return fork_ev_; }
    cudaEvent_t join_ev() const { return join_ev_; }
    PromptPath& prompt() const { return *prompt_; }
    BatchScratch& batch() const { return *batch_; }
    bool shared_init(std::string& err);
    /// The sessions' KV pool: one conversation of the whole context's cells and every slot's state (continuous.md).
    core::SharedKvPool& kv_pool() const { return kv_pool_; }
    int reserve_mib() const { return reserve_mib_; }
    /// Device bytes KV growth leaves free for a prompt chunk: a full-width chunk's buffers and the staging of the experts
    /// off the card, less what the open prompt path already holds; 0 when the card holds only copies, which a prompt
    /// borrows instead.
    uint64_t prompt_room() const;

private:
    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    /// `own`: the array to put it in, not yet open.
    /// ... and `ram`: its bytes in page-locked RAM, where there is room for them.
    bool mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m, std::string& err,
             core::ElasticArray* own = nullptr, bool ram = false);
    bool bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m, std::string& err);
    bool ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err);
    bool sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err);
    bool moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err);
    void* device_buf(uint64_t bytes);
    bool draft_vocab(std::string& err);
    bool screens(const model::LoadRequest& req) const;
    bool screen_head(uint64_t room, std::string& err);
    bool reads_experts(const model::LoadRequest& req, uint64_t table) const;
    /// `need`: the card's bytes beside the tier at the whole context, `first`: what of them the start leaves free.
    bool open_tier(const model::LoadRequest& req, uint64_t need, uint64_t first, core::LoadPlan& reads, std::string& err);

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<BlockWeights> blocks_;
    MtpWeights mtp_w_;
    bool mtp_ = false;
    int drafts_ = 0;
    std::vector<void*> dev_;
    uint16_t* embd_host_ = nullptr;    // the whole table in host memory, which embd_ reads (null: in VRAM, or on demand)
    mutable core::TokenTable embd_;
    Mx8 head_;
    core::ElasticArray head_mem_;      // the head's bytes
    core::HeadCopy head_copy_;
    bool head_moves_ = false, head_in_ram_ = false;
    Mx8 dhead_;
    int32_t* dmap_ = nullptr;
    uint8_t* head_screen_ = nullptr;   // the draft head's 2-bit copy (mx_screen)
    spec::DraftCtx dctx_;              // the subset head's spare rows: after its dbase_ own
    int64_t dbase_ = 0;
    int32_t* dctx_ids_ = nullptr;      // the spare rows' tokens, staged for their gather
    int32_t* dctx_host_ = nullptr;     // page-locked: their copy's source
    std::mutex dctx_mu_;
    float *readout_ = nullptr, *output_norm_ = nullptr;
    uint64_t weight_bytes_ = 0;
    KvFmt kv_ = KvFmt::Fp8;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext, window_ = 0;
    int reserve_mib_ = 0;
    uint64_t prompt_reserve_bytes_ = 0;
    std::unique_ptr<core::ExpertTier> tier_;
    std::unique_ptr<TierExperts> experts_;
    float* tier_rows_ = nullptr;
    int stage_experts_ = 0;
    uint64_t stage_slot_ = 0;
    mutable ImageEncoder vis_;
    int slots_ = 1, batch_rows_ = 0;
    cudaStream_t stream_ = nullptr, side_ = nullptr;
    cudaEvent_t fork_ev_ = nullptr, join_ev_ = nullptr;
    std::unique_ptr<PromptPath> prompt_;
    std::unique_ptr<BatchScratch> batch_;
    mutable core::SharedKvPool kv_pool_;
};

/// --draft-vocab FILE (empty: the shipped list; `none`: the whole head), set while the flags are read.
std::string& draft_vocab_file();
/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(Mistral5Model& model, std::string& err);
/// The bytes of a position's cells (every cache's, side by side); with --kv-window the attention rows' and the indexer keys',
/// each in a range of their own; and the device bytes of a slot's own state and graphs.
uint64_t cell_bytes(const Geometry& g, KvFmt kv, bool mtp);
uint64_t row_bytes(const Geometry& g, KvFmt kv, bool mtp);
uint64_t key_bytes(const Geometry& g, KvFmt kv, bool mtp);
uint64_t slot_bytes(const Geometry& g, bool mtp);
/// The device bytes of the batch window's shared scratch for `rows` rows (0: none).
uint64_t batch_bytes(const Geometry& g, int rows, int64_t context);

}  // namespace basalt::models::mistral5
