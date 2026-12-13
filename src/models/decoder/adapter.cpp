// src/models/decoder/adapter.cpp - the Llama-like dense decoders (GGUF architectures llama, qwen2, qwen3) on the shared
// dense stack: geometry and weights from the GGUF the pack wraps, one card, no drafter (docs/design/families.md).
//
// What differs between the three is read from the tensors: q/k norms (qwen3), q/k/v biases (qwen2), a separate head or
// the embedding tied to it. Llama's GGUF keeps q and k with the rotary pairs interleaved (llama.cpp's NORM rope, the
// converter's permutation of the Hugging Face rows); the dense stack rotates split halves (NEOX), so those rows are put
// back in the Hugging Face order once the weights have landed, which is exact for every quant type (blocks run along a
// row). Llama 3's rope_freqs divide the pairs' frequencies.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/rope_flags.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/program/glm_forms.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/spec/gru_drafter.hpp"
#include "basalt/spec/text_state.hpp"
#include "basalt/spec/markov_table.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace basalt::models::decoder {
namespace {

constexpr int kTypeF32 = 0, kTypeBf16 = 30;
constexpr int kMaxRunning = 16;  // slots: their windows run as one batch, their cells come from the KV pool
constexpr int kMaxWindow = 32;   // dense::kWindow: the rows a decode window holds
constexpr int kLookupWindow = 8; // the default window for prompt-lookup drafts and a draft model's

const MetaValue* key(const GgufFile& g, const std::string& arch, const char* suffix) { return g.get(arch + "." + suffix); }
uint64_t key_u(const GgufFile& g, const std::string& arch, const char* suffix) {
    const MetaValue* v = key(g, arch, suffix);
    return v ? v->u : 0;
}
std::string arch_of(const GgufFile& g) {
    const MetaValue* a = g.get("general.architecture");
    return a ? a->s : std::string();
}
bool known_arch(const std::string& a) { return a == "llama" || a == "qwen2" || a == "qwen3"; }

// the head width: attention.key_length, else the embedding width over the heads
int head_dim_of(const GgufFile& g, const std::string& arch) {
    const uint64_t k = key_u(g, arch, "attention.key_length");
    const uint64_t h = key_u(g, arch, "attention.head_count");
    return (int) (k ? k : h ? key_u(g, arch, "embedding_length") / h : 0);
}

std::string validate_meta(const GgufFile& g) {
    const std::string arch = arch_of(g);
    if (!known_arch(arch)) return "architecture is '" + arch + "', this adapter takes llama, qwen2 and qwen3";
    for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "attention.head_count"})
        if (key_u(g, arch, k) == 0) return "missing or zero " + arch + "." + k;
    if (key_u(g, arch, "expert_count") > 0) return arch + " with routed experts is not supported yet";
    if (key_u(g, arch, "attention.sliding_window") > 0) return "a sliding attention window is not supported yet";
    const int hd = head_dim_of(g, arch);
    if (hd != 64 && hd != 128 && hd != 256) return "attention heads " + std::to_string(hd) + " wide: the kernels take 64, 128 or 256";
    const MetaValue* v = key(g, arch, "attention.value_length");
    if (v && (int) v->u != hd) return "value heads of another width than the key heads";
    const MetaValue* model = g.get("tokenizer.ggml.model");
    if (!model || model->s != "gpt2") return "tokenizer '" + (model ? model->s : std::string("?")) + "': byte-level BPE (gpt2) only";
    const MetaValue* pre = g.get("tokenizer.ggml.pre");
    if (!pre || (pre->s != "qwen2" && pre->s != "llama-bpe"))
        return "pre-tokenizer '" + (pre ? pre->s : std::string("?")) + "': qwen2 and llama-bpe only";
    if (!g.get("tokenizer.ggml.tokens")) return "missing tokenizer.ggml.tokens";
    return {};
}

model::ModelDesc describe_meta(const GgufFile& g) {
    const std::string arch = arch_of(g);
    model::ModelDesc d;
    d.arch = arch;
    d.n_layers = (int64_t) key_u(g, arch, "block_count");
    d.n_embd = (int64_t) key_u(g, arch, "embedding_length");
    d.context_length = (int64_t) key_u(g, arch, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

dense::Geometry geometry(const GgufFile& g, std::string& err) {
    const std::string arch = arch_of(g);
    dense::Geometry o;
    o.n_layers = (int) key_u(g, arch, "block_count");
    o.n_embd = (int) key_u(g, arch, "embedding_length");
    o.n_ff = (int) key_u(g, arch, "feed_forward_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) o.n_vocab = (int) t->count;
    o.n_head = (int) key_u(g, arch, "attention.head_count");
    o.n_kv = (int) key_u(g, arch, "attention.head_count_kv");
    if (o.n_kv == 0) o.n_kv = o.n_head;
    o.head_dim = head_dim_of(g, arch);
    o.context_length = (int64_t) key_u(g, arch, "context_length");
    if (const MetaValue* e = key(g, arch, "attention.layer_norm_rms_epsilon")) o.eps = (float) e->num();
    o.rope.rot = (int) key_u(g, arch, "rope.dimension_count");
    if (o.rope.rot == 0) o.rope.rot = o.head_dim;
    o.rope.theta = 10000.0f;
    if (const MetaValue* f = key(g, arch, "rope.freq_base")) o.rope.theta = (float) f->num();
    o.attn_gated = false;
    o.kinds.assign((size_t) o.n_layers, dense::Mixer::Attention);
    err = o.check();
    return o;
}

// Llama's q or k rows back in the Hugging Face order (the NEOX pairs the stack rotates): within each head, the GGUF row
// 2 i + j is the Hugging Face row j * (hd / 2) + i. Device memory `w` of `heads` heads, `row_bytes` a row; `tmp` holds
// one matrix.
bool unpermute_rows(uint8_t* w, int heads, int hd, uint64_t row_bytes, uint8_t* tmp, std::string& err) {
    const uint64_t bytes = (uint64_t) heads * hd * row_bytes;
    if (cudaMemcpy(tmp, w, bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
        err = std::string("decoder: copying a q/k matrix: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const int half = hd / 2;
    for (int h = 0; h < heads; ++h)
        for (int j = 0; j < 2; ++j) {
            // source rows h hd + j, + 2, + 4, ... (pitch two rows) to the contiguous rows h hd + j half ..
            const uint8_t* src = tmp + ((uint64_t) h * hd + j) * row_bytes;
            uint8_t* dst = w + ((uint64_t) h * hd + (uint64_t) j * half) * row_bytes;
            if (cudaMemcpy2D(dst, row_bytes, src, 2 * row_bytes, row_bytes, half, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                err = std::string("decoder: reordering q/k rows: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
    return true;
}

class Loaded final : public model::LoadedModel {
public:
    ~Loaded() override {
        model_.reset();
        if (block_) cudaFree(block_);
        if (embd_raw_ && !embd_raw_is_head_) cudaFree(embd_raw_);
        if (embd_) cudaFreeHost(embd_);
    }
    const model::ModelDesc& desc() const override { return desc_; }

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>&) override {
        std::string err;
        if (req.paths.empty()) return {model::Status::Error, "decoder: no model path"};
        if (req.gpus.cards.size() > 1) return {model::Status::Error, "decoder: one card only for now"};
        if (!req.draft_model.empty() && !plan_draft(req, reads, err)) return {model::Status::Error, err};
        if (!plan_load(req, reads, err)) return {model::Status::Error, err};
        return {};
    }

    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override {
        std::string err;
        if (draft_) {   // the draft model's weights ready before the target's sessions make its sessions
            if (!draft_->finish_weights(err) || !dense::attach_drafter(*draft_->model_, err)) return {model::Status::Error, err};
        }
        if (!finish_weights(err)) return {model::Status::Error, err};
        if (!dense::attach_drafter(*model_, err)) return {model::Status::Error, err};
        const uint64_t reserve = (uint64_t) std::max(req.vram_reserve_mib, 0) << 20;
        const int slots = draft_ ? 1 : std::max(req.sessions, 1);   // a draft model: one slot (its sessions keep their own cells)
        for (int i = 0; i < slots; ++i) {
            // with the KV pool a slot costs nothing idle: the slots past the first are made while the pool still holds
            // one conversation of the whole context (running slots are admitted by its pages)
            if (i > 0 && !dense::room_for_session(*model_, reserve)) {
                basalt::log::info("basalt decoder", "%d slots of %d: the next would leave the KV pool short of one conversation "
                                  "of the whole context", i, req.sessions);
                break;
            }
            std::unique_ptr<model::ModelSession> s = dense::make_session(*model_, err);
            if (!s) return {model::Status::Error, err};
            sessions.push_back(std::move(s));
        }
        if (!dense::size_kv_pool(*model_, reserve, err)) return {model::Status::Error, err};
        return {};
    }

private:
    // The draft model (--draft-model): its pack registered as a GGUF view (or the GGUF its companion pack names), loaded
    // by a Loaded of its own as one session's model without drafts and without a pool, its vocabulary checked against the
    // target's.
    bool plan_draft(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err) {
        core::ModelFile file;
        std::string dsrc;   // the draft pack, or the GGUF its companion pack leaves the weights in
        if (!file.open(req.draft_model, err) || !file.load_meta(err) || !file.tensor_source(dsrc, err)) {
            err = "decoder: --draft-model " + req.draft_model + ": " + err;
            return false;
        }
        const std::string& dpath = dsrc;
        const GgufFile dg(dpath), tg(req.paths.front());
        if (const std::string why = validate_meta(dg); !why.empty()) {
            err = "decoder: --draft-model " + dpath + ": " + why;
            return false;
        }
        const MetaValue* dt = dg.get("tokenizer.ggml.tokens");
        const MetaValue* tt = tg.get("tokenizer.ggml.tokens");
        bool same = dt && tt && dt->items.size() <= tt->items.size();
        for (size_t i = 0; same && i < dt->items.size(); ++i) same = dt->items[i].s == tt->items[i].s;
        if (!same) {
            err = "decoder: --draft-model " + dpath + " has another vocabulary than the model";
            return false;
        }
        model::LoadRequest dreq = req;
        dreq.paths = {dpath};
        dreq.sessions = 1;
        dreq.spec = 0;
        dreq.draft = false;
        dreq.draft_model.clear();
        dreq.kv_pool = false;
        dreq.vram_reserve_mib = 0;
        draft_ = std::make_unique<Loaded>();
        draft_->as_draft_ = true;
        if (!draft_->plan_load(dreq, reads, err)) return false;
        basalt::log::info("basalt decoder", "draft model %s: its greedy picks are the drafts, windows of up to %d rows", dpath.c_str(),
                          req.spec);
        return true;
    }

    bool plan_load(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err) {
        const std::string& path = req.paths.front();
        const GgufFile gg(path);
        arch_ = arch_of(gg);
        desc_ = describe_meta(gg);
        dense::Geometry g = geometry(gg, err);
        if (!err.empty()) {
            err = "decoder: " + err;
            return false;
        }
        g.rope.scaling.freq_base = g.rope.theta;
        g.rope.scaling.orig_ctx = (double) (g.context_length > 0 ? g.context_length : 4096);
        if (!model::resolve_rope_scaling(req.rope, model::rope_keys(gg, arch_), req.max_context, "basalt decoder", g.rope.scaling, err)) {
            err = "decoder: " + err;
            return false;
        }
        g.rope.theta = (float) g.rope.scaling.freq_base;
        const int64_t longest = g.rope.scaling.type == kernels::RopeScalingType::None
                                    ? g.context_length
                                    : (int64_t) (g.rope.scaling.orig_ctx / g.rope.scaling.freq_scale());
        if (longest > 0 && req.max_context > longest) {
            err = "decoder: --max-context " + std::to_string((long long) req.max_context) + " is beyond the model's " +
                  std::to_string((long long) longest);
            return false;
        }
        for (const TensorInfo& t : gg.tensors()) tensors_[t.name] = t;
        // Llama 3's rope_freqs: each pair's frequency divided by its factor
        if (const TensorInfo* rf = find("rope_freqs.weight")) {
            if ((int) rf->type != kTypeF32 || (int64_t) rf->elements() != g.rope.rot / 2) {
                err = "decoder: rope_freqs.weight is not F32 [rotary pairs]";
                return false;
            }
            const float* f = (const float*) gg.tensor_data(*rf);
            for (int i = 0; i < g.rope.rot / 2; ++i) g.rope.freq_factors[i] = f[i];
        }
        dense::Options o;
        o.max_context = req.max_context;
        o.sessions = std::max(req.sessions, 1);
        // no drafter of its own: windows of several rows verify the server's prompt-lookup drafts
        o.spec = req.spec;
        o.lookup = req.spec >= 2;
        o.draft_model = draft_ ? draft_->model_.get() : nullptr;
        if (!req.draft_table.empty() && !draft_) {
            if (!markov_.load(req.draft_table, err)) {
                err = "decoder: --draft-table: " + err;
                return false;
            }
            if (markov_.vocab() > g.n_vocab) {
                err = "decoder: --draft-table " + req.draft_table + " is for a vocabulary of " + std::to_string(markov_.vocab()) +
                      " rows, the model has " + std::to_string(g.n_vocab);
                return false;
            }
            o.markov = &markov_;
            basalt::log::info("basalt decoder", "Markov table %s: orders 1-%d, its walks are the drafts", req.draft_table.c_str(),
                              markov_.max_order());
        }
        if (!req.draft_gru.empty() && !draft_) {
            // one file, or a list "prose=A,code=B,think=C" (reasoning= is think=): a drafter for each kind of text
            std::map<std::string, std::string> by_kind;
            std::string first;
            for (size_t at = 0; at <= req.draft_gru.size();) {
                size_t end = req.draft_gru.find(',', at);
                if (end == std::string::npos) end = req.draft_gru.size();
                const std::string part = req.draft_gru.substr(at, end - at);
                at = end + 1;
                if (part.empty()) continue;
                const size_t eq = part.find('=');
                std::string kind = eq == std::string::npos ? "prose" : part.substr(0, eq);
                const std::string path = eq == std::string::npos ? part : part.substr(eq + 1);
                if (kind == "reasoning") kind = "think";
                if (kind != "prose" && kind != "code" && kind != "think") {
                    err = "decoder: --draft-gru: unknown kind " + kind + " (prose, code, think)";
                    return false;
                }
                by_kind[kind] = path;
                if (first.empty()) first = path;
            }
            const auto load_one = [&](spec::GruDrafter& d, const std::string& path) {
                if (!d.load(path, err)) {
                    err = "decoder: --draft-gru " + path + ": " + err;
                    return false;
                }
                if (d.n_embd() != g.n_embd || d.max_token() >= g.n_vocab) {
                    err = "decoder: --draft-gru " + path + " was trained for another model (width " + std::to_string(d.n_embd()) +
                          ", this one " + std::to_string(g.n_embd) + ")";
                    return false;
                }
                basalt::log::info("basalt decoder", "GRU drafter %s: %d entries, its chains are the drafts (floor %.2f)", path.c_str(),
                                  d.vocab(), (double) req.draft_gru_floor);
                return true;
            };
            if (!load_one(gru_, by_kind.count("prose") ? by_kind["prose"] : first)) return false;
            o.gru = &gru_;
            o.gru_floor = req.draft_gru_floor;
            if (by_kind.count("code")) {
                if (!load_one(gru_code_, by_kind["code"])) return false;
                o.gru_code = &gru_code_;
            }
            if (by_kind.count("think")) {
                if (!load_one(gru_think_, by_kind["think"])) return false;
                o.gru_think = &gru_think_;
            }
            if (o.gru_code || o.gru_think) {   // the vocabulary's classes: where code and reasoning begin and end
                const GgufFile tg(req.paths.front());
                const MetaValue* tt = tg.get("tokenizer.ggml.tokens");
                if (!tt) {
                    err = "decoder: --draft-gru by kind needs the model's vocabulary";
                    return false;
                }
                const std::vector<std::string> vocab = tg.string_array("tokenizer.ggml.tokens");   // all of it, not get()'s sample
                token_classes_.resize(vocab.size());
                int marks = 0;
                for (size_t i = 0; i < vocab.size(); ++i) marks += (token_classes_[i] = spec::token_class(vocab[i])) != 0;
                o.token_classes = token_classes_.data();
                o.n_token_classes = (int64_t) token_classes_.size();
                basalt::log::info("basalt decoder", "GRU drafters by kind of text: prose%s%s (%d tokens mark a kind's start or end)",
                                  o.gru_code ? ", code" : "", o.gru_think ? ", think" : "", marks);
            }
        }
        if (req.kv_window > 0) {   // the far tier: one conversation (the batched windows read no pages)
            o.far_window = req.kv_window;
            o.far_mag = req.kv_magnifier;
            o.far_dir = req.kv_archive_dir;
            o.sessions = 1;
        }
        if (draft_) o.sessions = 1;
        o.arch = arch_;
        o.kv_pool = req.kv_pool && !as_draft_;   // a draft model's sessions keep their own cells
        if (!req.kv.empty() && req.kv != "fp16") {
            err = "decoder: --kv " + req.kv + ": the fp16 cache only for now";
            return false;
        }
        // a drafter layer of the model's shape (--draft-mtp): its tensors from a GGUF of their own, beside the model's
        std::unique_ptr<GgufFile> mg;
        std::map<std::string, TensorInfo> mtp_tensors;
        if (!req.draft_mtp.empty() && !as_draft_) {
            if (draft_ || !req.draft_gru.empty() || !req.draft_table.empty()) {
                err = "decoder: --draft-mtp is the only drafter of a model (no --draft-model, --draft-gru or --draft-table with it)";
                return false;
            }
            mg = std::make_unique<GgufFile>(req.draft_mtp);
            const auto num = [&](const char* k) {
                const MetaValue* v = mg->get(k);
                return v ? (int64_t) v->num() : (int64_t) -1;
            };
            if (num("mtp.embedding_length") != g.n_embd || num("mtp.head_count") != g.n_head || num("mtp.head_count_kv") != g.n_kv ||
                num("mtp.key_length") != g.head_dim || num("mtp.feed_forward_length") != g.n_ff) {
                err = "decoder: --draft-mtp " + req.draft_mtp + " is not of this model's shape";
                return false;
            }
            for (const TensorInfo& t : mg->tensors()) mtp_tensors[t.name] = t;
        }
        // one allocation for every tensor the stack reads from the card
        uint64_t bytes = 0;
        for (const auto& [name, t] : tensors_)
            if (on_card(name)) bytes += (tensor_payload_bytes(t) + read_past(t) + 255) & ~(uint64_t) 255;
        for (const auto& [name, t] : mtp_tensors) bytes += (tensor_payload_bytes(t) + read_past(t) + 255) & ~(uint64_t) 255;
        if (cudaMalloc((void**) &block_, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "decoder: out of device memory for " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB of weights";
            return false;
        }
        block_size_ = bytes;
        file_ = reads_.file(path);
        path_data_ = gg.data_start();
        const int H = g.n_embd, AQ = g.n_head * g.head_dim, KV = g.n_kv * g.head_dim;
        dense::Weights w;
        // the token embedding: its own type read to the card, turned into BF16 rows in page-locked RAM at attach
        const TensorInfo* te = find("token_embd.weight");
        if (!te || (int64_t) te->elements() != (int64_t) H * g.n_vocab || te->shape[0] != (uint64_t) H) {
            err = "decoder: token_embd.weight is missing or not [n_embd x n_vocab]";
            return false;
        }
        if ((int) te->type != kTypeBf16 && !kernels::dequant_bf16_supported((int) te->type)) {
            err = std::string("decoder: token_embd.weight is ") + te->type_name() + ", which the BF16 conversion does not read";
            return false;
        }
        embd_type_ = (int) te->type;
        embd_rows_ = g.n_vocab;
        embd_cols_ = H;
        const uint64_t embd_bf16 = (uint64_t) H * g.n_vocab * 2;
        if (cudaHostAlloc(&embd_, embd_bf16, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "decoder: out of page-locked memory for the token embedding";
            return false;
        }
        void* dev_embd = nullptr;
        if (cudaHostGetDevicePointer(&dev_embd, embd_, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "decoder: cannot map page-locked memory for the token embedding";
            return false;
        }
        w.embd = (const uint16_t*) dev_embd;
        // a head of its own, else the embedding in its own type
        embd_raw_is_head_ = find("output.weight") == nullptr;
        if (embd_raw_is_head_) {
            embd_raw_ = (uint8_t*) upload(*te, err);
            if (!embd_raw_) return false;
            w.head = linear_of(*te, g.n_vocab, H, embd_raw_);
        } else {
            const uint64_t n = tensor_payload_bytes(*te);
            if (cudaMalloc((void**) &embd_raw_, n) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "decoder: out of device memory for the token embedding's conversion";
                return false;
            }
            queue(*te, embd_raw_);
            if (!linear("output", g.n_vocab, H, w.head, err)) return false;
        }
        w.out_norm = floats("output_norm.weight", H, err);
        if (!w.out_norm) return false;
        const bool qk_norm = find("blk.0.attn_q_norm.weight") != nullptr;
        const bool qkv_bias = find("blk.0.attn_q.bias") != nullptr;
        for (int il = 0; il < g.n_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            dense::Layer L;
            L.kind = dense::Mixer::Attention;
            L.attn_norm = floats(p + "attn_norm.weight", H, err);
            L.ffn_norm = floats(p + "ffn_norm.weight", H, err);
            if (!L.attn_norm || !L.ffn_norm) return false;
            if (!linear(p + "attn_q", AQ, H, L.q, err) || !linear(p + "attn_k", KV, H, L.k, err) ||
                !linear(p + "attn_v", KV, H, L.v, err) || !linear(p + "attn_output", H, AQ, L.o, err) ||
                !linear(p + "ffn_gate", g.n_ff, H, L.gate, err) || !linear(p + "ffn_up", g.n_ff, H, L.up, err) ||
                !linear(p + "ffn_down", H, g.n_ff, L.down, err))
                return false;
            if (qk_norm) {
                L.q_norm = floats(p + "attn_q_norm.weight", g.head_dim, err);
                L.k_norm = floats(p + "attn_k_norm.weight", g.head_dim, err);
                if (!L.q_norm || !L.k_norm) return false;
            }
            if (qkv_bias) {
                L.q_bias = floats(p + "attn_q.bias", AQ, err);
                L.k_bias = floats(p + "attn_k.bias", KV, err);
                L.v_bias = floats(p + "attn_v.bias", KV, err);
                if (!L.q_bias || !L.k_bias || !L.v_bias) return false;
            }
            if (arch_ == "llama") {   // their rows to reorder once landed
                permute_.push_back({(uint8_t*) L.q.w, g.n_head, row_bytes(L.q)});
                permute_.push_back({(uint8_t*) L.k.w, g.n_kv, row_bytes(L.k)});
            }
            w.layers.push_back(L);
        }
        if (mg) {   // the drafter layer: its tensors read from its own file
            const int keep_file = file_;
            const uint64_t keep_data = path_data_;
            std::map<std::string, TensorInfo> keep = std::move(tensors_);
            tensors_ = std::move(mtp_tensors);
            file_ = reads_.file(req.draft_mtp);
            path_data_ = mg->data_start();
            dense::Mtp& d = w.mtp;
            dense::Layer& L = d.layer;
            L.kind = dense::Mixer::Attention;
            d.norm_e = floats("mtp.pre_fc_norm_embedding.weight", H, err);
            d.norm_h = floats("mtp.pre_fc_norm_hidden.weight", H, err);
            d.norm = floats("mtp.norm.weight", H, err);
            L.attn_norm = floats("mtp.attn_norm.weight", H, err);
            L.ffn_norm = floats("mtp.post_attention_norm.weight", H, err);
            L.q_norm = floats("mtp.attn_q_norm.weight", g.head_dim, err);
            L.k_norm = floats("mtp.attn_k_norm.weight", g.head_dim, err);
            const bool ok = d.norm_e && d.norm_h && d.norm && L.attn_norm && L.ffn_norm && L.q_norm && L.k_norm &&
                            linear("mtp.fc", H, 2 * H, d.fc, err) && linear("mtp.attn_q", AQ, H, L.q, err) &&
                            linear("mtp.attn_k", KV, H, L.k, err) && linear("mtp.attn_v", KV, H, L.v, err) &&
                            linear("mtp.attn_output", H, AQ, L.o, err) && linear("mtp.ffn_gate", g.n_ff, H, L.gate, err) &&
                            linear("mtp.ffn_up", g.n_ff, H, L.up, err) && linear("mtp.ffn_down", H, g.n_ff, L.down, err);
            tensors_ = std::move(keep);
            file_ = keep_file;
            path_data_ = keep_data;
            if (!ok) {
                err = "decoder: --draft-mtp " + req.draft_mtp + ": " + err;
                return false;
            }
            d.present = true;
            o.drafter = dense::Drafter::Mtp;
            o.draft = true;
            basalt::log::info("basalt decoder", "MTP drafter layer %s: its chain from the model's own rows is the drafts",
                              req.draft_mtp.c_str());
        }
        head_dim_ = g.head_dim;
        size_t free_b = 0, total_b = 0;
        core::gpu_mem_info(&free_b, &total_b);
        basalt::log::info("basalt decoder", "%s: %d layers, %d heads (%d K/V) of %d, %zu tensors, %.2f GiB on the GPU, %.2f GiB "
                          "of BF16 embedding in page-locked RAM; %.2f GiB free", arch_.c_str(), g.n_layers, g.n_head, g.n_kv,
                          g.head_dim, n_tensors_, (double) used_ / 1073741824.0, (double) embd_bf16 / 1073741824.0,
                          (double) free_b / 1073741824.0);
        o.host_embedding_bytes = embd_bf16;
        o.gpu_weight_bytes = used_;
        const uint64_t need_b = dense::shared_bytes(g, o.max_context, o.kv_format(), o.kv_resident) +
                                dense::session_bytes(g, dense::exact_positions(o), o.drafter == dense::Drafter::Mtp, o.kv_format(),
                                                     o.kv_resident, 0, 0) +
                                dense::far_bytes(g, o);
        const uint64_t reserve = (uint64_t) std::max(req.vram_reserve_mib, 0) << 20;
        if (need_b + reserve + (256ull << 20) > free_b) {
            err = "decoder: a session of " + std::to_string((long long) o.max_context) + " cells needs " +
                  std::to_string((unsigned long long) (need_b >> 20)) + " MiB, " + std::to_string((unsigned long long) (free_b >> 20)) +
                  " MiB are free; lower --max-context";
            return false;
        }
        model_ = dense::make_model(g, w, o, err);
        if (!model_) return false;
        reads.append(reads_);
        return true;
    }

    // once the weights have landed: Llama's q/k rows reordered, the embedding to BF16 (its raw copy freed when it is not
    // the head)
    bool finish_weights(std::string& err) {
        uint64_t widest = 0;
        for (const Permute& p : permute_) widest = std::max(widest, (uint64_t) p.heads * head_dim_ * p.row_bytes);
        if (widest > 0) {
            uint8_t* tmp = nullptr;
            if (cudaMalloc((void**) &tmp, widest) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "decoder: no room to reorder the q/k rows";
                return false;
            }
            bool ok = true;
            for (const Permute& p : permute_)
                if (ok) ok = unpermute_rows(p.w, p.heads, head_dim_, p.row_bytes, tmp, err);
            cudaFree(tmp);
            if (!ok) return false;
        }
        void* dev_embd = nullptr;
        if (cudaHostGetDevicePointer(&dev_embd, embd_, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "decoder: cannot map the token embedding";
            return false;
        }
        if (embd_type_ == kTypeBf16) {
            if (cudaMemcpy(embd_, embd_raw_, (size_t) embd_rows_ * embd_cols_ * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = std::string("decoder: copying the embedding: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        } else {
            kernels::dequant_bf16(embd_type_, embd_raw_, 0, embd_rows_, embd_cols_, (uint16_t*) dev_embd, nullptr);
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = std::string("decoder: converting the embedding: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (!embd_raw_is_head_) {
            cudaFree(embd_raw_);
            embd_raw_ = nullptr;
        }
        return true;
    }

    bool on_card(const std::string& name) const {
        if (name == "token_embd.weight") return find("output.weight") == nullptr;   // the head when tied
        if (name == "rope_freqs.weight") return false;
        return name.starts_with("blk.") || name.starts_with("output");
    }

    const TensorInfo* find(const std::string& name) const {
        const auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }

    static uint64_t row_bytes(const dense::Linear& l) {
        int be = 0, bb = 0;
        if (l.rows <= 0 || !block_geometry((uint32_t) l.type, be, bb) || l.cols % be) return 0;
        return (uint64_t) (l.cols / be) * (uint64_t) bb;
    }
    static dense::Linear linear_of(const TensorInfo& t, int64_t rows, int64_t cols, const void* dev) {
        dense::Linear l;
        l.type = (int) t.type;
        l.rows = rows;
        l.cols = cols;
        l.w = dev;
        return l;
    }

    void* take(uint64_t bytes, const std::string& name, std::string& err) {
        const uint64_t need = (bytes + 255) & ~(uint64_t) 255;
        if (used_ + need > block_size_) {
            err = "decoder: " + name + " does not fit the weights' block";
            return nullptr;
        }
        void* d = block_ + used_;
        used_ += need;
        ++n_tensors_;
        return d;
    }
    void queue(const TensorInfo& t, void* dst) {
        core::LoadItem it;
        it.file = file_;
        it.off = path_data_ + t.offset;
        it.bytes = tensor_payload_bytes(t);
        it.dev = dst;
        cudaGetDevice(&it.device);
        reads_.add(it);
    }
    // the bytes MMQ reads past a matrix whose rows are not whole 256-value steps (Qwen2.5-0.5B's 896): zeros after it
    static uint64_t read_past(const TensorInfo& t) {
        if (t.shape.size() != 2 || !prefill::mmq::supported((int) t.type)) return 0;
        return prefill::mmq::read_past_bytes((int) t.type, (int64_t) t.shape[0]);
    }
    void* upload(const TensorInfo& t, std::string& err) {
        const uint64_t n = tensor_payload_bytes(t), pad = read_past(t);
        void* d = take(n + pad, t.name, err);
        if (d && pad && cudaMemset((uint8_t*) d + n, 0, pad) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "decoder: clearing the bytes after " + t.name;
            return nullptr;
        }
        if (d) queue(t, d);
        return d;
    }
    const float* floats(const std::string& name, int64_t elems, std::string& err) {
        const TensorInfo* t = find(name);
        if (!t || (int) t->type != kTypeF32 || (int64_t) t->elements() != elems) {
            err = "decoder: " + name + (t ? " is not F32 of the expected size" : " is missing");
            return nullptr;
        }
        return (const float*) upload(*t, err);
    }
    // `<base>.weight`, rows x cols in any ggml type the products read (MMQ's, or Q8_0 for the window GEMM)
    bool linear(const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err) {
        const TensorInfo* t = find(base + ".weight");
        if (!t || t->shape.size() != 2 || (int64_t) t->shape[0] != cols || (int64_t) t->shape[1] != rows) {
            err = "decoder: " + base + ".weight is " + (t ? "not [" + std::to_string((long long) cols) + " x " +
                                                             std::to_string((long long) rows) + "]" : std::string("missing"));
            return false;
        }
        void* d = upload(*t, err);
        if (!d) return false;
        l = linear_of(*t, rows, cols, d);
        return true;
    }

    struct Permute {
        uint8_t* w;
        int heads;
        uint64_t row_bytes;
    };
    model::ModelDesc desc_;
    std::string arch_;
    dense::ModelPtr model_;
    std::unique_ptr<Loaded> draft_;     // the draft model (--draft-model), or null
    spec::MarkovTable markov_;          // the Markov table (--draft-table), empty without one
    spec::GruDrafter gru_;              // the GRU drafter (--draft-gru), not loaded without one; prose's with several
    spec::GruDrafter gru_code_, gru_think_;   // the drafters of code and reasoning (--draft-gru code=..., think=...)
    std::vector<uint8_t> token_classes_;      // spec::token_class of every token, with drafters by kind
    bool as_draft_ = false;             // this is a draft model: its sessions keep their own cells
    std::map<std::string, TensorInfo> tensors_;
    core::LoadPlan reads_;
    int file_ = 0;
    uint64_t path_data_ = 0;
    uint8_t* block_ = nullptr;
    uint64_t block_size_ = 0, used_ = 0;
    size_t n_tensors_ = 0;
    void* embd_ = nullptr;             // BF16 rows, page-locked and mapped
    uint8_t* embd_raw_ = nullptr;      // the embedding in its own type on the card (the head when tied)
    bool embd_raw_is_head_ = false;
    int embd_type_ = 0;
    int64_t embd_rows_ = 0, embd_cols_ = 0;
    int head_dim_ = 0;
    std::vector<Permute> permute_;
};

class Adapter final : public model::ModelAdapter {
public:
    explicit Adapter(const char* arch) : arch_(arch) {}
    const char* arch() const override { return arch_; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Loaded>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", arch_}; }
    // Llama 3's split (llama.cpp LLAMA3, the glm4 regex) merges a piece that is a vocabulary entry as that entry
    PreTokenizer pretokenizer() const override {
        if (llama()) return {"llama-bpe", program::tokenizer::pretok_glm4, true};
        return {"qwen2", program::tokenizer::pretok_qwen2};
    }
    model::TokenNames token_names() const override {
        if (llama()) return {{"<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"}, "<|start_header_id|>", "", "", "assistant", "system"};
        return {{"<|endoftext|>", "<|im_end|>"}, "<|im_start|>", "", "", "assistant", "system"};
    }
    // Hermes calls for Qwen: <tool_call>\n{"name": NAME, "arguments": {...}}\n</tool_call>; Llama 3 writes the object alone
    // with "parameters"
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.json_args = true;
        if (llama()) {   // the reply is the object: { opens and } closes the call
            f.call_open = "{";
            f.call_close = "}";
            f.fn_mid = "\"name\": {name}, \"parameters\": ";
            f.name_in_args_only = true;
            f.trigger = "{\"name\"";
        } else {
            f.call_open = "<tool_call>\n";
            f.call_close = "\n</tool_call>";
            f.fn_mid = "{\"name\": {name}, \"arguments\": ";
            f.fn_close = "}";
            f.name_in_args_only = true;
            f.trigger = "<tool_call>";
        }
        return f;
    }
    int max_slots() const override { return kMaxRunning; }
    int quality_window() const override { return 0; }
    // the slots cost their buffers alone while every cell backs from the KV pool
    int pool_slots(const program::CommonOptions& o) const override { return o.kv_pool && o.kv_window <= 0 ? kMaxRunning : 1; }
    program::GpuModes gpu_modes() const override { return {}; }
    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        (void) code;
        if (model::parse_rope_flag(a, args, o.rope)) {}
        else if (a == "--kv") o.kv = args.next("--kv");
        else if (a == "--spec") { o.spec = std::atoi(args.next("--spec")); o.spec_given = true; }
        else if (a == "--suffix-draft") o.suffix_draft = std::max(0, std::atoi(args.next("--suffix-draft")));
        else if (a == "--draft-model") o.draft_model = args.next("--draft-model");
        else if (a == "--draft-table") o.draft_table = args.next("--draft-table");
        else if (a == "--draft-gru") o.draft_gru = args.next("--draft-gru");
        else if (a == "--draft-mtp") o.draft_mtp = args.next("--draft-mtp");
        else if (a == "--kv-window") o.kv_window = std::max(0LL, std::atoll(args.next("--kv-window")));
        else if (a == "--kv-magnifier-cells") o.kv_magnifier = std::max(0LL, std::atoll(args.next("--kv-magnifier-cells")));
        else if (a == "--kv-archive-dir") o.kv_archive_dir = args.next("--kv-archive-dir");
        else if (a == "--draft-gru-floor") o.draft_gru_floor = (float) std::atof(args.next("--draft-gru-floor"));
        else if (a == "--draft-log") basalt::core::diagnostics().draft_log = args.next("--draft-log");   // a line per verify window
        else if (a == "--exp") {   // experiment gates NAME=VALUE[,...] (basalt::core::exp_flag), as the qwen4exp family takes them
            const std::string list = args.next("--exp");
            for (size_t at = 0; at < list.size();) {
                size_t end = list.find(',', at);
                if (end == std::string::npos) end = list.size();
                const std::string kv = list.substr(at, end - at);
                at = end + 1;
                const size_t eq = kv.find('=');
                if (eq == std::string::npos || eq == 0) return false;
                basalt::core::diagnostics().exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
            }
        }
        else return false;
        return true;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "fp16") {
            basalt::log::error("basalt decoder", "--kv %s: the fp16 cache only for now", o.kv.c_str());
            return 2;
        }
        if (const auto code = model::check_rope_flags(o.rope, "basalt decoder")) return code;
        if (o.spec_given && (o.spec < 0 || o.spec > kMaxWindow)) {
            basalt::log::error("basalt decoder", "--spec %d: 0 (off) to %d", o.spec, kMaxWindow);
            return 2;
        }
        o.spec = planned_spec(o);
        return std::nullopt;
    }
    // no drafter of its own: the windows hold a draft model's picks (--draft-model) and the server's prompt-lookup drafts
    // (--suffix-draft, on by default)
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return o.suffix_draft > 0 || !o.draft_model.empty() || !o.draft_table.empty() || !o.draft_gru.empty() || !o.draft_mtp.empty()
                   ? kLookupWindow : 0;
    }

private:
    bool llama() const { return std::string(arch_) == "llama"; }
    const char* arch_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter(const char* arch) { return std::make_unique<Adapter>(arch); }

}  // namespace basalt::models::decoder

// One adapter, three architecture ids: the composition root finds each as basalt::models::<arch>::make_adapter().
namespace basalt::models::llama {
std::unique_ptr<model::ModelAdapter> make_adapter() { return decoder::make_adapter("llama"); }
}  // namespace basalt::models::llama
namespace basalt::models::qwen2 {
std::unique_ptr<model::ModelAdapter> make_adapter() { return decoder::make_adapter("qwen2"); }
}  // namespace basalt::models::qwen2
namespace basalt::models::qwen3 {
std::unique_ptr<model::ModelAdapter> make_adapter() { return decoder::make_adapter("qwen3"); }
}  // namespace basalt::models::qwen3
