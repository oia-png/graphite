// tests/models/file_experts/glm5next.cpp - glm5next with part of its routed experts in the pack's file, on a small pack of
// random weights (needs a GPU). With the experts' places held fixed, the windows' lookups, the prompt's sweeps and the
// drafter's own lookups that read them around the file cache leave the logits and the drafts of a run over the mapped pack,
// bit for bit; with the places free, experts come onto the card, leave it for a loan and come back, each place with the bytes
// of its expert. Reads the drive cannot deliver leave the session working.
#include "basalt/core/expert_tier.hpp"
#include "support/tiny_run.hpp"
#include "support/tiny_tier.hpp"
#include "support/tiny_weights.hpp"
#include "models/glm5next/adapter.hpp"
#include "models/glm5next/forward.hpp"
#include "models/glm5next/model.hpp"
#include "models/glm5next/prompt_moe.hpp"
#include "models/glm5next/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

using namespace basalt;
using namespace basalt::testing;
using models::glm5next::GlmForward;
using models::glm5next::GlmModel;
using models::glm5next::GlmSession;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            if (++g_fail <= 20) std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
        }                                                                     \
    } while (0)

namespace {

// Block 0 is dense, 1 and 3 attend by KDA, 2 by sparse MLA, 4 is the drafter's. The kernels fix the latent, the head groups
// and the multiples of the other widths; an expert is as small as the formats' blocks take it.
constexpr int kBlocks = 5, kDense = 1, kDraft = kBlocks - 1, kExperts = 64, kUsed = 4, kVocab = 512, kContext = 4096;
constexpr uint64_t kEmbd = 256, kFf = 128, kFfShexp = 48;
constexpr uint64_t kHeads = 8, kHeadDim = 16, kInner = kHeads * kHeadDim, kConv = 4;
constexpr uint64_t kQLora = 16, kLatent = 512, kQk = 16, kV = 16, kIdxHeads = 2, kIdxDim = 16, kPool = 4;
constexpr int kDraftGu = GGML_TYPE_Q6_K, kDraftDown = GGML_TYPE_Q8_0;

bool is_mla(int block) { return block == 2 || block == kDraft; }

/// The experts of its layers are `ff_exp` wide, their down matrices in the format `down`.
bool write_pack(const std::string& path, uint64_t ff_exp, int down) {
    TinyPack p("glm5next");
    std::string geo;
    const auto key = [&geo](const char* name, const std::string& v) {
        geo += (geo.empty() ? "{\"" : ",\"") + std::string(name) + "\":" + v;
    };
    const auto num = [&key](const char* name, uint64_t v) { key(name, std::to_string(v)); };
    num("block_count", kBlocks);
    num("nextn_predict_layers", 1);
    num("leading_dense_block_count", kDense);
    num("embedding_length", kEmbd);
    num("feed_forward_length", kFf);
    num("context_length", kContext);
    num("vocab_size", kVocab);
    num("attention.head_count", kHeads);
    key("attention.head_count_kv", "[0,0,1,0,1]");
    num("attention.key_length", kLatent);
    num("attention.value_length", kLatent);
    num("attention.key_length_mla", kQk);
    num("attention.value_length_mla", kV);
    num("attention.q_lora_rank", kQLora);
    num("attention.kv_lora_rank", kLatent);
    num("attention.indexer.head_count", kIdxHeads);
    num("attention.indexer.key_length", kIdxDim);
    num("attention.indexer.top_k", 64);
    num("attention.indexer.kpool", kPool);
    key("attention.layer_norm_rms_epsilon", "1e-5");
    key("attention.layer_norm_epsilon", "1e-6");
    num("kda.head_dim", kHeadDim);
    key("kda.gate_lower_bound", "-5.0");
    num("ssm.conv_kernel", kConv);
    num("expert_count", kExperts);
    num("expert_used_count", kUsed);
    num("expert_shared_count", 1);
    num("expert_feed_forward_length", ff_exp);
    num("expert_shared_feed_forward_length", kFfShexp);
    key("swiglu_clamp_exp", "[10.0,10.0,10.0,10.0,10.0]");
    key("swiglu_clamp_shexp", "[8.0,8.0,8.0,8.0,8.0]");
    num("expert_gating_func", 2);
    key("expert_weights_scale", "2.5");
    num("hyper_connection.count", 4);
    key("hyper_connection.epsilon", "1e-6");
    num("hyper_connection.sinkhorn_iterations", 20);
    p.meta("geometry", geo + "}");

    const auto f32 = [&p](const std::string& name, std::vector<uint64_t> shape, float scale = 0.1f) {
        const int64_t cols = (int64_t) shape[0];
        tiny_tensor(p, name, kTinyF32, std::move(shape), cols, scale);
    };
    const auto q8 = [&p](const std::string& name, uint64_t cols, uint64_t rows) {
        tiny_tensor(p, name, GGML_TYPE_Q8_0, {cols, rows}, (int64_t) cols, 0.1f);
    };
    const auto norm = [&p](const std::string& name, uint64_t n) {   // values around one
        std::vector<uint8_t> b = tiny_matrix(kTinyF32, 1, (int64_t) n, 0.3f, (uint32_t) name.size());
        for (size_t i = 0; i < b.size(); i += sizeof(float)) {
            float v;
            std::memcpy(&v, &b[i], sizeof v);
            v += 1.0f;
            std::memcpy(&b[i], &v, sizeof v);
        }
        p.tensor(name, kTinyF32, {n}, std::move(b));
    };
    std::vector<TinyExperts> experts;
    for (int l = 0; l < kBlocks; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        norm(b + "attn_norm.weight", kEmbd);
        norm(b + "ffn_norm.weight", kEmbd);
        for (const char* hc : {"hc_attn", "hc_ffn"}) {
            if (l == kDraft) break;
            f32(b + hc + "_fn.weight", {4 * kEmbd, 24}, 0.02f);
            f32(b + hc + "_base.weight", {24}, 0.5f);
            f32(b + hc + "_scale.weight", {3}, 0.5f);
        }
        if (is_mla(l)) {
            q8(b + "attn_q_a.weight", kEmbd, kQLora);
            norm(b + "attn_q_a_norm.weight", kQLora);
            f32(b + "attn_q_b.weight", {kQLora, kHeads * kQk}, 0.5f);
            q8(b + "attn_kv_a_mqa.weight", kEmbd, kLatent);
            norm(b + "attn_kv_a_norm.weight", kLatent);
            f32(b + "attn_k_b.weight", {kQk, kLatent, kHeads}, 0.5f);
            f32(b + "attn_v_b.weight", {kLatent, kV, kHeads});
            q8(b + "attn_output.weight", kHeads * kV, kEmbd);
            if (l != kDraft) {
                f32(b + "indexer.attn_q_b.weight", {kQLora, kIdxHeads * kIdxDim}, 0.5f);
                q8(b + "indexer.attn_k.weight", kEmbd, kIdxDim);
                f32(b + "indexer.proj.weight", {kEmbd, kIdxHeads});
                norm(b + "indexer.k_norm.weight", kIdxDim);
                f32(b + "indexer.k_norm.bias", {kIdxDim});
                f32(b + "indexer_compressor_gate.weight", {kEmbd, kIdxDim});
                f32(b + "indexer_compressor_ape.weight", {kIdxDim, kPool});
            }
        } else {
            for (const char* m : {"q", "k", "v"}) {
                q8(b + "attn_" + m + ".weight", kEmbd, kInner);
                f32(b + "ssm_conv1d_" + m + ".weight", {kConv, 1, kInner}, 0.5f);
            }
            for (const char* m : {"f", "g"}) {
                f32(b + "ssm_" + m + "_a.weight", {kEmbd, kHeadDim});
                f32(b + "ssm_" + m + "_b.weight", {kHeadDim, kInner}, 0.5f);
            }
            f32(b + "ssm_a", {kHeads}, 0.5f);
            f32(b + "ssm_dt.bias", {kInner}, 0.5f);
            norm(b + "ssm_norm.weight", kHeadDim);
            f32(b + "ssm_beta.weight", {kEmbd, kHeads});
            q8(b + "attn_output.weight", kInner, kEmbd);
        }
        if (l < kDense) {
            q8(b + "ffn_gate.weight", kEmbd, kFf);
            q8(b + "ffn_up.weight", kEmbd, kFf);
            q8(b + "ffn_down.weight", kFf, kEmbd);
            continue;
        }
        f32(b + "ffn_gate_inp.weight", {kEmbd, kExperts}, 0.5f);   // large enough that the tokens choose different experts
        f32(b + "exp_probs_b.bias", {kExperts}, 0.05f);
        f32(b + "ffn_gate_shexp.weight", {kEmbd, kFfShexp});
        f32(b + "ffn_up_shexp.weight", {kEmbd, kFfShexp});
        f32(b + "ffn_down_shexp.weight", {kFfShexp, kEmbd});
        // one layer's experts are smaller than the others', and none a whole number of the drive's sectors
        const int gu = l == kDense ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K;
        if (l != kDraft) experts.push_back({l, gu, down, (int64_t) kEmbd, (int64_t) ff_exp});
    }
    const std::string d = "blk." + std::to_string(kDraft) + ".nextn.";
    q8(d + "eh_proj.weight", 2 * kEmbd, kEmbd);
    for (const char* n : {"enorm.weight", "hnorm.weight", "shared_head_norm.weight"}) norm(d + n, kEmbd);
    tiny_tensor(p, "token_embd.weight", GGML_TYPE_Q4_K, {kEmbd, kVocab}, (int64_t) kEmbd, 1.0f);
    q8("output.weight", kEmbd, kVocab);
    norm("output_norm.weight", kEmbd);

    // the drafter's sections: its experts in formats of their own, and a pool of float tensors that lists none
    kernels::cpu::NativeFmt f;
    std::string err;
    if (!kernels::cpu::native_fmt(kDraftGu, kDraftDown, (int64_t) kEmbd, (int64_t) ff_exp, f, err)) {
        std::fprintf(stderr, "write_pack: %s\n", err.c_str());
        return false;
    }
    std::string blobs;
    for (uint32_t e = 0; e < (uint32_t) kExperts; ++e) {
        for (const std::vector<uint8_t>& m : {tiny_matrix(kDraftGu, 2 * (int64_t) ff_exp, (int64_t) kEmbd, 0.1f, 7000u + e),
                                              tiny_matrix(kDraftDown, (int64_t) kEmbd, (int64_t) ff_exp, 0.1f, 8000u + e)})
            blobs.append((const char*) m.data(), m.size());
    }
    if (blobs.size() != kExperts * f.bytes) return false;
    p.section("mtp/experts", blobs);
    p.section("mtp/experts.layout", "# experts v3\n" + std::to_string(kDraft) + " " + std::to_string(kDraftGu) + " " +
                                        std::to_string(kDraftDown) + " 0 " + std::to_string(f.bytes) + "\n");
    p.section("mtp/dense", std::string(64, '\0'));
    p.section("mtp/dense.index", "# dense index v3\n# align 64 pool_bytes 64 tensors 0\n");
    return tiny_experts(p, kExperts, experts, 0.1f) && p.write(path);
}

/// Where the experts of both tiers stand: which are on the card, which in a RAM place.
struct Places {
    std::vector<uint8_t> card, ram;

    explicit Places(const GlmModel& m) {
        for (const auto& [tier, layers] : {std::pair{m.tier(), kDraft}, std::pair{m.draft_tier(), 1}})
            for (int l = tier == m.tier() ? kDense : 0; tier && l < layers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source s = tier->locate(l, e);
                    card.push_back(s.dev != nullptr);
                    ram.push_back(s.pinned != nullptr);
                }
    }
};

int marked(const std::vector<uint8_t>& v, uint8_t as = 1) { return (int) std::count(v.begin(), v.end(), as); }

model::Result prompt(model::ModelSession& s, const int32_t* tokens, int n, int64_t pos, bool more = false,
                     std::function<bool()> stop = {}) {
    model::PrefillRequest p;
    p.tokens = tokens;
    p.n_tokens = p.total_tokens = n;
    p.pos = pos;
    p.more = more;
    p.stop = std::move(stop);
    return s.prefill_chunk(p);
}

/// A window of `n` rows, its last row's logits put behind `out`.
model::Result window(model::ModelSession& s, const int32_t* tokens, int n, int64_t pos, std::vector<float>* out = nullptr) {
    std::vector<int32_t> picks((size_t) n);
    std::vector<float> logits((size_t) kVocab);
    model::DecodeRequest r;
    r.tokens = tokens;
    r.n_tokens = n;
    r.pos = pos;
    r.row_tokens = picks.data();
    r.logits = logits.data();
    const model::Result done = s.decode_window(r);
    if (out) out->insert(out->end(), logits.begin(), logits.end());
    return done;
}

/// What the drafter's block guessed over a text, and the logits of the windows that carried its guesses.
struct Drafts {
    std::vector<int32_t> ids;
    std::vector<float> chances, logits;
};

/// A prompt, then windows of a token of the text and the draft after it (none before the first window); every third draft is
/// not kept, so the next window starts at its place.
Drafts drafted(model::ModelSession& s) {
    Drafts d;
    const std::vector<int32_t> text = tiny_script({200, -100}, kVocab, 11).tokens;
    CHECK(prompt(s, text.data(), 200, 0).ok());
    s.end_prompt();
    int64_t pos = 200;
    for (int i = 0; i < 30; ++i) {
        int32_t row[2] = {text[(size_t) pos], -1};
        float chance = 0.0f;
        int n = 0;
        CHECK(s.draft_begin(row[0], pos, 1).ok());
        CHECK(s.draft_end(&row[1], &chance, 1, n, {}).ok());
        CHECK(n == (i > 0 ? 1 : 0));
        if (n == 1) {
            d.ids.push_back(row[1]);
            d.chances.push_back(chance);
        }
        CHECK(window(s, row, 1 + n, pos, &d.logits).ok());
        const int kept = i % 3 == 2 ? 1 : 1 + n;
        model::ModelSession* const self = &s;
        CHECK(s.decode_kept(&self, &kept, 1).ok());
        pos += kept;
    }
    return d;
}

/// A window of four rows of which `kept` stay: 1 for each expert of the main tier that counts as used since, 2 for one that
/// only keeps its place longer, as a router almost chose it.
std::vector<uint8_t> used_by(const core::ExpertTier& tier, model::ModelSession& s, int kept) {
    constexpr int kBefore = 40, kRows = 4;
    std::vector<int32_t> all((size_t) kExperts);
    std::iota(all.begin(), all.end(), 0);
    const auto uses = [&] {
        std::vector<core::ExpertTier::Recency> u((size_t) kDraft * kExperts);
        for (int l = kDense; l < kDraft; ++l) tier.stamps_of(l, all.data(), kExperts, u.data() + (size_t) l * kExperts);
        return u;
    };
    const std::vector<int32_t> text = tiny_script({kBefore, -kRows}, kVocab, 9).tokens;
    CHECK(prompt(s, text.data(), kBefore, 0).ok());
    s.end_prompt();
    const std::vector<core::ExpertTier::Recency> before = uses();
    CHECK(window(s, text.data() + kBefore, kRows, kBefore).ok());
    CHECK(uses() != before);   // (the lookups count every row)
    model::ModelSession* const self = &s;
    CHECK(s.decode_kept(&self, &kept, 1).ok());
    const std::vector<core::ExpertTier::Recency> after = uses();
    CHECK((after == before) == (kept == 0));
    std::vector<uint8_t> used(after.size());
    for (size_t i = 0; i < used.size(); ++i)
        used[i] = after[i].last > before[i].last ? 1 : after[i].uses.worth > before[i].uses.worth ? 2 : 0;
    return used;
}

/// The script over the mapped pack and over reads around the file cache, with the same experts on the card and in RAM.
void exact(const model::ModelAdapter& adapter, model::LoadRequest req, const TinyScript& script) {
    req.diag_tier_frozen = true;   // (the card and the CPU round differently: no expert may change its side)
    std::vector<Places> at;
    std::vector<Drafts> drafts;
    const auto look = [&](bool reads) {
        return [&, reads](model::LoadedModel& lm, const std::vector<model::ModelSession*>& ss) {
            const GlmModel& m = static_cast<const GlmModel&>(lm);
            GlmSession& s = static_cast<GlmSession&>(*ss[0]);
            CHECK(m.tier() && m.draft_tier());
            if (!m.tier() || !m.draft_tier()) return;
            for (const core::ExpertTier* t : {m.tier(), m.draft_tier()}) {
                CHECK(t->visit_reads() == reads);
                CHECK(t->file_mapped() != reads);
            }
            CHECK((m.read_fd() < 0) == reads);   // no descriptor and no view of the pack through the cache stays
            CHECK((s.follow_ram() < 0) != reads);
            at.emplace_back(m);

            // a prompt's chunk passes the file's experts once, the windows after it read their own
            const std::vector<int32_t> text = tiny_script({300, -8}, kVocab, 5).tokens;
            const auto read = [&m] { return m.tier()->file_reads().blobs_read(); };
            const int64_t start = read();
            CHECK(prompt(s, text.data(), 300, 0, /*more=*/true).ok());
            std::string err;
            GlmForward* const f = s.forward(err);
            CHECK(f && f->prompt_moe() && f->prompt_moe()->sweep_on() == reads);
            const int64_t swept = read();
            s.end_prompt();
            CHECK(f && f->prompt_moe() && !f->prompt_moe()->sweep_on());
            const int64_t ended = read();
            CHECK(window(s, text.data() + 300, 8, 300).ok());
            if (reads) {
                CHECK(swept > start);
                CHECK(read() > ended);
                std::printf("reads: a chunk of 300 tokens %lld experts, a window of 8 rows %lld\n",
                            (long long) (swept - start), (long long) (read() - ended));
            }

            // a chunk that fails or stops inside has no state to go on from, and one from position 0 runs again
            std::vector<int32_t> bad = text;
            bad[299] = kVocab;
            CHECK(!prompt(s, bad.data(), 300, 0, /*more=*/true).ok());
            CHECK(!window(s, text.data(), 1, 300).ok());
            if (reads) {
                int asked = 0;
                CHECK(prompt(s, text.data(), 300, 0, false, [&asked] { return ++asked > 2; }).ok());
                CHECK(asked == 3);   // (before the third layer)
                s.end_prompt();
                CHECK(!window(s, text.data(), 1, 300).ok());

                // only the rows a window keeps count as uses of their experts, and what their routers almost chose
                const std::vector<uint8_t> none = used_by(*m.tier(), s, 0), one = used_by(*m.tier(), s, 1);
                const std::vector<uint8_t> all = used_by(*m.tier(), s, 4);
                CHECK(marked(none) == 0 && marked(one) == (kDraft - kDense) * kUsed && marked(all) > marked(one));
                for (size_t i = 0; i < one.size(); ++i) CHECK(one[i] != 1 || all[i] == 1);
                CHECK(marked(none, 2) == 0 && marked(one, 2) > 0 && marked(all, 2) > 0);
                std::printf("uses: %d experts of one kept row, %d of four; almost chosen %d and %d\n", marked(one),
                            marked(all), marked(one, 2), marked(all, 2));
            }
            drafts.push_back(drafted(s));
        };
    };
    const TinyRun mapped = tiny_run(adapter, req, script, "file-path=0", look(false));
    const TinyRun read = tiny_run(adapter, req, script, "", look(true));
    CHECK(tiny_sane("over the mapped pack", mapped));
    CHECK(tiny_sane("over reads around the cache", read));
    CHECK(at.size() == 2 && drafts.size() == 2);
    if (at.size() == 2 && drafts.size() == 2) {
        CHECK(at[0].card == at[1].card);
        CHECK(at[0].ram == at[1].ram);
        CHECK(drafts[0].ids == drafts[1].ids);
        CHECK(drafts[0].chances == drafts[1].chances);
        CHECK(drafts[0].logits == drafts[1].logits);
        std::printf("fixed places: %d experts, %d on the card, %d in RAM; %zu drafts\n", (int) at[1].card.size(),
                    marked(at[1].card), marked(at[1].ram), drafts[1].ids.size());
    }
    CHECK(read.experts.files > 0);
    CHECK(tiny_same("fixed places", mapped, read));
}

/// Every place of the main tier holds its expert.
bool places_hold(const char* what, const GlmModel& m, const std::string& path) {
    const models::glm5next::Pack& pack = m.pack();
    return tiny_places_hold(what, *m.tier(), kDraft, path, [&pack](int l, int e) {
        const auto& el = pack.experts[(size_t) l];
        return std::pair<uint64_t, uint64_t>(pack.experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes, el.blob_bytes);
    });
}

/// The places free: what the prompt and the windows read, the promotions, a loan of the card's room, a window between the
/// chunks of a prompt, and a whole script, whose logits are those over the mapped pack but for who rounded them.
void moving(const model::ModelAdapter& adapter, const model::LoadRequest& req, const TinyScript& script) {
    const auto look = [&req](model::LoadedModel& lm, const std::vector<model::ModelSession*>& ss) {
        const GlmModel& m = static_cast<const GlmModel&>(lm);
        model::ModelSession& s = *ss[0];
        core::ExpertTier& tier = *m.tier();
        CHECK(tier.visit_reads());
        const std::vector<int32_t> text = tiny_script({300, -8}, kVocab, 5).tokens;
        const int32_t* const again = text.data() + 300;
        CHECK(prompt(s, text.data(), 300, 0).ok());
        s.end_prompt();
        const int64_t prompted = tier.file_reads().blobs_read();
        const Places before(m);
        int64_t pos = 300;
        for (int i = 0; i < 16; ++i, pos += 4) CHECK(window(s, again, 4, pos).ok());   // the same tokens: their experts come
        const Places after(m);
        CHECK(prompted > 0 && tier.file_reads().blobs_read() > prompted);
        CHECK(before.card != after.card);

        tier.lend_all();
        const Places lent(m);
        CHECK(window(s, again, 8, pos).ok());
        CHECK(prompt(s, text.data(), 40, pos + 8).ok());
        s.end_prompt();
        std::string err;
        CHECK(tier.reclaim(err, /*restore=*/true));
        CHECK(window(s, again, 8, pos + 48).ok());
        const Places back(m);
        CHECK(marked(lent.card) < marked(after.card));
        CHECK(marked(back.card) > marked(lent.card));
        CHECK(places_hold("after a loan", m, req.paths.front()));
        CHECK(s.follow_ram() >= 0);
        std::printf("places free: on the card %d experts, %d after the windows, %d lent, %d taken back\n",
                    marked(before.card), marked(after.card), marked(lent.card), marked(back.card));
        drafted(s);

        // a window between two chunks closes the sweep that the first of them left open, and the second opens its own
        CHECK(prompt(s, text.data(), 300, 0, /*more=*/true).ok());
        const GlmForward* const f = static_cast<GlmSession&>(s).forward(err);
        CHECK(f && f->prompt_moe() && f->prompt_moe()->sweep_on());
        CHECK(window(s, again, 8, 300).ok());
        CHECK(f && f->prompt_moe() && !f->prompt_moe()->sweep_on());
        CHECK(prompt(s, text.data(), 300, 308).ok());
        s.end_prompt();
    };
    const TinyRun run = tiny_run(adapter, req, script, "", look, [&req](model::LoadedModel& lm, const std::vector<model::ModelSession*>&) {
        CHECK(places_hold("places free", static_cast<const GlmModel&>(lm), req.paths.front()));
    });
    CHECK(tiny_sane("with the places free", run));
    CHECK(tiny_near("places free", tiny_run(adapter, req, script, "file-path=0"), run, 0.05));
    CHECK(run.experts.hits > 0 && run.experts.files > 0);
    std::printf("places free: %zu windows, experts looked up %lld, on the card %lld, from the file %lld\n",
                run.logits.size(), (long long) run.experts.lookups, (long long) run.experts.hits,
                (long long) run.experts.files);
}

/// With no more RAM places than a window's picks the model's tier maps the pack, and the drafter's tier does so with it.
void mapped(const model::ModelAdapter& adapter, model::LoadRequest req) {
    req.diag_tier_ram = 16;
    const auto look = [](model::LoadedModel& lm, const std::vector<model::ModelSession*>& ss) {
        const GlmModel& m = static_cast<const GlmModel&>(lm);
        CHECK(m.tier()->file_mapped() && m.draft_tier()->file_mapped());
        CHECK(!m.tier()->visit_reads() && !m.draft_tier()->visit_reads());
        CHECK(m.read_fd() >= 0 && ss[0]->follow_ram() < 0);
    };
    CHECK(tiny_sane("with few places", tiny_run(adapter, req, tiny_script({40, -8, -1}, kVocab), "", look)));
}

/// Reads the drive cannot deliver (tiny_lost_reads).
void lost_reads(const model::ModelAdapter& adapter, const model::LoadRequest& req) {
    models::glm5next::Pack pack;
    std::string err;
    CHECK(models::glm5next::open_pack(req.paths.front(), pack, err));
    if (pack.experts.size() < (size_t) kDraft) return;
    CHECK(tiny_lost_reads("lost reads", adapter, req, req.paths.front(),
                          pack.experts_range.offset + pack.experts[kDraft - 1].offset, tiny_script({300, -8, -1}, kVocab, 7)));
}

/// Experts of a width the sweep has no products for: a prompt's chunk takes the decode's blocks, whose lookups read.
void unswept(const model::ModelAdapter& adapter, model::LoadRequest req) {
    req.diag_tier_frozen = true;
    bool seen = false;
    const auto look = [&seen](model::LoadedModel& lm, const std::vector<model::ModelSession*>& ss) {
        const GlmModel& m = static_cast<const GlmModel&>(lm);
        GlmSession& s = static_cast<GlmSession&>(*ss[0]);
        CHECK(m.tier() && m.tier()->visit_reads());
        if (!m.tier()) return;
        const std::vector<int32_t> text = tiny_script({40, -1}, kVocab, 5).tokens;
        const int64_t start = m.tier()->file_reads().blobs_read();
        CHECK(prompt(s, text.data(), 40, 0).ok());
        CHECK(window(s, text.data() + 40, 1, 40).ok());
        CHECK(m.tier()->file_reads().blobs_read() > start);
        std::string err;
        const GlmForward* const f = s.forward(err);
        CHECK(f && !f->prompt_moe());
        seen = true;
    };
    // (chunks of one block: over the mapped pack a longer one has the products)
    const TinyScript script = tiny_script({8, 8, 5, -1, -8, 7, -4, -8}, kVocab, 5);
    const TinyRun mapped = tiny_run(adapter, req, script, "file-path=0");
    const TinyRun read = tiny_run(adapter, req, script, "", look);
    CHECK(seen);
    CHECK(tiny_sane("another width over the mapped pack", mapped));
    CHECK(tiny_sane("another width over reads around the cache", read));
    CHECK(tiny_same("another width", mapped, read));
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("glm5next_file_experts_test: no GPU, skipped\n");
        return 77;
    }
    if (core::current_device_unified_memory()) {
        std::printf("glm5next_file_experts_test: a card without memory of its own keeps the file mapped, skipped\n");
        return 77;
    }
    struct File {
        std::string path;
        ~File() {
            std::error_code gone;
            std::filesystem::remove(path, gone);
        }
    };
    const std::filesystem::path at = BASALT_TEST_TMPDIR;
    const File pack{(at / "glm5next_file_experts_test.basalt").string()};
    const File wide{(at / "glm5next_file_experts_test_wide.basalt").string()};
    const File odd{(at / "glm5next_file_experts_test_odd.basalt").string()};
    if (!write_pack(pack.path, 256, GGML_TYPE_Q6_K) || !write_pack(wide.path, 1024, GGML_TYPE_Q6_K) ||
        !write_pack(odd.path, 384, GGML_TYPE_Q8_0)) {
        std::fprintf(stderr, "glm5next_file_experts_test: cannot write its packs under %s\n", at.string().c_str());
        return 1;
    }
    const std::unique_ptr<model::ModelAdapter> adapter = models::glm5next::make_adapter();
    model::LoadRequest req;
    req.paths = {pack.path};
    req.max_context = kContext;
    req.spec = 2;
    req.draft = true;
    req.diag_tier_ram = 20;   // over the layers of the largest experts, more than a window of 8 rows chooses
    req.diag_tier_vram = 8;

    // a prompt long enough that over the mapped pack its experts pass through the ring, its tail, windows of one and of
    // several rows, and a second turn whose prompt stages them a launch at a time
    exact(*adapter, req, tiny_script({200, 1200, 5, -1, -4, -8, -8, -1, 300, 3, -8, -2, -1, -8}, kVocab));
    std::vector<int> few = {300};
    for (int i = 0; i < 12; ++i) few.insert(few.end(), {-1, -2, -4, -8});
    few.insert(few.end(), {40, -8, -1, 1100, -8, -8, -1});
    moving(*adapter, req, tiny_script(few, 24, 3));
    mapped(*adapter, req);
    lost_reads(*adapter, req);
    // wider experts, against the staged launches alone (no prompt long enough for the ring): the products of these round by
    // the launch, which the routing alone cuts
    req.paths = {wide.path};
    exact(*adapter, req, tiny_script({300, -1, -8, 40, -8, 900, -2, -1}, kVocab, 5));
    // ... and chunks of few different tokens, which leave some experts out and crowd on others: the experts of a launch then
    // come from two of the sweep's groups
    exact(*adapter, req, tiny_script({300, -1, 900, -8, 700, -2}, 3, 5));
    req.paths = {odd.path};
    unswept(*adapter, req);

    std::printf("glm5next_file_experts_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
