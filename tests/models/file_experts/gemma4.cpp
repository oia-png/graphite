// tests/models/file_experts/gemma4.cpp - gemma4 with part of its routed experts in the pack's file, on a small pack of
// random weights (needs a GPU): NVFP4 and MXFP8 experts, window and full attention layers, the assistant drafter. With the
// experts' places held fixed, the windows' visits and the prompt's sweeps that read them around the file cache leave the
// logits of a run over the mapped pack, bit for bit, for one conversation and for two in batches; with the places free,
// experts come onto the card and a prompt borrows its room and gives it back, each place with the bytes of its expert. Reads
// the drive cannot deliver leave the session working.
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/model/memory_plan.hpp"
#include "models/gemma4/model.hpp"
#include "models/gemma4/prompt.hpp"
#include "support/tiny_run.hpp"
#include "support/tiny_tier.hpp"
#include "support/tiny_weights.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

using namespace basalt;
using namespace basalt::testing;
using models::gemma4::Gemma4Model;
using models::gemma4::PromptPath;

namespace basalt::models::gemma4 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            if (++g_fail <= 20) std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
        }                                                                     \
    } while (0)

namespace {

// The widths are the smallest the prompt's two-term FP4 products take; the vocabulary is larger than the fewest rows of the
// embedding a start keeps (a prompt chunk's).
constexpr int kLayers = 4, kExperts = 32, kUsed = 4, kVocab = 4096, kContext = 8192;
constexpr uint64_t kEmbd = 1536, kFf = 512, kFfExp = 704, kHeads = 4;
constexpr uint64_t kDraftEmbd = 256, kDraftFf = 256, kDraftHeads = 2;
constexpr bool kWindowed[kLayers] = {true, false, true, false};
constexpr int kFormat[kLayers] = {GGML_TYPE_NVFP4, GGML_TYPE_MXFP8, GGML_TYPE_NVFP4, GGML_TYPE_NVFP4};
constexpr uint32_t kFp8 = 44;   // E4M3 codes, the scale in a tensor of its own (ggml has no such type)

uint64_t head_width(int l) { return kWindowed[l] ? 256 : 512; }
uint64_t key_heads(int l) { return kWindowed[l] ? 2 : 1; }

bool write_pack(const std::string& path) {
    TinyPack p("gemma4");
    const auto key = [&p](const std::string& name, auto v) { p.key("gemma4." + name, v); };
    key("block_count", kLayers);
    key("embedding_length", (int64_t) kEmbd);
    key("feed_forward_length", (int64_t) kFf);
    key("context_length", kContext);
    key("attention.head_count", (int64_t) kHeads);
    key("attention.head_count_kv", 2);
    key("attention.head_count_kv_full", 1);
    key("attention.key_length", 256);
    key("attention.key_length_full", 512);
    key("attention.sliding_window", 256);
    key("attention.k_eq_v", "true");
    key("attention.sliding_window_pattern", "[true, false, true, false]");
    key("attention.layer_norm_rms_epsilon", "1e-6");
    key("rope.freq_base", "1000000.0");
    key("rope.freq_base_swa", "10000.0");
    key("rope.partial_rotary_factor", "0.25");
    key("final_logit_softcapping", "30.0");
    key("embedding_scale", "39.25");
    key("image_token_id", kVocab - 1);
    key("expert_count", kExperts);
    key("expert_used_count", kUsed);
    key("expert_feed_forward_length", (int64_t) kFfExp);
    key("assistant.block_count", 2);
    key("assistant.embedding_length", (int64_t) kDraftEmbd);
    key("assistant.feed_forward_length", (int64_t) kDraftFf);
    key("assistant.attention.head_count", (int64_t) kDraftHeads);
    key("assistant.attention.sliding_window_pattern", "[true, false]");
    key("assistant.draft_tokens", 3);
    std::string words = "[\"a\"";
    for (int i = 1; i < kVocab; ++i) words += ",\"a\"";
    p.key("tokenizer.ggml.tokens", words + "]");

    const auto f32 = [&p](const std::string& name, std::vector<uint64_t> shape, const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * sizeof(float));
        std::memcpy(b.data(), v.data(), b.size());
        p.tensor(name, kTinyF32, std::move(shape), std::move(b));
    };
    const auto norm = [&](const std::string& name, uint64_t n) {   // values around one
        std::vector<float> v((size_t) n);
        const std::vector<uint8_t> b = tiny_matrix(kTinyF32, 1, (int64_t) n, 0.3f, (uint32_t) name.size());
        std::memcpy(v.data(), b.data(), b.size());
        for (float& x : v) x += 1.0f;
        f32(name, {n}, v);
    };
    const auto fp8 = [&](const std::string& name, uint64_t cols, uint64_t rows, bool per_row = false) {
        std::vector<uint8_t> codes((size_t) (rows * cols));
        uint32_t r = 1;
        for (const char c : name) r = r * 31u + (uint8_t) c;
        for (uint8_t& c : codes) {   // a quarter to almost two, either sign
            r = r * 1664525u + 1013904223u;
            c = (uint8_t) ((r >> 24 & 0x80u) | (0x28u + (r >> 16 & 0xffu) % 24u));
        }
        p.tensor(name + ".weight", kFp8, {cols, rows}, std::move(codes));
        std::vector<float> scale((size_t) (per_row ? rows : 1));
        for (size_t i = 0; i < scale.size(); ++i) scale[i] = 0.03f * (1.0f + (float) (i % 7) / 8.0f);
        f32(name + ".scale", {scale.size()}, scale);
    };
    std::vector<TinyExperts> experts;
    for (int l = 0; l < kLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const uint64_t hd = head_width(l), queries = kHeads * hd, keys = key_heads(l) * hd;
        fp8(b + "attn_q", kEmbd, queries);
        fp8(b + "attn_k", kEmbd, keys);
        if (kWindowed[l]) fp8(b + "attn_v", kEmbd, keys);
        fp8(b + "attn_output", queries, kEmbd);
        fp8(b + "ffn_gate", kEmbd, kFf);
        fp8(b + "ffn_up", kEmbd, kFf);
        fp8(b + "ffn_down", kFf, kEmbd);
        norm(b + "attn_q_norm.weight", hd);
        norm(b + "attn_k_norm.weight", hd);
        for (const char* n : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm", "post_ffw_norm_1",
                              "post_ffw_norm_2", "pre_ffw_norm_2"})
            norm(b + n + ".weight", kEmbd);
        f32(b + "layer_scalar", {1}, {0.875f});
        tiny_tensor(p, b + "ffn_gate_inp.weight", kTinyF32, {kEmbd, kExperts}, (int64_t) kEmbd, 0.1f);
        experts.push_back({l, kFormat[l], kFormat[l], (int64_t) kEmbd, (int64_t) kFfExp});
    }
    tiny_tensor(p, "token_embd.weight", kTinyBF16, {kEmbd, kVocab}, (int64_t) kEmbd, 0.2f);
    fp8("output", kEmbd, kVocab, true);
    norm("output_norm.weight", kEmbd);
    fp8("assistant.pre_proj", 2 * kEmbd, kDraftEmbd);
    fp8("assistant.post_proj", kDraftEmbd, kEmbd);
    fp8("assistant.head", kDraftEmbd, kVocab, true);
    norm("assistant.output_norm.weight", kDraftEmbd);
    for (int l = 0; l < 2; ++l) {   // over the caches of the last window layer and of the last full one
        const std::string b = "assistant.blk." + std::to_string(l) + ".";
        const uint64_t hd = head_width(l), queries = kDraftHeads * hd;
        fp8(b + "attn_q", kDraftEmbd, queries);
        fp8(b + "attn_output", queries, kDraftEmbd);
        fp8(b + "ffn_gate", kDraftEmbd, kDraftFf);
        fp8(b + "ffn_up", kDraftEmbd, kDraftFf);
        fp8(b + "ffn_down", kDraftFf, kDraftEmbd);
        norm(b + "attn_q_norm.weight", hd);
        for (const char* n : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"})
            norm(b + n + ".weight", kDraftEmbd);
        f32(b + "layer_scalar", {1}, {1.0f});
    }
    return tiny_experts(p, kExperts, experts, 0.05f) && p.write(path);
}

bool well(const char* what, const model::Result& r) {
    if (!r.ok()) std::fprintf(stderr, "%s: %s\n", what, r.message.c_str());
    return r.ok();
}

/// `n` tokens of `text` from `pos` on through the session's prompt read.
bool prompt(model::ModelSession& s, const std::vector<int32_t>& text, int64_t pos, int n, std::function<bool()> stop = {}) {
    model::PrefillRequest p;
    p.tokens = text.data() + pos;
    p.n_tokens = p.total_tokens = n;
    p.pos = pos;
    p.stop = std::move(stop);
    return well("a prompt", s.prefill_chunk(p));
}

/// `n` of them as a window: the logits after its last row, and the pick there.
std::vector<float> window(model::ModelSession& s, const std::vector<int32_t>& text, int64_t pos, int n,
                          int32_t* pick = nullptr) {
    std::vector<int32_t> picks((size_t) n);
    std::vector<float> z((size_t) kVocab);
    model::DecodeRequest r;
    r.tokens = text.data() + pos;
    r.n_tokens = n;
    r.pos = pos;
    r.row_tokens = picks.data();
    r.logits = z.data();
    if (!well("a window", s.decode_window(r))) return {};
    if (pick) *pick = picks.back();
    return z;
}

/// Where the experts stand: which are on the card, which in a RAM place.
struct Places {
    std::vector<uint8_t> card, ram;

    explicit Places(const core::ExpertTier& tier) {
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                const core::ExpertTier::Source s = tier.locate(l, e);
                card.push_back(s.dev != nullptr);
                ram.push_back(s.pinned != nullptr);
            }
    }
    static int count(const std::vector<uint8_t>& v) { return (int) std::count(v.begin(), v.end(), uint8_t{1}); }
};

/// What the script has no step for: a picture's rows and a chain of drafts, the same in both runs.
struct Beside {
    std::vector<float> logits, chance;
    std::vector<int32_t> drafts;
    bool whole = true;   // every row of the embedding is in memory, so the chain embeds all of its picks
};

Beside picture_and_drafts(const Gemma4Model& m, model::ModelSession& s, const std::vector<int32_t>& text) {
    constexpr int kRows = 300, kDrafts = 3;
    Beside b;
    b.whole = !m.embedding().partial() || m.embedding().places() == kVocab;
    std::vector<float> rows((size_t) kRows * kEmbd);
    const std::vector<uint8_t> bytes = tiny_matrix(kTinyF32, kRows, (int64_t) kEmbd, 4.0f, 11);
    std::memcpy(rows.data(), bytes.data(), bytes.size());
    core::FileReads& reads = m.tier()->file_reads();
    const int64_t start = reads.blobs_read();
    CHECK(well("a picture", s.prefill_embeddings(rows.data(), kRows, 0, {}, {})));
    const int64_t swept = reads.blobs_read();
    int32_t anchor = 0;
    b.logits = window(s, text, kRows, 5, &anchor);
    const int64_t visited = reads.blobs_read();
    b.drafts.resize(kDrafts);
    b.chance.resize(kDrafts);
    int n = 0;
    CHECK(well("a chain of drafts", s.draft_begin(anchor, kRows + 5, kDrafts)));
    CHECK(well("the drafts", s.draft_end(b.drafts.data(), b.chance.data(), kDrafts, n, {})));
    CHECK(n == kDrafts);
    if (m.tier()->visit_reads()) {
        CHECK(swept > start);
        CHECK(visited > swept);
        std::printf("read around the cache: %lld experts for a picture, %lld for a window of 5\n",
                    (long long) (swept - start), (long long) (visited - swept));
    }
    return b;
}

/// A sweep that finds no room for its staging: the prompt goes through decode windows, as one that never asked for it.
void without_room(model::ModelSession& s, const std::vector<int32_t>& text) {
    std::map<std::string, double>& exp = core::diagnostics().exp;
    const std::map<std::string, double> was = exp;
    exp["sweep-group"] = 100000;   // hundreds of GiB
    CHECK(prompt(s, text, 0, 400));
    const std::vector<float> refused = window(s, text, 400, 3);
    exp = was;
    exp["chunk-from"] = kContext;
    CHECK(prompt(s, text, 0, 400));
    const std::vector<float> windows = window(s, text, 400, 3);
    exp = was;
    CHECK(!refused.empty() && refused == windows);
}

/// The dry run of a start with `req`.
model::MemoryPlan planned(const model::ModelAdapter& adapter, const model::LoadRequest& req) {
    model::MemoryAsk ask;
    ask.req = req;
    ask.context = req.max_context;
    ask.cards.push_back({});
    std::string why;
    CHECK(core::device_memory(-1, ask.cards[0].free, ask.cards[0].total, why));
    model::MemoryPlan p;
    adapter.plan_memory(ask, p);
    CHECK(p.reason.empty() && p.why.empty() && p.cards.size() == 1);
    if (!p.why.empty() || !p.reason.empty()) std::fprintf(stderr, "the dry run: %s%s\n", p.reason.c_str(), p.why.c_str());
    return p;
}

/// `req` with a reserve that leaves a layer room for `copies` slots beside a swept prompt's staging. False on a card that
/// cannot hold the whole model, by which the room is measured.
bool tighten(const model::ModelAdapter& adapter, model::LoadRequest& req, int copies) {
    req.diag_tier_vram = -1;
    req.vram_reserve_given = true;
    req.vram_reserve_mib = model::LoadRequest{}.vram_reserve_mib;   // (an earlier call's leaves no room to measure in)
    const model::MemoryPlan roomy = planned(adapter, req);   // every expert on the card: no staging
    if (roomy.cards.size() != 1 || roomy.cards[0].experts != kLayers * kExperts) {
        std::printf("the card has no room for the whole model: a start with little room is skipped\n");
        return false;
    }
    const model::CardMemory& c = roomy.cards[0];
    const uint64_t one_each = c.expert_bytes / kExperts;
    const int fp8 = GGML_TYPE_MXFP8;   // the largest experts
    const uint64_t slot = (kernels::native_expert_layout(fp8, fp8, (int) kEmbd, (int) kFfExp).bytes + 255) / 256 * 256;
    const uint64_t staging = PromptPath::sweep_bytes(slot);
    const uint64_t taken = c.weights + c.workspace + c.kv_full + staging + (uint64_t) copies * one_each + one_each / 2;
    req.vram_reserve_mib = (int) ((c.free - std::min(c.free, taken)) >> 20);
    return true;
}

/// tiny_run() with a request tighten() made for `copies` slots a layer (0: any other request): measured and started again when
/// another program took some of the card's memory between the two.
TinyRun tight_run(const model::ModelAdapter& adapter, model::LoadRequest& req, int copies, const TinyScript& script,
                  const std::string& exp = "", const TinyLook& look = {}, const TinyLook& last = {}) {
    TinyRun r = tiny_run(adapter, req, script, exp, look, last);
    for (int tries = 0; copies > 0 && tries < 4 && r.error.find("not enough device memory") != std::string::npos; ++tries) {
        const int slots = req.diag_tier_vram;
        if (!tighten(adapter, req, copies)) break;
        req.diag_tier_vram = slots;
        r = tiny_run(adapter, req, script, exp, look, last);
    }
    return r;
}

/// The script over the mapped pack and, under `exp`, over reads around the file cache, with the same experts on the card.
/// `refused`: also a sweep that finds no room. `homes`: over the mapped pack the card has homes, a prompt stages the rest.
/// `lends`: the start of the run that reads, on a card so short of room that its prompts borrow the experts' slots. `copies`:
/// what tighten() left room for in the requests it made.
void exact(const char* what, const model::ModelAdapter& adapter, model::LoadRequest req, const TinyScript& script,
           const std::string& exp, bool refused = false, bool homes = true, const model::LoadRequest* lends = nullptr, int copies = 0) {
    model::LoadRequest reads_req = lends ? *lends : req;
    req.diag_tier_frozen = reads_req.diag_tier_frozen = true;   // (the card and the CPU round differently: no expert may change its side)
    std::vector<Places> at;
    std::vector<Beside> beside;
    const auto look = [&](bool reads) {
        return [&, reads](model::LoadedModel& lm, const std::vector<model::ModelSession*>& ss) {
            const Gemma4Model& m = static_cast<const Gemma4Model&>(lm);
            CHECK(m.tier()->visit_reads() == reads);
            CHECK(m.tier()->file_mapped() != reads);
            CHECK((m.fd() < 0) == reads);   // nothing reads the pack through the file cache beside the visits
            CHECK(m.swept() == (reads || !homes));
            CHECK(m.embedding().partial() == reads);
            CHECK((ss[0]->follow_ram() < 0) != reads);
            at.emplace_back(*m.tier());
            const uint64_t arenas = m.tier()->slot_arenas();
            beside.push_back(picture_and_drafts(m, *ss[0], script.tokens));
            if (reads && lends) CHECK(m.tier()->slot_arenas() > arenas);   // the picture borrowed the slots
            if (reads && refused) without_room(*ss[0], script.tokens);
        };
    };
    const TinyRun mapped = tight_run(adapter, req, lends ? 0 : copies, script, "file-path=0", look(false));
    const TinyRun read = tight_run(adapter, reads_req, copies, script, exp, look(true));
    CHECK(tiny_sane("over the mapped pack", mapped));
    CHECK(tiny_sane("over reads around the cache", read));
    CHECK(at.size() == 2);
    if (at.size() == 2) {
        CHECK(at[0].card == at[1].card);
        CHECK(!beside[0].logits.empty() && beside[0].logits == beside[1].logits);
        // (the anchor's row is always in memory; that of a draft only with the whole embedding)
        CHECK(beside[0].drafts[0] == beside[1].drafts[0] && beside[0].chance[0] == beside[1].chance[0]);
        if (beside[1].whole) CHECK(beside[0].drafts == beside[1].drafts && beside[0].chance == beside[1].chance);
        std::printf("%s: %d experts, %d on the card, %d in RAM\n", what, (int) at[1].card.size(), Places::count(at[1].card),
                    Places::count(at[1].ram));
    }
    CHECK(read.experts.files > 0);
    CHECK(tiny_same(what, mapped, read));
}

/// Every place of the tier holds its expert.
bool places_hold(const char* what, const Gemma4Model& m, const std::string& path) {
    const models::gemma4::Pack& pack = m.pack();
    return tiny_places_hold(what, *m.tier(), kLayers, path, [&pack](int l, int e) {
        const auto& el = pack.experts[(size_t) l];
        return std::pair<uint64_t, uint64_t>(pack.experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes, el.blob_bytes);
    });
}

/// The places free, on a card with room for a few copies a layer beside the staging: what the dry run says of it, the slots
/// a prompt borrows and gives back, a prompt stopped inside a chunk, the promotions, and a whole script, whose logits are
/// those over the mapped pack but for who rounded them.
void moving(const model::ModelAdapter& adapter, model::LoadRequest req, const TinyScript& script) {
    if (!tighten(adapter, req, 8)) return;
    // (other programs take and leave card memory between the dry run and the start: one of a few tries meets a quiet card)
    bool agree = false;
    for (int tries = 0; tries < 4 && !agree; ++tries) {
        const model::MemoryPlan tight = planned(adapter, req);
        int64_t slots = 0;
        (void) tiny_run(adapter, req, {}, "", [&](model::LoadedModel& lm, const std::vector<model::ModelSession*>&) {
            slots = static_cast<const Gemma4Model&>(lm).tier()->gpu_slots();
        });
        const int64_t said = tight.cards.size() == 1 ? (int64_t) tight.cards[0].experts : -1;
        std::printf("places free: %lld slots, the dry run says %lld\n", (long long) slots, (long long) said);
        agree = slots > 0 && std::abs(said - slots) <= 4 * kLayers;
    }
    CHECK(agree);

    const auto look = [&](model::LoadedModel& lm, const std::vector<model::ModelSession*>& ss) {
        const Gemma4Model& m = static_cast<const Gemma4Model&>(lm);
        model::ModelSession& s = *ss[0];
        core::ExpertTier& tier = *m.tier();
        CHECK(tier.visit_reads());
        CHECK(m.swept());
        const auto room = [&] { return tier.slots_by_card().front().bytes; };
        const uint64_t whole = room();

        // a prompt borrows the slots past the copies, and they come back with their experts
        const std::vector<int32_t> text = tiny_script({2400}, 24, 5).tokens;   // (few tokens: their experts earn a place)
        const int64_t start = tier.file_reads().blobs_read();
        uint64_t least = whole;
        int layers = 0;
        const auto watch = [&] {
            least = std::min(least, room());
            ++layers;
            return false;
        };
        CHECK(prompt(s, text, 0, 400, watch));
        const int64_t prompted = tier.file_reads().blobs_read();
        CHECK(layers >= kLayers);
        CHECK(least < whole);
        CHECK(room() == whole);
        const Places before(tier);
        int64_t pos = 400;
        for (int i = 0; i < 24; ++i, pos += 4) CHECK(!window(s, text, pos, 4).empty());
        const int64_t windowed = tier.file_reads().blobs_read();
        const Places after(tier);
        CHECK(prompted > start);
        CHECK(windowed > prompted);
        CHECK(before.card != after.card);
        CHECK(prompt(s, text, pos, 330));
        pos += 330;
        CHECK(room() == whole);
        const Places back(tier);
        CHECK(places_hold("after another prompt", m, req.paths.front()));
        CHECK(!window(s, text, pos, 4).empty());
        std::printf("places free: a prompt read %lld experts, the windows %lld; the card's slots %.0f MiB, %.0f beside a "
                    "prompt; on the card %d experts, %d after the windows, %d after another prompt\n",
                    (long long) (prompted - start), (long long) (windowed - prompted), (double) whole / 1048576.0,
                    (double) least / 1048576.0, Places::count(before.card), Places::count(after.card),
                    Places::count(back.card));

        // stopped inside a chunk: some of its rows are in the window layers' rings, so only a new start may follow
        int asked = 0;
        CHECK(prompt(s, text, 0, 400, [&] { return ++asked == 3; }));
        CHECK(asked == 3);
        CHECK(room() == whole);
        std::vector<int32_t> pick(1);
        model::DecodeRequest r;
        r.tokens = text.data();
        r.n_tokens = 1;
        r.pos = 1;
        r.row_tokens = pick.data();
        CHECK(!s.decode_window(r).ok());
        CHECK(prompt(s, text, 0, 400));
        CHECK(!window(s, text, 400, 2).empty());
        CHECK(s.follow_ram() >= 0);
    };
    const TinyRun run = tight_run(adapter, req, 8, script, "", look, [&req](model::LoadedModel& lm, const std::vector<model::ModelSession*>&) {
        CHECK(places_hold("places free", static_cast<const Gemma4Model&>(lm), req.paths.front()));
    });
    CHECK(tiny_sane("with the places free", run));
    CHECK(tiny_near("places free", tight_run(adapter, req, 8, script, "file-path=0"), run, 0.05));
    CHECK(run.experts.hits > 0 && run.experts.files > 0);
    std::printf("places free: %zu windows, experts looked up %lld, on the card %lld, from the file %lld\n",
                run.logits.size(), (long long) run.experts.lookups, (long long) run.experts.hits,
                (long long) run.experts.files);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("gemma4_file_experts_test: no GPU, skipped\n");
        return 77;
    }
    if (core::current_device_unified_memory()) {
        std::printf("gemma4_file_experts_test: a card without memory of its own keeps its homes, skipped\n");
        return 77;
    }
    struct File {
        std::string path;
        ~File() {
            std::error_code gone;
            std::filesystem::remove(path, gone);
        }
    } pack{std::string(BASALT_TEST_TMPDIR) + "/gemma4_file_experts_test.basalt"};
    if (!write_pack(pack.path)) {
        std::fprintf(stderr, "gemma4_file_experts_test: cannot write %s\n", pack.path.c_str());
        return 1;
    }
    const std::unique_ptr<model::ModelAdapter> adapter = models::gemma4::make_adapter();
    model::LoadRequest req;
    req.paths = {pack.path};
    req.max_context = kContext;
    req.spec = 4;            // the pack's drafter
    req.diag_tier_ram = 12;
    req.diag_tier_vram = 6;

    // A piece of 17 to 320 rows runs in windows where experts are read from the file and as a chunk over the mapped pack:
    // the scripts have none unless chunk-from says 16. A chunk with a tail behind it in one call, chunks alone, a call of
    // two.
    const std::vector<int> turns = {-1, -5, -16, 2035, -1, -16, 400, 7, -4, -16, 1000, 1000, -1, -3, -16, -1};
    exact("one conversation", *adapter, req, tiny_script(turns, kVocab), "", /*refused=*/true);
    // short chunks in small groups, and an embedding that keeps half of its rows
    const std::vector<int> pieces = {17, -2, 64, 200, 5, -16, 1900, -8, 90, -1, -16, 2048, -16, -16};
    exact("small groups", *adapter, req, tiny_script(pieces, kVocab, 7), "chunk-from=16,sweep-group=5,word-rows=2048");
    // two conversations, whose windows run as batches
    model::LoadRequest two = req;
    two.sessions = 2;
    const std::vector<int> rounds = {500, 3, -1, -8, -4, -8, 16, -8, 1900, -1, -2, -8, -8};
    exact("two conversations", *adapter, two, tiny_script(rounds, kVocab, 9), "");

    // a card with room for fewer slots than its experts beside a prompt's staging: a prompt borrows some, and they come back
    // with the same experts
    if (model::LoadRequest small = req; tighten(*adapter, small, 8)) {
        model::LoadRequest roomy = req;
        roomy.diag_tier_vram = small.diag_tier_vram = 10;
        exact("a loan", *adapter, roomy, tiny_script(turns, kVocab, 11), "", false, true, &small, 8);
    }

    // a card without room for homes: copies over the mapped pack too, and swept prompts
    if (model::LoadRequest small = req; tighten(*adapter, small, 5)) {
        small.diag_tier_vram = 5;   // (no slot past the copies: a prompt gives those up, and their experts leave the card)
        const std::vector<int> steps = {700, -1, 40, -16, 200, -5, 900, -3, -16, 12, -1};
        exact("copies alone", *adapter, small, tiny_script(steps, kVocab, 13), "chunk-from=16", false, /*homes=*/false, nullptr, 5);
    }

    const std::vector<int> few = {400, -1, -4, -16, -1, -1, 330, -8, -2, -16, 12, -1, -16};
    moving(*adapter, req, tiny_script(few, 24, 3));

    models::gemma4::Pack read;
    std::string err;
    CHECK(models::gemma4::open_pack(pack.path, read, err));
    if (read.experts.size() == (size_t) kLayers)
        CHECK(tiny_lost_reads("lost reads", *adapter, req, pack.path,
                              read.experts_range.offset + read.experts[(size_t) kLayers - 1].offset, tiny_script({300, -8, -1}, kVocab, 7)));

    std::printf("gemma4_file_experts_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
