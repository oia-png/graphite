// tests/models/file_experts/ernie55.cpp - ernie55 with part of its routed experts in the pack's file, on a small pack of
// random weights (needs a GPU). With the experts' places held fixed, the windows' lookups and the prompt's chunks that read
// them around the file cache leave the logits of a run over the mapped pack, bit for bit, on one card, in a layer split and
// where a prompt borrows the card's room; with the places free, experts come onto the card, leave it for a loan and come back,
// each place with the bytes of its expert. A growth of the K/V that the card has no room for, and reads the drive cannot
// deliver, leave the session working.
#include "basalt/core/device.hpp"
#include "support/tiny_run.hpp"
#include "support/tiny_tier.hpp"
#include "support/tiny_weights.hpp"
#include "models/ernie55/adapter.hpp"
#include "models/ernie55/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

using namespace basalt;
using namespace basalt::testing;
using models::ernie55::ErnieModel;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            if (++g_fail <= 20) std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
        }                                                                     \
    } while (0)

namespace {

// Layer 0 is dense, 1 and 3 attend by HCA, 2 by MLA-DSA. The reader and the kernels fix the other widths; an expert is as
// small as the prompt's products take it.
constexpr int kLayers = 4, kDense = 1, kDsaLayer = 2, kExperts = 512, kUsed = 10, kGroup = 128, kVocab = 512;
constexpr uint64_t kEmbd = 1024, kLatent = 1024, kFf = 1024, kFfExp = 128;
constexpr uint64_t kLora = 1024, kHeads = 8, kOutGroups = 4, kOutLora = 128;

bool write_pack(const std::string& path) {
    TinyPack p("ernie55");
    const auto key = [&p](const std::string& name, auto v) { p.key("ernie55." + name, v); };
    key("block_count", kLayers);
    key("first_k_dense_replace", kDense);
    key("embedding_length", (int64_t) kEmbd);
    key("feed_forward_length", (int64_t) kFf);
    key("context_length", 1 << 20);
    key("vocab_size", kVocab);
    key("attention.layer_norm_rms_epsilon", "1e-6");
    key("attention.sliding_window", 128);
    key("attention.compress_ratios", "[128, 128, 0, 128]");
    key("attention.head_count", (int64_t) kHeads);
    key("attention.head_count_kv", 1);
    key("attention.key_length", 512);
    key("attention.value_length", 512);
    key("attention.q_lora_rank", (int64_t) kLora);
    key("attention.kv_lora_rank", 512);
    key("attention.output_group_count", (int64_t) kOutGroups);
    key("attention.output_lora_rank", (int64_t) kOutLora);
    key("attention.compress_rope_freq_base", "160000.0");
    key("rope.dimension_count", 64);
    key("rope.freq_base", "8000000.0");
    key("rope.scaling.factor", "16.0");
    key("rope.scaling.original_context_length", 65536);
    key("rope.scaling.beta_fast", "32.0");
    key("rope.scaling.beta_slow", "1.0");
    key("mla.head_count", (int64_t) kHeads);
    key("mla.q_lora_rank", (int64_t) kLora);
    key("mla.kv_lora_rank", 512);
    key("mla.qk_nope_head_dim", 192);
    key("mla.qk_rope_head_dim", 64);
    key("mla.v_head_dim", 256);
    key("attention.indexer.head_count", 8);
    key("attention.indexer.key_length", 128);
    key("attention.indexer.top_k", 64);
    key("expert_count", kExperts);
    key("expert_used_count", kUsed);
    key("expert_shared_count", 1);
    key("expert_feed_forward_length", (int64_t) kFfExp);
    key("expert_latent_length", (int64_t) kLatent);
    key("expert_weights_norm", "true");
    key("expert_gate_softcap", "4.0");
    key("expert_up_softcap", "25.0");
    key("hyper_connection.count", 4);
    key("hyper_connection.sinkhorn_iterations", 20);
    key("hyper_connection.epsilon", "1e-6");
    key("has_flashindexer", "false");

    const auto q8 = [&p](const std::string& name, uint64_t cols, uint64_t rows) {
        tiny_tensor(p, name, GGML_TYPE_Q8_0, {cols, rows}, (int64_t) cols, 0.1f);
    };
    const auto bf16 = [&p](const std::string& name, uint64_t cols, uint64_t rows) {
        tiny_tensor(p, name, kTinyBF16, {cols, rows}, (int64_t) cols, 0.1f);
    };
    const auto f32 = [&p](const std::string& name, std::vector<uint64_t> shape, float scale) {
        const int64_t cols = (int64_t) shape[0];
        tiny_tensor(p, name, kTinyF32, std::move(shape), cols, scale);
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
    for (int l = 0; l < kLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        for (const char* hc : {"hc_attn", "hc_ffn"}) {
            f32(b + hc + "_fn.weight", {4 * kEmbd, 24}, 0.02f);
            f32(b + hc + "_base.weight", {24}, 0.5f);
            f32(b + hc + "_scale.weight", {3}, 0.5f);
        }
        norm(b + "attn_norm.weight", kEmbd);
        norm(b + "ffn_norm.weight", kEmbd);
        f32(b + "attn_vha_mix.weight", {kHeads, kHeads}, 0.5f);
        f32(b + "attn_sinks.weight", {kHeads}, 0.5f);
        q8(b + "attn_q_a.weight", kEmbd, kLora);
        norm(b + "attn_q_a_norm.weight", kLora);
        norm(b + "attn_kv_a_norm.weight", 512);
        if (l == kDsaLayer) {
            q8(b + "attn_gate.weight", kLora, kHeads * 256);
            q8(b + "attn_q_b.weight", kLora, kHeads * 256);
            q8(b + "attn_kv_a_mqa.weight", kEmbd, 512 + 64);
            q8(b + "attn_kv_b.weight", 512, kHeads * (192 + 256));
            q8(b + "attn_output.weight", kHeads * 256, kEmbd);
            q8(b + "indexer.attn_q_b.weight", kLora, 8 * 128);
            bf16(b + "indexer.attn_k.weight", kEmbd, 128);
            norm(b + "indexer.k_norm.weight", 128);
            f32(b + "indexer.k_norm.bias", {128}, 0.1f);
            bf16(b + "indexer.proj.weight", kEmbd, 8);
        } else {
            q8(b + "attn_gate.weight", kLora, kOutGroups * kOutLora);
            q8(b + "attn_q_b.weight", kLora, kHeads * 512);
            q8(b + "attn_kv.weight", kEmbd, 512);
            q8(b + "attn_output_a.weight", kHeads / kOutGroups * 512, kOutGroups * kOutLora);
            q8(b + "attn_output_b.weight", kOutGroups * kOutLora, kEmbd);
            f32(b + "attn_compressor_ape.weight", {512, kGroup}, 0.1f);
            bf16(b + "attn_compressor_kv.weight", kEmbd, 512);
            bf16(b + "attn_compressor_gate.weight", kEmbd, 512);
            norm(b + "attn_compressor_norm.weight", 512);
        }
        if (l < kDense) {
            q8(b + "ffn_gate.weight", kEmbd, kFf);
            q8(b + "ffn_up.weight", kEmbd, kFf);
            q8(b + "ffn_down.weight", kFf, kEmbd);
            continue;
        }
        // the router: BF16 values in F32, as a checkpoint has them, large enough that the tokens choose different experts
        std::vector<uint8_t> router = tiny_matrix(kTinyF32, 2 * kExperts, (int64_t) kEmbd, 0.5f, 100u + (uint32_t) l);
        for (size_t i = 0; i < router.size(); i += sizeof(float)) router[i] = router[i + 1] = 0;
        p.tensor(b + "ffn_gate_inp.weight", kTinyF32, {kEmbd, 2 * kExperts}, std::move(router));
        f32(b + "exp_probs_b.bias", {kExperts}, 0.05f);
        norm(b + "exp_probs_scale.weight", kExperts);
        q8(b + "ffn_routed_down.weight", kEmbd, kLatent);
        norm(b + "ffn_latent_norm.weight", kLatent);
        q8(b + "ffn_routed_up.weight", kLatent, kEmbd);
        q8(b + "ffn_gate_shexp.weight", kEmbd, kFfExp);
        q8(b + "ffn_up_shexp.weight", kEmbd, kFfExp);
        q8(b + "ffn_down_shexp.weight", kFfExp, kEmbd);
        experts.push_back({l, GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, (int64_t) kLatent, (int64_t) kFfExp});
    }
    bf16("token_embd.weight", kEmbd, kVocab);
    bf16("output.weight", kEmbd, kVocab);
    norm("output_norm.weight", kEmbd);
    f32("hc_head_fn.weight", {4 * kEmbd, 4}, 0.02f);
    f32("hc_head_base.weight", {4}, 0.5f);
    f32("hc_head_scale.weight", {1}, 0.5f);
    f32("output_multimax_ranges", {4}, 10.0f);
    f32("output_multimax_ts", {4}, 0.05f);
    return tiny_experts(p, kExperts, experts, 0.05f) && p.write(path);
}

/// A script's steps from position 0 on. A window ends with its group of compressed positions at the latest.
struct Steps {
    std::vector<int> n;
    int pos = 0;

    Steps& prompt(std::initializer_list<int> chunks) {
        for (const int c : chunks) {
            n.push_back(c);
            pos += c;
        }
        return *this;
    }
    Steps& windows(std::initializer_list<int> rows, int times = 1) {
        for (; times > 0; --times)
            for (const int r : rows) {
                n.push_back(-std::min(r, kGroup - pos % kGroup));
                pos -= n.back();
            }
        return *this;
    }
};

/// Where the experts of every tier stand: which are on the card, which in a RAM place.
struct Places {
    std::vector<uint8_t> card, ram;

    explicit Places(const ErnieModel& m) {
        for (int c = 0; c < m.cards(); ++c)
            for (int l = 0; l < m.tier_n(c); ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source s = m.shared_tier(c).tier->locate(l, e);
                    card.push_back(s.dev != nullptr);
                    ram.push_back(s.pinned != nullptr);
                }
    }
    static int count(const std::vector<uint8_t>& v) { return (int) std::count(v.begin(), v.end(), uint8_t{1}); }
};

model::Result prompt(model::ModelSession& s, const int32_t* tokens, int n, int64_t pos, bool more = false) {
    model::PrefillRequest p;
    p.tokens = tokens;
    p.n_tokens = p.total_tokens = n;
    p.pos = pos;
    p.more = more;
    return s.prefill_chunk(p);
}

model::Result window(model::ModelSession& s, const int32_t* tokens, int n, int64_t pos) {
    std::vector<int32_t> picks((size_t) n);
    model::DecodeRequest r;
    r.tokens = tokens;
    r.n_tokens = n;
    r.pos = pos;
    r.row_tokens = picks.data();
    return s.decode_window(r);
}

/// Every place of the first card's tier holds its expert.
bool places_hold(const char* what, const ErnieModel& m) {
    const models::ernie55::Pack& pack = m.pack();
    return tiny_places_hold(what, *m.shared_tier(0).tier, m.tier_n(0), m.path(), [&pack](int l, int e) {
        const auto& el = pack.experts[(size_t) (l + kDense)];
        return std::pair<uint64_t, uint64_t>(pack.experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes, el.blob_bytes);
    });
}

/// Whether a prompt borrows the card's room from the experts of `tier`, whose slots are back when it is over.
bool borrows(const core::ExpertTier& tier, model::ModelSession& s) {
    const auto slots = [&tier] { return tier.slots_by_card().front().bytes; };
    const uint64_t whole = slots();
    const std::vector<int32_t> text = tiny_script({300}, kVocab, 9).tokens;
    const bool read = prompt(s, text.data(), 300, 0, /*more=*/true).ok(), borrowed = slots() < whole;
    s.end_prompt();
    return read && borrowed && slots() == whole;
}

/// Card memory that other programs would hold.
struct Ballast {
    std::vector<void*> blocks;

    ~Ballast() {
        for (void* p : blocks) cudaFree(p);
    }
    bool take(uint64_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) bytes) != cudaSuccess) return false;
        blocks.push_back(p);
        return true;
    }
    /// The card's room, piece by piece, until a prompt borrows the slots of `tier`. False when none does.
    bool until_borrowed(const core::ExpertTier& tier, model::ModelSession& s) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        const uint64_t first = tier.free_floor() + (3ull << 29);   // (the first prompt loads its kernels)
        if (!core::device_memory(-1, free_b, total_b, why) || (free_b > first && !take(free_b - first))) return false;
        const uint64_t step = tier.slots_by_card().front().bytes / 2;
        for (uint64_t took = 0; took < first && step > 0; took += step) {
            if (borrows(tier, s)) return true;
            if (!take(step)) return false;
        }
        return false;
    }
};

/// The script over the mapped pack and over reads around the file cache, with the same experts on the card and in RAM.
/// `lends`: the run that reads has so little room on the card that its prompts borrow the experts' slots; false when they did not
/// (another program gave the card some room meanwhile).
bool exact(const char* what, const model::ModelAdapter& adapter, model::LoadRequest req, const TinyScript& script,
           bool lends = false) {
    req.diag_tier_frozen = true;   // (the card and the CPU round differently: no expert may change its side)
    std::vector<Places> at;
    Ballast ballast;
    bool borrowed = true;
    const auto look = [&at, &ballast, &borrowed, lends](bool reads) {
        return [&at, &ballast, &borrowed, lends, reads](model::LoadedModel& lm, const std::vector<model::ModelSession*>& ss) {
            const ErnieModel& m = static_cast<const ErnieModel&>(lm);
            for (int c = 0; c < m.cards(); ++c) {
                CHECK(m.shared_tier(c).tier->visit_reads() == reads);
                CHECK(m.shared_tier(c).tier->file_mapped() != reads);
            }
            CHECK((m.fd() < 0) == reads);   // no descriptor and no view of the pack through the cache stays
            CHECK((ss[0]->follow_ram() < 0) != reads);
            at.emplace_back(m);
            if (reads && lends) borrowed = ballast.until_borrowed(*m.shared_tier(0).tier, *ss[0]);
            // a chunk that fails with more to come leaves nothing open for the script's own
            std::vector<int32_t> bad(300, 1);
            bad[299] = kVocab;
            CHECK(!prompt(*ss[0], bad.data(), 300, 0, /*more=*/true).ok());
        };
    };
    const auto last = [&](model::LoadedModel& lm, const std::vector<model::ModelSession*>& ss) {
        const ErnieModel& m = static_cast<const ErnieModel&>(lm);
        CHECK(places_hold(what, m));
        if (lends) borrowed = borrows(*m.shared_tier(0).tier, *ss[0]) && borrowed;   // (so the script's prompts did)
    };
    const TinyRun mapped = tiny_run(adapter, req, script, "file-path=0", look(false));
    const TinyRun read = tiny_run(adapter, req, script, "", look(true), last);
    CHECK(tiny_sane("over the mapped pack", mapped));
    CHECK(tiny_sane("over reads around the cache", read));
    CHECK(at.size() == 2);
    if (at.size() == 2) {
        CHECK(at[0].card == at[1].card);
        CHECK(at[0].ram == at[1].ram);
        std::printf("%s: %d experts, %d on the card, %d in RAM\n", what, (int) at[1].card.size(), Places::count(at[1].card),
                    Places::count(at[1].ram));
    }
    CHECK(read.experts.files > 0);
    CHECK(tiny_same(what, mapped, read));
    return borrowed;
}

/// The places free: what the prompt and the windows read, the promotions, a loan of the card's room, a window of which some
/// rows are not kept, and a whole script, whose logits are those over the mapped pack but for who rounded them.
void moving(const model::ModelAdapter& adapter, const model::LoadRequest& req, const TinyScript& script) {
    const auto look = [](model::LoadedModel& lm, const std::vector<model::ModelSession*>& ss) {
        const ErnieModel& m = static_cast<const ErnieModel&>(lm);
        model::ModelSession& s = *ss[0];
        core::ExpertTier& tier = *m.shared_tier(0).tier;
        CHECK(tier.visit_reads());
        const std::vector<int32_t> text = tiny_script({300, -8}, kVocab, 5).tokens;
        const int32_t* const again = text.data() + 300;
        const int64_t start = tier.file_reads().blobs_read();
        CHECK(prompt(s, text.data(), 300, 0).ok());
        s.end_prompt();
        const int64_t prompted = tier.file_reads().blobs_read();
        const Places before(m);
        int64_t pos = 300;
        for (int i = 0; i < 16; ++i, pos += 4) CHECK(window(s, again, 4, pos).ok());   // the same tokens: their experts come
        const int64_t windowed = tier.file_reads().blobs_read();
        const Places after(m);
        CHECK(prompted > start);
        CHECK(windowed > prompted);
        CHECK(before.card != after.card);

        int64_t slots = -1;
        CHECK(s.set_low_memory(true, slots).ok());
        const Places lent(m);
        CHECK(Places::count(lent.card) == 0);
        CHECK(window(s, again, 8, pos).ok());
        CHECK(s.set_low_memory(false, slots).ok());
        CHECK(slots > 0);
        CHECK(window(s, again, 8, pos + 8).ok());
        const Places back(m);
        CHECK(Places::count(back.card) > 0);
        CHECK(places_hold("after a loan", m));
        CHECK(s.follow_ram() >= 0);
        CHECK(tiny_counts_kept("places free", tier, m.tier_n(0), m.shared_tier(0).uses, nullptr, ss, kVocab));
        std::printf("places free: the prompt read %lld experts, the windows %lld; on the card %d, %d after the windows, %d "
                    "lent, %d taken back\n", (long long) (prompted - start), (long long) (windowed - prompted),
                    Places::count(before.card), Places::count(after.card), Places::count(lent.card),
                    Places::count(back.card));
    };
    const TinyRun run = tiny_run(adapter, req, script, "", look, [](model::LoadedModel& lm, const std::vector<model::ModelSession*>&) {
        CHECK(places_hold("places free", static_cast<const ErnieModel&>(lm)));
    });
    CHECK(tiny_sane("with the places free", run));
    CHECK(tiny_near("places free", tiny_run(adapter, req, script, "file-path=0"), run, 0.05));
    CHECK(run.experts.hits > 0 && run.experts.files > 0);
    std::printf("places free: %zu windows, experts looked up %lld, on the card %lld, from the file %lld\n",
                run.logits.size(), (long long) run.experts.lookups, (long long) run.experts.hits,
                (long long) run.experts.files);
}

/// Positions that find no room borrow the card's from the experts, and give it back with the experts that were there.
void refused_growth(const model::ModelAdapter& adapter, model::LoadRequest req) {
    req.max_context = 1 << 20;   // whose K/V in fp16 takes more than what stays free below
    req.kv = "fp16";
    req.vram_reserve_mib = 512;   // (with none the growth asks the driver, which may move the memory of a card out of it)
    req.vram_reserve_given = true;
    req.diag_tier_frozen = true;
    const auto look = [](model::LoadedModel& lm, const std::vector<model::ModelSession*>& ss) {
        const ErnieModel& m = static_cast<const ErnieModel&>(lm);
        const Places before(m);
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        CHECK(core::device_memory(-1, free_b, total_b, why));
        const uint64_t keep = m.shared_tier(0).tier->free_floor() + (800ull << 20);   // room for the slots to come back
        Ballast ballast;
        if (free_b > keep) CHECK(ballast.take(free_b - keep));
        const std::vector<int32_t> tokens(8, 1);
        CHECK(window(*ss[0], tokens.data(), 8, m.context() - 8).status == model::Status::Refused);
        const Places after(m);
        CHECK(Places::count(before.card) > 0);
        CHECK(after.card == before.card);
        std::printf("a growth refused: on the card %d experts before, %d after\n", Places::count(before.card),
                    Places::count(after.card));
    };
    CHECK(tiny_sane("after a refused growth", tiny_run(adapter, req, tiny_script({-8}, kVocab), "", look)));
}

/// Reads the drive cannot deliver (tiny_lost_reads).
void lost_reads(const model::ModelAdapter& adapter, const model::LoadRequest& req, const std::string& path) {
    models::ernie55::Pack pack;
    std::string err;
    CHECK(models::ernie55::open_pack(path, pack, err));
    if (pack.experts.size() != (size_t) kLayers) return;
    CHECK(tiny_lost_reads("lost reads", adapter, req, path, pack.experts_range.offset + pack.experts[kLayers - 1].offset,
                          tiny_script({300, -8, -1}, kVocab), [](model::LoadedModel& lm) {
        const ErnieModel& m = static_cast<const ErnieModel&>(lm);
        CHECK(m.shared_tier(0).tier->visit_reads());
        CHECK((m.fd() < 0) == m.shared_tier(0).tier->file_reads().unbuffered());
    }));
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("ernie55_file_experts_test: no GPU, skipped\n");
        return 77;
    }
    if (core::current_device_unified_memory()) {
        std::printf("ernie55_file_experts_test: a card without memory of its own keeps the file mapped, skipped\n");
        return 77;
    }
    struct File {
        std::string path;
        ~File() {
            std::error_code gone;
            std::filesystem::remove(path, gone);
        }
    } pack{std::string(BASALT_TEST_TMPDIR) + "/ernie55_file_experts_test.basalt"};
    if (!write_pack(pack.path)) {
        std::fprintf(stderr, "ernie55_file_experts_test: cannot write %s\n", pack.path.c_str());
        return 1;
    }
    const std::unique_ptr<model::ModelAdapter> adapter = models::ernie55::make_adapter();

    // a chunk the CPU helps with, one the card computes alone, a tail, windows, and a second turn. (The helper takes experts
    // from the RAM places, whose experts the two runs share until the first window: its chunk comes first.)
    const Steps turns = Steps().prompt({200, 316, 5}).windows({1, 4, 8, 8, 1}).prompt({300, 3}).windows({8, 4, 1, 8});
    const TinyScript script = tiny_script(turns.n, kVocab);
    model::LoadRequest req;
    req.paths = {pack.path};
    req.max_context = 1024;
    req.diag_tier_ram = 48;
    req.diag_tier_vram = 16;
    exact("one card", *adapter, req, script);
    // Slots enough for a prompt to borrow, and places in RAM for all their experts, which come back from there. The CPU helps
    // with no chunk of these: it may take an expert whose slot is lent, and rounds its own way.
    model::LoadRequest more = req;
    more.diag_tier_vram = 128;
    more.diag_tier_ram = 192;
    more.diag_rows = 512;   // (else the card's free room sets the chunk's width, and with it how its products are cut)
    const Steps wide = Steps().prompt({300, 270}).windows({1, 4, 8, 8, 1}).prompt({280}).windows({8, 4, 1, 8});
    bool lent = false;
    for (int tries = 0; tries < 4 && !lent; ++tries) lent = exact("a loan", *adapter, more, tiny_script(wide.n, kVocab), /*lends=*/true);
    CHECK(lent);

    model::LoadRequest split = req;
    split.gpus.mode = program::GpuMode::Split;
    split.gpus.cards.resize(2);
    split.gpus.diag_same = true;   // both parts on this card: two tiers, two readers, one descriptor of the pack
    split.gpus.diag_cut = 3;
    split.diag_tier_ram = 96;      // a part of one layer has the places of a whole window's experts
    exact("a layer split", *adapter, split, script);

    const Steps few = Steps().prompt({300}).windows({1, 2, 4, 8}, 12).prompt({40}).windows({8, 1}, 6);
    moving(*adapter, req, tiny_script(few.n, 24, 3));
    refused_growth(*adapter, req);
    lost_reads(*adapter, req, pack.path);

    std::printf("ernie55_file_experts_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
