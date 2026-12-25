// tests/models/file_experts/hy4flash.cpp - hy4flash with part of its routed experts in the pack's file: the same logits, bit
// for bit, whether the pack is mapped or the lookups and the prompt path read those experts themselves, around the file
// cache; one session, two in a batch once the card's room was lent and taken back, and the layers split over two parts, of
// which both read or one maps the pack. With the placement free and that room lent to a prompt: every expert is still where
// the tier says it is, and the rows of a window that its sessions do not keep leave no use behind (needs a GPU).
#include "support/tiny_run.hpp"
#include "support/tiny_tier.hpp"
#include "support/tiny_weights.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/platform/file.hpp"
#include "models/hy4flash/adapter.hpp"
#include "models/hy4flash/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::testing;
namespace hy = basalt::models::hy4flash;

namespace {

// The widths are the model's where its kernels are built for them, the rest is as small as they take it. A dense layer, then
// layers of Q6_K experts and one of smaller NVFP4 ones, sparse and window layers, two of them with n-gram rows.
constexpr int kLayers = 5, kMoe = 4, kExperts = 64, kUsed = 4, kVocab = 512, kHeads = 8, kRank = 256, kFF = 512;
constexpr int64_t kEmbd = 3072, kLatent = 1536;
constexpr bool kWindow[kLayers] = {false, false, true, true, false};
constexpr int kFormat[kMoe] = {GGML_TYPE_Q6_K, GGML_TYPE_NVFP4, GGML_TYPE_Q6_K, GGML_TYPE_Q6_K};
constexpr int kEngram[2] = {1, 3}, kHeadRows = 4099, kCols = 4, kRowValues = 64;   // each column of a layer has its own rows
constexpr int kRam = 40, kCard = 8;   // of a layer's experts: in RAM places, on the card; the others are in the file alone
constexpr int kChunk = 1500;          // rows of a prompt's chunk: enough for the ring of whole layers

/// `n` floats around `mid`, at most `spread` away; `high`: of their upper 16 bits alone, as the routers are stored.
std::vector<uint8_t> floats(int64_t n, float mid, float spread, uint32_t seed, bool high = false) {
    std::vector<uint8_t> out((size_t) n * sizeof(float));
    uint32_t r = seed * 2654435761u + 1u;
    for (int64_t i = 0; i < n; ++i) {
        r = r * 1664525u + 1013904223u;
        const float v = mid + spread * ((float) (r >> 8) / 8388608.0f - 1.0f);
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof bits);
        if (high) bits &= 0xffff0000u;
        std::memcpy(out.data() + (size_t) i * sizeof bits, &bits, sizeof bits);
    }
    return out;
}

template <class Fn>
std::string list(int n, Fn fn) {
    std::string s = "[";
    for (int i = 0; i < n; ++i) s += (i ? "," : "") + std::string(fn(i));
    return s + "]";
}

/// Everything but the routed experts. A token's own embedding outweighs what the layers add to it, so the tokens spread
/// over the experts evenly.
void trunk(TinyPack& p) {
    using std::to_string;
    const auto num = [](const char* key, int64_t v) { return "\"" + std::string(key) + "\":" + to_string(v) + ","; };
    p.meta("geometry",
           "{" + num("block_count", kLayers) + num("embedding_length", kEmbd) + num("feed_forward_length", kFF) +
               num("leading_dense_block_count", kLayers - kMoe) + num("attention.q_lora_rank", kRank) +
               num("attention.kv_lora_rank", 512) + num("attention.key_length_mla", 256) +
               num("attention.value_length_mla", 256) + num("rope.dimension_count", 64) + num("expert_count", kExperts) +
               num("expert_used_count", kUsed) + num("expert_feed_forward_length", kLatent) +
               num("expert_latent_length", kLatent) + num("expert_shared_count", 1) +
               num("attention.indexer.head_count", 4) + num("attention.indexer.key_length", 128) +
               num("attention.indexer.top_k", 256) + num("attention.indexer.kpool", 4) + num("context_length", 16384) +
               "\"attention.head_count\":" + list(kLayers, [](int) { return to_string(kHeads); }) +
               ",\"attention.sliding_window_pattern\":" + list(kLayers, [](int l) { return to_string((int) kWindow[l]); }) +
               ",\"attention.indexer.types\":" + list(kLayers, [](int l) { return to_string((int) !kWindow[l]); }) +
               ",\"swiglu_clamp_exp\":" + list(kLayers, [](int) { return "10"; }) + "}");
    p.key("tokenizer.ggml.tokens", list(kVocab, [](int i) { return "\"t" + to_string(i) + "\""; }));

    uint32_t seed = 0;
    const auto f32 = [&](const std::string& name, std::vector<uint64_t> shape, float mid, float spread, bool high = false) {
        int64_t n = 1;
        for (const uint64_t d : shape) n *= (int64_t) d;
        p.tensor(name, kTinyF32, std::move(shape), floats(n, mid, spread, ++seed, high));
    };
    const auto q8 = [&](const std::string& name, int64_t in, int64_t out, float scale) {
        tiny_tensor(p, name, GGML_TYPE_Q8_0, {(uint64_t) in, (uint64_t) out}, in, scale);
    };
    q8("token_embd.weight", kEmbd, kVocab, 8.0f);
    tiny_tensor(p, "output.weight", kTinyBF16, {(uint64_t) kEmbd, kVocab}, kEmbd, 0.1f);
    f32("output_norm.weight", {(uint64_t) kEmbd}, 1.0f, 0.2f);
    f32("output_hc_fn.weight", {(uint64_t) (4 * kEmbd), 4}, 0.0f, 0.005f);
    f32("output_hc_scale.weight", {2}, 1.0f, 0.1f);
    f32("output_hc_base.weight", {4}, 0.0f, 0.5f);
    for (int l = 0; l < kLayers; ++l) {
        const std::string b = "blk." + to_string(l) + ".";
        for (const char* side : {"attn", "ffn"}) {
            f32(b + "hc_" + side + "_fn.weight", {(uint64_t) (4 * kEmbd), 8}, 0.0f, 0.005f);
            f32(b + "hc_" + side + "_scale.weight", {2}, 1.0f, 0.1f);
            f32(b + "hc_" + side + "_base.weight", {8}, 0.0f, 0.5f);
            f32(b + side + "_norm.weight", {(uint64_t) kEmbd}, 1.0f, 0.2f);
        }
        f32(b + "post_attention_norm.weight", {(uint64_t) kEmbd}, 0.2f, 0.05f);
        f32(b + "post_ffw_norm.weight", {(uint64_t) kEmbd}, 0.2f, 0.05f);
        q8(b + "attn_q_a.weight", kEmbd, kRank, 0.02f);
        f32(b + "attn_q_a_norm.weight", {kRank}, 1.0f, 0.2f);
        q8(b + "attn_q_b.weight", kRank, kHeads * 256, 0.05f);
        q8(b + "attn_kv_a_mqa.weight", kEmbd, 512 + 64, 0.02f);
        f32(b + "attn_kv_a_norm.weight", {512}, 1.0f, 0.2f);
        q8(b + "attn_k_b.weight", 192, kHeads * 512, 0.05f);
        q8(b + "attn_v_b.weight", 512, kHeads * 256, 0.05f);
        f32(b + "attn_sinks.weight", {kHeads}, 0.0f, 1.0f);
        q8(b + "attn_gate.weight", kEmbd, kHeads * 256, 0.02f);
        q8(b + "attn_output.weight", kHeads * 256, kEmbd, 0.02f);
        if (!kWindow[l]) {
            q8(b + "indexer.attn_k.weight", kEmbd, 128, 0.02f);
            f32(b + "indexer.k_norm.weight", {128}, 1.0f, 0.2f);
            q8(b + "indexer_compressor_value.weight", 128, 128, 0.1f);
            q8(b + "indexer_compressor_gate.weight", 128, 128, 0.1f);
            f32(b + "indexer_compressor_ape.weight", {128, 4}, 0.0f, 0.1f);
            f32(b + "indexer_compressor_norm.weight", {128}, 1.0f, 0.2f);
            q8(b + "indexer.attn_q_b.weight", kRank, 4 * 128, 0.05f);
            f32(b + "indexer.proj.weight", {(uint64_t) kEmbd, 4}, 0.0f, 0.02f);
        }
        if (l < kLayers - kMoe) {
            q8(b + "ffn_gate.weight", kEmbd, kFF, 0.02f);
            q8(b + "ffn_up.weight", kEmbd, kFF, 0.02f);
            q8(b + "ffn_down.weight", kFF, kEmbd, 0.02f);
            continue;
        }
        f32(b + "ffn_gate_inp.weight", {(uint64_t) kEmbd, kExperts}, 0.0f, 0.025f, /*high=*/true);
        f32(b + "exp_probs_b.bias", {kExperts}, 0.0f, 0.01f);
        q8(b + "ffn_routed_down.weight", kEmbd, kLatent, 0.02f);
        q8(b + "ffn_routed_up.weight", kLatent, kEmbd, 0.02f);
        q8(b + "ffn_gate_shexp.weight", kEmbd, kLatent, 0.02f);
        q8(b + "ffn_up_shexp.weight", kEmbd, kLatent, 0.02f);
        q8(b + "ffn_down_shexp.weight", kLatent, kEmbd, 0.02f);
    }
    for (const int l : kEngram) {
        const std::string b = "blk." + to_string(l) + ".";
        f32(b + "engram_lookup_norm.weight", {kRowValues, kCols}, 1.0f, 0.2f);
        q8(b + "engram_kv.weight", kCols * kRowValues, 5 * kEmbd, 0.05f);
        f32(b + "engram_kv_b.weight", {(uint64_t) kEmbd, 5}, 0.0f, 0.01f);
        f32(b + "engram_gate.weight", {(uint64_t) kEmbd, 4}, 0.0f, 0.02f);
        f32(b + "engram_pre_gamma.weight", {(uint64_t) kEmbd}, 1.0f, 0.2f);
        f32(b + "engram_hc_scale.weight", {(uint64_t) kEmbd, 4}, 0.0f, 0.2f);
    }
    // the n-gram table: E4M3 codes between 0.5 and 7.5 in size
    constexpr int kTableCols = 2 * kCols;
    p.section("engram", (uint64_t) kTableCols * kHeadRows * kRowValues, [](uint64_t off, std::vector<uint8_t>& piece) {
        for (size_t i = 0; i < piece.size(); ++i) {
            const uint64_t r = ((off + i) / kRowValues * 40503ull + (off + i) % kRowValues) * 0x9E3779B97F4A7C15ull;
            piece[i] = (uint8_t) ((0x30u + (uint32_t) (r >> 59)) | ((uint32_t) (r >> 51) & 0x80u));
        }
    });
    p.meta("engram", "{\"section\":\"engram\",\"type_id\":43," + num("rows", kTableCols * kHeadRows) +
                         num("row_bytes", kRowValues) + num("row_values", kRowValues) +
                         "\"ple.layers\":" + list(2, [](int i) { return to_string(kEngram[i]); }) +
                         ",\"ple.ngram_size\":3,\"ple.heads_per_ngram\":2,\"engram.pad_token_id\":2" +
                         ",\"ple.layer_multipliers\":[1000003,998244353,754974721,1000033,167772161,469762049]" +
                         ",\"ple.head_vocab_sizes\":" + list(kTableCols, [](int) { return to_string(kHeadRows); }) +
                         ",\"ple.head_offsets\":" + list(kTableCols, [](int i) { return to_string(i * kHeadRows); }) + "}");
    p.key("hy_v4_flash.engram.token_map", list(kVocab, [](int i) { return to_string(i); }));
}

struct Temporary {
    std::string path;
    ~Temporary() {
        std::error_code e;
        std::filesystem::remove(path, e);
    }
};

bool holds(bool ok, const char* what, const char* why) {
    if (!ok) std::fprintf(stderr, "%s: %s\n", what, why);
    return ok;
}

/// Each expert's place: 'c' on the card, 'r' in RAM and not on the card, 'f' in the file; or on the card or not alone.
std::string places(const core::ExpertTier& tier, int layers, bool card_alone = false) {
    std::string where;
    for (int i = 0; i < layers * kExperts; ++i) {
        const core::ExpertTier::Source at = tier.locate(i / kExperts, i % kExperts);
        where += at.dev ? 'c' : at.pinned && !card_alone ? 'r' : 'f';
    }
    return where;
}

/// What a run shows of itself: how it started and, as the tiers outlive the model here, what they did.
struct Seen {
    struct Part {   // the model, or its layers on one side of a split
        std::shared_ptr<core::ExpertTier> tier;
        bool visits = false, near = false;
        int64_t in_file = 0;   // experts neither in RAM nor on the card
    };
    std::vector<Part> parts;
    std::string where;
    int reading = 0;           // parts whose tier reads the file's experts itself
    bool pack_open = false;
    int64_t gave = 0;          // what the session answers at rest when it is asked to follow the RAM
    uint64_t arenas = 0;       // times the card's slots were allocated
    int64_t ringed = 0;        // layers of prompts whose experts came through the ring
    bool woke = false;         // the card's experts are on it again after its room was lent
    int64_t low = -1;          // its slots meanwhile
};

void look_into(Seen& s, model::LoadedModel& m, const std::vector<model::ModelSession*>& ss) {
    const hy::Hy4Model& h = dynamic_cast<const hy::Hy4Model&>(m);
    for (int c = 0; c < h.cards(); ++c) {
        const hy::Hy4Model::SharedTier& t = h.shared_tier(c);
        const std::string where = places(*t.tier, h.tier_layers(c));
        s.parts.push_back({t.tier, t.tier->visit_reads(), t.near.on(), std::count(where.begin(), where.end(), 'f')});
        s.where += where;
        s.reading += s.parts.back().visits;
    }
    s.pack_open = h.fd() >= 0 || h.engram_reader().cached() || h.token_rows_cached();
    s.gave = ss.front()->follow_ram();
    s.arenas = s.parts.front().tier->slot_arenas();
}

/// The same as tiny_run's callback; `loan`: then the card's room is given away whole and taken back.
TinyLook look_into(Seen& s, bool loan = false) {
    return [&s, loan](model::LoadedModel& m, const std::vector<model::ModelSession*>& ss) {
        look_into(s, m, ss);
        if (!loan) return;
        const core::ExpertTier& tier = *s.parts.front().tier;
        const std::string was = places(tier, kMoe, /*card_alone=*/true);
        int64_t back = 0;
        s.woke = ss.front()->set_low_memory(true, s.low).ok() && ss.front()->set_low_memory(false, back).ok() && back > 0 &&
                 places(tier, kMoe, /*card_alone=*/true) == was;
    };
}

TinyLook count_ringed(Seen& s) {
    return [&s](model::LoadedModel& m, const std::vector<model::ModelSession*>&) {
        const hy::Hy4Model& h = dynamic_cast<const hy::Hy4Model&>(m);
        for (int c = 0; c < h.cards(); ++c) s.ringed += h.shared_tier(c).ringed;
    };
}

/// A fixed placement: who computes an expert, the card or the pool, rounds its own way.
model::LoadRequest request(const std::string& pack, int sessions = 1) {
    model::LoadRequest r;
    r.paths = {pack};
    r.max_context = 4096;
    r.sessions = sessions;
    r.spec = hy::kMaxWindow;
    r.diag_rows = kChunk;
    r.diag_tier_ram = kRam;
    r.diag_tier_vram = kCard;
    r.diag_tier_frozen = true;
    return r;
}

/// `reading` of the run's parts read their file experts themselves, around the file cache, their prompts' too, and with no
/// other part nothing keeps the pack open.
bool reads_itself(const char* what, const Seen& s, const TinyRun& r, int reading = 1) {
    bool ok = holds(s.reading == reading, what, "other parts than were asked for read their file experts themselves");
    ok &= holds(s.pack_open == (reading < (int) s.parts.size()), what, "the pack is open through the file cache, or a part cannot read it");
    ok &= holds(s.gave >= 0, what, "the session does not follow the RAM");
    ok &= holds(r.experts.files > 0, what, "no window looked up an expert of the file");
    for (const Seen::Part& p : s.parts) {
        ok &= holds(p.in_file > 0, what, "memory holds every expert");
        ok &= holds(p.near == p.visits, what, "the routers' near misses do not count, or count for nothing");
        if (!p.visits) continue;
        const int64_t read = p.tier->file_reads().blobs_read(), windows = p.tier->file_lookups();
        std::printf("%s: %lld experts only in the file, %lld read around the file cache, %lld of them for windows\n", what,
                    (long long) p.in_file, (long long) read, (long long) windows);
        ok &= holds(read - windows >= p.in_file, what, "the prompts did not read through the tier");
    }
    return ok;
}

/// The script with the pack mapped and with the reads around the file cache, by `reading` parts: the same bits.
bool same_bits(const char* what, const model::ModelAdapter& adapter, const model::LoadRequest& req, const TinyScript& s,
               bool loan = false, int reading = 1) {
    Seen reads, mapped;
    const TinyRun b = tiny_run(adapter, req, s, "", look_into(reads, loan), count_ringed(reads));
    if (!tiny_sane(what, b)) return false;
    bool ok = reads_itself(what, reads, b, reading);
    reads.parts.clear();
    TinyRun a;
    for (const int copied : {0, kCard}) {   // over a mapped file the card's experts are at home there, or copies of RAM ones
        model::LoadRequest as_mapped = req;
        as_mapped.diag_tier_ram += copied;
        mapped = {};
        a = tiny_run(adapter, as_mapped, s, "file-path=0", look_into(mapped, loan), count_ringed(mapped));
        if (!tiny_sane(what, a)) return false;
        if (mapped.where == reads.where) break;
    }
    ok &= holds(mapped.reading == 0 && mapped.pack_open && mapped.gave < 0, what, "the reference does not map the pack");
    for (const Seen::Part& p : mapped.parts) ok &= holds(!p.near, what, "the reference counts near misses, which it has no use for");
    ok &= holds(mapped.where == reads.where, what, "the reference starts with other experts on the card or in RAM");
    if (loan) ok &= holds(reads.low == 0 && reads.woke && mapped.woke, what, "a loan left other experts on the card");
    std::printf("%s: %lld layers of prompts from the ring, %lld over the mapped pack\n", what, (long long) reads.ringed,
                (long long) mapped.ringed);
    ok &= holds(reads.ringed == mapped.ringed && reads.ringed > 0, what, "the prompts did not go through the ring in both runs");
    return tiny_same(what, a, b) && ok;
}

/// The layers from `cut` on in a second part, on the same card.
model::LoadRequest split(model::LoadRequest r, int cut) {
    r.gpus.mode = program::GpuMode::Split;
    r.gpus.cards.resize(2);
    r.gpus.diag_same = true;
    r.gpus.diag_cut = cut;
    return r;
}

/// The windows' tokens drawn from `few` alone: the experts they choose come again and again and earn a copy on the card.
TinyScript of_few_tokens(TinyScript s, int32_t few) {
    size_t at = 0;
    for (const int step : s.steps) {
        for (int i = 0; i < -step; ++i) s.tokens[at + (size_t) i] %= few;
        at += (size_t) std::abs(step);
    }
    return s;
}

/// The placement free, the card's room borrowed: no error, numbers worth reading, and every RAM place and card slot holds
/// the bytes of the expert it is said to hold.
bool places_hold(const char* what, const model::ModelAdapter& adapter, model::LoadRequest req, const TinyScript& s) {
    req = tiny_short_of_room(adapter, req, hy::kPoolKeep);
    req.diag_tier_frozen = false;
    Seen seen;
    bool kept = false;
    const TinyRun r = tiny_run(adapter, req, s, "", [&](model::LoadedModel& m, const std::vector<model::ModelSession*>& ss) {
        look_into(seen, m, ss);
        const hy::Hy4Model::SharedTier& t = dynamic_cast<const hy::Hy4Model&>(m).shared_tier();
        kept = tiny_counts_kept(what, *t.tier, kMoe, t.uses, &t.near, ss, kVocab);
    });
    if (!tiny_sane(what, r)) return false;
    bool ok = reads_itself(what, seen, r) && kept;
    core::ExpertTier& tier = *seen.parts.front().tier;
    ok &= holds(tier.slot_arenas() > seen.arenas, what, "no prompt borrowed the card's room");
    tier.settle();
    const std::string last = places(tier, kMoe);
    int64_t earned = 0;
    for (size_t i = 0; i < last.size(); ++i) earned += last[i] == 'c' && seen.where[i] != 'c';
    ok &= holds(earned > 0, what, "no expert earned a copy on the card");
    hy::Pack pack;
    std::string err;
    if (!hy::open_pack(req.paths.front(), pack, err)) return holds(false, what, err.c_str());
    std::printf("%s: %lld experts new on the card\n", what, (long long) earned);
    ok &= tiny_places_hold(what, tier, kMoe, req.paths.front(), [&](int l, int e) {
        const hy::ExpertLayer& el = pack.experts[(size_t) (l + kLayers - kMoe)];
        return std::pair<uint64_t, uint64_t>(pack.experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes, el.blob_bytes);
    }, kMoe * kCard);
    seen.parts.clear();
    return tiny_near(what, tiny_run(adapter, req, s, "file-path=0"), r, 0.05) && ok;
}

/// Reads the drive cannot deliver (tiny_lost_reads), with the Engram table in RAM: its reader opens no file a writer holds.
bool lost_reads(const model::ModelAdapter& adapter, model::LoadRequest req) {
    req.ple_io = "ram";
    hy::Pack pack;
    std::string err;
    if (!hy::open_pack(req.paths.front(), pack, err)) return holds(false, "lost reads", err.c_str());
    return tiny_lost_reads("lost reads", adapter, req, req.paths.front(),
                           pack.experts_range.offset + pack.experts[kLayers - 1].offset, tiny_script({300, -8, -1}, kVocab, 5));
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards < 1) {
        std::puts("hy4flash file experts: no GPU, skipped");
        return 77;
    }
    if (core::current_device_unified_memory()) {
        std::puts("hy4flash file experts: a card without memory of its own keeps the file mapped, skipped");
        return 77;
    }
    const auto adapter = hy::make_adapter();
    const Temporary pack{std::string(BASALT_TEST_TMPDIR) + "/hy4flash_file_experts.basalt"};
    {
        TinyPack p("hy4flash");
        trunk(p);
        std::vector<TinyExperts> layers;
        for (int l = 0; l < kMoe; ++l) layers.push_back({l + kLayers - kMoe, kFormat[l], kFormat[l], kLatent, kLatent});
        if (!tiny_experts(p, kExperts, layers, 0.05f) || !p.write(pack.path)) return 1;
    }
    // A short prompt first, then windows of one row and of several, a chunk through the ring with a tail of a few tokens,
    // and a prompt read in two calls, the second staged without the ring. Of a chunk that is not ringed the CPU computes
    // the experts of up to 8 rows that are in RAM, and the arms hold other ones there after a window or a loan: only the
    // first prompt of all may have such experts, the later ones have more rows for each.
    const TinyScript script = tiny_script({300, -1, -3, -8, -1, kChunk + 6, -2, -1, 1024, 1000, -4, -1, -8}, kVocab, 1);
    const TinyScript batch = tiny_script({kChunk + 6, -1, -2, -8, -1, 1000, -1, -4, -1}, kVocab, 2);
    const TinyScript free = of_few_tokens(
        tiny_script({300, -1, -3, -8, 2100, -1, -8, -2, -1, -1, -8, 1200, -1, -8, -8, -4, -1}, kVocab, 3), 6);
    int fail = 0;
    fail += !same_bits("one session", *adapter, request(pack.path), script);
    fail += !same_bits("two sessions", *adapter, request(pack.path, 2), batch, /*loan=*/true);
    // both parts have the places of a window's picks and one more; then the second, of one layer, has too few and maps the pack
    fail += !same_bits("a split", *adapter, split(request(pack.path), 3), script, false, /*reading=*/2);
    model::LoadRequest uneven = split(request(pack.path), 4);
    uneven.diag_tier_ram = 24;
    fail += !same_bits("a split with a mapped part", *adapter, uneven, script, false, /*reading=*/1);
    fail += !places_hold("free placement", *adapter, request(pack.path, 2), free);
    fail += !lost_reads(*adapter, request(pack.path));
    std::printf("hy4flash file experts: %s\n", fail ? "FAIL" : "ok");
    return fail ? 1 : 0;
}
