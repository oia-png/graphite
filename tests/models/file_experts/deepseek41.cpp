// tests/models/file_experts/deepseek41.cpp - deepseek41 with part of its routed experts in the pack's file: the same logits,
// bit for bit, whether the pack is mapped or the lookups and the prompt path read those experts themselves, around the file
// cache. One session and two in a batch, experts of one size and of a size each, a prompt that borrows the card's room; and
// with the placement free, every expert still where the tier says it is, and the rows of a window that its sessions do not
// keep leave no use behind (needs a GPU).
#include "support/tiny_run.hpp"
#include "support/tiny_tier.hpp"
#include "support/tiny_weights.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/adapter.hpp"
#include "models/deepseek41/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::testing;
namespace ds = basalt::models::deepseek41;

namespace {

// The trunk has the widths its kernels are built for (attn.hpp), so a layer is large however little it holds: few layers, of
// random codes that take no quantizer's time. Layer 1 adds the n-gram rows, layer 2 compresses its latents and picks among
// them, layer 3 reads what it picked.
constexpr int kLayers = 4, kExperts = 64, kUsed = 8, kFF = 256, kVocab = 512;
constexpr int kRam = 24, kCard = 8;   // of a layer's experts: in RAM places, on the card; the others are only in the file
constexpr int kNgram = 3, kNgramCols = kNgram - 1;
constexpr int kLongChunk = (int) (ds::prefillp::kAheadPairs / kUsed) + 512;
constexpr int64_t kEmbd = ds::kAttnEmbd;

uint64_t next_bits(uint64_t& r) {
    r ^= r << 13;
    r ^= r >> 7;
    r ^= r << 17;
    return r;
}

/// `values` IQ4_NL weights, `scale` at most: a block is an FP16 step and 32 codes, and any codes are weights. The values the
/// codes stand for lean to one side, so a step has either sign: the weights have no direction in common.
std::vector<uint8_t> random_codes(int64_t values, float scale, uint32_t seed) {
    std::vector<uint8_t> out((size_t) (values / 32) * 18);
    const uint16_t steps[2] = {ggml_fp32_to_fp16(scale / 127.0f), ggml_fp32_to_fp16(-scale / 127.0f)};
    uint64_t r = 0x9E3779B97F4A7C15ull * (seed + 1ull);
    for (size_t at = 0; at < out.size(); at += 18) {
        const uint16_t step = steps[next_bits(r) >> 63];
        const uint64_t code[2] = {next_bits(r), next_bits(r)};
        std::memcpy(out.data() + at, &step, sizeof step);
        std::memcpy(out.data() + at + sizeof step, code, sizeof code);
    }
    return out;
}

/// `n` floats around `mid`, at most `spread` away.
std::vector<uint8_t> floats(int64_t n, float mid, float spread, uint32_t seed) {
    std::vector<float> v((size_t) n);
    uint64_t r = 0xD1B54A32D192ED03ull * (seed + 1ull);
    for (float& x : v) x = mid + spread * ((float) (next_bits(r) >> 40) / 8388608.0f - 1.0f);
    std::vector<uint8_t> out(v.size() * sizeof(float));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

template <class Fn>
std::string list(int n, Fn fn) {
    std::string s = "[";
    for (int i = 0; i < n; ++i) s += (i ? "," : "") + std::string(fn(i));
    return s + "]";
}

/// Everything but the routed experts. What the layers add stays small beside a token's own embedding, so the tokens spread
/// over the experts evenly.
void trunk(TinyPack& p) {
    using std::to_string;
    std::string geometry = "{";
    const std::pair<const char*, int64_t> sizes[] = {
        {"block_count", kLayers}, {"embedding_length", kEmbd}, {"context_length", 16384},
        {"attention.head_count", ds::kAttnHeads}, {"attention.key_length", ds::kAttnHeadDim},
        {"rope.dimension_count", ds::kAttnRopeDim}, {"attention.q_lora_rank", ds::kAttnQRank},
        {"attention.sliding_window", ds::kAttnWindow}, {"attention.output_group_count", ds::kAttnGroups},
        {"attention.output_lora_rank", ds::kAttnOutRank}, {"attention.indexer.head_count", ds::kIdxHeads},
        {"attention.indexer.key_length", ds::kIdxDim}, {"attention.indexer.top_k", ds::kTopK}, {"expert_count", kExperts},
        {"expert_used_count", kUsed}, {"expert_feed_forward_length", kFF}, {"expert_shared_count", 1}};
    for (const auto& [name, n] : sizes) geometry += "\"" + std::string(name) + "\":" + to_string(n) + ",";
    p.meta("geometry", geometry + "\"expert_weights_scale\":1.0,\"attention.compress_ratios\":[0,0,2,2]}");
    p.key("tokenizer.ggml.tokens", list(kVocab, [](int i) { return "\"t" + to_string(i) + "\""; }));

    uint32_t seed = 1;
    const auto f32 = [&](const std::string& name, std::vector<uint64_t> shape, float mid, float spread) {
        int64_t n = 1;
        for (const uint64_t d : shape) n *= (int64_t) d;
        p.tensor(name, kTinyF32, std::move(shape), floats(n, mid, spread, ++seed));
    };
    const auto codes = [&](const std::string& name, uint64_t in, uint64_t out, float scale) {
        p.tensor(name, GGML_TYPE_IQ4_NL, {in, out}, random_codes((int64_t) (in * out), scale, ++seed));
    };
    const auto bf16 = [&](const std::string& name, uint64_t in, uint64_t out) {
        tiny_tensor(p, name, kTinyBF16, {in, out}, (int64_t) in);
    };
    tiny_tensor(p, "token_embd.weight", GGML_TYPE_Q8_0, {(uint64_t) kEmbd, kVocab}, kEmbd, 3.0f);
    f32("output_norm.weight", {(uint64_t) kEmbd}, 1.0f, 0.2f);
    tiny_tensor(p, "output.weight", GGML_TYPE_Q8_0, {(uint64_t) kEmbd, kVocab}, kEmbd, 0.1f);
    for (int l = 0; l < kLayers; ++l) {
        const std::string b = "blk." + to_string(l) + ".";
        for (const char* side : {"attn", "ffn"}) {
            f32(b + side + "_norm.weight", {(uint64_t) kEmbd}, 1.0f, 0.2f);
            f32(b + "hc_" + side + "_fn.weight", {(uint64_t) (ds::kHcMult * kEmbd), ds::kHcCoef}, 0.0f, 0.005f);
            f32(b + "hc_" + side + "_scale.weight", {3}, 1.0f, 0.1f);
            f32(b + "hc_" + side + "_base.weight", {ds::kHcCoef}, 0.0f, 0.5f);
        }
        codes(b + "attn_kv.weight", kEmbd, ds::kLatent, 0.02f);
        f32(b + "attn_kv_a_norm.weight", {ds::kLatent}, 1.0f, 0.2f);
        codes(b + "attn_q_a.weight", kEmbd, ds::kAttnQRank, 0.02f);
        f32(b + "attn_q_a_norm.weight", {ds::kAttnQRank}, 1.0f, 0.2f);
        codes(b + "attn_q_b.weight", ds::kAttnQRank, ds::kAttnHeads * ds::kAttnHeadDim, 0.02f);
        codes(b + "attn_output_a.weight", ds::kAttnGroupIn, ds::kAttnGroups * ds::kAttnOutRank, 0.02f);
        codes(b + "attn_output_b.weight", ds::kAttnGroups * ds::kAttnOutRank, kEmbd, 0.001f);
        f32(b + "attn_sinks.weight", {ds::kAttnHeads}, 0.0f, 1.0f);
        f32(b + "ffn_gate_inp.weight", {(uint64_t) kEmbd, kExperts}, 0.0f, 0.025f);
        f32(b + "exp_probs_b.bias", {kExperts}, 0.0f, 0.01f);
        codes(b + "ffn_gate_shexp.weight", kEmbd, kFF, 0.01f);
        codes(b + "ffn_up_shexp.weight", kEmbd, kFF, 0.01f);
        codes(b + "ffn_down_shexp.weight", kFF, kEmbd, 0.01f);
    }
    bf16("blk.2.attn_compressor_kv.weight", kEmbd, ds::kLatent);
    bf16("blk.2.attn_compressor_gate.weight", kEmbd, ds::kLatent);
    f32("blk.2.attn_compressor_norm.weight", {ds::kLatent}, 1.0f, 0.2f);
    bf16("blk.2.indexer.attn_k.weight", ds::kLatent, ds::kIdxDim);
    f32("blk.2.indexer.k_norm.weight", {ds::kIdxDim}, 1.0f, 0.2f);
    bf16("blk.2.indexer.attn_q_b.weight", ds::kAttnQRank, ds::kIdxHeads * ds::kIdxDim);
    bf16("blk.2.indexer.proj.weight", kEmbd, ds::kIdxHeads);

    // the n-gram table: a head of rows for the pairs of tokens and one for the triples
    constexpr int kHeads[kNgramCols] = {50021, 50023};
    constexpr int64_t kRows = kHeads[0] + kHeads[1], kRowValues = 256, kRowBytes = 144;
    const auto rows = std::make_shared<std::vector<uint8_t>>(random_codes(kRows * kRowValues, 1.0f, ++seed));
    p.section("engram", rows->size(), [rows](uint64_t off, std::vector<uint8_t>& piece) {
        std::memcpy(piece.data(), rows->data() + off, piece.size());
    });
    p.meta("engram", "{\"section\":\"engram\",\"rows\":" + to_string(kRows) + ",\"row_values\":" + to_string(kRowValues) +
                         ",\"row_bytes\":" + to_string(kRowBytes) + ",\"type_id\":" + to_string((int) GGML_TYPE_IQ4_NL) +
                         ",\"ple.layers\":[1],\"ple.ngram_size\":" + to_string(kNgram) +
                         ",\"ple.heads_per_ngram\":1,\"engram.pad_token_id\":2"
                         ",\"ple.layer_multipliers\":[1000003,998244353,754974721]"
                         ",\"ple.head_vocab_sizes\":[" + to_string(kHeads[0]) + "," + to_string(kHeads[1]) +
                         "],\"ple.head_offsets\":[0," + to_string(kHeads[0]) + "]}");
    p.key("deepseek41.engram.token_map", list(kVocab, [](int i) { return to_string(i); }));
    codes("blk.1.engram_kv.weight", kNgramCols * kRowValues, (ds::kHcMult + 1) * kEmbd, 0.005f);
    f32("blk.1.engram_gate.weight", {(uint64_t) kEmbd, ds::kHcMult}, 0.0f, 1.0f);
}

/// Routed experts of a format each (STQ), so of a size each. Any bits are codes of these formats; the vectors that scale a
/// matrix's rows and columns end the blob.
void experts_of_own_size(TinyPack& p) {
    namespace cpu = kernels::cpu;
    using std::to_string;
    constexpr int kFormats[4][2] = {{192, 196}, {194, 192}, {196, 200}, {200, 196}};   // gate and up, down
    struct Blob {
        uint64_t off = 0, bytes = 0;
    };
    const auto all = std::make_shared<std::vector<Blob>>();
    const size_t vec = cpu::stq_pair_vec_bytes(kEmbd, kFF);
    std::string text = "# experts v8\n", each;
    uint64_t end = 0;
    for (int l = 0; l < kLayers; ++l) {
        const uint64_t lo = end;
        uint64_t most = 0;
        for (int e = 0; e < kExperts; ++e) {
            const auto [gu, d] = kFormats[(size_t) (e + l) % 4];
            const uint64_t n =
                2 * cpu::stq_pair_matrix_bytes(gu, kEmbd, kFF) + cpu::stq_pair_matrix_bytes(d, kFF, kEmbd) + vec;
            each += "e " + to_string(l) + " " + to_string(e) + " " + to_string(gu) + " " + to_string(d) + " " +
                    to_string(gu) + " " + to_string(n) + "\n";
            all->push_back({end, n});
            most = std::max(most, n);
            end += n;
        }
        text += to_string(l) + " " + to_string(kFormats[0][0]) + " " + to_string(kFormats[0][1]) + " " + to_string(lo) +
                " " + to_string(most) + " " + to_string(kFormats[0][0]) + "\n";
    }
    const auto last = std::make_shared<std::pair<size_t, std::vector<uint8_t>>>(SIZE_MAX, std::vector<uint8_t>());
    p.section("experts", end, [all, last, vec](uint64_t off, std::vector<uint8_t>& piece) {
        size_t i = 0;
        while (i + 1 < all->size() && (*all)[i + 1].off <= off) ++i;
        for (uint64_t done = 0; done < piece.size(); ++i) {
            const Blob& b = (*all)[i];
            if (last->first != i) {
                last->first = i;
                last->second.resize((size_t) b.bytes);
                uint64_t r = 0xA0761D6478BD642Full * (i + 1);
                for (size_t at = 0; at < b.bytes; at += 8) {
                    const uint64_t v = next_bits(r);
                    std::memcpy(last->second.data() + at, &v, std::min<size_t>(8, (size_t) b.bytes - at));
                }
                for (size_t at = (size_t) b.bytes - vec; at < b.bytes; at += 2) {   // 0.125 to 0.25, either sign
                    uint16_t h;
                    std::memcpy(&h, last->second.data() + at, 2);
                    h = (uint16_t) ((h & 0x83ffu) | 0x3000u);
                    std::memcpy(last->second.data() + at, &h, 2);
                }
            }
            const uint64_t in = off + done - b.off, n = std::min<uint64_t>(b.bytes - in, piece.size() - done);
            std::memcpy(piece.data() + done, last->second.data() + in, (size_t) n);
            done += n;
        }
    });
    p.section("experts.layout", text + each);
}

struct Temporary {
    std::string path;
    ~Temporary() {
        std::error_code e;
        std::filesystem::remove(path, e);
    }
};

/// What a run shows of itself: how it started and, as the tier outlives the model here, what the tier did.
struct Seen {
    std::shared_ptr<core::ExpertTier> tier;
    std::string where;      // each expert at the start: 'c' on the card, 'r' in RAM and not on the card, 'f' in the file
    bool visits = false, pack_open = false;
    bool near = false;      // what the routers almost chose counts
    bool lent = false;      // the run borrowed the room of the card's slots
    int64_t in_file = 0;    // experts only the file holds
    int64_t gave = 0;       // what the session at rest answers when it is asked to follow the RAM: -1, it has none to give
    uint64_t arenas = 0;    // times the card's slots were allocated
    size_t free_bytes = 0;
    ds::prefillp::Dims dims;
};

auto look_into(Seen& s, bool* kept = nullptr) {
    return [&s, kept](model::LoadedModel& m, const std::vector<model::ModelSession*>& sessions) {
        ds::DsModel& d = dynamic_cast<ds::DsModel&>(m);
        s.tier = d.shared_tier().tier;
        s.visits = s.tier->visit_reads();
        s.pack_open = d.experts_fd() >= 0 || d.embd_fd() >= 0 || d.engram_reader().cached();
        s.near = d.shared_tier().near.on();
        s.in_file = s.tier->spill().experts;
        s.arenas = s.tier->slot_arenas();
        s.dims = d.prompt_dims();
        for (int i = 0; i < kLayers * kExperts; ++i) {
            const core::ExpertTier::Source at = s.tier->locate(i / kExperts, i % kExperts);
            s.where += at.dev ? 'c' : at.pinned ? 'r' : 'f';
        }
        size_t total = 0;
        if (core::gpu_mem_info(&s.free_bytes, &total) != cudaSuccess) s.free_bytes = 0;
        s.gave = sessions.front()->follow_ram();
        if (kept)
            *kept = tiny_counts_kept("free placement", *s.tier, kLayers, d.shared_tier().uses, &d.shared_tier().near, sessions, kVocab);
    };
}

/// A fixed placement: who computes an expert, the card or the pool, rounds its own way.
model::LoadRequest request(const std::string& pack, int sessions = 1) {
    model::LoadRequest r;
    r.paths = {pack};
    r.max_context = 8192;
    r.sessions = sessions;
    r.spec = ds::kMaxT;
    r.diag_tier_ram = kRam;
    r.diag_tier_vram = kCard;
    r.diag_tier_frozen = true;
    return r;
}

bool holds(bool ok, const char* what, const char* why) {
    if (!ok) std::fprintf(stderr, "%s: %s\n", what, why);
    return ok;
}

/// The run read its file experts itself, around the file cache, its prompt's too: each of them once a chunk, which no window
/// looked up.
bool reads_itself(const char* what, const Seen& s, const TinyRun& r) {
    bool ok = holds(s.visits && s.in_file > 0, what, "the tier does not read its file experts itself");
    ok &= holds(!s.pack_open, what, "the pack is still open through the file cache");
    ok &= holds(s.near && s.gave >= 0, what, "the routers' near misses do not count, or the RAM is not followed");
    if (!s.tier) return false;
    const int64_t read = s.tier->file_reads().blobs_read(), windows = s.tier->file_lookups();
    std::printf("%s: %lld experts only in the file, %lld read around the file cache, %lld of them for windows\n", what,
                (long long) s.in_file, (long long) read, (long long) windows);
    ok &= holds(r.experts.files > 0, what, "no window looked up an expert of the file");
    ok &= holds(read - windows >= (int64_t) kLayers * (kExperts - kRam - kCard), what,
                "the prompt did not read through the tier");
    return ok;
}

model::LoadRequest with_reserve(model::LoadRequest r, int mib) {
    r.vram_reserve_given = mib > 0;
    r.vram_reserve_mib = mib;
    return r;
}

/// The script with the pack mapped and with the reads around the file cache: the same bits. A `reserve_mib` leaves the
/// latter run's prompts less room than they ask for beside the card's experts, which stay in the former. `one_chunk` tokens
/// have to fit one chunk of the former.
bool same_bits(const char* what, const model::ModelAdapter& adapter, const model::LoadRequest& req, const TinyScript& s,
               Seen& reads, int reserve_mib = 0, int one_chunk = 0) {
    reads = {};
    const TinyRun b = tiny_run(adapter, reserve_mib > 0 ? with_reserve(req, reserve_mib) : req, s, "", look_into(reads));
    if (!tiny_sane(what, b)) return false;
    bool ok = reads_itself(what, reads, b);
    reads.lent = reads.tier->slot_arenas() > reads.arenas;
    reads.tier.reset();
    Seen mapped;
    TinyRun a;
    // Over a mapped file the card is the only home of some of its experts and copies RAM ones for the rest, as its room
    // allows: the copied ones take RAM places of a layer that the other run gives to experts of the RAM alone.
    for (int copied = 0, tries = 0; tries < 2; ++tries) {
        model::LoadRequest as_mapped = req;
        as_mapped.diag_tier_ram += copied;
        mapped = {};
        a = tiny_run(adapter, as_mapped, s, "file-path=0", look_into(mapped));
        mapped.tier.reset();
        if (!tiny_sane(what, a)) return false;
        const int in_ram = (int) std::count(mapped.where.begin(), mapped.where.end(), 'r') / kLayers;
        if (mapped.where == reads.where || in_ram >= kRam) break;
        copied = kRam - in_ram;
    }
    ok &= holds(!mapped.visits && mapped.pack_open && mapped.in_file > 0 && !mapped.near && mapped.gave < 0, what,
                "the reference does not map the pack");
    ok &= holds(mapped.where == reads.where, what, "the reference starts with other experts on the card or in RAM");
    namespace pp = ds::prefillp;
    ok &= holds(one_chunk == 0 || pp::plan_chunk(mapped.dims, mapped.free_bytes, pp::kMargin, one_chunk).chunk >= one_chunk,
                what, "the card has no room for the long chunk, so nothing was staged ahead");
    return tiny_same(what, a, b) && ok;
}

/// The reserve that leaves the card less than a prompt of `tokens` asks for beside the tier's slots, and enough to start.
int tight_reserve_mib(const Seen& s, int tokens) {
    namespace pp = ds::prefillp;
    int chunk = pp::kMaxChunk;
    while (chunk / 2 >= tokens) chunk /= 2;
    const uint64_t asks = pp::chunk_bytes(s.dims, chunk, tokens) + pp::kMargin;
    const uint64_t least = pp::chunk_bytes(s.dims, pp::kGridChunk, pp::kGridChunk) + pp::kMargin;
    const uint64_t leaves = (asks + least) / 2;
    return s.free_bytes > leaves ? (int) ((s.free_bytes - leaves) >> 20) : 0;
}

/// The placement free: no error, numbers worth reading, other experts on the card than at the start, and every RAM place and
/// card slot holds the bytes of the expert it is said to hold. `lends`: a prompt borrows the card's room, whose slots are all
/// taken again at the end.
bool places_hold(const char* what, const model::ModelAdapter& adapter, model::LoadRequest req, const TinyScript& s, bool lends) {
    req.diag_tier_frozen = false;
    Seen seen;
    bool kept = false;
    const TinyRun r = tiny_run(adapter, req, s, "", look_into(seen, &kept));
    if (!tiny_sane(what, r)) return false;
    bool ok = reads_itself(what, seen, r) && kept;
    ok &= holds(!lends || seen.tier->slot_arenas() > seen.arenas, what, "no prompt borrowed the card's room");
    int earned = 0;
    for (int i = 0; i < kLayers * kExperts; ++i)
        earned += seen.where[(size_t) i] != 'c' && seen.tier->locate(i / kExperts, i % kExperts).dev;
    ok &= holds(earned > 0, what, "no expert earned a copy on the card");
    ds::Pack pack;
    std::string err;
    if (!ds::open_pack(req.paths.front(), pack, err)) return holds(false, what, err.c_str());
    std::printf("%s: %d experts new on the card\n", what, earned);
    ok &= tiny_places_hold(what, *seen.tier, kLayers, pack.experts_range.path, [&](int l, int e) {
        const auto& el = pack.experts[(size_t) l];
        return std::pair<uint64_t, uint64_t>(pack.experts_range.offset + el.blob_offset(e), el.blob_size(e));
    }, lends ? kLayers * kCard : 1);
    seen.tier.reset();
    return tiny_near(what, tiny_run(adapter, req, s, "file-path=0"), r, 0.05) && ok;
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards < 1) {
        std::puts("deepseek41 file experts: no GPU, skipped");
        return 77;
    }
    if (core::current_device_unified_memory()) {
        std::puts("deepseek41 file experts: a card without memory of its own keeps the file mapped, skipped");
        return 77;
    }
    const auto adapter = ds::make_adapter();
    const std::string dir = BASALT_TEST_TMPDIR;
    const Temporary even{dir + "/deepseek41_file_experts.basalt"}, own{dir + "/deepseek41_file_experts_v8.basalt"};
    {
        TinyPack p("deepseek41");
        trunk(p);
        std::vector<TinyExperts> layers;   // of one size but for the second's, as a pack's mix has them
        for (int l = 0; l < kLayers; ++l) {
            const int type = l == 1 ? GGML_TYPE_MXFP4 : GGML_TYPE_NVFP4;
            layers.push_back({l, type, type, kEmbd, kFF});
        }
        if (!tiny_experts(p, kExperts, layers, 0.02f) || !p.write(even.path)) return 1;
        experts_of_own_size(p);
        if (!p.write(own.path)) return 1;
    }
    // The CPU computes a chunk's experts of a few rows if they are in RAM, where the windows of either run leave others: a
    // chunk of few tokens comes before any window, and the ones after windows are so long that every expert has more rows.
    // Between them windows of one and of several rows, and a tail short enough to be read as one.
    const TinyScript script = tiny_script({60, 900, -1, -3, -8, -1, 5, -2, 2100, -1, -4, 600, -1, -1}, kVocab, 1);
    const TinyScript batch = tiny_script({60, 300, -1, -2, -8, -1, 700, -4, -1}, kVocab, 2);
    const TinyScript borrows = tiny_script({1024, 1024, 1024, 1024, 1024, -1, -3, -8, -1, -1, 600, -2, -8, -1}, kVocab, 3);
    Seen seen;
    int fail = !same_bits("one session", *adapter, request(even.path), script, seen);
    const int reserve_mib = tight_reserve_mib(seen, 5 * 1024);
    model::LoadRequest two = request(even.path, 2);
    two.ple_io = "ram";
    fail += !same_bits("two sessions, the n-gram table in RAM", *adapter, two, batch, seen);
    fail += !same_bits("a size per expert", *adapter, request(own.path), script, seen);
    model::LoadRequest one_chunk = request(even.path);   // so long that the mapped pack's groups are staged ahead of it
    one_chunk.max_context = 12288;
    fail += !same_bits("a long chunk", *adapter, one_chunk, tiny_script({kLongChunk, -1, -3, 600, -1}, kVocab, 4), seen,
                       /*reserve_mib=*/0, kLongChunk);
    fail += !same_bits("a loan", *adapter, request(even.path), borrows, seen, reserve_mib) ||
            !holds(seen.lent, "a loan", "the prompt did not borrow the card's room");
    // the placement free, over few tokens: their experts come again and again, and a chunk follows the windows they earn
    // their copies in
    std::vector<int> steps = {1024, 1024, 1024, 1024, 1024};
    steps.insert(steps.end(), 24, -8);
    steps.insert(steps.end(), {600, -2, -8, -1});
    const TinyScript few = tiny_script(steps, 24, 3);
    fail += !places_hold("free placement", *adapter, with_reserve(request(even.path), reserve_mib), few, /*lends=*/true);
    fail += !places_hold("free placement, a size per expert", *adapter, request(own.path), few, /*lends=*/false);
    ds::Pack pack;
    std::string err;
    model::LoadRequest lost = request(even.path);
    lost.ple_io = "ram";   // the n-gram table's reader opens no file that a writer holds
    fail += !holds(ds::open_pack(even.path, pack, err), "lost reads", err.c_str()) ||
            !tiny_lost_reads("lost reads", *adapter, lost, pack.experts_range.path,
                             pack.experts_range.offset + pack.experts[kLayers - 1].blob_offset(0),
                             tiny_script({300, -8, -1}, kVocab, 5));
    std::printf("deepseek41 file experts: %s\n", fail ? "FAILED" : "ok");
    return fail != 0;
}
