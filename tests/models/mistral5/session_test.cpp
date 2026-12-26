// tests/models/mistral5/session_test.cpp - a Mistral 5 session that reads a prompt beside its conversation (fresh_from), on a
// small pack of random weights (needs a GPU). The prompt read at position N gives the logits of the same prompt in a new
// conversation bit for bit, whatever lies below N; the conversation, its checkpoint at N mounted again, goes on with the
// logits and the drafts it has without that reading. With every row on the card, and with the older rows (and, for a long
// read, the indexer's keys) in RAM.
#include "basalt/core/checkpoint_transfer.hpp"
#include "support/tiny_run.hpp"
#include "support/tiny_weights.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

namespace basalt::models::mistral5 {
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

// The kernels fix the head widths and the multiples of the others; the draft head's copy takes no narrower model.
constexpr int kVocab = 512, kExperts = 32, kUsed = 4, kContext = 16384;
constexpr uint64_t kEmbd = 2048, kFf = 256, kFfExp = 256, kLatent = 256, kFfShexp = 256;
constexpr uint64_t kHeads = 2, kIdxHeads = 4, kIdxDim = 128;
constexpr uint64_t kGdpHeads = 2, kGdpN = 1, kConv = 4;
constexpr uint64_t kConvCols = kGdpHeads * (128 + kGdpN * 128 + kGdpN * 64), kOutCols = kGdpHeads * 64;
const std::string kPattern = "ME*E-M*E";   // blocks 0 and 5 DeltaProducts, 2 and 6 attention, 4 dense; experts after 0, 2, 6
constexpr int kMoe = 3;

/// `rows` x `cols` MXFP4 matrices an expert: up, then down; every expert the rows of a few random ones, turned.
std::string expert_sections(std::string& layout) {
    const size_t up_row = kLatent / 32 * 17, down_row = kFfExp / 32 * 17;
    const size_t up = kFfExp * up_row, blob = up + kLatent * down_row;
    std::string all;
    layout = "# experts v3\n";
    for (int l = 0; l < kMoe + 1; ++l) {   // the drafter's layer last
        layout += std::to_string(l) + " 39 39 " + std::to_string(all.size()) + " " + std::to_string(blob) + "\n";
        const std::vector<uint8_t> u = tiny_matrix(GGML_TYPE_MXFP4, (int64_t) kFfExp, (int64_t) kLatent, 0.2f, 100u + (uint32_t) l);
        const std::vector<uint8_t> d = tiny_matrix(GGML_TYPE_MXFP4, (int64_t) kLatent, (int64_t) kFfExp, 0.2f, 200u + (uint32_t) l);
        const auto turned = [&all](const std::vector<uint8_t>& m, size_t row, size_t by) {
            const size_t head = by * row % m.size();
            all.append((const char*) m.data() + head, m.size() - head);
            all.append((const char*) m.data(), head);
        };
        for (size_t e = 0; e < (size_t) kExperts; ++e) {
            turned(u, up_row, 1 + 3 * e);
            turned(d, down_row, 2 + 5 * e);
        }
    }
    return all;
}

bool write_pack(const std::string& path) {
    TinyPack p("mistral5");
    const auto key = [&p](const char* name, const std::string& v) { p.key(std::string("mistral5.") + name, v); };
    const auto num = [&key](const char* name, uint64_t v) { key(name, std::to_string(v)); };
    key("layer_pattern", "\"" + kPattern + "\"");
    num("embedding_length", kEmbd);
    num("feed_forward_length", kFf);
    num("vocab_size", kVocab);
    num("context_length", kContext);
    key("attention.layer_norm_rms_epsilon", "1e-5");
    num("attention.head_count", kHeads);
    num("attention.key_length", 256);
    num("attention.indexer.head_count", kIdxHeads);
    num("attention.indexer.key_length", kIdxDim);
    num("attention.indexer.top_k", 128);
    key("attention.indexer.layer_norm_epsilon", "1e-6");
    num("gdp.head_count", kGdpHeads);
    num("gdp.householder_count", kGdpN);
    num("gdp.conv_kernel", kConv);
    num("gdp.key_length", 128);
    num("gdp.value_length", 64);
    num("residual.stream_count", 3);
    key("residual.max_forget", "0.1");
    num("expert_count", kExperts);
    num("expert_used_count", kUsed);
    num("expert_feed_forward_length", kFfExp);
    num("expert_latent_length", kLatent);
    key("expert_weights_scale", "2.5");
    key("activation_clamp", "16.0");
    num("nextn_predict_layers", 1);
    num("nextn_depth", 3);

    const auto f32 = [&p](const std::string& name, uint64_t n, float scale = 0.5f) {
        tiny_tensor(p, name, kTinyF32, {n}, (int64_t) n, scale);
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
    const auto mx8 = [&p](const std::string& name, uint64_t rows, uint64_t cols, float scale = 0.05f) {
        tiny_tensor(p, name, GGML_TYPE_MXFP8, {cols, rows}, (int64_t) cols, scale);
    };
    const auto bf16 = [&p](const std::string& name, uint64_t rows, uint64_t cols, float scale = 0.05f) {
        tiny_tensor(p, name, kTinyBF16, {cols, rows}, (int64_t) cols, scale);
    };
    const auto ports = [&f32](const std::string& name) {
        for (const char* m : {"_read", "_write", "_retain"}) f32(name + m, 3);
    };
    const auto sdsa = [&](const std::string& b) {
        mx8(b + "attn_qkv", kHeads * 256 + 512, kEmbd);
        mx8(b + "attn_out", kEmbd, kHeads * 256);
        mx8(b + "idx_q", kIdxHeads * kIdxDim, kEmbd);
        bf16(b + "idx_kw", (kIdxDim + kIdxHeads + 15) / 16 * 16, kEmbd);
        norm(b + "idx_q_norm", kEmbd);
        f32(b + "idx_q_norm_b", kEmbd, 0.1f);
        norm(b + "idx_k_norm", kIdxDim);
        f32(b + "idx_k_norm_b", kIdxDim, 0.1f);
    };
    const auto moe = [&](const std::string& b) {
        norm(b + "moe_norm", kEmbd);
        f32(b + "moe_router_bias", kExperts, 0.05f);
        norm(b + "moe_lat_norm", kLatent);
        bf16(b + "moe_router", kExperts, kEmbd, 0.2f);   // large enough that the tokens choose different experts
        bf16(b + "moe_lat_down", kLatent, kEmbd);
        bf16(b + "moe_lat_up", kEmbd, kLatent);
        mx8(b + "shexp_up", kFfShexp, kEmbd);
        mx8(b + "shexp_down", kEmbd, kFfShexp);
    };
    bf16("token_embd", kVocab, kEmbd, 1.0f);
    mx8("output", kVocab, kEmbd);
    norm("output_norm", kEmbd);
    f32("readout", 3);
    for (size_t i = 0; i < kPattern.size(); ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        const char c = kPattern[i];
        const bool routed = i + 1 < kPattern.size() && kPattern[i + 1] == 'E';
        if (c == 'E') continue;
        if (c == '-' || routed) {
            norm(b + "ffn_norm", kEmbd);
            ports(b + "ffn");
        }
        if (c == '-') {
            mx8(b + "ffn_up", kFf, kEmbd);
            mx8(b + "ffn_down", kEmbd, kFf);
            continue;
        }
        norm(b + "attn_norm", kEmbd);
        ports(b + "attn");
        if (c == '*') {
            sdsa(b);
        } else {
            mx8(b + "gdp_in", kConvCols + kOutCols, kEmbd);
            mx8(b + "gdp_out", kEmbd, kOutCols);
            bf16(b + "gdp_ab", kGdpHeads * (1 + kGdpN), kEmbd);
            f32(b + "gdp_conv", kConvCols * kConv);
            f32(b + "gdp_a_log", kGdpHeads);
            f32(b + "gdp_dt_bias", kGdpHeads);
            norm(b + "gdp_norm", kOutCols);
        }
        if (routed) {
            f32(b + "moe_read", 3);
            moe(b);
        }
    }
    for (const char* n : {"mtp.enorm", "mtp.hnorm", "mtp.norm", "mtp.attn_norm", "mtp.ffn_norm"}) norm(n, kEmbd);
    mx8("mtp.eh_proj", kEmbd, 2 * kEmbd);
    sdsa("mtp.");
    moe("mtp.");
    std::string layout;
    p.section("experts", expert_sections(layout));
    p.section("experts.layout", layout);
    return p.write(path);
}

using Ids = std::vector<int32_t>;
Ids text(int n, uint32_t seed) { return tiny_script({n}, kVocab, seed).tokens; }

model::Result read(model::ModelSession& s, const Ids& ids, int64_t pos, std::function<bool()> stop = {}) {
    model::PrefillRequest p;
    p.tokens = ids.data();
    p.n_tokens = p.total_tokens = (int) ids.size();
    p.pos = pos;
    p.stop = std::move(stop);
    const model::Result r = s.prefill_chunk(p);
    s.end_prompt();
    if (!r.ok()) std::fprintf(stderr, "error: a read of %zu tokens at %lld: %s\n", ids.size(), (long long) pos, r.message.c_str());
    return r;
}

struct Case {
    const char* what;
    int64_t window;     // --kv-window
    const char* kv;
    const char* exp;
    int conv;           // the conversation's tokens
    std::vector<int> prompts;   // the prompts' beside it
};

/// What a conversation leaves as it goes on: every row's logits and pick, and the drafts before each window.
struct Trace {
    std::vector<float> logits, chances;
    Ids picks, drafts;
    bool operator==(const Trace& o) const {
        return logits.size() == o.logits.size() && std::memcmp(logits.data(), o.logits.data(), logits.size() * sizeof(float)) == 0 &&
               picks == o.picks && drafts == o.drafts && chances == o.chances;
    }
};

/// Whether `a` is `b`, said with the first row that differs when not.
bool same(const char* what, const Case& c, const Trace& a, const Trace& b) {
    if (a == b) return true;
    size_t i = 0;
    const size_t n = std::min(a.logits.size(), b.logits.size());
    while (i < n && std::memcmp(&a.logits[i], &b.logits[i], sizeof(float)) == 0) ++i;
    std::fprintf(stderr, "error: %s: %s: %zu of %zu logits alike before the first other one (row %zu), picks %s, drafts %s\n", c.what, what, i,
                 b.logits.size(), i / (size_t) kVocab, a.picks == b.picks ? "alike" : "other",
                 a.drafts == b.drafts && a.chances == b.chances ? "alike" : "other");
    return false;
}

/// Windows of `ids` from `pos` on (the last rows of some dropped again), a read between them; `drafting`: drafts are asked for
/// before each window.
Trace goes_on(model::ModelSession& s, const Ids& ids, int64_t pos, bool drafting) {
    Trace t;
    size_t at = 0;
    const auto window = [&](int n, int kept) {
        if (drafting) {
            int32_t d[3];
            float c[3];
            int got = 0;
            CHECK(s.draft_begin(ids[at], pos + (int64_t) at, 3).ok());
            CHECK(s.draft_end(d, c, 3, got, {}).ok());
            t.drafts.push_back(got);
            t.drafts.insert(t.drafts.end(), d, d + got);
            t.chances.insert(t.chances.end(), c, c + got);
        }
        Ids picks((size_t) n);
        model::DecodeRequest r;
        r.tokens = ids.data() + at;
        r.n_tokens = n;
        r.pos = pos + (int64_t) at;
        r.row_tokens = picks.data();
        const model::Result done = s.decode_window(r);
        if (!done.ok()) std::fprintf(stderr, "a window of %d rows at %lld: %s\n", n, (long long) r.pos, done.message.c_str());
        CHECK(done.ok());
        for (int i = 0; done.ok() && i < n; ++i) {
            t.logits.resize(t.logits.size() + (size_t) kVocab);
            CHECK(s.copy_logits(i, t.logits.data() + t.logits.size() - (size_t) kVocab).ok());
        }
        t.picks.insert(t.picks.end(), picks.begin(), picks.end());
        at += (size_t) kept;
    };
    for (const auto [n, kept] : {std::pair{1, 1}, {4, 4}, {4, 2}, {1, 1}, {8, 5}, {1, 1}, {1, 1}}) window(n, kept);
    CHECK(read(s, Ids(ids.begin() + (ptrdiff_t) at, ids.begin() + (ptrdiff_t) at + 60), pos + (int64_t) at).ok());
    at += 60;
    for (const auto [n, kept] : {std::pair{1, 1}, {4, 3}, {1, 1}}) window(n, kept);
    const auto [lo, hi] = std::minmax_element(t.logits.begin(), t.logits.end());
    CHECK(!t.logits.empty() && std::all_of(t.logits.begin(), t.logits.end(), [](float v) { return std::isfinite(v); }) && *lo < *hi);
    return t;
}

/// A checkpoint: the running state after `pos` positions.
struct Saved {
    int64_t pos = 0;
    std::vector<uint8_t> bytes;
};
Saved save(model::ModelSession& s, int64_t pos) {
    core::RunningState st;
    CHECK(s.running_state(pos, true, st).ok());
    Saved c{pos, std::vector<uint8_t>(st.bytes())};
    std::copy(st.head.begin(), st.head.end(), c.bytes.begin());
    std::string err;
    CHECK(core::running_copy_out(st, c.bytes.data(), err));
    return c;
}
void restore(model::ModelSession& s, const Saved& c) {
    core::RunningState st;
    CHECK(s.running_state(c.pos, false, st).ok());
    std::string err;
    CHECK(st.bytes() == c.bytes.size() && core::running_copy_in(st, c.bytes.data(), err));
    CHECK(s.running_restored(c.pos, c.bytes.data()).ok());
}

void beside(const model::ModelAdapter& adapter, model::LoadRequest req, const Case& c) {
    struct Settings {
        std::map<std::string, double> was = core::diagnostics().exp;
        ~Settings() { core::diagnostics().exp = was; }
    } settings;
    std::string err;
    CHECK(!*c.exp || core::parse_exp(c.exp, err));
    req.kv_window = c.window;
    req.kv = c.kv;
    model::Started m;
    const model::Result started = adapter.start(req, m);
    if (!started.ok()) std::fprintf(stderr, "%s: %s\n", c.what, started.message.c_str());
    CHECK(started.ok());
    if (!started.ok()) return;
    model::ModelSession& s = *m.sessions[0];
    CHECK(s.reads_fresh());
    const int failed = g_fail;
    const Ids conv = text(c.conv, 3), next = text(100, 4), after = text(100, 5);
    const int64_t N = c.conv;

    // each prompt as a conversation of its own
    std::vector<Trace> alone;
    for (size_t i = 0; i < c.prompts.size(); ++i) {
        const bool in = read(s, text(c.prompts[i], 10u + (uint32_t) i), 0).ok();
        CHECK(in);
        if (!in) return;   // (nothing after it says more)
        alone.push_back(goes_on(s, after, c.prompts[i], false));
    }

    // the conversation without one beside it
    CHECK(read(s, conv, 0).ok());
    const Saved at = save(s, N);
    const Trace plain = goes_on(s, next, N, true);
    int drafts = 0;
    for (const float p : plain.chances) drafts += p > 0.0f;
    CHECK(drafts > 0);
    restore(s, at);
    CHECK(same("read again", c, goes_on(s, next, N, true), plain));

    for (size_t i = 0; i < c.prompts.size(); ++i) {
        restore(s, at);
        CHECK(s.fresh_from(N).ok());
        CHECK(!s.fresh_from(N).ok());
        const Ids prompt = text(c.prompts[i], 10u + (uint32_t) i);
        const bool in = read(s, prompt, N).ok();
        CHECK(in);
        if (!in) return;
        core::RunningState st;
        std::vector<core::ConversationKv> kv;
        CHECK(!s.running_state(N + c.prompts[i], true, st).ok() && !s.save_cells(kv, N).ok());
        Trace fresh = goes_on(s, after, N + c.prompts[i], true);
        CHECK(std::all_of(fresh.drafts.begin(), fresh.drafts.end(), [](int32_t n) { return n == 0; }));   // no drafts there
        fresh.drafts.clear();
        CHECK(same(("a prompt of " + std::to_string(c.prompts[i]) + " beside it").c_str(), c, fresh, alone[i]));
        CHECK(s.fresh_from(-1).ok());
        Ids pick(1);
        model::DecodeRequest one;
        one.tokens = next.data();
        one.n_tokens = 1;
        one.pos = N;
        one.row_tokens = pick.data();
        CHECK(!s.decode_window(one).ok());   // the running state is still the prompt's
        restore(s, at);
        CHECK(same("the conversation after it", c, goes_on(s, next, N, true), plain));
    }

    // one stopped inside its read, one that only began, and one left for a new conversation
    restore(s, at);
    CHECK(s.fresh_from(N).ok());
    int asked = 0;
    CHECK(read(s, text(c.prompts.back(), 20), N, [&asked] { return ++asked > 2; }).ok());
    restore(s, at);   // (this ends it as well)
    CHECK(same("after a stopped one", c, goes_on(s, next, N, true), plain));
    restore(s, at);
    CHECK(s.fresh_from(N).ok() && s.fresh_from(-1).ok());
    restore(s, at);
    CHECK(same("after one that only began", c, goes_on(s, next, N, true), plain));
    restore(s, at);
    CHECK(s.fresh_from(N).ok() && read(s, after, N).ok());
    CHECK(read(s, text(c.prompts[0], 10), 0).ok());
    CHECK(same("a new conversation after one", c, goes_on(s, after, c.prompts[0], false), alone[0]));
    CHECK(!s.fresh_from(0).ok());
    std::printf("%s: %s, %zu prompts beside %d tokens, %d drafts\n", c.what, g_fail == failed ? "ok" : "FAILED", c.prompts.size(),
                c.conv, drafts);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("mistral5_session_test: no GPU, skipped\n");
        return 77;
    }
    struct File {
        std::string path;
        ~File() {
            std::error_code gone;
            std::filesystem::remove(path, gone);
        }
    };
    const File pack{(std::filesystem::path(BASALT_TEST_TMPDIR) / "mistral5_session_test.basalt").string()};
    if (!write_pack(pack.path)) {
        std::fprintf(stderr, "mistral5_session_test: cannot write its pack under %s\n", BASALT_TEST_TMPDIR);
        return 1;
    }
    const std::unique_ptr<model::ModelAdapter> adapter = models::mistral5::make_adapter();
    model::LoadRequest req;
    req.paths = {pack.path};
    req.max_context = kContext;
    req.spec = 4;
    req.diag_tier_ram = kExperts;
    req.diag_tier_vram = kExperts / 2;
    req.diag_tier_frozen = true;   // (the card and the CPU round differently: no expert may change its side)

    // prompts of windows alone, and of chunks; with --kv-window ones that pass the window's rows and the conversation's
    beside(*adapter, req, {"every row on the card", 0, "", "", 700, {5, 100, 900, 2500}});
    beside(*adapter, req, {"int8 rows", 0, "int8", "", 700, {100, 900}});
    beside(*adapter, req, {"the older rows in RAM", 1024, "", "", 2700, {40, 900, 3500}});
    beside(*adapter, req, {"the indexer's keys aside", 1024, "", "keys-out=2", 2700, {8300, 100}});
    if (g_fail) {
        std::fprintf(stderr, "%d failures\n", g_fail);
        return 1;
    }
    std::printf("mistral5_session_test: ok\n");
    return 0;
}
