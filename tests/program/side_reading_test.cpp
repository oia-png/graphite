// tests/program/side_reading_test.cpp - GEN ... fresh=N through SessionRequest (CPU only): ids read beside a conversation are
// answered as a conversation of their own, and whatever ends them (the reply's end, a STOP, a refused or failed call, an
// exception) leaves the session at N with the conversation's cells, state and checkpoints, so its next turn is answered as if
// nothing had been read beside it; requests that cannot be one are refused before the session is touched.
#include "session_runtime.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/protocol.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <io.h>
#define dup _dup
#define dup2 _dup2
#define close _close
#define fileno _fileno
#else
#include <unistd.h>
#endif

using namespace basalt::program::serve;
using basalt::model::Result;
using basalt::model::Status;
using Ids = std::vector<int32_t>;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                                                \
    do {                                                                                                        \
        if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s [%s]\n", __FILE__, __LINE__, #c, g_case.c_str()); ++g_fail; } \
    } while (0)
std::string g_case;

constexpr int32_t kEos = 2, kTurn = 5, kPad = 10;
constexpr int64_t kContext = 512;
constexpr uint64_t kNew = 0xcbf29ce484222325ull;

uint64_t mix(uint64_t h, uint64_t v) { return (h ^ (v + 0x9e3779b97f4a7c15ull)) * 0x100000001b3ull; }

/// A model whose cells are the tokens by position and whose running state is a hash of those read. A pick hashes the state
/// and every cell its row sees, so a cell or a state of something else changes the reply.
struct FakeSession final : basalt::model::ModelSession {
    struct State {
        uint64_t hash = kNew;
        int64_t pos = 0;
    };
    std::vector<int32_t> cells = std::vector<int32_t>((size_t) kContext, -1);
    State st;
    bool known = true;    // `st` is the state of the cells before st.pos
    int64_t from = 0;     // fresh_from
    bool can = true, switches = true, saves = true, mounts = true;
    int eos_after = -1;   // the windows until a pick that ends the reply (-1: none)
    std::vector<int64_t> switched, restored;
    std::vector<int32_t> history;
    int reads = 0, windows = 0, parks = 0;
    /// Asked before every read (`read`) and window, at its first position.
    std::function<Result(int64_t pos, bool read)> before;

    bool reads_fresh() const override { return can; }
    Result fresh_from(int64_t pos) override {
        switched.push_back(pos);
        if (pos < 0) {
            known = known && from == 0;
            from = 0;
            return {};
        }
        if (!switches || !known || from > 0 || pos < 1 || pos != st.pos) return {Status::Error, "no way to read here"};
        from = pos;
        st.hash = kNew;
        return {};
    }

    Result run(const int32_t* tokens, int n, int64_t pos, bool read) {
        if (before)
            if (Result r = before(pos, read); !r.ok()) {
                known = known && r.status == Status::Refused;
                return r;
            }
        if (pos == 0) {
            st = State{};
            known = true;
            from = 0;
        }
        if (!known || pos != st.pos || pos + n > kContext) return {Status::Error, "the conversation does not stand there"};
        for (int i = 0; i < n; ++i) {
            cells[(size_t) st.pos++] = tokens[i];
            st.hash = mix(st.hash, (uint64_t) tokens[i]);
        }
        return {};
    }
    Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        ++reads;
        Result done = run(r.tokens, r.n_tokens, r.pos, true);
        if (done.ok() && r.stop && r.stop()) known = false;   // a stopped read stands nowhere
        return done;
    }
    Result decode_window(const basalt::model::DecodeRequest& r) override {
        ++windows;
        if (Result done = run(r.tokens, r.n_tokens, r.pos, false); !done.ok()) return done;
        uint64_t h = st.hash;
        for (int64_t i = from; i < st.pos; ++i) h = mix(h, (uint64_t) cells[(size_t) i]);
        const int32_t pick = eos_after >= 0 && eos_after-- == 0 ? kEos : 20 + (int32_t) ((h >> 20) % 40);
        if (r.next_token) *r.next_token = pick;
        if (r.row_tokens) r.row_tokens[r.n_tokens - 1] = pick;
        if (r.history) history.insert(history.end(), r.history, r.history + (size_t) r.n_tokens * r.history_len);
        return {};
    }
    Result set_logit_bias(const float*) override { return {}; }

    size_t running_bytes() const override { return sizeof(State); }
    Result running_state(int64_t pos, bool save, basalt::core::RunningState& rs) override {
        if (save && (!saves || !known || from > 0 || pos != st.pos)) return {Status::Error, "no state to save"};
        rs.head.resize(sizeof st);
        if (save) std::memcpy(rs.head.data(), &st, sizeof st);
        return {};
    }
    Result running_restored(int64_t pos, const uint8_t* head) override {
        restored.push_back(pos);
        if (!mounts) return {Status::Error, "the state does not mount"};
        std::memcpy(&st, head, sizeof st);
        known = st.pos == pos;
        from = 0;
        return {};
    }
    size_t cells_bytes(int64_t positions) const override { return (size_t) positions * 4; }
    Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        ++parks;
        CHECK(from == 0);
        basalt::core::ConversationKv k;
        k.format = 1;
        k.page_size = 1;
        k.cells = (int) positions;
        k.head_dim = 4;
        k.k.resize((size_t) positions * 4);
        k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) {
            std::memcpy(p, (const uint8_t*) cells.data() + at, n);
            return true;
        });
        kv.assign(1, std::move(k));
        return {};
    }
    Result restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        kv[0].k.read(cells.data(), 0, (size_t) positions * 4);
        return {};
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() {
        d.n_vocab = 64;
        d.n_embd = 4;
    }
    const basalt::model::ModelDesc& desc() const override { return d; }
    Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    Result attach(const basalt::model::LoadRequest&, std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

/// What `run` writes to stdout.
template <class Fn>
std::string written(Fn run) {
    static const std::string path = (std::filesystem::temp_directory_path() /
                                     ("basalt-side-reading-" + std::to_string((long long) basalt::platform::process_id()))).string();
    std::fflush(stdout);
    const int out = dup(fileno(stdout));
    std::FILE* const to = std::fopen(path.c_str(), "wb");
    if (!to || dup2(fileno(to), fileno(stdout)) < 0) std::abort();
    run();
    std::fflush(stdout);
    dup2(out, fileno(stdout));
    close(out);
    std::fclose(to);
    std::string text;
    {
        std::ifstream in(path, std::ios::binary);
        std::stringstream all;
        all << in.rdbuf();
        text = all.str();
    }
    std::error_code gone;
    std::filesystem::remove(path, gone);
    return text;
}

struct Reply {
    Flow flow = Flow::proceed;
    bool threw = false;
    std::string err;   ///< its ERR line
    Ids tokens;
    std::string finish;
    long long made = -1, prompt = -1, reused = -1, read = -1;   ///< DONE's
};

struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    std::vector<FakeSession*> all;
    FakeSession* sess = nullptr;
    std::unique_ptr<SessionRuntime> rt;

    explicit Harness(int slots = 0, int prompt_cache = 6) {
        opts.max_context = kContext;
        opts.prompt_cache = prompt_cache;
        opts.eos_ids = {kEos};
        opts.turn_token = kTurn;
        opts.vision = true;
        opts.image_pad_id = kPad;
        opts.batch = slots;
        opts.conversation_cache_min_free_mib = 0;
        started.model = std::make_unique<FakeModel>();
        for (int i = 0; i < std::max(slots, 1); ++i) {
            auto s = std::make_unique<FakeSession>();
            all.push_back(s.get());
            started.sessions.push_back(std::move(s));
        }
        sess = all[0];
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->policy.emplace(1, 0.03, false, false);
        rt->bs.resize((size_t) slots);
        rt->slot_sampling.resize((size_t) slots);
        rt->conversations = basalt::core::ConversationCache(1 << 20, 4);
        rt->admit_slot = rt->solo_slot = -1;   // a plain GEN, as the command loop leaves them
    }

    Reply line(const std::string& text) {
        Reply r;
        rt->line = text;
        const std::string out = written([&] {
            SessionRequest req(*rt);
            try {
                r.flow = req.execute();
            } catch (const std::runtime_error&) {
                r.threw = true;
            }
        });
        std::istringstream in(out);
        for (std::string l; std::getline(in, l);) {
            if (l.rfind("ERR ", 0) == 0) r.err = l;
            if (l.rfind("T ", 0) == 0) r.tokens.push_back(std::atoi(l.c_str() + 2));
            if (l.rfind("DONE ", 0) == 0) {
                std::istringstream f(l.substr(5));
                std::vector<std::string> w;
                for (std::string x; f >> x;) w.push_back(x);
                CHECK(w.size() == 17);
                if (w.size() < 14) continue;
                r.made = std::atoll(w[0].c_str());
                r.prompt = std::atoll(w[1].c_str());
                r.finish = w[4];
                r.reused = std::atoll(w[7].c_str());
                r.read = std::atoll(w[13].c_str());
            }
        }
        return r;
    }

    static std::string list(const Ids& ids) {
        std::string s;
        for (const int32_t t : ids) s += (s.empty() ? "" : ",") + std::to_string(t);
        return s;
    }
    Reply ask(int max_new, const Ids& ids, const std::string& keys = "") {
        return line("GEN " + std::to_string(max_new) + " " + keys + list(ids));
    }
    /// `side` beside `conv`.
    Reply beside(int max_new, const Ids& conv, const Ids& side, const std::string& keys = "") {
        Ids ids = conv;
        ids.insert(ids.end(), side.begin(), side.end());
        return ask(max_new, ids, keys + "fresh=" + std::to_string(conv.size()) + " ");
    }

    /// The live conversation as slot 0 keeps one whose batch windows are over.
    void to_slot() {
        auto& s = rt->bs[0];
        s.ids = std::exchange(rt->live, {});
        s.checks = std::exchange(rt->checks, {});
        s.cvec = rt->cvec_cached;
        s.cached = true;
        rt->live_ok = false;
    }

    /// The session and its bookkeeping stand at the end of `conv`, with a checkpoint there and none behind it.
    bool stands_at(const Ids& conv) const {
        const FakeSession& s = *sess;
        const int64_t n = (int64_t) conv.size();
        const bool cells = std::equal(conv.begin(), conv.end(), s.cells.begin());
        int here = 0, behind = 0;
        for (const ConvCheckpoint& c : rt->checks) {
            here += c.ids == conv && c.anchor;
            behind += (int64_t) c.ids.size() > n;
        }
        return s.from == 0 && s.known && s.st.pos == n && cells && rt->live_ok && rt->live == conv && here == 1 && behind == 0;
    }
};

/// A turn of `n` tokens.
Ids turn(int n, int seed) {
    Ids t{kTurn};
    uint32_t r = (uint32_t) seed * 2654435761u + 1u;
    while ((int) t.size() < n) {
        r = r * 1664525u + 1013904223u;
        t.push_back(20 + (int32_t) ((r >> 8) % 40u));
    }
    return t;
}
Ids operator+(Ids a, const Ids& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

const Ids kFirst = turn(40, 1), kUser = turn(12, 2), kSide = turn(30, 3);

/// The conversation after its first turn: the ids up to its next user turn.
Ids first_turn(Harness& h) {
    const Reply r = h.ask(5, kFirst);
    CHECK(r.flow == Flow::next && r.tokens.size() == 5);
    return kFirst + r.tokens;
}
/// Its next turn is answered as in a conversation that nothing was read beside.
void next_turn(Harness& h, const Ids& conv, long long reused) {
    static const Reply want = [] {
        Harness plain;
        return plain.ask(6, first_turn(plain) + kUser);
    }();
    CHECK(want.tokens.size() == 6);
    const Reply r = h.ask(6, conv + kUser);
    CHECK(r.tokens == want.tokens);
    CHECK(r.reused == reused && r.read == r.prompt - reused);
    if (r.reused != reused) std::fprintf(stderr, "error: %lld tokens reused, not %lld\n", r.reused, reused);
}
const Reply& alone() {
    static const Reply r = [] {
        Harness h;
        return h.ask(7, kSide);
    }();
    return r;
}

void answers() {
    g_case = "a side reading";
    Harness h;
    const Ids conv = first_turn(h);
    const Reply r = h.beside(7, conv, kSide);
    CHECK(r.flow == Flow::next && r.err.empty() && r.finish == "length");
    CHECK(alone().tokens.size() == 7 && r.tokens == alone().tokens);
    CHECK(r.prompt == (long long) (conv + kSide).size() && r.reused == (long long) conv.size() - 1 && r.read == r.prompt - r.reused);
    CHECK((h.sess->switched == std::vector<int64_t>{(int64_t) conv.size(), -1}));
    CHECK(h.stands_at(conv));

    g_case = "a second one at the same place";
    CHECK(h.beside(7, conv, kSide).tokens == alone().tokens);
    CHECK(h.stands_at(conv));

    g_case = "one of a single token";
    Harness one;
    const Ids lone{kSide[0]};
    const Reply want = one.ask(3, lone);
    CHECK(want.tokens.size() == 3 && h.beside(3, conv, lone).tokens == want.tokens);
    CHECK(h.stands_at(conv));
    CHECK(h.sess->parks == 0 && h.rt->conversations->size() == 0);
    next_turn(h, conv, (long long) conv.size());

    g_case = "one before anything was read";
    Harness cold;
    const Reply c = cold.beside(7, conv, kSide);
    CHECK(c.tokens == alone().tokens && c.reused == 0);
    CHECK(cold.stands_at(conv));
    next_turn(cold, conv, (long long) conv.size());

    g_case = "penalties count its own tokens";
    const std::string keys = "temperature=0.5 seed=7 penalty_last_n=64 penalty_repeat=1.2 ";
    Harness a, b;
    (void) a.ask(7, kSide, keys);
    const Ids bc = first_turn(b);
    (void) b.beside(7, bc, kSide, keys);
    CHECK(!a.sess->history.empty() && a.sess->history == b.sess->history);
}

void ends() {
    struct End {
        const char* what;
        std::function<void(Harness&, int64_t n)> set;   // `n`: the place it is read at
        Flow flow;
        const char* finish;    // DONE's (null: an ERR line)
        bool throws = false;
    };
    // the call that begins at `at`, a read or a window
    const auto at = [](Harness& h, int64_t where, bool read, std::function<Result()> act) {
        h.sess->before = [where, read, act](int64_t pos, bool r) { return pos == where && r == read ? act() : Result{}; };
    };
    const int64_t w = (int64_t) kSide.size() + 1;   // the third window
    const auto stop = [](Harness& h) { return [&h] { h.rt->stop_req = true; return Result{}; }; };
    const auto says = [](Status s) { return [s] { return Result{s, "as told"}; }; };
    const auto throws = []() -> Result { throw std::runtime_error("as told"); };
    const std::vector<End> all = {
        {"the model ends the reply", [](Harness& h, int64_t) { h.sess->eos_after = 2; }, Flow::next, "stop"},
        {"a STOP while it reads", [&](Harness& h, int64_t n) { at(h, n, true, stop(h)); }, Flow::next, "cancel"},
        {"a STOP while it answers", [&](Harness& h, int64_t n) { at(h, n + w, false, stop(h)); }, Flow::next, "cancel"},
        {"a refused read", [&](Harness& h, int64_t n) { at(h, n, true, says(Status::Refused)); }, Flow::next, nullptr},
        {"a failed read", [&](Harness& h, int64_t n) { at(h, n, true, says(Status::Error)); }, Flow::error, nullptr},
        {"a refused window", [&](Harness& h, int64_t n) { at(h, n + w, false, says(Status::Refused)); }, Flow::next, nullptr},
        {"a failed window", [&](Harness& h, int64_t n) { at(h, n + w, false, says(Status::Error)); }, Flow::error, nullptr},
        {"a read that throws", [&](Harness& h, int64_t n) { at(h, n, true, throws); }, Flow::proceed, nullptr, true},
        {"a window that throws", [&](Harness& h, int64_t n) { at(h, n + w, false, throws); }, Flow::proceed, nullptr, true},
        {"a session that does not switch", [](Harness& h, int64_t) { h.sess->switches = false; }, Flow::next, nullptr},
    };
    for (const End& e : all) {
        g_case = e.what;
        Harness h;
        const Ids conv = first_turn(h);
        e.set(h, (int64_t) conv.size());
        const Reply r = h.beside(9, conv, kSide);
        CHECK(r.threw == e.throws);
        if (!e.throws) CHECK(r.flow == e.flow && r.err.empty() == (e.finish != nullptr) && r.finish == (e.finish ? e.finish : ""));
        CHECK(h.stands_at(conv));
        CHECK(h.sess->parks == 0);
        h.sess->before = {};
        h.sess->switches = true;
        next_turn(h, conv, (long long) conv.size());
        CHECK(h.beside(7, conv, kSide).tokens == alone().tokens);
        CHECK(h.stands_at(conv));
    }

    g_case = "a STOP before N";
    {
        Harness h;
        const Ids conv = first_turn(h) + turn(9, 8);
        at(h, 44, true, stop(h));
        const Reply r = h.beside(7, conv, kSide);
        CHECK(r.finish == "cancel" && r.tokens.empty() && h.sess->switched.empty());
        h.sess->before = {};
        CHECK(h.beside(7, conv, kSide).tokens == alone().tokens);
        CHECK(h.stands_at(conv));
    }
    g_case = "no checkpoint at N";
    {
        Harness h;
        const Ids conv = first_turn(h);
        h.sess->saves = false;
        const Reply r = h.beside(7, conv, kSide);
        CHECK(r.flow == Flow::next && r.err.rfind("ERR fresh: ", 0) == 0 && r.tokens.empty() && h.sess->switched.empty());
        CHECK(h.rt->live_ok && h.rt->live == conv);
        h.sess->saves = true;
        next_turn(h, conv, (long long) conv.size());
    }
    g_case = "a checkpoint that does not mount";
    {
        Harness h;
        const Ids conv = first_turn(h);
        h.sess->mounts = false;
        CHECK(h.beside(7, conv, kSide).tokens == alone().tokens);
        CHECK(!h.rt->live_ok && h.rt->live.empty() && h.rt->checks.empty() && h.sess->from == 0);
        h.sess->mounts = true;
        next_turn(h, conv, 0);
    }
}

/// Every place that holds the start of the ids counts for the conversation alone, though the ids behind N lie there too.
void sources() {
    for (const int slots : {0, 1}) {
        g_case = slots ? "held by the one slot" : "held live";
        Harness h(slots);
        const Ids conv = first_turn(h);
        (void) h.ask(4, conv + kSide);   // the same ids as one conversation
        CHECK(h.rt->live.size() > conv.size());
        if (slots) h.to_slot();
        const int parks = h.sess->parks;
        const Reply r = h.beside(7, conv, kSide);
        CHECK(r.tokens == alone().tokens && r.reused > 0 && r.reused <= (long long) conv.size());
        CHECK(h.stands_at(conv));
        CHECK(h.sess->parks == parks + 1);   // what went on past N is another branch: it moves out as for any request
        next_turn(h, conv, (long long) conv.size());

        g_case = slots ? "parked, the one slot" : "parked";
        CHECK(h.ask(4, conv + kSide).reused == (long long) (conv + kSide).size() - 1);   // the branch that moved out
        if (slots) h.to_slot();
        const Ids other = turn(50, 9);
        const Reply o = h.ask(4, other);
        const int before = h.sess->parks;
        CHECK(before > 0 && h.rt->conversations->size() > 0);
        const Reply p = h.beside(7, conv, kSide);
        CHECK(p.tokens == alone().tokens && p.reused > 0 && p.reused <= (long long) conv.size());
        CHECK(h.stands_at(conv));
        CHECK(h.sess->parks == before + 1);   // another conversation was live: it moves out as for any request
        CHECK(h.ask(4, other + o.tokens + kUser).reused >= (long long) other.size());
        next_turn(h, conv, (long long) (conv + kUser).size() - 1);   // (the same turn, parked above with its checkpoint)
    }
}

void refusals() {
    const auto refused = [](Harness& h, const std::string& line) {
        const int calls = h.sess->reads + h.sess->windows;
        const Ids live = h.rt->live;
        const Reply r = h.line(line);
        CHECK(r.flow == Flow::next && r.err.rfind("ERR fresh: ", 0) == 0 && r.tokens.empty() && r.finish.empty());
        CHECK(h.sess->reads + h.sess->windows == calls && h.sess->switched.empty());
        CHECK(h.rt->live == live);
    };
    Harness h;
    const Ids conv = first_turn(h), ids = conv + kSide;
    const std::string n = std::to_string(conv.size()), all = Harness::list(ids);
    for (const char* const keys : {"fresh=0", "fresh=-3", "fresh=x", "fresh=", "fresh=4x", "fresh=99999999999999999999"}) {
        g_case = keys;
        refused(h, "GEN 4 " + g_case + " " + all);
    }
    for (const size_t past : {ids.size(), ids.size() + 1}) {
        g_case = "N past the ids";
        refused(h, "GEN 4 fresh=" + std::to_string(past) + " " + all);
    }
    for (const char* const keys : {"reply=50", "gprompt=50", "ppl=0", "score=4"}) {
        g_case = keys;
        refused(h, "GEN 4 " + g_case + " fresh=" + n + " " + all);
    }
    g_case = "after refusals";
    next_turn(h, conv, (long long) conv.size() - 1);

    g_case = "a model that cannot";
    Harness cannot;
    cannot.sess->can = false;
    (void) first_turn(cannot);
    refused(cannot, "GEN 4 fresh=" + n + " " + all);
    CHECK(!cannot.rt->side_reads() && h.rt->side_reads());
    g_case = "no prompt cache";
    Harness no_cache(0, 0);
    refused(no_cache, "GEN 4 fresh=" + n + " " + all);
    CHECK(!no_cache.rt->side_reads());

    for (const bool solo : {false, true}) {
        g_case = solo ? "a solo request in a slot" : "a batch admission";
        Harness slots(2);
        (solo ? slots.rt->solo_slot : slots.rt->admit_slot) = 1;
        refused(slots, "GEN 1 fresh=" + n + " " + all);
        CHECK(slots.all[1]->reads + slots.all[1]->windows == 0);
    }

    g_case = "a picture behind N";
    const auto file = std::filesystem::temp_directory_path() /
                      ("basalt-side-reading-" + std::to_string((long long) basalt::platform::process_id()) + ".sve");
    {
        std::ofstream out(file, std::ios::binary);
        const int32_t hdr[5] = {kEmbeddingsMagic, 2, 0, 0, 4};
        const std::vector<float> rows(8, 1.0f);
        out.write((const char*) hdr, sizeof hdr);
        out.write((const char*) rows.data(), (std::streamsize) (rows.size() * sizeof(float)));
    }
    Harness pic;
    const Ids pc = first_turn(pic);
    refused(pic, "GENI 4 fresh=" + n + " " + basalt::protocol::path_field(file.string()) + " " + Harness::list(pc + Ids{kPad, kPad} + kSide));
    std::error_code gone;
    std::filesystem::remove(file, gone);
}

}  // namespace

int main() {
    answers();
    ends();
    sources();
    refusals();
    if (g_fail) {
        std::fprintf(stderr, "%d failures\n", g_fail);
        return 1;
    }
    std::printf("side_reading_test: ok\n");
    return 0;
}
