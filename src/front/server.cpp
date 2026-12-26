// src/front/server.cpp - the native front's server, phase 0/1 (include/basalt/front/server.hpp).
#include "basalt/front/server.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/front/machine.hpp"
#include "basalt/front/mistral5.hpp"
#include "basalt/front/qwen4.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cctype>
#include <functional>
#include <map>
#include <initializer_list>
#include <memory>
#include <optional>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <set>
#include <sstream>

namespace basalt::front {
namespace {

std::string random_id(const char* prefix) {
    static std::atomic<uint64_t> n{0};
    static const uint64_t seed = std::random_device{}();
    char b[64];
    std::snprintf(b, sizeof b, "%s%016llx", prefix, (unsigned long long) (seed ^ (++n * 0x9E3779B97F4A7C15ull)));
    return b;
}

// a GGUF float32 as the shortest decimal that is the same float32 (serve/engine/modelfile.py _short: 0.949999988079071 -> 0.95)
double short_float(double v) {
    const float f = (float) v;
    for (int digits = 1; digits < 10; ++digits) {
        char b[48];
        std::snprintf(b, sizeof b, "%.*g", digits, v);
        const double s = std::strtod(b, nullptr);
        if ((float) s == f) return s;
    }
    return v;
}

double now_f() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// a stream's keep-alive: the heartbeats come every second, a comment goes out after 10 s without a write
struct KeepAlive {
    std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    void wrote() { last = std::chrono::steady_clock::now(); }
    bool due(double s = 10.0) const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - last).count() >= s; }
};

// a request that waits for the engine: false once its client is gone. A stream that waits long is opened and gets a
// comment now and then, so that its client does not give it up (serve/handler.py _take_turn)
bool still_waiting(http::Response& res, bool stream, const http::Headers& head, KeepAlive& ka) {
    if (res.client_gone()) return false;
    if (!stream || !ka.due()) return true;
    ka.wrote();
    return (res.streaming() || res.sse_begin(head)) && res.sse_comment("keep-alive");
}

// the engine ended a request itself (DONE error or room): an error, as serve/service.py raises it
const char* engine_end_error(const std::string& finish) {
    if (finish == "room")
        return "the KV pool had no room for this conversation to grow while every running request waited for room; the conversation is kept, so asking again continues it";
    if (finish == "error") return "the grammar allowed no token to continue the reply; the engine log has the state";
    return nullptr;
}

// tokens of the newest text a model that sees its whole past reads well: recall looks behind them
constexpr int64_t kSeenWell = 32768;

// the bytes of the messages' texts
size_t text_bytes(const Json& messages) {
    size_t n = 0;
    for (const Json& m : messages.items())
        if (const Json* c = m.get("content"); c && c->is_string()) n += c->str().size();
        else if (c && c->is_array())
            for (const Json& p : c->items()) n += p.get_string("text").size();
    return n;
}

// runs `f` when the scope ends
template <class F>
struct ScopeExit {
    F f;
    ~ScopeExit() { f(); }
};

int64_t now_s() {
    return (int64_t) std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// a number key as Python's repr writes it
std::string num_key(const Json& v) { return v.is_int() ? std::to_string(v.as_int()) : py_float(v.as_number()); }

// stop strings: a held tail that could still begin one, a match cuts the text
struct StopMatcher {
    std::vector<std::string> stops;
    std::string held;
    std::string matched;   // the stop string that matched
    // text to emit now; `hit` when a stop string matched (the text before it is emitted, the rest dropped)
    std::string feed(const std::string& text, bool& hit) {
        hit = false;
        if (stops.empty()) return text;
        held += text;
        size_t best = std::string::npos;
        for (const auto& s : stops) {
            const size_t at = held.find(s);
            if (at != std::string::npos && at < best) {
                best = at;
                matched = s;
            }
        }
        if (best != std::string::npos) {
            hit = true;
            std::string out = held.substr(0, best);
            held.clear();
            return out;
        }
        size_t keep = 0;   // the longest tail that is a stop string's head
        for (const auto& s : stops)
            for (size_t k = std::min(s.size() - 1, held.size()); k > keep; --k)
                if (held.compare(held.size() - k, k, s, 0, k) == 0) {
                    keep = k;
                    break;
                }
        std::string out = held.substr(0, held.size() - keep);
        held.erase(0, held.size() - keep);
        return out;
    }
    std::string flush() {
        std::string out = std::move(held);
        held.clear();
        return out;
    }
};

// the request's sampling as the engine reads it (serve/engine/process.py sampling_keys): a temperature of 0 is
// greedy and not sent, penalties that change nothing are not sent
void sampling_keys(const Json& body, std::vector<std::pair<std::string, std::string>>& keys) {
    const auto num = [&](const char* k) -> const Json* {
        const Json* v = body.get(k);
        return v && v->is_number() ? v : nullptr;
    };
    if (const Json* t = num("temperature"); t && !(t->as_number() <= 0))   // (a NaN too: the engine refuses it)
        keys.emplace_back("temperature", py_float(t->as_number()));
    if (const Json* v = num("top_p")) keys.emplace_back("top_p", py_float(v->as_number()));
    if (const Json* v = num("top_k"); v && v->as_number() == (double) v->as_int()) keys.emplace_back("top_k", std::to_string(v->as_int()));
    if (const Json* v = num("min_p")) keys.emplace_back("min_p", py_float(v->as_number()));
    const Json* rp = num("repetition_penalty");
    const Json* pf = num("frequency_penalty");
    const Json* pp = num("presence_penalty");
    const bool rp_on = rp && rp->as_number() != 1.0, pf_on = pf && pf->as_number() != 0.0, pp_on = pp && pp->as_number() != 0.0;
    if (rp_on) keys.emplace_back("penalty_repeat", py_float(rp->as_number()));
    if (pf_on) keys.emplace_back("penalty_freq", py_float(pf->as_number()));
    if (pp_on) keys.emplace_back("penalty_present", py_float(pp->as_number()));
    if (rp_on || pf_on || pp_on) {
        const Json* n = num("penalty_last_n");
        keys.emplace_back("penalty_last_n", n ? std::to_string(n->as_int()) : "64");
    }
    if (const Json* v = num("seed"); v && v->is_int()) keys.emplace_back("seed", v->dump());
    else if (v && v->as_number() == (double) v->as_int()) keys.emplace_back("seed", std::to_string(v->as_int()));
}

// ---- logprobs (serve/api/logprobs.py): OpenAI's entries, computed by the engine (its P line ahead of a pick)

// an entry: the token's text and bytes, its logprob, the likeliest alternatives (logprobs.py entry)
Json lp_entry(const Vocab& v, int32_t id, double lp, const std::vector<std::pair<int32_t, double>>& top) {
    const auto one = [&](int32_t t, double l) {
        const std::string raw = v.bytes(t);
        Json o = Json::object();
        o["token"] = utf8_clean(raw, nullptr);
        o["logprob"] = l;
        Json b = Json::array();
        for (const unsigned char c : raw) b.push_back((int64_t) c);
        o["bytes"] = b;
        return o;
    };
    Json e = one(id, lp);
    Json alts = Json::array();
    for (const auto& [i, l] : top) alts.push_back(one(i, l));
    e["top_logprobs"] = alts;
    return e;
}

}  // namespace

// which text each pick's entry belongs to (logprobs.py Channels, for the parsers whose states are reasoning, content
// and call): the thinking, the answer or tool call i. An entry waits until an event shows text; the thinking's close
// and the blank after the thinking are in neither text
struct LpChannels {
    enum Channel { Reasoning, Content, Tool };
    struct Item {
        Channel channel;
        Json entry;
        int index;
    };
    bool thinking = false, answered = false;
    std::vector<Json> pending;
    int calls = 0;
    Channel last = Content;
    int last_index = -1;
    bool have_last = false;

    static bool shows(const Event& e) { return !e.text.empty() || e.kind == Event::Kind::ToolStart || e.kind == Event::Kind::ToolCall; }
    std::vector<Item> token(const Json* entry, bool reasoning0, bool reasoning1, const std::vector<Event>& evs) {
        const Event* first = nullptr;
        for (const Event& e : evs)
            if (shows(e)) {
                first = &e;
                break;
            }
        if (reasoning0 && !reasoning1) {
            entry = nullptr;   // the thinking's close
            if (!std::any_of(evs.begin(), evs.end(), [](const Event& e) { return e.kind == Event::Kind::Reasoning && !e.text.empty(); }))
                pending.clear();   // (held pieces of the tag)
        }
        if (entry) pending.push_back(*entry);
        if (!first) return {};
        std::vector<Item> out = flush(first->kind);
        for (const Event& e : evs) calls += e.kind == Event::Kind::ToolCall;
        return out;
    }
    std::vector<Item> finish(const std::vector<Event>& evs) {
        for (const Event& e : evs)
            if (shows(e)) return flush(e.kind);
        if (!pending.empty() && have_last && last == Tool) return flush(Event::Kind::ToolCall, last_index);   // a call's closing markup
        return pending.empty() ? std::vector<Item>{} : flush(Event::Kind::Content);
    }
    std::vector<Item> flush(Event::Kind kind, int index = -1) {
        const Channel ch = kind == Event::Kind::Reasoning ? Reasoning : kind == Event::Kind::Content ? Content : Tool;
        if (ch == Tool && index < 0) index = calls;
        std::vector<Json> out;
        out.swap(pending);
        if (ch == Content && thinking && !answered) {   // the blank between the thinking and the answer
            size_t k = 0;
            while (k < out.size() && out[k].get_string("token").find_first_not_of(" \t\n\r\f\v") == std::string::npos) ++k;
            out.erase(out.begin(), out.begin() + (long) k);
        }
        answered = answered || ch == Content;
        last = ch;
        last_index = ch == Tool ? index : -1;
        have_last = true;
        std::vector<Item> items;
        for (Json& e : out) items.push_back({ch, std::move(e), ch == Tool ? index : -1});
        return items;
    }
};

// the logprobs object: the answer's entries (OpenAI's content), then the thinking's and each call's when there are any
namespace {

Json lp_part(const std::vector<Json>& content, const std::vector<Json>& reasoning, const std::map<int, std::vector<Json>>& tools) {
    Json part = Json::object();
    Json c = Json::array();
    for (const Json& e : content) c.push_back(e);
    part["content"] = c;
    if (!reasoning.empty()) {
        Json r = Json::array();
        for (const Json& e : reasoning) r.push_back(e);
        part["reasoning_content"] = r;
    }
    if (!tools.empty()) {
        Json t = Json::array();
        for (const auto& [i, es] : tools) {
            Json one = Json::object();
            one["index"] = i;
            Json arr = Json::array();
            for (const Json& e : es) arr.push_back(e);
            one["content"] = arr;
            t.push_back(one);
        }
        part["tool_calls"] = t;
    }
    return part;
}

std::vector<std::string> stop_list(const Json& body) {
    std::vector<std::string> out;
    const Json* s = body.get("stop");
    if (!s) s = body.get("stop_sequences");
    if (s && s->is_string() && !s->str().empty()) out.push_back(s->str());
    else if (s && s->is_array())
        for (const Json& x : s->items())
            if (x.is_string() && !x.str().empty()) out.push_back(x.str());
    return out;
}

// llama.cpp's timings from the DONE figures (serve/service.py request_timings)
Json timings_of(const GenDone& d, int64_t prompt_tokens, int64_t generated) {
    Json t = Json::object();
    const int64_t cache_n = d.reused, prompt_n = std::max<int64_t>(0, prompt_tokens - cache_n);
    const int64_t decoded = d.generated > 0 ? d.generated : generated;
    const auto r1 = [](double x) { return std::round(x * 10) / 10; };
    const auto r3 = [](double x) { return std::round(x * 1000) / 1000; };
    t["cache_n"] = cache_n;
    t["prompt_n"] = prompt_n;
    t["prompt_ms"] = r1(d.prompt_ms);
    t["prompt_per_token_ms"] = prompt_n ? Json(r3(d.prompt_ms / prompt_n)) : Json();
    t["prompt_per_second"] = prompt_n && d.prompt_ms > 0 ? Json(r1(prompt_n / (d.prompt_ms / 1000))) : Json();
    t["predicted_n"] = generated;
    t["predicted_ms"] = r1(d.decode_ms);
    t["predicted_per_token_ms"] = decoded ? Json(r3(d.decode_ms / decoded)) : Json();
    t["predicted_per_second"] = decoded && d.decode_ms > 0 ? Json(r1(decoded / (d.decode_ms / 1000))) : Json();
    if (d.fields.size() > 7) {
        t["draft_n"] = d.drafts_offered;
        t["draft_n_accepted"] = d.drafts_accepted;
    }
    return t;
}

// a client's reasoning effort as template kwargs (serve/frontend.py effort_kwargs); false on an unknown value
bool effort_kwargs(const Json& value, Json& kw, std::string& err) {
    if (value.is_null() || (value.is_string() && value.str().empty())) return true;
    if (value.is_bool() && !value.as_bool()) {
        kw["enable_thinking"] = false;
        return true;
    }
    std::string key = value.is_string() ? value.str() : value.is_bool() ? "true" : value.dump();
    while (!key.empty() && (key.back() == ' ' || key.back() == '\t' || key.back() == '\n')) key.pop_back();
    while (!key.empty() && (key.front() == ' ' || key.front() == '\t' || key.front() == '\n')) key.erase(0, 1);
    for (char& c : key) c = (char) std::tolower((unsigned char) c);
    if (!key.empty() && key.size() <= 3 && std::all_of(key.begin(), key.end(), ::isdigit) && std::stoi(key) >= 1 && std::stoi(key) <= 100) {
        kw["reasoning_effort"] = (int64_t) std::stoi(key);
        return true;
    }
    static const std::pair<const char*, const char*> levels[] = {{"none", ""}, {"off", ""}, {"minimal", "minimal"}, {"disabled", ""},
        {"false", ""}, {"no_think", ""}, {"low", "low"}, {"medium", "medium"}, {"high", "high"}, {"xhigh", "max"}, {"max", "max"},
        {"maximum", "max"}};
    for (const auto& [k, lv] : levels)
        if (key == k) {
            if (*lv) kw["reasoning_effort"] = lv;
            else kw["enable_thinking"] = false;
            return true;
        }
    err = "unknown reasoning effort " + (value.is_string() ? "'" + value.str() + "'" : value.dump()) + ": use none, low, medium, high or max";
    return false;
}

// the request's sampling with the config's defaults in the fields it leaves out; a greedy request takes no default
// penalty (serve/service.py with_defaults)
Json with_defaults(const Json& body, const Json& defaults) {
    if (defaults.empty()) return body;
    Json out = body;
    const Json* t = body.get("temperature");
    const bool greedy = t && t->is_number() && t->as_number() == 0;
    for (const auto& [k, v] : defaults.members()) {
        if (greedy && (k == "repetition_penalty" || k == "frequency_penalty" || k == "presence_penalty" || k == "penalty_last_n")) continue;
        const Json* have = body.get(k);
        if (!have || have->is_null()) out[k] = v;
    }
    return out;
}

// a client's tool_choice in any API's shape -> (auto | none | required | named, name) (serve/frontend.py tool_choice_of)
bool tool_choice_of(const Json* tc, std::string& kind, std::string& name, std::string& err) {
    kind = "auto";
    name.clear();
    if (!tc || tc->is_null()) return true;
    if (tc->is_string() && (tc->str() == "auto" || tc->str() == "none" || tc->str() == "required")) {
        kind = tc->str();
        return true;
    }
    if (tc->is_object()) {
        const std::string type = tc->get_string("type");
        if (type == "auto" || type == "none") {
            kind = type;
            return true;
        }
        if (type == "any" || type == "required") {
            kind = "required";
            return true;
        }
        if (type == "function" || type == "tool" || type == "custom") {
            const Json* fn = tc->get("function");
            name = fn && fn->is_object() ? fn->get_string("name") : "";
            if (name.empty()) name = tc->get_string("name");
            if (name.empty()) {
                err = "tool_choice: a named choice needs the tool's name";
                return false;
            }
            const std::string space = tc->get_string("namespace");
            if (!space.empty()) name = space + "." + name;
            kind = "named";
            return true;
        }
    }
    err = "tool_choice: unsupported value; use auto, none, required or a named tool";
    return false;
}

// a JSON response format (serve/api/structured.py check_format): true for json_object or json_schema
bool check_format(const Json* rf, bool& json, std::string& err) {
    json = false;
    if (!rf || rf->is_null()) return true;
    if (!rf->is_object()) {
        err = "response_format must be an object";
        return false;
    }
    const std::string kind = rf->get_string("type");
    if (kind == "text") return true;
    if (kind == "json_object") {
        json = true;
        return true;
    }
    if (kind != "json_schema") {
        err = "response_format.type must be text, json_object or json_schema";
        return false;
    }
    const Json* spec = rf->get("json_schema");
    if (!spec || !spec->is_object() || !spec->get("schema") || !spec->get("schema")->is_object()) {
        err = "response_format.json_schema needs a schema object";
        return false;
    }
    if (spec->get_string("name").empty()) {
        err = "response_format.json_schema needs a name";
        return false;
    }
    if (spec->get("schema")->get_string("type") != "object") {
        err = "response_format schema must have type object at its root";
        return false;
    }
    json = true;
    return true;
}

// an Anthropic request's output_config.format, or the older output_format, as a response_format (serve/api/structured.py
// anthropic_format); null for plain text
bool anthropic_format(const Json& body, Json& rf, std::string& err) {
    rf = Json();
    const Json* oc = body.get("output_config");
    const Json* fmt = oc && oc->is_object() ? oc->get("format") : nullptr;
    std::string where = "output_config.format";
    if ((!fmt || fmt->is_null()) && body.get("output_format") && !body.get("output_format")->is_null()) {
        fmt = body.get("output_format");
        where = "output_format";
    }
    if (!fmt || fmt->is_null()) return true;
    if (!fmt->is_object() || fmt->get_string("type") != "json_schema") {
        err = where + ".type must be json_schema";
        return false;
    }
    rf = Json::object();
    rf["type"] = "json_schema";
    rf["json_schema"] = Json::object();
    rf["json_schema"]["name"] = "output";
    rf["json_schema"]["schema"] = fmt->get("schema") ? *fmt->get("schema") : Json();
    bool json_format = false;
    if (check_format(&rf, json_format, err)) return true;
    for (const std::string from : {"response_format.json_schema", "response_format"})
        for (size_t at; (at = err.find(from)) != std::string::npos;) err.replace(at, from.size(), where);
    return false;
}

bool strict_of(const Json* v) {
    if (!v) return false;
    if (v->is_object()) return (v->get("strict") && v->get("strict")->is_bool() && v->get("strict")->as_bool()) || strict_of(v->get("function")) || strict_of(v->get("tools"));
    if (v->is_array())
        for (const Json& x : v->items())
            if (strict_of(&x)) return true;
    return false;
}

// the engine's grammar key for a request (serve/api/grammar.py grammar_spec); null when none
Json grammar_spec(bool enabled, const Json& tools, const Json* tool_choice, const Json* raw_tools, const Json* rf) {
    Json answer;
    const std::string kind = rf && rf->is_object() ? rf->get_string("type") : "";
    if (kind == "json_schema") {
        const Json* spec = rf->get("json_schema");
        if (enabled || (spec && spec->get("strict") && spec->get("strict")->is_bool() && spec->get("strict")->as_bool())) {
            answer = Json::object();
            answer["kind"] = "json_schema";
            answer["schema"] = *spec->get("schema");
        }
    } else if (kind == "json_object" && enabled) {
        answer = Json::object();
        answer["kind"] = "json_object";
    }
    if (!tools.is_array() || tools.empty()) return answer;
    Json calls = Json::array();
    for (const Json& t : tools.items()) {
        if (t.get_string("type") == "function" && t.get("function") && t.get("function")->is_object()) calls.push_back(t);
        else {
            Json w = Json::object();
            w["type"] = "function";
            w["function"] = t;
            calls.push_back(w);
        }
    }
    std::string tc_kind, name, err;
    tool_choice_of(tool_choice, tc_kind, name, err);
    if (!answer.is_null() && tc_kind == "auto") {
        answer["tools"] = calls;
        return answer;
    }
    if (enabled || strict_of(raw_tools)) {
        Json out = Json::object();
        out["kind"] = "tools";
        out["tools"] = calls;
        Json tc = tool_choice && !tool_choice->is_null() ? *tool_choice : Json("auto");
        if (tc_kind == "named" && tool_choice->is_object() && !tool_choice->get_string("namespace").empty()) {
            tc = Json::object();
            tc["type"] = "function";
            tc["function"] = Json::object();
            tc["function"]["name"] = name;
        }
        out["tool_choice"] = tc;
        return out;
    }
    return Json();
}

// the engine protocol's grammar value: compact, ASCII, no space (the line is split at spaces)
std::string grammar_key(const Json& spec) {
    std::string text = spec.dump(true), out;
    for (const char c : text) {
        if (c == ' ') out += "\\u0020";
        else out += c;
    }
    return out;
}


// a forced call's opening (serve/frontend.py forced_call): required or a named tool, in the model's call format
bool forced_opening(const std::string& kind, const std::string& tc_name, const Json& tools, bool mistral5, bool qwen4, bool llama,
                    std::string& force, std::string& err) {
    if (kind != "required" && kind != "named") return true;
    std::vector<std::string> names;
    if (tools.is_array())
        for (const Json& t : tools.items()) names.push_back(t.get_string("name"));
    std::string name = tc_name;
    if (kind == "required") {
        if (names.empty()) {
            err = "tool_choice: required needs at least one tool in the request";
            return false;
        }
        if (names.size() == 1) name = names[0];
    } else if (std::find(names.begin(), names.end(), name) == names.end()) {
        err = "tool_choice: the request has no tool named '" + name + "'";
        return false;
    }
    if (mistral5) force = mistral5_call_opening(name);
    else if (qwen4) force = "<tool_call>" + (name.empty() ? std::string("\n<function=") : "\n<function=" + name + ">\n");
    else if (llama) force = name.empty() ? "{\"name\": \"" : "{\"name\": \"" + name + "\", \"parameters\": ";
    else force = "<tool_call>\n{\"name\": \"" + (name.empty() ? std::string() : name + "\", \"arguments\": ");
    return true;
}

// logit_bias (serve/api/logit_bias.py): {token id: bias -100..100}, checked against the engine's vocabulary (its INFO
// logit_bias), sent as logit_bias=id:bias sorted by id
bool logit_bias_key(const Json& body, const Json& info, std::vector<std::pair<std::string, std::string>>& keys, std::string& err) {
    const Json* lb = body.get("logit_bias");
    if (!lb || lb->is_null()) return true;
    if (!lb->is_object()) {
        err = "logit_bias: expected an object mapping token ids to biases";
        return false;
    }
    const bool started = info.get("context") != nullptr;
    const int64_t vocab = info.get("logit_bias") ? std::atoll(info.get_string("logit_bias").c_str()) : 0;
    const bool known = vocab > 1;
    std::map<int64_t, double> bias;
    for (const auto& [key, v] : lb->members()) {
        if (key.empty() || key.find_first_not_of("0123456789") != std::string::npos) {
            err = "logit_bias: '" + key + "' is not a token id (a non-negative whole number)";
            return false;
        }
        const int64_t id = key.size() > 12 ? INT64_MAX : std::atoll(key.c_str());
        if (id > 2147483647 || (known && id >= vocab)) {
            err = "logit_bias: token id " + key + " is outside the model's vocabulary";
            return false;
        }
        if (bias.count(id)) {
            err = "logit_bias: token id " + std::to_string(id) + " appears twice";
            return false;
        }
        if (v.is_bool() || !v.is_number() || !std::isfinite(v.as_number()) || v.as_number() < -100 || v.as_number() > 100) {
            err = "logit_bias: the bias of token " + std::to_string(id) + " must be a number from -100 to 100";
            return false;
        }
        bias[id] = v.as_number();
    }
    if (known && (int64_t) std::count_if(bias.begin(), bias.end(), [](const auto& x) { return x.second == -100; }) >= vocab) {
        err = "logit_bias: it bans every token";
        return false;
    }
    if (!bias.empty() && started && !known) {
        err = "logit_bias: this engine build cannot apply token biases";
        return false;
    }
    // an engine with batch slots applies a bias only with its slot_bias (serve/api/logit_bias.py checked)
    if (!bias.empty() && std::atoll(info.get_string("batch_slots").c_str()) > 0 && !info.get("slot_bias")) {
        err = "logit_bias: not supported beside other slots on this model";
        return false;
    }
    if (bias.empty()) return true;
    std::string k;
    for (const auto& [id, b] : bias) {
        char num[64];
        std::snprintf(num, sizeof num, "%g", b);
        k += (k.empty() ? "" : ",") + std::to_string(id) + ":" + num;
    }
    keys.emplace_back("logit_bias", k);
    return true;
}

// tokens the rest of a request may not write (serve/service_think.py _ban_reasoning), added to its own biases; an engine
// that applies none (beside other slots) is not asked to
void ban_tokens(const std::vector<int32_t>& ids, const Json& info, std::vector<std::pair<std::string, std::string>>& keys) {
    if (std::atoll(info.get_string("logit_bias").c_str()) <= 0) return;
    if (std::atoll(info.get_string("batch_slots").c_str()) > 0 && !info.get("slot_bias")) return;
    std::map<int64_t, std::string> bias;
    if (const auto at = std::find_if(keys.begin(), keys.end(), [](const auto& k) { return k.first == "logit_bias"; }); at != keys.end()) {
        std::istringstream in(at->second);
        for (std::string one; std::getline(in, one, ',');) bias[std::atoll(one.c_str())] = one.substr(one.find(':') + 1);
        keys.erase(at);
    }
    for (const int32_t id : ids) bias[id] = "-100";
    std::string k;
    for (const auto& [id, b] : bias) k += (k.empty() ? "" : ",") + std::to_string(id) + ":" + b;
    if (!k.empty()) keys.emplace_back("logit_bias", k);
}

// logprobs and top_logprobs (serve/api/logprobs.py checked): the alternatives asked for, -1 for none
bool logprobs_of(const Json& body, int& top_lp, std::string& err) {
    top_lp = -1;
    const Json* on = body.get("logprobs");
    const Json* top = body.get("top_logprobs");
    if (on && !on->is_null() && !on->is_bool()) {
        err = "logprobs: expected true or false";
        return false;
    }
    const bool top_given = top && !top->is_null();
    if (top_given && (top->is_bool() || !top->is_int() || top->as_int() < 0 || top->as_int() > 20)) {
        err = "top_logprobs: an integer from 0 to 20";
        return false;
    }
    const bool lp_on = on && on->is_bool() && on->as_bool();
    if (top_given && !lp_on) {
        err = "top_logprobs: requires logprobs to be true";
        return false;
    }
    if (lp_on) top_lp = top_given ? (int) top->as_int() : 0;
    return true;
}

}  // namespace

namespace {

// ---- what every API's request goes through on its way to the template (serve/frontend.py)

// a list of objects (_object_list): a double-encoded JSON string is decoded; none is empty
bool object_list(const Json* value, const std::string& name, Json& out, std::string& err) {
    out = Json::array();
    if (!value || value->is_null()) return true;
    Json v = *value;
    if (v.is_string()) {
        std::string perr;
        if (!Json::parse(v.str(), v, perr)) {
            err = name + " must be a list of objects (a string was sent that is not JSON)";
            return false;
        }
    }
    if (!v.is_array()) {
        err = name + " must be a list of objects";
        return false;
    }
    for (const Json& m : v.items())
        if (!m.is_object()) {
            err = name + " must be a list of objects";
            return false;
        }
    out = v;
    return true;
}

bool is_image_part(const std::string& ty) { return ty == "image_url" || ty == "input_image" || ty == "image"; }

// what a request attaches and this front does not read, as the sentence that refuses it (dropping it would have the model
// answer about something it never saw); empty for the other types
std::string unread_part(const std::string& ty) {
    const auto one_of = [&](std::initializer_list<const char*> names) {
        return std::any_of(names.begin(), names.end(), [&](const char* n) { return ty == n; });
    };
    if (one_of({"document", "file", "input_file", "container_upload", "video", "video_url", "input_video"}))
        return "content parts of type '" + ty + "' are not read by this server (text and images are); `basalt serve --python` reads documents and videos";
    if (one_of({"audio", "input_audio"})) return "content parts of type '" + ty + "' are not supported (text and images are)";
    return {};
}

// the one form of message and tool result content (_parts_of, _text_of): a string without images, else the list of
// its text and image items; the images' parts go to `images` in order
bool parts_of(const Json* content, Json* images, Json& out, std::string& err) {
    if (!content || content->is_null()) {
        out = "";
        return true;
    }
    if (content->is_string()) {
        out = *content;
        return true;
    }
    if (!content->is_array() && !content->is_object()) {
        err = "content must be a string, list, or object";
        return false;
    }
    Json parts = Json::array();
    if (content->is_object()) parts.push_back(*content);
    else parts = *content;
    bool has_image = false;
    for (const Json& part : parts.items())
        if (part.is_object() && is_image_part(part.get_string("type"))) has_image = true;
    std::string text;
    Json items = Json::array();
    for (const Json& part : parts.items()) {
        if (!part.is_object()) continue;
        const Json* type = part.get("type");
        const bool untyped = !type || type->is_null();
        const std::string ty = type && type->is_string() ? type->str() : "";
        if (has_image && is_image_part(ty)) {
            if (!images) {
                err = "this route takes no images";
                return false;
            }
            images->push_back(part);
            Json it = Json::object();
            it["type"] = "image";
            items.push_back(it);
            continue;
        }
        if (err = unread_part(ty); !err.empty()) return false;
        if (!untyped && ty != "text" && ty != "input_text") continue;
        const Json* t = part.get("text");
        if (t && !t->is_null() && !t->is_string()) {
            err = "content text must be a string";
            return false;
        }
        const std::string piece = t && t->is_string() ? t->str() : "";
        text += piece;
        if (has_image && t) {
            Json it = Json::object();
            it["type"] = "text";
            it["text"] = piece;
            items.push_back(it);
        }
    }
    out = has_image ? items : Json(text);
    return true;
}

// a tool call as the templates take it (_checked_tool_call): a string name, arguments an object ({} for none, another
// value wrapped as {"arguments": value})
bool checked_tool_call(Json& call, const char* label, std::string& err) {
    Json& fn = call["function"];
    const Json* name = fn.get("name");
    if (!name || !name->is_string() || name->str().empty()) {
        err = std::string(label) + " must have a string name";
        return false;
    }
    Json args = fn.get("arguments") ? *fn.get("arguments") : Json();
    if (args.is_null()) args = Json::object();
    else if (!args.is_object()) {
        Json w = Json::object();
        w["arguments"] = args;
        args = w;
    }
    Json f = Json::object();
    f["name"] = *name;
    f["arguments"] = args;
    fn = f;
    return true;
}

// the orders of tool names seen, least recently used first (stable_tool_order)
std::mutex tool_orders_mu;
std::vector<std::vector<std::string>> tool_orders;

// `tools` in the order their names were first seen, so a client that lists the same tools in another order keeps the
// prompt prefix (serve/frontend.py stable_tool_order): the closest remembered order sharing at least half the names
// decides, tools it lacks follow as sent; a single tool or duplicate names stay as sent
Json stable_tool_order(const Json& tools, const std::function<std::string(const Json&)>& name_of) {
    if (tools.size() < 2) return tools;
    std::vector<std::string> names;
    for (const Json& t : tools.items()) names.push_back(name_of(t));
    std::set<std::string> have(names.begin(), names.end());
    if (have.size() != names.size()) return tools;
    std::vector<std::string> result;
    {
        std::lock_guard<std::mutex> lk(tool_orders_mu);
        const std::vector<std::string>* best = nullptr;
        size_t shared = 0;
        for (auto it = tool_orders.rbegin(); it != tool_orders.rend(); ++it) {   // most recent first: ties go to the newest
            size_t n = 0;
            for (const std::string& x : *it) n += have.count(x);
            if (n > shared) {
                best = &*it;
                shared = n;
            }
        }
        if (!best || shared * 2 < names.size()) {
            result = names;
        } else {
            const std::set<std::string> known(best->begin(), best->end());
            for (const std::string& x : *best)
                if (have.count(x)) result.push_back(x);
            for (const std::string& x : names)
                if (!known.count(x)) result.push_back(x);
        }
        tool_orders.erase(std::remove(tool_orders.begin(), tool_orders.end(), result), tool_orders.end());
        tool_orders.push_back(result);
        while (tool_orders.size() > 64) tool_orders.erase(tool_orders.begin());
    }
    if (result == names) return tools;
    Json out = Json::array();
    for (const std::string& x : result)
        for (const Json& t : tools.items())
            if (name_of(t) == x) {
                out.push_back(t);
                break;
            }
    return out;
}

const char* py_type_name(const Json& v) {
    return v.is_string() ? "str" : v.is_array() ? "list" : v.is_bool() ? "bool" : v.is_int() ? "int" : v.is_number() ? "float" : "NoneType";
}

// a schema's "properties" when they are there and no object (null: fine), which would fail on the model's first call
const Json* bad_properties(const Json* schema) {
    const Json* p = schema ? schema->get("properties") : nullptr;
    return p && !p->is_null() && !p->is_object() ? p : nullptr;
}

// a request's tools as named objects (_tool_list), OpenAI's shape (`openai`: {"type": "function", "function": {..}})
// or Anthropic's; the schema an object when it is there; in their stable order
bool tool_list(const Json* value, bool openai, Json& out, std::string& err) {
    out = Json::array();
    const bool none = !value || value->is_null() || (value->is_array() && value->empty()) || (value->is_string() && value->str().empty()) ||
                      (value->is_bool() && !value->as_bool()) || (value->is_object() && value->empty());
    if (none) return true;
    const std::string shape = openai ? "{\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": {...}}}" : "{\"name\": ..., \"input_schema\": {...}}";
    Json tools;
    std::string e2;
    if (!object_list(value, "tools", tools, e2)) {
        err = "tools must be a list of tool objects, each " + shape;
        return false;
    }
    const char* key = openai ? "parameters" : "input_schema";
    const auto fn_of = [openai](auto& t) -> auto& {
        return openai && t.get_string("type") == "function" && t.get("function") ? *t.get("function") : t;
    };
    for (size_t i = 0; i < tools.size(); ++i) {
        Json& fn = fn_of(tools.at(i));
        const std::string at = "tools[" + std::to_string(i) + "]", name = fn.get_string("name");
        if (name.empty()) {
            err = at + " has no name: each tool must be " + shape;
            return false;
        }
        // an MCP server's tools/list entry names its schema its own way: the template and the grammar read `key`
        if (const Json* mcp = fn.get("inputSchema"); mcp && !fn.contains(key)) {
            Json schema = *mcp;
            fn.erase("inputSchema");
            fn[key] = std::move(schema);
        }
        const Json* schema = fn.get(key);
        if (schema && !schema->is_null() && !schema->is_object()) {
            err = at + " (" + name + "): \"" + key + "\" must be an object (the JSON schema of its parameters), not " + py_type_name(*schema);
            return false;
        }
        if (const Json* p = bad_properties(schema)) {
            err = at + " (" + name + "): \"" + key + ".properties\" must be an object, not " + py_type_name(*p);
            return false;
        }
    }
    out = stable_tool_order(tools, [&](const Json& t) { return fn_of(t).get_string("name"); });
    return true;
}

// a complete, unambiguous run of tool results back in its assistant's call order (_order_chat_tool_results), then the
// call ids dropped
void order_tool_results(Json& messages) {
    std::vector<Json>& ms = messages.items();
    size_t i = 0;
    while (i < ms.size()) {
        if (ms[i].get_string("role") != "tool") {
            ++i;
            continue;
        }
        size_t j = i + 1;
        while (j < ms.size() && ms[j].get_string("role") == "tool") ++j;
        std::vector<std::string> calls, results;
        bool all_ids = true;
        if (i > 0 && ms[i - 1].get_string("role") == "assistant")
            if (const Json* tc = ms[i - 1].get("tool_calls"); tc && tc->is_array())
                for (const Json& c : tc->items()) {
                    const Json* id = c.get("_call_id");
                    all_ids = all_ids && id && id->is_string() && !id->str().empty();
                    calls.push_back(id && id->is_string() ? id->str() : "");
                }
        for (size_t k = i; k < j; ++k) {
            const Json* id = ms[k].get("_call_id");
            all_ids = all_ids && id && id->is_string() && !id->str().empty();
            results.push_back(id && id->is_string() ? id->str() : "");
        }
        if (calls.size() == results.size() && all_ids) {
            const std::set<std::string> cs(calls.begin(), calls.end()), rs(results.begin(), results.end());
            if (cs.size() == calls.size() && rs.size() == results.size() && cs == rs) {
                std::stable_sort(ms.begin() + (long) i, ms.begin() + (long) j, [&](const Json& a, const Json& b) {
                    return std::find(calls.begin(), calls.end(), a.get_string("_call_id")) <
                           std::find(calls.begin(), calls.end(), b.get_string("_call_id"));
                });
            }
        }
        i = j;
    }
    for (Json& m : ms) {
        m.erase("_call_id");
        if (Json* tc = m.get("tool_calls"); tc && tc->is_array())
            for (Json& c : tc->items()) c.erase("_call_id");
    }
}

// system messages after the first as user messages (_late_system_to_user): the templates take system only first. Marked
// _system until render_messages: recall asks nothing for them
void late_system_to_user(Json& messages) {
    for (size_t i = 1; i < messages.size(); ++i)
        if (Json& m = messages.items()[i]; m.get_string("role") == "system") {
            m["role"] = "user";
            m["_system"] = true;
        }
}

// Claude Code's per-request billing stamp pinned to f's (pin_billing_stamp): its cch= and the cc_version's 4th part
// change on every request or session, ahead of the cached prefix; only a header at the very start is touched
std::string pin_billing_stamp(const std::string& system) {
    static const std::string header = "x-anthropic-billing-header:";
    if (system.rfind(header, 0) != 0) return system;
    std::string s = system;
    const size_t cch = system.find("cch=", header.size());
    if (cch != std::string::npos && cch <= 160) {
        const size_t v = cch + 4, end = system.find(';', cch + 4);
        if (end != std::string::npos && end > v && end - v <= 16) std::fill(s.begin() + (long) v, s.begin() + (long) end, 'f');
    }
    const size_t cv = system.find("cc_version=");
    if (cv != std::string::npos && cv <= 160) {
        const size_t v = cv + 11, end = system.find(';', cv);
        if (end != std::string::npos && v < end && end - v <= 64) {
            const std::string ver = system.substr(v, end - v);
            size_t dots = 0, third = std::string::npos;
            for (size_t k = 0; k < ver.size(); ++k)
                if (ver[k] == '.' && ++dots == 3) {
                    third = k;
                    break;
                }
            if (third != std::string::npos) std::fill(s.begin() + (long) (v + third + 1), s.begin() + (long) end, 'f');
        }
    }
    return s;
}

// a value as Python's repr writes it in an error message (a string in single quotes)
std::string py_repr(const Json& v) { return v.is_string() ? "'" + v.str() + "'" : v.is_bool() ? (v.as_bool() ? "True" : "False") : v.is_null() ? "None" : v.dump_py(false); }

// max_tokens and its kin (serve/handler.py _checked_max_tokens): an integer >= -1, the first non-zero one; 0 for none
// (the rest of the context)
bool checked_max_tokens(const Json& body, std::initializer_list<const char*> keys, int64_t& picked, std::string& err) {
    picked = 0;
    for (const char* k : keys) {
        const Json* v = body.get(k);
        if (!v || v->is_null()) continue;
        if (v->is_bool() || !v->is_int()) {
            err = std::string(k) + ": expected an integer, not " + py_repr(*v);
            return false;
        }
        if (v->as_int() < -1) {
            err = std::string(k) + ": expected an integer >= -1, not " + py_repr(*v);
            return false;
        }
        if (!picked && v->as_int()) picked = v->as_int();
    }
    return true;
}

}  // namespace

bool openai_to_template(const Json& req, Json& messages, Json& tools, Json& kwargs, std::string& err, Json* images) {
    if (images) *images = Json::array();
    messages = Json::array();
    tools = Json();
    kwargs = Json::object();
    Json ms;
    if (!object_list(req.get("messages"), "messages", ms, err)) return false;
    for (const Json& m : ms.items()) {
        const Json* r = m.get("role");
        if (!r || !r->is_string() || r->str().empty()) {
            err = "each message must have a string role";
            return false;
        }
        std::string role = r->str();
        if (role == "developer") role = "system";
        Json out = Json::object();
        out["role"] = role;
        Json content;
        if (!parts_of(m.get("content"), images, content, err)) return false;
        out["content"] = content;
        if (role == "tool") out["_call_id"] = m.get("tool_call_id") ? *m.get("tool_call_id") : Json();
        if (const Json* rc = m.get("reasoning_content"); rc && !rc->is_null()) {
            if (!rc->is_string()) {
                err = "reasoning_content must be a string";
                return false;
            }
            if (!rc->str().empty()) out["reasoning_content"] = *rc;
        }
        if (const Json* tc = m.get("tool_calls"); tc && !tc->is_null() && !(tc->is_array() && tc->empty())) {
            Json calls_in;
            if (!object_list(tc, "tool_calls", calls_in, err)) return false;
            Json list = Json::array();
            for (const Json& c : calls_in.items()) {
                const Json* fn = c.get("function") ? c.get("function") : &c;
                if (!fn->is_object()) {
                    err = "tool_calls must be a list of objects (each with a \"function\" object)";
                    return false;
                }
                Json args = fn->get("arguments") ? *fn->get("arguments") : Json();
                if (args.is_string()) {   // the template needs a mapping; an unparsable one goes as written
                    Json parsed;
                    std::string perr;
                    if (args.str().find_first_not_of(" \t\r\n") == std::string::npos) args = Json::object();
                    else if (Json::parse(args.str(), parsed, perr)) args = parsed;
                }
                Json call = Json::object();
                call["function"] = Json::object();
                call["function"]["name"] = fn->get("name") ? *fn->get("name") : Json();
                call["function"]["arguments"] = args;
                call["_call_id"] = c.get("id") ? *c.get("id") : Json();
                if (!checked_tool_call(call, "each tool call", err)) return false;
                list.push_back(call);
            }
            out["tool_calls"] = list;
        }
        messages.push_back(out);
    }
    order_tool_results(messages);
    {
        Json list;
        if (!tool_list(req.get("tools"), true, list, err)) return false;
        if (!list.empty()) {
            tools = Json::array();
            for (const Json& t : list.items()) tools.push_back(t.get_string("type") == "function" && t.get("function") ? *t.get("function") : t);
        }
    }
    late_system_to_user(messages);
    // thinking, strongest first (serve/frontend.py openai_to_messages): off from any switch, then the template's
    // reasoning_effort, the request's or the Responses-style one, and the level a reasoning_budget implies
    const Json reasoning = req.get("reasoning") && req.get("reasoning")->is_object() ? *req.get("reasoning") : Json::object();
    const Json tk = req.get("chat_template_kwargs") ? *req.get("chat_template_kwargs") : Json::object();
    if (!tk.is_object() && !tk.is_null()) {
        err = "chat_template_kwargs must be an object";
        return false;
    }
    if (const Json* b = req.get("reasoning_budget"); b && !b->is_null()) {
        if (!b->is_number() || b->is_bool() || b->as_number() != (double) b->as_int()) {
            err = "reasoning_budget: expected a whole number (0 = off, -1 = unbounded)";
            return false;
        }
        const int64_t n = b->as_int();
        if (n == 0) kwargs["enable_thinking"] = false;
        else kwargs["reasoning_effort"] = n < 0 ? "max" : n <= 2048 ? "low" : n <= 8192 ? "medium" : "high";
    }
    {
        const Json* re = req.get("reasoning_effort");
        const bool re_truthy = re && !re->is_null() && !(re->is_string() && re->str().empty()) && !(re->is_bool() && !re->as_bool());
        const Json pick = re_truthy ? *re : reasoning.get("effort") ? *reasoning.get("effort") : Json();
        Json kw = Json::object();
        if (!effort_kwargs(pick, kw, err)) return false;
        for (const auto& [k, v] : kw.members()) kwargs[k] = v;
    }
    if (const Json* en = reasoning.get("enabled"); en && en->is_bool() && !en->as_bool()) kwargs["enable_thinking"] = false;
    if (const Json* en = req.get("enable_thinking"); en && en->is_bool() && !en->as_bool()) kwargs["enable_thinking"] = false;
    if (tk.is_object()) {
        if (const Json* re = tk.get("reasoning_effort")) {
            Json kw = Json::object();
            if (!effort_kwargs(*re, kw, err)) return false;
            for (const auto& [k, v] : kw.members()) kwargs[k] = v;
        }
        const Json* et = tk.get("enable_thinking");
        const Json* th = tk.get("thinking");
        const auto falsy = [](const Json* v) { return v->is_null() || (v->is_bool() && !v->as_bool()) || (v->is_number() && v->as_number() == 0) ||
                                                      (v->is_string() && v->str().empty()); };
        if (et && !th && falsy(et)) kwargs["enable_thinking"] = false;
        else if (th && falsy(th)) kwargs["enable_thinking"] = false;
    }
    if (const Json* et = kwargs.get("enable_thinking"); et && et->is_bool() && !et->as_bool()) {
        kwargs = Json::object();
        kwargs["enable_thinking"] = false;
    }
    if (tk.is_object())
        if (const Json* pr = tk.get("preserve_reasoning"); pr && !pr->is_null()) {
            if (!pr->is_bool()) {
                err = "preserve_reasoning: expected true or false";
                return false;
            }
            kwargs["preserve_reasoning"] = *pr;
        }
    return true;
}

bool anthropic_to_template(const Json& req, bool think_unasked, Json& messages, Json& tools, Json& kwargs, std::string& err, Json* images) {
    if (images) *images = Json::array();
    messages = Json::array();
    tools = Json();
    kwargs = Json::object();
    const auto truthy = [](const Json* v) {
        return v && !v->is_null() && !(v->is_bool() && !v->as_bool()) && !(v->is_number() && v->as_number() == 0) &&
               !(v->is_string() && v->str().empty()) && !((v->is_array() || v->is_object()) && v->empty());
    };
    if (const Json* system = req.get("system"); truthy(system)) {
        Json content;
        if (!parts_of(system, images, content, err)) return false;
        Json m = Json::object();
        m["role"] = "system";
        m["content"] = content.is_string() ? Json(pin_billing_stamp(content.str())) : content;
        messages.push_back(m);
    }
    Json ms;
    if (!object_list(req.get("messages"), "messages", ms, err)) return false;
    for (const Json& m : ms.items()) {
        const Json* r = m.get("role");
        if (!r || !r->is_string() || r->str().empty()) {
            err = "each message must have a string role";
            return false;
        }
        const std::string role = r->str();
        const Json* content = m.get("content");
        if (content && content->is_string()) {
            Json out = Json::object();
            out["role"] = role;
            out["content"] = *content;
            messages.push_back(out);
            continue;
        }
        Json blocks = Json::array();
        if (content && content->is_object()) blocks.push_back(*content);
        else if (content && content->is_array()) blocks = *content;
        else if (content && !content->is_null()) {
            err = "message content must be a string, list, or object";
            return false;
        }
        Json parts = Json::array(), calls = Json::array();
        std::string reasoning;
        bool any_reasoning = false;
        for (const Json& block : blocks.items()) {
            if (!block.is_object()) {
                err = "message content blocks must be objects";
                return false;
            }
            const Json* type = block.get("type");
            const std::string kind = type && type->is_string() ? type->str() : "";
            const bool untyped = !type || type->is_null();
            if (untyped || kind == "text" || kind == "input_text" || is_image_part(kind) || !unread_part(kind).empty()) {
                parts.push_back(block);
            } else if (kind == "thinking") {
                const Json* thought = block.get("thinking");
                if (thought && !thought->is_null() && !thought->is_string()) {
                    err = "thinking block must have a string thinking field";
                    return false;
                }
                reasoning += thought && thought->is_string() ? thought->str() : "";
                any_reasoning = true;
            } else if (kind == "tool_use") {
                Json call = Json::object();
                call["function"] = Json::object();
                call["function"]["name"] = block.get("name") ? *block.get("name") : Json();
                const Json* input = block.get("input");
                call["function"]["arguments"] = truthy(input) ? *input : Json::object();
                call["_call_id"] = block.get("id") ? *block.get("id") : Json();
                calls.push_back(call);
            } else if (kind == "tool_result") {
                Json c;
                if (!parts_of(block.get("content"), images, c, err)) return false;
                Json out = Json::object();
                out["role"] = "tool";
                out["content"] = c;
                out["_call_id"] = block.get("tool_use_id") ? *block.get("tool_use_id") : Json();
                messages.push_back(out);
            }
        }
        if (!parts.empty() || !calls.empty() || any_reasoning) {
            Json out = Json::object();
            out["role"] = role;
            Json c;
            if (!parts_of(&parts, images, c, err)) return false;
            out["content"] = c;
            if (any_reasoning) out["reasoning_content"] = reasoning;
            if (!calls.empty()) {
                for (Json& call : calls.items())
                    if (!checked_tool_call(call, "tool_use block", err)) return false;
                out["tool_calls"] = calls;
            }
            messages.push_back(out);
        }
    }
    {
        Json list;
        if (!tool_list(req.get("tools"), false, list, err)) return false;
        if (!list.empty()) {
            tools = Json::array();
            for (const Json& t : list.items()) {
                Json one = Json::object();
                one["name"] = t.get_string("name");
                const Json* d = t.get("description");
                one["description"] = truthy(d) ? *d : Json("");
                const Json* s = t.get("input_schema");
                one["parameters"] = truthy(s) ? *s : Json::object();
                tools.push_back(one);
            }
        }
    }
    // "thinking": {"type": "disabled" | "enabled", "budget_tokens"} and "output_config": {"effort"}
    const Json* thinking = req.get("thinking");
    const Json* oc = req.get("output_config");
    const Json* effort = oc && oc->is_object() ? oc->get("effort") : nullptr;
    if (thinking && thinking->is_object() && thinking->get_string("type") == "disabled") {
        kwargs["enable_thinking"] = false;
    } else if (truthy(effort)) {
        Json kw = Json::object();
        if (!effort_kwargs(*effort, kw, err)) return false;
        for (const auto& [k, v] : kw.members()) kwargs[k] = v;
    } else if (thinking && thinking->is_object() && truthy(thinking->get("budget_tokens"))) {
        // a budget's level (budget_effort): up to 2048 low, up to 8192 medium, else high
        const Json* b = thinking->get("budget_tokens");
        if (b->is_number()) {
            const int64_t n = b->as_int();
            kwargs["reasoning_effort"] = n <= 2048 ? "low" : n <= 8192 ? "medium" : "high";
        }
    } else if ((!thinking || thinking->is_null()) && !truthy(req.get("reasoning_budget_tokens")) && !truthy(req.get("thinking_budget_tokens")) &&
               !think_unasked) {
        kwargs["enable_thinking"] = false;   // opt-in thinking: short helper calls that ask for none would spend their tokens thinking
    }
    order_tool_results(messages);
    late_system_to_user(messages);
    return true;
}

namespace {

// ---- who may use the server without an API key (serve/security.py)

const char* const LOOPBACK_NAMES[] = {"localhost", "127.0.0.1", "::1"};

// an environment variable, empty when unset
std::string env_value(const char* name) {
#ifdef _WIN32
    char* v = nullptr;
    size_t n = 0;
    if (_dupenv_s(&v, &n, name) != 0 || v == nullptr) return {};
    std::string out(v);
    std::free(v);
    return out;
#else
    const char* v = std::getenv(name);
    return v ? v : "";
#endif
}

std::string lower(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

// the lowercase name of a Host header or an origin's host[:port] ("[::1]:8095" -> "::1"); "" when malformed (host_name)
std::string host_name(const std::string& value) {
    std::string v = lower(trim(value));
    if (!v.empty() && v[0] == '[') {
        const size_t close = v.find(']');
        if (close == std::string::npos) return "";
        const std::string name = v.substr(1, close - 1), rest = v.substr(close + 1);
        if (rest.empty() || (rest[0] == ':' && rest.size() > 1 && rest.find_first_not_of("0123456789", 1) == std::string::npos)) return name;
        return "";
    }
    const size_t colons = (size_t) std::count(v.begin(), v.end(), ':');
    if (colons == 1) {
        const size_t c = v.find(':');
        const std::string port = v.substr(c + 1);
        if (port.empty() || port.find_first_not_of("0123456789") != std::string::npos) return "";
        v = v.substr(0, c);
    } else if (colons > 1) {
        return v;   // a bare IPv6 address
    }
    while (!v.empty() && v.back() == '.') v.pop_back();
    if (v.empty()) return "";
    for (const char c : v)
        if (!std::isalnum((unsigned char) c) && c != '-' && c != '.' && c != '_') return "";
    return v;
}

bool is_ipv4(const std::string& s) {
    int parts = 0;
    size_t i = 0;
    while (i <= s.size()) {
        size_t j = s.find('.', i);
        if (j == std::string::npos) j = s.size();
        const std::string p = s.substr(i, j - i);
        if (p.empty() || p.size() > 3 || p.find_first_not_of("0123456789") != std::string::npos || std::atoi(p.c_str()) > 255) return false;
        ++parts;
        i = j + 1;
        if (j == s.size()) break;
    }
    return parts == 4;
}

bool is_ip(const std::string& s) {
    if (is_ipv4(s)) return true;
    if (s.find(':') == std::string::npos) return false;
    for (const char c : s)
        if (!std::isxdigit((unsigned char) c) && c != ':' && c != '.') return false;
    return true;
}

bool name_in(const std::string& name, const std::set<std::string>& names) {
    if (names.count(name)) return true;
    for (const std::string& n : names)
        if (!n.empty() && n[0] == '.' && ((name.size() >= n.size() && name.compare(name.size() - n.size(), n.size(), n) == 0) || name == n.substr(1)))
            return true;
    return false;
}

// 127.0.0.0/8, ::1 or an IPv4-mapped ::ffff:127.x (loopback_peer)
bool loopback_peer(std::string a) {
    a = lower(a);
    if (a == "::1") return true;
    if (a.rfind("::ffff:", 0) == 0) a = a.substr(7);
    return is_ipv4(a) && a.rfind("127.", 0) == 0;
}

// DNS-rebinding check (host_allowed): only known names pass, since a rebinding page carries its own site's name in
// Host; IPs, "*.localhost" and a missing Host pass too
bool host_allowed(const std::string* host, const std::set<std::string>& names) {
    if (!host || trim(*host).empty()) return true;
    const std::string name = host_name(*host);
    return !name.empty() && (is_ip(name) || name == "localhost" || (name.size() > 10 && name.compare(name.size() - 10, 10, ".localhost") == 0) ||
                             name_in(name, names));
}

// whether an Origin may use the model without an API key (origin_allowed): this server's own page, a known name on
// any port; no IP passes on trust, "null" fails; non-http(s) schemes pass (no web site can send them)
bool origin_allowed(const std::string& origin_in, const std::string* host, const std::set<std::string>& names) {
    std::string origin = trim(origin_in);
    while (!origin.empty() && origin.back() == '/') origin.pop_back();
    const std::string low = lower(origin);
    const size_t sep = low.find("://");
    if (sep == std::string::npos || sep == 0) return false;
    const std::string scheme = low.substr(0, sep), rest = low.substr(sep + 3);
    if (scheme != "http" && scheme != "https") return true;
    if (host && rest == lower(trim(*host))) return true;
    const std::string name = host_name(rest);
    if (name.empty()) return false;
    for (const char* n : LOOPBACK_NAMES)
        if (name == n) return true;
    return (name.size() > 10 && name.compare(name.size() - 10, 10, ".localhost") == 0) || name_in(name, names);
}

// the conversation a request belongs to (serve/handler.py _session_id): a client's session header, else session_id
std::string session_of(const http::Request& req, const Json& body) {
    static const char* const headers[] = {"x-opencode-session-id", "x-opencode-session", "x-llm-flow-id", "x-claude-code-session-id",
                                          "x-session-id", "x-session-affinity", "x-grok-conv-id", "x-grok-session-id"};
    for (const char* h : headers)
        if (const std::string* v = req.header(h); v && !trim(*v).empty()) return trim(*v);
    const Json* v = body.get("session_id");
    return v && v->is_string() ? v->str() : "";
}

// the client's own id of one request (x-client-request-id), for answer now
std::string client_id_of(const http::Request& req) {
    const std::string* v = req.header("x-client-request-id");
    return v ? trim(*v).substr(0, 256) : "";
}

bool json_content_type(const http::Request& req) {
    const std::string* ct = req.header("content-type");
    if (!ct) return false;
    const size_t semi = ct->find(';');
    return lower(trim(ct->substr(0, semi))) == "application/json";
}

// "" when a request is provably from this machine, else why not (remote_reason): only the socket peer makes a
// request local; a proxy's forwarding headers, a Host that is not a loopback name, an Origin or a Fetch Metadata value
// other than none make it remote
std::string remote_reason(const http::Request& req) {
    if (req.peer.empty()) return "no-peer";
    if (!loopback_peer(req.peer)) return "peer";
    static const char* const forwarding[] = {"forwarded", "via", "x-real-ip", "x-client-ip", "client-ip", "true-client-ip", "x-cluster-client-ip",
                                             "cf-connecting-ip", "fastly-client-ip", "x-originating-ip", "x-remote-ip", "x-remote-addr", "x-host",
                                             "x-proxyuser-ip", "wl-proxy-client-ip", "proxy-connection"};
    static const char* const prefixes[] = {"x-forwarded-", "x-original-", "x-envoy-", "x-amzn-", "x-azure-", "x-appengine-", "cf-", "tailscale-"};
    int hosts = 0;
    std::string host;
    for (const auto& [k0, v] : req.headers) {
        std::string k = k0;
        std::replace(k.begin(), k.end(), '_', '-');
        for (const char* f : forwarding)
            if (k == f) return "forwarded";
        for (const char* p : prefixes)
            if (k.rfind(p, 0) == 0) return "forwarded";
        if (k == "host") {
            ++hosts;
            host = v;
        }
        if (k == "origin") return "origin";
        if (k == "sec-fetch-site" && lower(trim(v)) != "none") return "origin";
    }
    const std::string name = host_name(host);
    if (hosts != 1 || !(name == "localhost" || loopback_peer(name) || name == "0.0.0.0" || name == "::")) return "host";
    return "";
}

}  // namespace

bool Front::start(const FrontConfig& cfg, std::string& err) {
    cfg_ = cfg;
    for (size_t i = 0; i + 1 < cfg.engine_args.size(); ++i)   // the main card: --gpu N, or the first of a list
        if (cfg.engine_args[i] == "--gpu") gpu_index_ = std::max(0, std::atoi(cfg.engine_args[i + 1].c_str()));
    if (!vocab_.load_pack(cfg.pack, err)) return false;
    literals_ = Literals(vocab_.controls());
    core::ModelFile m;
    std::vector<uint8_t> tbytes;
    if (!m.open(cfg.pack, err, true)) return false;   // a pack in parts: each section is read from its own part
    std::string terr;
    const bool has_template = m.read("tokenizer/chat_template.jinja", tbytes, terr);
    if (has_template && !tmpl_.parse(std::string((const char*) tbytes.data(), tbytes.size()), err)) {
        err = "the chat template: " + err;
        return false;
    }
    // the family: llama writes Llama 3's turns, the others ChatML (serve/models/decoder.py); Qwen4 by its chat
    // protocol or its pre-tokenizer (serve/models chat_protocol), Mistral 5 by its architecture or its pre-tokenizer
    std::string arch, protocol;
    {
        std::string src, e2;
        if (m.load_meta(e2) && m.tensor_source(src, e2)) {
            const GgufFile g(src);
            if (const MetaValue* a = g.get("general.architecture")) arch = a->s;
            if (const MetaValue* p = g.get("tokenizer.chat_protocol")) protocol = p->s;
            else if (const MetaValue* pre = g.get("tokenizer.ggml.pre"); pre && pre->s == "qwen4") protocol = "qwen4";
            // the model's own sampling defaults (serve/engine/modelfile.py sampling_defaults: its general.sampling.*
            // keys), the config's over them (serve/server.py)
            static const std::pair<const char*, const char*> keys[] = {
                {"general.sampling.temp", "temperature"}, {"general.sampling.top_p", "top_p"}, {"general.sampling.top_k", "top_k"},
                {"general.sampling.min_p", "min_p"}, {"general.sampling.penalty_repeat", "repetition_penalty"},
                {"general.sampling.penalty_last_n", "penalty_last_n"}};
            Json model_defaults = Json::object();
            for (const auto& [key, field] : keys) {
                const MetaValue* v = g.get(key);
                if (!v || !v->is_num()) continue;
                const bool real = v->type == MetaType::F32 || v->type == MetaType::F64;
                const Json value = real ? Json(short_float(v->f)) : Json((int64_t) v->num());
                if (std::string(field) == "top_k" && value.as_number() == 0) continue;   // 0: no top-k cut
                model_defaults[field] = value;
            }
            for (const auto& [k, v] : cfg_.sampling_defaults.members()) model_defaults[k] = v;
            cfg_.sampling_defaults = model_defaults;
        }
    }
    qwen4_ = protocol == "qwen4" || vocab_.pre() == "qwen4";
    mistral5_ = arch == "mistral5" || vocab_.pre() == "mistral5";
    std::vector<std::string> stop_texts;
    llama_ = arch == "llama";
    thinks_ = arch == "qwen3";
    if (mistral5_) {
        stop_texts = {kMistral5Eos};
    } else if (arch == "llama") {
        bos_text_ = "<|begin_of_text|>";
        eos_text_ = "<|eot_id|>";
        stop_texts = {"<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"};
    } else {
        bos_text_ = "";
        eos_text_ = "<|im_end|>";
        stop_texts = {"<|im_end|>", "<|endoftext|>"};
    }
    for (const auto& s : stop_texts) {
        std::vector<int32_t> ids;
        std::string e2;
        if (vocab_.encode(s, true, ids, e2) && ids.size() == 1) eos_ids_.push_back(ids[0]);
    }
    if (!qwen4_ && !mistral5_ && !has_template) {
        err = cfg.pack + ": no chat template (" + terr + ")";
        return false;
    }
    started_at_ = now_f();
    // every non-IP name this server answers to (serve/security.py host_names_for)
    {
        const std::string bind = host_name(cfg.host);
        for (const char* n : LOOPBACK_NAMES) host_names_.insert(n);
        if (!bind.empty() && bind != "0.0.0.0" && bind != "::") host_names_.insert(bind);
        if (bind != "localhost" && bind != "127.0.0.1" && bind != "::1") {
            std::string pc = env_value("COMPUTERNAME");
            if (pc.empty()) pc = env_value("HOSTNAME");
            if (!pc.empty()) {
                host_names_.insert(lower(pc));
                host_names_.insert(lower(pc) + ".local");
            }
            host_names_.insert("host.docker.internal");
        }
    }
    if (has_template) template_src_.assign((const char*) tbytes.data(), tbytes.size());
    if (mistral5_) template_src_ = "mistral5 encoder (src/front/mistral5.cpp)";   // what /props names, as the Python front does
    for (size_t i = 0; i + 1 < cfg.engine_args.size(); ++i)
        if (cfg.engine_args[i] == "--max-context") configured_ctx_ = std::atoll(cfg.engine_args[i + 1].c_str());
        else if (cfg.engine_args[i] == "--kv-window") window_ = std::atoll(cfg.engine_args[i + 1].c_str());
    if (mistral5_ || (configured_ctx_ > 0 && window_ >= configured_ctx_)) window_ = 0;   // nothing of the past is hidden from the model
    if (!cfg_.recall_dir.empty() && !recall_.load(cfg_.recall_dir, err)) return false;
    {   // conversations stored on disk come back after a restart: their messages' notes lie beside them
        std::string dir;
        bool stored = false;
        for (size_t i = 0; i + 1 < cfg.engine_args.size(); ++i)
            if (cfg.engine_args[i] == "--conversation-cache-dir") dir = cfg.engine_args[i + 1];
            else if (cfg.engine_args[i] == "--conversation-cache-disk-mib") stored = std::atoll(cfg.engine_args[i + 1].c_str()) > 0;
        const std::filesystem::path pack(pack_cache_dir(cfg.pack));
        if (stored && !dir.empty() && !pack.empty()) recall_.notes_in((std::filesystem::path(dir) / (pack.filename().string() + "-notes.jsonl")).string());
    }
    images_ = std::find(cfg.engine_args.begin(), cfg.engine_args.end(), "--vision") != cfg.engine_args.end();
    {   // the model's line (serve/server.py model_line): its engine words and sampling defaults
        std::string line = "[server] " + cfg_.alias + " ";
        for (const std::string& a : cfg_.engine_args) line += " " + a;
        for (const auto& [k, v] : cfg_.sampling_defaults.members()) line += " " + k + "=" + (v.is_string() ? v.str() : v.dump());
        std::printf("%s\n", line.c_str());
        std::fflush(stdout);
    }
    if (cfg.engine_exe.empty()) return true;   // the routes that need no engine only (tests)
    if (!cfg_.engine_log.empty()) std::printf("[server] engine log: %s\n", cfg_.engine_log.c_str());   // tools read the engine's log from here
    if (cfg_.idle_unload_s > 0) {   // serve/service.py start_idle_unload: a request that comes meanwhile loads it again
        std::printf("[server] model unloads after %g s idle\n", cfg_.idle_unload_s);
        idle_ = std::thread([this] {
            const double step = std::max(1.0, std::min(30.0, cfg_.idle_unload_s / 4));
            while (!stopping_.load()) {
                for (double slept = 0; slept < step && !stopping_.load(); slept += 0.25) std::this_thread::sleep_for(std::chrono::milliseconds(250));
                if (stopping_.load()) return;
                double last;
                {
                    std::lock_guard<std::mutex> lk(live_mu_);
                    last = last_request_at_ > 0 ? last_request_at_ : started_at_;
                }
                if (now_f() - last < cfg_.idle_unload_s) continue;
                bool loaded;
                {
                    std::lock_guard<std::mutex> lk(life_mu_);
                    loaded = load_ == Load::Loaded;
                }
                if (loaded && unload_engine() == "unloaded") std::printf("[server] (after %g s idle)\n", cfg_.idle_unload_s);
            }
        });
    }
    // the model loads while the server already answers (serve/service.py start_load); requests wait for it, and a
    // failed load at start ends the server
    load_ = Load::Loading;
    loader_ = std::thread([this] {
        std::string e;
        bool ok;
        {   // whole, as any load: a control that asked the engine meanwhile could take the start's lines from it
            std::lock_guard<std::shared_mutex> g(gen_mu_);
            ok = load_engine(e);
        }
        {
            std::lock_guard<std::mutex> lk(life_mu_);
            load_ = ok ? Load::Loaded : Load::Failed;
            load_err_ = e;
            boot_failed_ = !ok;
        }
        life_cv_.notify_all();
        if (!ok) {
            std::fprintf(stderr, "[server] the model could not be loaded: %s\n", e.c_str());
            server_.stop();
        }
    });
    return true;
}

bool Front::load_engine(std::string& err) {
    engine_.close(1000);   // a dead engine's process and reader go first
    std::vector<std::string> args{"--model", cfg_.pack};
    args.insert(args.end(), cfg_.engine_args.begin(), cfg_.engine_args.end());
    const double t0 = now_f();
    // the load's progress for /v1/status: the engine log's weights lines from this start on
    load_pct_ = -1;
    load_bytes_ = 0;
    std::atomic<bool> started{false};
    std::thread watch([this, &started] {
        std::FILE* f = std::fopen(cfg_.engine_log.c_str(), "rb");
        if (f) std::fseek(f, 0, SEEK_END);
        std::string part;
        char buf[8192];
        while (!started.load()) {
            if (!f) f = std::fopen(cfg_.engine_log.c_str(), "rb");   // (the engine makes the log)
            size_t n = f ? std::fread(buf, 1, sizeof buf, f) : 0;
            if (n == 0) {
                if (f) std::clearerr(f);
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                continue;
            }
            part.append(buf, n);
            size_t nl;
            while ((nl = part.find('\n')) != std::string::npos) {
                const std::string line = part.substr(0, nl);
                part.erase(0, nl + 1);
                const size_t at = line.find("basalt load: weights ");
                if (at == std::string::npos) continue;
                long long done = 0, total = 0;
                if (std::sscanf(line.c_str() + at + 21, "%lld %lld", &done, &total) == 2 && total > 0) {
                    load_bytes_ = done;
                    load_pct_ = (int) std::min<long long>(99, 100 * done / total);
                }
            }
        }
        if (f) std::fclose(f);
    });
    const bool up = engine_.start(cfg_.engine_exe, args, cfg_.engine_log, err);
    started = true;
    watch.join();
    if (!up) return false;
    ctx_ = engine_.context();
    size_lanes();
    if (!eos_merged_) {   // the first load, before any request reads them
        for (const int32_t id : engine_.eos_ids())
            if (std::find(eos_ids_.begin(), eos_ids_.end(), id) == eos_ids_.end()) eos_ids_.push_back(id);
        eos_merged_ = true;
    }
    // the Python front's line (serve/server.py), which launchers wait for
    std::printf("[server] weights  loaded, ctx=%lld images=%s (%.1f s)\n", (long long) ctx_.load(), images_ ? "on" : "off", now_f() - t0);
    std::fflush(stdout);
    return true;
}

bool Front::ensure_engine(std::string& err) {
    if (asleep_) {
        err = "GPU control is held; POST /wake before using the model";
        return false;
    }
    {
        std::unique_lock<std::mutex> lk(life_mu_);
        life_cv_.wait(lk, [&] { return load_ != Load::Loading; });
        if (load_ == Load::Loaded && engine_.alive()) return true;
        if (boot_failed_) {
            err = "the model could not be loaded: " + load_err_;
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> lk(live_mu_);
        last_request_at_ = now_f();   // a load is a request's start: the idle unload waits for it
    }
    // a (re)load holds the engine whole, as serve/service.py loads under its fifo (lock order: gen_mu_, then life_mu_)
    std::unique_lock<std::shared_mutex> g(gen_mu_);
    std::unique_lock<std::mutex> lk(life_mu_);
    life_cv_.wait(lk, [&] { return load_ != Load::Loading; });
    if (load_ == Load::Loaded && engine_.alive()) return true;   // another request loaded it meanwhile
    if (boot_failed_) {
        err = "the model could not be loaded: " + load_err_;
        return false;
    }
    load_ = Load::Loading;   // unloaded or dead: this request loads it (serve/service.py ensure_loaded)
    lk.unlock();
    std::string e;
    const bool ok = load_engine(e);
    lk.lock();
    load_ = ok ? Load::Loaded : Load::Failed;
    load_err_ = ok ? std::string() : e;
    life_cv_.notify_all();
    if (!ok) err = "the model could not be loaded: " + e;
    return ok;
}

std::string Front::sleep_control(bool wake, std::string& err) {
    std::unique_lock<std::shared_mutex> g(gen_mu_, std::try_to_lock);   // between requests only
    if (!g.owns_lock()) return "busy";
    bool live;
    {
        std::lock_guard<std::mutex> lk(life_mu_);
        live = load_ == Load::Loaded && engine_.alive();
    }
    if (!live) {
        if (!wake || !asleep_) return "not loaded";
        g.unlock();   // the load takes it itself
        asleep_ = false;
        if (ensure_engine(err)) return "awake";
        asleep_ = true;   // a failed wake keeps the hold
        return "not loaded";
    }
    if (asleep_ != wake) return wake ? "awake" : "asleep";   // already so
    std::string reply;
    if (!engine_.command(wake ? "WAKE" : "SLEEP", {"VRAM"}, reply, err, 300.0)) return "refused";
    asleep_ = !wake;
    std::printf("[server] model %s\n", wake ? "awake" : "asleep: its expert cache gave its VRAM back");
    std::fflush(stdout);
    return wake ? "awake" : "asleep";
}

bool Front::control_route(const std::string& path, const Json& body, http::Response& res) {
    if (path == "/v1/load" || path == "/v1/unload" || path == "/models/load" || path == "/models/unload") {
        if (const Json* m = body.get("model"); m && !m->is_null() && !(m->is_string() && m->str() == cfg_.alias)) {
            error_reply(res, 404, "model not found");
            return true;
        }
        std::string result = "loaded";
        if (path == "/v1/unload" || path == "/models/unload") {
            result = unload_engine();
            if (result == "busy") {
                error_reply(res, 409, "a request is running or queued");
                return true;
            }
        } else if (std::string lerr; !ensure_engine(lerr)) {
            error_reply(res, 503, lerr, "server_error");
            return true;
        }
        Json out = status_json();
        out["status"] = result;
        json_reply(res, 200, out);
        return true;
    }
    if (path == "/sleep" || path == "/wake") {
        if (!body.members().empty()) {
            error_reply(res, 400, "send an empty JSON object");
            return true;
        }
        std::string err;
        const std::string r = sleep_control(path == "/wake", err);
        Json out = Json::object();
        out["status"] = r;
        if (!err.empty()) out["message"] = err;
        json_reply(res, r == "asleep" || r == "awake" ? 200 : r == "busy" ? 409 : 503, out);
        return true;
    }
    if (path == "/v1/vram") {   // the VRAM reserve, between requests: VRAM [mib] -> VRAM k=v ...
        const Json* r = body.get("reserve_mib");
        if (r && !r->is_null() && (!r->is_number() || r->as_int() < 0)) {
            error_reply(res, 400, "reserve_mib: a whole number of MiB (0 or more), or null for the start's");
            return true;
        }
        std::unique_lock<std::shared_mutex> g(gen_mu_, std::try_to_lock);
        if (!g.owns_lock()) {
            Json out = Json::object();
            out["status"] = "busy";
            json_reply(res, 409, out);
            return true;
        }
        std::string reply, err;
        if (!engine_.command(r && !r->is_null() ? "VRAM " + std::to_string(r->as_int()) : "VRAM", {"VRAM"}, reply, err)) {
            error_reply(res, 503, err, "server_error");
            return true;
        }
        Json out = Json::object();
        out["status"] = "ok";
        std::istringstream in(reply.substr(4));
        for (std::string kv; in >> kv;) {
            const size_t eq = kv.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
            char* end = nullptr;
            const double d = std::strtod(v.c_str(), &end);
            out[k] = end && *end == '\0' && !v.empty() ? Json(d) : Json(v);
        }
        json_reply(res, 200, out);
        return true;
    }
    if (path == "/v1/trace") {   // a flight recorder dump (--trace-ring): TRACE -> TRACE path=<file> | TRACE ERR <why>
        std::shared_lock<std::shared_mutex> g(gen_mu_, std::try_to_lock);   // beside requests, not while the engine starts or ends
        if (!g.owns_lock()) {
            Json out = Json::object();
            out["status"] = "busy";
            json_reply(res, 409, out);
            return true;
        }
        std::string reply, err;
        if (!engine_.command("TRACE", {"TRACE"}, reply, err, 15.0)) {
            error_reply(res, 503, err, "server_error");
            return true;
        }
        Json out = Json::object();
        if (reply.rfind("TRACE ERR", 0) == 0) {
            error_reply(res, 409, reply.size() > 10 ? reply.substr(10) : "no trace", "server_error");
            return true;
        }
        out["status"] = "ok";
        const size_t at = reply.find("path=");
        out["path"] = at != std::string::npos ? reply.substr(at + 5) : std::string();
        json_reply(res, 200, out);
        return true;
    }
    return false;
}

std::string Front::unload_engine() {
    std::unique_lock<std::shared_mutex> g(gen_mu_, std::try_to_lock);
    if (!g.owns_lock()) return "busy";
    {
        std::lock_guard<std::mutex> lk(live_mu_);
        for (const Live& l : live_)
            if (l.busy) return "busy";
    }
    {
        std::lock_guard<std::mutex> lk(reqs_mu_);
        if (!reqs_.empty()) return "busy";   // a request waits for the engine (serve/service.py: queued is busy)
    }
    std::unique_lock<std::mutex> lk(life_mu_);
    if (load_ == Load::Loading) return "busy";
    if (load_ != Load::Loaded || !engine_.alive()) return "not loaded";
    load_ = Load::Loading;   // ending: a request that comes meanwhile waits, then loads it again
    lk.unlock();
    engine_.close(300000);   // QUIT; with a disk tier it writes the conversations it holds first
    lk.lock();
    load_ = Load::Unloaded;
    life_cv_.notify_all();
    std::printf("[server] model unloaded, %s loads it\n", asleep_ ? "a wake" : "the next request");
    std::fflush(stdout);
    return "unloaded";
}

bool Front::run_gen(int lane, const GenRequest& g, const std::function<bool(const GenEvent&)>& on_event, GenDone& done, std::string& err,
                    bool& err_request) {
    // a batch slot when there are several (requests run at once), and on a continuous engine (INFO continuous=1: every
    // request runs in a slot of its KV pool, a lone one's window is the solo window) even with one, as the Python front
    // sends every request there (serve/engine/process.py: no solo path on a continuous engine). Qwen4-35B-A3B with its
    // DFlash 2 drafts, one slot: through GEN this front ran 62.7 tok/s where the Python front ran 73.2 (same card, same
    // round); through BGEN the two run alike (65.9 and 65.1). Else an engine of one slot runs its request solo.
    const bool continuous = engine_.info().get_string("continuous") == "1";
    const int slot = engine_.slots() > 1 || (continuous && engine_.slots() == 1) ? lane : -1;
    return engine_.generate(g, [&](const GenEvent& e) {
        {
            std::lock_guard<std::mutex> lk(live_mu_);
            Live& live = live_[(size_t) lane];
            switch (e.kind) {
            case GenEvent::Kind::Counted:
                if (live.prompt == 0) live.prompt = e.a;
                break;
            case GenEvent::Kind::Progress:
                live.prefill_done = e.a;
                break;
            case GenEvent::Kind::Resume:
                if (live.reused < 0) live.reused = e.a;
                break;
            case GenEvent::Kind::Token:
                if (live.first_token < 0) live.first_token = now_f();
                ++live.generated;
                break;
            default:
                break;
            }
        }
        return on_event(e);
    }, done, err, err_request, 1.0, 300.0, slot);
}

void Front::begin_live(int lane, const char* api, int64_t max_tokens) {
    std::lock_guard<std::mutex> lk(live_mu_);
    Live& live = live_[(size_t) lane];
    live = Live{};
    live.busy = true;
    live.api = api;
    live.started = now_f();
    live.max_tokens = max_tokens;
}

void Front::end_live(int lane, const Json& timings) {
    std::lock_guard<std::mutex> lk(live_mu_);
    Live& live = live_[(size_t) lane];
    ctx_held_[(size_t) lane] = live.prompt + live.generated;
    if (!timings.is_null()) last_timings_ = timings;
    live.busy = false;
    ++requests_done_;
    last_request_at_ = now_f();
}

namespace {
// a start a prompt shares with a lane's conversation that is worth that lane: about 1024 tokens of text, the Python
// front's SHARED_HEAD_MIN (serve/engine/process.py)
constexpr size_t kSharedHeadMin = 4096;
}  // namespace

// a request's lane and its shared hold of the engine, given back at its end; no lane (`gone`) for one whose client left
// the queue
struct Front::LaneHold {
    Front& f;
    std::shared_lock<std::shared_mutex> g;
    int id;
    LaneHold(Front& front, const std::string& text, const std::function<bool()>& waiting)
        : f(front), g(front.gen_mu_), id(front.take_lane(text, waiting)) {}
    ~LaneHold() { f.give_lane(id); }
    bool gone() const { return id < 0; }
    LaneHold(const LaneHold&) = delete;
    LaneHold& operator=(const LaneHold&) = delete;
};

int Front::take_lane(const std::string& text, const std::function<bool()>& waiting) {
    std::unique_lock<std::mutex> lk(lane_mu_);
    const uint64_t ticket = lane_tickets_++;
    lane_queue_.insert(ticket);
    const auto my_turn = [&] {
        return *lane_queue_.begin() == ticket && std::any_of(lanes_.begin(), lanes_.end(), [](const Lane& l) { return !l.busy; });
    };
    for (bool here = false; !here || !my_turn();) {
        lane_cv_.wait_for(lk, std::chrono::milliseconds(500), my_turn);
        lk.unlock();   // the client is asked over its socket
        here = waiting();
        lk.lock();
        if (here) continue;
        lane_queue_.erase(ticket);
        lane_cv_.notify_all();
        return -1;
    }
    // The lane (batch slot) whose K/V the prompt goes on from, as the Python front picks a slot (serve/engine/process.py
    // pick_slot): the conversation it continues (the lane's last prompt is a start of it, the longest such); else the one
    // it shares a long start with (a system prompt with tools: the engine reads from where they part); else an empty
    // lane; else the least recently used. A prompt that shares only a short head with an idle conversation (the chat
    // template's first line) leaves it where it is: taking its lane would cost that conversation its K/V.
    int best = -1, rank = -1;
    size_t best_head = 0;
    for (int i = 0; i < (int) lanes_.size(); ++i) {
        const Lane& l = lanes_[(size_t) i];
        if (l.busy) continue;
        size_t head = 0;
        const size_t n = std::min(l.text.size(), text.size());
        while (head < n && l.text[head] == text[head]) ++head;
        const int r = !l.text.empty() && head == l.text.size() ? 3 : head >= kSharedHeadMin ? 2 : l.text.empty() ? 1 : 0;
        const bool better = r > rank || (r == rank && (r >= 2 ? head > best_head || (head == best_head && l.used < lanes_[(size_t) best].used)
                                                              : l.used < lanes_[(size_t) best].used));
        if (best < 0 || better) {
            best = i;
            rank = r;
            best_head = head;
        }
    }
    Lane& l = lanes_[(size_t) best];
    l.busy = true;
    l.text = text;
    l.used = now_f();
    lane_queue_.erase(ticket);
    lane_cv_.notify_all();
    return best;
}

void Front::give_lane(int lane) {
    std::lock_guard<std::mutex> lk(lane_mu_);
    if (lane >= 0 && lane < (int) lanes_.size()) lanes_[(size_t) lane].busy = false;
    lane_cv_.notify_all();
}

void Front::size_lanes() {
    const size_t n = (size_t) std::max(1, engine_.slots());
    std::lock_guard<std::mutex> lk(lane_mu_);
    std::lock_guard<std::mutex> lk2(live_mu_);
    if (lanes_.size() == n) return;
    lanes_.assign(n, Lane{});
    live_.assign(n, Live{});
    ctx_held_.assign(n, 0);
}

Json Front::model_row() {
    Load st;
    {
        std::lock_guard<std::mutex> lk(life_mu_);
        st = load_;
    }
    const char* value = st == Load::Loading ? "loading" : st == Load::Loaded && engine_.alive() ? "loaded" : "unloaded";
    Json m = Json::object();
    m["id"] = cfg_.alias;
    m["object"] = "model";
    m["created"] = (int64_t) started_at_;
    m["owned_by"] = "graphite";
    m["status"] = Json::object();
    m["status"]["value"] = value;
    if (st == Load::Failed) {
        m["status"]["value"] = "failed";
        std::lock_guard<std::mutex> lk(life_mu_);
        m["status"]["error"] = load_err_;
    }
    m["asleep"] = false;
    m["meta"] = Json::object();
    m["meta"]["n_ctx"] = ctx_.load() > 0 ? ctx_.load() : configured_ctx_;
    m["architecture"] = Json::object();
    Json in = Json::array();
    in.push_back("text");
    if (images_) in.push_back("image");
    m["architecture"]["input_modalities"] = in;
    Json outm = Json::array();
    outm.push_back("text");
    m["architecture"]["output_modalities"] = outm;
    return m;
}

// /slots: a row per lane (the engine's batch slots, or the solo engine's one), as serve/service.py slot_table writes it
Json Front::slot_rows() {
    std::lock_guard<std::mutex> lk(live_mu_);
    const double now = now_f();
    Json rows = Json::array();
    for (size_t lane = 0; lane < live_.size(); ++lane) {
        const Live& live = live_[lane];
        Json row = Json::object();
        row["id"] = (int64_t) lane;
        row["n_ctx"] = ctx_.load();
        row["is_processing"] = live.busy;
        row["state"] = "idle";
        row["api"] = Json();
        row["model"] = Json();
        row["tok_s"] = 0.0;
        row["generated"] = 0;
        row["max_tokens"] = Json();
        row["prompt_tokens"] = 0;
        row["prefill_done"] = 0;
        row["reused"] = Json();
        row["ttft_s"] = Json();
        row["draft_len"] = Json();
        row["ctx_used"] = ctx_held_[lane];
        row["drafts_offered"] = Json();
        row["drafts_accepted"] = Json();
        row["started"] = Json();
        row["path"] = Json();
        row["prompt_ms"] = Json();
        row["accept_pos"] = Json();
        row["accept_hist"] = Json();
        row["hit"] = Json();
        if (live.busy) {
            const bool decoding = live.first_token >= 0;
            row["state"] = decoding ? "decoding" : "prefill";
            row["api"] = live.api;
            row["model"] = cfg_.alias;
            const double dt = now - live.first_token;
            row["tok_s"] = decoding && dt > 0 ? std::round(live.generated / dt * 10) / 10 : 0.0;
            row["generated"] = live.generated;
            row["max_tokens"] = live.max_tokens > 0 ? Json(live.max_tokens) : Json();
            row["prompt_tokens"] = live.prompt;
            row["prefill_done"] = decoding ? live.prompt : std::min(live.prefill_done, live.prompt);
            row["ctx_used"] = live.prompt + live.generated;
            row["reused"] = live.reused >= 0 ? Json(live.reused) : Json();
            row["ttft_s"] = decoding ? Json(std::round((live.first_token - live.started) * 100) / 100) : Json();
            row["started"] = live.started;
        }
        rows.push_back(row);
    }
    return rows;
}

// /v1/status (serve/service.py v1_status): model, context, APIs, activity and the last timings
Json Front::status_json() {
    Json s = Json::object();
    Load st;
    {
        std::lock_guard<std::mutex> lk(life_mu_);
        st = load_;
    }
    s["service"] = "basalt";
    s["model"] = cfg_.alias;
    s["loaded"] = st == Load::Loaded && engine_.alive();
    s["loading"] = st == Load::Loading;
    s["load"] = Json();
    if (st == Load::Loading) {   // (serve/service.py load_progress: the weights placed so far)
        s["load"] = Json::object();
        s["load"]["kind"] = "weights";
        s["load"]["percent"] = load_pct_.load() >= 0 ? Json((int64_t) load_pct_.load()) : Json();
        s["load"]["gib"] = std::round(load_bytes_.load() / 107374182.4) / 10;
    }
    s["asleep"] = asleep_.load();
    s["auto_load"] = !asleep_.load();
    s["external_sleep"] = false;
    s["structured_output"] = Json::object();
    Json formats = Json::array();
    formats.push_back("json_object");
    formats.push_back("json_schema");
    s["structured_output"]["formats"] = formats;
    s["structured_output"]["method"] = "grammar";
    s["structured_output"]["constrained_decoding"] = cfg_.grammar;
    s["structured_output"]["stream_buffered"] = false;
    const Json& info = engine_.info();
    s["engine"] = info.get("engine") ? *info.get("engine") : Json();   // the engine's own version (INFO engine=)
    s["started"] = (int64_t) started_at_;
    s["uptime_s"] = (int64_t) (now_f() - started_at_);
    const int64_t ctx = ctx_.load();
    s["cache_max_tokens"] = ctx;
    s["context"] = Json::object();
    s["context"]["native"] = ctx;
    s["context"]["max_positions"] = ctx;
    s["context"]["elastic_kv_ceiling"] = info.get("elastic_kv_ceiling") ? *info.get("elastic_kv_ceiling") : Json();
    s["concurrency"] = Json::object();
    {   // (serve/service.py: the engine's batch slots, both; the requests waiting for a lane)
        std::lock_guard<std::mutex> lk(lane_mu_);
        s["concurrency"]["serving"] = (int64_t) std::max<size_t>(1, lanes_.size());
        s["concurrency"]["requested"] = (int64_t) std::max<size_t>(1, lanes_.size());
        s["concurrency"]["queued"] = (int64_t) lane_queue_.size();
    }
    Json dialects = Json::array();
    dialects.push_back("/v1/chat/completions");
    dialects.push_back("/v1/messages");
    dialects.push_back("/v1/responses");
    s["dialects"] = dialects;
    s["vision"] = Json::object();
    s["vision"]["enabled"] = images_;
    s["vision"]["available"] = images_;
    s["vision"]["error"] = Json();
    {
        std::lock_guard<std::mutex> lk(live_mu_);
        s["activity"] = Json::object();
        int64_t busy = 0;
        for (const Live& l : live_) busy += l.busy ? 1 : 0;
        s["activity"]["requests"] = requests_done_ + busy;
        s["activity"]["in_flight"] = busy;
        s["activity"]["last_request_at"] = last_request_at_ > 0 ? Json((int64_t) last_request_at_) : Json();
        s["last_timings"] = last_timings_;
    }
    // the main card and the RAM (serve/service.py v1_status machine, from serve/util/telemetry.py)
    s["machine"] = Json::object();
    s["machine"]["at"] = (int64_t) now_f();
    s["machine"]["gpu"] = Json();
    s["machine"]["ram"] = Json();
    if (const GpuReading g = read_gpu(gpu_index_); g.ok) {
        Json gj = Json::object();
        gj["name"] = g.name;
        gj["used_mib"] = std::round(g.used_mib);
        gj["total_mib"] = std::round(g.total_mib);
        gj["util_pct"] = g.util_pct >= 0 ? Json((int64_t) g.util_pct) : Json();
        gj["temp_c"] = g.temp_c >= 0 ? Json((int64_t) g.temp_c) : Json();
        gj["power_w"] = g.power_w >= 0 ? Json(g.power_w) : Json();
        s["machine"]["gpu"] = gj;
    }
    if (double used = 0, total = 0; read_ram(used, total)) {
        Json rj = Json::object();
        rj["used_gib"] = std::round(used * 10) / 10;
        rj["total_gib"] = std::round(total * 10) / 10;
        s["machine"]["ram"] = rj;
    }
    return s;
}

// /props (serve/handler.py _props): llama.cpp's shape
Json Front::props_json() {
    Json params = Json::object();
    static const std::pair<const char*, const char*> names[] = {{"temperature", "temperature"}, {"top_p", "top_p"}, {"top_k", "top_k"},
                                                                {"min_p", "min_p"}, {"seed", "seed"}, {"repetition_penalty", "repeat_penalty"},
                                                                {"presence_penalty", "presence_penalty"}, {"frequency_penalty", "frequency_penalty"},
                                                                {"penalty_last_n", "repeat_last_n"}};
    for (const auto& [k, v] : cfg_.sampling_defaults.members())
        for (const auto& [from, to] : names)
            if (k == from) params[to] = v;
    params["n_predict"] = -1;
    Json p = Json::object();
    p["default_generation_settings"] = Json::object();
    p["default_generation_settings"]["n_ctx"] = ctx_.load();
    p["default_generation_settings"]["params"] = params;
    {
        std::lock_guard<std::mutex> lk(lane_mu_);
        p["total_slots"] = (int64_t) std::max<size_t>(1, lanes_.size());
    }
    p["model_alias"] = cfg_.alias;
    p["chat_template"] = template_src_;
    p["modalities"] = Json::object();
    p["modalities"]["vision"] = images_;
    p["modalities"]["video"] = false;
    p["models_autoload"] = true;
    {
        std::lock_guard<std::mutex> lk(life_mu_);
        p["is_sleeping"] = !(load_ == Load::Loaded && engine_.alive());
    }
    Json caps = Json::object();   // serve/models: qwen.py for Qwen4, mistral5.py, decoder.py for the decoder family
    caps["supports_tool_calls"] = true;
    caps["supports_parallel_tool_calls"] = qwen4_ || !llama_;
    caps["supports_reasoning_effort"] = qwen4_ || mistral5_;
    caps["supports_system_role"] = true;
    caps["supports_preserve_reasoning"] = qwen4_ || mistral5_;
    p["chat_template_caps"] = caps;
    p["model_path"] = cfg_.pack;
    const Json& info = engine_.info();
    if (const Json* v = info.get("engine")) p["build_info"] = "basalt " + (v->is_string() ? v->str() : v->dump());
    p["basalt"] = Json::object();
    p["basalt"]["version"] = info.get("engine") ? *info.get("engine") : Json();
    p["basalt"]["capabilities"] = Json::array();
    return p;
}

bool Front::serve(std::string& err) {
    if (!server_.listen(cfg_.host, cfg_.port, err)) return false;
    std::printf("[server] listening http://%s:%d/v1  model %s\n", cfg_.host.c_str(), server_.port(), cfg_.alias.c_str());
    std::fflush(stdout);
    if (const std::string bind = host_name(cfg_.host); cfg_.api_key.empty() && bind != "localhost" && !loopback_peer(bind))
        log::warn("basalt serve", "no api key, open to the network (--api-key KEY)");
    server_.serve([this](const http::Request& rq, http::Response& rs) { handle(rq, rs); },
                  [this](const http::Request& rq, http::Response& rs) { return admit(rq, rs); });
    std::lock_guard<std::mutex> lk(life_mu_);
    if (boot_failed_) {
        err = "the model could not be loaded: " + load_err_;
        return false;
    }
    return true;
}

void Front::stop() {
    server_.stop();
    stopping_ = true;
    if (idle_.joinable()) idle_.join();
    if (loader_.joinable()) loader_.join();
    // the running request ends first (its connection thread still uses the engine), for at most a minute
    for (int i = 0; i < 600; ++i) {
        if (gen_mu_.try_lock()) {
            gen_mu_.unlock();
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    engine_.close(300000);
}

void Front::json_reply(http::Response& res, int status, const Json& body, const http::Headers& extra) {
    res.send(status, "application/json", body.dump(), extra);
}

void Front::error_reply(http::Response& res, int status, const std::string& message, const char* type) {
    Json e = Json::object();
    e["error"] = Json::object();
    e["error"]["message"] = message;
    e["error"]["type"] = type;
    e["error"]["code"] = status;
    json_reply(res, status, e);
}

bool Front::takes_images(const Json& messages, std::string& err) const {
    bool any = false, system = false;
    for (const Json& m : messages.items())
        if (const Json* c = m.get("content"); c && c->is_array())
            for (const Json& part : c->items()) {
                const bool image = part.get_string("type") == "image";
                any = any || image;
                system = system || (image && m.get_string("role") == "system");
            }
    if (any && !images_) err = "this server was started without image input (--vision), so it cannot read images";
    else if (system) err = "a system prompt cannot hold an image";
    else return true;
    return false;
}

bool Front::render(const Json& body, std::string& prompt, std::string& err, Json* tools_out, Json* kwargs_out,
                   std::vector<std::pair<size_t, size_t>>* plain, Json* images, bool anthropic, bool shown, int64_t* hold, SideAsk* side) {
    Json messages, tools, kwargs;
    if (anthropic ? !anthropic_to_template(body, true, messages, tools, kwargs, err, images)
                  : !openai_to_template(body, messages, tools, kwargs, err, images))
        return false;
    if (images && !images->empty() && !qwen4_ && !mistral5_) {
        err = "this model reads no images through the native front";
        return false;
    }
    if (!shown && !takes_images(messages, err)) return false;
    if (mistral5_) {   // its prompt states the schema of a JSON format
        Json rf = body.get("response_format") ? *body.get("response_format") : Json();
        bool json_format = false;
        if (anthropic ? !anthropic_format(body, rf, err) : !check_format(&rf, json_format, err)) return false;
        kwargs["json_schema"] = mistral5_schema(rf);
    }
    return render_messages(messages, tools, kwargs, prompt, err, tools_out, kwargs_out, plain, hold, side);
}

bool Front::render_messages(const Json& messages_in, const Json& tools, Json kwargs, std::string& prompt, std::string& err, Json* tools_out,
                            Json* kwargs_out, std::vector<std::pair<size_t, size_t>>* plain, int64_t* hold, SideAsk* side) {
    // what the user's words ask for, written in front of them: passages of the library, and of a conversation longer
    // than the attention window the pages read again
    Json recalled;
    std::string pages;
    const auto place_pages = [&] {   // where they stand in the prompt (a template may have rewritten them: nowhere)
        const size_t at = hold && !pages.empty() ? prompt.rfind(pages) : std::string::npos;
        if (hold) *hold = at == std::string::npos ? -1 : (int64_t) at;
    };
    // a model that sees all of its past: pages are only looked for, to be read alone, and the prompt gets their notes
    const bool aside = window_ == 0 && cfg_.recall_tokens > 0 && messages_in.is_array() && text_bytes(messages_in) > (size_t) kSeenWell &&
                       reads_fresh();
    const bool recalls = (window_ > 0 || aside || recall_.has_library()) && cfg_.recall_tokens > 0;
    const bool has_system_keys = messages_in.is_array() && std::any_of(messages_in.items().begin(), messages_in.items().end(),
                                                             [](const Json& m) { return m.contains("_system"); });
    if (recalls || has_system_keys) recalled = messages_in;
    if (recalls) {
        const auto count = [&](std::string_view s) {
            std::vector<int32_t> ids;
            std::string e;
            return vocab_.encode(s, false, ids, e) ? (int64_t) ids.size() : (int64_t) s.size() / 4;
        };
        const double t0 = now_f();
        Recall::Side found;
        const int64_t n = recall_.apply(recalled, aside ? kSeenWell : window_, cfg_.recall_tokens, count, &pages, side ? &found : nullptr, !aside,
                                        ctx_.load() / 2);   // half: room for the talk
        if (side && found.key) *side = {std::move(found), messages_in, tools, kwargs};
        if (n > 0) {
            std::printf("[server] recall: %lld tokens of %s (%.0f ms)\n", (long long) n,
                        recall_.has_library() ? "passages written" : aside ? "notes of earlier pages written" : "earlier pages read again",
                        (now_f() - t0) * 1e3);
            std::fflush(stdout);
        }
    }
    if (has_system_keys)
        for (Json& m : recalled.items()) m.erase("_system");
    const Json& messages = recalled.is_array() ? recalled : messages_in;
    // the server's default effort when the request names no effort and no thinking switch (serve/service.py thinking_kwargs)
    if (!cfg_.reasoning_effort.empty() && !kwargs.contains("reasoning_effort") && !kwargs.contains("enable_thinking")) {
        Json kw = Json::object();
        if (effort_kwargs(Json(cfg_.reasoning_effort), kw, err))
            for (const auto& [k, v] : kw.members()) kwargs[k] = v;
    }
    // minimal is thinking off for a template without that level (serve/service.py minimal_off)
    if (kwargs.get_string("reasoning_effort") == "minimal") {
        kwargs.erase("reasoning_effort");
        kwargs["enable_thinking"] = false;
    }
    if (tools_out) *tools_out = tools;
    if (kwargs_out) *kwargs_out = kwargs;
    if (!encode(messages, tools, kwargs, prompt, err, plain)) return false;
    place_pages();
    return true;
}

bool Front::encode(const Json& messages, const Json& tools, const Json& kwargs, std::string& prompt, std::string& err,
                   std::vector<std::pair<size_t, size_t>>* plain) {
    if (qwen4_ || mistral5_) {
        // the frontend's level as the encoder takes it (serve/models effort_level): Qwen4's are xhigh, high, low
        std::string effort;
        if (const Json* e = kwargs.get("reasoning_effort")) {
            if (!e->is_string()) {
                err = "unknown reasoning effort " + e->dump() + ": use none, low, medium, high or max";
                return false;
            }
            const std::string lv = e->str();
            effort = mistral5_ ? mistral5_effort(lv) : lv == "max" || lv == "xhigh" ? "xhigh" : lv == "high" || lv == "medium" ? "high" : lv;
        }
        const Json et = kwargs.get("enable_thinking") ? *kwargs.get("enable_thinking") : Json();
        const bool preserve = kwargs.get("preserve_reasoning") ? kwargs.get_bool("preserve_reasoning", true) : true;
        const Json schema = kwargs.get("json_schema") ? *kwargs.get("json_schema") : Json();
        Rendered r;
        if (mistral5_ ? !mistral5_render(messages, tools, et, effort, preserve, schema, r, err)
                      : !qwen4_render(messages, tools, true, et, effort, preserve, r, err))
            return false;
        prompt = std::move(r.text);
        if (plain) *plain = std::move(r.plain);
        return true;
    }
    // what the messages and tools quote of the special tokens stays text (Qwen4's encoder marks its own)
    Json marked = messages, marked_tools = tools;
    const bool any = literals_.mark(marked, marked_tools);
    Json vars = Json::object();
    vars["messages"] = std::move(marked);
    vars["tools"] = std::move(marked_tools);
    vars["add_generation_prompt"] = true;
    vars["bos_token"] = bos_text_;
    vars["eos_token"] = eos_text_;
    for (const auto& [k, v] : kwargs.members()) vars[k] = v;
    if (!tmpl_.render(vars, prompt, err)) return false;
    std::vector<std::pair<size_t, size_t>> spans;
    if (any) literals_.unmark(prompt, spans);
    if (plain) *plain = std::move(spans);
    return true;
}

// off for a request that turns it off (serve/service_prompt.py thinking_on), but on Mistral 5, where off is the lowest
// level and the model still opens a block: there only a forced call's opening at the prompt's end leaves it no place
bool Front::thinking_on(const Json& kwargs, const std::string& force) const {
    const Json* on = kwargs.get("enable_thinking");
    const bool off = on && on->is_bool() && !on->as_bool();
    return mistral5_ ? !off || force.empty() : (thinks_ || qwen4_) && !off;
}

void Front::apply_template(http::Response& res, const Json& body) {
    std::string prompt, err;
    Json images;   // their markers render; the images themselves are not read
    if (!render(body, prompt, err, nullptr, nullptr, nullptr, &images, false, true)) return error_reply(res, 400, err);
    Json out = Json::object();
    out["prompt"] = prompt;
    json_reply(res, 200, out);
}

void Front::completions(const http::Request& req, http::Response& res, const Json& body_in) {
    (void) req;
    const Json body = with_defaults(body_in, cfg_.sampling_defaults);
    const Json* p = body.get("prompt");
    if (!p || !p->is_string()) return error_reply(res, 400, "prompt must be a string");
    if (std::string lerr; !ensure_engine(lerr)) return error_reply(res, 503, lerr, "server_error");
    GenRequest g;
    g.text = p->str();
    int64_t want = 0;
    if (std::string merr; !checked_max_tokens(body, {"max_tokens", "max_completion_tokens"}, want, merr)) return error_reply(res, 400, merr);
    g.clip = want <= 0;
    g.max_new = want > 0 ? want : ctx_.load();
    // sampling keys as the Python front sends them (serve/engine/process.py sampling_keys)
    sampling_keys(body, g.keys);
    StopMatcher stops;
    stops.stops = stop_list(body);
    const bool stream = body.get_bool("stream", false);
    const std::string id = random_id("cmpl-");
    const int64_t created = now_s();
    std::string text, finish = "length";
    int64_t prompt_tokens = 0, generated = 0;
    Detokenizer detok(vocab_);
    bool stopped_by_text = false, client_gone = false;
    const auto chunk = [&](const std::string& piece, const char* fin) {
        Json c = Json::object();
        c["id"] = id;
        c["object"] = "text_completion";
        c["created"] = created;
        c["model"] = cfg_.alias;
        Json ch = Json::object();
        ch["index"] = 0;
        ch["text"] = piece;
        ch["logprobs"] = Json();
        ch["finish_reason"] = fin ? Json(fin) : Json();
        c["choices"] = Json::array();
        c["choices"].push_back(ch);
        return c;
    };
    KeepAlive ka;
    LaneHold lane(*this, g.text, [&] { return still_waiting(res, stream, {}, ka); });
    if (lane.gone()) return;
    const auto fail = [&](int status, const std::string& message, const char* type) {
        if (!res.streaming()) return error_reply(res, status, message, type);
        Json e = Json::object();
        e["error"] = Json::object();
        e["error"]["message"] = message;
        e["error"]["type"] = type;
        res.sse_data(e.dump());
        res.sse_data("[DONE]");
    };
    if (!engine_.alive()) return fail(503, "the engine stopped; the next request loads it again", "server_error");
    begin_live(lane.id, "completions", want);
    Json live_t;
    const auto live_end = [&] { end_live(lane.id, live_t); };
    ScopeExit<decltype(live_end)> live_guard{live_end};
    if (stream && !res.streaming() && !res.sse_begin()) return;
    GenDone done;
    std::string err;
    bool err_request = false;
    bool eos = false;
    const bool ok = run_gen(lane.id, g, [&](const GenEvent& e) {
        if (e.kind == GenEvent::Kind::Counted) prompt_tokens = e.a;
        if (e.kind == GenEvent::Kind::Heartbeat) {
            if (res.client_gone() || (stream && ka.due() && !res.sse_comment("keep-alive"))) {
                client_gone = true;
                return false;
            }
            if (stream && ka.due()) ka.wrote();
            return true;
        }
        if (e.kind != GenEvent::Kind::Token) return true;
        if (std::find(eos_ids_.begin(), eos_ids_.end(), (int32_t) e.a) != eos_ids_.end()) {   // not part of the reply
            finish = "stop";
            eos = true;
            return false;
        }
        ++generated;
        bool hit = false;
        const std::string piece = stops.feed(detok.push((int32_t) e.a), hit);
        if (stream && !piece.empty()) {
            if (!res.sse_data(chunk(piece, nullptr).dump())) {
                client_gone = true;
                return false;
            }
            ka.wrote();
        }
        text += piece;
        if (hit) {
            finish = "stop";
            stopped_by_text = true;
            return false;
        }
        return true;
    }, done, err, err_request);
    if (client_gone) return;
    if (ok && engine_end_error(done.finish)) err = engine_end_error(done.finish);
    if (const auto refusal = ContextRefusal::of(err)) err = refusal->text();
    if (!ok || engine_end_error(done.finish)) return fail(err_request ? 400 : 500, err, err_request ? "invalid_request_error" : "server_error");
    if (!stopped_by_text && (finish != "stop" || eos)) {   // the run's own end, or its end token: what is held is text
        const std::string rest = stops.flush();
        if (stream && !rest.empty()) res.sse_data(chunk(rest, nullptr).dump());
        text += rest;
        if (!eos) finish = done.finish == "stop" ? "stop" : "length";
    }
    if (prompt_tokens == 0) prompt_tokens = done.prompt;
    live_t = timings_of(done, prompt_tokens, generated);
    Json usage = Json::object();
    usage["prompt_tokens"] = prompt_tokens;
    usage["completion_tokens"] = generated;
    usage["total_tokens"] = prompt_tokens + generated;
    if (stream) {
        Json last = chunk("", finish.c_str());
        last["usage"] = usage;
        res.sse_data(last.dump());
        res.sse_data("[DONE]");
        return;
    }
    Json out = chunk(text, finish.c_str());
    out["usage"] = usage;
    json_reply(res, 200, out);
}

// ---- the run every chat API shares (serve/service.py generate): the solo engine's passes over one reply, the
// thinking's budget, a forced call, stop strings and logprobs; each API reads its request into a ChatJob and shapes
// what the run produces through a ChatSink

struct Front::ChatJob {
    const char* api = "openai";       // the live request's API (/slots)
    std::string prompt;               // the rendered prompt and its plain spans
    std::vector<std::pair<size_t, size_t>> plain;
    int64_t hold = -1;                // the byte where the pages read again for this turn alone begin (GenRequest::hold)
    SideAsk side;                     // found pages to read alone first (found.key 0: none)
    std::vector<std::string> images;  // the images' bytes, in prompt order
    Json tools;                       // as the template took them (the parser reads calls against them)
    bool thinking = false;            // the reply opens in the thinking
    std::string force;                // a forced call's opening (serve/frontend.py forced_call)
    Json spec;                        // the grammar (null: none)
    int64_t want = -1;                // the reply's cap (<= 0: the context's room)
    std::vector<std::pair<std::string, std::string>> keys;   // sampling and logit_bias as the engine reads them
    int top_lp = -1;                  // logprobs' alternatives (-1: no logprobs)
    std::vector<std::string> stops;
    bool explicit_budget = false;     // the request named a thinking budget
    int64_t req_budget = 0;
    bool stream_tools = false;        // a call's pieces as they are written, not the whole call alone
    std::string id, client_id, session;   // the response id, the client's x-client-request-id, the conversation (answer now)
};

struct Front::ChatSink {
    std::function<bool()> waiting;                        // asked now and then until the reply starts; false: the client is gone
    std::function<bool(int64_t)> begin;                   // the reply starts, the prompt counted (a stream's head); false: the client is gone
    std::function<void(const Event&)> event;              // what the parser read, stop strings applied
    std::function<void(std::vector<LpChannels::Item>)> lp;   // logprobs entries, before the events of their token
    std::function<bool()> ping;                           // a heartbeat while the engine is quiet; false: the client is gone
    bool gone = false;                                    // set by the sink when a write failed
};

struct Front::ChatOutcome {
    bool ok = true, started = false, gone = false, err_request = false;
    int status = 0;                   // an error before the reply started: its HTTP status
    std::string err;
    std::optional<ContextRefusal> refusal;   // the request does not fit the context (err says so in plain words)
    std::string finish = "length";    // stop or length
    std::string stop_matched;         // the stop string that ended the answer
    int64_t prompt_tokens = 0, generated = 0;
    int64_t reasoning_tokens = 0;   // the reply's tokens inside its thinking
    GenDone done;
    Json timings;
};

Front::ChatOutcome Front::run_chat(ChatJob& job, ChatSink& sink) {
    ChatOutcome o;
    const auto fail = [&](int status, const std::string& e) {
        o.ok = false;
        o.status = status;
        o.err = e;
        o.err_request = status == 400;
        return o;
    };
    std::string err;
    // the ids of a text of `n` before byte `hold` of it; -1 for none
    const auto held_ids = [&](const std::string& text, const std::vector<std::pair<size_t, size_t>>& plain, int64_t hold, size_t n) -> int64_t {
        if (hold <= 0 || hold >= (int64_t) text.size()) return -1;
        std::vector<std::pair<size_t, size_t>> after;
        for (const auto& [a, b] : plain)
            if ((int64_t) b > hold) after.emplace_back((int64_t) a > hold ? a - (size_t) hold : 0, b - (size_t) hold);
        std::vector<int32_t> tail;
        std::string e;
        return vocab_.encode_spans(std::string_view(text).substr((size_t) hold), after, tail, e) && tail.size() < n
                   ? (int64_t) (n - tail.size()) : -1;
    };
    GenRequest g;
    g.text = job.prompt;
    g.plain = job.plain;
    g.hold = job.hold;
    g.clip = job.want <= 0;
    g.max_new = job.want > 0 ? job.want : ctx_.load();
    g.keys = job.keys;
    if (!job.spec.is_null()) g.keys.emplace_back("grammar", grammar_key(job.spec));
    if (job.top_lp >= 0) g.keys.emplace_back("logprobs", std::to_string(job.top_lp));
    StopMatcher stops;
    stops.stops = job.stops;
    const bool thinking = job.thinking;
    std::string& force = job.force;
    const Json& spec = job.spec;
    const bool has_tools = job.tools.is_array() && !job.tools.empty();
    std::unique_ptr<OutputParser> parser_owner;
    if (mistral5_) parser_owner = std::make_unique<Mistral5Parser>(job.stream_tools);
    else if (qwen4_) parser_owner = std::make_unique<QwenParser>(thinking, job.tools, job.stream_tools, false, false);
    else parser_owner = std::make_unique<DecoderParser>(thinking, has_tools, job.stream_tools, llama_);
    OutputParser& parser = *parser_owner;
    LpChannels lpc;
    lpc.thinking = thinking;
    const auto lp_add = [&](std::vector<LpChannels::Item> items) {
        if (!items.empty()) sink.lp(std::move(items));
    };
    bool stop_hit = false;
    const auto cut = [&](std::vector<Event> evs) {   // (serve/service.py cut)
        std::vector<Event> out;
        for (Event& ev : evs) {
            if (stop_hit) break;
            if (ev.kind == Event::Kind::Content) {
                if (ev.text.empty()) continue;
                bool hit = false;
                ev.text = stops.feed(ev.text, hit);   // stop strings end the answer's text only
                if (hit) {
                    stop_hit = true;
                    o.stop_matched = stops.matched;
                }
                if (ev.text.empty()) continue;
            } else {   // a stop string does not span a tool call or thinking: what it held is text
                Event held;
                held.kind = Event::Kind::Content;
                held.text = stops.flush();
                if (!held.text.empty()) out.push_back(std::move(held));
                if (ev.kind == Event::Kind::Reasoning && ev.text.empty()) continue;
            }
            out.push_back(std::move(ev));
        }
        return out;
    };
    const auto on_events = [&](const std::vector<Event>& evs) {
        for (const Event& ev : evs) sink.event(ev);
    };
    // the parser fed text the server wrote (no entry of its own)
    const auto feed_server = [&](const std::string& text) {
        const bool r0 = parser.reasoning();
        std::vector<Event> evs = cut(parser.feed(text));
        if (job.top_lp >= 0) lp_add(lpc.token(nullptr, r0, parser.reasoning(), evs));
        return evs;
    };
    // the live request, for answer now (serve/live.py): queued until it has the engine
    auto live = std::make_shared<LiveReq>();
    live->id = job.id;
    live->client_id = job.client_id;
    live->session = job.session;
    live->thinking = thinking;
    const auto set_state = [&](const char* st) {
        std::lock_guard<std::mutex> lk(reqs_mu_);
        live->state = st;
    };
    if (!job.id.empty()) {
        std::lock_guard<std::mutex> lk(reqs_mu_);
        live->seq = ++reqs_seq_;
        reqs_[job.id] = live;
    }
    {
        std::lock_guard<std::mutex> lk(live_mu_);
        last_request_at_ = now_f();   // the idle unload counts from a request's start too
    }
    const auto unregister = [&] {
        if (job.id.empty()) return;
        std::lock_guard<std::mutex> lk(reqs_mu_);
        reqs_.erase(job.id);
        for (const std::string& key : {job.id, job.client_id}) {
            if (key.empty()) continue;
            finished_.erase(std::remove_if(finished_.begin(), finished_.end(), [&](const auto& f) { return f.first == key; }), finished_.end());
            finished_.emplace_back(key, job.id);
        }
        while (finished_.size() > 1024) finished_.erase(finished_.begin());
    };
    ScopeExit<decltype(unregister)> live_registered{unregister};
    if (std::string lerr; !ensure_engine(lerr)) return fail(503, lerr);
    LaneHold lane(*this, job.prompt, sink.waiting);
    if (lane.gone()) {
        o.gone = true;
        return o;
    }
    if (!engine_.alive()) return fail(503, "the engine stopped; the next request loads it again");
    set_state("prompt");
    begin_live(lane.id, job.api, job.want);
    Json live_t;
    const auto live_end = [&] { end_live(lane.id, live_t); };
    ScopeExit<decltype(live_end)> live_guard{live_end};
    std::string embeddings;   // the images' rows for this request, deleted with it
    const auto drop_embeddings = [&] {
        std::error_code ec;
        if (!embeddings.empty()) std::filesystem::remove(embeddings, ec);
    };
    ScopeExit<decltype(drop_embeddings)> embeddings_guard{drop_embeddings};
    if (job.side.found.key && job.force.empty() && job.images.empty()) {
        if (!read_aside(job.side, job.prompt, job.plain, job.want, sink.waiting, live->answer_now)) {
            o.gone = true;
            return o;
        }
        // the prompt with the note, rendered as every later request renders it
        if (const auto note = recall_.kept_note(job.side.found.key); note && !note->empty()) {
            std::string prompt, e2;
            std::vector<std::pair<size_t, size_t>> plain;
            int64_t hold = -1;
            if (!render_messages(job.side.messages, job.side.tools, job.side.kwargs, prompt, e2, nullptr, nullptr, &plain, &hold))
                return fail(400, e2);
            g.text = job.prompt = std::move(prompt);
            g.plain = job.plain = std::move(plain);
            g.hold = job.hold = hold;
        }
    }
    if (!job.images.empty()) {   // the prompt as ids: each image's pad as many pads as it has tokens (serve/service.py _expand_images)
        std::vector<int32_t> ids, pad, start, literal;
        std::string e2;
        const char* const pad_text = mistral5_ ? kMistral5Image : "<|image_pad|>";
        if (!vocab_.encode_spans(job.prompt, job.plain, ids, e2) || !vocab_.encode(pad_text, true, pad, e2) ||
            !vocab_.encode("<|vision_start|>", true, start, e2) || !vocab_.encode(pad_text, false, literal, e2) || pad.size() != 1)
            return fail(500, "the prompt could not be tokenized: " + e2);
        std::vector<int64_t> counts;
        bool fault = false;
        if (!vision_.encode(engine_, job.images, embeddings, counts, err, fault)) return fail(fault ? 400 : 500, err);
        std::vector<int32_t> out;
        size_t k = 0;
        const int64_t held = held_ids(job.prompt, job.plain, job.hold, ids.size());
        g.hold = -1;
        for (size_t j = 0; j < ids.size(); ++j) {
            if ((int64_t) j == held) g.hold = (int64_t) out.size();
            // (Mistral 5 writes no start before a picture: each pad outside the data is one)
            if (ids[j] == pad[0] && (mistral5_ || (j > 0 && start.size() == 1 && ids[j - 1] == start[0]))) {
                if (k == counts.size()) return fail(400, "the prompt and its images do not match");
                out.insert(out.end(), (size_t) counts[k++], pad[0]);
            } else if (ids[j] == pad[0]) {
                out.insert(out.end(), literal.begin(), literal.end());
            } else {
                out.push_back(ids[j]);
            }
        }
        if (k != counts.size()) return fail(400, "the prompt and its images do not match");
        g.use_text = false;
        g.ids = std::move(out);
        g.embeddings = embeddings;
    }
    // a forced call with thinking off: the prompt ends with its opening; with a grammar the engine is told where the
    // prompt ends (gprompt)
    std::string force_events;
    if (!force.empty() && !thinking) {
        force_events = force;
        if (!spec.is_null()) {
            std::vector<int32_t> ids, tail;
            std::string e2;
            const bool tok_ok = g.use_text ? vocab_.encode_spans(g.text + force, g.plain, ids, e2) : (ids = g.ids, true);
            if (!tok_ok || !vocab_.encode(force, true, tail, e2)) return fail(500, "the prompt could not be tokenized: " + e2);
            if (!g.use_text) ids.insert(ids.end(), tail.begin(), tail.end());
            const int64_t gp = (int64_t) ids.size() - (int64_t) tail.size();
            if (gp > 0 && gp < (int64_t) ids.size()) g.keys.emplace_back("gprompt", std::to_string(gp));
            if (g.use_text) g.hold = held_ids(g.text + force, g.plain, g.hold, ids.size());
            g.use_text = false;
            g.ids = std::move(ids);
        } else if (g.use_text) {
            g.text += force;
        } else {
            std::vector<int32_t> tail;
            std::string e2;
            vocab_.encode(force, true, tail, e2);
            g.ids.insert(g.ids.end(), tail.begin(), tail.end());
        }
        force.clear();
    }
    if (!g.use_text) {   // counted here, so its cap is settled here (serve/prompt.py settle); a text's is the engine's to settle
        const int64_t n = (int64_t) g.ids.size(), room = ctx_.load() - kContextSlack - n;
        if (job.want > 0 ? job.want > room : room < 1) {
            o.refusal = ContextRefusal{n, std::max<int64_t>(job.want, 0), ctx_.load(), {}};
            return fail(400, o.refusal->text());
        }
        g.clip = false;
        g.max_new = job.want > 0 ? job.want : room;
    }
    // the reply starts once the engine has counted the prompt (serve/prompt.py primed): a prompt over the context is
    // an error before a stream's head goes out
    bool begun = false;
    const auto ensure_begun = [&](int64_t counted) {
        if (begun) return !sink.gone;
        begun = o.started = true;
        if (!sink.begin(counted)) {
            sink.gone = true;
            return false;
        }
        if (!force_events.empty()) on_events(feed_server(force_events));   // the parser reads the opening as the model's
        return !sink.gone;
    };
    Detokenizer detok(vocab_);
    int64_t& prompt_tokens = o.prompt_tokens;
    int64_t& generated = o.generated;   // the reply's tokens, the closes the server writes included
    std::string& finish = o.finish;
    GenDone& done = o.done;
    GenDone first_done;
    double decode_ms = 0;
    int64_t decoded = 0;
    bool have_first = false, err_request = false;
    // The thinking's budget (serve/service.py reasoning_budget, answer_budget): the request's, else the server's, and
    // limited so the answer keeps its room; the wrap-up written at the limit comes out of the thinking's share.
    const std::string close_text = mistral5_ ? kMistral5ThinkEnd : qwen4_ ? "</think>" : thinks_ ? "\n</think>\n\n" : "";
    const std::string wrap_text = qwen4_ ? "\n\nI have thought about this long enough; time to give my answer.</think>" : "";
    const bool explicit_budget = job.explicit_budget;
    const int64_t req_budget = job.req_budget;
    const auto tokens_of = [&](const std::string& t) {
        std::vector<int32_t> ids;
        std::string e2;
        vocab_.encode(t, true, ids, e2);
        return ids;
    };
    const int64_t wrap_cost = wrap_text.empty() ? 0 : (int64_t) tokens_of(wrap_text).size();
    const auto reserve_of = [&](int64_t cap) -> int64_t {
        if (cfg_.answer_room < 0) return cap < 32 ? 0 : std::min(std::max<int64_t>(512, cap / 4), cap / 2);
        if (cfg_.answer_room > 0) return std::min<int64_t>(cfg_.answer_room, cap - 1);
        return 0;
    };
    const auto wrap_fits = [&](int64_t cap) { return cap - reserve_of(cap) - wrap_cost >= 1; };
    const auto budget_for = [&](int64_t cap) -> int64_t {
        int64_t b = explicit_budget ? (req_budget > 0 ? req_budget : 0) : (cfg_.reasoning_budget_tokens > 0 ? cfg_.reasoning_budget_tokens : 0);
        const int64_t reserve = reserve_of(cap);
        if (!reserve || (explicit_budget && req_budget <= 0)) return b;
        int64_t room = cap - reserve;
        if (wrap_fits(cap)) room -= wrap_cost;
        if (b == 0 || b > room) b = std::max<int64_t>(1, room);
        return b;
    };
    int64_t max_new = g.max_new, budget = 0, thought = 0, run_n = 0, reply_at = -1;
    std::string tail2;   // the last characters written (the newlines before a forced call)
    int32_t run_id = -1;
    bool budget_ready = false, closed_early = false;
    std::vector<int32_t> prompt_ids, reply;   // the prompt as ids (once a pass continues the reply), and the reply so far
    GenRequest pass = g;
    bool ok = true;
    // a prompt of ids is counted already (the engine says PT only for text): the reply starts now
    if (!g.use_text && !ensure_begun((int64_t) g.ids.size())) {
        o.gone = true;
        return o;
    }
    while (true) {
        if (thinking && !budget_ready && !pass.clip) {
            budget = budget_for(max_new);
            budget_ready = true;
        }
        int64_t cap = max_new - generated;
        bool capped = budget > 0 && parser.reasoning() && budget - thought < cap;
        if (capped) cap = std::max<int64_t>(1, budget - thought);
        pass.max_new = cap;
        const int64_t n_pass0 = generated;
        bool wrap = false, looped = false, ended_thinking = false, resumed = false, broke = false, opens = false, asked = false;
        ok = run_gen(lane.id, pass, [&](const GenEvent& e) {
            if (e.kind == GenEvent::Kind::Counted) {
                if (prompt_tokens == 0) prompt_tokens = e.a;
                if (!ensure_begun(prompt_tokens)) return false;
                if (pass.clip && e.b > 0 && e.b < cap) {   // the context's room cuts the pass's cap and the reply's
                    max_new = std::min(max_new, n_pass0 + e.b);
                    cap = e.b;
                }
                if (thinking && !budget_ready) {
                    budget = budget_for(max_new);
                    budget_ready = true;
                    capped = budget > 0 && parser.reasoning() && budget - thought >= cap;   // the pass ends on the budget
                }
                return true;
            }
            if (e.kind == GenEvent::Kind::Heartbeat) {
                if (!(begun ? sink.ping() : sink.waiting())) sink.gone = true;
                return !sink.gone;
            }
            if (e.kind != GenEvent::Kind::Token) return true;
            if (!ensure_begun(prompt_tokens)) return false;
            const int32_t t = (int32_t) e.a;
            ++generated;
            if (std::find(eos_ids_.begin(), eos_ids_.end(), t) != eos_ids_.end()) {
                if (parser.reasoning() && !closed_early && !parser.holding() && !detok.pending()) {
                    --generated;   // the end token is not part of the reply: the turn ended inside the thinking
                    ended_thinking = broke = true;
                    return false;
                }
                finish = "stop";
                broke = true;
                return false;
            }
            reply.push_back(t);
            if (parser.reasoning()) {
                run_n = t == run_id ? run_n + 1 : 1;
                run_id = t;
                ++o.reasoning_tokens;
            } else {
                run_n = 0;
            }
            const std::string piece = detok.push(t);
            tail2 = tail2 + piece;
            if (tail2.size() > 2) tail2 = tail2.substr(tail2.size() - 2);
            const bool r0 = parser.reasoning();
            const std::vector<Event> evs = cut(parser.feed(piece));
            if (job.top_lp >= 0) {
                const Json entry = e.has_logprob ? lp_entry(vocab_, t, e.logprob, e.top) : Json();
                lp_add(lpc.token(e.has_logprob ? &entry : nullptr, r0, parser.reasoning(), evs));
            }
            const bool calls_now = std::any_of(evs.begin(), evs.end(), [](const Event& v) { return v.kind == Event::Kind::ToolStart || v.kind == Event::Kind::ToolCall; });
            on_events(evs);
            if (stop_hit) {
                finish = "stop";
                broke = true;
                return false;
            }
            if (!force.empty()) {   // thinking on: the call opens at the first clean point after the thinking
                if (calls_now) force.clear();   // the model writes a call of its own
                else if (!parser.reasoning() && !parser.holding() && !detok.pending()) {
                    opens = broke = true;
                    return false;
                }
            }
            set_state(parser.reasoning() ? "thinking" : "answering");
            if (live->answer_now.load() && parser.reasoning() && !parser.holding() && !detok.pending()) {   // the client's answer now
                wrap = asked = broke = true;
                return false;
            }
            if (cfg_.thinking_loop_tokens > 0 && run_n >= cfg_.thinking_loop_tokens && parser.reasoning() && !parser.holding() && !detok.pending()) {
                wrap = looped = broke = true;
                return false;
            }
            if (budget > 0 && parser.reasoning()) {
                ++thought;
                if (thought >= budget && !parser.holding() && !detok.pending() && !(capped && generated - n_pass0 >= cap)) {
                    wrap = broke = true;
                    return false;
                }
            }
            return !sink.gone;
        }, done, err, err_request);
        if (ok && engine_end_error(done.finish)) {   // the engine ended the request itself
            ok = false;
            err = engine_end_error(done.finish);
            err_request = false;
            std::fprintf(stderr, "[server] error: engine reported %s\n", err.c_str());
        }
        if (!ok) break;
        if (!have_first) {
            first_done = done;
            have_first = true;
        }
        decode_ms += done.decode_ms;
        decoded += done.generated;
        if (sink.gone) break;
        const bool drained = !broke;
        if (drained && capped && generated - n_pass0 >= cap && generated < max_new) {
            if (parser.reasoning() && thought >= budget && !parser.holding() && !detok.pending()) wrap = true;   // the budget's last token
            else resumed = true;   // a split tag or character
        }
        if (!(wrap || ended_thinking || resumed || opens)) {
            if (drained && finish != "stop") finish = done.finish == "stop" ? "stop" : "length";
            break;
        }
        // close the thinking (or go on) and continue: the next pass extends this prompt, so the engine keeps its prefix
        std::vector<int32_t> extra;
        const bool forced_here = !force.empty() && (ended_thinking || wrap);
        const int64_t reply_before = (int64_t) reply.size();
        if (ended_thinking) {
            closed_early = true;
            extra = tokens_of(close_text + force);
            force.clear();
            if (max_new - generated - (int64_t) extra.size() < 1) {
                finish = "stop";
                break;
            }
            std::printf("[server] the model ended while thinking, closing it for an answer\n");
        } else if (wrap) {
            budget = 0;
            const std::string close = looped || asked || wrap_text.empty() ? close_text : wrap_text;
            extra = tokens_of(close + force);
            if (close != close_text && (max_new - generated - (int64_t) extra.size() < 1 || !wrap_fits(max_new))) extra = tokens_of(close_text + force);
            force.clear();
            if (max_new - generated - (int64_t) extra.size() < 1) break;   // no room to answer: length
            if (asked) std::printf("[server] answer now: closing the thinking after %lld tokens\n", (long long) o.reasoning_tokens);
            else if (looped) std::printf("[server] thinking repeated one token %lld times, ending it\n", (long long) run_n);
            else std::printf("[server] thinking budget reached (%lld tokens), wrapping up\n", (long long) thought);
        } else if (opens) {   // the thinking closed itself: the call opens after the blank line the template puts there
            const int64_t blank = mistral5_ ? 0 : 2;   // (Mistral 5's puts none)
            size_t nl = 0;
            while (nl < tail2.size() && tail2[tail2.size() - 1 - nl] == '\n') ++nl;
            extra = tokens_of(std::string((size_t) std::max<int64_t>(0, blank - (int64_t) nl), '\n') + force);
            force.clear();
            if (max_new - generated - (int64_t) extra.size() < 1) break;   // no room for the call: length
        }
        std::fflush(stdout);
        for (const int32_t t : extra) {
            ++generated;
            reply.push_back(t);
            if (parser.reasoning()) ++o.reasoning_tokens;   // the close the server writes counts as thinking until it closes
            on_events(feed_server(detok.push(t)));
        }
        if (stop_hit) {
            finish = "stop";
            break;
        }
        // the thinking was closed for the model, which opens its own on Mistral 5: it may not open another
        if (mistral5_ && (ended_thinking || wrap)) ban_tokens(tokens_of(kMistral5Think), engine_.info(), g.keys);
        if (prompt_ids.empty()) {
            std::string e2;
            if (g.use_text) {
                if (!vocab_.encode_spans(g.text, g.plain, prompt_ids, e2)) {
                    ok = false;
                    err = "the prompt could not be tokenized: " + e2;
                    break;
                }
            } else {
                prompt_ids = g.ids;
            }
        }
        if (reply_at < 0) reply_at = (int64_t) prompt_ids.size();
        pass = g;
        pass.hold = -1;   // the first pass left its checkpoint
        pass.use_text = false;
        pass.clip = false;
        pass.ids = prompt_ids;
        pass.ids.insert(pass.ids.end(), reply.begin(), reply.end());
        pass.keys.emplace_back("reply", std::to_string(reply_at));   // no turn checkpoint inside this reply
        if (!spec.is_null() && (opens || forced_here)) {   // the grammar starts after the reply so far
            const int64_t gp = (int64_t) prompt_ids.size() + reply_before;
            pass.keys.erase(std::remove_if(pass.keys.begin(), pass.keys.end(), [](const auto& k) { return k.first == "gprompt"; }), pass.keys.end());
            if (gp > 0 && gp < (int64_t) pass.ids.size()) pass.keys.emplace_back("gprompt", std::to_string(gp));
        }
    }
    if (have_first) {   // the request's figures: the first pass read the prompt, every pass decoded
        const GenDone last = done;
        done = first_done;
        done.decode_ms = decode_ms;
        done.generated = decoded;
        done.finish = last.finish;
    }
    if (!ok && !sink.gone) {
        o.ok = false;
        o.refusal = ContextRefusal::of(err);
        o.err = o.refusal ? o.refusal->text() : err;
        o.err_request = err_request;
        return o;
    }
    if (!sink.gone && !ensure_begun(prompt_tokens ? prompt_tokens : done.prompt)) sink.gone = true;
    if (sink.gone) {
        o.gone = true;
        return o;
    }
    if (!stop_hit) {
        const std::vector<Event> last_evs = cut(parser.finish());
        if (stop_hit) {   // the stop string was in what the parser still held
            finish = "stop";
            lpc.pending.clear();
        }
        if (job.top_lp >= 0) lp_add(lpc.finish(last_evs));
        on_events(last_evs);
        if (!stop_hit) {
            Event rest;
            rest.kind = Event::Kind::Content;
            rest.text = stops.flush();
            if (!rest.text.empty()) sink.event(rest);
        }
    }
    if (prompt_tokens == 0) prompt_tokens = done.prompt;
    o.timings = timings_of(done, prompt_tokens, generated);
    live_t = o.timings;
    return o;
}

namespace {

// the reasoning budget a request names (serve/service.py reasoning_budget): the first of these keys that is set, else
// thinking.budget_tokens
void request_budget(const Json& body, bool& explicit_budget, int64_t& req_budget) {
    explicit_budget = false;
    req_budget = 0;
    for (const char* k : {"reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget"})
        if (const Json* v = body.get(k); v && !v->is_null() && !explicit_budget) {
            explicit_budget = true;
            req_budget = v->is_number() ? v->as_int() : 0;
        }
    if (!explicit_budget)
        if (const Json* th = body.get("thinking"); th && th->is_object() && th->get("budget_tokens") && !th->get("budget_tokens")->is_null()) {
            explicit_budget = true;
            req_budget = th->get_int("budget_tokens");
        }
}

}  // namespace

void Front::chat(const http::Request& req, http::Response& res, const Json& body_in) {
    const Json body = with_defaults(body_in, cfg_.sampling_defaults);
    if (const Json* n = body.get("n"); n && !n->is_null() && !(n->is_int() && n->as_int() == 1)) return error_reply(res, 400, "n: only 1 choice per request");
    int64_t want_checked = 0;
    if (std::string merr; !checked_max_tokens(body, {"max_completion_tokens", "max_tokens"}, want_checked, merr)) return error_reply(res, 400, merr);
    std::string err;
    ChatJob job;
    job.api = "openai";
    Json kwargs, image_parts;
    // tool_choice (serve/frontend.py forced_call): none offers no tools, required or a named tool opens the call
    std::string tc_kind, tc_name;
    if (!tool_choice_of(body.get("tool_choice"), tc_kind, tc_name, err)) return error_reply(res, 400, err);
    Json body_r = body;
    if (tc_kind == "none") body_r.erase("tools");
    if (!render(body_r, job.prompt, err, &job.tools, &kwargs, &job.plain, &image_parts, false, false, &job.hold, &job.side))
        return error_reply(res, 400, err);
    if (!forced_opening(tc_kind, tc_name, job.tools, mistral5_, qwen4_, llama_, job.force, err)) return error_reply(res, 400, err);
    // the grammar the engine enforces: tools and JSON formats, on by default (serve/api/grammar.py)
    bool json_format = false;
    if (!check_format(body.get("response_format"), json_format, err)) return error_reply(res, 400, err);
    job.spec = grammar_spec(cfg_.grammar, job.tools, body.get("tool_choice"), body.get("tools"), body.get("response_format"));
    if (json_format && grammar_spec(cfg_.grammar, Json(), nullptr, nullptr, body.get("response_format")).is_null())   // structured.py unenforced
        return error_reply(res, 400, "response_format asks for JSON, which needs the grammar (the server option grammar, or strict: true)");
    if (json_format) job.side = {};
    job.thinking = thinking_on(kwargs, job.force);
    if (!job.spec.is_null() && !job.thinking && qwen4_) job.spec["think"] = false;   // thinking off: the grammar never opens a think block
    for (const Json& part : image_parts.items()) {
        std::string bytes;
        if (!vision_.read(part, bytes, err, remote_reason(req).empty())) return error_reply(res, 400, err);
        job.images.push_back(std::move(bytes));
    }
    if (!logprobs_of(body, job.top_lp, err)) return error_reply(res, 400, err);   // before the load, as serve/handler.py checks it
    if (std::string lerr; !ensure_engine(lerr)) return error_reply(res, 503, lerr, "server_error");
    const bool stream = job.stream_tools = body.get_bool("stream", false);
    bool include_usage = false;
    if (const Json* so = body.get("stream_options"); so && so->is_object()) include_usage = stream && so->get_bool("include_usage", false);
    job.want = want_checked;   // the first non-zero of max_completion_tokens, max_tokens; 0: the rest of the context
    sampling_keys(body, job.keys);
    if (!logit_bias_key(body, engine_.info(), job.keys, err)) return error_reply(res, 400, err);
    job.stops = stop_list(body);
    request_budget(body, job.explicit_budget, job.req_budget);
    const std::string cid = "chatcmpl-" + new_call_id().substr(5);
    const int64_t created = now_s();
    job.id = cid;
    job.client_id = client_id_of(req);
    job.session = session_of(req, body);
    const http::Headers rid_header{{"X-Request-Id", cid}};   // a chat response names its request (answer now)
    // the entries not yet sent with a chunk, each riding the next one (serve/api/openai.py), and all of them
    std::vector<Json> lp_content, lp_reasoning, all_content, all_reasoning;
    std::map<int, std::vector<Json>> lp_tools, all_tools;
    const int top_lp = job.top_lp;
    const auto chunk = [&](Json delta, const char* finish) {
        Json c = Json::object();
        c["id"] = cid;
        c["object"] = "chat.completion.chunk";
        c["created"] = created;
        c["model"] = cfg_.alias;
        Json ch = Json::object();
        ch["index"] = 0;
        const bool has_content = delta.get("content") != nullptr;
        ch["delta"] = std::move(delta);
        ch["finish_reason"] = finish ? Json(finish) : Json();
        if (top_lp >= 0 && (!lp_content.empty() || !lp_reasoning.empty() || !lp_tools.empty() || has_content || finish)) {
            ch["logprobs"] = lp_part(lp_content, lp_reasoning, lp_tools);
            lp_content.clear();
            lp_reasoning.clear();
            lp_tools.clear();
        }
        c["choices"] = Json::array();
        c["choices"].push_back(ch);
        return c;
    };
    // what the reply builds up (non-stream), and the calls
    std::string content, reasoning;
    Json calls = Json::array();
    int ncalls = 0;
    std::vector<std::string> streamed, finished;
    ChatSink sink;
    KeepAlive ka;
    const auto send = [&](const Json& c) {
        if (stream && !res.sse_data(c.dump())) sink.gone = true;
        ka.wrote();
        return !sink.gone;
    };
    sink.waiting = [&] { return still_waiting(res, stream, rid_header, ka); };
    sink.begin = [&](int64_t) {
        if (!stream) return true;
        if (!res.streaming() && !res.sse_begin(rid_header)) return false;
        Json d = Json::object();
        d["role"] = "assistant";
        d["content"] = "";
        return send(chunk(d, nullptr));
    };
    sink.ping = [&] {
        if (res.client_gone()) return false;
        if (!stream || !ka.due()) return true;
        ka.wrote();
        return res.sse_comment("keep-alive");
    };
    sink.lp = [&](std::vector<LpChannels::Item> items) {
        for (auto& it : items) {
            if (it.channel == LpChannels::Content) {
                lp_content.push_back(it.entry);
                all_content.push_back(std::move(it.entry));
            } else if (it.channel == LpChannels::Reasoning) {
                lp_reasoning.push_back(it.entry);
                all_reasoning.push_back(std::move(it.entry));
            } else {
                lp_tools[it.index].push_back(it.entry);
                all_tools[it.index].push_back(std::move(it.entry));
            }
        }
    };
    sink.event = [&](const Event& ev) {
        Json d = Json::object();
        switch (ev.kind) {
        case Event::Kind::Reasoning:
            reasoning += ev.text;
            d["reasoning_content"] = ev.text;
            send(chunk(d, nullptr));
            break;
        case Event::Kind::Content:
            content += ev.text;
            d["content"] = ev.text;
            send(chunk(d, nullptr));
            break;
        case Event::Kind::ToolStart: {
            streamed.push_back(ev.call.id);
            Json tc = Json::object();
            tc["index"] = ncalls++;
            tc["id"] = ev.call.id;
            tc["type"] = "function";
            tc["function"] = Json::object();
            tc["function"]["name"] = ev.call.name;
            tc["function"]["arguments"] = "";
            d["tool_calls"] = Json::array();
            d["tool_calls"].push_back(tc);
            send(chunk(d, nullptr));
            break;
        }
        case Event::Kind::ToolArgs: {
            int idx = 0;
            for (size_t k = 0; k < streamed.size(); ++k)
                if (streamed[k] == ev.call.id) idx = (int) k;
            Json tc = Json::object();
            tc["index"] = idx;
            tc["function"] = Json::object();
            tc["function"]["arguments"] = ev.text;
            d["tool_calls"] = Json::array();
            d["tool_calls"].push_back(tc);
            send(chunk(d, nullptr));
            break;
        }
        case Event::Kind::ToolCall: {
            const bool was_streamed = std::find(streamed.begin(), streamed.end(), ev.call.id) != streamed.end();
            Json fn = Json::object();
            fn["name"] = ev.call.name;
            fn["arguments"] = ev.call.arguments.dump_py(false);
            Json tc = Json::object();
            tc["id"] = ev.call.id;
            tc["type"] = "function";
            tc["function"] = fn;
            calls.push_back(tc);
            if (was_streamed) {
                finished.push_back(ev.call.id);
                break;
            }
            Json st = Json::object();
            st["index"] = ncalls++;
            st["id"] = ev.call.id;
            st["type"] = "function";
            st["function"] = fn;
            d["tool_calls"] = Json::array();
            d["tool_calls"].push_back(st);
            send(chunk(d, nullptr));
            break;
        }
        }
    };
    const ChatOutcome o = run_chat(job, sink);
    if (!o.ok) {
        const int status = o.status ? o.status : o.err_request ? 400 : 500;
        const char* const type = status == 400 ? "invalid_request_error" : "server_error";
        if (res.streaming()) {
            Json e = Json::object();
            e["error"] = Json::object();
            e["error"]["message"] = o.err;
            e["error"]["type"] = type;
            res.sse_data(e.dump());
            res.sse_data("[DONE]");
            return;
        }
        return error_reply(res, status, o.err, type);
    }
    if (o.gone) return;
    // a call whose final event never came was cut off: not "tool_calls"
    bool whole = ncalls > 0;
    for (const auto& id : streamed) whole = whole && std::find(finished.begin(), finished.end(), id) != finished.end();
    const std::string fin = whole && o.finish == "stop" ? "tool_calls" : o.finish == "length" ? "length" : "stop";
    Json usage = Json::object();
    usage["prompt_tokens"] = o.prompt_tokens;
    usage["completion_tokens"] = o.generated;
    usage["total_tokens"] = o.prompt_tokens + o.generated;
    usage["prompt_tokens_details"] = Json::object();
    usage["prompt_tokens_details"]["cached_tokens"] = std::min<int64_t>(o.done.reused, o.prompt_tokens);
    usage["completion_tokens_details"] = Json::object();
    usage["completion_tokens_details"]["reasoning_tokens"] = o.reasoning_tokens;
    if (stream) {
        if (!lp_content.empty() || !lp_reasoning.empty() || !lp_tools.empty()) send(chunk(Json::object(), nullptr));   // held back by a stop string or the end
        Json last = chunk(Json::object(), fin.c_str());
        last["usage"] = include_usage ? Json() : usage;
        last["timings"] = o.timings;
        send(last);
        if (include_usage) {
            Json u = Json::object();
            u["id"] = cid;
            u["object"] = "chat.completion.chunk";
            u["created"] = created;
            u["model"] = cfg_.alias;
            u["choices"] = Json::array();
            u["usage"] = usage;
            send(u);
        }
        res.sse_data("[DONE]");
        return;
    }
    Json msg = Json::object();
    msg["role"] = "assistant";
    msg["content"] = content.empty() ? Json() : Json(content);
    if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
    if (!calls.empty()) msg["tool_calls"] = calls;
    Json out = Json::object();
    out["id"] = cid;
    out["object"] = "chat.completion";
    out["created"] = created;
    out["model"] = cfg_.alias;
    Json choice = Json::object();
    choice["index"] = 0;
    choice["message"] = msg;
    choice["finish_reason"] = fin;
    if (top_lp >= 0) choice["logprobs"] = lp_part(all_content, all_reasoning, all_tools);
    out["choices"] = Json::array();
    out["choices"].push_back(choice);
    out["usage"] = usage;
    out["timings"] = o.timings;
    json_reply(res, 200, out, rid_header);
}

// ---- Anthropic Messages (serve/handler.py _anthropic, serve/api/anthropic.py): the request read by
// anthropic_to_template, the shared run, its output as Messages events (streamed) or the message they build

void Front::messages(const http::Request& req, http::Response& res, const Json& body_in, bool count_only) {
    const Json body = with_defaults(body_in, cfg_.sampling_defaults);
    std::string err;
    ChatJob job;
    job.api = "anthropic";
    Json kwargs, image_parts;
    // tool_choice "any" or {"type": "tool", "name": N} opens the call; "none" offers no tools (serve/frontend.py forced_call)
    std::string tc_kind, tc_name;
    if (!tool_choice_of(body.get("tool_choice"), tc_kind, tc_name, err)) return error_reply(res, 400, err);
    Json body_r = body;
    if (tc_kind == "none") body_r.erase("tools");
    if (!render(body_r, job.prompt, err, &job.tools, &kwargs, &job.plain, &image_parts, true, false, &job.hold, &job.side))
        return error_reply(res, 400, err);
    if (!forced_opening(tc_kind, tc_name, job.tools, mistral5_, qwen4_, llama_, job.force, err)) return error_reply(res, 400, err);
    job.stops = stop_list(body);
    if (count_only) {   // Anthropic's token count: the rendered, tokenized prompt (serve/handler.py _count_tokens)
        std::vector<int32_t> ids;
        if (!vocab_.encode_spans(job.prompt, job.plain, ids, err)) return error_reply(res, 500, "the prompt could not be tokenized: " + err, "server_error");
        Json out = Json::object();
        out["input_tokens"] = (int64_t) ids.size();
        return json_reply(res, 200, out);
    }
    if (!checked_max_tokens(body, {"max_tokens"}, job.want, err)) return error_reply(res, 400, err);
    Json rf;   // structured outputs
    if (!anthropic_format(body, rf, err)) return error_reply(res, 400, err);
    if (!rf.is_null() && grammar_spec(cfg_.grammar, Json(), nullptr, nullptr, &rf).is_null())
        return error_reply(res, 400, "output_config.format json_schema asks for JSON, which needs the grammar (the server option grammar)");
    if (!rf.is_null()) job.side = {};
    job.spec = grammar_spec(cfg_.grammar, job.tools, body.get("tool_choice"), body.get("tools"), rf.is_null() ? nullptr : &rf);
    job.thinking = thinking_on(kwargs, job.force);
    if (!job.spec.is_null() && !job.thinking && qwen4_) job.spec["think"] = false;
    if (!logprobs_of(body, job.top_lp, err)) return error_reply(res, 400, err);   // Basalt's logprobs, as Chat Completions takes them
    for (const Json& part : image_parts.items()) {
        std::string bytes;
        if (!vision_.read(part, bytes, err, remote_reason(req).empty())) return error_reply(res, 400, err);
        job.images.push_back(std::move(bytes));
    }
    if (std::string lerr; !ensure_engine(lerr)) return error_reply(res, 503, lerr, "server_error");
    const bool stream = job.stream_tools = body.get_bool("stream", false);
    sampling_keys(body, job.keys);
    request_budget(body, job.explicit_budget, job.req_budget);
    const std::string mid = "msg_" + new_call_id().substr(5);
    const int top_lp = job.top_lp;
    job.id = mid;
    job.client_id = client_id_of(req);
    job.session = session_of(req, body);
    const http::Headers rid_header{{"X-Request-Id", mid}};

    // the message the events build (anthropic_collect), for a reply that is not streamed
    Json msg, blocks = Json::array();
    std::vector<Json> c_content, c_reasoning;
    std::map<int, std::vector<Json>> c_tools;
    bool c_lp = false;
    int tool_n = -1;
    std::vector<std::string> json_of;   // a tool_use block's input pieces, parsed when it closes
    ChatSink sink;
    KeepAlive ka;
    // one event: written to the stream, or taken into the message
    const auto emit = [&](const char* name, const Json& e) {
        if (stream) {
            if (!res.sse_data(e.dump(), name)) sink.gone = true;
            ka.wrote();
            return;
        }
        const std::string n = name;
        if (n == "content_block_start" && e.get("content_block")->get_string("type") == "tool_use") ++tool_n;
        if (const Json* lps = e.get("logprobs")) {
            c_lp = true;
            if (n == "message_delta") {
                if (const Json* c = lps->get("content"))
                    for (const Json& x : c->items()) c_content.push_back(x);
                if (const Json* r = lps->get("reasoning_content"))
                    for (const Json& x : r->items()) c_reasoning.push_back(x);
                if (const Json* t = lps->get("tool_calls"))
                    for (const Json& one : t->items())
                        for (const Json& x : one.get("content")->items()) c_tools[(int) one.get_int("index")].push_back(x);
            } else {
                const std::string dt = e.get("delta")->get_string("type");
                for (const Json& x : lps->items()) {
                    if (dt == "text_delta") c_content.push_back(x);
                    else if (dt == "thinking_delta") c_reasoning.push_back(x);
                    else c_tools[tool_n].push_back(x);
                }
            }
        }
        if (n == "message_start") {
            msg = *e.get("message");
        } else if (n == "content_block_start") {
            blocks.push_back(*e.get("content_block"));
            json_of.emplace_back();
        } else if (n == "content_block_delta") {
            const Json& d = *e.get("delta");
            Json& b = blocks.items().back();
            const std::string dt = d.get_string("type");
            if (dt == "text_delta") b["text"] = b.get_string("text") + d.get_string("text");
            else if (dt == "thinking_delta") b["thinking"] = b.get_string("thinking") + d.get_string("thinking");
            else json_of.back() += d.get_string("partial_json");
        } else if (n == "content_block_stop" && !blocks.empty() && blocks.items().back().get_string("type") == "tool_use") {
            Json input;
            std::string perr;
            const std::string& text = json_of.back();
            if (Json::parse(text.empty() ? "{}" : text, input, perr)) blocks.items().back()["input"] = input;
            else {   // a call the output ended inside: it has no input to give
                blocks.items().pop_back();
                json_of.pop_back();
            }
        } else if (n == "message_delta") {
            msg["stop_reason"] = *e.get("delta")->get("stop_reason");
            msg["stop_sequence"] = e.get("delta")->get("stop_sequence") ? *e.get("delta")->get("stop_sequence") : Json();
            for (const auto& [k, v] : e.get("usage")->members()) msg["usage"][k] = v;
            if (const Json* t = e.get("timings")) msg["timings"] = *t;
        }
    };
    // the events (anthropic_events): message_start once the prompt is counted, a block per thinking, text or call
    int index = -1, calls = -1;
    std::string open_kind;
    bool used_tool = false;
    std::vector<Json> lp_content, lp_reasoning;
    std::map<int, std::vector<Json>> lp_tools;
    std::vector<std::string> streamed, finished;
    const auto close_block = [&] {
        Json e = Json::object();
        e["type"] = "content_block_stop";
        e["index"] = index;
        emit("content_block_stop", e);
    };
    const auto delta = [&](Json d, int channel) {   // 0 reasoning, 1 content, 2 tool
        Json e = Json::object();
        e["type"] = "content_block_delta";
        e["index"] = index;
        e["delta"] = std::move(d);
        if (top_lp >= 0) {
            Json arr = Json::array();
            if (channel == 2) {
                for (const Json& x : lp_tools[calls]) arr.push_back(x);
                lp_tools.erase(calls);
            } else {
                std::vector<Json>& src = channel == 0 ? lp_reasoning : lp_content;
                for (const Json& x : src) arr.push_back(x);
                src.clear();
            }
            e["logprobs"] = arr;
        }
        emit("content_block_delta", e);
    };
    int64_t input_tokens = 0;
    sink.waiting = [&] { return still_waiting(res, stream, rid_header, ka); };
    sink.begin = [&](int64_t prompt_tokens) {
        input_tokens = prompt_tokens;
        if (stream && !res.streaming() && !res.sse_begin(rid_header)) return false;
        Json m = Json::object();
        m["id"] = mid;
        m["type"] = "message";
        m["role"] = "assistant";
        m["model"] = cfg_.alias;
        m["content"] = Json::array();
        m["stop_reason"] = Json();
        m["stop_sequence"] = Json();
        m["usage"] = Json::object();
        m["usage"]["input_tokens"] = prompt_tokens;
        m["usage"]["output_tokens"] = 0;
        Json e = Json::object();
        e["type"] = "message_start";
        e["message"] = m;
        emit("message_start", e);
        return !sink.gone;
    };
    sink.ping = [&] {
        if (res.client_gone()) return false;
        if (!stream || !ka.due()) return true;
        ka.wrote();
        return res.sse_comment("keep-alive");
    };
    sink.lp = [&](std::vector<LpChannels::Item> items) {
        for (auto& it : items) {
            if (it.channel == LpChannels::Content) lp_content.push_back(std::move(it.entry));
            else if (it.channel == LpChannels::Reasoning) lp_reasoning.push_back(std::move(it.entry));
            else lp_tools[it.index].push_back(std::move(it.entry));
        }
    };
    sink.event = [&](const Event& ev) {
        if (ev.kind == Event::Kind::ToolArgs) {
            Json d = Json::object();
            d["type"] = "input_json_delta";
            d["partial_json"] = ev.text;
            return delta(d, 2);
        }
        if (ev.kind == Event::Kind::ToolCall && std::find(streamed.begin(), streamed.end(), ev.call.id) != streamed.end()) {
            finished.push_back(ev.call.id);
            return;
        }
        const std::string want = ev.kind == Event::Kind::Reasoning ? "thinking" : ev.kind == Event::Kind::Content ? "text" : "tool_use";
        if (ev.kind == Event::Kind::ToolStart) {
            streamed.push_back(ev.call.id);
            used_tool = true;
        }
        if (open_kind != want || want == "tool_use") {
            if (!open_kind.empty()) close_block();
            ++index;
            open_kind = want;
            Json block = Json::object();
            block["type"] = want;
            if (want == "thinking") {
                block["thinking"] = "";
                block["signature"] = "";
            } else if (want == "text") {
                block["text"] = "";
            } else {
                block["id"] = ev.call.id;
                block["name"] = ev.call.name;
                block["input"] = Json::object();
                ++calls;
            }
            Json e = Json::object();
            e["type"] = "content_block_start";
            e["index"] = index;
            e["content_block"] = block;
            emit("content_block_start", e);
        }
        Json d = Json::object();
        if (want == "thinking") {
            d["type"] = "thinking_delta";
            d["thinking"] = ev.text;
            delta(d, 0);
        } else if (want == "text") {
            d["type"] = "text_delta";
            d["text"] = ev.text;
            delta(d, 1);
        } else if (ev.kind == Event::Kind::ToolCall) {
            used_tool = true;
            d["type"] = "input_json_delta";
            d["partial_json"] = ev.call.arguments.dump_py(false);
            delta(d, 2);
        }
    };
    const ChatOutcome o = run_chat(job, sink);
    if (!o.ok) {
        const int status = o.status ? o.status : o.err_request ? 400 : 500;
        const std::string message = o.refusal ? o.refusal->anthropic_text() : o.err;
        if (res.streaming()) {
            Json e = Json::object();
            e["type"] = "error";
            e["error"] = Json::object();
            e["error"]["type"] = status == 400 ? "invalid_request_error" : "api_error";
            e["error"]["message"] = message;
            res.sse_data(e.dump(), "error");
            return;
        }
        return error_reply(res, status, message, status == 400 ? "invalid_request_error" : "server_error");
    }
    if (o.gone) return;
    if (!open_kind.empty()) close_block();
    bool whole = true;
    for (const auto& id : streamed) whole = whole && std::find(finished.begin(), finished.end(), id) != finished.end();
    const char* stop = !o.stop_matched.empty() ? "stop_sequence" : used_tool && whole && o.finish == "stop" ? "tool_use"
                     : o.finish == "length" ? "max_tokens" : "end_turn";
    const int64_t reused = std::min<int64_t>(o.done.reused, input_tokens);   // input_tokens excludes the cached part
    Json last = Json::object();
    last["type"] = "message_delta";
    last["delta"] = Json::object();
    last["delta"]["stop_reason"] = stop;
    last["delta"]["stop_sequence"] = o.stop_matched.empty() ? Json() : Json(o.stop_matched);
    last["usage"] = Json::object();
    last["usage"]["input_tokens"] = input_tokens - reused;
    last["usage"]["cache_read_input_tokens"] = reused;
    last["usage"]["output_tokens"] = o.generated;
    last["timings"] = o.timings;   // llama.cpp's field: the speed its clients show
    if (top_lp >= 0) last["logprobs"] = lp_part(lp_content, lp_reasoning, lp_tools);   // entries no delta took
    emit("message_delta", last);
    Json stop_e = Json::object();
    stop_e["type"] = "message_stop";
    emit("message_stop", stop_e);
    if (stream) return;
    if (msg.get("stop_reason") == nullptr || msg.get("stop_reason")->is_null()) msg["stop_reason"] = "end_turn";
    msg["content"] = blocks;
    if (c_lp) msg["logprobs"] = lp_part(c_content, c_reasoning, c_tools);
    json_reply(res, 200, msg, rid_header);
}

// ---- OpenAI Responses (serve/api/responses.py, serve/handler.py _responses), stateless, on the shared run

namespace {

const char* const ENCRYPTED_PREFIX = "basalt.r1:";   // our own reasoning replay strings; others' are ignored

// a request error in the Responses form: {"error": {"message", "type", "param", "code"}}
struct RespError {
    std::string message, param, code;
    int status = 400;
    std::string kind = "invalid_request_error";
    bool set(std::string m, std::string p = {}, std::string c = {}) {
        message = std::move(m);
        param = std::move(p);
        code = std::move(c);
        return false;
    }
    Json body() const {
        Json e = Json::object();
        e["error"] = Json::object();
        e["error"]["message"] = message;
        e["error"]["type"] = kind;
        e["error"]["param"] = param.empty() ? Json() : Json(param);
        e["error"]["code"] = code.empty() ? Json() : Json(code);
        return e;
    }
};

std::string new_rid(const char* prefix) {   // f"{prefix}_{uuid4().hex}"
    static std::atomic<uint64_t> n{0};
    static const uint64_t seed = std::random_device{}() ^ ((uint64_t) std::random_device{}() << 32);
    char b[64];
    const uint64_t a = seed ^ (++n * 0x9E3779B97F4A7C15ull), c = (a * 0xBF58476D1CE4E5B9ull) ^ (a >> 31);
    std::snprintf(b, sizeof b, "%s_%016llx%016llx", prefix, (unsigned long long) a, (unsigned long long) c);
    return b;
}

std::string base64_encode(const std::string& in) {
    static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    for (; i + 2 < in.size(); i += 3) {
        const uint32_t v = ((uint8_t) in[i] << 16) | ((uint8_t) in[i + 1] << 8) | (uint8_t) in[i + 2];
        out += t[v >> 18];
        out += t[(v >> 12) & 63];
        out += t[(v >> 6) & 63];
        out += t[v & 63];
    }
    if (i + 1 == in.size()) {
        const uint32_t v = (uint8_t) in[i] << 16;
        out += t[v >> 18];
        out += t[(v >> 12) & 63];
        out += "==";
    } else if (i + 2 == in.size()) {
        const uint32_t v = ((uint8_t) in[i] << 16) | ((uint8_t) in[i + 1] << 8);
        out += t[v >> 18];
        out += t[(v >> 12) & 63];
        out += t[(v >> 6) & 63];
        out += '=';
    }
    return out;
}

// a message's (or a tool output's) content (_content): a string, or text and image parts
bool r_content(const Json* content, const std::string& param, Json& out, RespError& e, Json* images) {
    if (!content || content->is_null()) {
        out = "";
        return true;
    }
    if (content->is_string()) {
        out = *content;
        return true;
    }
    if (!content->is_array()) return e.set("expected a string or an array of content parts", param);
    Json parts = Json::array();
    for (size_t j = 0; j < content->size(); ++j) {
        const Json& part = content->at(j);
        const std::string pj = param + "[" + std::to_string(j) + "]";
        if (part.is_string()) {
            Json t = Json::object();
            t["type"] = "text";
            t["text"] = part;
            parts.push_back(t);
            continue;
        }
        if (!part.is_object()) return e.set("expected a content part object", pj);
        const std::string kind = part.get_string("type");
        if (kind == "input_text" || kind == "output_text" || kind == "text" || kind == "summary_text" || kind == "reasoning_text" || kind == "refusal") {
            const char* field = kind == "refusal" ? "refusal" : "text";
            const Json* text = part.get(field);
            if (text && !text->is_null() && !text->is_string()) return e.set(std::string(field) + " must be a string", pj + "." + field);
            Json t = Json::object();
            t["type"] = "text";
            t["text"] = text && text->is_string() ? text->str() : "";
            parts.push_back(t);
        } else if (const std::string unread = unread_part(kind); !unread.empty()) {
            return e.set(unread, pj + ".type", "unsupported_parameter");
        } else if (is_image_part(kind)) {
            const Json* img = part.get("image_url");
            const bool ok = (img && img->is_string() && !img->str().empty()) ||
                            (img && img->is_object() && img->get("url") && img->get("url")->is_string() && !img->get_string("url").empty());
            if (!ok)
                return e.set("only images given as image_url (a data: or http(s) URL) are supported; this server keeps no files", pj,
                             "unsupported_parameter");
            Json i = Json::object();
            i["type"] = "input_image";
            i["image_url"] = *img;
            parts.push_back(i);
        } else {
            return e.set("content parts of type " + py_repr(part.get("type") ? *part.get("type") : Json()) +
                             " are not supported (text and images are)",
                         pj + ".type", "unsupported_parameter");
        }
    }
    std::string err;
    if (!parts_of(&parts, images, out, err)) return e.set(err, param);
    return true;
}

// the thinking of a reasoning item (_reasoning_text): reasoning_text content, else our own encrypted_content, else its
// summary parts
bool r_reasoning_text(const Json& item, const std::string& param, std::string& out, RespError& e) {
    out.clear();
    const Json* content = item.get("content");
    if (content && !content->is_null() && !content->is_array()) return e.set("reasoning content must be an array", param + ".content");
    bool any = false;
    if (content && content->is_array())
        for (size_t j = 0; j < content->size(); ++j) {
            const Json& p = content->at(j);
            const std::string ty = p.is_object() ? p.get_string("type") : "";
            if (ty != "reasoning_text" && ty != "text") continue;
            const Json* text = p.get("text");
            if (text && !text->is_null() && !text->is_string())
                return e.set("reasoning text must be a string", param + ".content[" + std::to_string(j) + "].text");
            out += text && text->is_string() ? text->str() : "";
            any = true;
        }
    if (any) return true;
    const std::string enc = item.get_string("encrypted_content");
    if (enc.rfind(ENCRYPTED_PREFIX, 0) == 0) {
        std::string raw, perr;
        Json payload;
        if (!base64_decode(enc.substr(std::strlen(ENCRYPTED_PREFIX)), raw) || !Json::parse(raw, payload, perr) || !payload.is_object() ||
            !payload.get("text") || !payload.get("text")->is_string())
            return e.set("this reasoning item's encrypted_content is damaged", param + ".encrypted_content", "invalid_encrypted_content");
        out = payload.get_string("text");
        return true;
    }
    if (const Json* summary = item.get("summary"); summary && summary->is_array())
        for (const Json& p : summary->items())
            if (p.get_string("type") == "summary_text") out += p.get_string("text");
    return true;
}

// a function_call's arguments as the mapping the template renders (_arguments); non-object arguments kept as text
bool r_arguments(const Json* raw, const std::string& param, Json& out, RespError& e) {
    if (raw && raw->is_object()) {
        out = *raw;
        return true;
    }
    if (!raw || raw->is_null() || (raw->is_string() && raw->str().find_first_not_of(" \t\r\n\f\v") == std::string::npos)) {
        out = Json::object();
        return true;
    }
    if (!raw->is_string()) return e.set("function_call arguments must be a JSON string", param);
    Json value;
    std::string perr;
    if (!Json::parse(raw->str(), value, perr)) {
        out = Json::object();
        out["arguments"] = *raw;
        return true;
    }
    if (value.is_object()) out = value;
    else {
        out = Json::object();
        out["arguments"] = value;
    }
    return true;
}

bool r_tool_output(const Json& item, const std::string& param, Json& out, RespError& e, Json* images) {
    const Json* o = item.get("output");
    if (o && o->is_object()) {
        const std::string ty = o->get_string("type");
        if (is_image_part(ty) || ty == "input_file") {
            Json one = Json::array();
            one.push_back(*o);
            return r_content(&one, param + ".output", out, e, images);
        }
        out = o->dump_py(false);   // some clients send a JSON result as an object
        return true;
    }
    if (o && o->is_string()) {
        out = *o;
        return true;
    }
    return r_content(o, param + ".output", out, e, images);
}

// each run of tool messages in the preceding assistant turn's call order (_order_tool_results), the ids dropped
void r_order_tool_results(Json& messages) {
    std::vector<Json>& ms = messages.items();
    size_t i = 0;
    while (i < ms.size()) {
        if (ms[i].get_string("role") != "tool") {
            ++i;
            continue;
        }
        size_t j = i;
        while (j < ms.size() && ms[j].get_string("role") == "tool") ++j;
        std::vector<std::string> order;
        if (i > 0)
            if (const Json* tc = ms[i - 1].get("tool_calls"); tc && tc->is_array())
                for (const Json& c : tc->items()) order.push_back(c.get("_call_id") && c.get("_call_id")->is_string() ? c.get_string("_call_id") : "");
        const auto rank = [&](const Json& m) -> size_t {
            const Json* id = m.get("_call_id");
            if (!id || !id->is_string()) return order.size();
            for (size_t k = 0; k < order.size(); ++k)
                if (!order[k].empty() && order[k] == id->str()) return k;
            return order.size();
        };
        std::stable_sort(ms.begin() + (long) i, ms.begin() + (long) j, [&](const Json& a, const Json& b) { return rank(a) < rank(b); });
        i = j;
    }
    for (Json& m : ms) {
        m.erase("_call_id");
        if (Json* tc = m.get("tool_calls"); tc && tc->is_array())
            for (Json& c : tc->items()) c.erase("_call_id");
    }
}

// history another service compacted: its content is encrypted, so the item is left out (COMPACTION_ITEMS)
bool is_compaction(const Json& item) {
    const std::string kind = item.get_string("type");
    return kind == "compaction" || kind == "context_compaction";
}

// `instructions` + `input` -> the template's messages (input_messages)
bool input_messages(const Json& req, Json& messages, RespError& e, Json* images) {
    messages = Json::array();
    if (const Json* ins = req.get("instructions"); ins && !ins->is_null() && !(ins->is_string() && ins->str().empty())) {
        Json m = Json::object();
        m["role"] = "system";
        if (ins->is_string()) m["content"] = *ins;
        else {
            Json c;
            if (!r_content(ins, "instructions", c, e, images)) return false;
            m["content"] = c;
        }
        messages.push_back(m);
    }
    const Json* items_in = req.get("input");
    if (!items_in || items_in->is_null()) return e.set("input is required: a string or an array of input items", "input", "missing_required_parameter");
    Json items = Json::array();
    if (items_in->is_string()) {
        Json m = Json::object();
        m["type"] = "message";
        m["role"] = "user";
        m["content"] = *items_in;
        items.push_back(m);
    } else if (items_in->is_array()) {
        items = *items_in;
    } else {
        return e.set("input must be a string or an array of input items", "input");
    }
    std::vector<std::string> thinking;   // reasoning waiting for the assistant turn it belongs to
    long open_turn = -1;                 // the assistant message the next function_call joins
    bool compacted = false;
    const auto turn = [&](Json content) {
        Json t = Json::object();
        t["role"] = "assistant";
        t["content"] = std::move(content);
        if (!thinking.empty()) {
            std::string r;
            for (const std::string& x : thinking) r += x;
            t["reasoning_content"] = r;
            thinking.clear();
        }
        messages.push_back(t);
        open_turn = (long) messages.size() - 1;
        return open_turn;
    };
    for (size_t i = 0; i < items.size(); ++i) {
        const Json& item = items.at(i);
        const std::string param = "input[" + std::to_string(i) + "]";
        if (!item.is_object()) return e.set("expected an input item object", param);
        std::string kind = item.get_string("type");
        if (kind.empty() && item.get("role")) kind = "message";
        if (kind == "message") {
            const Json* r = item.get("role");
            const std::string role = r && r->is_string() ? r->str() : "";
            if (role != "user" && role != "assistant" && role != "system" && role != "developer")
                return e.set("unknown message role " + py_repr(r ? *r : Json()), param + ".role");
            Json content;
            if (!r_content(item.get("content"), param + ".content", content, e, images)) return false;
            if (role == "assistant") {
                turn(content);
            } else {
                open_turn = -1;
                thinking.clear();
                Json m = Json::object();
                m["role"] = role == "developer" ? "system" : role;
                m["content"] = content;
                messages.push_back(m);
            }
        } else if (kind == "reasoning") {
            std::string text;
            if (!r_reasoning_text(item, param, text, e)) return false;
            if (!text.empty()) {
                if (open_turn >= 0) {
                    const Json& ot = messages.at((size_t) open_turn);
                    const Json* tc = ot.get("tool_calls");
                    const Json* c = ot.get("content");
                    const bool has_content = c && ((c->is_string() && !c->str().empty()) || (c->is_array() && !c->empty()));
                    if ((tc && tc->is_array() && !tc->empty()) || has_content) open_turn = -1;   // thinking starts a new model turn
                }
                thinking.push_back(text);
            }
        } else if (kind == "function_call" || kind == "custom_tool_call") {
            const Json* n = item.get("name");
            if (!n || !n->is_string() || n->str().empty()) return e.set("a function_call needs a name", param + ".name");
            std::string name = n->str();
            const Json* ns = item.get("namespace");
            if (ns && !ns->is_null() && !ns->is_string()) return e.set("namespace must be a string", param + ".namespace");
            if (ns && ns->is_string() && !ns->str().empty()) name = ns->str() + "." + name;
            const Json* cid = item.get("call_id");
            if (cid && !cid->is_null() && !cid->is_string()) return e.set("call_id must be a string", param + ".call_id");
            Json args;
            if (kind == "function_call") {
                if (!r_arguments(item.get("arguments"), param + ".arguments", args, e)) return false;
            } else {
                args = Json::object();
                args["input"] = item.get("input") && item.get("input")->is_string() ? item.get_string("input") : "";
            }
            const long target = open_turn >= 0 && thinking.empty() ? open_turn : turn("");
            Json call = Json::object();
            call["function"] = Json::object();
            call["function"]["name"] = name;
            call["function"]["arguments"] = args;
            call["_call_id"] = cid ? *cid : Json();
            Json& t = messages.at((size_t) target);
            if (!t.get("tool_calls")) t["tool_calls"] = Json::array();
            t["tool_calls"].push_back(call);
        } else if (kind == "function_call_output" || kind == "custom_tool_call_output") {
            const Json* cid = item.get("call_id");
            if (cid && !cid->is_null() && !cid->is_string()) return e.set("call_id must be a string", param + ".call_id");
            Json out;
            if (!r_tool_output(item, param, out, e, images)) return false;
            Json m = Json::object();
            m["role"] = "tool";
            m["content"] = out;
            m["_call_id"] = cid ? *cid : Json();
            messages.push_back(m);
            open_turn = -1;
            thinking.clear();
        } else if (is_compaction(item)) {
            compacted = true;
            open_turn = -1;
            thinking.clear();
        } else if (kind == "item_reference") {
            return e.set("item references need stored responses, and this server keeps none: send the items themselves", param, "unsupported_parameter");
        } else {
            return e.set("input items of type " + py_repr(item.get("type") ? *item.get("type") : Json()) + " are not supported", param + ".type",
                         "unsupported_parameter");
        }
    }
    if (compacted && std::none_of(messages.items().begin(), messages.items().end(), [](const Json& m) {
            const Json* c = m.get("content");
            return m.get_string("role") != "system" && (m.contains("tool_calls") || !(c->is_string() ? c->str().empty() : c->empty()));
        }))
        return e.set("no conversation remains after skipping unreadable compaction history; resend readable history or send a new message", "input",
                     "unsupported_parameter");
    r_order_tool_results(messages);
    // leading system/developer messages merge into one system message; later ones become user messages
    size_t lead = 0;
    while (lead < messages.size() && messages.at(lead).get_string("role") == "system" && messages.at(lead).get("content")->is_string()) ++lead;
    if (compacted) {   // the model is told of the gap, in the system prompt, where it parts no call from its results
        Json note = Json::object();
        note["role"] = "system";
        note["content"] = "[Compacted context unavailable]";
        messages.items().insert(messages.items().begin() + (long) lead++, note);
    }
    if (lead > 1) {
        std::string joined;
        for (size_t k = 0; k < lead; ++k) joined += (k ? "\n\n" : "") + messages.at(k).get_string("content");
        Json m = Json::object();
        m["role"] = "system";
        m["content"] = joined;
        std::vector<Json>& ms = messages.items();
        ms.erase(ms.begin(), ms.begin() + (long) lead);
        ms.insert(ms.begin(), m);
    }
    late_system_to_user(messages);
    return true;
}

struct ToolName {
    std::string ns, name, kind;
};

// the request's tools (request_tools): the template's tools (null for none), each flat name's (namespace, name, kind),
// the hosted tools left out
bool request_tools(const Json& req, Json& tools, std::map<std::string, ToolName>& names, std::vector<std::string>& skipped, RespError& e) {
    tools = Json::array();
    const Json* given = req.get("tools");
    const bool none = !given || given->is_null() || (given->is_array() && given->empty()) || (given->is_bool() && !given->as_bool()) ||
                      (given->is_string() && given->str().empty()) || (given->is_object() && given->empty());
    if (!none && !given->is_array()) return e.set("tools must be an array", "tools");
    const auto add = [&](const Json& tool, const std::string& param, const std::string& ns, const std::string& ns_desc) {
        const std::string kind = tool.get_string("type");
        const Json* n = tool.get("name");
        if (!n || !n->is_string() || n->str().empty()) return e.set("a tool needs a name", param + ".name");
        const std::string name = n->str();
        const std::string flat = ns.empty() ? name : ns + "." + name;
        const Json* d = tool.get("description");
        if (d && !d->is_null() && !d->is_string()) return e.set("tool description must be a string", param + ".description");
        std::string description = d && d->is_string() ? d->str() : "";
        if (!ns_desc.empty()) description = ns_desc + (description.empty() ? "" : "\n\n" + description);
        Json params;
        if (kind == "function") {
            const Json* p = tool.get("parameters");
            if (p && !p->is_null() && !p->is_object())
                return e.set("tool \"" + name + "\": \"parameters\" must be an object (its JSON schema)", param + ".parameters");
            if (bad_properties(p)) return e.set("tool \"" + name + "\": \"parameters.properties\" must be an object", param + ".parameters.properties");
            if (p && p->is_object() && !p->empty()) params = *p;
            else {
                params = Json::object();
                params["type"] = "object";
                params["properties"] = Json::object();
            }
        } else {   // custom: free-form text, maybe in a grammar the model reads
            const Json* fmt = tool.get("format");
            if (fmt && fmt->is_object() && fmt->get_string("type") == "grammar" && fmt->get("definition") && !fmt->get("definition")->is_null() &&
                !(fmt->get("definition")->is_string() && fmt->get_string("definition").empty())) {
                const Json* syntax = fmt->get("syntax");
                const Json* defn = fmt->get("definition");
                if (!defn->is_string() || (syntax && !syntax->is_null() && !syntax->is_string()))
                    return e.set("custom tool grammar definition and syntax must be strings", param + ".format");
                description += "\n\nThe input must follow this " + (syntax && syntax->is_string() ? syntax->str() : std::string()) + " grammar:\n" + defn->str();
            }
            params = Json::object();
            params["type"] = "object";
            params["properties"] = Json::object();
            params["properties"]["input"] = Json::object();
            params["properties"]["input"]["type"] = "string";
            params["properties"]["input"]["description"] = "the raw input";
            params["required"] = Json::array();
            params["required"].push_back("input");
        }
        Json t = Json::object();
        t["name"] = flat;
        t["description"] = description;
        t["parameters"] = params;
        tools.push_back(t);
        names[flat] = {ns, name, kind};
        return true;
    };
    if (!none)
        for (size_t i = 0; i < given->size(); ++i) {
            const Json& tool = given->at(i);
            const std::string param = "tools[" + std::to_string(i) + "]";
            if (!tool.is_object()) return e.set("expected a tool object", param);
            const Json* tyj = tool.get("type");
            const std::string kind = tyj && tyj->is_string() ? tyj->str() : "";
            if (kind == "function" || kind == "custom") {
                if (!add(tool, param, "", "")) return false;
            } else if (kind == "namespace") {
                const Json* nn = tool.get("name");
                if (!nn || !nn->is_string() || nn->str().empty()) return e.set("a namespace needs a name", param + ".name");
                const Json* nd = tool.get("description");
                if (nd && !nd->is_null() && !nd->is_string()) return e.set("namespace description must be a string", param + ".description");
                const Json* nt = tool.get("tools");
                if (nt && !nt->is_null() && !nt->is_array()) return e.set("namespace tools must be an array", param + ".tools");
                if (nt && nt->is_array())
                    for (size_t j = 0; j < nt->size(); ++j) {
                        const Json& member = nt->at(j);
                        const std::string mp = param + ".tools[" + std::to_string(j) + "]";
                        const std::string mt = member.is_object() && member.get("type") ? member.get_string("type") : "function";
                        if (!member.is_object() || (mt != "function" && mt != "custom")) return e.set("a namespace holds function tools", mp);
                        Json m = Json::object();
                        m["type"] = "function";
                        for (const auto& [k, v] : member.members()) m[k] = v;
                        if (!add(m, mp, nn->str(), nd && nd->is_string() ? nd->str() : "")) return false;
                    }
            } else if (tyj && tyj->is_string()) {
                skipped.push_back(kind);   // the model cannot run OpenAI's hosted tools: left out
            } else {
                return e.set("a tool needs a type", param + ".type");
            }
        }
    const Json* choice = req.get("tool_choice");
    if ((choice && choice->is_string() && choice->str() == "none") || tools.empty()) {
        tools = Json();
        return true;
    }
    tools = stable_tool_order(tools, [](const Json& t) { return t.get_string("name"); });
    return true;
}

// a tool_choice of type allowed_tools (allowed_tool_choice): the tools it lists, and its mode as the choice
bool allowed_tool_choice(Json& choice, Json& tools, const std::map<std::string, ToolName>& names, RespError& e) {
    if (choice.get_string("type") != "allowed_tools") return true;
    const std::string mode = choice.get_string("mode");
    if (mode != "auto" && mode != "required") return e.set("allowed_tools mode must be auto or required", "tool_choice.mode");
    const Json* entries = choice.get("tools");
    if (!entries || !entries->is_array() || entries->empty()) return e.set("allowed_tools needs a non-empty list of tools", "tool_choice.tools");
    std::set<std::string> selected;
    for (size_t i = 0; i < entries->size(); ++i) {
        const Json& entry = entries->at(i);
        const std::string param = "tool_choice.tools[" + std::to_string(i) + "]";
        if (!entry.is_object()) return e.set("expected a tool object", param);
        const std::string kind = entry.get_string("type"), name = entry.get_string("name"), space = entry.get_string("namespace");
        if ((kind != "function" && kind != "custom") || name.empty()) return e.set("expected a named function or custom tool", param);
        if (const Json* ns = entry.get("namespace"); ns && !ns->is_null() && space.empty())
            return e.set("namespace must be a non-empty string", param + ".namespace");
        const std::string flat = space.empty() ? name : space + "." + name;
        const auto tool = names.find(flat);
        if (tool == names.end() || tool->second.ns != space || tool->second.name != name || tool->second.kind != kind)
            return e.set("the allowed tool must match a tool declared in this request", param);
        selected.insert(flat);
    }
    Json kept = Json::array();
    for (const Json& t : tools.items())
        if (selected.count(t.get_string("name"))) kept.push_back(t);
    if (kept.size() != selected.size()) return e.set("allowed tool names must be unambiguous", "tool_choice.tools");
    tools = std::move(kept);
    choice = mode;
    return true;
}

// `text.format` -> the chat path's response_format (text_format; null: plain text)
bool text_format(const Json& req, Json& rf, RespError& e) {
    rf = Json();
    const Json* text = req.get("text");
    if (!text || text->is_null()) return true;
    if (!text->is_object()) return e.set("text must be an object", "text");
    const Json* fmt = text->get("format");
    if (!fmt || fmt->is_null()) return true;
    if (!fmt->is_object()) return e.set("text.format must be an object", "text.format");
    const Json* k = fmt->get("type");
    if (!k || k->is_null() || (k->is_string() && k->str() == "text")) return true;
    const std::string kind = k->is_string() ? k->str() : "";
    rf = Json::object();
    if (kind == "json_object") {
        rf["type"] = "json_object";
        return true;
    }
    if (kind == "json_schema") {
        rf["type"] = "json_schema";
        Json spec = Json::object();
        for (const char* key : {"name", "schema", "strict", "description"})
            if (const Json* v = fmt->get(key)) spec[key] = *v;
        rf["json_schema"] = spec;
        return true;
    }
    rf = Json();
    return e.set("text.format.type must be text, json_object or json_schema", "text.format.type");
}

// the values of reasoning.summary that put the thinking on the summary channel (SUMMARY_LEVELS)
bool summary_level(const std::string& level) { return level == "auto" || level == "concise" || level == "detailed"; }

// what this stateless server cannot do (check_request)
bool check_request(const Json& req, RespError& e) {
    const auto truthy = [](const Json* v) {
        return v && !v->is_null() && !(v->is_bool() && !v->as_bool()) && !(v->is_number() && v->as_number() == 0) &&
               !(v->is_string() && v->str().empty()) && !((v->is_array() || v->is_object()) && v->empty());
    };
    if (truthy(req.get("previous_response_id")))
        return e.set("this server keeps no responses (stateless): send the whole conversation in input instead of previous_response_id",
                     "previous_response_id", "unsupported_parameter");
    if (truthy(req.get("conversation")))
        return e.set("this server keeps no conversations (stateless): send the whole conversation in input", "conversation", "unsupported_parameter");
    if (truthy(req.get("background")))
        return e.set("background responses are not supported: use stream or wait for the answer", "background", "unsupported_parameter");
    if (truthy(req.get("prompt")))
        return e.set("stored prompt templates are not supported: send instructions and input", "prompt", "unsupported_parameter");
    if (const Json* n = req.get("max_output_tokens"); n && !n->is_null() && (n->is_bool() || !n->is_int() || n->as_int() < 1))
        return e.set("max_output_tokens must be a positive whole number", "max_output_tokens");
    const Json* r = req.get("reasoning");
    if (r && !r->is_null() && !r->is_object()) return e.set("reasoning must be an object", "reasoning");
    if (const Json* s = r ? r->get("summary") : nullptr; s && !s->is_null() && !(s->is_string() && (summary_level(s->str()) || s->str() == "none")))
        return e.set("reasoning.summary must be one of auto, concise, detailed or none", "reasoning.summary");
    return true;
}

// the response's output items and typed events (Assembler)
struct Assembler {
    std::map<std::string, ToolName> names;
    bool encrypted = false, want_lp = false;
    bool summary = false;   // the thinking goes out as the item's summary (a local model has no summarizer), not its content
    int64_t seq = 0;
    Json response;
    int64_t item = -1;   // the open output item's index
    std::vector<Json> lps, lps_reasoning;
    std::map<int, std::vector<Json>> lps_tools;
    std::vector<int64_t> calls;   // the call items' indexes: tool call i is calls[i]

    Json& out_items() { return response["output"]; }
    Json& open() { return out_items().at((size_t) item); }
    // the part of a reasoning item that holds its thinking, and what its events are called
    Json& thought(Json& it) { return it[summary ? "summary" : "content"].at(0); }
    const char* thought_index() const { return summary ? "summary_index" : "content_index"; }
    const char* thought_delta() const { return summary ? "response.reasoning_summary_text.delta" : "response.reasoning_text.delta"; }
    Json event(const char* kind, Json data) {
        Json e = Json::object();
        e["type"] = kind;
        e["sequence_number"] = seq++;
        for (auto& [k, v] : data.members()) e[k] = std::move(v);
        return e;
    }
    Json with_response(const char* kind) {
        Json d = Json::object();
        d["response"] = response;
        return event(kind, d);
    }
    void start(std::vector<Json>& out) {
        out.push_back(with_response("response.created"));
        out.push_back(with_response("response.in_progress"));
    }
    void open_item(Json it, std::vector<Json>& out) {
        const std::string type = it.get_string("type");
        if (want_lp && (type == "reasoning" || type == "function_call" || type == "custom_tool_call")) it["logprobs"] = Json::array();
        out_items().push_back(it);
        item = (int64_t) out_items().size() - 1;
        if (want_lp && (type == "function_call" || type == "custom_tool_call")) calls.push_back(item);
        Json d = Json::object();
        d["output_index"] = item;
        d["item"] = it;
        out.push_back(event("response.output_item.added", d));
        if (type == "message") {
            Json part = Json::object();
            part["type"] = "output_text";
            part["text"] = "";
            part["annotations"] = Json::array();
            part["logprobs"] = Json::array();
            open()["content"].push_back(part);
            Json p = Json::object();
            p["item_id"] = open().get_string("id");
            p["output_index"] = item;
            p["content_index"] = 0;
            p["part"] = part;
            out.push_back(event("response.content_part.added", p));
        }
    }
    static void append(Json& arr, const std::vector<Json>& xs) {
        for (const Json& x : xs) arr.push_back(x);
    }
    static Json array_of(const std::vector<Json>& xs) {
        Json a = Json::array();
        append(a, xs);
        return a;
    }
    int64_t call_slot(int64_t at) const {
        for (size_t k = 0; k < calls.size(); ++k)
            if (calls[k] == at) return (int64_t) k;
        return -1;
    }
    void close(std::vector<Json>& out, const char* status = "completed") {
        if (item < 0) return;
        const int64_t at = item;
        item = -1;
        Json& it = out_items().at((size_t) at);
        it["status"] = status;
        const std::string type = it.get_string("type");
        const std::string id = it.get_string("id");
        if (want_lp && call_slot(at) >= 0) {
            append(it["logprobs"], lps_tools[(int) call_slot(at)]);
            lps_tools.erase((int) call_slot(at));
        }
        Json d = Json::object();
        d["item_id"] = id;
        d["output_index"] = at;
        if (type == "message") {
            Json& part = it["content"].at(0);
            if (!lps.empty()) {
                append(part["logprobs"], lps);
                Json x = d;
                x["content_index"] = 0;
                x["delta"] = "";
                x["logprobs"] = array_of(lps);
                out.push_back(event("response.output_text.delta", x));
                lps.clear();
            }
            Json x = d;
            x["content_index"] = 0;
            x["text"] = part.get_string("text");
            x["logprobs"] = *part.get("logprobs");
            out.push_back(event("response.output_text.done", x));
            Json y = d;
            y["content_index"] = 0;
            y["part"] = part;
            out.push_back(event("response.content_part.done", y));
        } else if (type == "reasoning") {
            if (want_lp && !lps_reasoning.empty()) {
                append(it["logprobs"], lps_reasoning);
                Json x = d;
                x[thought_index()] = 0;
                x["delta"] = "";
                x["logprobs"] = array_of(lps_reasoning);
                out.push_back(event(thought_delta(), x));
                lps_reasoning.clear();
            }
            const std::string text = thought(it).get_string("text");
            Json x = d;
            x[thought_index()] = 0;
            x["text"] = text;
            out.push_back(event(summary ? "response.reasoning_summary_text.done" : "response.reasoning_text.done", x));
            if (summary) {
                Json y = d;
                y["summary_index"] = 0;
                y["part"] = thought(it);
                out.push_back(event("response.reasoning_summary_part.done", y));
            }
            if (encrypted) {
                Json payload = Json::object();
                payload["text"] = text;
                it["encrypted_content"] = std::string(ENCRYPTED_PREFIX) + base64_encode(payload.dump_py(false));
            }
        } else if (type == "function_call") {
            Json x = d;
            x["name"] = it.get_string("name");
            x["arguments"] = it.get_string("arguments");
            out.push_back(event("response.function_call_arguments.done", x));
        } else if (type == "custom_tool_call") {
            Json x = d;
            x["input"] = it.get_string("input");
            out.push_back(event("response.custom_tool_call_input.done", x));
        }
        Json y = Json::object();
        y["output_index"] = at;
        y["item"] = it;
        out.push_back(event("response.output_item.done", y));
    }
    void logprob(const LpChannels::Item& it) {
        if (it.channel == LpChannels::Content) lps.push_back(it.entry);
        else if (it.channel == LpChannels::Reasoning) lps_reasoning.push_back(it.entry);
        else lps_tools[it.index].push_back(it.entry);
    }
    Json call_item(const Event& ev) {
        const auto f = names.find(ev.call.name);
        const ToolName tn = f != names.end() ? f->second : ToolName{"", ev.call.name, "function"};
        Json it = Json::object();
        if (tn.kind == "custom") {
            it["id"] = new_rid("ctc");
            it["type"] = "custom_tool_call";
            it["status"] = "in_progress";
            it["call_id"] = ev.call.id;
            it["name"] = tn.name;
            it["input"] = "";
        } else {
            it["id"] = new_rid("fc");
            it["type"] = "function_call";
            it["status"] = "in_progress";
            it["call_id"] = ev.call.id;
            it["name"] = tn.name;
            it["arguments"] = "";
        }
        if (!tn.ns.empty()) it["namespace"] = tn.ns;
        return it;
    }
    void feed(const Event& ev, std::vector<Json>& out) {
        if (ev.kind == Event::Kind::Reasoning) {
            if (ev.text.empty()) return;
            if (item < 0 || open().get_string("type") != "reasoning") {
                close(out);
                Json it = Json::object();
                it["id"] = new_rid("rs");
                it["type"] = "reasoning";
                it["status"] = "in_progress";
                it["summary"] = Json::array();
                Json part = Json::object();
                part["type"] = summary ? "summary_text" : "reasoning_text";
                part["text"] = "";
                if (!summary) it["content"] = Json::array();
                it[summary ? "summary" : "content"].push_back(part);
                open_item(it, out);
                if (summary) {
                    Json d = Json::object();
                    d["item_id"] = open().get_string("id");
                    d["output_index"] = item;
                    d["summary_index"] = 0;
                    d["part"] = part;
                    out.push_back(event("response.reasoning_summary_part.added", d));
                }
            }
            Json& c = thought(open());
            c["text"] = c.get_string("text") + ev.text;
            Json d = Json::object();
            d["item_id"] = open().get_string("id");
            d["output_index"] = item;
            d[thought_index()] = 0;
            d["delta"] = ev.text;
            if (want_lp) {
                append(open()["logprobs"], lps_reasoning);
                d["logprobs"] = array_of(lps_reasoning);
                lps_reasoning.clear();
            }
            out.push_back(event(thought_delta(), d));
        } else if (ev.kind == Event::Kind::Content) {
            if (ev.text.empty()) return;
            if (item < 0 || open().get_string("type") != "message") {
                close(out);
                Json it = Json::object();
                it["id"] = new_rid("msg");
                it["type"] = "message";
                it["status"] = "in_progress";
                it["role"] = "assistant";
                it["content"] = Json::array();
                open_item(it, out);
            }
            Json& part = open()["content"].at(0);
            part["text"] = part.get_string("text") + ev.text;
            append(part["logprobs"], lps);
            Json d = Json::object();
            d["item_id"] = open().get_string("id");
            d["output_index"] = item;
            d["content_index"] = 0;
            d["delta"] = ev.text;
            d["logprobs"] = array_of(lps);
            lps.clear();
            out.push_back(event("response.output_text.delta", d));
        } else if (ev.kind == Event::Kind::ToolStart) {
            close(out);
            open_item(call_item(ev), out);
        } else if (ev.kind == Event::Kind::ToolArgs) {
            if (item < 0 || open().get_string("call_id") != ev.call.id) return;
            Json& it = open();
            if (it.get_string("type") != "function_call") return;   // a custom tool's input is sent whole, at its end
            it["arguments"] = it.get_string("arguments") + ev.text;
            Json d = Json::object();
            d["item_id"] = it.get_string("id");
            d["output_index"] = item;
            d["delta"] = ev.text;
            if (want_lp && call_slot(item) >= 0) {   // the call's tokens so far ride its delta
                std::vector<Json> got = lps_tools[(int) call_slot(item)];
                lps_tools.erase((int) call_slot(item));
                append(it["logprobs"], got);
                d["logprobs"] = array_of(got);
            }
            out.push_back(event("response.function_call_arguments.delta", d));
        } else if (ev.kind == Event::Kind::ToolCall) {
            if (item < 0 || open().get_string("call_id") != ev.call.id) {   // a call that was not announced while written
                close(out);
                open_item(call_item(ev), out);
                Json& it = open();
                if (it.get_string("type") == "function_call") {
                    it["arguments"] = ev.call.arguments.dump_py(false);
                    Json d = Json::object();
                    d["item_id"] = it.get_string("id");
                    d["output_index"] = item;
                    d["delta"] = it.get_string("arguments");
                    out.push_back(event("response.function_call_arguments.delta", d));
                }
            }
            Json& it = open();
            if (it.get_string("type") == "custom_tool_call") {
                const Json* v = ev.call.arguments.is_object() ? ev.call.arguments.get("input") : nullptr;
                it["input"] = v && v->is_string() ? v->str() : ev.call.arguments.dump_py(false);
                Json d = Json::object();
                d["item_id"] = it.get_string("id");
                d["output_index"] = item;
                d["delta"] = it.get_string("input");
                out.push_back(event("response.custom_tool_call_input.delta", d));
            }
            close(out);
        }
    }
    void finish(const std::string& finish, int64_t prompt, int64_t completion, int64_t reused, int64_t reasoning_tokens, std::vector<Json>& out) {
        const bool length = finish == "length";
        const bool unfinished = item >= 0 && (open().get_string("type") == "function_call" || open().get_string("type") == "custom_tool_call");
        close(out, length || unfinished ? "incomplete" : "completed");
        const auto last_of = [&](const char* type) -> Json* {
            for (size_t k = out_items().size(); k-- > 0;)
                if (out_items().at(k).get_string("type") == type) return &out_items().at(k);
            return nullptr;
        };
        if (!lps.empty()) {   // held-back answer tokens after the message item closed
            if (Json* m = last_of("message")) append(m->get("content")->at(0)["logprobs"], lps);
            lps.clear();
        }
        if (!lps_reasoning.empty()) {
            if (want_lp)
                if (Json* r = last_of("reasoning")) append((*r)["logprobs"], lps_reasoning);
            lps_reasoning.clear();
        }
        for (auto& [k, entries] : lps_tools)   // a call's closing markup, after its item closed
            if (k >= 0 && k < (int) calls.size()) append(out_items().at((size_t) calls[(size_t) k])["logprobs"], entries);
        lps_tools.clear();
        Json usage = Json::object();
        usage["input_tokens"] = prompt;
        usage["input_tokens_details"] = Json::object();
        usage["input_tokens_details"]["cached_tokens"] = std::min(reused, prompt);
        usage["output_tokens"] = completion;
        usage["output_tokens_details"] = Json::object();
        usage["output_tokens_details"]["reasoning_tokens"] = reasoning_tokens;
        usage["total_tokens"] = prompt + completion;
        response["usage"] = usage;
        if (length || unfinished) {
            response["status"] = "incomplete";
            if (length) {
                response["incomplete_details"] = Json::object();
                response["incomplete_details"]["reason"] = "max_output_tokens";
            }
            out.push_back(with_response("response.incomplete"));
            return;
        }
        response["status"] = "completed";
        response["completed_at"] = now_s();
        out.push_back(with_response("response.completed"));
    }
    Json failed(const std::string& message, const std::string& code = "server_error") {
        if (item >= 0) {
            open()["status"] = "incomplete";
            item = -1;
        }
        response["status"] = "failed";
        response["error"] = Json::object();
        response["error"]["code"] = code;
        response["error"]["message"] = message;
        return with_response("response.failed");
    }
};

}  // namespace

void Front::responses(const http::Request& req, http::Response& res, const Json& body_in) {
    const Json body = with_defaults(body_in, cfg_.sampling_defaults);
    RespError re;
    const auto refuse = [&](const RespError& e) { json_reply(res, e.status, e.body()); };
    if (!check_request(body, re)) return refuse(re);
    Json image_parts = Json::array();
    Json messages, tools;
    if (!input_messages(body, messages, re, &image_parts)) return refuse(re);
    static std::atomic<bool> noted{false};
    if (const Json* in = body.get("input"); std::any_of(in->items().begin(), in->items().end(), is_compaction) && !noted.exchange(true))
        std::printf("[server] warning: /v1/responses skipped compaction history it cannot decode\n");
    std::map<std::string, ToolName> names;
    std::vector<std::string> skipped;
    Json choice = body.get("tool_choice") ? *body.get("tool_choice") : Json();
    if (!request_tools(body, tools, names, skipped, re) || !allowed_tool_choice(choice, tools, names, re)) return refuse(re);
    std::string err;
    ChatJob job;
    job.api = "responses";
    std::string tc_kind, tc_name;
    if (!tool_choice_of(&choice, tc_kind, tc_name, err)) {
        re.set(err, "tool_choice");
        return refuse(re);
    }
    if (tc_kind == "none") tools = Json();
    if (!forced_opening(tc_kind, tc_name, tools.is_null() ? Json::array() : tools, mistral5_, qwen4_, llama_, job.force, err)) {
        re.set(err, "tool_choice");
        return refuse(re);
    }
    Json kwargs = Json::object();
    if (const Json* r = body.get("reasoning"); r && r->is_object())
        if (const Json* effort = r->get("effort")) {
            if (!effort_kwargs(*effort, kwargs, err)) {
                re.set(err, "reasoning.effort");
                return refuse(re);
            }
        }
    Json rf;
    if (!text_format(body, rf, re)) return refuse(re);
    bool json_format = false;
    {
        if (!check_format(rf.is_null() ? nullptr : &rf, json_format, err)) {
            for (size_t at; (at = err.find("response_format")) != std::string::npos;) err.replace(at, 15, "text.format");
            re.set(err, "text.format");
            return refuse(re);
        }
        if (json_format && grammar_spec(cfg_.grammar, Json(), nullptr, nullptr, &rf).is_null()) {
            re.set("text.format asks for JSON, which needs the grammar (the server option grammar, or strict: true)", "text.format");
            return refuse(re);
        }
    }
    job.spec = grammar_spec(cfg_.grammar, tools, &choice, body.get("tools"), rf.is_null() ? nullptr : &rf);
    if (!skipped.empty()) {
        std::string list;
        for (const std::string& s : skipped) list += (list.empty() ? "" : ", ") + s;
        std::printf("[server] warning: /v1/responses ignores hosted tools %s\n", list.c_str());
    }
    // logprobs of the output text when include names message.output_text.logprobs (requested_logprobs)
    if (const Json* top = body.get("top_logprobs"); top && !top->is_null() && (top->is_bool() || !top->is_int() || top->as_int() < 0 || top->as_int() > 20)) {
        re.set("top_logprobs must be a whole number from 0 to 20", "top_logprobs");
        return refuse(re);
    }
    bool want_lp = false, encrypted = false;
    if (const Json* inc = body.get("include"); inc && inc->is_array())
        for (const Json& x : inc->items()) {
            want_lp = want_lp || (x.is_string() && x.str() == "message.output_text.logprobs");
            encrypted = encrypted || (x.is_string() && x.str() == "reasoning.encrypted_content");
        }
    job.top_lp = want_lp ? (int) body.get_int("top_logprobs", 0) : -1;
    job.stops = stop_list(body);
    if (mistral5_) kwargs["json_schema"] = mistral5_schema(rf);   // as render() does for the other APIs
    if (!takes_images(messages, err) ||
        !render_messages(messages, tools, kwargs, job.prompt, err, &job.tools, &kwargs, &job.plain, &job.hold, &job.side)) {
        re.set(err, "input");
        return refuse(re);
    }
    if (json_format) job.side = {};
    // the images, in prompt order (the parts the content kept)
    for (const Json& part : image_parts.items()) {
        std::string bytes;
        if (!vision_.read(part, bytes, err, remote_reason(req).empty())) {
            re.set(err, "input");
            return refuse(re);
        }
        job.images.push_back(std::move(bytes));
    }
    job.thinking = thinking_on(kwargs, job.force);
    if (!job.spec.is_null() && !job.thinking && qwen4_) job.spec["think"] = false;
    if (std::string lerr; !ensure_engine(lerr)) {
        RespError e5;
        e5.status = 503;
        e5.kind = "server_error";
        e5.set(lerr, "", "server_error");
        return refuse(e5);
    }
    const bool stream = body.get_bool("stream", false);
    job.stream_tools = true;   // the items are built from the pieces either way
    job.want = body.get_int("max_output_tokens", 0);
    sampling_keys(body, job.keys);
    request_budget(body, job.explicit_budget, job.req_budget);
    const std::string rid = new_rid("resp");
    job.id = rid;
    job.client_id = client_id_of(req);
    job.session = session_of(req, body);
    const http::Headers rid_header{{"X-Request-Id", rid}};
    Assembler asm_;
    asm_.names = names;
    asm_.encrypted = encrypted;
    asm_.want_lp = want_lp;
    {
        const Json reasoning = body.get("reasoning") && body.get("reasoning")->is_object() ? *body.get("reasoning") : Json::object();
        asm_.summary = summary_level(reasoning.get_string("summary"));
        Json& r = asm_.response;
        r = Json::object();
        r["id"] = rid;
        r["object"] = "response";
        r["created_at"] = now_s();
        r["status"] = "in_progress";
        r["background"] = false;
        r["error"] = Json();
        r["incomplete_details"] = Json();
        r["instructions"] = body.get("instructions") ? *body.get("instructions") : Json();
        r["max_output_tokens"] = body.get("max_output_tokens") ? *body.get("max_output_tokens") : Json();
        r["model"] = cfg_.alias;
        r["output"] = Json::array();
        r["parallel_tool_calls"] = body.get("parallel_tool_calls") ? *body.get("parallel_tool_calls") : Json(true);
        r["previous_response_id"] = Json();
        r["reasoning"] = Json::object();
        r["reasoning"]["effort"] = reasoning.get("effort") ? *reasoning.get("effort") : Json();
        r["reasoning"]["summary"] = reasoning.get("summary") ? *reasoning.get("summary") : Json();
        r["store"] = false;
        r["temperature"] = body_in.get("temperature") ? *body_in.get("temperature") : Json();
        if (const Json* t = body.get("text"); t && t->is_object()) r["text"] = *t;
        else {
            r["text"] = Json::object();
            r["text"]["format"] = Json::object();
            r["text"]["format"]["type"] = "text";
        }
        r["tool_choice"] = body.get("tool_choice") ? *body.get("tool_choice") : Json("auto");
        const Json* tl = body.get("tools");
        r["tools"] = tl && !tl->is_null() && !(tl->is_bool() && !tl->as_bool()) ? *tl : Json::array();
        r["top_p"] = body_in.get("top_p") ? *body_in.get("top_p") : Json();
        r["top_logprobs"] = body.get("top_logprobs") ? *body.get("top_logprobs") : Json();
        r["truncation"] = "disabled";
        r["usage"] = Json();
        r["user"] = Json();
        r["metadata"] = body.get("metadata") && body.get("metadata")->is_object() ? *body.get("metadata") : Json::object();
    }
    ChatSink sink;
    std::vector<Json> evs;
    auto last_sent = std::chrono::steady_clock::now();
    bool commented = false;
    const auto flush = [&] {
        if (stream)
            for (const Json& e : evs)
                if (!res.sse_data(e.dump(), e.get_string("type"))) {
                    sink.gone = true;
                    break;
                }
        if (!evs.empty()) {
            last_sent = std::chrono::steady_clock::now();
            commented = false;
        }
        evs.clear();
        return !sink.gone;
    };
    KeepAlive ka;
    sink.waiting = [&] { return still_waiting(res, stream, rid_header, ka); };
    sink.begin = [&](int64_t) {
        if (stream && !res.streaming() && !res.sse_begin(rid_header)) return false;
        asm_.start(evs);
        return flush();
    };
    sink.ping = [&] {   // clients' idle timers count events, not SSE comments: in_progress every 15 s
        if (res.client_gone()) return false;
        if (!stream) return true;
        const auto quiet = std::chrono::steady_clock::now() - last_sent;
        if (quiet >= std::chrono::seconds(15)) {
            evs.push_back(asm_.with_response("response.in_progress"));
            return flush();
        }
        if (quiet < std::chrono::seconds(10) || commented) return true;
        commented = true;   // one comment between events; in_progress at 15 s
        return res.sse_comment("keep-alive");
    };
    sink.lp = [&](std::vector<LpChannels::Item> items) {
        for (const auto& it : items) asm_.logprob(it);
    };
    sink.event = [&](const Event& ev) {
        asm_.feed(ev, evs);
        flush();
    };
    const ChatOutcome o = run_chat(job, sink);
    if (!o.ok) {
        RespError e;
        e.status = o.status ? o.status : o.err_request ? 400 : 500;
        if (e.status != 400) e.kind = "server_error";
        const bool ctx = o.err.find("context") != std::string::npos;
        const char* const code = e.status == 400 ? (ctx ? "context_length_exceeded" : "") : "server_error";
        if (res.streaming()) {
            if (!o.started) asm_.start(evs);   // opened while the request waited
            evs.push_back(asm_.failed(o.err, *code ? code : "invalid_prompt"));
            flush();
            return;
        }
        e.set(o.err, e.status == 400 ? "input" : "", code);
        return refuse(e);
    }
    if (o.gone) return;
    asm_.finish(o.finish, o.prompt_tokens, o.generated, o.done.reused, o.reasoning_tokens, evs);
    if (stream) {
        flush();
        return;
    }
    json_reply(res, 200, asm_.response, rid_header);
}

// POST /v1/answer_now (serve/live.py answer_now): a request named by its id (ours or the client's) or its session ends
// its thinking at the next clean point and answers; a request still waiting or reading its prompt takes it too
void Front::answer_now(const http::Request& req, http::Response& res, const Json& body) {
    const Json* rid = body.get("request_id");
    if (rid && !rid->is_null() && !rid->is_string()) return error_reply(res, 400, "request_id: a string");
    const std::string id = rid && rid->is_string() ? rid->str() : "";
    const std::string session = id.empty() ? session_of(req, body) : "";
    const auto refuse = [&](int status, const char* code, const std::string& msg, const std::string& state) {
        Json e = Json::object();
        e["error"] = Json::object();
        e["error"]["type"] = status == 404 ? "not_found_error" : "invalid_request_error";
        e["error"]["code"] = code;
        e["error"]["message"] = msg;
        if (!state.empty()) e["error"]["state"] = state;
        json_reply(res, status, e);
    };
    if (id.empty() && session.empty()) return refuse(400, "no_target", "name the request: request_id, or session_id (or a session header)", "");
    std::lock_guard<std::mutex> lk(reqs_mu_);
    std::shared_ptr<LiveReq> r;
    const auto newest = [&](const std::function<bool(const LiveReq&)>& match) {
        std::shared_ptr<LiveReq> best;
        for (const auto& [k, v] : reqs_)
            if (match(*v) && (!best || v->seq > best->seq)) best = v;
        return best;
    };
    if (!id.empty()) {
        const auto it = reqs_.find(id);
        r = it != reqs_.end() ? it->second : newest([&](const LiveReq& x) { return x.client_id == id; });
        if (!r) {
            for (const auto& [key, of] : finished_)
                if (key == id) return refuse(409, "not_thinking", "request " + of + " has finished", "finished");
            return refuse(404, "unknown_request", "no running or recent request " + id, "");
        }
    } else {
        r = newest([&](const LiveReq& x) { return x.session == session; });
        if (!r) return refuse(404, "unknown_session", "no running request in session " + session, "");
    }
    const std::string state = r->state;
    if (!r->thinking) return refuse(409, "not_thinking", "request " + r->id + " runs with thinking off", state);
    if (state != "queued" && state != "prompt" && state != "thinking") return refuse(409, "not_thinking", "request " + r->id + " is already " + state, state);
    r->answer_now = true;
    Json out = Json::object();
    out["object"] = "answer_now";
    out["request_id"] = r->id;
    out["state"] = state;
    json_reply(res, 200, out);
}

namespace {

// a route's path without the slashes at its end
std::string route_of(const http::Request& req) {
    std::string path = req.path;
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    return path;
}

// GET, or HEAD: the same answer without its body
bool reads(const http::Request& req) { return req.method == "GET" || req.method == "HEAD"; }

// the model controls, only for the server's own page (serve/handler.py OWN_PAGE_ROUTES)
const std::set<std::string> CONTROL_ROUTES = {"/unload", "/load", "/v1/load", "/v1/unload", "/models/load", "/models/unload",
                                              "/sleep", "/wake", "/v1/vram", "/v1/trace"};
// Anthropic clients add /v1/messages to their base URL themselves: /v1/v1/messages is the same route
const std::set<std::string> MODEL_ROUTES = {"/tokenize", "/detokenize", "/apply-template", "/v1/completions", "/completions",
                                            "/v1/chat/completions", "/chat/completions", "/v1/messages", "/v1/v1/messages",
                                            "/v1/messages/count_tokens", "/v1/v1/messages/count_tokens", "/v1/responses",
                                            "/v1/answer_now"};

bool post_route(const std::string& path) {
    return MODEL_ROUTES.count(path) || CONTROL_ROUTES.count(path) || path.rfind("/v1/responses/", 0) == 0;
}

}  // namespace

bool Front::admit(const http::Request& req, http::Response& res) {
    const auto refuse = [&](int status, const std::string& message, const char* type = "invalid_request_error") {
        error_reply(res, status, message, type);
        return false;
    };
    const std::string path = route_of(req);
    // without an API key: the DNS-rebinding check on Host (serve/handler.py parse_request)
    if (cfg_.api_key.empty() && !host_allowed(req.header("host"), host_names_)) {
        const std::string host = req.header("host") ? *req.header("host") : "";
        std::fprintf(stderr, "[server] error: refused Host '%s' from %s (--api-key KEY)\n", host.c_str(), req.peer.c_str());
        Json e = Json::object();
        e["error"] = Json::object();
        e["error"]["type"] = "forbidden";
        e["error"]["message"] = "Host '" + host + "' is not allowed (DNS rebinding protection); start the server with --api-key KEY";
        json_reply(res, 403, e);
        return false;
    }
    // a preflight carries no credentials, and a health check needs none (serve/handler.py)
    if (!cfg_.api_key.empty() && req.method != "OPTIONS" && !(reads(req) && path == "/health")) {
        const std::string* auth = req.header("authorization");
        const std::string* xkey = req.header("x-api-key");
        // "Bearer" in any case, the key compared in constant time (serve/security.py)
        const auto same = [](const std::string& a, const std::string& b) {
            unsigned diff = (unsigned) (a.size() ^ b.size());
            for (size_t i = 0; i < b.size(); ++i) diff |= (unsigned) ((i < a.size() ? (unsigned char) a[i] : 0u) ^ (unsigned char) b[i]);
            return diff == 0;
        };
        std::string bearer;
        if (auth && auth->size() > 7 && lower(auth->substr(0, 7)) == "bearer ") bearer = trim(auth->substr(7));
        const bool ok = (auth && same(bearer, cfg_.api_key)) || (xkey && same(trim(*xkey), cfg_.api_key));
        if (!ok) return refuse(401, "a valid API key is required", "authentication_error");
    }
    if (req.method == "OPTIONS") return true;
    // OpenAI families with no route here at all: 501 for the family and anything under it (unimplemented_family)
    static const char* const unserved[] = {"/v1/assistants", "/v1/audio", "/v1/batches", "/v1/chatkit", "/v1/containers", "/v1/conversations",
                                           "/v1/embeddings", "/v1/evals", "/v1/files", "/v1/fine-tunes", "/v1/fine_tuning", "/v1/images",
                                           "/v1/moderations", "/v1/organization", "/v1/realtime", "/v1/skills", "/v1/threads", "/v1/uploads",
                                           "/v1/vector_stores", "/v1/videos", "/v1/webhooks"};
    for (const char* f : unserved)
        if (path == f || path.rfind(std::string(f) + "/", 0) == 0) {
            Json e = Json::object();
            e["error"] = Json::object();
            e["error"]["type"] = "unsupported";
            e["error"]["param"] = Json();
            e["error"]["code"] = "unsupported_endpoint";
            e["error"]["message"] = std::string(f) + " is not implemented: this server serves /v1/chat/completions, /v1/completions, /v1/responses and /v1/messages";
            json_reply(res, 501, e);
            return false;
        }
    if (reads(req)) return true;
    if (req.method != "POST") return refuse(405, "method not allowed");
    if (!post_route(path)) return refuse(404, "no route " + path);
    // without an API key, another site's page may not use the model (_foreign_page): its Origin must be allowed, and a
    // request with an Origin sends JSON; the controls only from the server's own page (_own_page)
    const std::string* origin = req.header("origin");
    const bool control = CONTROL_ROUTES.count(path) != 0;
    if ((!control || path.rfind("/v1/", 0) == 0) && cfg_.api_key.empty() && origin && !origin->empty()) {
        if (!origin_allowed(*origin, req.header("host"), host_names_)) {
            std::fprintf(stderr, "[server] error: refused a request from web page '%s' (--api-key KEY)\n", origin->c_str());
            Json e = Json::object();
            e["error"] = Json::object();
            e["error"]["type"] = "forbidden";
            e["error"]["message"] = "web pages of " + *origin + " may not use this server without an API key; start the server with --api-key KEY";
            json_reply(res, 403, e);
            return false;
        }
        if (!json_content_type(req)) return refuse(415, "send application/json");
    }
    if (control) {
        if ((path == "/unload" || path == "/load") && !json_content_type(req)) return refuse(415, "send application/json");
        if (origin && !trim(*origin).empty()) {
            std::string o = lower(trim(*origin));
            while (!o.empty() && o.back() == '/') o.pop_back();
            const std::string host = req.header("host") ? lower(trim(*req.header("host"))) : "";
            const bool same = !host.empty() && (o == "http://" + host || o == "https://" + host);
            if (!same)
                return refuse(403, std::string(path == "/sleep" || path == "/wake" ? "the model can be put to sleep or woken"
                                               : path == "/v1/vram" ? "the VRAM reserve can be changed"
                                               : path == "/v1/trace" ? "a trace dump can be written"
                                                                     : "the model can be loaded or unloaded") +
                                       " only from the server's own page",
                              "forbidden");
        }
    }
    return true;
}

void Front::handle(const http::Request& req, http::Response& res) {
    const std::string path = route_of(req);
    if (req.method == "OPTIONS") {   // serve/handler.py do_OPTIONS
        res.send(204, "text/plain", "");
        return;
    }
    if (reads(req)) {
        if (path.rfind("/v1/models/", 0) == 0 || path.rfind("/models/", 0) == 0) {   // OpenAI's model retrieve
            const std::string name = path.substr(path.find("/models/") + 8);
            if (name != cfg_.alias) {
                Json e = Json::object();
                e["error"] = Json::object();
                e["error"]["type"] = "invalid_request_error";
                e["error"]["param"] = Json();
                e["error"]["message"] = "The model '" + name + "' does not exist";
                e["error"]["code"] = "model_not_found";
                return json_reply(res, 404, e);
            }
            return json_reply(res, 200, model_row());
        }
        if (path == "/health") {   // serve/handler.py: the load's state with the model's facts
            Json h = Json::object();
            Load st;
            {
                std::lock_guard<std::mutex> lk(life_mu_);
                st = load_;
            }
            h["status"] = "ok";
            h["max_context"] = ctx_.load();
            h["model"] = cfg_.alias;
            h["images"] = images_;
            h["api_key"] = !cfg_.api_key.empty();
            h["loaded"] = st == Load::Loaded && engine_.alive();
            h["loading"] = st == Load::Loading;
            h["service"] = "basalt";
            h["percent"] = Json();
            h["swap"] = Json();
            return json_reply(res, 200, h);
        }
        if (path == "/v1/models" || path == "/models") {   // "models" is what newer Codex builds decode
            Json rows = Json::array();
            rows.push_back(model_row());
            Json out = Json::object();
            out["object"] = "list";
            out["data"] = rows;
            out["models"] = rows;
            return json_reply(res, 200, out);
        }
        if (path == "/slots") return json_reply(res, 200, slot_rows());
        if (path == "/props") return json_reply(res, 200, props_json());
        if (path == "/v1/status") {
            Json s = status_json();
            Json rows = Json::array();
            rows.push_back(model_row());
            s["models"] = rows;
            s["swap"] = Json();
            return json_reply(res, 200, s);
        }
        if (path == "/unload" || path == "/load" || path == "/v1/chat/completions" || path == "/v1/completions" || path == "/tokenize" ||
            path == "/detokenize" || path == "/apply-template") {
            Json e = Json::object();
            e["error"] = Json::object();
            e["error"]["type"] = "invalid_request_error";
            e["error"]["message"] = path + " answers a POST, not a GET";
            res.send(405, "application/json", e.dump(), {{"Allow", "POST"}});
            return;
        }
        return error_reply(res, 404, "no route " + path);
    }
    if (path == "/unload") {   // between requests (serve/handler.py): 409 while one runs
        Json out = Json::object();
        const std::string r = unload_engine();
        out["status"] = r;
        return json_reply(res, r == "busy" ? 409 : 200, out);
    }
    if (path == "/load") {   // ahead of a request
        std::string lerr;
        if (!ensure_engine(lerr)) return error_reply(res, 503, lerr, "server_error");
        Json out = Json::object();
        out["status"] = "loaded";
        return json_reply(res, 200, out);
    }
    Json body;
    std::string err;
    if (!Json::parse(req.body, body, err) || !body.is_object()) return error_reply(res, 400, "the body is not a JSON object: " + err);
    if (path == "/tokenize") {
        const std::string content = body.get_string("content");
        std::vector<int32_t> ids;
        if (!vocab_.encode(content, body.get_bool("parse_special", true), ids, err)) return error_reply(res, 400, err);
        Json out = Json::object();
        out["tokens"] = Json::array();
        const bool pieces = body.get_bool("with_pieces", false);
        for (const int32_t id : ids) {
            if (!pieces) {
                out["tokens"].push_back(Json((int64_t) id));
                continue;
            }
            Json t = Json::object();
            t["id"] = (int64_t) id;
            t["piece"] = utf8_clean(vocab_.bytes(id), nullptr);
            out["tokens"].push_back(t);
        }
        return json_reply(res, 200, out);
    }
    if (path == "/detokenize") {
        std::vector<int32_t> ids;
        if (const Json* t = body.get("tokens"); t && t->is_array())
            for (const Json& x : t->items())
                if (x.is_number()) ids.push_back((int32_t) x.as_int());
        Json out = Json::object();
        out["content"] = vocab_.decode(ids);
        return json_reply(res, 200, out);
    }
    if (path == "/apply-template") return apply_template(res, body);
    if (path == "/v1/completions" || path == "/completions") return completions(req, res, body);
    if (path == "/v1/chat/completions" || path == "/chat/completions") return chat(req, res, body);
    if (path == "/v1/messages" || path == "/v1/v1/messages") return messages(req, res, body, false);
    if (path == "/v1/responses") return responses(req, res, body);
    if (path == "/v1/answer_now") return answer_now(req, res, body);
    if (control_route(path, body, res)) return;
    if (path.rfind("/v1/responses/", 0) == 0) {   // nothing is stored (serve/handler.py)
        Json e = Json::object();
        e["error"] = Json::object();
        e["error"]["message"] = "this server keeps no responses (stateless); send the whole conversation to POST /v1/responses";
        e["error"]["type"] = "invalid_request_error";
        e["error"]["param"] = Json();
        e["error"]["code"] = "not_found";
        return json_reply(res, 404, e);
    }
    if (path == "/v1/messages/count_tokens" || path == "/v1/v1/messages/count_tokens") return messages(req, res, body, true);
    return error_reply(res, 404, "no route " + path);
}

}  // namespace basalt::front
