// src/front/server.cpp - the native front's server, phase 0/1 (include/basalt/front/server.hpp).
#include "basalt/front/server.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <random>

namespace basalt::front {
namespace {

std::string random_id(const char* prefix) {
    static std::atomic<uint64_t> n{0};
    static const uint64_t seed = std::random_device{}();
    char b[64];
    std::snprintf(b, sizeof b, "%s%016llx", prefix, (unsigned long long) (seed ^ (++n * 0x9E3779B97F4A7C15ull)));
    return b;
}

int64_t now_s() {
    return (int64_t) std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

// a number key as Python's repr writes it
std::string num_key(const Json& v) { return v.is_int() ? std::to_string(v.as_int()) : py_float(v.as_number()); }

// stop strings: a held tail that could still begin one, a match cuts the text
struct StopMatcher {
    std::vector<std::string> stops;
    std::string held;
    // text to emit now; `hit` when a stop string matched (the text before it is emitted, the rest dropped)
    std::string feed(const std::string& text, bool& hit) {
        hit = false;
        if (stops.empty()) return text;
        held += text;
        size_t best = std::string::npos;
        for (const auto& s : stops) {
            const size_t at = held.find(s);
            if (at != std::string::npos && at < best) best = at;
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

}  // namespace

bool openai_to_template(const Json& req, Json& messages, Json& tools, Json& kwargs, std::string& err) {
    messages = Json::array();
    tools = Json();
    kwargs = Json::object();
    const Json* ms = req.get("messages");
    if (!ms || !ms->is_array()) {
        err = "messages must be a list";
        return false;
    }
    for (const Json& m : ms->items()) {
        if (!m.is_object()) {
            err = "each message must be an object";
            return false;
        }
        std::string role = m.get_string("role");
        if (role.empty()) {
            err = "each message must have a string role";
            return false;
        }
        if (role == "developer") role = "system";
        Json out = Json::object();
        out["role"] = role;
        // the content as text (serve/frontend.py _text_of): none is empty, an object is a list of one, the text parts
        // joined (type text, input_text or none); images and documents come in a later phase
        const Json* content = m.get("content");
        if (!content || content->is_null()) out["content"] = "";
        else if (content->is_string()) out["content"] = *content;
        else if (content->is_array() || content->is_object()) {
            Json parts = Json::array();
            if (content->is_object()) parts.push_back(*content);
            else parts = *content;
            std::string text;
            for (const Json& part : parts.items()) {
                if (!part.is_object()) continue;
                const Json* type = part.get("type");
                if (type && !(type->is_string() && (type->str() == "text" || type->str() == "input_text"))) {
                    if (type->is_string() && type->str().find("image") != std::string::npos) {
                        err = "images are not supported by this front yet";
                        return false;
                    }
                    continue;
                }
                const Json* t = part.get("text");
                if (t && !t->is_null() && !t->is_string()) {
                    err = "content text must be a string";
                    return false;
                }
                if (t && t->is_string()) text += t->str();
            }
            out["content"] = text;
        } else {
            err = "content must be a string, list, or object";
            return false;
        }
        if (role == "tool") out["_call_id"] = m.get("tool_call_id") ? *m.get("tool_call_id") : Json();
        if (const Json* rc = m.get("reasoning_content"); rc && rc->is_string() && !rc->str().empty()) out["reasoning_content"] = *rc;
        if (const Json* calls = m.get("tool_calls"); calls && calls->is_array() && !calls->empty()) {
            Json list = Json::array();
            for (const Json& c : calls->items()) {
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
                list.push_back(call);
            }
            out["tool_calls"] = list;
        }
        messages.push_back(out);
    }
    if (const Json* ts = req.get("tools"); ts && ts->is_array() && !ts->empty()) {
        tools = Json::array();
        for (const Json& t : ts->items()) tools.push_back(t.get_string("type") == "function" && t.get("function") ? *t.get("function") : t);
    }
    // thinking: off from any switch; on is the template's default and is not passed
    const Json* tk = req.get("chat_template_kwargs");
    bool off = req.get("enable_thinking") && req.get("enable_thinking")->is_bool() && !req.get("enable_thinking")->as_bool();
    if (const Json* r = req.get("reasoning"); r && r->is_object() && r->get("enabled") && r->get("enabled")->is_bool() && !r->get("enabled")->as_bool())
        off = true;
    if (tk && tk->is_object()) {
        const Json* th = tk->get("thinking");
        const Json* et = tk->get("enable_thinking");
        if (th) off = off || (th->is_bool() && !th->as_bool());
        else if (et) off = off || (et->is_bool() && !et->as_bool());
    }
    if (off) kwargs["enable_thinking"] = false;
    return true;
}

bool Front::start(const FrontConfig& cfg, std::string& err) {
    cfg_ = cfg;
    if (!vocab_.load_pack(cfg.pack, err)) return false;
    core::ModelFile m;
    std::vector<uint8_t> tbytes;
    if (!m.open(cfg.pack, err) || !m.read("tokenizer/chat_template.jinja", tbytes, err)) {
        err = cfg.pack + ": no chat template (" + err + ")";
        return false;
    }
    if (!tmpl_.parse(std::string((const char*) tbytes.data(), tbytes.size()), err)) {
        err = "the chat template: " + err;
        return false;
    }
    // the family: llama writes Llama 3's turns, the others ChatML (serve/models/decoder.py)
    std::string arch;
    {
        std::string src, e2;
        if (m.load_meta(e2) && m.tensor_source(src, e2)) {
            const GgufFile g(src);
            if (const MetaValue* a = g.get("general.architecture")) arch = a->s;
        }
    }
    std::vector<std::string> stop_texts;
    if (arch == "llama") {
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
    if (cfg.engine_exe.empty()) return true;   // the routes that need no engine only (tests)
    std::vector<std::string> args{"--model", cfg.pack};
    args.insert(args.end(), cfg.engine_args.begin(), cfg.engine_args.end());
    if (!engine_.start(cfg.engine_exe, args, cfg.engine_log, err)) return false;
    for (const int32_t id : engine_.eos_ids())
        if (std::find(eos_ids_.begin(), eos_ids_.end(), id) == eos_ids_.end()) eos_ids_.push_back(id);
    return true;
}

bool Front::serve(std::string& err) {
    if (!server_.listen(cfg_.host, cfg_.port, err)) return false;
    std::printf("[front] ready    http://%s:%d/v1  model %s  ctx=%lld\n", cfg_.host.c_str(), server_.port(), cfg_.alias.c_str(),
                (long long) engine_.context());
    std::fflush(stdout);
    server_.serve([this](const http::Request& rq, http::Response& rs) { handle(rq, rs); });
    return true;
}

void Front::stop() {
    server_.stop();
    engine_.close();
}

void Front::json_reply(http::Response& res, int status, const Json& body) { res.send(status, "application/json", body.dump()); }

void Front::error_reply(http::Response& res, int status, const std::string& message, const char* type) {
    Json e = Json::object();
    e["error"] = Json::object();
    e["error"]["message"] = message;
    e["error"]["type"] = type;
    e["error"]["code"] = status;
    json_reply(res, status, e);
}

bool Front::render(const Json& body, std::string& prompt, std::string& err) {
    Json messages, tools, kwargs;
    if (!openai_to_template(body, messages, tools, kwargs, err)) return false;
    Json vars = Json::object();
    vars["messages"] = messages;
    vars["tools"] = tools;
    vars["add_generation_prompt"] = true;
    vars["bos_token"] = bos_text_;
    vars["eos_token"] = eos_text_;
    for (const auto& [k, v] : kwargs.members()) vars[k] = v;
    return tmpl_.render(vars, prompt, err);
}

void Front::apply_template(http::Response& res, const Json& body) {
    std::string prompt, err;
    if (!render(body, prompt, err)) return error_reply(res, 400, err);
    Json out = Json::object();
    out["prompt"] = prompt;
    json_reply(res, 200, out);
}

void Front::completions(const http::Request& req, http::Response& res, const Json& body) {
    (void) req;
    const Json* p = body.get("prompt");
    if (!p || !p->is_string()) return error_reply(res, 400, "prompt must be a string");
    if (!engine_.alive()) return error_reply(res, 503, "the engine is not running", "server_error");
    GenRequest g;
    g.text = p->str();
    const int64_t want = body.get_int("max_tokens", body.get_int("max_completion_tokens", -1));
    g.clip = want <= 0;
    g.max_new = want > 0 ? want : engine_.context();
    // sampling keys as the Python front sends them (serve/engine/process.py sampling_keys)
    if (const Json* t = body.get("temperature"); t && t->is_number() && t->as_number() > 0) g.keys.emplace_back("temperature", py_float(t->as_number()));
    if (const Json* v = body.get("top_p"); v && v->is_number()) g.keys.emplace_back("top_p", py_float(v->as_number()));
    if (const Json* v = body.get("top_k"); v && v->is_number() && v->as_number() == (double) v->as_int()) g.keys.emplace_back("top_k", std::to_string(v->as_int()));
    if (const Json* v = body.get("min_p"); v && v->is_number()) g.keys.emplace_back("min_p", py_float(v->as_number()));
    if (const Json* v = body.get("seed"); v && v->is_number() && v->as_number() == (double) v->as_int()) g.keys.emplace_back("seed", std::to_string(v->as_int()));
    StopMatcher stops;
    if (const Json* s = body.get("stop")) {
        if (s->is_string() && !s->str().empty()) stops.stops.push_back(s->str());
        else if (s->is_array())
            for (const Json& x : s->items())
                if (x.is_string() && !x.str().empty()) stops.stops.push_back(x.str());
    }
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
    std::lock_guard<std::mutex> lk(gen_mu_);
    if (stream && !res.sse_begin()) return;
    GenDone done;
    std::string err;
    bool err_request = false;
    const bool ok = engine_.generate(g, [&](const GenEvent& e) {
        if (e.kind == GenEvent::Kind::Counted) prompt_tokens = e.a;
        if (e.kind == GenEvent::Kind::Heartbeat) {
            if (res.client_gone() || (stream && !res.sse_comment("keep-alive"))) {
                client_gone = true;
                return false;
            }
            return true;
        }
        if (e.kind != GenEvent::Kind::Token) return true;
        ++generated;
        if (std::find(eos_ids_.begin(), eos_ids_.end(), (int32_t) e.a) != eos_ids_.end()) {
            finish = "stop";
            return false;
        }
        bool hit = false;
        const std::string piece = stops.feed(detok.push((int32_t) e.a), hit);
        if (stream && !piece.empty() && !res.sse_data(chunk(piece, nullptr).dump())) {
            client_gone = true;
            return false;
        }
        text += piece;
        if (hit) {
            finish = "stop";
            stopped_by_text = true;
            return false;
        }
        return true;
    }, done, err, err_request);
    if (!ok) {
        if (stream) {
            Json e = Json::object();
            e["error"] = Json::object();
            e["error"]["message"] = err;
            res.sse_data(e.dump());
            return;
        }
        return error_reply(res, err_request ? 400 : 500, err, err_request ? "invalid_request_error" : "server_error");
    }
    if (client_gone) return;
    if (!stopped_by_text && finish != "stop") {   // the run's own end: what is held is text
        std::string rest = detok.flush() + stops.flush();
        if (stream && !rest.empty()) res.sse_data(chunk(rest, nullptr).dump());
        text += rest;
        finish = done.finish == "stop" ? "stop" : "length";
    }
    if (prompt_tokens == 0) prompt_tokens = done.prompt;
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

void Front::handle(const http::Request& req, http::Response& res) {
    if (!cfg_.api_key.empty() && req.method != "OPTIONS" && req.path != "/health") {
        const std::string* auth = req.header("authorization");
        const std::string* xkey = req.header("x-api-key");
        const bool ok = (auth && *auth == "Bearer " + cfg_.api_key) || (xkey && *xkey == cfg_.api_key);
        if (!ok) return error_reply(res, 401, "a valid API key is required", "authentication_error");
    }
    std::string path = req.path;
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    if (req.method == "GET") {
        if (path == "/health") {
            Json h = Json::object();
            h["status"] = "ok";
            return json_reply(res, 200, h);
        }
        if (path == "/v1/models" || path == "/models") {
            Json m = Json::object();
            m["id"] = cfg_.alias;
            m["object"] = "model";
            m["created"] = now_s();
            m["owned_by"] = "graphite";
            m["context_length"] = engine_.context();
            Json out = Json::object();
            out["object"] = "list";
            out["data"] = Json::array();
            out["data"].push_back(m);
            return json_reply(res, 200, out);
        }
        return error_reply(res, 404, "no route " + path);
    }
    if (req.method != "POST") return error_reply(res, 405, "method not allowed");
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
    return error_reply(res, 404, "no route " + path);
}

}  // namespace basalt::front
