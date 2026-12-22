// src/front/dialect.cpp - the decoder family's output parser (include/basalt/front/dialect.hpp), a line-by-line port
// of serve/models/decoder.py DecoderParser.
#include "basalt/front/dialect.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <random>

namespace basalt::front {
namespace {

const std::string kThink = "<think>", kThinkEnd = "</think>", kCall = "<tool_call>", kCallEnd = "</tool_call>",
                  kPythonTag = "<|python_tag|>";

bool starts(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }

std::string lstrip_nl(const std::string& s) {
    size_t i = 0;
    while (i < s.size() && s[i] == '\n') ++i;
    return s.substr(i);
}
std::string rstrip_nl(const std::string& s) {
    size_t n = s.size();
    while (n > 0 && s[n - 1] == '\n') --n;
    return s.substr(0, n);
}
bool ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }
std::string strip(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && ws(s[a])) ++a;
    while (b > a && ws(s[b - 1])) --b;
    return s.substr(a, b - a);
}
std::string lstrip(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && ws(s[a])) ++a;
    return s.substr(a);
}
bool has_text(const std::string& s) { return !strip(s).empty(); }

}  // namespace

std::string new_call_id() {
    thread_local std::mt19937_64 rng(std::random_device{}());   // every connection thread makes ids
    static std::atomic<uint64_t> n{0};
    char b[40];
    const uint64_t x = rng() ^ (++n * 0x9E3779B97F4A7C15ull), y = rng();
    std::snprintf(b, sizeof b, "call_%016llx%08llx", (unsigned long long) x, (unsigned long long) (y & 0xFFFFFFFFull));
    return b;
}

bool call_of(const std::string& text_in, const char* args_key, ToolCall& out) {
    std::string text = text_in;
    if (!starts(text, "{") && text.find('{') != std::string::npos) text = text.substr(text.find('{'));
    Json obj;
    std::string err;
    if (!Json::parse(text, obj, err) || !obj.is_object()) return false;
    const Json* name = obj.get("name");
    if (!name || !name->is_string()) return false;
    const Json* args = obj.get(args_key);
    if (!args) args = obj.get("arguments");
    if (!args) args = obj.get("parameters");
    Json a = args ? *args : Json::object();
    if (a.is_string()) {   // some fine-tunes write the arguments as a JSON string
        Json parsed;
        if (!Json::parse(a.str(), parsed, err)) return false;
        a = parsed;
    }
    out.id = new_call_id();
    out.name = name->str();
    out.arguments = a.is_object() ? a : Json::object();
    return true;
}

size_t hold_back(const std::string& text, const std::vector<std::string>& tags) {
    size_t longest = 0;
    for (const auto& t : tags) longest = std::max(longest, t.size());
    for (size_t k = std::min(text.size(), longest > 0 ? longest - 1 : 0); k > 0; --k)
        for (const auto& t : tags)
            if (t.size() > k && t.compare(0, k, text, text.size() - k, k) == 0) return k;
    return 0;
}

DecoderParser::DecoderParser(bool thinking, bool tools, bool stream_tools, bool llama)
    : state_(thinking ? S::Reasoning : S::Content), tools_(tools), stream_tools_(stream_tools), llama_(llama) {}

void DecoderParser::emit(std::vector<Event>& out, size_t upto) {
    if (upto == 0) return;
    if (state_ == S::Content && has_text(buf_.substr(0, upto))) lead_ = false;
    Event e;
    e.kind = state_ == S::Reasoning ? Event::Kind::Reasoning : Event::Kind::Content;
    e.text = buf_.substr(0, upto);
    out.push_back(std::move(e));
    buf_.erase(0, upto);
}

void DecoderParser::call(std::vector<Event>& out, ToolCall c) {
    if (stream_tools_) {
        Event s;
        s.kind = Event::Kind::ToolStart;
        s.call = c;
        out.push_back(s);
        Event a;
        a.kind = Event::Kind::ToolArgs;
        a.text = c.arguments.dump_py(false);
        a.call = c;
        out.push_back(a);
    }
    Event e;
    e.kind = Event::Kind::ToolCall;
    e.call = std::move(c);
    out.push_back(std::move(e));
}

bool DecoderParser::step(std::vector<Event>& out, bool final) {
    if (state_ == S::Reasoning) {
        if (starts(buf_, kThink)) buf_.erase(0, kThink.size());
        const size_t end = buf_.find(kThinkEnd);
        if (end != std::string::npos) {
            emit(out, end);
            buf_ = lstrip_nl(buf_.substr(kThinkEnd.size()));
            state_ = S::Content;
            return true;
        }
        // a tag split across pieces waits: the opener the model may write itself, and the close
        emit(out, buf_.size() - (final ? 0 : hold_back(buf_, {kThinkEnd, kThink})));
        return false;
    }
    if (state_ == S::Content) {
        if (lead_) {
            buf_ = lstrip_nl(buf_);
            if (starts(buf_, kThinkEnd)) buf_ = lstrip_nl(buf_.substr(kThinkEnd.size()));   // a template that opened the block itself
            if (buf_.empty()) return false;
        }
        if (tools_ && llama_ && lead_) {
            const std::string head = starts(buf_, kPythonTag) ? buf_.substr(kPythonTag.size()) : buf_;
            if (starts(lstrip(head), "{") || (!final && starts(kPythonTag, buf_))) {
                state_ = S::Call;   // a reply that may be a call: held until it ends
                return true;
            }
        }
        if (tools_ && !llama_) {
            const size_t at = buf_.find(kCall);
            if (at != std::string::npos) {
                const std::string head = rstrip_nl(buf_.substr(0, at));
                if (!head.empty()) {
                    lead_ = false;
                    Event e;
                    e.kind = Event::Kind::Content;
                    e.text = head;
                    out.push_back(std::move(e));
                }
                buf_.erase(0, at + kCall.size());
                state_ = S::Call;
                return true;
            }
            if (final) {
                emit(out, buf_.size());
                return false;
            }
            // the newlines ahead of a call are the format's: they wait for what follows
            const size_t keep = hold_back(buf_, {kCall});
            emit(out, rstrip_nl(buf_.substr(0, buf_.size() - keep)).size());
            return false;
        }
        emit(out, buf_.size());
        return false;
    }
    // state call
    if (llama_) {
        if (!final) return false;
        const std::string text = starts(buf_, kPythonTag) ? buf_.substr(kPythonTag.size()) : buf_;
        ToolCall c;
        const bool ok = call_of(strip(text), "parameters", c);
        buf_.clear();
        state_ = S::Content;
        if (!ok) {   // it was text after all
            Event e;
            e.kind = Event::Kind::Content;
            e.text = text;
            out.push_back(std::move(e));
        } else {
            call(out, std::move(c));
        }
        return false;
    }
    const size_t end = buf_.find(kCallEnd);
    if (end == std::string::npos) {
        if (final) {   // a block the reply never closed: its text as it was written
            ToolCall c;
            if (call_of(strip(buf_), "arguments", c)) call(out, std::move(c));
            else {
                Event e;
                e.kind = Event::Kind::Content;
                e.text = kCall + buf_;
                out.push_back(std::move(e));
            }
            buf_.clear();
            state_ = S::Content;
        }
        return false;
    }
    const std::string body = strip(buf_.substr(0, end));
    buf_ = lstrip_nl(buf_.substr(end + kCallEnd.size()));
    state_ = S::Content;
    ToolCall c;
    if (call_of(body, "arguments", c)) call(out, std::move(c));
    else {
        Event e;
        e.kind = Event::Kind::Content;
        e.text = kCall + body + kCallEnd;
        out.push_back(std::move(e));
    }
    return true;
}

std::vector<Event> DecoderParser::feed(const std::string& delta) {
    buf_ += delta;
    std::vector<Event> out;
    while (!buf_.empty() && step(out, false)) {
    }
    return out;
}

std::vector<Event> DecoderParser::finish() {
    std::vector<Event> out;
    while (!buf_.empty() && step(out, true)) {
    }
    if (!buf_.empty()) step(out, true);
    return out;
}

}  // namespace basalt::front
