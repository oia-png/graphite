// src/front/mistral5.cpp - Mistral 5's chat dialect (include/basalt/front/mistral5.hpp), a port of serve/models/mistral5.py.
// A conversation renders as
//   <s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][tools json][/AVAILABLE_TOOLS]
//   [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]user[/INST][THINK]T[/THINK]answer</s>
//   [INST]user[/INST][TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]result[/TOOL_RESULTS]
// without the line ends: the tools and the settings ahead of the first user turn, consecutive messages of a user or of the
// assistant as one turn, their texts a blank line apart.
#include "basalt/front/mistral5.hpp"

#include <cstddef>
#include <utility>

namespace basalt::front {
namespace {

const std::string kEos = kMistral5Eos, kThink = kMistral5Think, kThinkEnd = kMistral5ThinkEnd, kCall = "[TOOL_CALLS]", kArgs = "[ARGS]";

struct Piece {
    enum class Kind { Text, Picture, Thought } kind;
    std::string text;
};
using Pieces = std::vector<Piece>;

// a message's content as its pieces; text parts beside each other are one text, as the instruct tokenizer reads them
Pieces pieces_of(const Json* content) {
    Pieces out;
    if (!content) return out;
    if (content->is_string()) {
        if (!content->str().empty()) out.push_back({Piece::Kind::Text, content->str()});
        return out;
    }
    for (const Json& part : content->items()) {
        const std::string text = part.get_string("text");
        if (part.get_string("type") == "image") out.push_back({Piece::Kind::Picture, {}});
        else if (text.empty()) continue;
        else if (!out.empty() && out.back().kind == Piece::Kind::Text) out.back().text += text;
        else out.push_back({Piece::Kind::Text, text});
    }
    return out;
}

bool has_picture(const Pieces& pieces) {
    for (const Piece& p : pieces)
        if (p.kind == Piece::Kind::Picture) return true;
    return false;
}

// one message's pieces after those of its turn: a blank line between its text and the text right before it, none after a
// picture or a thinking block
void join(Pieces& turn, Pieces message) {
    for (size_t n = 0; n < message.size(); ++n) {
        if (message[n].kind == Piece::Kind::Text && !turn.empty() && turn.back().kind == Piece::Kind::Text)
            turn.back().text += (n == 0 ? "\n\n" : "") + message[n].text;
        else turn.push_back(std::move(message[n]));
    }
}

Json tool_entry(const Json& tool) {
    const auto member = [&](const char* key, Json none) { return tool.get(key) ? *tool.get(key) : std::move(none); };
    Json fn = Json::object();
    fn["name"] = member("name", "");
    fn["description"] = member("description", "");
    fn["parameters"] = member("parameters", Json::object());
    Json out = Json::object();
    out["type"] = "function";
    out["function"] = std::move(fn);
    return out;
}

// a call's arguments as JSON text; text that is no JSON is the string it is
std::string arguments_text(const Json* arguments) {
    if (!arguments) return "{}";
    Json parsed;
    std::string err;
    if (arguments->is_string() && Json::parse(arguments->str(), parsed, err)) return parsed.dump_py(false);
    return arguments->dump_py(false);
}

// the prompt as it grows: control tokens, and data, whose spans are plain text
struct Prompt {
    Rendered& out;
    void control(const std::string& token) { out.text += token; }
    void data(const std::string& text) {
        if (text.empty()) return;
        out.plain.emplace_back(out.text.size(), out.text.size() + text.size());
        out.text += text;
    }
    void write(const Pieces& pieces) {
        for (const Piece& p : pieces) {
            if (p.kind == Piece::Kind::Picture) control(kMistral5Image);
            else if (p.kind == Piece::Kind::Text) data(p.text);
            else {
                control(kThink);
                data(p.text);
                control(kThinkEnd);
            }
        }
    }
};

std::string strip(const std::string& s) {
    const char* const blank = " \t\n\r\v\f";
    const size_t a = s.find_first_not_of(blank), b = s.find_last_not_of(blank);
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

}  // namespace

bool mistral5_render(const Json& messages, const Json& tools, const Json& enable_thinking, const std::string& reasoning_effort,
                     bool preserve_thinking, const Json& json_schema, Rendered& out, std::string& err) {
    const bool off = enable_thinking.is_bool() && !enable_thinking.as_bool();
    const std::string effort = off ? "low" : reasoning_effort.empty() ? "high" : reasoning_effort;
    if (effort != "low" && effort != "high" && effort != "max") {
        err = "reasoning_effort '" + effort + "': use one of low, high, max";
        return false;
    }
    const std::vector<Json>& all = messages.items();
    std::ptrdiff_t last_user = -1;
    for (size_t i = 0; i < all.size(); ++i)
        if (all[i].get_string("role") == "user") last_user = (std::ptrdiff_t) i;
    out = Rendered{};
    Prompt prompt{out};
    prompt.control("<s>");
    bool head_done = false;
    for (size_t i = 0, end = 0; i < all.size(); i = end) {
        const std::string role = all[i].get_string("role");
        end = i + 1;
        while ((role == "user" || role == "assistant") && end < all.size() && all[end].get_string("role") == role) ++end;
        if (role == "system") {
            const Pieces text = pieces_of(all[i].get("content"));
            if (has_picture(text)) {
                err = "a system prompt cannot hold an image";
                return false;
            }
            prompt.control("[SYSTEM_PROMPT]");
            prompt.write(text);
            prompt.control("[/SYSTEM_PROMPT]");
        } else if (role == "user") {
            if (!std::exchange(head_done, true)) {
                if (!tools.empty()) {
                    Json list = Json::array();
                    for (const Json& t : tools.items()) list.push_back(tool_entry(t));
                    prompt.control("[AVAILABLE_TOOLS]");
                    prompt.data(list.dump_py(false));
                    prompt.control("[/AVAILABLE_TOOLS]");
                }
                Json settings = Json::object();   // its names in order, as the instruct tokenizer sorts them
                if (!json_schema.is_null()) settings["json_schema"] = json_schema;
                settings["reasoning_effort"] = effort;
                prompt.control("[MODEL_SETTINGS]");
                prompt.data(settings.dump_py(false));
                prompt.control("[/MODEL_SETTINGS]");
            }
            Pieces turn;
            for (size_t n = i; n < end; ++n) join(turn, pieces_of(all[n].get("content")));
            // text and then its one picture: the picture leads
            if (turn.size() == 2 && turn[1].kind == Piece::Kind::Picture && turn[0].kind == Piece::Kind::Text) std::swap(turn[0], turn[1]);
            prompt.control("[INST]");
            prompt.write(turn);
            prompt.control("[/INST]");
        } else if (role == "assistant") {
            Pieces reply;
            for (size_t n = i; n < end; ++n) {
                const std::string thought = all[n].get_string("reasoning_content");
                if (!thought.empty() && (preserve_thinking || (std::ptrdiff_t) n > last_user)) reply.push_back({Piece::Kind::Thought, thought});
                Pieces text = pieces_of(all[n].get("content"));
                if (has_picture(text)) {
                    err = "an assistant message cannot hold an image";
                    return false;
                }
                join(reply, std::move(text));
            }
            if (!reply.empty() && reply.back().kind == Piece::Kind::Text) {
                std::string& last = reply.back().text;
                last.erase(last.find_last_not_of(' ') + 1);
            }
            prompt.write(reply);
            for (size_t n = i; n < end; ++n) {
                const Json* calls = all[n].get("tool_calls");
                if (!calls) continue;
                for (const Json& call : calls->items()) {
                    const Json& fn = call.get("function") ? *call.get("function") : call;
                    prompt.control(kCall);
                    prompt.data(fn.get_string("name"));
                    prompt.control(kArgs);
                    prompt.data(arguments_text(fn.get("arguments")));
                }
            }
            prompt.control(kEos);
        } else if (role == "tool") {
            prompt.control("[TOOL_RESULTS]");
            prompt.write(pieces_of(all[i].get("content")));   // a picture in a result keeps its place
            prompt.control("[/TOOL_RESULTS]");
        } else {
            err = "unknown role '" + role + "'";
            return false;
        }
    }
    return true;
}

std::string mistral5_effort(const std::string& level) {
    if (level == "minimal") return "low";
    if (level == "medium") return "high";
    if (level == "xhigh") return "max";
    return level;
}

Json mistral5_schema(const Json& response_format) {
    const std::string kind = response_format.get_string("type");
    if (kind == "json_schema") return *response_format.get("json_schema")->get("schema");
    if (kind != "json_object") return {};
    Json any = Json::object(), object = Json::object(), array = Json::object();
    object["type"] = "object";
    array["type"] = "array";
    any["anyOf"] = Json::array();
    any["anyOf"].push_back(object);
    any["anyOf"].push_back(array);
    return any;
}

std::string mistral5_call_opening(const std::string& name) { return name.empty() ? kCall : kCall + name + kArgs; }

// ---- the reply

void Mistral5Parser::emit(std::vector<Event>& out, Event::Kind kind, std::string text) {
    if (kind == Event::Kind::Content && lead_) text.erase(0, text.find_first_not_of('\n'));
    if (text.empty()) return;
    if (kind == Event::Kind::Content) lead_ = false;
    out.push_back({kind, std::move(text), {}});
}

// the text that can no longer be the start of a marker
void Mistral5Parser::emit_ready(std::vector<Event>& out, Event::Kind kind) {
    static const std::vector<std::string> markers = {kThink, kThinkEnd, kCall, kArgs, kEos};
    const size_t n = buf_.size() - hold_back(buf_, markers);
    emit(out, kind, buf_.substr(0, n));
    buf_.erase(0, n);
}

// arguments that are no JSON object make no call: the text goes out as the model wrote it
void Mistral5Parser::end_call(std::vector<Event>& out) {
    const std::string raw = strip(args_);
    Json arguments = Json::object();
    std::string err;
    if ((raw.empty() || Json::parse(raw, arguments, err)) && arguments.is_object()) {
        call_.arguments = std::move(arguments);
        out.push_back({Event::Kind::ToolCall, {}, call_});
    } else {
        emit(out, Event::Kind::Content, kCall + call_.name + kArgs + raw);
    }
    named_ = in_string_ = escaped_ = false;
    args_.clear();
}

// Where the next call starts in a call's arguments: the first [TOOL_CALLS] outside a JSON string (npos: none). The same
// characters inside a string are the arguments' own text, as when a tool is given code that quotes them. A held-back tail
// is read again with the text after it: a marker's head holds no quote and no backslash, so the state stays right.
size_t Mistral5Parser::next_call() {
    for (size_t i = 0; i < buf_.size(); ++i) {
        const char c = buf_[i];
        if (in_string_) {
            if (escaped_) escaped_ = false;
            else if (c == '\\') escaped_ = true;
            else if (c == '"') in_string_ = false;
        } else if (c == '"') {
            in_string_ = true;
        } else if (c == '[' && buf_.compare(i, kCall.size(), kCall) == 0) {
            return i;
        }
    }
    return std::string::npos;
}

bool Mistral5Parser::step(std::vector<Event>& out) {
    if (buf_.empty()) return false;
    if (state_ == S::Reasoning) {
        const size_t end = buf_.find(kThinkEnd);
        if (end == std::string::npos) {
            emit_ready(out, Event::Kind::Reasoning);
            return false;
        }
        emit(out, Event::Kind::Reasoning, buf_.substr(0, end));
        buf_.erase(0, end + kThinkEnd.size());
        state_ = S::Content;
        return true;
    }
    if (state_ == S::Content) {
        const size_t think = buf_.find(kThink), call = buf_.find(kCall);
        if (think == std::string::npos && call == std::string::npos) {
            emit_ready(out, Event::Kind::Content);
            return false;
        }
        if (think < call) {
            emit(out, Event::Kind::Content, buf_.substr(0, think));
            buf_.erase(0, think + kThink.size());
            state_ = S::Reasoning;
            return true;
        }
        std::string text = buf_.substr(0, call);
        if (lead_) text.erase(text.find_last_not_of('\n') + 1);   // no answer before the call: the newlines are format too
        emit(out, Event::Kind::Content, std::move(text));
        buf_.erase(0, call + kCall.size());
        state_ = S::Call;
        return true;
    }
    if (!named_) {
        const size_t at = buf_.find(kArgs);
        if (at == std::string::npos) return false;
        call_ = {new_call_id(), strip(buf_.substr(0, at)), Json::object()};
        named_ = true;
        buf_.erase(0, at + kArgs.size());
        if (stream_tools_) out.push_back({Event::Kind::ToolStart, {}, call_});
        return true;
    }
    static const std::vector<std::string> ends = {kCall, kEos};
    const size_t next = next_call(), n = next != std::string::npos ? next : buf_.size() - hold_back(buf_, ends);
    if (n > 0) {
        const std::string piece = buf_.substr(0, n);
        args_ += piece;
        buf_.erase(0, n);
        if (stream_tools_) out.push_back({Event::Kind::ToolArgs, piece, call_});
    }
    if (next == std::string::npos) return false;
    end_call(out);
    buf_.erase(0, kCall.size());
    return true;
}

std::vector<Event> Mistral5Parser::feed(const std::string& delta) {
    buf_ += delta;
    std::vector<Event> out;
    while (step(out)) {
    }
    return out;
}

std::vector<Event> Mistral5Parser::finish() {
    std::vector<Event> out = feed({});
    if (state_ == S::Call && named_) {
        args_ += std::exchange(buf_, {});
        end_call(out);
    } else if (state_ == S::Call) {
        buf_.insert(0, kCall);   // a call cut off in its name is text
    }
    if (state_ == S::Call) state_ = S::Content;
    emit(out, state_ == S::Reasoning ? Event::Kind::Reasoning : Event::Kind::Content, std::exchange(buf_, {}));
    return out;
}

}  // namespace basalt::front
