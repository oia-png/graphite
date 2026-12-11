// src/front/qwen4.cpp - Qwen4's chat encoder (include/basalt/front/qwen4.hpp), a line-by-line port of
// serve/models/qwen4_encoding.py (vendored from Qwen/Qwen4-35B-A3B, Apache-2.0; the license text is in
// THIRD_PARTY_LICENSES).
#include "basalt/front/qwen4.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace basalt::front {
namespace {

const std::string IM_START = "<|im_start|>", IM_END = "<|im_end|>", TOOL_CALL_O = "<tool_call>", TOOL_CALL_C = "</tool_call>",
                  THINK_O = "<think>", THINK_C = "</think>", VISION_START = "<|vision_start|>", VISION_END = "<|vision_end|>",
                  IMAGE_PAD = "<|image_pad|>", VIDEO_PAD = "<|video_pad|>", AUDIO_START = "<|audio_start|>",
                  AUDIO_END = "<|audio_end|>", AUDIO_PAD = "<|audio_pad|>";

struct Seg {
    std::string text;
    bool special;
};

struct Fail : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Python's str.isspace over UTF-8: the whitespace code points str.strip() removes
size_t ws_len_at(const std::string& s, size_t i) {
    const unsigned char c = (unsigned char) s[i];
    if (c == ' ' || (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x1F)) return 1;
    const auto at = [&](const char* u) { return s.compare(i, std::char_traits<char>::length(u), u) == 0; };
    static const char* wide[] = {"\xC2\x85", "\xC2\xA0", "\xE1\x9A\x80", "\xE2\x80\xA8", "\xE2\x80\xA9", "\xE2\x80\xAF", "\xE2\x81\x9F",
                                 "\xE3\x80\x80"};
    for (const char* u : wide)
        if (at(u)) return std::char_traits<char>::length(u);
    if ((unsigned char) s[i] == 0xE2 && i + 2 < s.size() && (unsigned char) s[i + 1] == 0x80 && (unsigned char) s[i + 2] >= 0x80 &&
        (unsigned char) s[i + 2] <= 0x8A)
        return 3;   // U+2000..U+200A
    return 0;
}
// the start of the trailing whitespace (walking back over whole code points)
size_t ws_tail(const std::string& s) {
    size_t end = s.size();
    while (end > 0) {
        size_t start = end - 1;
        while (start > 0 && ((unsigned char) s[start] & 0xC0) == 0x80) --start;   // the code point's first byte
        if (ws_len_at(s, start) != end - start) break;
        end = start;
    }
    return end;
}
std::string lstrip_py(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        const size_t n = ws_len_at(s, i);
        if (!n) break;
        i += n;
    }
    return s.substr(i);
}
std::string rstrip_py(const std::string& s) { return s.substr(0, ws_tail(s)); }
std::string strip_py(const std::string& s) { return rstrip_py(lstrip_py(s)); }

// Python's repr of a str (error messages)
std::string pyrepr(const std::string& s) { return "'" + s + "'"; }

void sp(std::vector<Seg>& segs, const std::string& text) {
    if (!text.empty()) segs.push_back({text, true});
}
void dt(std::vector<Seg>& segs, const std::string& text) {
    if (!text.empty()) segs.push_back({text, false});
}

std::string as_text(const Json& v) { return v.is_string() ? v.str() : v.dump_py(false); }

void render_content(std::vector<Seg>& segs, const Json* content) {
    if (!content || content->is_null()) return;
    if (content->is_string()) {
        dt(segs, content->str());
        return;
    }
    if (content->is_array()) {
        for (const Json& part : content->items()) {
            if (part.is_string()) {
                dt(segs, part.str());
                continue;
            }
            const std::string ptype = part.get_string("type");
            if (ptype == "text") dt(segs, part.get_string("text"));
            else if (ptype == "image" || ptype == "image_url") sp(segs, VISION_START + IMAGE_PAD + VISION_END);
            else if (ptype == "video" || ptype == "video_url") sp(segs, VISION_START + VIDEO_PAD + VISION_END);
            else if (ptype == "audio" || ptype == "audio_url") sp(segs, AUDIO_START + AUDIO_PAD + AUDIO_END);
            else throw Fail("unsupported content part type: " + (part.get("type") ? pyrepr(ptype) : std::string("None")));
        }
        return;
    }
    dt(segs, as_text(*content));
}

std::string reasoning_to_text(const Json* r) {
    if (!r || r->is_null()) return "";
    if (r->is_string()) return r->str();
    if (r->is_array()) {
        std::string out;
        for (const Json& part : r->items()) {
            if (part.is_string()) out += part.str();
            else if (part.is_object() && (!part.get("type") || part.get("type")->is_null() || part.get_string("type") == "text"))
                out += part.get_string("text");
            else out += as_text(part);
        }
        return out;
    }
    return as_text(*r);
}

std::vector<std::pair<std::string, Json>> normalize_arguments(const Json* args_in) {
    std::vector<std::pair<std::string, Json>> pairs;
    if (!args_in || args_in->is_null()) return pairs;
    Json args = *args_in;
    if (args.is_string()) {
        const std::string s = strip_py(args.str());
        if (s.empty()) return pairs;
        Json parsed;
        std::string err;
        if (!Json::parse(s, parsed, err)) throw Fail("tool arguments not valid JSON: " + pyrepr(args.str()));
        args = parsed;
    }
    if (args.is_object()) {
        for (const auto& kv : args.members()) pairs.push_back(kv);
        return pairs;
    }
    if (args.is_array()) {
        for (const Json& item : args.items()) {
            if (!item.is_object()) throw Fail("list argument element must be dict, got " + item.dump_py(false));
            for (const auto& kv : item.members()) pairs.push_back(kv);
        }
        return pairs;
    }
    throw Fail("unsupported arguments type");
}

void tool_call_segments(std::vector<Seg>& segs, const Json& tc) {
    const Json* fn = tc.get("function");
    std::string name;
    const Json* arguments = nullptr;
    if (fn && fn->is_object()) {
        name = fn->get("name") ? as_text(*fn->get("name")) : "";
        arguments = fn->get("arguments");
    } else {
        name = tc.get("name") ? as_text(*tc.get("name")) : "";
        arguments = tc.get("arguments");
    }
    const auto pairs = normalize_arguments(arguments);
    std::string body = "<function=" + name + ">\n";
    for (const auto& [k, v] : pairs) body += "<parameter=" + k + ">\n" + as_text(v) + "\n</parameter>\n";
    body += "</function>\n";
    segs.push_back({TOOL_CALL_O + "\n", true});
    segs.push_back({body, false});
    segs.push_back({TOOL_CALL_C, true});
}

void render_tools_block(std::vector<Seg>& segs, const std::vector<Json>& tools) {
    sp(segs,
       "# Tools\n\n"
       "You may call one or more functions to assist with the user query.\n\n"
       "You are provided with function signatures within <tools></tools> XML tags:\n"
       "<tools>\n");
    for (const Json& t : tools) {
        dt(segs, t.dump_py(false));
        sp(segs, "\n");
    }
    sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    sp(segs, TOOL_CALL_O + "\n");
    dt(segs,
       "<function={function-name}>\n"
       "<parameter={parameter-name}>\n"
       "{parameter-value}\n"
       "</parameter>\n"
       "</function>\n");
    sp(segs, TOOL_CALL_C);
}

void render_assistant(std::vector<Seg>& segs, const Json& m, bool thinking_off) {
    (void) thinking_off;
    sp(segs, IM_START + "assistant\n");
    std::vector<Seg> block;
    render_content(block, m.get("content"));
    // the outer whitespace of the content's data, up to the first media or control segment
    for (Seg& s : block) {
        if (s.text.empty()) continue;
        if (s.special) break;
        s.text = lstrip_py(s.text);
        if (!s.text.empty()) break;
    }
    for (auto it = block.rbegin(); it != block.rend(); ++it) {
        if (it->text.empty()) continue;
        if (it->special) break;
        it->text = rstrip_py(it->text);
        if (!it->text.empty()) break;
    }
    const std::string reasoning = strip_py(reasoning_to_text(m.get("reasoning_content")));
    sp(segs, THINK_O);
    dt(segs, reasoning);
    sp(segs, THINK_C);
    for (Seg& s : block) segs.push_back(s);   // emptied segments stay (they render nothing)
    if (const Json* calls = m.get("tool_calls"); calls && calls->is_array())
        for (const Json& tc : calls->items()) tool_call_segments(segs, tc);
    sp(segs, IM_END);
    sp(segs, "\n");
}

// the run of tool results after an assistant turn in the order of its calls, matched by id (left as it is unless
// every result's id matches)
std::vector<Json> reorder_tool_results(const std::vector<Json>& msgs) {
    std::vector<Json> out;
    std::vector<std::pair<std::string, std::pair<int, Json>>> index;   // id -> (1-based position, name)
    size_t i = 0;
    while (i < msgs.size()) {
        const Json& m = msgs[i];
        const std::string role = m.get_string("role");
        if (role == "assistant") {
            index.clear();
            if (const Json* calls = m.get("tool_calls"); calls && calls->is_array()) {
                int position = 0;
                for (const Json& tc : calls->items()) {
                    ++position;
                    if (!tc.is_object()) continue;
                    const Json* id = tc.get("id");
                    if (!id || id->is_null()) continue;
                    const std::string key = id->is_string() ? id->str() : id->dump();
                    if (std::any_of(index.begin(), index.end(), [&](const auto& e) { return e.first == key; })) continue;
                    const Json* fn = tc.get("function");
                    const Json name = fn && fn->is_object() ? (fn->get("name") ? *fn->get("name") : Json()) : (tc.get("name") ? *tc.get("name") : Json());
                    index.push_back({key, {position, name}});
                }
            }
            out.push_back(m);
            ++i;
            continue;
        }
        if (role != "tool") {
            out.push_back(m);
            ++i;
            continue;
        }
        struct Item {
            int pos;
            int off;
            Json msg;
            Json name;
        };
        std::vector<Item> run;
        bool unresolved = false;
        int off = 0;
        while (i < msgs.size() && msgs[i].get_string("role") == "tool") {
            const Json& tm = msgs[i];
            const Json* cid = tm.get("tool_call_id") ? tm.get("tool_call_id") : tm.get("id");
            const std::pair<int, Json>* matched = nullptr;
            if (cid && !cid->is_null()) {
                const std::string key = cid->is_string() ? cid->str() : cid->dump();
                for (const auto& e : index)
                    if (e.first == key) matched = &e.second;
            }
            if (!matched) {
                unresolved = true;
                run.push_back({0, off, tm, Json()});
            } else {
                run.push_back({matched->first, off, tm, matched->second});
            }
            ++off;
            ++i;
        }
        if (unresolved) {
            for (auto& it : run) out.push_back(it.msg);
        } else {
            std::stable_sort(run.begin(), run.end(), [](const Item& a, const Item& b) { return a.pos != b.pos ? a.pos < b.pos : a.off < b.off; });
            for (auto& it : run) {
                Json resolved = it.msg;
                if (!it.name.is_null()) {
                    resolved["tool"] = it.name;
                    if (resolved.contains("name")) resolved["name"] = it.name;
                }
                out.push_back(resolved);
            }
        }
    }
    return out;
}

}  // namespace

bool qwen4_render(const Json& messages, const Json& tools, bool add_generation_prompt, const Json& enable_thinking,
                  const std::string& reasoning_effort, bool preserve_thinking, Rendered& out, std::string& err) {
    try {
        // (enable_thinking, reasoning_effort) -> the effective effort (THINKING_MAPPING)
        if (!enable_thinking.is_null() && !enable_thinking.is_bool())
            throw Fail("unsupported enable_thinking value: " + enable_thinking.dump() + ", expected True, False, or None");
        const std::string e = reasoning_effort;
        if (!e.empty() && e != "xhigh" && e != "high" && e != "low" && e != "off")
            throw Fail("unsupported reasoning_effort value: " + pyrepr(e) + ", expected one of ('xhigh', 'high', 'low', 'off')");
        std::string effort;
        if (enable_thinking.is_null()) effort = e.empty() ? "high" : e;
        else if (!enable_thinking.as_bool()) effort = (e.empty() || e == "off") ? "off" : "";
        else effort = e.empty() ? "high" : (e == "off" ? "" : e);
        if (effort.empty())
            throw Fail(std::string("conflict thinking settings: enable_thinking=") + (enable_thinking.as_bool() ? "True" : "False") +
                       " reasoning_effort=" + pyrepr(e) + " ");
        // the messages: developer as system, reasoning as reasoning_content, reasoning dropped before the last user
        // turn without preserve_thinking, tool results in their calls' order
        std::vector<Json> msgs;
        if (messages.is_array())
            for (const Json& m0 : messages.items()) {
                Json m = m0;
                if (m.get_string("role") == "developer") m["role"] = "system";
                const std::string role = m.get_string("role");
                if (role != "system" && role != "user" && role != "assistant" && role != "tool")
                    throw Fail("unsupported message role: " + pyrepr(role) + ", expected ('system', 'user', 'assistant', 'tool')");
                if (!m.contains("reasoning_content") && m.contains("reasoning")) {
                    m["reasoning_content"] = *m.get("reasoning");
                    m.erase("reasoning");
                }
                msgs.push_back(std::move(m));
            }
        if (!preserve_thinking) {
            int last_user = -1;
            for (int k = (int) msgs.size() - 1; k >= 0; --k)
                if (msgs[(size_t) k].get_string("role") == "user") {
                    last_user = k;
                    break;
                }
            for (int k = 0; k < (int) msgs.size(); ++k)
                if (k < last_user && msgs[(size_t) k].get_string("role") == "assistant") msgs[(size_t) k]["reasoning_content"] = Json::array();
        }
        msgs = reorder_tool_results(msgs);
        // the tools as {type: function, function: {...}}
        std::vector<Json> tools_norm;
        if (tools.is_array())
            for (const Json& t : tools.items()) {
                if (!t.is_object()) throw Fail("unsupported tool spec: " + t.dump_py(false));
                if (t.get_string("type") == "function" && t.contains("function")) tools_norm.push_back(t);
                else {
                    Json w = Json::object();
                    w["type"] = "function";
                    w["function"] = t.contains("function") ? *t.get("function") : t;
                    tools_norm.push_back(w);
                }
            }
        // the effort's instruction leads as a system turn; the tools go into the first system turn
        Json inst = Json::object();
        inst["role"] = "system";
        inst["content"] = "Reasoning effort is set to " + effort + ".";
        msgs.insert(msgs.begin(), inst);
        const int tools_target = tools_norm.empty() ? -1 : 0;
        std::vector<Seg> segs;
        for (size_t i = 0; i < msgs.size(); ++i) {
            const Json& m = msgs[i];
            const std::string role = m.get_string("role");
            if (role == "system") {
                sp(segs, IM_START + "system\n");
                std::vector<Seg> content;
                render_content(content, m.get("content"));
                bool any = false;
                for (const Seg& s : content) {
                    any = any || !s.text.empty();
                    segs.push_back(s);
                }
                if ((int) i == tools_target && !tools_norm.empty()) {
                    if (any) sp(segs, "\n\n");
                    render_tools_block(segs, tools_norm);
                }
                sp(segs, IM_END + "\n");
            } else if (role == "user") {
                sp(segs, IM_START + "user\n");
                render_content(segs, m.get("content"));
                sp(segs, IM_END + "\n");
            } else if (role == "assistant") {
                render_assistant(segs, m, effort == "off");
            } else {
                sp(segs, IM_START + "tool\n");
                render_content(segs, m.get("content"));
                sp(segs, "\n" + IM_END + "\n");
            }
        }
        if (add_generation_prompt) {
            sp(segs, IM_START + "assistant\n");
            sp(segs, THINK_O);
            if (effort == "off") sp(segs, THINK_C);
        }
        out = Rendered{};
        for (const Seg& s : segs) {
            if (!s.special && !s.text.empty()) out.plain.emplace_back(out.text.size(), out.text.size() + s.text.size());
            out.text += s.text;
        }
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

}  // namespace basalt::front
