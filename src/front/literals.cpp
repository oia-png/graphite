// src/front/literals.cpp - text that spells a special token stays text (include/basalt/front/literals.hpp).
#include "basalt/front/literals.hpp"

#include <algorithm>

namespace basalt::front {
namespace {

const std::string kOpen = "<tool_response>", kClose = "</tool_response>";
const char* const kSpace = " \t\r\n\f\v";

// the character U+F0E00 + n as UTF-8: a private-use one no text is likely to hold
std::string mark_of(size_t n) {
    const uint32_t cp = 0xF0E00 + (uint32_t) n;
    return {(char) (0xF0 | cp >> 18), (char) (0x80 | (cp >> 12 & 0x3F)), (char) (0x80 | (cp >> 6 & 0x3F)), (char) (0x80 | (cp & 0x3F))};
}

// whether the text without the space around it is one <tool_response> pair
bool wrapped(const std::string& text) {
    const size_t a = text.find_first_not_of(kSpace);
    if (a == std::string::npos) return false;
    const size_t n = text.find_last_not_of(kSpace) + 1 - a;
    return n >= kOpen.size() + kClose.size() && text.compare(a, kOpen.size(), kOpen) == 0 &&
           text.compare(a + n - kClose.size(), kClose.size(), kClose) == 0;
}

}  // namespace

Literals::Literals(const std::vector<std::string>& controls) {
    static const std::pair<const char*, bool> known[] = {
        {"<think>", false},        {"</think>", false},    {"<|vision_start|>", false}, {"<|image_pad|>", false}, {"<|vision_end|>", false},
        {"<|video_pad|>", false},  {"</tool_call>", true}, {"<tool_call>", true},       {"<tool_response>", true}, {"</tool_response>", true}};
    for (const auto& [text, tool] : known) tags_.push_back({text, mark_of(tags_.size() + 1), tool});
    for (const std::string& c : controls) {
        const bool have = std::any_of(tags_.begin(), tags_.end(), [&](const Tag& t) { return t.text == c; });
        if (!c.empty() && !have) tags_.push_back({c, mark_of(tags_.size() + 1), false});
    }
    std::stable_sort(tags_.begin(), tags_.end(), [](const Tag& a, const Tag& b) { return a.text.size() > b.text.size(); });
    for (const Tag& t : tags_) first_[(unsigned char) t.text[0]] = true;
}

std::string Literals::marked(const std::string& text, bool own, size_t& n) const {
    std::string out;
    size_t from = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        if (!first_[(unsigned char) text[i]]) continue;
        for (const Tag& t : tags_)
            if (!(own && t.tool) && text.compare(i, t.text.size(), t.text) == 0) {
                out.append(text, from, i - from);
                out += t.mark;
                from = i + t.text.size();
                i = from - 1;
                ++n;
                break;
            }
    }
    return from == 0 ? text : out.append(text, from, std::string::npos);
}

void Literals::mark_deep(Json& v, bool own, size_t& n) const {
    if (v.is_string()) {
        size_t here = 0;
        std::string s = marked(v.str(), own, here);
        if (here) v = Json(std::move(s));
        n += here;
    } else if (v.is_array()) {
        for (Json& x : v.items()) mark_deep(x, own, n);
    } else if (v.is_object()) {
        for (auto& [k, x] : v.members()) {
            k = marked(k, own, n);
            mark_deep(x, own, n);
        }
    }
}

bool Literals::keep_result_wrap(const Json& content, Json& out, size_t& n) const {
    // the text with its first opening tag (`first`) and last closing tag (`last`) left as they are
    const auto wrap = [&](const std::string& text, bool first, bool last) {
        const size_t i = first ? text.find(kOpen) + kOpen.size() : 0, j = last ? text.rfind(kClose) : text.size();
        return (first ? marked(text.substr(0, i - kOpen.size()), false, n) + kOpen : std::string()) + marked(text.substr(i, j - i), false, n) +
               (last ? kClose + marked(text.substr(j + kClose.size()), false, n) : std::string());
    };
    if (content.is_string()) {
        if (!wrapped(content.str())) return false;
        out = Json(wrap(content.str(), true, true));
        return true;
    }
    if (!content.is_array() || content.empty()) return false;
    std::string all;
    for (const Json& item : content.items()) {
        if (!item.is_object() || (!(item.get("text") && item.get("text")->is_string()) && item.get_string("type") != "image")) return false;
        all += item.get_string("text");
    }
    const std::string head = content.items().front().get_string("text"), tail = content.items().back().get_string("text");
    const size_t a = head.find_first_not_of(kSpace), b = tail.find_last_not_of(kSpace);
    // the pair whole in the first and the last item: one split inside an item is text like any other
    if (!wrapped(all) || a == std::string::npos || head.compare(a, kOpen.size(), kOpen) != 0 || b == std::string::npos || b + 1 < kClose.size() ||
        tail.compare(b + 1 - kClose.size(), kClose.size(), kClose) != 0)
        return false;
    out = content;
    const size_t end = out.size() - 1;
    for (size_t k = 0; k <= end; ++k) {
        if (k == 0 || k == end) out.items()[k]["text"] = wrap(out.items()[k].get_string("text"), k == 0, k == end);
        else mark_deep(out.items()[k], false, n);
    }
    return true;
}

bool Literals::mark(Json& messages, Json& tools) const {
    Json ms = messages, ts = tools;
    size_t n = 0;
    if (ms.is_array())
        for (Json& m : ms.items()) {
            if (!m.is_object()) continue;
            const std::string role = m.get_string("role");
            const Json content = m.get("content") ? *m.get("content") : Json();
            const bool assistant = role == "assistant";
            for (auto& [k, v] : m.members())
                if (k != "role" && k != "content") mark_deep(v, assistant && k != "reasoning_content", n);   // its thinking is private text, never markup
            if (content.is_null()) continue;
            Json out = content;
            const std::string text = assistant && content.is_string() ? content.str() : std::string();
            const size_t open = text.find_first_not_of(kSpace), close = text.find("</think>");
            if (open != std::string::npos && text.compare(open, 7, "<think>") == 0 && close != std::string::npos && close >= open + 7) {
                const size_t i = open + 7, j = close + 8;
                out = Json(text.substr(0, i) + marked(text.substr(i, close - i), true, n) + "</think>" + marked(text.substr(j), true, n));
            } else if (role != "user" || !keep_result_wrap(content, out, n)) {
                mark_deep(out, assistant, n);
            }
            m["content"] = std::move(out);
        }
    mark_deep(ts, false, n);
    if (n == 0) return false;
    messages = std::move(ms);
    tools = std::move(ts);
    return true;
}

void Literals::unmark(std::string& prompt, std::vector<std::pair<size_t, size_t>>& plain) const {
    plain.clear();
    const char lead = mark_of(1)[0];   // every mark's first byte
    std::string out;
    size_t from = 0;
    for (size_t i = prompt.find(lead); i != std::string::npos; i = prompt.find(lead, std::max(i + 1, from))) {
        for (const Tag& t : tags_)
            if (prompt.compare(i, t.mark.size(), t.mark) == 0) {
                out.append(prompt, from, i - from);
                plain.emplace_back(out.size(), out.size() + t.text.size());
                out += t.text;
                from = i + t.mark.size();
                break;
            }
    }
    if (from) prompt = out.append(prompt, from, std::string::npos);
}

}  // namespace basalt::front
