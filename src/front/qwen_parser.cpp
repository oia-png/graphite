// src/front/qwen_parser.cpp - the Qwen family's output parser (include/basalt/front/dialect.hpp), a line-by-line port
// of serve/frontend.py: the call-format helpers (_text_kinds, _decode_param, _tool_properties, param_end, call_end,
// parse_tool_call), CodeTracker and OutputParser. The tags are ASCII, so Python's indices over code points and these over
// bytes cut the text at the same places.
#include "basalt/front/dialect.hpp"

#include <algorithm>

namespace basalt::front {
namespace {

const std::string THINK_END = "</think>", CALL_START = "<tool_call>", CALL_END = "</tool_call>", PARAM_END = "</parameter>",
                  FUNC_END = "</function>", PARAM_START = "<parameter=", FUNC_START = "<function=";
constexpr size_t THINK_QUOTE_WINDOW = 4;

// ---- Python's string operations over bytes
std::string sub(const std::string& s, long a, long b = -1) {   // s[a:b] with Python's clamping (b < 0: to the end)
    const long n = (long) s.size();
    if (a < 0) a = std::max(0L, n + a);
    if (b == -1) b = n;
    else if (b < 0) b = std::max(0L, n + b);
    a = std::min(a, n);
    b = std::min(b, n);
    return b > a ? s.substr((size_t) a, (size_t) (b - a)) : std::string();
}
std::string last(const std::string& s, size_t n) { return s.size() <= n ? s : s.substr(s.size() - n); }   // s[-n:]
long find(const std::string& s, const std::string& x, long from = 0) {
    if (from < 0) from = 0;
    const size_t at = s.find(x, (size_t) from);
    return at == std::string::npos ? -1 : (long) at;
}
bool starts(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
bool ends(const std::string& s, const std::string& p) { return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0; }
bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }
std::string lstrip(const std::string& s) {
    size_t i = 0;
    while (i < s.size() && is_ws(s[i])) ++i;
    return s.substr(i);
}
std::string rstrip(const std::string& s) {
    size_t n = s.size();
    while (n > 0 && is_ws(s[n - 1])) --n;
    return s.substr(0, n);
}
std::string strip(const std::string& s) { return rstrip(lstrip(s)); }
std::string lstrip_c(const std::string& s, char c) {
    size_t i = 0;
    while (i < s.size() && s[i] == c) ++i;
    return s.substr(i);
}
std::string rstrip_c(const std::string& s, char c) {
    size_t n = s.size();
    while (n > 0 && s[n - 1] == c) --n;
    return s.substr(0, n);
}
// "a" in tag-prefix sense: tag.startswith(s)
bool is_prefix_of(const std::string& s, const std::string& tag) { return starts(tag, s); }
// non-overlapping occurrences of x in s[0:end)
long count_in(const std::string& s, const std::string& x, long end) {
    long n = 0;
    for (long at = find(s, x); at >= 0 && at + (long) x.size() <= end; at = find(s, x, at + (long) x.size())) ++n;
    return n;
}
// json.dumps(text) (ASCII escapes) without its quotes
std::string json_body(const std::string& text) {
    std::string q;
    json_quote(q, text, true);
    return q.substr(1, q.size() - 2);
}
std::string json_ascii(const std::string& text) {
    std::string q;
    json_quote(q, text, true);
    return q;
}
// unescaped double quotes: a quote behind an even run of backslashes (_DQUOTE)
long dquote_count(const std::string& line) {
    long n = 0;
    for (size_t k = 0; k < line.size(); ++k) {
        if (line[k] != '"') continue;
        size_t b = 0;
        while (b < k && line[k - 1 - b] == '\\') ++b;
        n += b % 2 == 0;
    }
    return n;
}
// _QUOTED_OPEN matches in text[0:end): <function=NAME>\s*(<parameter=|</function>)
long quoted_opens(const std::string& text, long end) {
    long n = 0;
    long i = find(text, FUNC_START);
    while (i >= 0 && i < end) {
        size_t j = (size_t) i + FUNC_START.size();
        size_t k = j;
        while (k < text.size() && text[k] != '>' && text[k] != '<' && !is_ws(text[k])) ++k;
        bool hit = false;
        if (k > j && k < text.size() && text[k] == '>') {
            size_t m = k + 1;
            while (m < text.size() && is_ws(text[m])) ++m;
            for (const std::string* tag : {&PARAM_START, &FUNC_END})
                if (text.compare(m, tag->size(), *tag) == 0 && (long) (m + tag->size()) <= end) {
                    ++n;
                    hit = true;
                    i = find(text, FUNC_START, (long) (m + tag->size()));
                    break;
                }
        }
        if (!hit) i = find(text, FUNC_START, i + 1);
    }
    return n;
}

// ---- the call format

long full_close_end(const std::string& text, long at) {
    std::string s = lstrip(sub(text, at + (long) PARAM_END.size()));
    if (!starts(s, FUNC_END)) return -1;
    s = lstrip(s.substr(FUNC_END.size()));
    return starts(s, CALL_END) ? (long) text.size() - (long) s.size() + (long) CALL_END.size() : -1;
}

// 1 true, 0 false, -1 None
int closes_again(const std::string& rest, bool final) {
    if (strip(rest).empty()) return final ? 0 : -1;
    const long opener = find(rest, CALL_START);
    long at = find(rest, PARAM_END);
    while (at >= 0 && (opener < 0 || at < opener)) {
        if (full_close_end(rest, at) >= 0) return 1;
        at = find(rest, PARAM_END, at + 1);
    }
    return final || opener >= 0 ? 0 : -1;
}

std::pair<long, bool> param_end_info(const std::string& text, bool final, const std::string* name) {
    long at = find(text, PARAM_END);
    long fallback = -1;
    while (at >= 0) {
        const std::string after = lstrip(sub(text, at + (long) PARAM_END.size()));
        long candidate = -1;
        bool wait_tags = false;
        if (starts(after, PARAM_START)) {
            const long gt = find(after, ">");
            if (gt < 0) candidate = final ? at : -2;
            else if (!name || strip(sub(after, (long) PARAM_START.size(), gt)) != *name) candidate = at;
        } else if (starts(after, FUNC_END)) {
            const long end = full_close_end(text, at);
            if (end >= 0) {
                const int again = closes_again(sub(text, end), final);
                if (again < 0) {
                    candidate = -2;
                    wait_tags = true;
                } else {
                    candidate = again ? -1 : at;
                }
            } else {
                const std::string tail = lstrip(after.substr(FUNC_END.size()));
                // the </tool_call> may still be arriving: what follows it decides
                candidate = !final && (tail.empty() || is_prefix_of(tail, CALL_END)) ? -2 : at;
            }
        } else if (after.empty() || is_prefix_of(after, PARAM_START) || is_prefix_of(after, FUNC_END)) {
            candidate = final ? at : -2;
        }
        if (candidate != -1) {
            if (quoted_opens(text, at) <= count_in(text, FUNC_END, at)) return {candidate, wait_tags};
            if (fallback < 0) fallback = at;
        }
        at = find(text, PARAM_END, at + 1);
    }
    // an unclosed quoted function must not hide the enclosing call at the end of the output
    if (final) return {fallback, false};
    return fallback >= 0 ? std::make_pair(-2L, true) : std::make_pair(-1L, false);
}

const Json* deref(const Json& root, const Json* schema) {
    for (int k = 0; k < 32; ++k) {
        const Json* ref = schema && schema->is_object() ? schema->get("$ref") : nullptr;
        if (!ref || !ref->is_string()) return schema;
        if (!starts(ref->str(), "#/")) return nullptr;
        const Json* cur = &root;
        const std::string path = ref->str().substr(2);
        size_t i = 0;
        while (i <= path.size()) {
            size_t j = path.find('/', i);
            if (j == std::string::npos) j = path.size();
            const std::string part = path.substr(i, j - i);
            if (cur->is_object()) cur = cur->get(part);
            else if (cur->is_array() && !part.empty() && std::all_of(part.begin(), part.end(), ::isdigit) && std::stoul(part) < cur->size())
                cur = &cur->at(std::stoul(part));
            else return nullptr;
            if (!cur) return nullptr;
            i = j + 1;
        }
        schema = cur;
    }
    return schema;
}

void union_variants(const Json& root, const Json* schema, std::vector<const Json*>& out, int depth) {
    schema = deref(root, schema);
    if (!schema || !schema->is_object() || depth > 8) return;
    bool unions = false;
    for (const char* k : {"oneOf", "anyOf"})
        if (const Json* alts = schema->get(k); alts && alts->is_array()) {
            unions = true;
            for (const Json& alt : alts->items()) union_variants(root, &alt, out, depth + 1);
        }
    if (!unions && schema->get("properties") && schema->get("properties")->is_object()) out.push_back(schema);
}

}  // namespace

std::pair<bool, bool> text_kinds(const Json* schema) {
    if (!schema || !schema->is_object()) return {false, false};
    if (const Json* e = schema->get("enum"); e && e->is_array() && !e->empty())
        return {std::all_of(e->items().begin(), e->items().end(), [](const Json& v) { return v.is_string(); }), false};
    const Json* t = schema->get("type");
    if (t && t->is_string()) return {t->str() == "string", t->str() == "null"};
    if (t && t->is_array()) {
        bool s = false, n = false;
        for (const Json& x : t->items()) {
            s = s || (x.is_string() && x.str() == "string");
            n = n || (x.is_string() && x.str() == "null");
        }
        return {s, n};
    }
    if (t || schema->contains("enum") || schema->contains("const") || schema->contains("properties") || schema->contains("items"))
        return {false, false};
    std::vector<const Json*> unions;
    for (const char* k : {"anyOf", "oneOf", "allOf"})
        if (const Json* u = schema->get(k); u && u->is_array()) unions.push_back(u);
    if (unions.size() != 1 || unions[0]->empty() || (schema->contains("allOf") && unions[0]->size() != 1)) return {false, false};
    bool text = false, null = false;
    for (const Json& b : unions[0]->items()) {
        const Json* bt = b.is_object() ? b.get("type") : nullptr;
        std::vector<std::string> types;
        bool bad = false;
        if (bt && bt->is_array())
            for (const Json& x : bt->items()) types.push_back(x.is_string() ? x.str() : "?");
        else if (bt && bt->is_string()) types.push_back(bt->str());
        else bad = true;   // [None]: no type named
        for (const auto& x : types) bad = bad || (x != "string" && x != "null");
        for (const char* k : {"enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"}) bad = bad || (b.is_object() && b.contains(k));
        if (types.empty() || bad) return {false, false};
        text = text || std::find(types.begin(), types.end(), "string") != types.end();
        null = null || std::find(types.begin(), types.end(), "null") != types.end();
    }
    return {text, null};
}

Json decode_param(const std::string& value, const Json* schema) {
    const auto [text, null] = text_kinds(schema);
    if (text) return null && strip(value) == "null" ? Json() : Json(value);
    Json v;
    std::string err;
    if (Json::parse(value, v, err)) return v;
    return Json(value);
}

Json tool_properties(const Json* tool) {
    const Json* params = tool && tool->is_object() ? tool->get("parameters") : nullptr;
    if (!params || params->is_null() || (params->is_object() && params->empty())) return Json::object();
    const Json* props = params->is_object() ? params->get("properties") : nullptr;
    const bool props_true = props && !props->is_null() && !(props->is_object() && props->empty()) && !(props->is_bool() && !props->as_bool());
    if (props_true || !params->is_object()) return props_true && props->is_object() ? *props : Json::object();
    std::vector<const Json*> variants;
    for (const char* k : {"oneOf", "anyOf"})
        if (const Json* alts = params->get(k); alts && alts->is_array())
            for (const Json& alt : alts->items()) union_variants(*params, &alt, variants, 0);
    Json merged = Json::object();
    for (const Json* v : variants)
        for (const auto& [name, prop] : v->get("properties")->members()) {
            const Json* d = deref(*params, &prop);
            const Json value = d ? *d : Json::object();
            Json* cur = merged.get(name);
            if (!cur) {
                merged[name] = value;
                continue;
            }
            if (*cur == value) continue;
            const auto str_enum = [](const Json& s) {
                const Json* e = s.is_object() ? s.get("enum") : nullptr;
                return e && e->is_array() && std::all_of(e->items().begin(), e->items().end(), [](const Json& x) { return x.is_string(); });
            };
            if (str_enum(*cur) && str_enum(value)) {
                Json m = *cur;
                for (const Json& e : value.get("enum")->items())
                    if (std::none_of(m["enum"].items().begin(), m["enum"].items().end(), [&](const Json& x) { return x == e; })) m["enum"].push_back(e);
                *cur = m;
            } else if (cur->is_object() && cur->size() == 1 && cur->get("anyOf")) {
                Json m = *cur;
                if (std::none_of(m["anyOf"].items().begin(), m["anyOf"].items().end(), [&](const Json& x) { return x == value; }))
                    m["anyOf"].push_back(value);
                *cur = m;
            } else {
                Json m = Json::object();
                m["anyOf"] = Json::array();
                m["anyOf"].push_back(*cur);
                m["anyOf"].push_back(value);
                *cur = m;
            }
        }
    return merged;
}

long param_end(const std::string& text, bool final, const std::string* name) { return param_end_info(text, final, name).first; }

long call_end(const std::string& text, bool final) {
    std::string s = lstrip(text);
    long pos = (long) text.size() - (long) s.size();
    if (!starts(s, FUNC_START)) return !is_prefix_of(s, FUNC_START) ? find(text, CALL_END) : -1;
    long gt = find(text, ">", pos);
    if (gt < 0) return -1;
    pos = gt + 1;
    while (true) {
        const std::string rest = sub(text, pos);
        s = lstrip(rest);
        pos += (long) rest.size() - (long) s.size();
        if (starts(s, PARAM_START)) {
            gt = find(text, ">", pos);
            if (gt < 0) return -1;
            const std::string header = sub(text, pos, gt);
            const std::string pname = strip(header.substr(header.find('=') + 1));
            const long end = param_end(sub(text, gt + 1), final, &pname);
            if (end < 0) return -1;
            pos = gt + 1 + end + (long) PARAM_END.size();
        } else if (starts(s, FUNC_END)) {
            const std::string r2 = sub(text, pos + (long) FUNC_END.size());
            s = lstrip(r2);
            if (starts(s, CALL_END)) return pos + (long) FUNC_END.size() + (long) r2.size() - (long) s.size();
            return is_prefix_of(s, CALL_END) ? -1 : find(text, CALL_END, pos);
        } else if (s.empty() || is_prefix_of(s, PARAM_START) || is_prefix_of(s, FUNC_END)) {
            return -1;
        } else {
            return find(text, CALL_END, pos);
        }
    }
}

bool parse_tool_call(const std::string& body_in, const Json* tool, ToolCall& out) {
    const std::string body = strip(body_in);
    if (!starts(body, FUNC_START) || body.find('>') == std::string::npos) return false;
    const size_t gt = body.find('>');
    out = ToolCall{};
    out.id = new_call_id();
    out.name = body.substr(FUNC_START.size(), gt - FUNC_START.size());
    std::string rest = body.substr(gt + 1);
    const Json props = tool_properties(tool);
    Json args = Json::object();
    while (rest.find(PARAM_START) != std::string::npos) {
        rest = rest.substr(rest.find(PARAM_START) + PARAM_START.size());
        const size_t pgt = rest.find('>');
        if (pgt == std::string::npos) return false;   // Python's index() raises: not a call
        const std::string pname = rest.substr(0, pgt);
        rest = rest.substr(pgt + 1);
        const Json* prop = props.get(pname);
        const bool keep_reopen = !prop || text_kinds(prop).first;
        // the body stops before its </tool_call>: put it back, so a quoted whole close inside a value is told from the
        // real one as in the output; a non-string type cannot hold a reopened tag
        const std::string sname = strip(pname);
        long end = param_end(rest + "\n" + CALL_END, true, keep_reopen ? &sname : nullptr);
        end = end < (long) rest.size() ? end : -1;
        std::string value = end >= 0 ? rest.substr(0, (size_t) end) : rest;
        rest = end >= 0 ? sub(rest, end + (long) PARAM_END.size()) : "";
        if (starts(value, "\n")) value = value.substr(1);
        if (ends(value, "\n")) value.pop_back();
        args[pname] = decode_param(value, props.get(pname));
    }
    out.arguments = args;
    return true;
}

// ---------------------------------------------------------------- the parser

QwenParser::QwenParser(bool thinking, const Json& tools, bool stream_tools, bool trim_newlines, bool call_in_reasoning)
    : state_(thinking ? S::Reasoning : S::Content), stream_tools_(stream_tools), trim_newlines_(trim_newlines),
      call_in_reasoning_(call_in_reasoning) {
    if (tools.is_array())
        for (const Json& t : tools.items()) {
            const std::string name = t.get_string("name");
            bool dup = false;
            for (auto& s : schemas_)
                if (s.first == name) {
                    s.second = t;   // a later tool of the same name wins, as in a dict
                    dup = true;
                }
            if (!dup) schemas_.emplace_back(name, t);
        }
    reset_track();
    reset_scan();
}

const Json* QwenParser::schema_of(const std::string& name) const {
    for (const auto& s : schemas_)
        if (s.first == name) return &s.second;
    return nullptr;
}

void QwenParser::reset_track(bool keep_fence) {
    t_.fence = keep_fence ? t_.fence : "";
    t_.fence_inherited = !t_.fence.empty();
    t_.line.clear();
    t_.par_runs = 0;
    t_.par_open = false;
    t_.prev_blank = t_.indented = false;
    t_.block_cont = false;
    t_.dquotes = 0;
}

namespace {
int backtick_runs(const std::string& line) {
    int runs = 0;
    bool in_run = false;
    for (const char ch : line) {
        if (ch == '`') {
            if (!in_run) ++runs;
            in_run = true;
        } else {
            in_run = false;
        }
    }
    return runs;
}
size_t lead_run(const std::string& s) {   // len(s) - len(s.lstrip(s[0]))
    if (s.empty()) return 0;
    size_t k = 0;
    while (k < s.size() && s[k] == s[0]) ++k;
    return k;
}
}  // namespace

const std::string& QwenParser::track(const std::string& text) {
    size_t from = 0;
    while (true) {
        const size_t nl = text.find('\n', from);
        if (nl == std::string::npos) {
            t_.line += text.substr(from);
            break;
        }
        const std::string line = t_.line + text.substr(from, nl - from);
        t_.line.clear();
        from = nl + 1;
        t_.dquotes += dquote_count(line);
        const std::string s = lstrip(line);
        const bool was_fenced = !t_.fence.empty();
        const bool marker = s.compare(0, 3, "```") == 0 || s.compare(0, 3, "~~~") == 0;
        if (!t_.fence.empty()) {
            size_t run = 0;
            while (run < s.size() && s[run] == t_.fence[0]) ++run;
            const bool closes = run >= t_.fence.size() && strip(s.substr(run)).empty();
            if (closes && (!t_.fence_inherited || t_.block_cont)) {
                t_.fence.clear();
                t_.fence_inherited = false;
            } else if (marker) {
                const size_t opener = lead_run(s);
                if (s.substr(opener).find(std::string(3, s[0])) == std::string::npos) {
                    t_.fence = std::string(opener, s[0]);
                    t_.fence_inherited = false;
                }
            }
        } else if (marker) {
            const size_t run = lead_run(s);
            if (s.substr(run).find(std::string(3, s[0])) == std::string::npos) {
                t_.fence = std::string(run, s[0]);
                t_.fence_inherited = false;
            }
        } else if (s.empty()) {
            t_.par_runs = 0;
            t_.par_open = false;
        } else {
            const int runs = backtick_runs(line);
            t_.par_runs += runs;
            if (runs) t_.par_open = ends(line, "`");
        }
        if (t_.fence_inherited && !s.empty()) t_.block_cont = !line.empty() && is_ws(line[0]);
        if (was_fenced || !t_.fence.empty()) t_.prev_blank = t_.indented = false;
        else if (s.empty()) t_.prev_blank = true;
        else if (starts(line, "    ") || starts(line, "\t")) {
            t_.indented = t_.prev_blank || t_.indented;
            t_.prev_blank = false;
        } else t_.prev_blank = t_.indented = false;
    }
    return text;
}

bool QwenParser::in_indented_block() const { return (t_.prev_blank || t_.indented) && (starts(t_.line, "    ") || starts(t_.line, "\t")); }

bool QwenParser::in_code(bool fences) const {
    if ((fences && !t_.fence.empty() && !t_.fence_inherited) || in_indented_block()) return true;
    const int line_runs = backtick_runs(t_.line);
    if (t_.par_runs % 2 == 1 && t_.par_open) return line_runs % 2 == 0;
    return line_runs % 2 == 1;
}

void QwenParser::reset_scan() {
    sp_ = 0;
    ss_ = SS::Name;
    has_call_ = false;
    scall_ = ToolCall{};
    sfirst_ = true;
    sval_started_ = false;
    sdeclared_ = Json::object();
    spname_.clear();
    svstart_ = 0;
    call_has_end_ = call_check_ = false;
    call_tail_.clear();
    call_open_tail_.clear();
    has_scan_tail_ = false;
    scan_tail_.clear();
    param_has_end_ = param_wait_tags_ = false;
    param_tail_.clear();
}

void QwenParser::set_buf(const std::string& v) {   // the buf setter: in a call, its marks follow the new text
    buf_ = v;
    if (state_ == S::Call) {
        call_has_end_ = v.find(CALL_END) != std::string::npos;
        call_check_ = call_has_end_;
        call_tail_ = last(v, CALL_END.size() - 1);
        call_open_tail_ = last(v, CALL_START.size() - 1);
        has_scan_tail_ = false;
        const std::string rem = sub(v, (long) sp_);
        param_has_end_ = rem.find(PARAM_END) != std::string::npos;
        param_wait_tags_ = false;
        param_tail_ = last(rem, PARAM_END.size() - 1);
    }
}

void QwenParser::args(std::vector<Event>& out, const std::string& s) {
    if (s.empty()) return;
    Event e;
    e.kind = Event::Kind::ToolArgs;
    e.text = s;
    e.call = scall_;
    out.push_back(std::move(e));
}

std::vector<Event> QwenParser::scan(bool final) {
    std::vector<Event> out;
    if (!final && param_wait_tags_) return out;
    while (true) {
        if (ss_ == SS::Done) return out;
        if (ss_ == SS::Name) {
            const std::string rest = has_scan_tail_ ? scan_tail_ : sub(buf_, (long) sp_);
            const long a = find(rest, FUNC_START);
            const long b = a >= 0 ? find(rest, ">", a + 10) : -1;
            if (b < 0) return out;
            scall_ = ToolCall{};
            scall_.id = new_call_id();
            scall_.name = sub(rest, a + 10, b);
            has_call_ = true;
            sdeclared_ = tool_properties(schema_of(scall_.name));
            Event st;
            st.kind = Event::Kind::ToolStart;
            st.call = scall_;
            out.push_back(st);
            args(out, "{");
            sp_ += (size_t) b + 1;
            ss_ = SS::Between;
            if (has_scan_tail_) scan_tail_ = sub(rest, b + 1);
        } else if (ss_ == SS::Between) {
            const std::string rest = has_scan_tail_ ? scan_tail_ : sub(buf_, (long) sp_);
            const std::string stripped = lstrip(rest);
            sp_ += rest.size() - stripped.size();
            if (has_scan_tail_) scan_tail_ = stripped;
            if (starts(stripped, PARAM_START)) {
                const long b = find(stripped, ">");
                if (b < 0) return out;
                const std::string pname = sub(stripped, 11, b);
                args(out, (sfirst_ ? "" : ",") + json_ascii(pname) + ":");
                sfirst_ = false;
                sp_ += (size_t) b + 1;
                spname_ = pname;
                const std::string after_hdr = sub(stripped, b + 1);
                const auto [text, null] = text_kinds(sdeclared_.get(pname));
                if (text && !null) {
                    args(out, "\"");
                    ss_ = SS::Str;
                    sval_started_ = false;
                    param_has_end_ = param_wait_tags_ = false;
                    has_scan_tail_ = true;
                    scan_tail_ = after_hdr;
                } else {
                    ss_ = SS::Raw;
                    has_scan_tail_ = false;
                    param_has_end_ = after_hdr.find(PARAM_END) != std::string::npos;
                    param_wait_tags_ = false;
                    param_tail_ = last(after_hdr, PARAM_END.size() - 1);
                }
            } else if (starts(stripped, FUNC_END)) {
                args(out, "}");
                sp_ += FUNC_END.size();
                ss_ = SS::Done;
                has_scan_tail_ = false;
                param_has_end_ = param_wait_tags_ = false;
                param_tail_.clear();
            } else {
                return out;   // a tag still arriving: wait
            }
        } else if (ss_ == SS::Str) {
            if (!final && has_scan_tail_ && !param_has_end_) {
                std::string rest = scan_tail_;
                if (!sval_started_) {
                    if (rest.empty()) return out;
                    if (rest[0] == '\n') {   // the leading newline is not part of the value
                        sp_ += 1;
                        rest = rest.substr(1);
                    }
                    sval_started_ = true;
                    svstart_ = sp_;
                }
                if (rest.find(PARAM_END) == std::string::npos) {
                    size_t safe = rest.size() - hold_back(rest, {PARAM_END});
                    if (safe > 0 && rest[safe - 1] == '\n') --safe;   // maybe the newline before </parameter>
                    if (safe > 0) {
                        args(out, json_body(rest.substr(0, safe)));
                        sp_ += safe;
                        rest = rest.substr(safe);
                    }
                    scan_tail_ = rest;
                    return out;
                }
            }
            const std::string buf = buf_;
            std::string rest = sub(buf, (long) sp_);
            if (!sval_started_) {
                if (rest.empty()) return out;
                if (rest[0] == '\n') {
                    sp_ += 1;
                    rest = rest.substr(1);
                }
                sval_started_ = true;
                svstart_ = sp_;
            }
            long end = -1;
            bool wait_tags = false;
            if (rest.find(PARAM_END) != std::string::npos) {
                const auto r = param_end_info(sub(buf, (long) svstart_), final, &spname_);
                end = r.first;
                wait_tags = r.second;
            }
            end = end >= 0 ? end - (long) (sp_ - svstart_) : end;
            if (end >= 0) {
                std::string value = rest.substr(0, (size_t) end);
                if (ends(value, "\n")) value.pop_back();
                args(out, json_body(value) + "\"");
                sp_ += (size_t) end + PARAM_END.size();
                ss_ = SS::Between;
                param_has_end_ = param_wait_tags_ = false;
                has_scan_tail_ = true;
                scan_tail_ = sub(buf, (long) sp_);
                continue;
            }
            // an undecided </parameter> is held from its start
            long safe = end == -2 ? find(rest, PARAM_END) : (long) (rest.size() - hold_back(rest, {PARAM_END}));
            if (safe > 0 && rest[(size_t) safe - 1] == '\n') --safe;
            if (safe > 0) {
                args(out, json_body(rest.substr(0, (size_t) safe)));
                sp_ += (size_t) safe;
            }
            const std::string rem = sub(buf, (long) sp_);
            param_has_end_ = rem.find(PARAM_END) != std::string::npos;
            param_wait_tags_ = !final && end == -2 && wait_tags;
            param_tail_ = last(rem, PARAM_END.size() - 1);
            has_scan_tail_ = !param_has_end_;
            scan_tail_ = param_has_end_ ? std::string() : rem;
            return out;
        } else if (ss_ == SS::Raw) {
            if (!final && !param_has_end_) return out;
            const std::string buf = buf_;
            const std::string rest = sub(buf, (long) sp_);
            const Json* prop = sdeclared_.get(spname_);
            const bool keep_reopen = !prop || text_kinds(prop).first;
            long end = -1;
            bool wait_tags = false;
            if (rest.find(PARAM_END) != std::string::npos) {
                const auto r = param_end_info(rest, final, keep_reopen ? &spname_ : nullptr);
                end = r.first;
                wait_tags = r.second;
            }
            if (end < 0) {
                if (!final) {
                    if (end == -1) {
                        param_has_end_ = param_wait_tags_ = false;
                        param_tail_ = last(rest, PARAM_END.size() - 1);
                    } else if (wait_tags) {
                        param_wait_tags_ = true;
                        param_tail_ = last(rest, PARAM_END.size() - 1);
                    }
                }
                return out;
            }
            std::string value = rest.substr(0, (size_t) end);
            if (starts(value, "\n")) value = value.substr(1);
            if (ends(value, "\n")) value.pop_back();
            args(out, decode_param(value, sdeclared_.get(spname_)).dump_py(false));
            sp_ += (size_t) end + PARAM_END.size();
            ss_ = SS::Between;
            param_has_end_ = param_wait_tags_ = false;
            has_scan_tail_ = true;
            scan_tail_ = sub(buf, (long) sp_);
        } else {
            return out;
        }
    }
}

std::vector<Event> QwenParser::close_scan() {
    std::vector<Event> out;
    if (!has_call_ || ss_ == SS::Done) return out;
    std::string tail;
    if (ss_ == SS::Str) tail += "\"";
    else if (ss_ == SS::Raw) tail += json_ascii(rstrip_c(lstrip_c(sub(buf_, (long) sp_), '\n'), '\n'));
    tail += "}";
    Event e;
    e.kind = Event::Kind::ToolArgs;
    e.text = tail;
    e.call = scall_;
    out.push_back(std::move(e));
    ss_ = SS::Done;
    return out;
}

Event QwenParser::reasoning(const std::string& text) {
    if (!text.empty()) rtail_ = last(rtail_ + text, THINK_QUOTE_WINDOW);
    if (!text.empty()) track(text);
    Event e;
    e.kind = Event::Kind::Reasoning;
    e.text = text;
    return e;
}

int QwenParser::quoted_think_end(size_t i) {
    const std::string context = i >= 2 ? buf_.substr(0, i) : rtail_ + buf_.substr(0, i);
    // a tag inside a quoted string the thinking opened on its line can sit far from its opening quote
    std::string line = t_.line + buf_.substr(0, i);
    if (const size_t nl = line.rfind('\n'); nl != std::string::npos) line = line.substr(nl + 1);
    const auto strip_st = [](const std::string& s) {
        size_t a = 0, b = s.size();
        while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) --b;
        return s.substr(a, b - a);
    };
    if (!strip_st(line).empty() && t_.fence.empty() &&
        (std::count(line.begin(), line.end(), '"') % 2 == 1 || std::count(line.begin(), line.end(), '\'') % 2 == 1)) {
        const std::string after_here = sub(buf_, (long) (i + THINK_END.size()));
        if (after_here.empty() || is_prefix_of(after_here, "\\n")) return -1;
        if (starts(after_here, "\\n")) return 1;
    }
    const std::string before = last(context, 1);
    if (before != "\"" && before != "'" && before != "`") {
        // a real end is followed by a line break, never by a typed escape
        if (last(context, 2) == "\\n") {
            const std::string window = last(context, THINK_QUOTE_WINDOW);
            if (window.find_first_of("\"'`") != std::string::npos) {
                const std::string after = sub(buf_, (long) (i + THINK_END.size()));
                if (after.empty()) return -1;
                return after[0] != '\r' && after[0] != '\n';
            }
        }
        return 0;
    }
    const std::string after = sub(buf_, (long) (i + THINK_END.size()));
    if (after.empty()) return -1;
    if (after[0] == before[0]) return 1;   // the tag inside a pair of quotes
    // only a quote that opens a quotation quotes the tag; one that closes a sentence precedes the real end
    const std::string prev = context.size() >= 2 ? context.substr(context.size() - 2, 1) : std::string();
    const bool opens = prev.empty() || prev == "\n" || prev == " " || prev == "\t" || prev == "(" || prev == "[" || prev == "{" || prev == ":";
    return opens && after[0] != '\r' && after[0] != '\n';
}

std::vector<Event> QwenParser::feed_final(const std::string& delta, bool final) {
    if (state_ == S::Call) {
        bool got_call_end = false;
        if (!delta.empty()) {
            const std::string chunk_end = call_tail_ + delta;
            got_call_end = chunk_end.find(CALL_END) != std::string::npos;
            if (got_call_end) call_has_end_ = call_check_ = true;
            call_tail_ = last(chunk_end, CALL_END.size() - 1);
            const std::string chunk_open = call_open_tail_ + delta;
            const bool got_call_start = chunk_open.find(CALL_START) != std::string::npos;
            if (call_has_end_ && got_call_start) call_check_ = true;
            call_open_tail_ = last(chunk_open, CALL_START.size() - 1);
            buf_ += delta;
            if (stream_tools_) {
                if (param_wait_tags_) {
                    const std::string pchunk = param_tail_ + delta;
                    const bool got_param_end = pchunk.find(PARAM_END) != std::string::npos;
                    param_tail_ = last(pchunk, PARAM_END.size() - 1);
                    if (got_param_end || got_call_end || got_call_start) param_wait_tags_ = false;
                } else if (ss_ == SS::Raw) {
                    if (!param_has_end_) {
                        const std::string pchunk = param_tail_ + delta;
                        if (pchunk.find(PARAM_END) != std::string::npos) param_has_end_ = true;
                        param_tail_ = last(pchunk, PARAM_END.size() - 1);
                    }
                } else if (has_scan_tail_) {
                    scan_tail_ += delta;
                }
            }
            if (!stream_tools_ && !final && !call_check_) return {};
        } else if (!stream_tools_ && !final && !call_check_) {
            return {};
        }
    } else {
        buf_ += delta;
    }
    std::vector<Event> out;
    while (true) {
        if (state_ == S::Reasoning) {
            const long i = find(buf_, THINK_END);
            const long c = call_in_reasoning_ ? find(buf_, CALL_START) : -1;
            if (c >= 0 && (i < 0 || c < i)) {
                // a call written inside the thinking ends it, at the start of a line, outside code, with the
                // <function= behind it; a mention in a sentence or in code is text
                const Track snap = t_;
                track(buf_.substr(0, (size_t) c));
                const bool opens = !in_code() && strip(t_.line).empty();
                t_ = snap;
                const std::string rest = opens ? lstrip(sub(buf_, c + (long) CALL_START.size())) : "";
                if (opens && rest.size() < FUNC_START.size() && is_prefix_of(rest, FUNC_START)) return out;   // the name has not arrived
                if (!(opens && starts(rest, FUNC_START))) {
                    out.push_back(reasoning(buf_.substr(0, (size_t) c + CALL_START.size())));
                    set_buf(sub(buf_, c + (long) CALL_START.size()));
                    continue;
                }
                if (c) out.push_back(reasoning(buf_.substr(0, (size_t) c)));
                set_buf(sub(buf_, c));
                state_ = S::Content;
                lead_ = false;   // the call is the answer's own text from here
                reset_track();
                continue;
            }
            if (i < 0) {
                const size_t keep = call_in_reasoning_ ? hold_back(buf_, {THINK_END, CALL_START}) : hold_back(buf_, {THINK_END});
                if (buf_.size() > keep) {
                    out.push_back(reasoning(buf_.substr(0, buf_.size() - keep)));
                    set_buf(buf_.substr(buf_.size() - keep));
                }
                return out;
            }
            const int quoted = quoted_think_end((size_t) i);
            if (quoted < 0) {   // held like a partial tag until the character after it is here
                if (i) {
                    out.push_back(reasoning(buf_.substr(0, (size_t) i)));
                    set_buf(sub(buf_, i));
                }
                return out;
            }
            if (quoted) {   // a quoted tag is reasoning text
                out.push_back(reasoning(buf_.substr(0, (size_t) i + THINK_END.size())));
                set_buf(sub(buf_, i + (long) THINK_END.size()));
                continue;
            }
            if (i) out.push_back(reasoning(buf_.substr(0, (size_t) i)));
            set_buf(sub(buf_, i + (long) THINK_END.size()));
            state_ = S::Content;
            lead_ = trim_newlines_;
            // the answer starts here; a fence the thinking ended inside still holds it
            track("\n");
            reset_track(true);
        } else if (state_ == S::Content) {
            if (lead_) {   // newlines after </think> or a call
                const std::string stripped = lstrip_c(buf_, '\n');
                if (stripped.empty()) {
                    set_buf("");
                    return out;
                }
                set_buf(stripped);
                lead_ = false;
            }
            const long i = find(buf_, CALL_START);
            if (i < 0) {
                // hold a partial tag and the newlines before it: a following tool call drops them
                size_t j = buf_.size() - hold_back(buf_, {CALL_START});
                while (trim_newlines_ && j > 0 && buf_[j - 1] == '\n') --j;
                if (j > 0) {
                    Event e;
                    e.kind = Event::Kind::Content;
                    e.text = track(buf_.substr(0, j));
                    out.push_back(std::move(e));
                    set_buf(buf_.substr(j));
                }
                return out;
            }
            // an opener inside a code fence or inline code is a quoted example: text
            const Track snap = t_;
            track(buf_.substr(0, (size_t) i));
            const bool code = in_code();
            t_ = snap;
            if (code) {
                Event e;
                e.kind = Event::Kind::Content;
                e.text = track(buf_.substr(0, (size_t) i + CALL_START.size()));
                out.push_back(std::move(e));
                set_buf(sub(buf_, i + (long) CALL_START.size()));
                continue;
            }
            const std::string rest = lstrip(sub(buf_, i + (long) CALL_START.size()));
            if (rest.size() < FUNC_START.size() && is_prefix_of(rest, FUNC_START)) return out;   // the name has not arrived
            if (!starts(rest, FUNC_START)) {   // a tag the answer names but no call follows: text
                Event e;
                e.kind = Event::Kind::Content;
                e.text = track(buf_.substr(0, (size_t) i + CALL_START.size()));
                out.push_back(std::move(e));
                set_buf(sub(buf_, i + (long) CALL_START.size()));
                continue;
            }
            const std::string head = buf_.substr(0, (size_t) i);
            if (i && (!strip(head).empty() || !trim_newlines_)) {
                Event e;
                e.kind = Event::Kind::Content;
                e.text = track(trim_newlines_ ? rstrip_c(head, '\n') : head);
                out.push_back(std::move(e));
            }
            set_buf(sub(buf_, i + (long) CALL_START.size()));
            state_ = S::Call;
            call_has_end_ = buf_.find(CALL_END) != std::string::npos;
            call_check_ = call_has_end_;
            call_tail_ = last(buf_, CALL_END.size() - 1);
            call_open_tail_ = last(buf_, CALL_START.size() - 1);
            has_scan_tail_ = true;
            scan_tail_ = buf_;
        } else {
            long i = call_has_end_ && (final || call_check_) ? call_end(buf_, final) : -1;
            if (i < 0 && !final) call_check_ = false;
            if (stream_tools_) {
                if (i >= 0) {
                    // scan only the call, closed: its </tool_call> tells a quoted close inside a value
                    const std::string whole = buf_;
                    buf_ = whole.substr(0, (size_t) i + CALL_END.size());
                    has_scan_tail_ = false;
                    param_has_end_ = true;
                    param_wait_tags_ = false;
                    auto a = scan(true);
                    out.insert(out.end(), a.begin(), a.end());
                    auto b = close_scan();
                    out.insert(out.end(), b.begin(), b.end());
                    buf_ = whole;
                } else {
                    auto a = scan(final);
                    out.insert(out.end(), a.begin(), a.end());
                }
            }
            if (i < 0) return out;
            const std::string body = buf_.substr(0, (size_t) i);
            buf_ = sub(buf_, i + (long) CALL_END.size());
            std::string name = strip(body).substr(std::min(strip(body).size(), FUNC_START.size()));
            name = name.substr(0, name.find('>'));
            ToolCall call;
            if (!parse_tool_call(body, schema_of(name), call)) {
                Event e;
                e.kind = Event::Kind::Content;
                e.text = CALL_START + body + CALL_END;
                out.push_back(std::move(e));
                reset_scan();
                state_ = S::Content;
                lead_ = true;
                continue;
            }
            if (has_call_) call.id = scall_.id;
            Event e;
            e.kind = Event::Kind::ToolCall;
            e.call = std::move(call);
            out.push_back(std::move(e));
            reset_scan();
            state_ = S::Content;
            lead_ = true;
        }
    }
}

std::vector<Event> QwenParser::finish() {
    std::vector<Event> out = feed_final("", true);
    if (state_ == S::Call && stream_tools_ && has_call_) {
        if (ss_ == SS::Done) {   // only </tool_call> is missing
            ToolCall call;
            if (parse_tool_call(buf_, schema_of(scall_.name), call)) call.id = scall_.id;
            else call = scall_;
            Event e;
            e.kind = Event::Kind::ToolCall;
            e.call = std::move(call);
            out.push_back(std::move(e));
        }
        set_buf("");
        reset_scan();
        return out;
    }
    if (state_ == S::Reasoning && buf_ == THINK_END) {   // the output ends on a held tag: the thinking's end
        set_buf("");
        state_ = S::Content;
    }
    if (!buf_.empty()) {
        Event e;
        e.kind = state_ == S::Reasoning ? Event::Kind::Reasoning : Event::Kind::Content;
        e.text = state_ != S::Call ? buf_ : CALL_START + buf_;
        out.push_back(std::move(e));
        set_buf("");
    }
    return out;
}

}  // namespace basalt::front
