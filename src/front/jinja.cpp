// src/front/jinja.cpp - a Jinja2 interpreter for chat templates (include/basalt/front/jinja.hpp).
//
// The source is cut into text, output and statement segments with jinja2's whitespace rules (trim_blocks,
// lstrip_blocks, the - and + markers), each tag's inside is tokenized and parsed with jinja2's precedence (or, and,
// not, comparisons, + -, ~, * / // %, **, unary, then postfix: attributes, items, calls, filters and tests), and the
// tree is evaluated over Python-like values: lists and dicts are shared (a namespace is a dict its attributes set),
// printing follows Python's str and repr. Errors are thrown inside and returned as text.
#include "basalt/front/jinja.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace basalt::front::jinja {
namespace {

struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

[[noreturn]] void fail(const std::string& what) { throw Error(what); }

// ---------------------------------------------------------------- UTF-8

std::vector<uint32_t> to_cps(std::string_view s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char) s[i];
        const int n = c < 0x80 ? 0 : (c & 0xE0) == 0xC0 ? 1 : (c & 0xF0) == 0xE0 ? 2 : (c & 0xF8) == 0xF0 ? 3 : -1;
        uint32_t cp = n == 0 ? c : n == 1 ? (c & 0x1F) : n == 2 ? (c & 0x0F) : n == 3 ? (c & 0x07) : 0xFFFD;
        size_t len = 1;
        if (n > 0) {
            bool ok = i + (size_t) n < s.size();
            for (int k = 1; ok && k <= n; ++k) {
                const unsigned char d = (unsigned char) s[i + (size_t) k];
                if ((d & 0xC0) != 0x80) ok = false;
                else cp = (cp << 6) | (d & 0x3F);
            }
            if (ok) len = (size_t) n + 1;
            else cp = 0xFFFD;
        }
        out.push_back(cp);
        i += len;
    }
    return out;
}

void put_cp(std::string& s, uint32_t c) {
    if (c < 0x80) s += (char) c;
    else if (c < 0x800) {
        s += (char) (0xC0 | (c >> 6));
        s += (char) (0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        s += (char) (0xE0 | (c >> 12));
        s += (char) (0x80 | ((c >> 6) & 0x3F));
        s += (char) (0x80 | (c & 0x3F));
    } else {
        s += (char) (0xF0 | (c >> 18));
        s += (char) (0x80 | ((c >> 12) & 0x3F));
        s += (char) (0x80 | ((c >> 6) & 0x3F));
        s += (char) (0x80 | (c & 0x3F));
    }
}

std::string from_cps(const std::vector<uint32_t>& v, size_t a, size_t b) {
    std::string s;
    for (size_t i = a; i < b; ++i) put_cp(s, v[i]);
    return s;
}

bool is_space_cp(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x0B || c == 0x0C || c == 0x1C || c == 0x1D || c == 0x1E ||
           c == 0x1F || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 ||
           c == 0x202F || c == 0x205F || c == 0x3000;
}

std::string strip(std::string_view s, bool left, bool right, const std::string* chars = nullptr) {
    const std::vector<uint32_t> v = to_cps(s);
    std::vector<uint32_t> set;
    if (chars) set = to_cps(*chars);
    const auto drop = [&](uint32_t c) { return chars ? std::find(set.begin(), set.end(), c) != set.end() : is_space_cp(c); };
    size_t a = 0, b = v.size();
    if (left)
        while (a < b && drop(v[a])) ++a;
    if (right)
        while (b > a && drop(v[b - 1])) --b;
    return from_cps(v, a, b);
}

std::string ascii_lower(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    return s;
}
std::string ascii_upper(std::string s) {
    for (char& c : s)
        if (c >= 'a' && c <= 'z') c = (char) (c - 'a' + 'A');
    return s;
}

// ---------------------------------------------------------------- values

struct Value;
struct DictT;
struct Ctx;
using Args = std::vector<Value>;
using Kwargs = std::vector<std::pair<std::string, Value>>;
using Fn = std::function<Value(Ctx&, Args&, Kwargs&)>;

struct Value {
    enum class K : uint8_t { Undef, None, Bool, Int, Float, Str, List, Dict, Fn };
    K k = K::Undef;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::shared_ptr<std::vector<Value>> l;
    std::shared_ptr<DictT> m;
    std::shared_ptr<Fn> f;
    std::string undef_name;   // what an undefined value was looked up as (error messages)

    static Value undef(std::string name = {}) {
        Value v;
        v.undef_name = std::move(name);
        return v;
    }
    static Value none() {
        Value v;
        v.k = K::None;
        return v;
    }
    static Value boolean(bool x) {
        Value v;
        v.k = K::Bool;
        v.b = x;
        return v;
    }
    static Value integer(int64_t x) {
        Value v;
        v.k = K::Int;
        v.i = x;
        return v;
    }
    static Value number(double x) {
        Value v;
        v.k = K::Float;
        v.d = x;
        return v;
    }
    static Value str(std::string x) {
        Value v;
        v.k = K::Str;
        v.s = std::move(x);
        return v;
    }
    static Value list(std::vector<Value> x = {}) {
        Value v;
        v.k = K::List;
        v.l = std::make_shared<std::vector<Value>>(std::move(x));
        return v;
    }
    static Value dict();
    static Value fn(Fn x) {
        Value v;
        v.k = K::Fn;
        v.f = std::make_shared<Fn>(std::move(x));
        return v;
    }
    bool undefined() const { return k == K::Undef; }
    bool numeric() const { return k == K::Int || k == K::Float || k == K::Bool; }
    double num() const { return k == K::Float ? d : k == K::Bool ? (b ? 1.0 : 0.0) : (double) i; }
    int64_t inum() const { return k == K::Float ? (int64_t) d : k == K::Bool ? (b ? 1 : 0) : i; }
};

struct DictT {
    std::vector<std::pair<std::string, Value>> kv;
    const Value* get(std::string_view key) const {
        for (const auto& p : kv)
            if (p.first == key) return &p.second;
        return nullptr;
    }
    void put(const std::string& key, Value v) {
        for (auto& p : kv)
            if (p.first == key) {
                p.second = std::move(v);
                return;
            }
        kv.emplace_back(key, std::move(v));
    }
};

Value Value::dict() {
    Value v;
    v.k = K::Dict;
    v.m = std::make_shared<DictT>();
    return v;
}

Value from_json(const Json& j) {
    switch (j.type()) {
    case Json::Type::Null: return Value::none();
    case Json::Type::Bool: return Value::boolean(j.as_bool());
    case Json::Type::Int: {
        Value v = Value::integer(j.as_int());
        v.s = j.str();   // the digits of one past int64
        return v;
    }
    case Json::Type::Float: return Value::number(j.as_number());
    case Json::Type::String: return Value::str(j.str());
    case Json::Type::Array: {
        Value v = Value::list();
        for (const Json& x : j.items()) v.l->push_back(from_json(x));
        return v;
    }
    case Json::Type::Object: {
        Value v = Value::dict();
        for (const auto& [key, x] : j.members()) v.m->kv.emplace_back(key, from_json(x));
        return v;
    }
    }
    return Value::none();
}

Json to_json(const Value& v) {
    switch (v.k) {
    case Value::K::Undef:
    case Value::K::None: return Json();
    case Value::K::Bool: return Json(v.b);
    case Value::K::Int: return v.s.empty() ? Json(v.i) : Json::integer(v.s);
    case Value::K::Float: return Json(v.d);
    case Value::K::Str: return Json(v.s);
    case Value::K::List: {
        Json a = Json::array();
        for (const Value& x : *v.l) a.push_back(to_json(x));
        return a;
    }
    case Value::K::Dict: {
        Json o = Json::object();
        for (const auto& [key, x] : v.m->kv) o.members().emplace_back(key, to_json(x));
        return o;
    }
    case Value::K::Fn: fail("a function cannot be serialized to JSON");
    }
    return Json();
}

bool truthy(const Value& v) {
    switch (v.k) {
    case Value::K::Undef:
    case Value::K::None: return false;
    case Value::K::Bool: return v.b;
    case Value::K::Int: return v.i != 0;
    case Value::K::Float: return v.d != 0.0;
    case Value::K::Str: return !v.s.empty();
    case Value::K::List: return !v.l->empty();
    case Value::K::Dict: return !v.m->kv.empty();
    case Value::K::Fn: return true;
    }
    return false;
}

std::string py_str_float(double d) {
    if (std::isnan(d)) return "nan";
    if (std::isinf(d)) return d < 0 ? "-inf" : "inf";
    return py_float(d);
}

std::string repr(const Value& v);

std::string str_of(const Value& v) {
    switch (v.k) {
    case Value::K::Undef: return "";
    case Value::K::None: return "None";
    case Value::K::Bool: return v.b ? "True" : "False";
    case Value::K::Int: return v.s.empty() ? std::to_string(v.i) : v.s;
    case Value::K::Float: return py_str_float(v.d);
    case Value::K::Str: return v.s;
    case Value::K::Fn: return "<function>";
    default: return repr(v);
    }
}

std::string repr_str(const std::string& s) {
    const bool sq = s.find('\'') != std::string::npos, dq = s.find('"') != std::string::npos;
    const char q = sq && !dq ? '"' : '\'';
    std::string out(1, q);
    for (const uint32_t c : to_cps(s)) {
        if (c == (uint32_t) q || c == '\\') {
            out += '\\';
            out += (char) c;
        } else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20 || c == 0x7F) {
            char b[8];
            std::snprintf(b, sizeof b, "\\x%02x", c);
            out += b;
        } else if (c >= 0x80 && c < 0xA0) {   // C1 controls are not printable in Python
            char b[8];
            std::snprintf(b, sizeof b, "\\x%02x", c);
            out += b;
        } else put_cp(out, c);
    }
    out += q;
    return out;
}

std::string repr(const Value& v) {
    switch (v.k) {
    case Value::K::Str: return repr_str(v.s);
    case Value::K::Undef: return "";
    case Value::K::List: {
        std::string o = "[";
        for (size_t i = 0; i < v.l->size(); ++i) {
            if (i) o += ", ";
            o += repr((*v.l)[i]);
        }
        return o + "]";
    }
    case Value::K::Dict: {
        std::string o = "{";
        for (size_t i = 0; i < v.m->kv.size(); ++i) {
            if (i) o += ", ";
            o += repr_str(v.m->kv[i].first) + ": " + repr(v.m->kv[i].second);
        }
        return o + "}";
    }
    default: return str_of(v);
    }
}

std::string type_name(const Value& v) {
    switch (v.k) {
    case Value::K::Undef: return "undefined";
    case Value::K::None: return "NoneType";
    case Value::K::Bool: return "bool";
    case Value::K::Int: return "int";
    case Value::K::Float: return "float";
    case Value::K::Str: return "str";
    case Value::K::List: return "list";
    case Value::K::Dict: return "dict";
    case Value::K::Fn: return "function";
    }
    return "?";
}

bool equal(const Value& a, const Value& b) {
    if (a.numeric() && b.numeric()) {
        if (a.k != Value::K::Float && b.k != Value::K::Float) return a.inum() == b.inum() && a.s == b.s;
        return a.num() == b.num();
    }
    if (a.k != b.k) return false;
    switch (a.k) {
    case Value::K::Undef:
    case Value::K::None: return true;
    case Value::K::Str: return a.s == b.s;
    case Value::K::List:
        if (a.l->size() != b.l->size()) return false;
        for (size_t i = 0; i < a.l->size(); ++i)
            if (!equal((*a.l)[i], (*b.l)[i])) return false;
        return true;
    case Value::K::Dict:
        if (a.m->kv.size() != b.m->kv.size()) return false;
        for (const auto& [key, x] : a.m->kv) {
            const Value* y = b.m->get(key);
            if (!y || !equal(x, *y)) return false;
        }
        return true;
    case Value::K::Fn: return a.f == b.f;
    default: return false;
    }
}

// <0, 0, >0; strings, numbers, lists
int compare(const Value& a, const Value& b) {
    if (a.numeric() && b.numeric()) {
        const double x = a.num(), y = b.num();
        return x < y ? -1 : x > y ? 1 : 0;
    }
    if (a.k == Value::K::Str && b.k == Value::K::Str) return a.s < b.s ? -1 : a.s > b.s ? 1 : 0;
    if (a.k == Value::K::List && b.k == Value::K::List) {
        for (size_t i = 0; i < std::min(a.l->size(), b.l->size()); ++i)
            if (const int c = compare((*a.l)[i], (*b.l)[i])) return c;
        return a.l->size() < b.l->size() ? -1 : a.l->size() > b.l->size() ? 1 : 0;
    }
    fail("'<' not supported between " + type_name(a) + " and " + type_name(b));
}

int64_t length_of(const Value& v) {
    switch (v.k) {
    case Value::K::Str: return (int64_t) to_cps(v.s).size();
    case Value::K::List: return (int64_t) v.l->size();
    case Value::K::Dict: return (int64_t) v.m->kv.size();
    case Value::K::Undef: return 0;
    default: fail("object of type " + type_name(v) + " has no len()");
    }
}

// the items a for loop or a filter walks
std::vector<Value> iterate(const Value& v) {
    switch (v.k) {
    case Value::K::List: return *v.l;
    case Value::K::Dict: {
        std::vector<Value> out;
        for (const auto& p : v.m->kv) out.push_back(Value::str(p.first));
        return out;
    }
    case Value::K::Str: {
        std::vector<Value> out;
        const auto cps = to_cps(v.s);
        for (size_t i = 0; i < cps.size(); ++i) out.push_back(Value::str(from_cps(cps, i, i + 1)));
        return out;
    }
    case Value::K::Undef:
    case Value::K::None: return {};
    default: fail("'" + type_name(v) + "' object is not iterable");
    }
}

// ---------------------------------------------------------------- tokens of a tag

struct Tok {
    enum class T : uint8_t { Name, Str, Int, Float, Op, End } t = T::End;
    std::string s;
    int64_t i = 0;
    double d = 0;
};

std::string unescape(std::string_view body) {
    std::string out;
    for (size_t i = 0; i < body.size(); ++i) {
        const char c = body[i];
        if (c != '\\' || i + 1 >= body.size()) {
            out += c;
            continue;
        }
        const char e = body[++i];
        const auto hex = [&](int n) {
            uint32_t v = 0;
            for (int k = 0; k < n; ++k) {
                if (i + 1 >= body.size()) fail("a bad escape in a string literal");
                const char h = body[++i];
                v = v * 16 + (uint32_t) (h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10 : h >= 'A' && h <= 'F' ? h - 'A' + 10 : 0);
            }
            return v;
        };
        switch (e) {
        case 'n': out += '\n'; break;
        case 't': out += '\t'; break;
        case 'r': out += '\r'; break;
        case '\\': out += '\\'; break;
        case '\'': out += '\''; break;
        case '"': out += '"'; break;
        case 'a': out += '\a'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'v': out += '\v'; break;
        case '0': out += '\0'; break;
        case 'x': put_cp(out, hex(2)); break;
        case 'u': put_cp(out, hex(4)); break;
        case 'U': put_cp(out, hex(8)); break;
        case '\n': break;
        default:
            out += '\\';
            out += e;
        }
    }
    return out;
}

std::vector<Tok> tokenize(std::string_view s, int line) {
    std::vector<Tok> out;
    size_t i = 0;
    const auto at = [&](const char* op) { return s.compare(i, std::strlen(op), op) == 0; };
    while (i < s.size()) {
        const char c = s[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            ++i;
            continue;
        }
        Tok t;
        if (std::isalpha((unsigned char) c) || c == '_') {
            size_t j = i;
            while (j < s.size() && (std::isalnum((unsigned char) s[j]) || s[j] == '_')) ++j;
            t.t = Tok::T::Name;
            t.s = std::string(s.substr(i, j - i));
            i = j;
        } else if (std::isdigit((unsigned char) c)) {
            size_t j = i;
            bool flt = false;
            while (j < s.size() && (std::isdigit((unsigned char) s[j]) || s[j] == '_')) ++j;
            if (j + 1 < s.size() && s[j] == '.' && std::isdigit((unsigned char) s[j + 1])) {
                flt = true;
                ++j;
                while (j < s.size() && (std::isdigit((unsigned char) s[j]) || s[j] == '_')) ++j;
            }
            if (j < s.size() && (s[j] == 'e' || s[j] == 'E')) {
                size_t k = j + 1;
                if (k < s.size() && (s[k] == '+' || s[k] == '-')) ++k;
                if (k < s.size() && std::isdigit((unsigned char) s[k])) {
                    flt = true;
                    j = k;
                    while (j < s.size() && std::isdigit((unsigned char) s[j])) ++j;
                }
            }
            std::string num(s.substr(i, j - i));
            num.erase(std::remove(num.begin(), num.end(), '_'), num.end());
            if (flt) {
                t.t = Tok::T::Float;
                t.d = std::strtod(num.c_str(), nullptr);
            } else {
                t.t = Tok::T::Int;
                t.i = std::strtoll(num.c_str(), nullptr, 10);
            }
            i = j;
        } else if (c == '\'' || c == '"') {
            size_t j = i + 1;
            while (j < s.size() && s[j] != c) j += s[j] == '\\' ? 2 : 1;
            if (j >= s.size()) fail("line " + std::to_string(line) + ": an unterminated string literal");
            t.t = Tok::T::Str;
            t.s = unescape(s.substr(i + 1, j - i - 1));
            i = j + 1;
        } else {
            static const char* ops[] = {"**", "//", "==", "!=", "<=", ">=", "+", "-", "*", "/", "%", "~", "<", ">", "(", ")", "[",
                                        "]", "{", "}", ",", ".", ":", "|", "=", "!"};
            bool found = false;
            for (const char* op : ops)
                if (at(op)) {
                    t.t = Tok::T::Op;
                    t.s = op;
                    i += std::strlen(op);
                    found = true;
                    break;
                }
            if (!found) fail("line " + std::to_string(line) + ": unexpected character '" + std::string(1, c) + "'");
        }
        out.push_back(std::move(t));
    }
    out.push_back(Tok{});
    return out;
}

// ---------------------------------------------------------------- the tree

struct Expr;
using ExprP = std::unique_ptr<Expr>;

struct Expr {
    enum class E : uint8_t { Lit, Name, List, Dict, Attr, Item, Slice, Call, Filter, Test, Unary, Binary, Cond } e;
    Value lit;
    std::string name;   // Name, Attr, Filter, Test, Unary/Binary operator
    std::vector<ExprP> kids;   // operands, list items, dict keys and values in turn, call args
    std::vector<std::pair<std::string, ExprP>> kw;   // keyword arguments
    bool negated = false;   // Test
    bool has[3] = {false, false, false};   // Slice: which bounds exist
    int line = 0;
};

struct Stmt;
using Body = std::vector<std::unique_ptr<Stmt>>;

struct Stmt {
    enum class S : uint8_t { Text, Out, If, For, Set, SetBlock, Macro, Break, Continue, Block } s;
    std::string text;   // Text; Set/SetBlock/Macro target name
    ExprP expr;         // Out, For iterable, Set value
    ExprP cond;         // For filter
    std::vector<std::pair<ExprP, Body>> branches;   // If
    Body body, else_body;                           // For, SetBlock, Macro, Block (generation)
    std::vector<std::string> targets;               // For/Set names; Set ns.attr: {ns, attr} with attr_target
    bool attr_target = false;
    std::vector<std::pair<std::string, ExprP>> params;   // Macro: name and default (null without)
    int line = 0;
};

// ---------------------------------------------------------------- segments

struct Seg {
    enum class G : uint8_t { Text, Var, Block } g;
    std::string s;
    int line;
};

std::vector<Seg> segment(std::string_view src) {
    std::vector<Seg> out;
    std::string text;
    int line = 1;
    size_t i = 0;
    bool strip_next = false;   // a -%}: the next text loses its leading whitespace
    const auto count_lines = [&](size_t a, size_t b) {
        for (size_t k = a; k < b; ++k) line += src[k] == '\n';
    };
    const auto flush = [&]() {
        if (!text.empty()) out.push_back({Seg::G::Text, text, line});
        text.clear();
    };
    while (i < src.size()) {
        const size_t open = src.find('{', i);
        if (open == std::string_view::npos || open + 1 >= src.size()) {
            text.append(src.substr(i));
            count_lines(i, src.size());
            i = src.size();
            break;
        }
        const char kind = src[open + 1];
        if (kind != '{' && kind != '%' && kind != '#') {
            text.append(src.substr(i, open + 1 - i));
            count_lines(i, open + 1);
            i = open + 1;
            continue;
        }
        text.append(src.substr(i, open - i));
        count_lines(i, open);
        if (strip_next) {   // a -%} before: the text since that tag loses its leading whitespace
            size_t k = 0;
            while (k < text.size() && (text[k] == ' ' || text[k] == '\t' || text[k] == '\n' || text[k] == '\r')) ++k;
            text.erase(0, k);
            strip_next = false;
        }
        size_t p = open + 2;
        const bool minus_l = p < src.size() && src[p] == '-';
        const bool plus_l = p < src.size() && src[p] == '+';
        if (minus_l || plus_l) ++p;
        if (minus_l) {
            while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\n' || text.back() == '\r')) text.pop_back();
        } else if (kind != '{' && !plus_l) {   // lstrip_blocks: the tag alone after spaces and tabs from its line's start
            size_t b = open;
            while (b > 0 && (src[b - 1] == ' ' || src[b - 1] == '\t')) --b;
            if (b == 0 || src[b - 1] == '\n')
                for (size_t m = 0; m < open - b && !text.empty() && (text.back() == ' ' || text.back() == '\t'); ++m) text.pop_back();
        }
        // the tag's end, past string literals
        const char* close = kind == '{' ? "}}" : kind == '%' ? "%}" : "#}";
        size_t q = p;
        size_t end = std::string_view::npos;
        if (kind == '#') {
            end = src.find("#}", q);
        } else {
            char quote = 0;
            for (; q + 1 < src.size(); ++q) {
                const char c = src[q];
                if (quote) {
                    if (c == '\\') ++q;
                    else if (c == quote) quote = 0;
                    continue;
                }
                if (c == '\'' || c == '"') {
                    quote = c;
                    continue;
                }
                if (src[q] == close[0] && src[q + 1] == close[1]) {
                    end = q;
                    break;
                }
            }
        }
        if (end == std::string_view::npos) fail("line " + std::to_string(line) + ": a tag is not closed");
        size_t inner_end = end;
        const bool minus_r = inner_end > p && src[inner_end - 1] == '-';
        const bool plus_r = !minus_r && kind != '{' && inner_end > p && src[inner_end - 1] == '+';
        if (minus_r || plus_r) --inner_end;
        const std::string inner(src.substr(p, inner_end - p));
        const int tag_line = line;
        count_lines(open, end + 2);
        i = end + 2;
        if (kind == '#') {
            flush();
            if (minus_r) strip_next = true;
            else if (plus_r) {
            } else if (i < src.size() && src[i] == '\n') ++i, ++line;   // trim_blocks
            else if (i + 1 < src.size() && src[i] == '\r' && src[i + 1] == '\n') i += 2, ++line;
            continue;
        }
        // raw blocks: the text up to endraw as it is
        if (kind == '%') {
            const std::string word = strip(inner, true, true);
            if (word == "raw") {
                const size_t er = src.find("endraw", i);
                if (er == std::string_view::npos) fail("line " + std::to_string(tag_line) + ": raw without endraw");
                const size_t tag_open = src.rfind("{%", er);
                text.append(src.substr(i, tag_open - i));
                const size_t tag_close = src.find("%}", er);
                count_lines(i, tag_close + 2);
                i = tag_close + 2;
                continue;
            }
        }
        flush();
        out.push_back({kind == '{' ? Seg::G::Var : Seg::G::Block, inner, tag_line});
        if (minus_r) strip_next = true;
        else if (kind == '%' && !plus_r) {   // trim_blocks
            if (i < src.size() && src[i] == '\n') ++i, ++line;
            else if (i + 1 < src.size() && src[i] == '\r' && src[i + 1] == '\n') i += 2, ++line;
        }
    }
    if (strip_next) {
        size_t k = 0;
        while (k < text.size() && (text[k] == ' ' || text[k] == '\t' || text[k] == '\n' || text[k] == '\r')) ++k;
        text.erase(0, k);
    }
    flush();
    return out;
}

// ---------------------------------------------------------------- the parser

struct ExprParser {
    std::vector<Tok> t;
    size_t i = 0;
    int line = 0;

    const Tok& cur() const { return t[i]; }
    bool op(const char* o) const { return t[i].t == Tok::T::Op && t[i].s == o; }
    bool name(const char* n) const { return t[i].t == Tok::T::Name && t[i].s == n; }
    void expect_op(const char* o) {
        if (!op(o)) fail("line " + std::to_string(line) + ": expected '" + o + "'");
        ++i;
    }
    ExprP make(Expr::E e) {
        auto x = std::make_unique<Expr>();
        x->e = e;
        x->line = line;
        return x;
    }
    ExprP bin(const std::string& o, ExprP a, ExprP b) {
        ExprP x = make(Expr::E::Binary);
        x->name = o;
        x->kids.push_back(std::move(a));
        x->kids.push_back(std::move(b));
        return x;
    }

    ExprP expression() {   // a if b else c
        ExprP a = or_expr();
        if (name("if")) {
            ++i;
            ExprP c = or_expr();
            ExprP els;
            if (name("else")) {
                ++i;
                els = expression();
            }
            ExprP x = make(Expr::E::Cond);
            x->kids.push_back(std::move(a));
            x->kids.push_back(std::move(c));
            x->kids.push_back(els ? std::move(els) : nullptr);
            return x;
        }
        return a;
    }
    ExprP or_expr() {
        ExprP a = and_expr();
        while (name("or")) {
            ++i;
            a = bin("or", std::move(a), and_expr());
        }
        return a;
    }
    ExprP and_expr() {
        ExprP a = not_expr();
        while (name("and")) {
            ++i;
            a = bin("and", std::move(a), not_expr());
        }
        return a;
    }
    ExprP not_expr() {
        if (name("not")) {
            ++i;
            ExprP x = make(Expr::E::Unary);
            x->name = "not";
            x->kids.push_back(not_expr());
            return x;
        }
        return compare_expr();
    }
    ExprP compare_expr() {
        ExprP a = add_expr();
        while (true) {
            std::string o;
            if (op("==") || op("!=") || op("<") || op(">") || op("<=") || op(">=")) o = cur().s, ++i;
            else if (name("in")) o = "in", ++i;
            else if (name("not") && t[i + 1].t == Tok::T::Name && t[i + 1].s == "in") o = "notin", i += 2;
            else break;
            a = bin(o, std::move(a), add_expr());
        }
        return a;
    }
    ExprP add_expr() {
        ExprP a = concat_expr();
        while (op("+") || op("-")) {
            const std::string o = cur().s;
            ++i;
            a = bin(o, std::move(a), concat_expr());
        }
        return a;
    }
    ExprP concat_expr() {
        ExprP a = mul_expr();
        while (op("~")) {
            ++i;
            a = bin("~", std::move(a), mul_expr());
        }
        return a;
    }
    ExprP mul_expr() {
        ExprP a = pow_expr();
        while (op("*") || op("/") || op("//") || op("%")) {
            const std::string o = cur().s;
            ++i;
            a = bin(o, std::move(a), pow_expr());
        }
        return a;
    }
    ExprP pow_expr() {
        ExprP a = unary_expr(true);
        while (op("**")) {
            ++i;
            a = bin("**", std::move(a), unary_expr(true));
        }
        return a;
    }
    ExprP unary_expr(bool with_filter) {
        ExprP x;
        if (op("-") || op("+")) {
            const std::string o = cur().s;
            ++i;
            x = make(Expr::E::Unary);
            x->name = o;
            x->kids.push_back(unary_expr(false));
        } else {
            x = postfix(primary());
        }
        if (with_filter) x = filter_expr(std::move(x));
        return x;
    }
    void call_args(Expr& x) {
        expect_op("(");
        while (!op(")")) {
            if (cur().t == Tok::T::Name && t[i + 1].t == Tok::T::Op && t[i + 1].s == "=") {
                std::string k = cur().s;
                i += 2;
                x.kw.emplace_back(std::move(k), expression());
            } else {
                x.kids.push_back(expression());
            }
            if (op(",")) ++i;
            else if (!op(")")) fail("line " + std::to_string(line) + ": expected ',' or ')' in a call");
        }
        ++i;
    }
    ExprP primary() {
        const Tok& k = cur();
        if (k.t == Tok::T::Name) {
            ++i;
            ExprP x = make(Expr::E::Lit);
            if (k.s == "true" || k.s == "True") x->lit = Value::boolean(true);
            else if (k.s == "false" || k.s == "False") x->lit = Value::boolean(false);
            else if (k.s == "none" || k.s == "None") x->lit = Value::none();
            else {
                x->e = Expr::E::Name;
                x->name = k.s;
            }
            return x;
        }
        if (k.t == Tok::T::Str) {
            std::string s;
            while (cur().t == Tok::T::Str) s += t[i++].s;   // adjacent literals join
            ExprP x = make(Expr::E::Lit);
            x->lit = Value::str(std::move(s));
            return x;
        }
        if (k.t == Tok::T::Int || k.t == Tok::T::Float) {
            ++i;
            ExprP x = make(Expr::E::Lit);
            x->lit = k.t == Tok::T::Int ? Value::integer(k.i) : Value::number(k.d);
            return x;
        }
        if (op("(")) {   // a parenthesised expression or a tuple
            ++i;
            if (op(")")) {
                ++i;
                return make(Expr::E::List);
            }
            ExprP first = expression();
            if (op(",")) {
                ExprP x = make(Expr::E::List);
                x->kids.push_back(std::move(first));
                while (op(",")) {
                    ++i;
                    if (op(")")) break;
                    x->kids.push_back(expression());
                }
                expect_op(")");
                return x;
            }
            expect_op(")");
            return first;
        }
        if (op("[")) {
            ++i;
            ExprP x = make(Expr::E::List);
            while (!op("]")) {
                x->kids.push_back(expression());
                if (op(",")) ++i;
                else if (!op("]")) fail("line " + std::to_string(line) + ": expected ',' or ']'");
            }
            ++i;
            return x;
        }
        if (op("{")) {
            ++i;
            ExprP x = make(Expr::E::Dict);
            while (!op("}")) {
                x->kids.push_back(expression());
                expect_op(":");
                x->kids.push_back(expression());
                if (op(",")) ++i;
                else if (!op("}")) fail("line " + std::to_string(line) + ": expected ',' or '}'");
            }
            ++i;
            return x;
        }
        fail("line " + std::to_string(line) + ": unexpected '" + (k.t == Tok::T::End ? std::string("end of tag") : k.s) + "'");
    }
    ExprP postfix(ExprP x) {
        while (true) {
            if (op(".")) {
                ++i;
                if (cur().t != Tok::T::Name && cur().t != Tok::T::Int) fail("line " + std::to_string(line) + ": a name after '.'");
                ExprP a = make(Expr::E::Attr);
                a->name = cur().t == Tok::T::Int ? std::to_string(cur().i) : cur().s;
                ++i;
                a->kids.push_back(std::move(x));
                x = std::move(a);
            } else if (op("[")) {
                ++i;
                ExprP parts[3];
                bool slice = false;
                int n = 0;
                bool has[3] = {false, false, false};
                while (true) {
                    if (op(":")) {
                        slice = true;
                        ++i;
                        if (++n > 2) fail("line " + std::to_string(line) + ": a bad slice");
                        continue;
                    }
                    if (op("]")) break;
                    parts[n] = expression();
                    has[n] = true;
                }
                ++i;
                if (slice) {
                    ExprP s = make(Expr::E::Slice);
                    s->kids.push_back(std::move(x));
                    for (int k = 0; k < 3; ++k) {
                        s->has[k] = has[k];
                        s->kids.push_back(std::move(parts[k]));
                    }
                    x = std::move(s);
                } else {
                    ExprP it = make(Expr::E::Item);
                    it->kids.push_back(std::move(x));
                    it->kids.push_back(std::move(parts[0]));
                    x = std::move(it);
                }
            } else if (op("(")) {
                ExprP c = make(Expr::E::Call);
                c->kids.push_back(std::move(x));
                call_args(*c);
                x = std::move(c);
            } else {
                return x;
            }
        }
    }
    ExprP filter_expr(ExprP x) {
        while (true) {
            if (op("|")) {
                ++i;
                if (cur().t != Tok::T::Name) fail("line " + std::to_string(line) + ": a filter name after '|'");
                ExprP f = make(Expr::E::Filter);
                f->name = cur().s;
                ++i;
                while (op(".")) {   // dotted filter names
                    ++i;
                    f->name += "." + cur().s;
                    ++i;
                }
                f->kids.push_back(std::move(x));
                if (op("(")) call_args(*f);
                x = std::move(f);
            } else if (name("is")) {
                ++i;
                ExprP te = make(Expr::E::Test);
                if (name("not")) {
                    te->negated = true;
                    ++i;
                }
                if (cur().t != Tok::T::Name) fail("line " + std::to_string(line) + ": a test name after 'is'");
                te->name = cur().s;
                ++i;
                te->kids.push_back(std::move(x));
                if (op("(")) call_args(*te);
                else if (cur().t == Tok::T::Str || cur().t == Tok::T::Int || cur().t == Tok::T::Float ||
                         (cur().t == Tok::T::Name && !name("and") && !name("or") && !name("else") && !name("if") && !name("in") &&
                          !name("is") && !name("not")) ||
                         op("[") || op("{"))
                    te->kids.push_back(primary());   // a test's one argument without parentheses
                x = std::move(te);
            } else if (op("(")) {
                ExprP c = make(Expr::E::Call);
                c->kids.push_back(std::move(x));
                call_args(*c);
                x = std::move(c);
            } else {
                return x;
            }
        }
    }
    void end() {
        if (cur().t != Tok::T::End) fail("line " + std::to_string(line) + ": unexpected '" + cur().s + "'");
    }
};

struct TreeParser {
    std::vector<Seg> segs;
    size_t at = 0;

    // the first word of a block segment
    static std::string word(const Seg& s) {
        size_t i = 0;
        while (i < s.s.size() && std::isspace((unsigned char) s.s[i])) ++i;
        size_t j = i;
        while (j < s.s.size() && (std::isalnum((unsigned char) s.s[j]) || s.s[j] == '_')) ++j;
        return s.s.substr(i, j - i);
    }

    // statements until a block whose word is in `stops` (returned, not consumed); "" at the end
    std::string body(Body& out, std::initializer_list<const char*> stops) {
        while (at < segs.size()) {
            const Seg& s = segs[at];
            if (s.g == Seg::G::Text) {
                auto st = std::make_unique<Stmt>();
                st->s = Stmt::S::Text;
                st->text = s.s;
                out.push_back(std::move(st));
                ++at;
                continue;
            }
            if (s.g == Seg::G::Var) {
                ExprParser p{tokenize(s.s, s.line), 0, s.line};
                auto st = std::make_unique<Stmt>();
                st->s = Stmt::S::Out;
                st->expr = p.expression();
                p.end();
                st->line = s.line;
                out.push_back(std::move(st));
                ++at;
                continue;
            }
            const std::string w = word(s);
            for (const char* stop : stops)
                if (w == stop) return w;
            out.push_back(statement());
        }
        if (stops.size() > 0) fail("unexpected end of template (an unclosed block)");
        return "";
    }

    std::unique_ptr<Stmt> statement() {
        const Seg& s = segs[at++];
        ExprParser p{tokenize(s.s, s.line), 0, s.line};
        const std::string w = p.cur().s;
        ++p.i;
        auto st = std::make_unique<Stmt>();
        st->line = s.line;
        const auto close = [&](const char* endword) {
            const Seg& e = segs[at++];
            ExprParser ep{tokenize(e.s, e.line), 0, e.line};
            if (ep.cur().s != endword) fail("line " + std::to_string(e.line) + ": expected " + endword);
            ++ep.i;
            ep.end();
        };
        if (w == "if") {
            st->s = Stmt::S::If;
            ExprP c = p.expression();
            p.end();
            Body b;
            std::string stop = body(b, {"elif", "else", "endif"});
            st->branches.emplace_back(std::move(c), std::move(b));
            while (stop == "elif") {
                const Seg& e = segs[at++];
                ExprParser ep{tokenize(e.s, e.line), 1, e.line};
                ExprP ec = ep.expression();
                ep.end();
                Body eb;
                stop = body(eb, {"elif", "else", "endif"});
                st->branches.emplace_back(std::move(ec), std::move(eb));
            }
            if (stop == "else") {
                ++at;
                body(st->else_body, {"endif"});
            }
            close("endif");
        } else if (w == "for") {
            st->s = Stmt::S::For;
            while (true) {
                if (p.cur().t != Tok::T::Name) fail("line " + std::to_string(s.line) + ": a loop variable expected");
                st->targets.push_back(p.cur().s);
                ++p.i;
                if (p.op(",")) {
                    ++p.i;
                    continue;
                }
                break;
            }
            if (!p.name("in")) fail("line " + std::to_string(s.line) + ": 'in' expected in a for");
            ++p.i;
            st->expr = p.or_expr();   // not a conditional: 'if' filters the loop
            while (p.op("|") || p.name("is")) st->expr = p.filter_expr(std::move(st->expr));
            if (p.name("if")) {
                ++p.i;
                st->cond = p.expression();
            }
            if (p.name("recursive")) fail("line " + std::to_string(s.line) + ": recursive loops are not supported");
            p.end();
            const std::string stop = body(st->body, {"else", "endfor"});
            if (stop == "else") {
                ++at;
                body(st->else_body, {"endfor"});
            }
            close("endfor");
        } else if (w == "set") {
            if (p.cur().t != Tok::T::Name) fail("line " + std::to_string(s.line) + ": a name after set");
            st->targets.push_back(p.cur().s);
            ++p.i;
            if (p.op(".")) {
                ++p.i;
                st->attr_target = true;
                st->targets.push_back(p.cur().s);
                ++p.i;
            }
            while (p.op(",")) {
                ++p.i;
                st->targets.push_back(p.cur().s);
                ++p.i;
            }
            if (p.op("=")) {
                ++p.i;
                st->s = Stmt::S::Set;
                st->expr = p.expression();
                if (p.op(",")) {   // a tuple without parentheses
                    ExprP x = p.make(Expr::E::List);
                    x->kids.push_back(std::move(st->expr));
                    while (p.op(",")) {
                        ++p.i;
                        x->kids.push_back(p.expression());
                    }
                    st->expr = std::move(x);
                }
                p.end();
            } else {
                st->s = Stmt::S::SetBlock;
                while (p.op("|")) st->expr = p.filter_expr(p.make(Expr::E::Lit));   // set x | filter: rare
                p.end();
                body(st->body, {"endset"});
                close("endset");
            }
        } else if (w == "macro") {
            st->s = Stmt::S::Macro;
            st->text = p.cur().s;
            ++p.i;
            p.expect_op("(");
            while (!p.op(")")) {
                std::string pn = p.cur().s;
                ++p.i;
                ExprP def;
                if (p.op("=")) {
                    ++p.i;
                    def = p.expression();
                }
                st->params.emplace_back(std::move(pn), std::move(def));
                if (p.op(",")) ++p.i;
            }
            ++p.i;
            p.end();
            body(st->body, {"endmacro"});
            close("endmacro");
        } else if (w == "break" || w == "continue") {
            st->s = w == "break" ? Stmt::S::Break : Stmt::S::Continue;
            p.end();
        } else if (w == "generation") {   // an assistant-mask marker for training: its body as it is
            st->s = Stmt::S::Block;
            p.end();
            body(st->body, {"endgeneration"});
            close("endgeneration");
        } else if (w == "filter") {
            fail("line " + std::to_string(s.line) + ": filter blocks are not supported");
        } else {
            fail("line " + std::to_string(s.line) + ": unknown tag '" + w + "'");
        }
        return st;
    }
};

// ---------------------------------------------------------------- evaluation

enum class Flow { Normal, Break, Continue };

struct Ctx {
    std::vector<std::vector<std::pair<std::string, Value>>> scopes;
    std::string* out = nullptr;
    int depth = 0;

    const Value* find(const std::string& n) const {
        for (size_t k = scopes.size(); k-- > 0;)
            for (const auto& p : scopes[k])
                if (p.first == n) return &p.second;
        return nullptr;
    }
    void set(const std::string& n, Value v) {
        auto& sc = scopes.back();
        for (auto& p : sc)
            if (p.first == n) {
                p.second = std::move(v);
                return;
            }
        sc.emplace_back(n, std::move(v));
    }
};

Value eval(Ctx& c, const Expr& x);
Flow exec(Ctx& c, const Body& b);

const Value* kwarg(const Kwargs& kw, const char* name) {
    for (const auto& p : kw)
        if (p.first == name) return &p.second;
    return nullptr;
}
// the argument at position i or keyword `name`
const Value* arg(const Args& a, const Kwargs& kw, size_t i, const char* name) {
    if (i < a.size()) return &a[i];
    return kwarg(kw, name);
}

Value attr_of(const Value& v, const std::string& n);

// ---------------------------------------------------------------- tests

bool run_test(Ctx& c, const std::string& n, const Value& v, Args& a) {
    (void) c;
    const auto a0 = [&]() -> const Value& {
        if (a.empty()) fail("test '" + n + "' needs an argument");
        return a[0];
    };
    if (n == "defined") return !v.undefined();
    if (n == "undefined") return v.undefined();
    if (n == "none") return v.k == Value::K::None;
    if (n == "boolean") return v.k == Value::K::Bool;
    if (n == "true") return v.k == Value::K::Bool && v.b;
    if (n == "false") return v.k == Value::K::Bool && !v.b;
    if (n == "integer") return v.k == Value::K::Int;
    if (n == "float") return v.k == Value::K::Float;
    if (n == "number") return v.numeric();
    if (n == "string") return v.k == Value::K::Str;
    if (n == "mapping") return v.k == Value::K::Dict;
    if (n == "iterable") return v.k == Value::K::List || v.k == Value::K::Dict || v.k == Value::K::Str;
    if (n == "sequence") return v.k == Value::K::List || v.k == Value::K::Dict || v.k == Value::K::Str;
    if (n == "callable") return v.k == Value::K::Fn;
    if (n == "even") return v.numeric() && v.inum() % 2 == 0;
    if (n == "odd") return v.numeric() && v.inum() % 2 != 0;
    if (n == "divisibleby") return a0().inum() != 0 && v.inum() % a0().inum() == 0;
    if (n == "eq" || n == "equalto" || n == "==") return equal(v, a0());
    if (n == "ne" || n == "!=") return !equal(v, a0());
    if (n == "lt" || n == "lessthan" || n == "<") return compare(v, a0()) < 0;
    if (n == "le" || n == "<=") return compare(v, a0()) <= 0;
    if (n == "gt" || n == "greaterthan" || n == ">") return compare(v, a0()) > 0;
    if (n == "ge" || n == ">=") return compare(v, a0()) >= 0;
    if (n == "lower") return v.k == Value::K::Str && ascii_lower(v.s) == v.s;
    if (n == "upper") return v.k == Value::K::Str && ascii_upper(v.s) == v.s;
    if (n == "sameas") {
        const Value& o = a0();
        if (v.k != o.k) return false;
        if (v.k == Value::K::List) return v.l == o.l;
        if (v.k == Value::K::Dict) return v.m == o.m;
        return equal(v, o);
    }
    if (n == "in") {
        const Value& o = a0();
        if (o.k == Value::K::Str) return v.k == Value::K::Str && o.s.find(v.s) != std::string::npos;
        if (o.k == Value::K::Dict) return v.k == Value::K::Str && o.m->get(v.s) != nullptr;
        for (const Value& e : iterate(o))
            if (equal(e, v)) return true;
        return false;
    }
    fail("no test named '" + n + "'");
}

// ---------------------------------------------------------------- filters

Value call_value(Ctx& c, const Value& f, Args& a, Kwargs& kw) {
    if (f.k != Value::K::Fn) fail((f.undefined() && !f.undef_name.empty() ? "'" + f.undef_name + "' is undefined" : "'" + type_name(f) + "' object is not callable"));
    return (*f.f)(c, a, kw);
}

Value run_filter(Ctx& c, const std::string& n, const Value& v, Args& a, Kwargs& kw);

std::string html_escape(const std::string& s) {
    std::string o;
    for (const char ch : s) {
        switch (ch) {
        case '&': o += "&amp;"; break;
        case '<': o += "&lt;"; break;
        case '>': o += "&gt;"; break;
        case '"': o += "&#34;"; break;
        case '\'': o += "&#39;"; break;
        default: o += ch;
        }
    }
    return o;
}

// the attribute path "a.b" of a value (selectattr, map, sort, join ... attribute=)
Value attr_path(const Value& v, const std::string& path) {
    Value cur = v;
    size_t i = 0;
    while (i <= path.size()) {
        size_t j = path.find('.', i);
        if (j == std::string::npos) j = path.size();
        const std::string part = path.substr(i, j - i);
        if (cur.k == Value::K::List && !part.empty() && std::all_of(part.begin(), part.end(), ::isdigit)) {
            const size_t k = (size_t) std::stoll(part);
            cur = k < cur.l->size() ? (*cur.l)[k] : Value::undef(part);
        } else {
            cur = attr_of(cur, part);
        }
        i = j + 1;
    }
    return cur;
}

// a sort key for jinja2's case-insensitive ordering
Value fold(const Value& v, bool case_sensitive) {
    if (!case_sensitive && v.k == Value::K::Str) return Value::str(ascii_lower(v.s));
    return v;
}

Value run_filter(Ctx& c, const std::string& n, const Value& v, Args& a, Kwargs& kw) {
    if (n == "safe") return v;
    if (n == "string") return Value::str(str_of(v));
    if (n == "trim") {
        const Value* ch = arg(a, kw, 0, "chars");
        const std::string s = str_of(v);
        if (ch && ch->k == Value::K::Str) return Value::str(strip(s, true, true, &ch->s));
        return Value::str(strip(s, true, true));
    }
    if (n == "tojson") {
        const Value* ind = arg(a, kw, 0, "indent");
        return Value::str(to_json(v).dump_py(false, ind && ind->numeric() ? (int) ind->inum() : -1));
    }
    if (n == "length" || n == "count") return Value::integer(length_of(v));
    if (n == "default" || n == "d") {
        const Value* def = arg(a, kw, 0, "default_value");
        const Value* boolean = arg(a, kw, 1, "boolean");
        const bool use = v.undefined() || (boolean && truthy(*boolean) && !truthy(v));
        return use ? (def ? *def : Value::str("")) : v;
    }
    if (n == "upper") return Value::str(ascii_upper(str_of(v)));
    if (n == "lower") return Value::str(ascii_lower(str_of(v)));
    if (n == "capitalize") {
        std::string s = ascii_lower(str_of(v));
        if (!s.empty() && s[0] >= 'a' && s[0] <= 'z') s[0] = (char) (s[0] - 'a' + 'A');
        return Value::str(s);
    }
    if (n == "title") {
        std::string s = str_of(v);
        bool start = true;
        for (char& ch : s) {
            const bool alpha = std::isalpha((unsigned char) ch) != 0;
            if (alpha) ch = start ? (char) std::toupper((unsigned char) ch) : (char) std::tolower((unsigned char) ch);
            start = !alpha;
        }
        return Value::str(s);
    }
    if (n == "items") {
        Value out = Value::list();
        if (v.k == Value::K::Dict)
            for (const auto& [key, x] : v.m->kv) out.l->push_back(Value::list({Value::str(key), x}));
        else if (!v.undefined()) fail("items of a " + type_name(v));
        return out;
    }
    if (n == "dictsort") {
        if (v.k != Value::K::Dict) fail("dictsort of a " + type_name(v));
        const Value* cs = arg(a, kw, 0, "case_sensitive");
        const Value* by = arg(a, kw, 1, "by");
        const Value* rev = arg(a, kw, 2, "reverse");
        const bool by_value = by && by->k == Value::K::Str && by->s == "value";
        std::vector<std::pair<std::string, Value>> kv = v.m->kv;
        const bool sens = cs && truthy(*cs);
        std::stable_sort(kv.begin(), kv.end(), [&](const auto& x, const auto& y) {
            const Value kx = by_value ? fold(x.second, sens) : fold(Value::str(x.first), sens);
            const Value ky = by_value ? fold(y.second, sens) : fold(Value::str(y.first), sens);
            return compare(kx, ky) < 0;
        });
        if (rev && truthy(*rev)) std::reverse(kv.begin(), kv.end());
        Value out = Value::list();
        for (auto& [key, x] : kv) out.l->push_back(Value::list({Value::str(key), x}));
        return out;
    }
    if (n == "list") return Value::list(iterate(v));
    if (n == "first") {
        const auto items = iterate(v);
        return items.empty() ? Value::undef() : items.front();
    }
    if (n == "last") {
        const auto items = iterate(v);
        return items.empty() ? Value::undef() : items.back();
    }
    if (n == "reverse") {
        if (v.k == Value::K::Str) {
            auto cps = to_cps(v.s);
            std::reverse(cps.begin(), cps.end());
            return Value::str(from_cps(cps, 0, cps.size()));
        }
        auto items = iterate(v);
        std::reverse(items.begin(), items.end());
        return Value::list(std::move(items));
    }
    if (n == "join") {
        const Value* sep = arg(a, kw, 0, "d");
        const Value* at = arg(a, kw, 1, "attribute");
        std::string out;
        bool first = true;
        for (const Value& e : iterate(v)) {
            if (!first && sep) out += str_of(*sep);
            first = false;
            out += str_of(at ? attr_path(e, str_of(*at)) : e);
        }
        return Value::str(out);
    }
    if (n == "replace") {
        std::string s = str_of(v);
        const Value* from = arg(a, kw, 0, "old");
        const Value* to = arg(a, kw, 1, "new");
        const Value* cnt = arg(a, kw, 2, "count");
        if (!from || !to) fail("replace needs two arguments");
        const std::string f = str_of(*from), t = str_of(*to);
        int64_t left = cnt && cnt->numeric() ? cnt->inum() : -1;
        if (f.empty()) return Value::str(s);
        std::string out;
        size_t i = 0;
        while (left != 0) {
            const size_t j = s.find(f, i);
            if (j == std::string::npos) break;
            out += s.substr(i, j - i) + t;
            i = j + f.size();
            if (left > 0) --left;
        }
        out += s.substr(i);
        return Value::str(out);
    }
    if (n == "int") {
        const Value* def = arg(a, kw, 0, "default");
        if (v.numeric()) return Value::integer(v.k == Value::K::Float ? (int64_t) std::trunc(v.d) : v.inum());
        if (v.k == Value::K::Str) {
            const std::string s = strip(v.s, true, true);
            char* end = nullptr;
            const long long x = std::strtoll(s.c_str(), &end, 10);
            if (!s.empty() && end && *end == 0) return Value::integer(x);
            const double d = std::strtod(s.c_str(), &end);
            if (!s.empty() && end && *end == 0) return Value::integer((int64_t) d);
        }
        return def ? *def : Value::integer(0);
    }
    if (n == "float") {
        const Value* def = arg(a, kw, 0, "default");
        if (v.numeric()) return Value::number(v.num());
        if (v.k == Value::K::Str) {
            const std::string s = strip(v.s, true, true);
            char* end = nullptr;
            const double d = std::strtod(s.c_str(), &end);
            if (!s.empty() && end && *end == 0) return Value::number(d);
        }
        return def ? *def : Value::number(0.0);
    }
    if (n == "abs") return v.k == Value::K::Float ? Value::number(std::fabs(v.d)) : Value::integer(std::llabs(v.inum()));
    if (n == "round") {
        const Value* prec = arg(a, kw, 0, "precision");
        const Value* method = arg(a, kw, 1, "method");
        const int p = prec ? (int) prec->inum() : 0;
        const double m = std::pow(10.0, p);
        const std::string how = method ? str_of(*method) : "common";
        const double x = v.num() * m;
        const double r = how == "ceil" ? std::ceil(x) : how == "floor" ? std::floor(x) : std::round(x);
        return Value::number(r / m);
    }
    if (n == "wordcount") {
        int64_t words = 0;
        bool in = false;
        for (const char ch : str_of(v)) {
            const bool w = std::isalnum((unsigned char) ch) || ch == '_' || (unsigned char) ch >= 0x80;
            if (w && !in) ++words;
            in = w;
        }
        return Value::integer(words);
    }
    if (n == "indent") {
        const Value* width = arg(a, kw, 0, "width");
        const Value* first = arg(a, kw, 1, "first");
        const Value* blank = arg(a, kw, 2, "blank");
        const std::string pad = width && width->k == Value::K::Str ? width->s : std::string((size_t) (width ? width->inum() : 4), ' ');
        const std::string s = str_of(v);
        std::string out;
        size_t i = 0;
        bool first_line = true;
        while (i <= s.size()) {
            size_t j = s.find('\n', i);
            const bool last = j == std::string::npos;
            if (last) j = s.size();
            const std::string line = s.substr(i, j - i);
            const bool indent = (first_line ? (first && truthy(*first)) : true) && (!line.empty() || (blank && truthy(*blank)));
            out += (indent ? pad : "") + line;
            if (!last) out += '\n';
            first_line = false;
            if (last) break;
            i = j + 1;
        }
        return Value::str(out);
    }
    if (n == "e" || n == "escape" || n == "forceescape") return Value::str(html_escape(str_of(v)));
    if (n == "unique") {
        const Value* cs = arg(a, kw, 0, "case_sensitive");
        const Value* at = arg(a, kw, 1, "attribute");
        std::vector<Value> seen, out;
        for (const Value& e : iterate(v)) {
            const Value key = fold(at ? attr_path(e, str_of(*at)) : e, cs && truthy(*cs));
            if (std::none_of(seen.begin(), seen.end(), [&](const Value& s) { return equal(s, key); })) {
                seen.push_back(key);
                out.push_back(e);
            }
        }
        return Value::list(std::move(out));
    }
    if (n == "sort") {
        const Value* rev = arg(a, kw, 0, "reverse");
        const Value* cs = arg(a, kw, 1, "case_sensitive");
        const Value* at = arg(a, kw, 2, "attribute");
        auto items = iterate(v);
        const bool sens = cs && truthy(*cs);
        std::stable_sort(items.begin(), items.end(), [&](const Value& x, const Value& y) {
            return compare(fold(at ? attr_path(x, str_of(*at)) : x, sens), fold(at ? attr_path(y, str_of(*at)) : y, sens)) < 0;
        });
        if (rev && truthy(*rev)) std::reverse(items.begin(), items.end());
        return Value::list(std::move(items));
    }
    if (n == "sum") {
        const Value* at = arg(a, kw, 0, "attribute");
        const Value* start = arg(a, kw, 1, "start");
        Value acc = start ? *start : Value::integer(0);
        for (const Value& e : iterate(v)) {
            const Value x = at ? attr_path(e, str_of(*at)) : e;
            if (acc.k == Value::K::Float || x.k == Value::K::Float) acc = Value::number(acc.num() + x.num());
            else acc = Value::integer(acc.inum() + x.inum());
        }
        return acc;
    }
    if (n == "min" || n == "max") {
        const Value* cs = arg(a, kw, 0, "case_sensitive");
        const Value* at = arg(a, kw, 1, "attribute");
        const auto items = iterate(v);
        if (items.empty()) return Value::undef();
        size_t best = 0;
        for (size_t i = 1; i < items.size(); ++i) {
            const int cmp = compare(fold(at ? attr_path(items[i], str_of(*at)) : items[i], cs && truthy(*cs)),
                                    fold(at ? attr_path(items[best], str_of(*at)) : items[best], cs && truthy(*cs)));
            if (n == "min" ? cmp < 0 : cmp > 0) best = i;
        }
        return items[best];
    }
    if (n == "map") {
        Value out = Value::list();
        const Value* at = kwarg(kw, "attribute");
        if (at) {
            const Value* def = kwarg(kw, "default");
            for (const Value& e : iterate(v)) {
                Value x = attr_path(e, str_of(*at));
                out.l->push_back(x.undefined() && def ? *def : x);
            }
            return out;
        }
        if (a.empty()) fail("map needs a filter name or attribute=");
        const std::string f = str_of(a[0]);
        Args rest(a.begin() + 1, a.end());
        for (const Value& e : iterate(v)) {
            Args ra = rest;
            Kwargs rk;
            out.l->push_back(run_filter(c, f, e, ra, rk));
        }
        return out;
    }
    if (n == "select" || n == "reject" || n == "selectattr" || n == "rejectattr") {
        const bool by_attr = n == "selectattr" || n == "rejectattr";
        const bool keep_true = n == "select" || n == "selectattr";
        size_t k = 0;
        std::string at;
        if (by_attr) {
            if (a.empty()) fail(n + " needs an attribute");
            at = str_of(a[0]);
            k = 1;
        }
        std::string test = k < a.size() ? str_of(a[k]) : "";
        Args targs(a.begin() + (ptrdiff_t) std::min(a.size(), k + 1), a.end());
        Value out = Value::list();
        for (const Value& e : iterate(v)) {
            const Value x = by_attr ? attr_path(e, at) : e;
            Args ta = targs;
            const bool r = test.empty() ? truthy(x) : run_test(c, test, x, ta);
            if (r == keep_true) out.l->push_back(e);
        }
        return out;
    }
    if (n == "batch") {
        const Value* size = arg(a, kw, 0, "linecount");
        const int64_t sz = size ? std::max<int64_t>(1, size->inum()) : 1;
        Value out = Value::list();
        Value cur = Value::list();
        for (const Value& e : iterate(v)) {
            cur.l->push_back(e);
            if ((int64_t) cur.l->size() == sz) {
                out.l->push_back(cur);
                cur = Value::list();
            }
        }
        if (!cur.l->empty()) out.l->push_back(cur);
        return out;
    }
    if (n == "center") {
        const Value* w = arg(a, kw, 0, "width");
        const std::string s = str_of(v);
        const int64_t width = w ? w->inum() : 80, len = (int64_t) to_cps(s).size();
        if (width <= len) return Value::str(s);
        const int64_t left = (width - len) / 2;
        return Value::str(std::string((size_t) left, ' ') + s + std::string((size_t) (width - len - left), ' '));
    }
    fail("no filter named '" + n + "'");
}

// ---------------------------------------------------------------- methods

Value method(const Value& self, const std::string& n) {
    const Value me = self;
    const auto make = [&](std::function<Value(Args&, Kwargs&)> body) {
        return Value::fn([body](Ctx&, Args& a, Kwargs& kw) { return body(a, kw); });
    };
    if (self.k == Value::K::Str) {
        const std::string s = self.s;
        if (n == "startswith" || n == "endswith") {
            const bool start = n == "startswith";
            return make([s, start](Args& a, Kwargs&) {
                if (a.empty()) fail("startswith/endswith need an argument");
                std::vector<std::string> opts;
                if (a[0].k == Value::K::List)
                    for (const Value& x : *a[0].l) opts.push_back(str_of(x));
                else opts.push_back(str_of(a[0]));
                for (const std::string& o : opts)
                    if (o.size() <= s.size() && (start ? s.compare(0, o.size(), o) == 0 : s.compare(s.size() - o.size(), o.size(), o) == 0))
                        return Value::boolean(true);
                return Value::boolean(false);
            });
        }
        if (n == "strip" || n == "lstrip" || n == "rstrip") {
            const bool l = n != "rstrip", r = n != "lstrip";
            return make([s, l, r](Args& a, Kwargs&) {
                if (!a.empty() && a[0].k == Value::K::Str) return Value::str(strip(s, l, r, &a[0].s));
                return Value::str(strip(s, l, r));
            });
        }
        if (n == "split" || n == "rsplit") {
            const bool rev = n == "rsplit";
            return make([s, rev](Args& a, Kwargs& kw) {
                const Value* sep = arg(a, kw, 0, "sep");
                const Value* maxs = arg(a, kw, 1, "maxsplit");
                int64_t left = maxs && maxs->numeric() ? maxs->inum() : -1;
                std::vector<Value> parts;
                if (!sep || sep->k == Value::K::None) {   // runs of whitespace, no empty parts
                    const auto cps = to_cps(s);
                    size_t i = 0;
                    std::vector<std::string> words;
                    while (i < cps.size()) {
                        while (i < cps.size() && is_space_cp(cps[i])) ++i;
                        if (i >= cps.size()) break;
                        size_t j = i;
                        if (left == 0) j = cps.size();
                        else
                            while (j < cps.size() && !is_space_cp(cps[j])) ++j;
                        std::string w = from_cps(cps, i, j);
                        if (left == 0) w = strip(w, false, true);
                        words.push_back(w);
                        if (left > 0) --left;
                        i = j;
                    }
                    for (auto& w : words) parts.push_back(Value::str(w));
                    return Value::list(std::move(parts));
                }
                const std::string d = str_of(*sep);
                if (d.empty()) fail("empty separator");
                if (!rev) {
                    size_t i = 0;
                    while (left != 0) {
                        const size_t j = s.find(d, i);
                        if (j == std::string::npos) break;
                        parts.push_back(Value::str(s.substr(i, j - i)));
                        i = j + d.size();
                        if (left > 0) --left;
                    }
                    parts.push_back(Value::str(s.substr(i)));
                } else {
                    size_t end = s.size();
                    std::vector<Value> back;
                    while (left != 0) {
                        if (end < d.size()) break;
                        const size_t j = s.rfind(d, end - d.size());
                        if (j == std::string::npos) break;
                        back.push_back(Value::str(s.substr(j + d.size(), end - j - d.size())));
                        end = j;
                        if (left > 0) --left;
                    }
                    parts.push_back(Value::str(s.substr(0, end)));
                    for (auto it = back.rbegin(); it != back.rend(); ++it) parts.push_back(*it);
                }
                return Value::list(std::move(parts));
            });
        }
        if (n == "upper") return make([s](Args&, Kwargs&) { return Value::str(ascii_upper(s)); });
        if (n == "lower") return make([s](Args&, Kwargs&) { return Value::str(ascii_lower(s)); });
        if (n == "title" || n == "capitalize")
            return Value::fn([s, n](Ctx& c, Args&, Kwargs&) {
                Args a;
                Kwargs kw;
                return run_filter(c, n, Value::str(s), a, kw);
            });
        if (n == "replace")
            return Value::fn([s](Ctx& c, Args& a, Kwargs& kw) { return run_filter(c, "replace", Value::str(s), a, kw); });
        if (n == "find" || n == "rfind" || n == "count" || n == "index") {
            return make([s, n](Args& a, Kwargs&) {
                if (a.empty()) fail(n + " needs an argument");
                const std::string x = str_of(a[0]);
                if (n == "count") {
                    if (x.empty()) return Value::integer((int64_t) to_cps(s).size() + 1);
                    int64_t k = 0;
                    for (size_t i = s.find(x); i != std::string::npos; i = s.find(x, i + x.size())) ++k;
                    return Value::integer(k);
                }
                const size_t at = n == "rfind" ? s.rfind(x) : s.find(x);
                if (at == std::string::npos) {
                    if (n == "index") fail("substring not found");
                    return Value::integer(-1);
                }
                return Value::integer((int64_t) to_cps(s.substr(0, at)).size());
            });
        }
        if (n == "join")
            return make([s](Args& a, Kwargs&) {
                if (a.empty()) fail("join needs an iterable");
                std::string out;
                bool first = true;
                for (const Value& e : iterate(a[0])) {
                    if (!first) out += s;
                    first = false;
                    out += str_of(e);
                }
                return Value::str(out);
            });
        if (n == "format")
            return make([s](Args& a, Kwargs& kw) {   // {} {0} {name}; no format specs beyond them
                std::string out;
                size_t auto_i = 0;
                for (size_t i = 0; i < s.size(); ++i) {
                    if (s[i] == '{' && i + 1 < s.size() && s[i + 1] == '{') {
                        out += '{';
                        ++i;
                        continue;
                    }
                    if (s[i] == '}' && i + 1 < s.size() && s[i + 1] == '}') {
                        out += '}';
                        ++i;
                        continue;
                    }
                    if (s[i] != '{') {
                        out += s[i];
                        continue;
                    }
                    const size_t j = s.find('}', i);
                    if (j == std::string::npos) fail("format: a single '{'");
                    std::string field = s.substr(i + 1, j - i - 1);
                    const size_t colon = field.find(':');
                    if (colon != std::string::npos) field = field.substr(0, colon);
                    const Value* v = nullptr;
                    if (field.empty()) v = auto_i < a.size() ? &a[auto_i++] : nullptr;
                    else if (std::all_of(field.begin(), field.end(), ::isdigit)) {
                        const size_t k = (size_t) std::stoll(field);
                        v = k < a.size() ? &a[k] : nullptr;
                    } else v = kwarg(kw, field.c_str());
                    if (!v) fail("format: no value for {" + field + "}");
                    out += str_of(*v);
                    i = j;
                }
                return Value::str(out);
            });
        if (n == "isdigit" || n == "isalpha" || n == "isspace" || n == "isalnum")
            return make([s, n](Args&, Kwargs&) {
                if (s.empty()) return Value::boolean(false);
                for (const uint32_t c : to_cps(s)) {
                    const bool ok = n == "isdigit" ? (c >= '0' && c <= '9') : n == "isalpha" ? (c < 0x80 ? std::isalpha((int) c) != 0 : true)
                                  : n == "isspace" ? is_space_cp(c) : (c < 0x80 ? std::isalnum((int) c) != 0 : true);
                    if (!ok) return Value::boolean(false);
                }
                return Value::boolean(true);
            });
    }
    if (self.k == Value::K::Dict) {
        const auto m = self.m;
        if (n == "get")
            return make([m](Args& a, Kwargs&) {
                if (a.empty()) fail("get needs a key");
                const Value* v = a[0].k == Value::K::Str ? m->get(a[0].s) : nullptr;
                return v ? *v : (a.size() > 1 ? a[1] : Value::none());
            });
        if (n == "items")
            return make([m](Args&, Kwargs&) {
                Value out = Value::list();
                for (const auto& [key, x] : m->kv) out.l->push_back(Value::list({Value::str(key), x}));
                return out;
            });
        if (n == "keys")
            return make([m](Args&, Kwargs&) {
                Value out = Value::list();
                for (const auto& p : m->kv) out.l->push_back(Value::str(p.first));
                return out;
            });
        if (n == "values")
            return make([m](Args&, Kwargs&) {
                Value out = Value::list();
                for (const auto& p : m->kv) out.l->push_back(p.second);
                return out;
            });
    }
    if (self.k == Value::K::List) {
        const auto l = self.l;
        if (n == "index")
            return make([l](Args& a, Kwargs&) {
                if (a.empty()) fail("index needs a value");
                for (size_t i = 0; i < l->size(); ++i)
                    if (equal((*l)[i], a[0])) return Value::integer((int64_t) i);
                fail("value not in list");
            });
        if (n == "count")
            return make([l](Args& a, Kwargs&) {
                int64_t k = 0;
                for (const Value& x : *l) k += !a.empty() && equal(x, a[0]);
                return Value::integer(k);
            });
    }
    return Value::undef(n);
}

// an attribute: a method of the type first (jinja2 tries getattr before the item), then the member
Value attr_of(const Value& v, const std::string& n) {
    if (v.k == Value::K::Dict) {
        if (v.m->get("__namespace__") == nullptr) {
            Value meth = method(v, n);
            if (!meth.undefined()) return meth;
        }
        const Value* x = v.m->get(n);
        return x ? *x : Value::undef(n);
    }
    if (v.k == Value::K::Str || v.k == Value::K::List) return method(v, n);
    return Value::undef(n);
}

Value item_of(const Value& v, const Value& key) {
    if (v.k == Value::K::Dict) {
        const Value* x = key.k == Value::K::Str ? v.m->get(key.s) : nullptr;
        if (!x && key.k == Value::K::Int) x = v.m->get(std::to_string(key.i));
        if (x) return *x;
        if (key.k == Value::K::Str) return attr_of(v, key.s);
        return Value::undef();
    }
    if (v.k == Value::K::List && key.numeric()) {
        int64_t i = key.inum();
        if (i < 0) i += (int64_t) v.l->size();
        return i >= 0 && i < (int64_t) v.l->size() ? (*v.l)[(size_t) i] : Value::undef();
    }
    if (v.k == Value::K::Str && key.numeric()) {
        const auto cps = to_cps(v.s);
        int64_t i = key.inum();
        if (i < 0) i += (int64_t) cps.size();
        return i >= 0 && i < (int64_t) cps.size() ? Value::str(from_cps(cps, (size_t) i, (size_t) i + 1)) : Value::undef();
    }
    if ((v.k == Value::K::Str || v.k == Value::K::List) && key.k == Value::K::Str) return method(v, key.s);
    return Value::undef();
}

// Python slice indices
void slice_bounds(int64_t len, const Value* a, const Value* b, const Value* c, int64_t& start, int64_t& stop, int64_t& step) {
    step = c && !c->undefined() && c->k != Value::K::None ? c->inum() : 1;
    if (step == 0) fail("slice step cannot be zero");
    const auto norm = [&](const Value* x, int64_t def, bool is_start) {
        if (!x || x->undefined() || x->k == Value::K::None) return def;
        int64_t v = x->inum();
        if (v < 0) v += len;
        if (step > 0) return std::clamp<int64_t>(v, 0, len);
        (void) is_start;
        return std::clamp<int64_t>(v, -1, len - 1);
    };
    start = norm(a, step > 0 ? 0 : len - 1, true);
    stop = norm(b, step > 0 ? len : -1, false);
}

Value binary(Ctx& c, const Expr& x) {
    const std::string& o = x.name;
    if (o == "and") {
        Value a = eval(c, *x.kids[0]);
        return truthy(a) ? eval(c, *x.kids[1]) : a;
    }
    if (o == "or") {
        Value a = eval(c, *x.kids[0]);
        return truthy(a) ? a : eval(c, *x.kids[1]);
    }
    const Value a = eval(c, *x.kids[0]), b = eval(c, *x.kids[1]);
    if (o == "==") return Value::boolean(equal(a, b));
    if (o == "!=") return Value::boolean(!equal(a, b));
    if (o == "<") return Value::boolean(compare(a, b) < 0);
    if (o == ">") return Value::boolean(compare(a, b) > 0);
    if (o == "<=") return Value::boolean(compare(a, b) <= 0);
    if (o == ">=") return Value::boolean(compare(a, b) >= 0);
    if (o == "in" || o == "notin") {
        Args t{b};
        const bool r = run_test(c, "in", a, t);
        return Value::boolean(o == "in" ? r : !r);
    }
    if (o == "~") return Value::str(str_of(a) + str_of(b));
    if (o == "+") {
        if (a.k == Value::K::Str && b.k == Value::K::Str) return Value::str(a.s + b.s);
        if (a.k == Value::K::List && b.k == Value::K::List) {
            std::vector<Value> v = *a.l;
            v.insert(v.end(), b.l->begin(), b.l->end());
            return Value::list(std::move(v));
        }
    }
    if (o == "*" && ((a.k == Value::K::Str && b.k == Value::K::Int) || (a.k == Value::K::Int && b.k == Value::K::Str))) {
        const std::string& s = a.k == Value::K::Str ? a.s : b.s;
        const int64_t n = a.k == Value::K::Int ? a.i : b.i;
        std::string out;
        for (int64_t k = 0; k < n; ++k) out += s;
        return Value::str(out);
    }
    if (o == "%" && a.k == Value::K::Str) {   // "%s" formatting with one value or a list
        std::vector<Value> vals = b.k == Value::K::List ? *b.l : std::vector<Value>{b};
        std::string out;
        size_t vi = 0;
        for (size_t i = 0; i < a.s.size(); ++i) {
            if (a.s[i] != '%' || i + 1 >= a.s.size()) {
                out += a.s[i];
                continue;
            }
            const char f = a.s[++i];
            if (f == '%') out += '%';
            else if (vi < vals.size()) out += f == 'r' ? repr(vals[vi++]) : str_of(vals[vi++]);
        }
        return Value::str(out);
    }
    if (!a.numeric() || !b.numeric()) fail("unsupported operand types for " + o + ": " + type_name(a) + " and " + type_name(b));
    const bool ints = a.k != Value::K::Float && b.k != Value::K::Float;
    if (o == "+") return ints ? Value::integer(a.inum() + b.inum()) : Value::number(a.num() + b.num());
    if (o == "-") return ints ? Value::integer(a.inum() - b.inum()) : Value::number(a.num() - b.num());
    if (o == "*") return ints ? Value::integer(a.inum() * b.inum()) : Value::number(a.num() * b.num());
    if (o == "/") {
        if (b.num() == 0) fail("division by zero");
        return Value::number(a.num() / b.num());
    }
    if (o == "//") {
        if (b.num() == 0) fail("division by zero");
        if (ints) {
            const int64_t q = a.inum() / b.inum(), r = a.inum() % b.inum();
            return Value::integer((r != 0 && ((r < 0) != (b.inum() < 0))) ? q - 1 : q);
        }
        return Value::number(std::floor(a.num() / b.num()));
    }
    if (o == "%") {
        if (b.num() == 0) fail("modulo by zero");
        if (ints) {
            const int64_t r = a.inum() % b.inum();
            return Value::integer((r != 0 && ((r < 0) != (b.inum() < 0))) ? r + b.inum() : r);
        }
        const double r = std::fmod(a.num(), b.num());
        return Value::number((r != 0 && ((r < 0) != (b.num() < 0))) ? r + b.num() : r);
    }
    if (o == "**") {
        if (ints && b.inum() >= 0) {
            int64_t r = 1;
            for (int64_t k = 0; k < b.inum(); ++k) r *= a.inum();
            return Value::integer(r);
        }
        return Value::number(std::pow(a.num(), b.num()));
    }
    fail("unknown operator " + o);
}

Value eval(Ctx& c, const Expr& x) {
    switch (x.e) {
    case Expr::E::Lit: return x.lit;
    case Expr::E::Name: {
        const Value* v = c.find(x.name);
        return v ? *v : Value::undef(x.name);
    }
    case Expr::E::List: {
        Value v = Value::list();
        for (const auto& k : x.kids) v.l->push_back(eval(c, *k));
        return v;
    }
    case Expr::E::Dict: {
        Value v = Value::dict();
        for (size_t k = 0; k + 1 < x.kids.size(); k += 2) v.m->put(str_of(eval(c, *x.kids[k])), eval(c, *x.kids[k + 1]));
        return v;
    }
    case Expr::E::Attr: {
        const Value o = eval(c, *x.kids[0]);
        if (o.k == Value::K::List && !x.name.empty() && std::all_of(x.name.begin(), x.name.end(), ::isdigit))
            return item_of(o, Value::integer(std::stoll(x.name)));   // foo.0
        return attr_of(o, x.name);
    }
    case Expr::E::Item: return item_of(eval(c, *x.kids[0]), eval(c, *x.kids[1]));
    case Expr::E::Slice: {
        const Value v = eval(c, *x.kids[0]);
        Value b[3];
        for (int k = 0; k < 3; ++k)
            if (x.has[k]) b[k] = eval(c, *x.kids[(size_t) k + 1]);
        const bool is_str = v.k == Value::K::Str;
        if (!is_str && v.k != Value::K::List) {
            if (v.undefined()) return v;
            fail("cannot slice a " + type_name(v));
        }
        const auto cps = is_str ? to_cps(v.s) : std::vector<uint32_t>{};
        const int64_t len = is_str ? (int64_t) cps.size() : (int64_t) v.l->size();
        int64_t start, stop, step;
        slice_bounds(len, x.has[0] ? &b[0] : nullptr, x.has[1] ? &b[1] : nullptr, x.has[2] ? &b[2] : nullptr, start, stop, step);
        std::vector<Value> items;
        std::string s;
        for (int64_t i = start; step > 0 ? i < stop : i > stop; i += step) {
            if (is_str) put_cp(s, cps[(size_t) i]);
            else items.push_back((*v.l)[(size_t) i]);
        }
        return is_str ? Value::str(s) : Value::list(std::move(items));
    }
    case Expr::E::Call: {
        const Value f = eval(c, *x.kids[0]);
        Args a;
        Kwargs kw;
        for (size_t k = 1; k < x.kids.size(); ++k) a.push_back(eval(c, *x.kids[k]));
        for (const auto& [n, e] : x.kw) kw.emplace_back(n, eval(c, *e));
        if (f.undefined() && x.kids[0]->e == Expr::E::Name) fail("'" + x.kids[0]->name + "' is undefined");
        return call_value(c, f, a, kw);
    }
    case Expr::E::Filter: {
        const Value v = eval(c, *x.kids[0]);
        Args a;
        Kwargs kw;
        for (size_t k = 1; k < x.kids.size(); ++k) a.push_back(eval(c, *x.kids[k]));
        for (const auto& [n, e] : x.kw) kw.emplace_back(n, eval(c, *e));
        return run_filter(c, x.name, v, a, kw);
    }
    case Expr::E::Test: {
        const Value v = eval(c, *x.kids[0]);
        Args a;
        for (size_t k = 1; k < x.kids.size(); ++k) a.push_back(eval(c, *x.kids[k]));
        const bool r = run_test(c, x.name, v, a);
        return Value::boolean(x.negated ? !r : r);
    }
    case Expr::E::Unary: {
        const Value v = eval(c, *x.kids[0]);
        if (x.name == "not") return Value::boolean(!truthy(v));
        if (!v.numeric()) fail("bad operand for unary " + x.name + ": " + type_name(v));
        if (x.name == "-") return v.k == Value::K::Float ? Value::number(-v.d) : Value::integer(-v.inum());
        return v;
    }
    case Expr::E::Binary: return binary(c, x);
    case Expr::E::Cond: {
        if (truthy(eval(c, *x.kids[1]))) return eval(c, *x.kids[0]);
        return x.kids[2] ? eval(c, *x.kids[2]) : Value::undef();
    }
    }
    return Value::undef();
}

void assign(Ctx& c, const std::vector<std::string>& names, const Value& v) {
    if (names.size() == 1) {
        c.set(names[0], v);
        return;
    }
    const auto items = iterate(v);
    if (items.size() != names.size()) fail("cannot unpack " + std::to_string(items.size()) + " values into " + std::to_string(names.size()));
    for (size_t k = 0; k < names.size(); ++k) c.set(names[k], items[k]);
}

Flow exec_one(Ctx& c, const Stmt& s) {
    switch (s.s) {
    case Stmt::S::Text: *c.out += s.text; return Flow::Normal;
    case Stmt::S::Out: *c.out += str_of(eval(c, *s.expr)); return Flow::Normal;
    case Stmt::S::If:
        for (const auto& [cond, body] : s.branches)
            if (truthy(eval(c, *cond))) return exec(c, body);
        return exec(c, s.else_body);
    case Stmt::S::For: {
        const Value seq = eval(c, *s.expr);
        std::vector<Value> items = iterate(seq);
        if (s.cond) {   // the loop's own filter runs before loop.* counts
            std::vector<Value> kept;
            c.scopes.emplace_back();
            for (const Value& it : items) {
                assign(c, s.targets, it);
                if (truthy(eval(c, *s.cond))) kept.push_back(it);
            }
            c.scopes.pop_back();
            items.swap(kept);
        }
        if (items.empty()) return exec(c, s.else_body);
        const int64_t n = (int64_t) items.size();
        for (int64_t k = 0; k < n; ++k) {
            c.scopes.emplace_back();
            Value loop = Value::dict();
            loop.m->put("index0", Value::integer(k));
            loop.m->put("index", Value::integer(k + 1));
            loop.m->put("revindex0", Value::integer(n - 1 - k));
            loop.m->put("revindex", Value::integer(n - k));
            loop.m->put("first", Value::boolean(k == 0));
            loop.m->put("last", Value::boolean(k == n - 1));
            loop.m->put("length", Value::integer(n));
            loop.m->put("depth", Value::integer(1));
            loop.m->put("depth0", Value::integer(0));
            loop.m->put("previtem", k > 0 ? items[(size_t) k - 1] : Value::undef("previtem"));
            loop.m->put("nextitem", k + 1 < n ? items[(size_t) k + 1] : Value::undef("nextitem"));
            const int64_t kk = k;
            loop.m->put("cycle", Value::fn([kk](Ctx&, Args& a, Kwargs&) {
                if (a.empty()) fail("cycle needs values");
                return a[(size_t) (kk % (int64_t) a.size())];
            }));
            c.set("loop", loop);
            assign(c, s.targets, items[(size_t) k]);
            const Flow f = exec(c, s.body);
            c.scopes.pop_back();
            if (f == Flow::Break) break;
        }
        return Flow::Normal;
    }
    case Stmt::S::Set: {
        const Value v = eval(c, *s.expr);
        if (s.attr_target) {
            const Value* ns = c.find(s.targets[0]);
            if (!ns || ns->k != Value::K::Dict) fail("line " + std::to_string(s.line) + ": cannot set an attribute of " + s.targets[0]);
            ns->m->put(s.targets[1], v);
        } else {
            assign(c, s.targets, v);
        }
        return Flow::Normal;
    }
    case Stmt::S::SetBlock: {
        std::string buf;
        std::string* saved = c.out;
        c.out = &buf;
        exec(c, s.body);
        c.out = saved;
        c.set(s.targets[0], Value::str(buf));
        return Flow::Normal;
    }
    case Stmt::S::Macro: {
        const Stmt* m = &s;
        // a macro sees the template's top scope and its parameters
        c.set(s.text, Value::fn([m](Ctx& cc, Args& a, Kwargs& kw) {
            if (++cc.depth > 200) fail("macro recursion too deep");
            Ctx inner;
            inner.scopes.push_back(cc.scopes.front());
            inner.scopes.emplace_back();
            inner.depth = cc.depth;
            for (size_t k = 0; k < m->params.size(); ++k) {
                const auto& [pn, def] = m->params[k];
                const Value* given = k < a.size() ? &a[k] : kwarg(kw, pn.c_str());
                inner.set(pn, given ? *given : def ? eval(inner, *def) : Value::undef(pn));
            }
            Value varargs = Value::list();
            for (size_t k = m->params.size(); k < a.size(); ++k) varargs.l->push_back(a[k]);
            inner.set("varargs", varargs);
            std::string buf;
            inner.out = &buf;
            exec(inner, m->body);
            --cc.depth;
            return Value::str(buf);
        }));
        return Flow::Normal;
    }
    case Stmt::S::Break: return Flow::Break;
    case Stmt::S::Continue: return Flow::Continue;
    case Stmt::S::Block: return exec(c, s.body);
    }
    return Flow::Normal;
}

Flow exec(Ctx& c, const Body& b) {
    for (const auto& s : b) {
        const Flow f = exec_one(c, *s);
        if (f != Flow::Normal) return f;
    }
    return Flow::Normal;
}

void add_globals(std::vector<std::pair<std::string, Value>>& g) {
    g.emplace_back("range", Value::fn([](Ctx&, Args& a, Kwargs&) {
        int64_t start = 0, stop = 0, step = 1;
        if (a.size() == 1) stop = a[0].inum();
        else if (a.size() >= 2) {
            start = a[0].inum();
            stop = a[1].inum();
            if (a.size() >= 3) step = a[2].inum();
        }
        if (step == 0) fail("range step cannot be zero");
        Value out = Value::list();
        for (int64_t i = start; step > 0 ? i < stop : i > stop; i += step) {
            out.l->push_back(Value::integer(i));
            if (out.l->size() > 1000000) fail("range too long");
        }
        return out;
    }));
    g.emplace_back("namespace", Value::fn([](Ctx&, Args& a, Kwargs& kw) {
        Value ns = Value::dict();
        if (!a.empty() && a[0].k == Value::K::Dict)
            for (const auto& p : a[0].m->kv) ns.m->put(p.first, p.second);
        for (const auto& p : kw) ns.m->put(p.first, p.second);
        ns.m->put("__namespace__", Value::boolean(true));
        return ns;
    }));
    g.emplace_back("dict", Value::fn([](Ctx&, Args& a, Kwargs& kw) {
        Value d = Value::dict();
        if (!a.empty() && a[0].k == Value::K::Dict)
            for (const auto& p : a[0].m->kv) d.m->put(p.first, p.second);
        for (const auto& p : kw) d.m->put(p.first, p.second);
        return d;
    }));
    g.emplace_back("raise_exception", Value::fn([](Ctx&, Args& a, Kwargs&) -> Value {
        fail(a.empty() ? std::string("the template raised an exception") : str_of(a[0]));
    }));
    g.emplace_back("strftime_now", Value::fn([](Ctx&, Args& a, Kwargs&) {
        const std::time_t now = std::time(nullptr);
        std::tm tm{};
#ifdef _WIN32
        localtime_s(&tm, &now);
#else
        localtime_r(&now, &tm);
#endif
        char buf[256];
        const std::string fmt = a.empty() ? "%Y-%m-%d" : str_of(a[0]);
        const size_t n = std::strftime(buf, sizeof buf, fmt.c_str(), &tm);
        return Value::str(std::string(buf, n));
    }));
}

}  // namespace

struct Template::Impl {
    Body body;
};

Template::Template() = default;
Template::~Template() = default;
Template::Template(Template&&) noexcept = default;
Template& Template::operator=(Template&&) noexcept = default;

bool Template::parse(std::string_view source, std::string& err) {
    try {
        TreeParser p{segment(source), 0};
        auto impl = std::make_unique<Impl>();
        p.body(impl->body, {});
        impl_ = std::move(impl);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool Template::parsed() const { return impl_ != nullptr; }

bool Template::render(const Json& vars, std::string& out, std::string& err) const {
    if (!impl_) {
        err = "no template";
        return false;
    }
    try {
        Ctx c;
        c.scopes.emplace_back();
        add_globals(c.scopes.back());
        if (vars.is_object())   // the template's top-level sets share this scope (a macro sees them)
            for (const auto& [k, v] : vars.members()) c.set(k, from_json(v));
        std::string buf;
        c.out = &buf;
        exec(c, impl_->body);
        out = std::move(buf);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}  // namespace basalt::front::jinja
