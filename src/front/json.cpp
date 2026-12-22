// src/front/json.cpp - the native front's JSON value (include/basalt/front/json.hpp).
#include "basalt/front/json.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <set>

namespace basalt::front {
namespace {

void put_utf8(std::string& s, uint32_t c) {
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

// the code point at s[i] and its length; invalid UTF-8 is U+FFFD of one byte
uint32_t decode_cp(std::string_view s, size_t i, size_t& len) {
    const unsigned char c = (unsigned char) s[i];
    len = 1;
    if (c < 0x80) return c;
    int n = 0;
    uint32_t cp = 0;
    if ((c & 0xE0) == 0xC0) n = 1, cp = c & 0x1F;
    else if ((c & 0xF0) == 0xE0) n = 2, cp = c & 0x0F;
    else if ((c & 0xF8) == 0xF0) n = 3, cp = c & 0x07;
    else return 0xFFFD;
    for (int k = 1; k <= n; ++k) {
        if (i + (size_t) k >= s.size()) return 0xFFFD;
        const unsigned char d = (unsigned char) s[i + (size_t) k];
        if ((d & 0xC0) != 0x80) return 0xFFFD;
        cp = (cp << 6) | (d & 0x3F);
    }
    const uint32_t lo = n == 1 ? 0x80 : n == 2 ? 0x800 : 0x10000;
    if (cp < lo || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return 0xFFFD;
    len = (size_t) n + 1;
    return cp;
}

const char kHex[] = "0123456789abcdef";

void put_u(std::string& out, uint32_t u) {
    out += "\\u";
    out += kHex[(u >> 12) & 15];
    out += kHex[(u >> 8) & 15];
    out += kHex[(u >> 4) & 15];
    out += kHex[u & 15];
}

// The members of an object being parsed, where a repeated name takes the first one's place with the last value. A few
// members are searched in turn; from kIndexed on an ordered index of them finds a name, so an object of N names does not
// cost N squared comparisons, whatever the names are.
class MemberWriter {
public:
    explicit MemberWriter(Json& object) : object_(object) {}
    void put(std::string name, Json v) {
        auto& m = object_.members();
        if (m.size() < kIndexed) {
            object_[name] = std::move(v);
            return;
        }
        if (!index_) {
            index_.emplace(ByName{&m});
            for (size_t k = 0; k < m.size(); ++k) index_->insert(k);
        }
        if (const auto it = index_->find(name); it != index_->end()) {
            m[*it].second = std::move(v);
            return;
        }
        m.emplace_back(std::move(name), std::move(v));
        index_->insert(m.size() - 1);
    }

private:
    static constexpr size_t kIndexed = 32;
    struct ByName {
        const std::vector<std::pair<std::string, Json>>* m;
        using is_transparent = void;
        bool operator()(size_t a, size_t b) const { return (*m)[a].first < (*m)[b].first; }
        bool operator()(size_t a, const std::string& b) const { return (*m)[a].first < b; }
        bool operator()(const std::string& a, size_t b) const { return a < (*m)[b].first; }
    };
    Json& object_;
    std::optional<std::set<size_t, ByName>> index_;
};

struct Parser {
    std::string_view s;
    size_t i = 0;
    int max_depth = 256;
    size_t values_left = 0;
    std::string err;

    bool fail(const char* what) {
        if (err.empty()) err = std::string(what) + " at byte " + std::to_string(i);
        return false;
    }
    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    bool hex4(uint32_t& v) {
        if (i + 4 > s.size()) return fail("a short \\u escape");
        v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t) (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t) (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t) (c - 'A' + 10);
            else return fail("a bad \\u escape");
        }
        return true;
    }
    bool string(std::string& out) {
        ++i;   // the quote
        while (true) {
            if (i >= s.size()) return fail("an unterminated string");
            const char c = s[i];
            if (c == '"') {
                ++i;
                return true;
            }
            if ((unsigned char) c < 0x20) return fail("a control character in a string");
            if (c != '\\') {
                out += c;
                ++i;
                continue;
            }
            if (++i >= s.size()) return fail("an unterminated escape");
            const char e = s[i++];
            switch (e) {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                uint32_t u = 0;
                if (!hex4(u)) return false;
                if (u >= 0xD800 && u <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                    const size_t back = i;
                    i += 2;
                    uint32_t lo = 0;
                    if (!hex4(lo)) return false;
                    if (lo >= 0xDC00 && lo <= 0xDFFF) u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                    else i = back;
                }
                put_utf8(out, (u >= 0xD800 && u <= 0xDFFF) ? 0xFFFD : u);
                break;
            }
            default: return fail("a bad escape");
            }
        }
    }
    bool number(Json& out) {
        const size_t start = i;
        bool frac = false;
        if (s[i] == '-') ++i;
        if (i >= s.size()) return fail("a bad number");
        if (s[i] == '0') ++i;
        else if (s[i] >= '1' && s[i] <= '9')
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        else return fail("a bad number");
        if (i < s.size() && s[i] == '.') {
            frac = true;
            if (++i >= s.size() || s[i] < '0' || s[i] > '9') return fail("a bad fraction");
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            frac = true;
            if (++i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("a bad exponent");
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        const char* a = s.data() + start;
        const char* b = s.data() + i;
        if (!frac) {
            out = Json::integer({a, (size_t) (b - a)});
            return true;
        }
        double d = 0.0;
        const auto r = std::from_chars(a, b, d);
        if (r.ec == std::errc::result_out_of_range) d = std::strtod(std::string(a, b).c_str(), nullptr);   // tells 0 from infinity
        else if (r.ptr != b) return fail("a bad number");
        out = Json(d);
        return true;
    }
    bool value(Json& out, int depth) {
        if (depth > max_depth) return fail("nesting too deep");
        if (values_left-- == 0) return fail("too many values");
        ws();
        if (i >= s.size()) return fail("an unexpected end");
        const char c = s[i];
        if (c == '{') {
            ++i;
            out = Json::object();
            MemberWriter members(out);
            ws();
            if (i < s.size() && s[i] == '}') {
                ++i;
                return true;
            }
            while (true) {
                ws();
                if (i >= s.size() || s[i] != '"') return fail("a member name expected");
                std::string key;
                if (!string(key)) return false;
                ws();
                if (i >= s.size() || s[i] != ':') return fail("':' expected");
                ++i;
                Json v;
                if (!value(v, depth + 1)) return false;
                members.put(std::move(key), std::move(v));
                ws();
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == '}') {
                    ++i;
                    return true;
                }
                return fail("',' or '}' expected");
            }
        }
        if (c == '[') {
            ++i;
            out = Json::array();
            ws();
            if (i < s.size() && s[i] == ']') {
                ++i;
                return true;
            }
            while (true) {
                Json v;
                if (!value(v, depth + 1)) return false;
                out.push_back(std::move(v));
                ws();
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == ']') {
                    ++i;
                    return true;
                }
                return fail("',' or ']' expected");
            }
        }
        if (c == '"') {
            std::string str;
            if (!string(str)) return false;
            out = Json(std::move(str));
            return true;
        }
        // what Python's json reads and writes for a double that is no number: a model's call may hold one
        if (const size_t sign = c == '-'; s.substr(i + sign, 8) == "Infinity") {
            i += sign + 8;
            out = Json(sign ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity());
            return true;
        }
        if (s.substr(i, 3) == "NaN") {
            i += 3;
            out = Json(std::numeric_limits<double>::quiet_NaN());
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return number(out);
        if (s.substr(i, 4) == "true") {
            i += 4;
            out = Json(true);
            return true;
        }
        if (s.substr(i, 5) == "false") {
            i += 5;
            out = Json(false);
            return true;
        }
        if (s.substr(i, 4) == "null") {
            i += 4;
            out = Json();
            return true;
        }
        return fail("an unexpected character");
    }
};

}  // namespace

void json_quote(std::string& out, std::string_view s, bool ascii) {
    out += '"';
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char) s[i];
        if (c < 0x80) {
            switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) put_u(out, c);
                else out += (char) c;
            }
            ++i;
            continue;
        }
        size_t len = 1;
        const uint32_t cp = decode_cp(s, i, len);
        if (!ascii) {
            if (cp == 0xFFFD && len == 1) put_utf8(out, 0xFFFD);
            else out.append(s.data() + i, len);
        } else if (cp >= 0x10000) {
            const uint32_t v = cp - 0x10000;
            put_u(out, 0xD800 + (v >> 10));
            put_u(out, 0xDC00 + (v & 0x3FF));
        } else {
            put_u(out, cp);
        }
        i += len;
    }
    out += '"';
}

std::string py_float(double v) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v < 0 ? "-Infinity" : "Infinity";
    if (v == 0.0) return std::signbit(v) ? "-0.0" : "0.0";
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::scientific);
    std::string sci(buf, r.ptr);   // [-]d[.ddd]e(+|-)XX
    std::string out;
    if (sci[0] == '-') {
        out += '-';
        sci.erase(0, 1);
    }
    const size_t e = sci.find('e');
    std::string digits = sci.substr(0, e);
    digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
    const int exp10 = std::atoi(sci.c_str() + e + 1);
    if (exp10 >= -4 && exp10 < 16) {   // Python's repr: fixed notation inside these exponents
        if (exp10 >= 0) {
            std::string ip = digits.substr(0, std::min<size_t>(digits.size(), (size_t) exp10 + 1));
            while ((int) ip.size() < exp10 + 1) ip += '0';
            const std::string fp = (size_t) exp10 + 1 < digits.size() ? digits.substr((size_t) exp10 + 1) : std::string();
            out += ip + "." + (fp.empty() ? "0" : fp);
        } else {
            out += "0." + std::string((size_t) (-exp10 - 1), '0') + digits;
        }
    } else {
        out += digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        char eb[16];
        std::snprintf(eb, sizeof eb, "e%c%02d", exp10 < 0 ? '-' : '+', exp10 < 0 ? -exp10 : exp10);
        out += eb;
    }
    return out;
}

Json Json::integer(std::string_view digits) {
    Json j((int64_t) 0);
    if (std::from_chars(digits.data(), digits.data() + digits.size(), j.i_).ec == std::errc::result_out_of_range) {
        j.i_ = digits[0] == '-' ? std::numeric_limits<int64_t>::min() : std::numeric_limits<int64_t>::max();
        j.s_ = digits;
        j.d_ = std::strtod(j.s_.c_str(), nullptr);
    }
    return j;
}

const Json* Json::get(std::string_view key) const {
    if (type_ != Type::Object) return nullptr;
    for (const auto& m : members_)
        if (m.first == key) return &m.second;
    return nullptr;
}

Json* Json::get(std::string_view key) {
    if (type_ != Type::Object) return nullptr;
    for (auto& m : members_)
        if (m.first == key) return &m.second;
    return nullptr;
}

Json& Json::operator[](std::string_view key) {
    if (type_ != Type::Object) {
        *this = object();
    }
    if (Json* v = get(key)) return *v;
    members_.emplace_back(std::string(key), Json());
    return members_.back().second;
}

bool Json::erase(std::string_view key) {
    for (size_t i = 0; i < members_.size(); ++i)
        if (members_[i].first == key) {
            members_.erase(members_.begin() + (ptrdiff_t) i);
            return true;
        }
    return false;
}

std::string Json::get_string(std::string_view key, const std::string& def) const {
    const Json* v = get(key);
    return v && v->is_string() ? v->s_ : def;
}
int64_t Json::get_int(std::string_view key, int64_t def) const {
    const Json* v = get(key);
    return v && v->is_number() ? v->as_int() : def;
}
double Json::get_number(std::string_view key, double def) const {
    const Json* v = get(key);
    return v && v->is_number() ? v->as_number() : def;
}
bool Json::get_bool(std::string_view key, bool def) const {
    const Json* v = get(key);
    return v && v->is_bool() ? v->b_ : def;
}

bool Json::parse(std::string_view text, Json& out, std::string& err, int max_depth, size_t max_values) {
    Parser p{text, 0, max_depth, max_values, {}};
    Json v;
    if (!p.value(v, 0)) {
        err = p.err;
        return false;
    }
    p.ws();
    if (p.i != text.size()) {
        err = "extra text at byte " + std::to_string(p.i);
        return false;
    }
    out = std::move(v);
    return true;
}

void Json::write(std::string& out, bool ascii, bool spaced, int indent, int depth) const {
    const auto newline = [&](int d) {
        out += '\n';
        out.append((size_t) (indent * d), ' ');
    };
    switch (type_) {
    case Type::Null: out += "null"; break;
    case Type::Bool: out += b_ ? "true" : "false"; break;
    case Type::Int: out += s_.empty() ? std::to_string(i_) : s_; break;
    case Type::Float: out += py_float(d_); break;
    case Type::String: json_quote(out, s_, ascii); break;
    case Type::Array:
        out += '[';
        for (size_t k = 0; k < items_.size(); ++k) {
            if (k) out += (indent >= 0 || !spaced) ? "," : ", ";
            if (indent >= 0) newline(depth + 1);
            items_[k].write(out, ascii, spaced, indent, depth + 1);
        }
        if (indent >= 0 && !items_.empty()) newline(depth);
        out += ']';
        break;
    case Type::Object:
        out += '{';
        for (size_t k = 0; k < members_.size(); ++k) {
            if (k) out += (indent >= 0 || !spaced) ? "," : ", ";
            if (indent >= 0) newline(depth + 1);
            json_quote(out, members_[k].first, ascii);
            out += spaced ? ": " : ":";
            members_[k].second.write(out, ascii, spaced, indent, depth + 1);
        }
        if (indent >= 0 && !members_.empty()) newline(depth);
        out += '}';
        break;
    }
}

std::string Json::dump(bool ascii) const {
    std::string out;
    write(out, ascii, false, -1, 0);
    return out;
}

std::string Json::dump_py(bool ascii, int indent) const {
    std::string out;
    write(out, ascii, true, indent, 0);
    return out;
}

bool Json::operator==(const Json& o) const {
    if (is_number() && o.is_number()) {
        if (type_ == Type::Int && o.type_ == Type::Int) return i_ == o.i_ && s_ == o.s_;
        return as_number() == o.as_number();
    }
    if (type_ != o.type_) return false;
    switch (type_) {
    case Type::Null: return true;
    case Type::Bool: return b_ == o.b_;
    case Type::String: return s_ == o.s_;
    case Type::Array: return items_ == o.items_;
    case Type::Object:
        if (members_.size() != o.members_.size()) return false;
        for (const auto& m : members_) {
            const Json* v = o.get(m.first);
            if (!v || !(*v == m.second)) return false;
        }
        return true;
    default: return false;
    }
}

}  // namespace basalt::front
