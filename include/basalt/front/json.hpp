// include/basalt/front/json.hpp - the native front's JSON value (docs/design/native-front.md): objects keep their
// members in order, numbers keep whether they were integers, a strict parser with limits, and writers that match
// Python's json.dumps (the chat templates' tojson renders through it, so prompts stay byte-equal to jinja2's).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::front {

class Json {
public:
    enum class Type : uint8_t { Null, Bool, Int, Float, String, Array, Object };

    Json() = default;
    Json(std::nullptr_t) {}
    Json(bool v) : type_(Type::Bool), b_(v) {}
    Json(int v) : type_(Type::Int), i_(v) {}
    Json(int64_t v) : type_(Type::Int), i_(v) {}
    Json(uint64_t v) : type_(Type::Int), i_((int64_t) v) {}
    Json(double v) : type_(Type::Float), d_(v) {}
    Json(const char* s) : type_(Type::String), s_(s) {}
    Json(std::string s) : type_(Type::String), s_(std::move(s)) {}
    Json(std::string_view s) : type_(Type::String), s_(s) {}
    /// A whole number by its decimal digits. One past int64 keeps them (`str`) and is written as it was sent, as
    /// Python's int is; as_int is then the nearest end of int64.
    static Json integer(std::string_view digits);
    static Json array() {
        Json j;
        j.type_ = Type::Array;
        return j;
    }
    static Json object() {
        Json j;
        j.type_ = Type::Object;
        return j;
    }

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_int() const { return type_ == Type::Int; }
    bool is_number() const { return type_ == Type::Int || type_ == Type::Float; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool as_bool() const { return b_; }
    int64_t as_int() const { return type_ == Type::Float ? (int64_t) d_ : i_; }
    double as_number() const { return type_ == Type::Int && s_.empty() ? (double) i_ : d_; }
    const std::string& str() const { return s_; }
    std::string& str() { return s_; }

    // arrays
    size_t size() const { return type_ == Type::Object ? members_.size() : items_.size(); }
    bool empty() const { return size() == 0; }
    const Json& at(size_t i) const { return items_[i]; }
    Json& at(size_t i) { return items_[i]; }
    void push_back(Json v) { items_.push_back(std::move(v)); }
    const std::vector<Json>& items() const { return items_; }
    std::vector<Json>& items() { return items_; }

    // objects: members in insertion order
    const Json* get(std::string_view key) const;
    Json* get(std::string_view key);
    bool contains(std::string_view key) const { return get(key) != nullptr; }
    /// The member `key`, added as null when missing (the object keeps its order).
    Json& operator[](std::string_view key);
    void set(std::string_view key, Json v) { (*this)[key] = std::move(v); }
    bool erase(std::string_view key);
    const std::vector<std::pair<std::string, Json>>& members() const { return members_; }
    std::vector<std::pair<std::string, Json>>& members() { return members_; }

    /// Convenience readers: the member as a string/integer/number/bool, or `def` when missing or of another type.
    std::string get_string(std::string_view key, const std::string& def = {}) const;
    int64_t get_int(std::string_view key, int64_t def = 0) const;
    double get_number(std::string_view key, double def = 0.0) const;
    bool get_bool(std::string_view key, bool def = false) const;

    /// Strict JSON (RFC 8259), and the NaN, Infinity and -Infinity Python's json reads and writes beside it, of at most
    /// `max_depth` levels and `max_values` values (a value takes many times the bytes of its text); false with `err`
    /// (and the byte offset) on bad input.
    static bool parse(std::string_view text, Json& out, std::string& err, int max_depth = 256, size_t max_values = (size_t) 4 << 20);

    /// Compact (no spaces), as JSON APIs answer; `ascii`: non-ASCII as \u escapes.
    std::string dump(bool ascii = false) const;
    /// As Python's json.dumps(v, ensure_ascii=ascii, indent=indent): ", " and ": " separators without an indent,
    /// floats in repr form (1.0, 1e-05, 1e+16).
    std::string dump_py(bool ascii = true, int indent = -1) const;

    bool operator==(const Json& o) const;
    bool operator!=(const Json& o) const { return !(*this == o); }

private:
    void write(std::string& out, bool ascii, bool spaced, int indent, int depth) const;
    Type type_ = Type::Null;
    bool b_ = false;
    int64_t i_ = 0;
    double d_ = 0.0;
    std::string s_;
    std::vector<Json> items_;
    std::vector<std::pair<std::string, Json>> members_;
};

/// A string as a JSON string literal (quotes included).
void json_quote(std::string& out, std::string_view s, bool ascii);
/// A double in Python repr form ("1.0", "0.1", "1e-05", "inf" as Infinity for JSON).
std::string py_float(double v);

}  // namespace basalt::front
