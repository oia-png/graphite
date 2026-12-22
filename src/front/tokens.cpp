// src/front/tokens.cpp - the native front's tokenizer (include/basalt/front/tokens.hpp).
#include "basalt/front/tokens.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/program/glm_forms.hpp"
#include "basalt/program/qwen_forms.hpp"

#include "pretok_cased.hpp"

namespace basalt::front {
namespace {

// Tekken's rule: the cased letter runs without contractions, the digits in groups of three from the run's end
void pretok_tekken(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {false, true});
}

// the length of the UTF-8 sequence a lead byte starts (0: not a lead byte)
int seq_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return c >= 0xC2 ? 2 : 0;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return c <= 0xF4 ? 4 : 0;
    return 0;
}

// whether s[i..i+n) is a valid sequence (continuation bytes, no overlong, no surrogates, <= U+10FFFF)
bool valid_seq(std::string_view s, size_t i, int n) {
    for (int k = 1; k < n; ++k)
        if (((unsigned char) s[i + (size_t) k] & 0xC0) != 0x80) return false;
    const unsigned char c0 = (unsigned char) s[i], c1 = n > 1 ? (unsigned char) s[i + 1] : 0;
    if (n == 3 && ((c0 == 0xE0 && c1 < 0xA0) || (c0 == 0xED && c1 >= 0xA0))) return false;
    if (n == 4 && ((c0 == 0xF0 && c1 < 0x90) || (c0 == 0xF4 && c1 >= 0x90))) return false;
    return true;
}

// whether the bytes from i to the end could still become a valid sequence of n bytes
bool valid_prefix(std::string_view s, size_t i, int n) {
    for (size_t k = i + 1; k < s.size(); ++k)
        if (((unsigned char) s[k] & 0xC0) != 0x80) return false;
    const unsigned char c0 = (unsigned char) s[i];
    if (s.size() > i + 1) {
        const unsigned char c1 = (unsigned char) s[i + 1];
        if (n == 3 && ((c0 == 0xE0 && c1 < 0xA0) || (c0 == 0xED && c1 >= 0xA0))) return false;
        if (n == 4 && ((c0 == 0xF0 && c1 < 0x90) || (c0 == 0xF4 && c1 >= 0x90))) return false;
    }
    return true;
}

const char kReplacement[] = "\xEF\xBF\xBD";

}  // namespace

std::string utf8_clean(std::string_view s, std::string* tail) {
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        const int n = seq_len((unsigned char) s[i]);
        if (n == 0) {
            out += kReplacement;
            ++i;
            continue;
        }
        if (i + (size_t) n > s.size()) {   // the end cuts it
            if (tail && valid_prefix(s, i, n)) {
                *tail = std::string(s.substr(i));
                return out;
            }
            size_t m = 1;   // the cut sequence's valid start as one U+FFFD
            while (i + m < s.size() && valid_prefix(s.substr(0, i + m + 1), i, n)) ++m;
            out += kReplacement;
            i += m;
            continue;
        }
        if (!valid_seq(s, i, n)) {   // one U+FFFD for the longest valid start of the sequence (Python's maximal subpart)
            size_t m = 1;
            while (m < (size_t) n && valid_prefix(s.substr(0, i + m + 1), i, n)) ++m;
            out += kReplacement;
            i += m;
            continue;
        }
        out.append(s.data() + i, (size_t) n);
        i += (size_t) n;
    }
    if (tail) tail->clear();
    return out;
}

bool Vocab::load_pack(const std::string& pack, std::string& err) {
    core::ModelFile m;
    if (!m.open(pack, err, true)) return false;   // a pack in parts: each section is read from its own part
    std::vector<uint8_t> vj, mj, tj, cj;
    if (!m.read("tokenizer/vocab.json", vj, err) || !m.read("tokenizer/merges.txt", mj, err) ||
        !m.read("tokenizer/token_type.json", tj, err) || !m.read("tokenizer/tokenizer.json", cj, err)) {
        err = pack + ": no tokenizer tables (" + err + ")";
        return false;
    }
    const std::string_view cfg((const char*) cj.data(), cj.size());
    // the pre-tokenizer the pack names; the families' splitters (llama-bpe is GLM-4's rule with ignore_merges)
    pre_ = "qwen2";
    for (const char* name : {"llama-bpe", "qwen2", "qwen35", "glm4", "qwen4", "mistral5", "tekken"})
        if (cfg.find("\"pre\": \"" + std::string(name) + "\"") != std::string_view::npos) pre_ = name;
    if (pre_ == "llama-bpe") {
        tok_.set_pretokenize(program::tokenizer::pretok_glm4);
        tok_.set_ignore_merges(true);
    } else if (pre_ == "glm4") {
        tok_.set_pretokenize(program::tokenizer::pretok_glm4);
    } else if (pre_ == "qwen4") {   // Qwen3.5's split with ignore_merges (src/models/qwen4exp/adapter.cpp)
        tok_.set_pretokenize(program::tokenizer::pretok_qwen35);
        tok_.set_ignore_merges(true);
    } else if (pre_ == "qwen35") {
        tok_.set_pretokenize(program::tokenizer::pretok_qwen35);
    } else if (pre_ == "mistral5" || pre_ == "tekken") {   // one rule under two names (src/models/mistral5/adapter.cpp)
        tok_.set_pretokenize(pretok_tekken);
        tok_.set_ignore_merges(true);
    } else {
        tok_.set_pretokenize(program::tokenizer::pretok_qwen2);
    }
    if (!tok_.load(std::string_view((const char*) vj.data(), vj.size()), std::string_view((const char*) mj.data(), mj.size()),
                   std::string_view((const char*) tj.data(), tj.size()), err))
        return false;
    controls_.clear();
    for (int32_t id = 0; valid(id); ++id) {
        std::vector<int32_t> ids;
        if (special(id) && !bytes(id).empty() && (!encode(bytes(id), false, ids, err) || ids != std::vector<int32_t>{id})) controls_.push_back(bytes(id));
    }
    err.clear();
    return true;
}

bool Vocab::encode(std::string_view text, bool parse_special, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    std::lock_guard<std::mutex> lk(encode_mu_);
    return tok_.encode(text, parse_special, {}, {}, out, err);
}

bool Vocab::encode_spans(std::string_view text, const std::vector<std::pair<size_t, size_t>>& plain, std::vector<int32_t>& out,
                         std::string& err) {
    out.clear();
    std::vector<program::Tokenizer::Span> spans;
    for (const auto& [a, b] : plain) spans.push_back({a, b});
    std::lock_guard<std::mutex> lk(encode_mu_);
    return tok_.encode(text, true, spans, {}, out, err);
}

std::string Vocab::decode(const std::vector<int32_t>& ids) const {
    std::string raw;
    for (const int32_t id : ids)
        if (valid(id)) raw += bytes(id);
    return utf8_clean(raw, nullptr);
}

std::string Detokenizer::push(int32_t id) {
    if (!v_.valid(id)) return {};
    const std::string all = held_ + v_.bytes(id);
    std::string tail;
    std::string out = utf8_clean(all, &tail);
    held_ = std::move(tail);
    return out;
}

std::string Detokenizer::flush() {
    std::string out = held_.empty() ? std::string() : utf8_clean(held_, nullptr);
    held_.clear();
    return out;
}

}  // namespace basalt::front
