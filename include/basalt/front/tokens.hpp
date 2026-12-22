// include/basalt/front/tokens.hpp - the native front's tokenizer (docs/design/native-front.md): the engine's own BPE
// (include/basalt/program/tokenizer.hpp) loaded from a pack's tokenizer sections with the pre-tokenizer the pack's
// tokenizer.json names, for /tokenize, token counts and detokenizing; and an incremental UTF-8 detokenizer that holds
// a character split across tokens (as Python's incremental decoder with errors="replace").
#pragma once

#include "basalt/program/tokenizer.hpp"

#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::front {

/// One tokenizer for every connection thread: encoding goes one text at a time (the BPE keeps a memo and scratch
/// buffers between calls), the readers of loaded tables need no lock.
class Vocab {
public:
    /// Loads vocab.json, merges.txt, token_type.json and tokenizer.json from the pack (a .basalt or a companion pack).
    bool load_pack(const std::string& pack, std::string& err);
    bool loaded() const { return tok_.loaded(); }
    size_t size() const { return tok_.vocab_size(); }
    bool encode(std::string_view text, bool parse_special, std::vector<int32_t>& out, std::string& err);
    /// With byte spans of plain text, in which special-token literals stay text.
    bool encode_spans(std::string_view text, const std::vector<std::pair<size_t, size_t>>& plain, std::vector<int32_t>& out, std::string& err);
    /// The bytes of the tokens joined, invalid UTF-8 replaced by U+FFFD.
    std::string decode(const std::vector<int32_t>& ids) const;
    const std::string& bytes(int32_t id) const { return tok_.token_bytes(id); }
    bool special(int32_t id) const { return tok_.is_special(id); }
    /// The texts of the control tokens: those read as tokens only when the text may hold special tokens.
    const std::vector<std::string>& controls() const { return controls_; }
    bool valid(int32_t id) const { return id >= 0 && (size_t) id < tok_.vocab_size(); }
    /// The pre-tokenizer the pack names (tokenizer.json "pre").
    const std::string& pre() const { return pre_; }

private:
    std::mutex encode_mu_;   // tok_.encode writes the tokenizer's memo and scratch
    program::Tokenizer tok_;
    std::string pre_;
    std::vector<std::string> controls_;
};

/// Token bytes in, whole UTF-8 out: a multi-byte character split across tokens waits for its last byte.
class Detokenizer {
public:
    explicit Detokenizer(const Vocab& v) : v_(v) {}
    /// The text the token completes (maybe empty).
    std::string push(int32_t id);
    /// Bytes still held (a character not yet complete).
    bool pending() const { return !held_.empty(); }
    /// What is held, as U+FFFD (the end of a stream).
    std::string flush();

private:
    const Vocab& v_;
    std::string held_;
};

/// Valid UTF-8 from `bytes`: whole characters are kept, each invalid byte becomes U+FFFD; an incomplete character at
/// the end is left in `tail` when given (else replaced).
std::string utf8_clean(std::string_view bytes, std::string* tail);

}  // namespace basalt::front
