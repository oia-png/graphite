// src/models/decoder/draft_vocab.hpp - whether a draft model (--draft-model) speaks the target's vocabulary: every token
// both lists have must be the same. GgufFile::get keeps a sample of an array, which two families' vocabularies can share,
// so the lists are read whole.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace basalt::models::decoder {

/// Why `draft` cannot draft for `target` (empty: it can). One list may be longer (padding rows past the tokenizer's own):
/// an id past the shorter one is never fed to that model (dense/session_draft.cpp).
inline std::string draft_vocab_refusal(const GgufFile& draft, const GgufFile& target) {
    const char* key = "tokenizer.ggml.tokens";
    const std::vector<std::string> d = draft.string_array(key), t = target.string_array(key);
    const MetaValue *dn = draft.get(key), *tn = target.get(key);
    if (!dn || !tn || d.empty() || t.empty() || d.size() != dn->count || t.size() != tn->count)
        return "its vocabulary or the model's cannot be read whole";
    for (size_t i = 0; i < std::min(d.size(), t.size()); ++i)
        if (d[i] != t[i]) return "has another vocabulary than the model (they differ from token " + std::to_string(i) + " on)";
    return {};
}

}  // namespace basalt::models::decoder
