// include/basalt/spec/text_state.hpp - what kind of text a position is in, from the tokens before it: inside a <think>
// block (reasoning), inside a ``` fence (code), or neither (prose). The GRU drafters of the three kinds are trained on
// their kind's positions (gru_train --kind) and the dense session drafts with the one of the anchor's kind, both through
// these functions, so training and drafting split the text the same way.
//
// A token's class comes from its string in the GGUF vocabulary (byte-level BPE keeps backticks as they are): a turn's
// start token resets the state (an unclosed fence in an earlier message does not leak), <think> and </think> open and
// close reasoning, an odd number of ``` runs in a token toggles code.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::spec {

// a token's class (bits)
constexpr uint8_t kTokReset = 1, kTokThinkOpen = 2, kTokThinkClose = 4, kTokFence = 8;
// the text's state (bits)
constexpr uint8_t kTextThink = 1, kTextCode = 2;

enum class TextKind : int { Prose = 0, Code = 1, Think = 2 };

inline uint8_t token_class(const std::string& s) {
    if (s == "<|im_start|>" || s == "<|start_header_id|>" || s == "<|begin_of_text|>" || s == "<start_of_turn>" || s == "[INST]")
        return kTokReset;
    if (s == "<think>") return kTokThinkOpen;
    if (s == "</think>") return kTokThinkClose;
    int fences = 0;
    for (size_t at = s.find("```"); at != std::string::npos; at = s.find("```", at + 3)) ++fences;
    return (fences & 1) ? kTokFence : 0;
}

inline std::vector<uint8_t> token_classes(const std::vector<std::string>& tokens) {
    std::vector<uint8_t> c(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) c[i] = token_class(tokens[i]);
    return c;
}

/// The state after a token of class `cls` in state `st`.
inline uint8_t text_step(uint8_t st, uint8_t cls) {
    if (cls & kTokReset) return 0;
    if (cls & kTokThinkOpen) st |= kTextThink;
    if (cls & kTokThinkClose) st = (uint8_t) (st & ~kTextThink);
    if (cls & kTokFence) st ^= kTextCode;
    return st;
}

/// Code wins inside reasoning: a fence there is code all the same.
inline TextKind text_kind(uint8_t st) {
    return (st & kTextCode) ? TextKind::Code : (st & kTextThink) ? TextKind::Think : TextKind::Prose;
}

inline const char* text_kind_name(TextKind k) { return k == TextKind::Code ? "code" : k == TextKind::Think ? "think" : "prose"; }

}  // namespace basalt::spec
