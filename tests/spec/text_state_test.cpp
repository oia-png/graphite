// tests/spec/text_state_test.cpp - the kind of text after each token (include/basalt/spec/text_state.hpp) on token
// strings as Qwen's and Llama's byte-level vocabularies spell them: a turn start resets, <think> opens reasoning, an odd
// number of ``` runs toggles code, code wins inside reasoning.
#include "basalt/spec/text_state.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using basalt::spec::TextKind;

int check(const char* name, const std::vector<std::string>& toks, const std::string& want) {
    uint8_t st = 0;
    std::string got;
    for (const std::string& t : toks) {
        st = basalt::spec::text_step(st, basalt::spec::token_class(t));
        const TextKind k = basalt::spec::text_kind(st);
        got += k == TextKind::Code ? 'c' : k == TextKind::Think ? 't' : 'p';
    }
    const bool ok = got == want;
    std::printf("%-28s %s %s\n", name, got.c_str(), ok ? "" : ("FAIL (want " + want + ")").c_str());
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    int fails = 0;
    // a reasoning answer: <think> ... </think> then prose
    fails += check("think block", {"<|im_start|>", "assistant", "\xC4\x8A", "<think>", "Okay", "</think>", "The"}, "pppttpp");
    // a fenced block (```python opens, ``` closes; a token with two runs toggles twice)
    fails += check("fence", {"Here", "```", "python", "\xC4\x8A", "x", "```", "\xC4\x8A", "Done"}, "pccccppp");
    fails += check("fence glued", {"a", "\xC4\xA0```", "py", "\xC4\x8A```", "b", "``````", "c"}, "pccpppp");
    // code inside reasoning is code; the reasoning goes on after the fence
    fails += check("code in think", {"<think>", "try", "```", "x", "```", "so", "</think>"}, "ttccttp");
    // a new turn resets an unclosed fence and reasoning
    fails += check("reset", {"<think>", "```", "x", "<|im_start|>", "user", "hi"}, "tccppp");
    fails += check("llama header", {"```", "x", "<|start_header_id|>", "assistant"}, "ccpp");
    // classes
    // four backticks hold one run of three: a fence (markdown allows them); six hold two: none
    fails += basalt::spec::token_class("\xC4\xA0````") == basalt::spec::kTokFence ? 0 : 1;
    fails += basalt::spec::token_class("``````") == 0 ? 0 : 1;
    std::printf("%s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
