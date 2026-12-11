// include/basalt/front/qwen4.hpp - Qwen4's chat encoder in the native front (docs/design/native-front.md): a port of
// serve/models/qwen4_encoding.py (vendored from Qwen/Qwen4-35B-A3B, Apache-2.0). Qwen4 has no Jinja template: the prompt
// is a list of segments, protocol scaffolding (control tokens read) and data (never a control token). The rendered text
// comes with the data's byte spans, which the engine tokenizes as plain text (GENT plain=a:b).
#pragma once

#include "basalt/front/json.hpp"

#include <string>
#include <utility>
#include <vector>

namespace basalt::front {

struct Rendered {
    std::string text;
    std::vector<std::pair<size_t, size_t>> plain;   ///< byte spans of data
};

/// messages: the template messages (serve/frontend.py openai_to_messages); tools: null or a list; enable_thinking: null
/// or a bool; reasoning_effort: empty or one of xhigh, high, low, off; preserve_thinking: false drops the reasoning of
/// the assistant turns before the last user turn. False with `err` on a request the encoder refuses.
bool qwen4_render(const Json& messages, const Json& tools, bool add_generation_prompt, const Json& enable_thinking,
                  const std::string& reasoning_effort, bool preserve_thinking, Rendered& out, std::string& err);

}  // namespace basalt::front
