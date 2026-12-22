// include/basalt/front/literals.hpp - text that spells a special token, in a prompt a chat template renders
// (serve/frontend.py mark_think_literals): a page, a file or a question that quotes <|im_end|> or <tool_call> must stay
// text, and only what the template writes itself may be markup. Before the render each such text in the messages and
// tools is swapped for a private-use character, after it back, and the byte spans where they stand go to the tokenizer
// as plain text.
#pragma once

#include "basalt/front/json.hpp"

#include <string>
#include <utility>
#include <vector>

namespace basalt::front {

class Literals {
public:
    /// The thinking, vision and tool tags, and `controls`: the texts of the tokenizer's control tokens.
    explicit Literals(const std::vector<std::string>& controls = {});

    /// Marks the literals in template messages and tools; false when there are none (both are then as they were).
    /// Kept as markup: in an assistant message the tool tags of a call a client replays and a whole <think> block its
    /// content opens with, and the <tool_response> pair around the whole of a user message, by which the templates
    /// tell a tool's result from a question.
    bool mark(Json& messages, Json& tools) const;
    /// Puts the literals back into the rendered `prompt`; their byte spans go to `plain`, ascending.
    void unmark(std::string& prompt, std::vector<std::pair<size_t, size_t>>& plain) const;

private:
    struct Tag {
        std::string text, mark;
        bool tool = false;   // one an assistant message keeps
    };
    // `text` with its literals marked (`own`: but the tool tags); counts them in `n`
    std::string marked(const std::string& text, bool own, size_t& n) const;
    void mark_deep(Json& v, bool own, size_t& n) const;
    bool keep_result_wrap(const Json& content, Json& out, size_t& n) const;
    std::vector<Tag> tags_;   // longest first, as the tokenizer matches them
    bool first_[256] = {};    // the bytes a literal starts with
};

}  // namespace basalt::front
