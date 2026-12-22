// include/basalt/front/mistral5.hpp - Mistral 5's chat dialect in the native front (docs/design/native-front.md): a port of
// serve/models/mistral5.py. The family has no Jinja template: a prompt is a list of pieces, the format's own control tokens
// and data, and the rendered text comes with the data's byte spans, which the engine tokenizes as plain text (GENT
// plain=a:b), so a control token spelled in a message stays text. The model opens its thinking itself with [THINK], and
// writes a call as [TOOL_CALLS]NAME[ARGS]{json}.
#pragma once

#include "basalt/front/dialect.hpp"
#include "basalt/front/json.hpp"

#include <string>
#include <vector>

namespace basalt::front {

/// The control tokens the server itself reads or writes: a turn's end, the thinking's, and a picture's, which stands once
/// for a picture in the rendered prompt and once for each of its rows in the ids.
inline constexpr char kMistral5Eos[] = "</s>", kMistral5Think[] = "[THINK]", kMistral5ThinkEnd[] = "[/THINK]", kMistral5Image[] = "[IMG]";

/// The prompt as the release's instruct tokenizer writes it. messages: the template messages (serve/frontend.py
/// openai_to_messages); tools: null or a list; enable_thinking: null or a bool, false renders as low, the least the format
/// knows; reasoning_effort: low, high or max, empty for high, the release's default; preserve_thinking: false drops the
/// reasoning of the assistant turns before the last user turn; json_schema: what the settings state for a JSON response
/// format, null for none. False with `err` on a request the format has no place for.
bool mistral5_render(const Json& messages, const Json& tools, const Json& enable_thinking, const std::string& reasoning_effort,
                     bool preserve_thinking, const Json& json_schema, Rendered& out, std::string& err);

/// A request's reasoning level as the settings name it: low, high (also for medium, the release's default) and max.
std::string mistral5_effort(const std::string& level);

/// The schema the settings state for a checked response_format: the request's own, any object or array for a json_object,
/// null for text.
Json mistral5_schema(const Json& response_format);

/// The text that opens a call to the tool `name` (empty: to any tool), for a forced tool choice.
std::string mistral5_call_opening(const std::string& name);

/// The reply's parser: content until the model opens its thinking, a call's arguments up to the next call or the end.
/// Text that may still grow into a marker is held back.
class Mistral5Parser : public OutputParser {
public:
    explicit Mistral5Parser(bool stream_tools) : stream_tools_(stream_tools) {}
    std::vector<Event> feed(const std::string& delta) override;
    std::vector<Event> finish() override;
    bool reasoning() const override { return state_ == S::Reasoning; }
    /// A call under way is no point to write another's opening at, any more than half a marker is.
    bool holding() const override { return !buf_.empty() || state_ == S::Call; }

private:
    enum class S { Reasoning, Content, Call } state_ = S::Content;
    bool step(std::vector<Event>& out);
    void emit(std::vector<Event>& out, Event::Kind kind, std::string text);
    void emit_ready(std::vector<Event>& out, Event::Kind kind);
    void end_call(std::vector<Event>& out);
    size_t next_call();

    std::string buf_;
    bool stream_tools_;
    bool lead_ = true;   // nothing of the answer written yet: its leading newlines are format
    // the call under way
    ToolCall call_;
    bool named_ = false;
    std::string args_;
    bool in_string_ = false, escaped_ = false;   // where its arguments are, as JSON
};

}  // namespace basalt::front
