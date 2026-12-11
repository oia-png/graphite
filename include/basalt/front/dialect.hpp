// include/basalt/front/dialect.hpp - what the native front knows of a model family's text (docs/design/native-front.md):
// the output parser that cuts the reply into reasoning, content and tool calls as it streams. Phase 1: the decoder
// family (serve/models/decoder.py): Qwen's <think> block and Hermes <tool_call>{json}</tool_call> calls, Llama 3's
// bare-JSON or <|python_tag|> call that is the whole reply.
#pragma once

#include "basalt/front/json.hpp"

#include <string>
#include <vector>

namespace basalt::front {

struct ToolCall {
    std::string id;
    std::string name;
    Json arguments = Json::object();
};

struct Event {
    enum class Kind { Reasoning, Content, ToolStart, ToolArgs, ToolCall } kind = Kind::Content;
    std::string text;
    ToolCall call;
};

/// A call written as a JSON object {"name": .., <args_key>: {..}} (a name written ahead of the object: the object
/// counts); false when the text is not one.
bool call_of(const std::string& text, const char* args_key, ToolCall& out);

/// The longest suffix of `text` that is a proper prefix of one of `tags` (what a streaming parser holds back).
size_t hold_back(const std::string& text, const std::vector<std::string>& tags);

/// serve/models/decoder.py DecoderParser: state reasoning, content or call.
class DecoderParser {
public:
    DecoderParser(bool thinking, bool tools, bool stream_tools, bool llama);
    std::vector<Event> feed(const std::string& delta);
    std::vector<Event> finish();

private:
    bool step(std::vector<Event>& out, bool final);
    void emit(std::vector<Event>& out, size_t upto);
    void call(std::vector<Event>& out, ToolCall c);
    enum class S { Reasoning, Content, Call } state_;
    std::string buf_;
    bool tools_, stream_tools_, llama_, lead_ = true;
};

/// A fresh call id as the Python front makes them ("call_" and 24 hex digits).
std::string new_call_id();

}  // namespace basalt::front
