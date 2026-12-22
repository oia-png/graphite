// include/basalt/front/dialect.hpp - what the native front knows of a model family's text (docs/design/native-front.md):
// the output parser that cuts the reply into reasoning, content and tool calls as it streams. Phase 1: the decoder
// family (serve/models/decoder.py): Qwen's <think> block and Hermes <tool_call>{json}</tool_call> calls, Llama 3's
// bare-JSON or <|python_tag|> call that is the whole reply.
#pragma once

#include "basalt/front/json.hpp"

#include <string>
#include <utility>
#include <vector>

namespace basalt::front {

struct ToolCall {
    std::string id;
    std::string name;
    Json arguments = Json::object();
};

/// A rendered prompt: its text and the byte spans of it that are data, in which a special token's text stays text.
struct Rendered {
    std::string text;
    std::vector<std::pair<size_t, size_t>> plain;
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

/// A reply's parser: pieces of text in, events out; finish() at the end of the output.
class OutputParser {
public:
    virtual ~OutputParser() = default;
    virtual std::vector<Event> feed(const std::string& delta) = 0;
    virtual std::vector<Event> finish() = 0;
    /// The reply is in its thinking now.
    virtual bool reasoning() const = 0;
    /// Text is held back (a split tag): not a clean point to close the thinking.
    virtual bool holding() const = 0;
};

/// serve/models/decoder.py DecoderParser: state reasoning, content or call.
class DecoderParser : public OutputParser {
public:
    DecoderParser(bool thinking, bool tools, bool stream_tools, bool llama);
    std::vector<Event> feed(const std::string& delta) override;
    std::vector<Event> finish() override;
    bool reasoning() const override { return state_ == S::Reasoning; }
    bool holding() const override { return !buf_.empty(); }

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

// ---- the Qwen family (serve/frontend.py OutputParser): reasoning up to </think> (a quoted mention of the tag is
// text), calls as <tool_call><function=NAME><parameter=P>value</parameter></function></tool_call> outside code, the
// values decoded by the tool's schema, the call streamed as JSON while it is written.

/// The tool's parameter schemas by name (a union's variants merged as the tool-call grammar merges them).
Json tool_properties(const Json* tool);
/// (text, null): whether a parameter's schema lets it be written as raw text, and whether null is one of its types.
std::pair<bool, bool> text_kinds(const Json* schema);
/// A parameter's raw text as its declared value.
Json decode_param(const std::string& value, const Json* schema);
/// <function=NAME>...</function> as a call; false when the body is not one.
bool parse_tool_call(const std::string& body, const Json* tool, ToolCall& out);
/// Where a call body ends (the </tool_call> after its own </function>); -1 when it is not there yet.
long call_end(const std::string& text, bool final);
/// A structural </parameter>: -1 none yet, -2 a candidate waiting for more output.
long param_end(const std::string& text, bool final, const std::string* name);

class QwenParser : public OutputParser {
public:
    /// tools: the template tools (flat {name, parameters}); trim_newlines and call_in_reasoning as the dialect sets them
    /// (Qwen3.5: both; Qwen4: neither).
    QwenParser(bool thinking, const Json& tools, bool stream_tools, bool trim_newlines = true, bool call_in_reasoning = true);
    std::vector<Event> feed(const std::string& delta) override { return feed_final(delta, false); }
    std::vector<Event> finish() override;
    bool reasoning() const override { return state_ == S::Reasoning; }
    bool holding() const override { return !buf_.empty(); }

private:
    std::vector<Event> feed_final(const std::string& delta, bool final);
    // the code tracker: what the answer text so far leaves open
    struct Track {
        std::string fence, line;
        int par_runs = 0;
        bool par_open = false, prev_blank = false, indented = false, fence_inherited = false, block_cont = false;
        long dquotes = 0;
    };
    void reset_track(bool keep_fence = false);
    const std::string& track(const std::string& text);
    bool in_indented_block() const;
    bool in_code(bool fences = true) const;
    void reset_scan();
    void set_buf(const std::string& v);
    std::vector<Event> scan(bool final);
    std::vector<Event> close_scan();
    Event reasoning(const std::string& text);
    int quoted_think_end(size_t i);   // -1 undecided, 0 no, 1 yes
    void args(std::vector<Event>& out, const std::string& s);

    enum class S { Reasoning, Content, Call } state_;
    std::string buf_, rtail_;
    bool lead_ = false, stream_tools_, trim_newlines_, call_in_reasoning_;
    std::vector<std::pair<std::string, Json>> schemas_;
    const Json* schema_of(const std::string& name) const;
    Track t_;
    // the streamed call
    size_t sp_ = 0;
    enum class SS { Name, Between, Str, Raw, Done } ss_ = SS::Name;
    bool has_call_ = false;
    ToolCall scall_;
    bool sfirst_ = true, sval_started_ = false;
    Json sdeclared_ = Json::object();
    std::string spname_;
    size_t svstart_ = 0;
    bool call_has_end_ = false, call_check_ = false, param_has_end_ = false, param_wait_tags_ = false;
    std::string call_tail_, call_open_tail_, param_tail_;
    bool has_scan_tail_ = false;
    std::string scan_tail_;
};

}  // namespace basalt::front
