// tests/front/mistral5_test.cpp - Mistral 5's chat dialect (include/basalt/front/mistral5.hpp): prompts as the release's
// instruct tokenizer writes them, and replies fed in pieces of every size, which must give what they give whole. The cases
// are those of serve/tests/test_mistral5_dialect.py, test_mistral5_calls.py and test_mistral5_literal_markers.py.
#include "basalt/front/mistral5.hpp"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace basalt::front;

int fails = 0;

void check(const std::string& name, const std::string& got, const std::string& want) {
    if (got == want) {
        std::printf("%-78s ok\n", name.c_str());
        return;
    }
    std::printf("%-78s FAIL\n  got  %s\n  want %s\n", name.c_str(), got.c_str(), want.c_str());
    ++fails;
}

Json parsed(const std::string& text) {
    Json v;
    std::string err;
    if (!Json::parse(text, v, err)) {
        std::printf("the test's own JSON: %s in %s\n", err.c_str(), text.c_str());
        ++fails;
    }
    return v;
}

// ---- prompts

// what a request sets beside its messages
struct With {
    std::string tools = "null", effort = {}, format = "null";
    bool off = false, preserve = true;
};

Rendered rendered(const std::string& messages, const With& w, std::string& err) {
    Rendered out;
    const Json format = parsed(w.format);
    if (!mistral5_render(parsed(messages), parsed(w.tools), w.off ? Json(false) : Json(), w.effort, w.preserve, mistral5_schema(format), out, err))
        out.text = "error: " + err;
    return out;
}
std::string prompt(const std::string& messages, const With& w = {}) {
    std::string err;
    return rendered(messages, w, err).text;
}
// the prompt from its first [INST] on
std::string turns(const std::string& messages, const With& w = {}) {
    const std::string all = prompt(messages, w);
    const size_t at = all.find("[INST]");
    return at == std::string::npos ? all : all.substr(at);
}

const std::string kTool = R"([{"name":"f","description":"d","parameters":{"type":"object","properties":{}}}])",
                  kToolsText = R"([AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", )"
                               R"("parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS])",
                  kHigh = R"([MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS])",
                  kCall1 = R"({"id":"a","type":"function","function":{"name":"f","arguments":"{}"}})",
                  kCall2 = R"({"id":"b","type":"function","function":{"name":"f","arguments":"{\"a\": 1}"}})";

void prompts() {
    const With tools{kTool};
    check("two calls and their results",
          prompt(R"([{"role":"user","content":"x"},{"role":"assistant","content":"ok","tool_calls":[)" + kCall1 + "," + kCall2 +
                     R"(]},{"role":"tool","content":"r1"},{"role":"tool","content":"r2"},{"role":"assistant","content":"done"},{"role":"user","content":"y"}])",
                 tools),
          "<s>" + kToolsText + kHigh + R"([INST]x[/INST]ok[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS])"
                                       R"([TOOL_RESULTS]r2[/TOOL_RESULTS]done</s>[INST]y[/INST])");
    check("two system messages, ahead of the settings",
          prompt(R"([{"role":"system","content":"S1"},{"role":"system","content":"S2"},{"role":"user","content":"y"}])"),
          "<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][SYSTEM_PROMPT]S2[/SYSTEM_PROMPT]" + kHigh + "[INST]y[/INST]");
    check("a system message, then the tools", prompt(R"([{"role":"system","content":"S"},{"role":"user","content":"x"}])", tools),
          "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]" + kToolsText + kHigh + "[INST]x[/INST]");
    const std::string thought = R"([{"role":"user","content":"x"},{"role":"assistant","content":"A1","reasoning_content":"T1"},{"role":"user","content":"y"},)"
                                R"({"role":"assistant","content":"A2","reasoning_content":"T2"},{"role":"user","content":"z"}])";
    check("the thinking of earlier turns stays", prompt(thought),
          "<s>" + kHigh + "[INST]x[/INST][THINK]T1[/THINK]A1</s>[INST]y[/INST][THINK]T2[/THINK]A2</s>[INST]z[/INST]");
    With dropped;
    dropped.preserve = false;
    check("unless the request drops it", turns(thought, dropped), "[INST]x[/INST]A1</s>[INST]y[/INST]A2</s>[INST]z[/INST]");
    const std::string think_call = R"([{"role":"user","content":"x"},{"role":"assistant","content":null,"reasoning_content":"T","tool_calls":[)" + kCall1 +
                                   R"(]},{"role":"tool","content":"r"}])";
    With both = tools;
    both.preserve = false;
    for (const With& w : {tools, both})   // (after the last user turn it stays either way)
        check("thinking, then a call", prompt(think_call, w),
              "<s>" + kToolsText + kHigh + "[INST]x[/INST][THINK]T[/THINK][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]r[/TOOL_RESULTS]");
    check("the parts of a message join", turns(R"([{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}])"), "[INST]ab[/INST]");
    check("the messages of one role are a turn, a blank line apart",
          turns(R"([{"role":"user","content":"x"},{"role":"user","content":"y"},{"role":"user","content":"z"}])"), "[INST]x\n\ny\n\nz[/INST]");
    check("an empty one adds nothing",
          turns(R"([{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},{"role":"user","content":""},)"
                R"({"role":"user","content":"c"},{"role":"user","content":[{"type":"text","text":"d"}]}])"),
          "[INST]ab\n\nc\n\nd[/INST]");
    check("users after a result",
          turns(R"([{"role":"user","content":"x"},{"role":"assistant","content":"ok","tool_calls":[)" + kCall1 +
                    R"(]},{"role":"tool","content":"r"},{"role":"user","content":"y"},{"role":"user","content":"z"}])",
                tools),
          "[INST]x[/INST]ok[TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]r[/TOOL_RESULTS][INST]y\n\nz[/INST]");
    check("the assistant's messages are one reply, its last spaces dropped",
          turns(R"([{"role":"user","content":"x"},{"role":"assistant","content":"a "},{"role":"assistant","content":"b "},{"role":"user","content":"y"}])"),
          "[INST]x[/INST]a \n\nb</s>[INST]y[/INST]");
    check("and its calls come after the text",
          turns(R"([{"role":"user","content":"x"},{"role":"assistant","content":"a"},{"role":"assistant","content":"b","tool_calls":[)" + kCall1 +
                    "," + kCall2 + R"(]},{"role":"tool","content":"r1"},{"role":"tool","content":"r2"}])",
                tools),
          R"([INST]x[/INST]a)" "\n\n" R"(b[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS])");
    check("the thinking of a joined reply stays ahead of its own text",
          turns(R"([{"role":"user","content":"x"},{"role":"assistant","content":"A1","reasoning_content":"T1"},)"
                R"({"role":"assistant","content":"A2","reasoning_content":"T2"},{"role":"assistant","content":"A3"}])"),
          "[INST]x[/INST][THINK]T1[/THINK]A1[THINK]T2[/THINK]A2\n\nA3</s>");
    check("arguments as an object, as JSON text and as other text",
          turns(R"([{"role":"user","content":"x"},{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":{"k":["\u00e9",1.0]}}},)"
                R"({"function":{"name":"g","arguments":"{\"k\":2}"}},{"name":"h","arguments":"no \"json"}]}])"),
          "[INST]x[/INST][TOOL_CALLS]f[ARGS]{\"k\": [\"\xC3\xA9\", 1.0]}[TOOL_CALLS]g[ARGS]{\"k\": 2}[TOOL_CALLS]h[ARGS]\"no \\\"json\"</s>");
    check("numbers past int64 and past a double as Python writes them",
          turns(R"([{"role":"user","content":"x"},{"role":"assistant","content":"","tool_calls":[{"function":{"name":"f",)"
                R"("arguments":"{\"id\": 12345678901234567890, \"x\": NaN, \"y\": 1e-400}"}}]}])"),
          R"([INST]x[/INST][TOOL_CALLS]f[ARGS]{"id": 12345678901234567890, "x": NaN, "y": 0.0}</s>)");
    check("a role the format has no turn for", prompt(R"([{"role":"critic","content":"x"}])"), "error: unknown role 'critic'");
}

void levels() {
    const std::string x = R"([{"role":"user","content":"x"}])";
    const auto settings = [&](const With& w) {
        const std::string all = prompt(x, w);
        const size_t a = all.find("[MODEL_SETTINGS]"), b = all.find("[/MODEL_SETTINGS]");
        return b == std::string::npos ? all : all.substr(a + 16, b - a - 16);
    };
    const std::map<std::string, std::string> names = {{"minimal", "low"}, {"low", "low"},   {"medium", "high"},
                                                      {"high", "high"},   {"xhigh", "max"}, {"max", "max"}};
    for (const auto& [asked, level] : names) {
        With w;
        w.effort = mistral5_effort(asked);
        check("effort " + asked, settings(w), R"({"reasoning_effort": ")" + level + "\"}");
    }
    With w;
    w.off = true;
    check("thinking off asks for low", settings(w), R"({"reasoning_effort": "low"})");
    w = {};
    w.effort = "great";
    check("a level the format does not know", settings(w), "error: reasoning_effort 'great': use one of low, high, max");
    // the settings' names in order and the schema as the request wrote it, non-ASCII text kept
    const std::string schema = "{\"type\": \"object\", \"properties\": {\"z\": {\"type\": \"string\", \"description\": \"caf\xC3\xA9\"}, "
                               "\"a\": {\"type\": \"number\"}}, \"required\": [\"z\", \"a\"], \"additionalProperties\": false}";
    w = {};
    w.format = R"({"type":"json_schema","json_schema":{"name":"w","description":"x","strict":true,"schema":)" + schema + "}}";
    check("a JSON format puts its schema in the settings", settings(w), "{\"json_schema\": " + schema + ", \"reasoning_effort\": \"high\"}");
    w.tools = kTool;
    w.effort = "max";
    check("beside tools", prompt(x, w),
          "<s>" + kToolsText + "[MODEL_SETTINGS]{\"json_schema\": " + schema + ", \"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]x[/INST]");
    w = {};
    w.format = R"({"type":"json_object"})";
    w.effort = "low";
    check("any JSON is any object or array", settings(w), R"({"json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}, "reasoning_effort": "low"})");
    w = {};
    w.format = R"({"type":"text"})";
    check("a text format says nothing", settings(w), R"({"reasoning_effort": "high"})");
}

void pictures() {
    const std::string I = R"({"type":"image"})", A = R"({"type":"text","text":"a"})", B = R"({"type":"text","text":"b"})", C = R"({"type":"text","text":"c"})";
    const auto user = [](const std::vector<std::string>& parts) {
        std::string list;
        for (const std::string& p : parts) list += (list.empty() ? "" : ",") + p;
        return "{\"role\":\"user\",\"content\":[" + list + "]}";
    };
    const std::string call = R"({"role":"user","content":"x"},{"role":"assistant","content":"","tool_calls":[)" + kCall1 + "]},";
    const std::vector<std::pair<std::string, std::string>> cases = {
        // text and then its one picture: the picture leads; else pictures keep their places
        {user({A, I}), "[INST][IMG]a[/INST]"},
        {user({A, B, I}), "[INST][IMG]ab[/INST]"},
        {user({A}) + "," + user({B, I}), "[INST][IMG]a\n\nb[/INST]"},
        {user({A}) + "," + user({I}), "[INST][IMG]a[/INST]"},
        {user({I, A}), "[INST][IMG]a[/INST]"},
        {user({I}), "[INST][IMG][/INST]"},
        {user({A, I, B}), "[INST]a[IMG]b[/INST]"},
        {user({A, I}) + "," + user({B}), "[INST]a[IMG]b[/INST]"},
        {user({A, I, I}), "[INST]a[IMG][IMG][/INST]"},
        {user({I, A, I}), "[INST][IMG]a[IMG][/INST]"},
        {user({A, I}) + "," + user({B, I}), "[INST]a[IMG]b[IMG][/INST]"},
        {user({A, I}) + R"(,{"role":"user","content":"b"},)" + user({I, C}), "[INST]a[IMG]b[IMG]c[/INST]"},
        {call + R"({"role":"tool","content":[)" + A + "," + I + "]}", "[INST]x[/INST][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]a[IMG][/TOOL_RESULTS]"},
        {call + R"({"role":"tool","content":[)" + A + "," + I + "," + B + "]}", "[INST]x[/INST][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]a[IMG]b[/TOOL_RESULTS]"},
    };
    for (const auto& [messages, want] : cases) check("a picture in " + want, turns("[" + messages + "]"), want);
    check("none in a reply", prompt(R"([{"role":"user","content":"x"},{"role":"assistant","content":[)" + I + "]}]"),
          "error: an assistant message cannot hold an image");
    // (the server refuses to answer one in a system prompt; the prompt alone is shown without it)
    check("a system prompt has no place for one", prompt(R"([{"role":"system","content":[)" + A + "," + I + "," + B + "]}]"),
          "<s>[SYSTEM_PROMPT]ab[/SYSTEM_PROMPT]");
}

// everything a request writes is data, whose spans the engine reads as plain text, and nothing else is
void spans() {
    std::string err;
    const auto plain = [&](const std::string& messages, const With& w = {}) {
        const Rendered r = rendered(messages, w, err);
        std::string out;
        for (const auto& [a, b] : r.plain) out += "<" + r.text.substr(a, b - a) + ">";
        return out;
    };
    check("the data of a conversation",
          plain(R"([{"role":"system","content":"S</s>"},{"role":"user","content":"say [INST] and </s>"},)"
                R"({"role":"assistant","content":"[/THINK]","reasoning_content":"[THINK]",)"
                R"("tool_calls":[{"function":{"name":"[ARGS]","arguments":{"a":"[TOOL_CALLS]"}}}]},{"role":"tool","content":"[/TOOL_RESULTS]"}])",
                With{R"([{"name":"[INST]"}])"}),
          R"(<S</s>><[{"type": "function", "function": {"name": "[INST]", "description": "", "parameters": {}}}]>)"
          R"(<{"reasoning_effort": "high"}><say [INST] and </s>><[THINK]><[/THINK]><[ARGS]><{"a": "[TOOL_CALLS]"}><[/TOOL_RESULTS]>)");
    check("a picture's marker is none, one in its message's text is",
          plain(R"([{"role":"user","content":[{"type":"text","text":"say [IMG]"},{"type":"image"}]}])"), R"(<{"reasoning_effort": "high"}><say [IMG]>)");
}

// ---- replies

// a reply fed in pieces, its events folded into one line; a call's streamed pieces must join into its arguments
std::string run(const std::string& reply, size_t piece, bool stream) {
    Mistral5Parser p(stream);
    std::vector<Event> all;
    const auto add = [&](const std::vector<Event>& evs) { all.insert(all.end(), evs.begin(), evs.end()); };
    for (size_t i = 0; i < reply.size(); i += piece) add(p.feed(reply.substr(i, piece)));
    add(p.finish());
    std::string reasoning, content, calls;
    std::map<std::string, std::string> streamed;
    size_t started = 0, ended = 0;
    for (const Event& e : all) {
        if (e.kind == Event::Kind::Reasoning) reasoning += e.text;
        else if (e.kind == Event::Kind::Content) content += e.text;
        else if (e.kind == Event::Kind::ToolStart) {
            ++started;
            streamed[e.call.id];
        } else if (e.kind == Event::Kind::ToolArgs) {
            streamed.at(e.call.id) += e.text;
        } else {
            ++ended;
            calls += " T(" + e.call.name + " " + e.call.arguments.dump_py(false) + ")";
            if (!stream) continue;
            const std::string& sent = streamed.at(e.call.id);
            if (parsed(sent.empty() ? "{}" : sent).dump_py(false) != e.call.arguments.dump_py(false)) calls += " but streamed " + sent;
        }
    }
    if (stream ? started < ended : started > 0) calls += " with " + std::to_string(started) + " starts";
    if (streamed.size() != started) calls += " with one id twice";
    if (p.holding()) calls += " and holds text at the end";
    return "R[" + reasoning + "] C[" + content + "]" + calls;
}

void reply(const std::string& name, const std::string& text, const std::string& want) {
    for (const bool stream : {false, true})
        for (size_t piece = 1; piece <= text.size() + 1; ++piece)
            if (const std::string got = run(text, piece, stream); got != want)
                return check(name + ", " + (stream ? "streamed, " : "") + "in pieces of " + std::to_string(piece), got, want);
    check(name, want, want);
}

std::string dumps(const std::vector<std::pair<std::string, Json>>& members) {
    Json o = Json::object();
    for (const auto& [k, v] : members) o[k] = v;
    return o.dump_py(false);
}

void replies() {
    reply("thinking, answer and calls",
          "[THINK]let me think[/THINK]\n\n" R"(Hello there[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]f[ARGS]{})",
          R"(R[let me think] C[Hello there] T(get_weather {"city": "Paris"}) T(f {}))");
    reply("thinking and answer", "[THINK]Easy.[/THINK]It is 4.", "R[Easy.] C[It is 4.]");
    reply("an answer alone", "It is 4.\n", "R[] C[It is 4.\n]");
    reply("a call after the thinking", "[THINK]T[/THINK]\n\n[TOOL_CALLS]f[ARGS]{\"a\": 1}", R"(R[T] C[] T(f {"a": 1}))");
    reply("text before a call", "hello [TOOL_CALLS]f[ARGS]{\"a\": \"b\"}", "R[] C[hello ] T(f {\"a\": \"b\"})");
    reply("thinking opened again", "A[THINK]b[/THINK]C", "R[b] C[AC]");
    reply("thinking cut off", "[THINK]so [/THIN", "R[so [/THIN] C[]");
    reply("half a marker at the end is text", "a [TOOL_CALL", "R[] C[a [TOOL_CALL]");
    reply("a call without arguments", "[TOOL_CALLS] f [ARGS]", "R[] C[] T(f {})");
    reply("a call cut off in its name is text", "[TOOL_CALLS]get_wea", "R[] C[[TOOL_CALLS]get_wea]");
    reply("numbers only Python's JSON has", R"([TOOL_CALLS]f[ARGS]{"id": 12345678901234567890, "x": [NaN, -Infinity]})",
          R"(R[] C[] T(f {"id": 12345678901234567890, "x": [NaN, -Infinity]}))");
    reply("arguments that are no object are text", "x[TOOL_CALLS]f[ARGS] [1, 2]\n", "R[] C[x[TOOL_CALLS]f[ARGS][1, 2]]");
    // a call's arguments may quote the call markers: inside a JSON string they are text, not the start of another call
    const std::string quoting = R"(CALL = "[TOOL_CALLS]"; ARGS = "[ARGS]"; a path "C:\\x" and a \" quote then [TOOL_CALLS])";
    const std::string body = dumps({{"body", quoting}, {"to", "x"}}), alone = dumps({{"body", quoting}});
    reply("markers quoted in a string stay in the arguments", "[TOOL_CALLS]send_message[ARGS]" + body, "R[] C[] T(send_message " + body + ")");
    const std::string escaped = dumps({{"a", R"(say "[TOOL_CALLS]g[ARGS]{}" now)"}});
    reply("an escaped quote does not end the string", "[TOOL_CALLS]f[ARGS]" + escaped, "R[] C[] T(f " + escaped + ")");
    reply("a second call after the first closed still starts", "[TOOL_CALLS]send_message[ARGS]" + alone + "[TOOL_CALLS]g[ARGS]{\"k\": 1}",
          "R[] C[] T(send_message " + alone + ") T(g {\"k\": 1})");
    reply("a call cut off inside a string ends as text", R"([TOOL_CALLS]f[ARGS]{"a": "unfinished [TOOL_CALLS])",
          R"(R[] C[[TOOL_CALLS]f[ARGS]{"a": "unfinished [TOOL_CALLS]])");
    reply("a marker outside a string still separates calls", R"([TOOL_CALLS]f[ARGS]{"a": 1[TOOL_CALLS]g[ARGS]{})",
          R"(R[] C[[TOOL_CALLS]f[ARGS]{"a": 1] T(g {}))");
}

// where the server may close the thinking or write a forced call: with no marker half read, and outside a call
void clean_points() {
    Mistral5Parser p(true);
    const auto at = [&](const std::string& text) {
        p.feed(text);
        return std::string(p.reasoning() ? "thinking" : "answer") + (p.holding() ? ", held" : "");
    };
    check("before the reply", at(""), "answer");
    check("its thinking opens", at("[THINK]"), "thinking");
    check("a marker half read", at("a[/THI"), "thinking, held");
    check("the thinking ends", at("NK]"), "answer");
    check("a call opens", at("[TOOL_CALLS]"), "answer, held");
    check("and goes on to the end", at("f[ARGS]{}"), "answer, held");
    check("the opening of any call", mistral5_call_opening(""), "[TOOL_CALLS]");
    check("and of one tool's", mistral5_call_opening("f"), "[TOOL_CALLS]f[ARGS]");
}

}  // namespace

int main() {
    prompts();
    levels();
    pictures();
    spans();
    replies();
    clean_points();
    std::printf("%s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
