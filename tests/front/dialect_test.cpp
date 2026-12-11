// tests/front/dialect_test.cpp - the decoder family's output parser (include/basalt/front/dialect.hpp): replies fed in
// pieces of every size from 1 to their length must give the same reasoning, content and calls as fed whole.
#include "basalt/front/dialect.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using basalt::front::DecoderParser;
using basalt::front::Event;

// the events folded into one line: R[...] C[...] T(name args)
std::string run(const std::string& reply, size_t piece, bool thinking, bool tools, bool llama) {
    DecoderParser p(thinking, tools, false, llama);
    std::vector<Event> all;
    for (size_t i = 0; i < reply.size(); i += piece) {
        auto evs = p.feed(reply.substr(i, piece));
        all.insert(all.end(), evs.begin(), evs.end());
    }
    auto fin = p.finish();
    all.insert(all.end(), fin.begin(), fin.end());
    std::string reasoning, content, calls;
    for (const Event& e : all) {
        if (e.kind == Event::Kind::Reasoning) reasoning += e.text;
        else if (e.kind == Event::Kind::Content) content += e.text;
        else if (e.kind == Event::Kind::ToolCall) calls += "T(" + e.call.name + " " + e.call.arguments.dump() + ")";
    }
    return "R[" + reasoning + "] C[" + content + "] " + calls;
}

int fails = 0;

void check(const char* name, const std::string& reply, bool thinking, bool tools, bool llama, const std::string& want,
           size_t min_piece = 1) {
    bool ok = true;
    std::string got;
    for (size_t piece = min_piece; piece <= reply.size() + 1 && ok; ++piece) {
        got = run(reply, piece, thinking, tools, llama);
        if (got != want) {
            ok = false;
            std::printf("%-26s FAIL at pieces of %zu:\n  got  %s\n  want %s\n", name, piece, got.c_str(), want.c_str());
        }
    }
    if (ok) std::printf("%-26s ok\n", name);
    fails += !ok;
}

}  // namespace

int main() {
    check("think then answer", "<think>\nLet me add.\n</think>\n\nIt is 4.", true, false, false, "R[\nLet me add.\n] C[It is 4.] ");
    check("think opened by template", "I should greet.\n</think>\n\nHello!", true, false, false, "R[I should greet.\n] C[Hello!] ");
    check("thinking off", "\n\nHello there.", false, false, false, "R[] C[Hello there.] ");
    // as the Python parser: a stray close at the start goes only when it comes whole (Qwen3 writes it as one token)
    check("stray think close", "</think>\n\nAnswer.", false, false, false, "R[] C[Answer.] ", 8);
    check("hermes call", "Let me check.\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>", false, true,
          false, "R[] C[Let me check.] T(get_weather {\"city\":\"Paris\"})");
    check("two hermes calls",
          "<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>\n<tool_call>\n{\"name\": \"b\", \"arguments\": {\"x\": 1}}\n</tool_call>",
          false, true, false, "R[] C[] T(a {})T(b {\"x\":1})");
    check("think then call", "<think>\nneed weather\n</think>\n\n<tool_call>\n{\"name\": \"w\", \"arguments\": {\"c\": \"Oslo\"}}\n</tool_call>",
          true, true, false, "R[\nneed weather\n] C[] T(w {\"c\":\"Oslo\"})");
    check("unclosed call", "<tool_call>\n{\"name\": \"w\", \"arguments\": {\"c\": 1}}", false, true, false, "R[] C[] T(w {\"c\":1})");
    check("bad call is text", "<tool_call>\nnot json\n</tool_call>", false, true, false, "R[] C[<tool_call>not json</tool_call>] ");
    check("text without tools", "Use <tool_call> like this.", false, false, false, "R[] C[Use <tool_call> like this.] ");
    check("llama json call", "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Rome\"}}", false, true, true,
          "R[] C[] T(get_weather {\"city\":\"Rome\"})");
    check("llama python tag", "<|python_tag|>{\"name\": \"f\", \"parameters\": {\"a\": [1, 2]}}", false, true, true, "R[] C[] T(f {\"a\":[1,2]})");
    check("llama text", "The weather is fine.", false, true, true, "R[] C[The weather is fine.] ");
    check("llama brace text", "{not a call}", false, true, true, "R[] C[{not a call}] ");
    check("args as string", "<tool_call>\n{\"name\": \"f\", \"arguments\": \"{\\\"k\\\": true}\"}\n</tool_call>", false, true, false,
          "R[] C[] T(f {\"k\":true})");
    check("unicode content", "<think>\n\xD0\xB4\xD1\x83\xD0\xBC\xD0\xB0\xD1\x8E\n</think>\n\n\xD0\x9E\xD1\x82\xD0\xB2\xD0\xB5\xD1\x82: \xF0\x9F\x98\x80", true, false, false, "R[\n\xD0\xB4\xD1\x83\xD0\xBC\xD0\xB0\xD1\x8E\n] C[\xD0\x9E\xD1\x82\xD0\xB2\xD0\xB5\xD1\x82: \xF0\x9F\x98\x80] ");
    std::printf("%s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
