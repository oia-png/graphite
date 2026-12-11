// tests/front/qwen_parser_test.cpp - the Qwen family's output parser (include/basalt/front/dialect.hpp): replies fed in
// pieces of every size must give what they give whole, and a call streamed as JSON pieces must join into the call's
// final arguments.
#include "basalt/front/dialect.hpp"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

using basalt::front::Event;
using basalt::front::Json;
using basalt::front::QwenParser;

Json tools() {
    Json t;
    std::string err;
    Json::parse(R"([{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}},
                    {"name":"run","parameters":{"type":"object","properties":{"cmd":{"type":"string"},"opts":{"type":"object"}}}}])",
                t, err);
    return t;
}

struct Mode {
    bool thinking, stream, trim, in_reasoning;
};

std::string run(const std::string& reply, size_t piece, const Mode& m, std::string& stream_check) {
    QwenParser p(m.thinking, tools(), m.stream, m.trim, m.in_reasoning);
    std::vector<Event> all;
    for (size_t i = 0; i < reply.size(); i += piece) {
        auto e = p.feed(reply.substr(i, piece));
        all.insert(all.end(), e.begin(), e.end());
    }
    auto f = p.finish();
    all.insert(all.end(), f.begin(), f.end());
    std::string reasoning, content, calls;
    std::map<std::string, std::string> streamed;
    stream_check.clear();
    for (const Event& e : all) {
        if (e.kind == Event::Kind::Reasoning) reasoning += e.text;
        else if (e.kind == Event::Kind::Content) content += e.text;
        else if (e.kind == Event::Kind::ToolArgs) streamed[e.call.id] += e.text;
        else if (e.kind == Event::Kind::ToolCall) {
            calls += "T(" + e.call.name + " " + e.call.arguments.dump() + ")";
            if (m.stream) {   // the pieces sent while it was written are the same JSON
                Json got;
                std::string err;
                if (!Json::parse(streamed[e.call.id], got, err) || !(got == e.call.arguments))
                    stream_check += "[streamed " + streamed[e.call.id] + " != " + e.call.arguments.dump() + "]";
            }
        }
    }
    return "R[" + reasoning + "] C[" + content + "] " + calls;
}

int fails = 0;

void check(const char* name, const std::string& reply, const Mode& m, const std::string& want) {
    for (size_t piece = 1; piece <= reply.size() + 1; ++piece) {
        std::string sc;
        const std::string got = run(reply, piece, m, sc);
        if (got != want || !sc.empty()) {
            std::printf("%-30s FAIL at pieces of %zu:\n  got  %s %s\n  want %s\n", name, piece, got.c_str(), sc.c_str(), want.c_str());
            ++fails;
            return;
        }
    }
    std::printf("%-30s ok\n", name);
}

}  // namespace

int main() {
    const Mode q35{true, false, true, true}, q35s{true, true, true, true}, plain{false, false, true, true}, plains{false, true, true, true},
        q4{true, true, false, false};
    check("think then answer", "hmm\n</think>\n\nThe answer.", q35, "R[hmm\n] C[The answer.] ");
    check("think then answer (stream)", "hmm\n</think>\n\nThe answer.", q35s, "R[hmm\n] C[The answer.] ");
    const std::string call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
    check("text then call", "Let me check.\n\n" + call, plain, "R[] C[Let me check.] T(get_weather {\"city\":\"Paris\",\"days\":3})");
    check("text then call (stream)", "Let me check.\n\n" + call, plains, "R[] C[Let me check.] T(get_weather {\"city\":\"Paris\",\"days\":3})");
    check("think then call (stream)", "need it\n</think>\n\n" + call, q35s, "R[need it\n] C[] T(get_weather {\"city\":\"Paris\",\"days\":3})");
    check("call in a code fence", "Example:\n```\n<tool_call>\n<function=run>\n</function>\n</tool_call>\n```\nDone.", plain,
          "R[] C[Example:\n```\n<tool_call>\n<function=run>\n</function>\n</tool_call>\n```\nDone.] ");
    check("call inside thinking", "I will look.\n<tool_call>\n<function=run>\n<parameter=cmd>\nls -la\n</parameter>\n</function>\n</tool_call>", q35s,
          "R[I will look.\n] C[] T(run {\"cmd\":\"ls -la\"})");
    check("object parameter", "<tool_call>\n<function=run>\n<parameter=cmd>\necho \"hi\"\n</parameter>\n<parameter=opts>\n{\"a\": [1, 2], \"b\": \"x\"}\n</parameter>\n</function>\n</tool_call>",
          plains, "R[] C[] T(run {\"cmd\":\"echo \\\"hi\\\"\",\"opts\":{\"a\":[1,2],\"b\":\"x\"}})");
    check("two calls (stream)", call + "\n" + call, plains, "R[] C[] T(get_weather {\"city\":\"Paris\",\"days\":3})T(get_weather {\"city\":\"Paris\",\"days\":3})");
    check("tag named, no call", "Use the <tool_call> tag.", plain, "R[] C[Use the <tool_call> tag.] ");
    check("qwen4 compact", "short</think>Answer\n" + call, q4, "R[short] C[Answer\n] T(get_weather {\"city\":\"Paris\",\"days\":3})");
    check("quoted think end", "the tag \"</think>\" ends it\n</think>\n\nOK", q35, "R[the tag \"</think>\" ends it\n] C[OK] ");
    std::printf("%s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
