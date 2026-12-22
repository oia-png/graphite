// tests/front/server_test.cpp - the native front (include/basalt/front/server.hpp) over HTTP, on the tiny model:
//   front_server_test [front_mock_engine]
// who may ask what (the API key, the routes, another site's page) without an engine, and with the mock engine the
// request path itself.
#include "fixture.hpp"

#include "basalt/front/engine.hpp"
#include "basalt/front/vision.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/shared_memory.hpp"
#include "basalt/platform/system.hpp"

#include <functional>
#include <iterator>
#include <memory>
#include <thread>

using namespace basalt::front;
using basalt::test::Answer;
using basalt::test::check;
using basalt::test::Client;
using basalt::test::request;

namespace {

// a front serving on a free port until it goes
class Running {
public:
    explicit Running(FrontConfig cfg) {
        cfg.port = free_port();
        port_ = cfg.port;
        std::string err;
        const bool ok = front_->start(cfg, err);
        check(ok, "the front starts", err);
        if (!ok) return;
        thread_ = std::thread([this] {
            std::string e;
            if (!front_->serve(e)) std::printf("serve: %s\n", e.c_str());
        });
        for (int i = 0; i < 200 && !Client(port_).connected(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    ~Running() {
        front_->request_stop();
        if (thread_.joinable()) thread_.join();
        front_->stop();
    }
    int port() const { return port_; }
    Answer ask(const std::string& bytes, double seconds = 30, bool body = true) const {
        Client c(port_);
        c.send(bytes);
        return c.answer(seconds, body);
    }

private:
    // a port nobody listens on: bound for a moment, then let go
    static int free_port() {
        http::Server s;
        std::string err;
        s.listen("127.0.0.1", 0, err);
        return s.port();
    }
    std::unique_ptr<Front> front_ = std::make_unique<Front>();
    std::thread thread_;
    int port_ = 0;
};

std::string statuses(const Answer& a) { return std::to_string(a.status) + " " + a.body; }

void who_may_ask(const std::string& pack) {
    // heads that announce a body and never send it: the answer must come from the head
    const auto head_only = [](const std::string& path, const std::string& headers) {
        return "POST " + path + " HTTP/1.1\r\nHost: localhost\r\n" + headers + "Content-Type: application/json\r\nContent-Length: 100000000\r\n\r\n";
    };
    FrontConfig cfg;
    cfg.pack = pack;
    cfg.alias = "tiny";
    cfg.api_key = "secret";
    {
        const Running front(cfg);
        const std::string key = "Authorization: Bearer secret\r\n";
        const auto expect = [&](const char* what, const std::string& bytes, int status) {
            const Answer a = front.ask(bytes, 10);
            check(a.status == status, what, statuses(a));
        };
        expect("a health check needs no key", request("GET", "/health"), 200);
        const Answer h = front.ask(request("HEAD", "/health"), 10, false);
        check(h.status == 200 && h.head.find("Content-Length: ") != std::string::npos, "nor one by HEAD", h.head);
        expect("anything else sent to /health does", head_only("/health", ""), 401);
        expect("no key: refused before the body", head_only("/v1/chat/completions", ""), 401);
        expect("a wrong key: the same", head_only("/v1/chat/completions", "Authorization: Bearer secre\r\n"), 401);
        expect("no key: the routes are not told apart", head_only("/nope", ""), 401);
        expect("with the key a route there is not: refused before the body", head_only("/nope", key), 404);
        expect("and so is a method there is not", "PUT /tokenize HTTP/1.1\r\nHost: localhost\r\n" + key + "Content-Length: 100000000\r\n\r\n", 405);
        expect("an OpenAI family without a route", head_only("/v1/embeddings", key), 501);
        expect("the key in its other header", request("GET", "/v1/models", {}, "x-api-key: secret\r\n"), 200);
        const Answer t = front.ask(request("POST", "/tokenize", R"({"content":"hello"})", key));
        check(t.status == 200 && t.body == R"({"tokens":[259]})", "a request with the key", statuses(t));
        expect("a body that is no JSON", request("POST", "/tokenize", "{", key), 400);
    }
    cfg.api_key.clear();
    {
        const Running front(cfg);
        const auto expect = [&](const char* what, const std::string& bytes, int status) {
            const Answer a = front.ask(bytes, 10);
            check(a.status == status, what, statuses(a));
        };
        expect("without a key, another site's page is refused before the body", head_only("/v1/chat/completions", "Origin: https://example.com\r\n"), 403);
        expect("also on the aliases without /v1", head_only("/chat/completions", "Origin: https://example.com\r\n"), 403);
        expect("and on the controls", head_only("/unload", "Origin: https://example.com\r\n"), 403);
        expect("another host's name is refused", "POST /tokenize HTTP/1.1\r\nHost: example.com\r\nContent-Length: 100000000\r\n\r\n", 403);
        expect("its own page may ask", request("POST", "/tokenize", R"({"content":"hello"})", "Origin: http://localhost\r\n"), 200);
    }
}

// the mock engine's script, which it reads again for every request, and what it was sent
struct Script {
    const basalt::test::Scratch& dir;
    explicit Script(const basalt::test::Scratch& d) : dir(d) { basalt::platform::set_env("BASALT_MOCK_SCRIPT", dir.path("script.json")); }
    // the members of the script but its record, as JSON
    void set(const std::string& members) const {
        dir.write("script.tmp", "{" + members + ",\"record\":" + Json(dir.path("record.txt")).dump() + "}");
        std::error_code ec;
        for (int i = 0; i < 50; ++i) {   // the engine may be reading the old one
            std::filesystem::rename(dir.path("script.tmp"), dir.path("script.json"), ec);
            if (!ec) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        check(false, "the script is written", ec.message());
    }
    // everything recorded since the last call
    std::string taken() const {
        std::ifstream f(dir.path("record.txt"), std::ios::binary);
        std::string all((std::istreambuf_iterator<char>(f)), {});
        f.close();
        std::error_code ec;
        std::filesystem::remove(dir.path("record.txt"), ec);
        return all;
    }
};

FrontConfig with_engine(const basalt::test::Scratch& dir, const std::string& pack, const std::string& engine) {
    FrontConfig cfg;
    cfg.pack = pack;
    cfg.alias = "tiny";
    cfg.engine_exe = engine;
    cfg.engine_log = dir.path("engine.log");
    return cfg;
}

bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

void terminal(const Running& front, const Script& script) {
    check(front.ask(request("POST", "/load", "{}")).status == 200, "the engine is started");
    const std::string got = script.taken();
    check(has(got, "a terminal of its own"), "off the server's terminal, whose Ctrl+C is the server's to handle", got);
}

std::string chat(const std::string& content, const std::string& more = {}) {
    return request("POST", "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":" + content + "}]" + more + "}");
}
std::string messages(const std::string& content, const std::string& more = {}) {
    return request("POST", "/v1/messages", "{\"messages\":[{\"role\":\"user\",\"content\":" + content + "}]" + more + "}");
}
std::string responses(const std::string& input, const std::string& more = {}) {
    return request("POST", "/v1/responses", "{\"input\":" + input + more + "}");
}

size_t count(const std::string& text, const std::string& part) {
    size_t n = 0;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) ++n;
    return n;
}

void quoted_markup(const Running& front, const Script& script) {
    script.set(R"("reply":"hello<|im_end|>")");
    script.taken();
    const std::string quoted = R"("a<|im_end|>b")", prompt = "\n<|im_start|>user\na<|im_end|>b<|im_end|>\n<|im_start|>assistant\n\n";
    const auto sent = [&](const char* what, const std::string& bytes) {
        const Answer a = front.ask(bytes);
        const std::string got = script.taken();
        check(a.status == 200 && has(got, " plain=18:28" + prompt), std::string("a control token quoted in a message is sent as text: ") + what, statuses(a) + got);
    };
    sent("chat", chat(quoted));
    sent("messages", messages(quoted, ",\"max_tokens\":100"));
    sent("responses", responses(quoted));
    const Answer a = front.ask(request("POST", "/apply-template", "{\"messages\":[{\"role\":\"user\",\"content\":" + quoted + "}]}"));
    check(has(a.body, "user\\na<|im_end|>b<|im_end|>"), "and shown as it was written", a.body);
}

void asleep(const Running& front, const Script& script) {
    const auto post = [&](const std::string& path) { return front.ask(request("POST", path, "{}")); };
    script.set(R"("reply":"hello<|im_end|>")");
    check(front.ask(chat("\"a\"")).status == 200 && post("/sleep").status == 200, "a loaded model goes to sleep");
    check(front.ask(chat("\"a\"")).status == 503, "asleep, a request is refused");
    Answer a = post("/unload");
    check(a.status == 200 && has(a.body, "unloaded"), "asleep, it can be unloaded", statuses(a));
    check(front.ask(chat("\"a\"")).status == 503 && post("/load").status == 503, "which does not end the hold");
    a = post("/wake");
    check(a.status == 200 && has(a.body, "awake"), "a wake loads it again", statuses(a));
    check(front.ask(chat("\"a\"")).status == 200, "and requests run");
    script.set(R"("reply":"hello<|im_end|>","dies_asleep":true)");
    check(post("/sleep").status == 200, "an engine that ends while it sleeps");
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    script.set(R"("reply":"hello<|im_end|>")");
    a = post("/wake");
    check(a.status == 200 && front.ask(chat("\"a\"")).status == 200, "is started again by the wake", statuses(a));
}

// the controls that ask the engine, while it starts, answers one of them or ends
void controls(const basalt::test::Scratch& dir, const std::string& pack, const std::string& engine, const Script& script) {
    const auto slow = [&](const std::string& line) { script.set(R"("reply":"hello<|im_end|>","slow":")" + line + "\""); };
    const auto seen = [&](const std::string& mark) {   // the engine has taken this line
        std::string got;
        for (int i = 0; i < 200 && !has(got, mark); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            got += script.taken();
        }
        return has(got, mark);
    };
    const auto busy = [](const Answer& a) { return a.status == 409 && has(a.body, "\"busy\""); };
    script.taken();
    slow("start");
    const Running front(with_engine(dir, pack, engine));
    const auto post = [&](const std::string& path) { return front.ask(request("POST", path, "{}")); };
    check(seen("a terminal of its own"), "the engine starts");
    const Answer t1 = post("/v1/trace"), v = post("/v1/vram");
    check(busy(t1) && busy(v), "while the engine starts, a trace and the VRAM reserve are refused", statuses(t1) + " " + statuses(v));
    check(post("/load").status == 200, "and the start is not disturbed");
    slow("TRACE");
    Client trace(front.port());
    trace.send(request("POST", "/v1/trace", "{}"));
    check(seen("TRACE"), "a trace is asked for");
    const Answer held = post("/unload"), t2 = trace.answer();
    check(held.status == 409, "the engine is not unloaded under it", statuses(held));
    check(has(t2.body, "the recorder is off"), "and answers it", statuses(t2));
    slow("QUIT");
    Client unload(front.port());
    unload.send(request("POST", "/unload", "{}"));
    check(seen("QUIT"), "an unload begins");
    const Answer t3 = post("/v1/trace"), u = unload.answer();
    check(busy(t3), "while the engine ends, a trace is refused", statuses(t3));
    check(u.status == 200 && has(u.body, "unloaded"), "and the engine ends", statuses(u));
}

void queued(const Running& front, const Script& script) {
    const auto waiting = [&] {
        Json s;
        std::string err;
        Json::parse(front.ask(request("GET", "/v1/status")).body, s, err);
        const Json* c = s.get("concurrency");
        return c ? c->get_int("queued", -1) : -1;
    };
    const auto wait_for = [&](int64_t n, double seconds) {
        for (int i = 0; i < seconds * 10; ++i) {
            if (waiting() == n) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        return false;
    };
    const auto started = [&](const std::string& mark) {   // the engine has the request with this text
        std::string seen;
        for (int i = 0; i < 100 && !has(seen, mark); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            seen += script.taken();
        }
        return has(seen, mark);
    };
    const auto slow = [&](int tokens) { script.set("\"ms\":100,\"reply\":\"" + std::string((size_t) tokens, 'x') + "<|im_end|>\""); };
    script.taken();
    {
        slow(40);
        Client a(front.port()), c(front.port());
        a.send(chat("\"first\""));
        check(started("first"), "a request runs");
        script.set(R"("reply":"hello<|im_end|>")");
        {
            Client b(front.port());
            b.send(chat("\"second\""));
            check(wait_for(1, 3), "another waits for it");
        }
        check(wait_for(0, 3), "and leaves the queue when its client does");
        c.send(chat("\"third\""));
        check(a.answer().status == 200 && c.answer().status == 200, "the first and the third are answered");
        const std::string got = script.taken();
        check(has(got, "third") && !has(got, "second"), "the engine never sees the second", got);
    }
    {
        slow(125);
        Client a(front.port()), b(front.port()), c(front.port()), d(front.port());
        a.send(chat("\"first\""));
        check(started("first"), "a long request runs");
        script.set(R"("reply":"hello<|im_end|>")");
        b.send(chat("\"b\"", ",\"stream\":true"));
        c.send(messages("\"c\"", ",\"stream\":true,\"max_tokens\":100000"));
        d.send(responses("\"d\"", ",\"stream\":true,\"max_output_tokens\":100000"));
        const auto beat = [](const std::string& got) { return has(got, ": keep-alive\n\n"); };
        const std::string b1 = b.read(12, beat), c1 = c.read(3, beat), d1 = d.read(3, beat);
        check(b1.rfind("HTTP/1.1 200", 0) == 0 && beat(b1) && !has(b1, "data:") && beat(c1) && beat(d1), "streams that wait long open and are kept alive", b1);
        const auto end = [](const std::string&) { return false; };
        const std::string b2 = b.read(20, end), c2 = c.read(20, end), d2 = d.read(20, end);
        check(has(b2, "\"content\":\"hello\"") && has(b2, "data: [DONE]") && !has(b2, "HTTP/1.1"), "then the reply follows in the open stream", b2);
        check(has(c2, "event: error") && has(c2, "invalid_request_error"), "or the error that ends it: messages", c2);
        check(has(d2, "response.created") && has(d2, "response.failed") && has(d2, "context_length_exceeded"), "and responses", d2);
        check(a.answer().status == 200, "the long request is answered");
    }
}

void unread_parts(const Running& front) {
    const std::string pdf = R"({"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0="}})";
    const auto refused = [&](const char* what, const std::string& bytes, const std::string& type) {
        const Answer a = front.ask(bytes);
        check(a.status == 400 && has(a.body, "'" + type + "'"), std::string("refused, not dropped: ") + what, statuses(a));
    };
    refused("a document in messages", messages("[{\"type\":\"text\",\"text\":\"a\"}," + pdf + "]", ",\"max_tokens\":10"), "document");
    refused("one in a tool's result", messages("[{\"type\":\"tool_result\",\"tool_use_id\":\"t\",\"content\":[" + pdf + "]}]", ",\"max_tokens\":10"), "document");
    refused("a file in chat", chat(R"([{"type":"file","file":{"file_data":"data:application/pdf;base64,JVBERi0="}}])"), "file");
    refused("a video in chat", chat(R"([{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}])"), "video_url");
    refused("a sound in chat", chat(R"([{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}])"), "input_audio");
    const std::string file = R"({"type":"input_file","file_data":"data:application/pdf;base64,JVBERi0="})";
    refused("a file in responses", responses("[{\"role\":\"user\",\"content\":[" + file + "]}]"), "input_file");
    refused("one as a function's output", responses(R"([{"type":"function_call","call_id":"c","name":"f","arguments":"{}"},{"type":"function_call_output","call_id":"c","output":[)" + file + "]}]"), "input_file");
}

void too_long(const basalt::test::Scratch& dir, const std::string& pack, const std::string& engine, const Script& script) {
    script.set(R"("context":100,"reply":"hello<|im_end|>","kv_room":"refuse me")");
    const Running front(with_engine(dir, pack, engine));
    const std::string big = "\"" + std::string(200, 'x') + "\"";   // a token a letter
    const auto refused = [&](const char* what, const std::string& bytes, const std::string& words) {
        const Answer a = front.ask(bytes);
        Json e;
        std::string err;
        Json::parse(a.body, e, err);
        const std::string message = e.get("error") ? e.get("error")->get_string("message") : "";
        check(a.status == 400 && message.rfind(words, 0) == 0 && has(a.body, "\"invalid_request_error\""), what, statuses(a));
    };
    check(front.ask(chat("\"a\"")).status == 200, "a prompt that fits");
    refused("chat: a prompt over the context", chat(big), "request exceeds the context window: prompt (2");
    refused("chat: a prompt and its answer over the context", chat("\"a\"", ",\"max_tokens\":1000"), "request exceeds the context window: prompt (");
    refused("messages: a prompt over the context, as Anthropic says it", messages(big, ",\"max_tokens\":10"), "prompt is too long: 2");
    refused("messages: a prompt and its answer, the same", messages("\"a\"", ",\"max_tokens\":1000"), "input length and `max_tokens` exceed context limit: ");
    refused("chat: no room in the KV pool is the request's fault", chat("\"refuse me\""), "request exceeds the context window: prompt (");
    refused("messages: the same", messages("\"refuse me\"", ",\"max_tokens\":10"), "request exceeds the context window: prompt (");
    refused("responses: a prompt over the context", responses(big), "request exceeds the context window: prompt (2");
    check(has(front.ask(responses(big)).body, "\"context_length_exceeded\""), "with its code");
}

// the files under `dir` whose name starts with `start` (all: empty) and ends in .sve
int rows_files(const std::string& dir, const std::string& start = {}) {
    int n = 0;
    for (const auto& e : std::filesystem::recursive_directory_iterator(dir)) {
        const std::string name = e.path().filename().string();
        n += e.path().extension() == ".sve" && name.rfind(start, 0) == 0;
    }
    return n;
}

void image_files(const basalt::test::Scratch& dir, const std::string& engine, const Script& script, const std::string& temp) {
    const std::string pack = basalt::test::tiny_pack(dir, "qwen3", "qwen4");
    if (pack.empty()) return;
    script.set(R"("reply":"<think>\n</think>\n\nhello<|im_end|>","image_bytes":64)");
    script.taken();
    const std::string png = "\x89PNG\r\n\x1a\n";
    {
        const Running front(with_engine(dir, pack, engine));
        const std::string image = R"([{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}},{"type":"text","text":"what?"}])";
        const Answer a = front.ask(chat(image)), b = front.ask(chat(image, ",\"stream\":true"));
        const std::string got = script.taken();
        check(a.status == 200 && has(a.body, "hello") && b.status == 200 && count(got, "GENI ") == 2, "two requests with an image run", statuses(a) + got);
        check(count(got, "ENC ") == 1 && rows_files(temp) == 1 && rows_files(temp, "req-") == 0, "the image is encoded once and kept, the requests' own files are not",
              std::to_string(rows_files(temp)) + " files");
    }
    Vision vision(100);   // room for one image's rows
    Engine e;
    std::string err, path;
    std::vector<int64_t> counts;
    bool fault = false;
    check(e.start(engine, {"--model", pack}, dir.path("engine2.log"), err), "an engine of its own starts", err);
    const auto encode = [&](const std::vector<std::string>& images) {
        const bool ok = vision.encode(e, images, path, counts, err, fault) && counts.size() == images.size() &&
                        std::filesystem::file_size(path) == 64 * images.size();
        std::error_code ec;
        std::filesystem::remove(path, ec);
        return ok;
    };
    check(encode({png + "a"}) && rows_files(vision.dir()) == 1, "one image is kept");
    check(encode({png + "b"}) && rows_files(vision.dir()) == 1, "the next takes its place when both do not fit");
    check(encode({png + "a", png + "b", png + "a"}) && rows_files(vision.dir()) == 2, "a request's own images stay until it is served");
    check(encode({png + "c"}) && rows_files(vision.dir()) == 1, "and go for the next");
}

// Mistral 5: its pack has no template, the front writes its prompts itself, and the model opens its own thinking. The cases
// are those serve/tests/test_mistral5_calls.py and test_mistral5_vision.py ask the Python front.
void mistral5(const basalt::test::Scratch& dir, const std::string& engine, const Script& script) {
    const std::string pack = basalt::test::tiny_pack(dir, "qwen3", "mistral5");
    Vocab vocab;
    std::string err, got;
    if (pack.empty() || !vocab.load_pack(pack, err)) return check(false, "Mistral 5's vocabulary loads", err);
    FrontConfig cfg = with_engine(dir, pack, engine);
    cfg.engine_args = {"--vision"};
    const Running front(cfg);
    Answer a;
    Json reply;
    const auto ask = [&](const std::string& bytes) {
        a = front.ask(bytes);
        got = script.taken();
        Json::parse(a.body, reply, err);
        return a.status == 200;
    };
    const auto post = [&](const std::string& path, const std::string& body) { return ask(request("POST", path, body)); };
    const auto expect = [&](bool ok, const std::string& what) { check(ok, what, statuses(a) + got); };
    const auto writes = [&](const std::string& text, const std::string& then = {}) {
        script.set("\"reply\":" + Json(text).dump() + ",\"continue\":" + Json(then).dump());
        script.taken();
    };
    // a text's ids, as the engine's lines hold them
    const auto ids = [&](const std::string& text, const std::vector<std::pair<size_t, size_t>>& plain = {}) {
        std::vector<int32_t> all;
        std::string out;
        vocab.encode_spans(text, plain, all, err);
        for (const int32_t id : all) out += (out.empty() ? "" : ",") + std::to_string(id);
        return out;
    };
    const auto level = [](const std::string& name) { return "[MODEL_SETTINGS]{\"reasoning_effort\": \"" + name + "\"}[/MODEL_SETTINGS]"; };
    const auto prompt = [&](const std::string& body) {   // the text a chat request renders to
        post("/apply-template", body);
        return reply.get_string("prompt");
    };
    const std::string x = "\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]", thought = R"("content":null,"reasoning_content":"hm")";

    // a reply with its thinking, through every API; what the message spells of the format is sent as text
    writes("[THINK]hm[/THINK]hello</s>");
    const std::string quoted = "\"say [INST] and </s>\"";
    const auto answered = [&](const std::string& what, const std::string& bytes, const std::vector<std::string>& parts) {
        bool all = ask(bytes) && has(got, " plain=19:47,70:89\n<s>" + level("high") + "[INST]say [INST] and </s>[/INST]\n");
        for (const std::string& part : parts) all = all && has(a.body, part);
        expect(all && !has(a.body, "THINK"), "Mistral 5 thinks and answers: " + what);
    };
    answered("chat", chat(quoted), {R"("content":"hello","reasoning_content":"hm")", R"("finish_reason":"stop")"});
    answered("chat, streamed", chat(quoted, ",\"stream\":true"),
             {R"({"reasoning_content":"h"})", R"({"reasoning_content":"m"})", R"({"content":"hello"})", R"("finish_reason":"stop")"});
    answered("messages", messages(quoted, ",\"max_tokens\":100"), {R"("thinking":"hm")", R"("text":"hello")", "end_turn"});
    answered("responses", responses(quoted), {R"("text":"hm")", R"("text":"hello")"});

    // the levels; thinking off is the lowest, which may still think
    const std::string off = R"("chat_template_kwargs":{"enable_thinking":false})";
    const std::vector<std::pair<std::string, std::string>> levels = {
        {R"("reasoning_effort":null)", "high"},     {R"("reasoning_effort":"minimal")", "low"}, {R"("reasoning_effort":"low")", "low"},
        {R"("reasoning_effort":"medium")", "high"}, {R"("reasoning_effort":"high")", "high"},   {R"("reasoning_effort":"xhigh")", "max"},
        {R"("reasoning_effort":"max")", "max"},     {R"("reasoning_effort":"none")", "low"},    {off, "low"}};
    for (const auto& [asked, name] : levels) expect(prompt("{" + x + "," + asked + "}") == "<s>" + level(name) + "[INST]x[/INST]", asked + " is " + name);
    expect(!ask(chat("\"x\"", ",\"reasoning_effort\":5")) && a.status == 400, "a number is no level");
    expect(ask(chat("\"x\"", "," + off)) && has(got, level("low")) && has(a.body, R"("reasoning_content":"hm")"), "thinking off, what it thinks is still no answer");

    // calls: two in a reply, and the next prompt, which goes on from the reply as the model wrote it
    const std::string tools = R"(,"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":{"type":"integer"}}}}}])",
                      calls = "[THINK]hm[/THINK][TOOL_CALLS]f[ARGS]{\"a\": 1}[TOOL_CALLS]f[ARGS]{\"a\": 2}</s>",
                      one = R"("name":"f","arguments":"{\"a\": 1}")", two = R"("name":"f","arguments":"{\"a\": 2}")",
                      called = "\"finish_reason\":\"tool_calls\"";
    writes(calls);
    expect(ask(chat("\"x\"", tools)) && has(got, "\"kind\":\"tools\"") && has(a.body, one) && has(a.body, two) && has(a.body, thought) && has(a.body, called),
           "two calls in a reply");
    expect(ask(chat("\"x\"", tools + ",\"stream\":true")) && count(a.body, "\"name\":\"f\"") == 2 && has(a.body, called) &&
               has(a.body, "{\"index\":1,\"function\":{\"arguments\":"),
           "streamed");
    expect(ask(messages("\"x\"", R"(,"max_tokens":100,"tools":[{"name":"f","input_schema":{"type":"object"}}])")) && has(a.body, "\"tool_use\"") &&
               has(a.body, R"("input":{"a":1})") && has(a.body, R"("input":{"a":2})"),
           "through messages");
    const auto call = [](const std::string& id, const std::string& function) { return R"({"id":")" + id + R"(","type":"function","function":{)" + function + "}}"; };
    const auto result = [](const std::string& id, const std::string& content) { return R"({"role":"tool","tool_call_id":")" + id + R"(","content":)" + content + "}"; };
    const std::string first = R"({"messages":[{"role":"user","content":"x"})",
                      then = R"(,{"role":"assistant","content":null,"reasoning_content":"hm","tool_calls":[)" + call("1", one) + "," + call("2", two) + "]}," +
                             result("1", "\"r1\"") + "," + result("2", "\"r2\"");
    const std::string p1 = prompt(first + "]" + tools + "}"), p2 = prompt(first + then + "]" + tools + "}");
    expect(!p1.empty() && p2 == p1 + calls + "[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]",
           "the next prompt is this one, its reply and the results");
    Json code = Json::object();
    code["a"] = "CALL = \"[TOOL_CALLS]\"; ARGS = \"[ARGS]\"; a \\ and a \\\" then [TOOL_CALLS]";
    writes("[THINK]hm[/THINK][TOOL_CALLS]f[ARGS]" + code.dump_py(false) + "</s>");
    const std::string whole = "\"arguments\":" + Json(code.dump_py(false)).dump();
    expect(ask(chat("\"x\"", tools)) && has(a.body, whole) && count(a.body, "\"arguments\":") == 1 && has(a.body, thought),
           "a call whose text quotes the call markers is one call");

    // a forced call: the front writes its opening, after the thinking or, with thinking off, at the prompt's end; the last
    // line of ids ends with it, and its grammar starts there
    const auto opened = [&](const std::string& before, const std::string& opening) {
        const size_t at = got.rfind("GEN "), key = got.find(" gprompt=", at), nl = got.find('\n', at);
        if (at == std::string::npos || key == std::string::npos || nl == std::string::npos) return false;
        const size_t from = got.rfind(' ', nl) + 1;
        const std::string list = got.substr(from, nl - from), tail = "," + ids(before + opening);
        return list.size() > tail.size() && list.compare(list.size() - tail.size(), std::string::npos, tail) == 0 &&
               std::stoull(got.substr(key + 9)) == count(list, ",") - count(ids(opening), ",");
    };
    const std::string named = tools + R"(,"tool_choice":{"type":"function","function":{"name":"f"}})",
                      any = R"(,"tool_choice":"required","tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"g"}}])";
    writes("[THINK]hm[/THINK]hello</s>", "{\"a\": 1}</s>");
    expect(ask(chat("\"x\"", named)) && opened("[/INST][THINK]hm[/THINK]", "[TOOL_CALLS]f[ARGS]") && has(a.body, one) && has(a.body, thought) && has(a.body, called),
           "a forced call opens when the thinking is over");
    writes("{\"a\": 1}</s>");
    expect(ask(chat("\"x\"", named + "," + off)) && opened("[/INST]", "[TOOL_CALLS]f[ARGS]") && count(got, "GEN") == 1 && has(a.body, one) &&
               has(a.body, R"("content":null,"tool_calls":[)"),
           "with thinking off it ends the prompt");
    writes("g[ARGS]{\"a\": 1}</s>");
    expect(ask(chat("\"x\"", any + "," + off)) && opened("[/INST]", "[TOOL_CALLS]") && has(a.body, R"("name":"g","arguments":"{\"a\": 1}")") && has(a.body, called),
           "and of several tools the model names one");
    writes("hello</s>");
    expect(ask(chat("\"x\"", tools + ",\"tool_choice\":\"none\"")) && has(got, "\n<s>" + level("high")) && !has(got, "grammar="), "tool_choice none offers no tools");

    // a JSON format: the settings state its schema, whichever API names it
    const std::string schema = R"("schema":{"type":"object","properties":{"a":{"type":"integer"}}})",
                      chat_format = R"(,"response_format":{"type":"json_schema","json_schema":{"name":"o",)" + schema + "}}",
                      messages_format = R"(,"output_config":{"format":{"type":"json_schema",)" + schema + "}}",
                      settings = R"([MODEL_SETTINGS]{"json_schema": {"type": "object", "properties": {"a": {"type": "integer"}}}, )"
                                 R"("reasoning_effort": "high"}[/MODEL_SETTINGS])";
    writes("{\"a\": 1}</s>");
    const auto stated = [&](const std::string& what, const std::string& bytes) {
        expect(ask(bytes) && has(got, "\n<s>" + settings + "[INST]x[/INST]\n") && has(got, "\"kind\":\"json_schema\""), "a JSON format's schema is in the prompt: " + what);
    };
    stated("chat", chat("\"x\"", chat_format));
    stated("responses", responses("\"x\"", R"(,"text":{"format":{"type":"json_schema","name":"o",)" + schema + "}}"));
    stated("messages", messages("\"x\"", ",\"max_tokens\":100" + messages_format));
    const int64_t read = reply.get("usage") ? reply.get("usage")->get_int("input_tokens", 0) : 0;
    expect(prompt("{" + x + chat_format + "}") == "<s>" + settings + "[INST]x[/INST]", "and where it is shown");
    expect(post("/v1/messages/count_tokens", "{" + x + messages_format + "}") && read > 0 && reply.get_int("input_tokens", 0) == read, "and in its count");
    expect(!post("/apply-template", "{" + x + R"(,"response_format":{"type":"json_schema"}})") && a.status == 400,
           "a format without its schema is refused where a prompt is shown");
    expect(!post("/v1/messages/count_tokens", "{" + x + R"(,"output_config":{"format":{"type":"json_schema"}}})") && a.status == 400 &&
               has(a.body, "output_config.format"),
           "and where one is counted");

    // thinking the front closes stays closed: the model, which opens its own, may not write [THINK] again
    const std::string ban = ids("[THINK]") + ":-100 ", closed = R"("content":"hello","reasoning_content":"hm")";
    writes("[THINK]hmhm[/THINK]no</s>", "hello</s>");
    expect(ask(chat("\"x\"", ",\"reasoning_budget_tokens\":3,\"logit_bias\":{\"5\":-1}")) && has(got, " logit_bias=5:-1 ") && has(got, " logit_bias=5:-1," + ban) &&
               has(got, "," + ids("[/INST][THINK]hm[/THINK]") + "\n") && has(a.body, closed),
           "at the end of its budget the thinking is closed for good");
    writes("[THINK]hm</s>", "hello</s>");
    expect(ask(chat("\"x\"")) && has(got, " logit_bias=" + ban) && has(a.body, closed), "and where the model ends inside it");

    // pictures: a marker for each of a picture's rows, where the prompt has the picture; text and then its one picture is
    // read picture first
    const std::string image = R"({"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}})", rows = "[IMG][IMG][IMG][IMG]",
                      picture = R"([{"type":"text","text":"see [IMG]"},)" + image + "]";
    writes("hello</s>");
    const auto pictured = [&](const std::string& what, const std::string& bytes, const std::string& line) {
        expect(ask(bytes) && has(got, "GENI ") && has(got, "," + line + "\n"), what);
    };
    pictured("a picture stands before its text, whose own marker is text", chat(picture),
             ids("[/MODEL_SETTINGS][INST]" + rows + "see [IMG][/INST]", {{43, 52}}));
    pictured("several keep their places", chat("[" + image + R"(,{"type":"text","text":"and"},)" + image + "," + image + "]"),
             ids("[/MODEL_SETTINGS][INST]" + rows + "and" + rows + rows + "[/INST]"));
    pictured("and so does one in a tool's result",
             request("POST", "/v1/chat/completions",
                     first + R"(,{"role":"assistant","content":"","tool_calls":[)" + call("1", one) + "]}," + result("1", "[" + image + "]") + "]" + tools + "}"),
             ids("[TOOL_CALLS]f[ARGS]{\"a\": 1}</s>[TOOL_RESULTS]" + rows + "[/TOOL_RESULTS]"));

    expect(post("/v1/completions", R"({"prompt":"a[INST]"})") && has(got, "\na[INST]\n") && has(a.body, "\"text\":\"hello\""), "a raw prompt goes as it is");
    expect(ask(request("GET", "/props")) && has(a.body, "\"chat_template\":\"mistral5 encoder") &&
               has(a.body, R"("supports_tool_calls":true,"supports_parallel_tool_calls":true,"supports_reasoning_effort":true,)"
                           R"("supports_system_role":true,"supports_preserve_reasoning":true)"),
           "/props says what the family can do");
    cfg.engine_args.clear();
    cfg.engine_log = dir.path("engine3.log");   // the first front's engine holds the other
    cfg.reasoning_effort = "none";
    const Running blind(cfg);
    a = blind.ask(chat(picture));
    expect(a.status == 400 && has(a.body, "without image input (--vision)"), "without --vision a picture is refused");
    a = blind.ask(request("POST", "/apply-template", "{" + x + "}"));
    expect(has(a.body, "\\\"reasoning_effort\\\": \\\"low\\\""), "a request that names no level takes the server's");
}

// a server that ends without its destructors, as one that crashed: its folder of images stays
int crash_with_images() {
    const Vision vision;
    std::ofstream(vision.dir() + "/0.sve") << "rows";
    std::ofstream(vision.dir() + "/req-0.sve") << "rows";
    std::_Exit(3);
}

// the folders such servers leave are removed by the next one, and nothing else is
void ended_servers(const basalt::test::Scratch& dir) {
    namespace fs = std::filesystem;
    const fs::path temp = dir.path("ended");
    fs::create_directories(temp);
    for (const char* name : {"TMP", "TEMP", "TMPDIR"}) basalt::platform::set_env(name, temp.string());
    const auto folders = [&] { return std::distance(fs::directory_iterator(temp), fs::directory_iterator()); };
    check(basalt::platform::spawn_and_wait({basalt::platform::module_path(), "--crash-with-images"}) == 3 && folders() == 1, "a server that crashed leaves its folder",
          std::to_string(folders()));
    const fs::path left = fs::directory_iterator(temp)->path();
    const std::string gone = "2000000000", mine = std::to_string(basalt::platform::process_id()), name = "graphite-vision-";
    const auto folder = [&](const fs::path& at, const std::string& owner) {
        fs::create_directories(at);
        std::ofstream(at / "0.sve") << "rows";
        if (!owner.empty()) std::ofstream(at / "owner") << owner << "\n";
        return at;
    };
    const fs::path restarted = folder(temp / (name + "00000000000a"), mine);   // this number was an earlier process's
    std::vector<std::pair<std::string, fs::path>> kept;
    kept.emplace_back("one that names no process", folder(temp / (name + "000000000001"), ""));
    kept.emplace_back("one whose owner file is no number", folder(temp / (name + "000000000002"), "x"));
    kept.emplace_back("one with a file that is not a server's", folder(temp / (name + "000000000003"), gone));
    std::ofstream(kept.back().second / "notes.txt") << "mine";
    kept.emplace_back("one with a folder in it", folder(temp / (name + "000000000004"), gone));
    fs::create_directories(kept.back().second / "more.sve");
    kept.emplace_back("one of another name", folder(temp / (name + "mine"), gone));
    kept.emplace_back("one with a longer name", folder(temp / (name + "0000000000012"), gone));
    for (const int pid : {1, 4})   // a process that always runs: the first one, or the system's
        if (basalt::platform::SharedMemoryRegion::pid_alive((uint64_t) pid)) {
            kept.emplace_back("one whose process runs", folder(temp / (name + "000000000005"), std::to_string(pid)));
            break;
        }
    check(kept.size() == 7, "a process that runs is found");
    const fs::path elsewhere = folder(dir.path("elsewhere"), gone), link = temp / (name + "000000000006");
    std::error_code ec;
    fs::create_directory_symlink(elsewhere, link, ec);
    if (ec) basalt::platform::spawn_and_wait({"cmd.exe", "/c", "mklink", "/J", link.string(), elsewhere.string(), ">nul"});   // a junction needs no right
    check(fs::exists(link / "0.sve"), "a link to a folder elsewhere is made");
    kept.emplace_back("a link", link);
    kept.emplace_back("what a link leads to", elsewhere);
    const Vision running;
    std::ofstream(running.dir() + "/0.sve") << "rows";
    kept.emplace_back("one of a server that runs", running.dir());
    const Vision next;
    check(!fs::exists(left) && !fs::exists(restarted), "the next server removes it, and one that had its own process number");
    for (const auto& [what, at] : kept) check(fs::exists(at / "0.sve"), "a folder left alone: " + what);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--crash-with-images") return crash_with_images();
    const basalt::test::Scratch dir("front-server-test");
    const std::string pack = basalt::test::tiny_pack(dir);
    if (pack.empty()) return 1;
    // where the fronts keep the rows of images; a user's folder may have a space or an = in its name
    const std::string temp = dir.path("a=b c");
    std::filesystem::create_directories(temp);
    for (const char* name : {"TMP", "TEMP", "TMPDIR"}) basalt::platform::set_env(name, temp);
    who_may_ask(pack);
    if (argc > 1) {
        const std::string engine = argv[1];
        const Script script(dir);
        script.set("\"reply\":\"hello<|im_end|>\"");
        {
            const Running front(with_engine(dir, pack, engine));
            terminal(front, script);
            quoted_markup(front, script);
            asleep(front, script);
            queued(front, script);
            unread_parts(front);
        }
        controls(dir, pack, engine, script);
        too_long(dir, pack, engine, script);
        image_files(dir, engine, script, temp);
        mistral5(dir, engine, script);
    }
    ended_servers(dir);
    std::printf("%d failed\n", basalt::test::fails);
    return basalt::test::fails ? 1 : 0;
}
