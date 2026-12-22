// tests/front/server_test.cpp - the native front (include/basalt/front/server.hpp) over HTTP, on the tiny model:
//   front_server_test [front_mock_engine]
// who may ask what (the API key, the routes, another site's page) without an engine, and with the mock engine the
// request path itself.
#include "fixture.hpp"

#include "basalt/front/engine.hpp"
#include "basalt/front/vision.hpp"
#include "basalt/platform/process.hpp"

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

}  // namespace

int main(int argc, char** argv) {
    const basalt::test::Scratch dir("front-server-test");
    const std::string pack = basalt::test::tiny_pack(dir);
    if (pack.empty()) return 1;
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
        }
    }
    std::printf("%d failed\n", basalt::test::fails);
    return basalt::test::fails ? 1 : 0;
}
