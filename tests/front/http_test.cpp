// tests/front/http_test.cpp - the native front's HTTP server (include/basalt/front/http.hpp) against raw connections:
// bodies by length and in chunks and what is refused of them, the gate before a body, and the limits on time and number.
#include "fixture.hpp"

#include <atomic>
#include <memory>
#include <thread>

using namespace basalt::front;
using basalt::test::Answer;
using basalt::test::check;
using basalt::test::Client;
using basalt::test::request;

namespace {

// a server on a free port that answers every request with its method, path and body
struct Echo {
    std::unique_ptr<http::Server> server = std::make_unique<http::Server>();
    std::atomic<int> handled{0};
    std::thread thread;
    explicit Echo(const http::Limits& limits, http::Gate gate = {}) {
        std::string err;
        check(server->listen("127.0.0.1", 0, err, limits), "a server listens", err);
        thread = std::thread([this, gate] {
            server->serve([this](const http::Request& req, http::Response& res) {
                ++handled;
                res.send(200, "text/plain", req.method + " " + req.path + " " + req.body);
            }, gate);
        });
    }
    ~Echo() {
        server->stop();
        thread.join();
    }
    int port() const { return server->port(); }
    Answer ask(const std::string& bytes, double seconds = 20) const {
        Client c(port());
        c.send(bytes);
        return c.answer(seconds);
    }
};

std::string chunked(const std::string& chunks) { return "POST /x HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n" + chunks; }
std::string sized(const std::string& length, const std::string& body) {
    return "POST /x HTTP/1.1\r\nHost: localhost\r\nContent-Length: " + length + "\r\n\r\n" + body;
}

void bodies() {
    http::Limits limits;
    limits.max_body = 100;
    limits.read_timeout_s = 3;
    const Echo echo(limits);
    {
        Client c(echo.port());
        c.send(request("POST", "/a", "one") + request("POST", "/b", "two"));
        check(c.answer().body == "POST /a one" && c.answer().body == "POST /b two", "two requests on one connection");
    }
    check(echo.ask(chunked("5\r\nhello\r\n1;x=y\r\n!\r\n0\r\nTrailer: t\r\n\r\n")).body == "POST /x hello!", "a chunked body, an extension and a trailer");
    check(echo.ask(chunked("64\r\n" + std::string(100, 'a') + "\r\n0\r\n\r\n")).status == 200, "a chunked body as long as the cap");
    const int before = echo.handled;
    const auto refused = [&](const char* what, const std::string& bytes, int status) {
        const Answer a = echo.ask(bytes);
        check(a.status == status && a.head.find("Connection: close\r\n") != std::string::npos, what, std::to_string(a.status) + " " + a.body);
    };
    refused("a chunk past the cap", chunked("65\r\n" + std::string(101, 'a') + "\r\n0\r\n\r\n"), 413);
    refused("chunks past the cap together", chunked("60\r\n" + std::string(96, 'a') + "\r\n5\r\nhello\r\n0\r\n\r\n"), 413);
    refused("a chunk size that wraps the sum of the sizes", chunked("5\r\nhello\r\nFFFFFFFFFFFFFFFB\r\n"), 413);
    refused("a chunk size past 64 bits", chunked("5\r\nhello\r\n10000000000000005\r\nhello\r\n0\r\n\r\n"), 413);
    for (const char* size : {"-1", "+5", "0x5", "5 5", "zz", ""})
        refused((std::string("a chunk size of \"") + size + "\"").c_str(), chunked(std::string(size) + "\r\nhello\r\n0\r\n\r\n"), 400);
    refused("a chunk longer than its size", chunked("5\r\nhello!\r\n0\r\n\r\n"), 400);
    refused("a length past the cap", sized("101", ""), 413);
    refused("a length past 64 bits", sized("18446744073709551621", "hello"), 413);
    for (const char* length : {"-1", "+5", "5x", "0x5", "5 5"})
        refused((std::string("a length of \"") + length + "\"").c_str(), sized(length, "hello"), 400);
    refused("a body cut short", sized("10", "hello"), 408);
    refused("a request line of one word", "HELLO\r\n\r\n", 400);
    refused("a head past its cap", "GET /" + std::string(70000, 'a') + " HTTP/1.1\r\n\r\n", 431);
    refused("a GET with a large body", "GET /x HTTP/1.1\r\nHost: localhost\r\nContent-Length: 90000\r\n\r\n", 413);
    check(echo.handled == before, "none of them reached the handler");
    {
        Client c(echo.port());
        c.send(request("HEAD", "/h") + request("GET", "/g"));
        const Answer h = c.answer(20, false);
        check(h.status == 200 && c.answer().body == "GET /g ", "a HEAD is answered without a body");
    }
}

void gate() {
    http::Limits limits;
    const Echo echo(limits, [](const http::Request& req, http::Response& res) {
        if (req.header("x-key")) return true;
        res.send(401, "text/plain", "no key");
        return false;
    });
    const auto t0 = std::chrono::steady_clock::now();
    const Answer a = echo.ask("POST /x HTTP/1.1\r\nHost: localhost\r\nContent-Length: 200000000\r\nExpect: 100-continue\r\n\r\n");
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    check(a.status == 401 && a.body == "no key" && s < 10, "a refused request is answered before its body is sent", a.head + a.body);
    {
        Client c(echo.port());   // a client that sends its body without waiting for the answer still reads the answer
        c.send("POST /x HTTP/1.1\r\nHost: localhost\r\nContent-Length: 3000000\r\n\r\n");
        c.send(std::string(3000000, 'a'));
        const Answer b = c.answer();
        check(b.status == 401 && b.head.find("Connection: close\r\n") != std::string::npos, "and by a client that sent its body meanwhile", b.head);
    }
    check(echo.handled == 0, "neither reached the handler");
    {
        Client c(echo.port());
        c.send("POST /x HTTP/1.1\r\nHost: localhost\r\nX-Key: 1\r\nContent-Length: 5\r\nExpect: 100-continue\r\n\r\n");
        const std::string go = c.read(20, [](const std::string& got) { return got.find("\r\n\r\n") != std::string::npos; });
        c.send("hello");
        check(go == "HTTP/1.1 100 Continue\r\n\r\n" && c.answer().body == "POST /x hello", "one let through is told to go on", go);
    }
}

void limits_hold() {
    http::Limits limits;
    limits.max_connections = 2;
    limits.head_timeout_s = 1;
    limits.idle_timeout_s = 3;
    const Echo echo(limits);
    {
        Client a(echo.port()), b(echo.port());
        a.send(request("GET", "/a"));
        b.send(request("GET", "/b"));
        check(a.answer().status == 200 && b.answer().status == 200, "two connections of two");
        check(echo.ask(request("GET", "/c")).status == 503, "a third is answered 503");
        a.close();
        int status = 503;
        for (int i = 0; i < 50 && status != 200; ++i) {   // the server sees the close a moment later
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            status = echo.ask(request("GET", "/c")).status;
        }
        check(status == 200, "and served once one of the two is gone");
        check(b.ends(20), "a connection without a request is closed");
    }
    {
        Client c(echo.port());
        std::atomic<bool> done{false};
        std::thread slow([&] {   // a head that keeps coming, a header at a time
            c.send("GET / HTTP/1.1\r\n");
            for (int i = 0; i < 100 && !done; ++i) {
                c.send("X-" + std::to_string(i) + ": 1\r\n");
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
        const auto t0 = std::chrono::steady_clock::now();
        const Answer a = c.answer();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        done = true;
        slow.join();
        check(a.status == 408 && s < 8, "a head sent slowly is given up", std::to_string(a.status) + " after " + std::to_string(s) + " s");
    }
}

void ends_with_open_connections() {
    http::Limits limits;
    auto echo = std::make_unique<Echo>(limits);
    Client c(echo->port());
    c.send(request("GET", "/a"));
    check(c.answer().status == 200, "a connection is open");
    const auto t0 = std::chrono::steady_clock::now();
    echo.reset();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    check(s < 4 && c.ends(5), "the server ends without waiting out its idle time", std::to_string(s) + " s");
}

}  // namespace

int main() {
    bodies();
    gate();
    limits_hold();
    ends_with_open_connections();
    std::printf("%d failed\n", basalt::test::fails);
    return basalt::test::fails ? 1 : 0;
}
