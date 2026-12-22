// include/basalt/front/http.hpp - the native front's HTTP server (docs/design/native-front.md): Winsock or BSD
// sockets, a thread a connection (at most Limits::max_connections), HTTP/1.1 with keep-alive for plain answers, a gate
// that may refuse a request before its body is read, request bodies by length or in chunks under a cap, server-sent
// events, and a probe for a client that went away mid-answer.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::front::http {

using Headers = std::vector<std::pair<std::string, std::string>>;

struct Request {
    std::string method, target, path, query, version;
    Headers headers;   ///< names in lower case
    std::string body;
    std::string peer;   ///< the client's address
    /// A header's value (the first of that name), or null.
    const std::string* header(std::string_view name) const;
    /// A query parameter's value (percent-decoded), or empty.
    std::string query_param(std::string_view name) const;
};

/// The answer to one request on its connection. Either one send(), or sse_begin() and events; a streamed answer
/// closes the connection when it ends.
class Response {
public:
    /// `head_only`: the answer to a HEAD request, its body counted but not sent.
    explicit Response(intptr_t sock, bool head_only = false) : sock_(sock), head_only_(head_only) {}
    /// A whole answer; false when the client is gone.
    bool send(int status, std::string_view content_type, std::string_view body, const Headers& extra = {});
    /// The head of a text/event-stream answer.
    bool sse_begin(const Headers& extra = {});
    /// One event: "data: <data>\n\n" (an `event:` line first when given).
    bool sse_data(std::string_view data, std::string_view event = {});
    /// A comment line (": text\n\n"), as a keep-alive.
    bool sse_comment(std::string_view text);
    /// Raw bytes after a head (a streamed body of another kind).
    bool write(std::string_view bytes);
    /// Whether the client closed its end (a read would see the end of the stream) or the connection failed.
    bool client_gone() const;
    bool sent() const { return sent_; }
    bool streaming() const { return streaming_; }
    int status() const { return status_; }
    /// Whether the connection ends after this answer (send() then says so in its head).
    void set_close(bool on) { close_ = on; }

private:
    bool write_all(std::string_view bytes);
    intptr_t sock_;
    bool head_only_ = false, close_ = false;
    bool sent_ = false, streaming_ = false, broken_ = false;
    int status_ = 0;
};

using Handler = std::function<void(const Request&, Response&)>;
/// Called with a request's head before its body is read: false when it answered the request (the connection then ends).
using Gate = std::function<bool(const Request&, Response&)>;

struct Limits {
    size_t max_body = (size_t) 256 << 20;   ///< a larger body is refused with 413
    size_t max_head = 64 << 10;             ///< request line and headers, and the body of a GET, HEAD or OPTIONS request
    int read_timeout_s = 60;                ///< a request that stalls this long gets 408
    int head_timeout_s = 30;                ///< the request line and headers arrive within this
    int body_timeout_s = 600;               ///< and the whole body within this
    int idle_timeout_s = 30;                ///< a connection waits this long for its (next) request
    int max_connections = 512;              ///< open connections; one more is answered 503
};

class Server {
public:
    Server();
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    /// Binds and listens; `host` is a name or an address (IPv4 or IPv6). False with `err` (a port in use says so).
    bool listen(const std::string& host, int port, std::string& err, const Limits& limits = {});
    /// Accepts until stop(): each connection on its own thread, its requests handed to `h` one at a time, each past
    /// `gate` first when there is one.
    void serve(Handler h, Gate gate = {});
    /// Stops accepting and wakes serve(); connections finish their current request.
    void stop();
    int port() const { return port_; }
    int active() const { return active_.load(); }

private:
    void connection(intptr_t sock, std::string peer);
    intptr_t listen_ = -1;
    int port_ = 0;
    Limits limits_;
    Handler handler_;
    Gate gate_;
    std::atomic<bool> stop_{false};
    std::atomic<int> active_{0};
};

/// The reason phrase of a status code.
const char* reason(int status);
/// Percent-decoding of a URL component ('+' as a space in a query).
std::string url_decode(std::string_view s, bool plus_space);

}  // namespace basalt::front::http
