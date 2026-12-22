// src/front/http.cpp - the native front's HTTP server (include/basalt/front/http.hpp).
#include "basalt/front/http.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
#define BAD_SOCK INVALID_SOCKET
#define CLOSE_SOCK closesocket
#define SEND_FLAGS 0
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
#define BAD_SOCK (-1)
#define CLOSE_SOCK close
#define SEND_FLAGS MSG_NOSIGNAL
#endif

namespace basalt::front::http {
namespace {

using Clock = std::chrono::steady_clock;

void net_init() {
#ifdef _WIN32
    static std::once_flag once;
    std::call_once(once, [] {
        WSADATA w;
        WSAStartup(MAKEWORD(2, 2), &w);
    });
#endif
}

std::string lower(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    return s;
}

std::string trim(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return std::string(s.substr(a, b - a));
}

// reads and writes alike: a client that stops reading a stream must not hold the server (serve/handler.py timeout)
void set_timeout(sock_t s, int seconds) {
#ifdef _WIN32
    const DWORD ms = (DWORD) seconds * 1000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char*) &ms, sizeof ms);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char*) &ms, sizeof ms);
#else
    timeval tv{seconds, 0};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#endif
}

// waits until a read of the socket would return at once (bytes, the end of the stream, an error); false at the timeout
bool wait_readable(sock_t s, int ms) {
#ifdef _WIN32
    fd_set set;
    FD_ZERO(&set);
    FD_SET(s, &set);
    timeval tv{ms / 1000, (ms % 1000) * 1000};
    return select(0, &set, nullptr, nullptr, &tv) != 0;
#else
    pollfd p{s, POLLIN, 0};
    const int r = poll(&p, 1, ms);
    return r > 0 || (r < 0 && errno != EINTR);
#endif
}

// a buffered reader over one connection; each part of a request has a time by which it must be whole (`until`), and no
// read waits longer than `stall_ms`
struct Reader {
    sock_t s;
    int stall_ms;
    std::string buf;   // read from the socket, consumed up to `at`
    size_t at = 0;
    Clock::time_point until{};

    size_t held() const { return buf.size() - at; }
    void within(int seconds) { until = Clock::now() + std::chrono::seconds(seconds); }
    // what the socket has now, at most `cap` bytes; 0 or less at the end of the stream, a timeout or an error
    int some(char* dst, size_t cap) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - Clock::now()).count();
        if (left <= 0 || !wait_readable(s, (int) std::min<long long>(left, stall_ms))) return 0;
        return (int) recv(s, dst, (int) cap, 0);
    }
    bool fill() {
        char tmp[16384];
        const int n = some(tmp, sizeof tmp);
        if (n <= 0) return false;
        buf.erase(0, at);
        at = 0;
        buf.append(tmp, (size_t) n);
        return true;
    }
    bool line(std::string& out, size_t cap) {   // up to CRLF (or LF)
        while (true) {
            const size_t nl = buf.find('\n', at);
            if (nl != std::string::npos) {
                out = buf.substr(at, nl - at);
                if (!out.empty() && out.back() == '\r') out.pop_back();
                at = nl + 1;
                return true;
            }
            if (held() > cap || !fill()) return false;
        }
    }
    // n more bytes onto `out`, which grows by what has arrived and not by what the client announced
    bool exact(std::string& out, size_t n) {
        const size_t have = std::min(n, held());
        out.append(buf, at, have);
        at += have;
        char tmp[16384];
        for (size_t left = n - have; left > 0;) {
            const int got = some(tmp, std::min(left, sizeof tmp));
            if (got <= 0) return false;
            out.append(tmp, (size_t) got);
            left -= (size_t) got;
        }
        return true;
    }
};

// a whole field as an unsigned number, digits only: no sign, no prefix, nothing after it. False on anything else;
// `over` when the digits are a number too large for size_t
bool parse_size(std::string_view s, int base, size_t& n, bool& over) {
    const auto r = std::from_chars(s.data(), s.data() + s.size(), n, base);
    over = r.ec == std::errc::result_out_of_range;
    return !s.empty() && r.ptr == s.data() + s.size() && (over || r.ec == std::errc());
}

// a request's body, by length or in chunks, at most `max` bytes; 0, or the status that refuses it
int read_body(Reader& rd, const Request& req, size_t max, std::string& body) {
    size_t n = 0;
    bool over = false;
    if (const std::string* te = req.header("transfer-encoding"); te && lower(*te).find("chunked") != std::string::npos) {
        std::string line;
        while (true) {
            if (!rd.line(line, 1024)) return 408;
            if (!parse_size(trim(std::string_view(line).substr(0, line.find(';'))), 16, n, over)) return 400;
            if (over || n > max - body.size()) return 413;
            if (n == 0) break;
            if (!rd.exact(body, n) || !rd.line(line, 16)) return 408;
            if (!line.empty()) return 400;
        }
        for (int fields = 0; rd.line(line, 8192); ++fields) {   // the trailer, dropped
            if (line.empty()) return 0;
            if (fields == 64) return 400;
        }
        return 408;
    }
    if (const std::string* cl = req.header("content-length")) {
        if (!parse_size(*cl, 10, n, over)) return 400;
        if (over || n > max) return 413;
        if (!rd.exact(body, n)) return 408;
    }
    return 0;
}

// ends this side of a connection
void end_sending(sock_t s) {
#ifdef _WIN32
    shutdown(s, SD_SEND);
#else
    shutdown(s, SHUT_WR);
#endif
}

// reads and drops what a refused client still sends, for a moment: closing on unread bytes resets the connection, and
// the client may then lose the answer
void drain(sock_t s, int ms) {
    const auto until = Clock::now() + std::chrono::milliseconds(ms);
    char tmp[16384];
    while (true) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(until - Clock::now()).count();
        if (left <= 0 || !wait_readable(s, (int) left) || recv(s, tmp, (int) sizeof tmp, 0) <= 0) return;
    }
}

// a connection the server has no room for, answered whatever it asks
void turn_away(sock_t s) {
    const char busy[] = "HTTP/1.1 503 Service Unavailable\r\nContent-Type: text/plain\r\nContent-Length: 21\r\nRetry-After: 1\r\n"
                        "Connection: close\r\n\r\ntoo many connections\n";
    ::send(s, busy, (int) sizeof busy - 1, SEND_FLAGS);
    end_sending(s);
    drain(s, 50);   // the accepting thread waits meanwhile
    CLOSE_SOCK(s);
}

}  // namespace

const char* reason(int status) {
    switch (status) {
    case 100: return "Continue";
    case 200: return "OK";
    case 201: return "Created";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 409: return "Conflict";
    case 413: return "Payload Too Large";
    case 415: return "Unsupported Media Type";
    case 422: return "Unprocessable Entity";
    case 429: return "Too Many Requests";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 502: return "Bad Gateway";
    case 503: return "Service Unavailable";
    case 504: return "Gateway Timeout";
    default: return "Status";
    }
}

std::string url_decode(std::string_view s, bool plus_space) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '+' && plus_space) out += ' ';
        else if (c == '%' && i + 2 < s.size() && std::isxdigit((unsigned char) s[i + 1]) && std::isxdigit((unsigned char) s[i + 2])) {
            out += (char) std::stoi(std::string(s.substr(i + 1, 2)), nullptr, 16);
            i += 2;
        } else out += c;
    }
    return out;
}

const std::string* Request::header(std::string_view name) const {
    for (const auto& h : headers)
        if (h.first == name) return &h.second;
    return nullptr;
}

std::string Request::query_param(std::string_view name) const {
    size_t i = 0;
    while (i <= query.size()) {
        size_t j = query.find('&', i);
        if (j == std::string::npos) j = query.size();
        const std::string_view part(query.data() + i, j - i);
        const size_t eq = part.find('=');
        if (url_decode(part.substr(0, eq), true) == name) return eq == std::string_view::npos ? "" : url_decode(part.substr(eq + 1), true);
        i = j + 1;
    }
    return {};
}

bool Response::write_all(std::string_view bytes) {
    if (broken_) return false;
    size_t done = 0;
    while (done < bytes.size()) {
        const int n = ::send((sock_t) sock_, bytes.data() + done, (int) std::min<size_t>(bytes.size() - done, 1 << 20), SEND_FLAGS);
        if (n <= 0) {
            broken_ = true;
            return false;
        }
        done += (size_t) n;
    }
    return true;
}

bool Response::write(std::string_view bytes) { return write_all(bytes); }

bool Response::send(int status, std::string_view content_type, std::string_view body, const Headers& extra) {
    if (sent_) return false;
    sent_ = true;
    status_ = status;
    std::string head = "HTTP/1.1 " + std::to_string(status) + " " + reason(status) + "\r\n";
    if (!content_type.empty()) head += "Content-Type: " + std::string(content_type) + "\r\n";
    head += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    if (close_) head += "Connection: close\r\n";
    for (const auto& [k, v] : extra) head += k + ": " + v + "\r\n";
    head += "\r\n";
    return write_all(head) && (head_only_ || write_all(body));
}

bool Response::sse_begin(const Headers& extra) {
    if (sent_) return false;
    sent_ = streaming_ = true;
    status_ = 200;
    std::string head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n"
                       "Connection: close\r\n";
    for (const auto& [k, v] : extra) head += k + ": " + v + "\r\n";
    head += "\r\n";
    return write_all(head);
}

bool Response::sse_data(std::string_view data, std::string_view event) {
    std::string out;
    if (!event.empty()) out += "event: " + std::string(event) + "\n";
    size_t i = 0;   // a multi-line payload as several data lines
    while (true) {
        const size_t nl = data.find('\n', i);
        out += "data: ";
        out += data.substr(i, nl == std::string_view::npos ? std::string_view::npos : nl - i);
        out += "\n";
        if (nl == std::string_view::npos) break;
        i = nl + 1;
    }
    out += "\n";
    return write_all(out);
}

bool Response::sse_comment(std::string_view text) { return write_all(": " + std::string(text) + "\n\n"); }

bool Response::client_gone() const {
    if (broken_) return true;
    const sock_t s = (sock_t) sock_;
    if (!wait_readable(s, 0)) return false;
    char c;
#ifdef _WIN32
    u_long nb = 1;
    ioctlsocket(s, FIONBIO, &nb);
    const int n = recv(s, &c, 1, MSG_PEEK);
    const int e = n < 0 ? WSAGetLastError() : 0;
    nb = 0;
    ioctlsocket(s, FIONBIO, &nb);
    return n == 0 || (n < 0 && e != WSAEWOULDBLOCK && e != WSAETIMEDOUT);
#else
    const int n = (int) recv(s, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK);
#endif
}

Server::Server() { net_init(); }

Server::~Server() {
    stop();
    for (int i = 0; i < 500 && active_.load() > 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));   // their threads use this object
    if (listen_ != -1) CLOSE_SOCK((sock_t) listen_);
}

bool Server::listen(const std::string& host, int port, std::string& err, const Limits& limits) {
    limits_ = limits;
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    const std::string h = host.size() > 2 && host.front() == '[' && host.back() == ']' ? host.substr(1, host.size() - 2) : host;
    if (getaddrinfo(h.empty() ? nullptr : h.c_str(), std::to_string(port).c_str(), &hints, &res) != 0 || !res) {
        err = "cannot resolve the host " + host;
        return false;
    }
    sock_t s = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (s == BAD_SOCK) {
        freeaddrinfo(res);
        err = "cannot open a socket";
        return false;
    }
    int one = 1;
#ifdef _WIN32
    setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char*) &one, sizeof one);
#else
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
#endif
    if (bind(s, res->ai_addr, (int) res->ai_addrlen) != 0) {
        freeaddrinfo(res);
        CLOSE_SOCK(s);
        err = "port " + std::to_string(port) + " on " + host + " is in use (or not available)";
        return false;
    }
    freeaddrinfo(res);
    if (::listen(s, 256) != 0) {
        CLOSE_SOCK(s);
        err = "cannot listen on port " + std::to_string(port);
        return false;
    }
    sockaddr_storage sa{};
    socklen_t len = sizeof sa;
    if (getsockname(s, (sockaddr*) &sa, &len) == 0)
        port_ = ntohs(sa.ss_family == AF_INET6 ? ((sockaddr_in6*) &sa)->sin6_port : ((sockaddr_in*) &sa)->sin_port);
    listen_ = (intptr_t) s;
    return true;
}

void Server::serve(Handler h, Gate gate) {
    handler_ = std::move(h);
    gate_ = std::move(gate);
    const sock_t ls = (sock_t) listen_;
    while (!stop_.load()) {
        if (!wait_readable(ls, 250)) continue;
        sockaddr_storage sa{};
        socklen_t len = sizeof sa;
        const sock_t c = accept(ls, (sockaddr*) &sa, &len);
        if (c == BAD_SOCK) {   // out of descriptors, or a client gone already: not at once again
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        if (active_.load() >= limits_.max_connections) {
            turn_away(c);
            continue;
        }
        char addr[INET6_ADDRSTRLEN] = {0};
        if (sa.ss_family == AF_INET6) inet_ntop(AF_INET6, &((sockaddr_in6*) &sa)->sin6_addr, addr, sizeof addr);
        else inet_ntop(AF_INET, &((sockaddr_in*) &sa)->sin_addr, addr, sizeof addr);
        int one = 1;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char*) &one, sizeof one);
        ++active_;
        try {
            std::thread([this, c, peer = std::string(addr)] {
                try {
                    connection((intptr_t) c, peer);
                } catch (const std::exception& e) {   // out of memory: this connection ends, not the server
                    log::error("basalt serve", "a connection from %s ended: %s", peer.c_str(), e.what());
                }
                CLOSE_SOCK(c);
                --active_;
            }).detach();
        } catch (const std::exception& e) {   // no thread to be had
            --active_;
            log::error("basalt serve", "no thread for a connection: %s", e.what());
            turn_away(c);
        }
    }
}

void Server::stop() { stop_.store(true); }

void Server::connection(intptr_t sock, std::string peer) {
    const sock_t s = (sock_t) sock;
    set_timeout(s, limits_.read_timeout_s);
    Reader rd{s, limits_.read_timeout_s * 1000};
    bool unread = false;   // the client may still be sending what this side will not read
    // a request this side ends the connection on, answered in plain text
    const auto refuse = [&](Response& res, int status, const char* text) {
        res.set_close(true);
        res.send(status, "text/plain", text);
        unread = true;
    };
    while (!stop_.load()) {
        rd.within(limits_.idle_timeout_s);
        while (rd.held() == 0 && !stop_.load() && Clock::now() < rd.until && !wait_readable(s, 250)) {   // the next request
        }
        if (rd.held() == 0 && (stop_.load() || !rd.fill())) break;   // none came
        rd.within(limits_.head_timeout_s);
        Request req;
        req.peer = peer;
        std::string line;
        bool head_ok = rd.line(line, limits_.max_head);
        while (head_ok && line.empty()) head_ok = rd.line(line, limits_.max_head);   // a stray CRLF between requests
        const size_t a = line.find(' '), b = line.rfind(' ');
        if (head_ok && (a == std::string::npos || b == a)) {
            Response res(sock);
            refuse(res, 400, "bad request line\n");
            break;
        }
        if (head_ok) {
            req.method = line.substr(0, a);
            req.target = line.substr(a + 1, b - a - 1);
            req.version = line.substr(b + 1);
        }
        Response res(sock, req.method == "HEAD");
        size_t head_bytes = head_ok ? line.size() : rd.held();
        while (head_ok) {
            std::string hl;
            head_ok = rd.line(hl, limits_.max_head);
            head_bytes += head_ok ? hl.size() : rd.held();
            head_ok = head_ok && head_bytes <= limits_.max_head;
            if (!head_ok || hl.empty()) break;
            const size_t colon = hl.find(':');
            if (colon == std::string::npos) continue;
            req.headers.emplace_back(lower(trim(hl.substr(0, colon))), trim(hl.substr(colon + 1)));
        }
        if (!head_ok) {
            const bool large = head_bytes > limits_.max_head;
            refuse(res, large ? 431 : 408, large ? "request head too large\n" : "request head incomplete\n");
            break;
        }
        const size_t q = req.target.find('?');
        req.path = url_decode(req.target.substr(0, q), false);
        if (q != std::string::npos) req.query = req.target.substr(q + 1);
        const std::string* conn = req.header("connection");
        const bool keep = req.version == "HTTP/1.1" ? !(conn && lower(*conn) == "close") : (conn && lower(*conn) == "keep-alive");
        res.set_close(true);
        if (gate_ && !gate_(req, res)) {   // answered from its head: the body is not read
            unread = true;
            break;
        }
        res.set_close(!keep);
        if (const std::string* ex = req.header("expect"); ex && lower(*ex) == "100-continue") {
            const char cont[] = "HTTP/1.1 100 Continue\r\n\r\n";
            ::send(s, cont, (int) sizeof cont - 1, SEND_FLAGS);
        }
        rd.within(limits_.body_timeout_s);
        const bool bare = req.method == "GET" || req.method == "HEAD" || req.method == "OPTIONS";   // no body to speak of
        if (const int status = read_body(rd, req, bare ? std::min(limits_.max_head, limits_.max_body) : limits_.max_body, req.body)) {
            refuse(res, status, status == 413 ? "request body too large\n" : status == 400 ? "malformed request body\n" : "request body incomplete\n");
            break;
        }
        try {
            handler_(req, res);
        } catch (const std::exception& e) {
            if (!res.sent()) res.send(500, "text/plain", std::string("internal error: ") + e.what() + "\n");
        }
        if (!res.sent()) res.send(500, "text/plain", "no answer\n");
        if (res.streaming() || !keep || res.client_gone()) break;
    }
    end_sending(s);
    if (unread) drain(s, 2000);
}

}  // namespace basalt::front::http
