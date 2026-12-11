// src/front/http.cpp - the native front's HTTP server (include/basalt/front/http.hpp).
#include "basalt/front/http.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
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

// waits until the socket is readable; false at the timeout
bool wait_readable(sock_t s, int ms) {
#ifdef _WIN32
    fd_set set;
    FD_ZERO(&set);
    FD_SET(s, &set);
    timeval tv{ms / 1000, (ms % 1000) * 1000};
    return select(0, &set, nullptr, nullptr, &tv) > 0;
#else
    pollfd p{s, POLLIN, 0};
    return poll(&p, 1, ms) > 0;
#endif
}

// a buffered reader over one connection
struct Reader {
    sock_t s;
    std::string buf;
    // more bytes into buf; false at the end of the stream, a timeout or an error
    bool fill() {
        char tmp[16384];
        const int n = recv(s, tmp, (int) sizeof tmp, 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t) n);
        return true;
    }
    bool line(std::string& out, size_t cap) {   // up to CRLF (or LF)
        while (true) {
            const size_t nl = buf.find('\n');
            if (nl != std::string::npos) {
                out = buf.substr(0, nl);
                if (!out.empty() && out.back() == '\r') out.pop_back();
                buf.erase(0, nl + 1);
                return true;
            }
            if (buf.size() > cap || !fill()) return false;
        }
    }
    bool exact(std::string& out, size_t n) {
        while (buf.size() < n)
            if (!fill()) return false;
        out.append(buf, 0, n);
        buf.erase(0, n);
        return true;
    }
};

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
    for (const auto& [k, v] : extra) head += k + ": " + v + "\r\n";
    head += "\r\n";
    return write_all(head) && write_all(body);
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

void Server::serve(Handler h) {
    handler_ = std::move(h);
    const sock_t ls = (sock_t) listen_;
    while (!stop_.load()) {
        if (!wait_readable(ls, 250)) continue;
        sockaddr_storage sa{};
        socklen_t len = sizeof sa;
        const sock_t c = accept(ls, (sockaddr*) &sa, &len);
        if (c == BAD_SOCK) continue;
        char addr[INET6_ADDRSTRLEN] = {0};
        if (sa.ss_family == AF_INET6) inet_ntop(AF_INET6, &((sockaddr_in6*) &sa)->sin6_addr, addr, sizeof addr);
        else inet_ntop(AF_INET, &((sockaddr_in*) &sa)->sin_addr, addr, sizeof addr);
        int one = 1;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char*) &one, sizeof one);
        ++active_;
        std::thread([this, c, peer = std::string(addr)] {
            connection((intptr_t) c, peer);
            --active_;
        }).detach();
    }
}

void Server::stop() { stop_.store(true); }

void Server::connection(intptr_t sock, std::string peer) {
    const sock_t s = (sock_t) sock;
    Reader rd{s, {}};
    bool first = true;
    while (!stop_.load()) {
        set_timeout(s, first ? limits_.read_timeout_s : limits_.idle_timeout_s);
        Request req;
        req.peer = peer;
        Response res(sock);
        std::string line;
        if (!rd.line(line, limits_.max_head)) {
            if (rd.buf.size() > limits_.max_head) res.send(431, "text/plain", "request head too large\n", {{"Connection", "close"}});
            break;
        }
        if (line.empty()) continue;   // a stray CRLF between requests
        first = false;
        set_timeout(s, limits_.read_timeout_s);
        const size_t a = line.find(' '), b = line.rfind(' ');
        if (a == std::string::npos || b == a) {
            res.send(400, "text/plain", "bad request line\n", {{"Connection", "close"}});
            break;
        }
        req.method = line.substr(0, a);
        req.target = line.substr(a + 1, b - a - 1);
        req.version = line.substr(b + 1);
        size_t head_bytes = line.size();
        bool head_ok = true;
        while (true) {
            std::string hl;
            if (!rd.line(hl, limits_.max_head)) {
                head_ok = false;
                break;
            }
            if (hl.empty()) break;
            head_bytes += hl.size();
            if (head_bytes > limits_.max_head) {
                head_ok = false;
                break;
            }
            const size_t colon = hl.find(':');
            if (colon == std::string::npos) continue;
            req.headers.emplace_back(lower(trim(hl.substr(0, colon))), trim(hl.substr(colon + 1)));
        }
        if (!head_ok) {
            res.send(head_bytes > limits_.max_head ? 431 : 408, "text/plain", "bad request head\n", {{"Connection", "close"}});
            break;
        }
        const size_t q = req.target.find('?');
        req.path = url_decode(req.target.substr(0, q), false);
        if (q != std::string::npos) req.query = req.target.substr(q + 1);
        if (const std::string* ex = req.header("expect"); ex && lower(*ex) == "100-continue") {
            const char cont[] = "HTTP/1.1 100 Continue\r\n\r\n";
            ::send(s, cont, (int) sizeof cont - 1, SEND_FLAGS);
        }
        // the body
        bool body_ok = true;
        int body_status = 400;
        if (const std::string* te = req.header("transfer-encoding"); te && lower(*te).find("chunked") != std::string::npos) {
            while (true) {
                std::string sz;
                if (!rd.line(sz, 1024)) {
                    body_ok = false;
                    body_status = 408;
                    break;
                }
                const size_t n = (size_t) std::strtoull(sz.c_str(), nullptr, 16);
                if (n == 0) {
                    std::string trailer;
                    while (rd.line(trailer, limits_.max_head) && !trailer.empty()) {
                    }
                    break;
                }
                if (req.body.size() + n > limits_.max_body) {
                    body_ok = false;
                    body_status = 413;
                    break;
                }
                std::string crlf;
                if (!rd.exact(req.body, n) || !rd.line(crlf, 16)) {
                    body_ok = false;
                    body_status = 408;
                    break;
                }
            }
        } else if (const std::string* cl = req.header("content-length")) {
            const unsigned long long n = std::strtoull(cl->c_str(), nullptr, 10);
            if (n > limits_.max_body) {
                body_ok = false;
                body_status = 413;
            } else if (n > 0 && !rd.exact(req.body, (size_t) n)) {
                body_ok = false;
                body_status = 408;
            }
        }
        if (!body_ok) {
            res.send(body_status, "text/plain", body_status == 413 ? "request body too large\n" : "request body incomplete\n",
                     {{"Connection", "close"}});
            break;
        }
        const std::string* conn = req.header("connection");
        const bool keep = req.version == "HTTP/1.1" ? !(conn && lower(*conn) == "close") : (conn && lower(*conn) == "keep-alive");
        try {
            handler_(req, res);
        } catch (const std::exception& e) {
            if (!res.sent()) res.send(500, "text/plain", std::string("internal error: ") + e.what() + "\n");
        }
        if (!res.sent()) res.send(500, "text/plain", "no answer\n");
        if (res.streaming() || !keep || res.client_gone()) break;
    }
#ifdef _WIN32
    shutdown(s, SD_SEND);
#else
    shutdown(s, SHUT_WR);
#endif
    CLOSE_SOCK(s);
}

}  // namespace basalt::front::http
