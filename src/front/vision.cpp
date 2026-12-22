// src/front/vision.cpp - images in the native front (include/basalt/front/vision.hpp).
#include "basalt/front/vision.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/shared_memory.hpp"
#include "basalt/platform/system.hpp"

#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>

namespace basalt::front {
namespace {

namespace fs = std::filesystem;

// ---- SHA-256 (FIPS 180-4)
const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
    0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
    0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
    0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
    0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

void sha256_block(uint32_t h[8], const unsigned char* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = (uint32_t) p[4 * i] << 24 | (uint32_t) p[4 * i + 1] << 16 | (uint32_t) p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + w[i];
        const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

std::string random_tag() {
    static std::mt19937_64 rng(std::random_device{}());
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    char b[24];
    std::snprintf(b, sizeof b, "%012llx", (unsigned long long) (rng() & 0xFFFFFFFFFFFFull));
    return b;
}

bool write_file(const std::string& path, const std::string& data) {
    std::ofstream f(path, std::ios::binary);
    f.write(data.data(), (std::streamsize) data.size());
    return (bool) f;
}

// a regular file of at most 64 MiB (a device or a FIFO would hang the reader; serve/engine/image_source.py)
bool read_file(const std::string& path, std::string& data) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || std::filesystem::file_size(path, ec) > ((uintmax_t) 64 << 20) || ec) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    data = ss.str();
    return true;
}

// a Vision's folder in the temp folder: this and a random_tag; in it the file that names its process
const std::string kFolder = "graphite-vision-";
const char* const kOwner = "owner";

bool is_folder_name(const fs::path& name) {   // by its native characters: the temp folder may hold names that no string here can
    const auto& s = name.native();
    if (s.size() != kFolder.size() + 12) return false;
    for (size_t i = 0; i < s.size(); ++i) {
        const auto c = s[i];
        if (i < kFolder.size() ? c != (fs::path::value_type) kFolder[i] : !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

// whether `p` is one of these itself, not a link to one
bool is_itself(const fs::path& p, fs::file_type type) {
    std::error_code ec;
    return fs::symlink_status(p, ec).type() == type;
}

// a format the engine's decoder reads (stb_image: JPEG, PNG, BMP, GIF)
const char* native_format(const std::string& d) {
    if (d.size() >= 3 && (unsigned char) d[0] == 0xFF && (unsigned char) d[1] == 0xD8 && (unsigned char) d[2] == 0xFF) return "jpeg";
    if (d.compare(0, 8, "\x89PNG\r\n\x1a\n") == 0) return "png";
    if (d.compare(0, 2, "BM") == 0) return "bmp";
    if (d.compare(0, 6, "GIF87a") == 0 || d.compare(0, 6, "GIF89a") == 0) return "gif";
    return nullptr;
}

}  // namespace

std::string sha256_hex(const std::string& data) {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    size_t i = 0;
    for (; i + 64 <= data.size(); i += 64) sha256_block(h, (const unsigned char*) data.data() + i);
    unsigned char tail[128] = {0};
    const size_t rest = data.size() - i;
    std::memcpy(tail, data.data() + i, rest);
    tail[rest] = 0x80;
    const size_t blocks = rest + 9 > 64 ? 2 : 1;
    const uint64_t bits = (uint64_t) data.size() * 8;
    for (int k = 0; k < 8; ++k) tail[blocks * 64 - 1 - k] = (unsigned char) (bits >> (8 * k));
    for (size_t b = 0; b < blocks; ++b) sha256_block(h, tail + 64 * b);
    char out[65];
    for (int k = 0; k < 8; ++k) std::snprintf(out + 8 * k, 9, "%08x", h[k]);
    return std::string(out, 64);
}

bool base64_decode(const std::string& in, std::string& out) {
    out.clear();
    uint32_t acc = 0;
    int bits = 0;
    for (const char c : in) {
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+' || c == '-') v = 62;
        else if (c == '/' || c == '_') v = 63;
        else if (c == '=' || c == '\n' || c == '\r' || c == ' ' || c == '\t') continue;
        else return false;
        acc = acc << 6 | (uint32_t) v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += (char) ((acc >> bits) & 0xFF);
        }
    }
    return true;
}

size_t remove_ended_image_folders(const std::string& temp) {
    std::error_code ec;
    std::vector<fs::path> found;
    for (fs::directory_iterator it(temp, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end; it.increment(ec))
        if (is_folder_name(it->path().filename())) found.push_back(it->path());
    size_t removed = 0;
    for (const fs::path& folder : found) {
        if (!is_itself(folder, fs::file_type::directory)) continue;
        std::vector<fs::path> files;
        bool owned = false, only_ours = true;
        for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
            const fs::path &p = it->path(), end_of = p.extension();
            const bool owner = p.filename() == kOwner;
            if (!is_itself(p, fs::file_type::regular) || !(owner || end_of == ".img" || end_of == ".part" || end_of == ".sve")) only_ours = false;
            else if (owner) owned = true;
            else files.push_back(p);
        }
        if (ec || !owned || !only_ours) continue;
        const std::string owner = (folder / kOwner).string();
        int64_t pid = 0;   // (Windows does not even let a locked file be read)
        if (!(std::ifstream(owner) >> pid) || pid <= 0) continue;
        // its own number is an earlier process's too: a container's server has the same one after a restart
        if (pid != platform::process_id() && platform::SharedMemoryRegion::pid_alive((uint64_t) pid)) continue;
        platform::FileLock lock;
        if (!platform::try_lock_file(owner, lock)) continue;   // it lives where its number means nothing here (another container)
        bool gone = true;
        for (const fs::path& p : files) gone = fs::remove(p, ec) && gone;
        platform::unlock_file(lock);
        if (gone && fs::remove(owner, ec) && fs::remove(folder, ec)) ++removed;   // each a file or an empty folder: nothing is followed
    }
    return removed;
}

Vision::Vision(uint64_t cache_bytes) : cache_bytes_(cache_bytes) {
    std::error_code ec;
    const fs::path temp = fs::temp_directory_path(ec), d = temp / (kFolder + random_tag());
    if (!ec)
        if (const size_t n = remove_ended_image_folders(temp.string()); n > 0)
            log::info("basalt serve", "removed the image files of %zu servers that ended without doing it", n);
    fs::create_directories(d, ec);
    dir_ = d.string();
    const std::string owner = (d / kOwner).string();
    if (write_file(owner, std::to_string(platform::process_id()) + "\n")) platform::try_lock_file(owner, owner_);
}

Vision::~Vision() {
    std::error_code ec;
    platform::unlock_file(owner_);
    fs::remove_all(dir_, ec);
}

bool Vision::read(const Json& part, std::string& bytes, std::string& err, bool local) {
    // the source as a data: URL, an http(s) URL or a local path (OpenAI, Responses and Anthropic shapes)
    std::string src;
    const std::string type = part.get_string("type");
    if (const Json* iu = part.get("image_url")) src = iu->is_string() ? iu->str() : iu->get_string("url");
    else if (const Json* s = part.get("source"); s && s->is_object()) {
        const std::string st = s->get_string("type");
        if (st == "base64") src = "data:" + s->get_string("media_type", "image/png") + ";base64," + s->get_string("data");
        else src = s->get_string("url", s->get_string("path"));
    } else if (const Json* im = part.get("image"); im && im->is_string()) src = im->str();
    else if (const Json* u = part.get("url"); u && u->is_string()) src = u->str();
    if (src.empty()) {
        err = "an image part without a source";
        return false;
    }
    if (src.rfind("data:", 0) == 0) {
        const size_t at = src.find(";base64,");
        if (at == std::string::npos || !base64_decode(src.substr(at + 8), bytes)) {
            err = "the image's data: URL is not base64";
            return false;
        }
    } else if (src.rfind("http://", 0) == 0 || src.rfind("https://", 0) == 0) {
        err = "images by http(s) URL are not read by the native front yet; send the image as a data: URL";
        return false;
    } else {
        if (!local) {   // a remote client names no file of this machine (serve/engine/image_source.py)
            err = "an image must be a data: URL; a local file path is read only for requests from this machine";
            return false;
        }
        std::string path = src.rfind("file://", 0) == 0 ? src.substr(7) : src;
        if (path.size() > 2 && path[0] == '/' && path[2] == ':') path = path.substr(1);   // file:///C:/...
        if (!read_file(path, bytes)) {
            err = "cannot read the image " + path;
            return false;
        }
    }
    if (bytes.size() > ((size_t) 64 << 20)) {
        err = "the image is larger than 64 MiB";
        return false;
    }
    if (!native_format(bytes)) {
        err = "this image format is not read by the native front yet (JPEG, PNG, BMP and GIF are)";
        return false;
    }
    return true;
}

void Vision::evict(const std::vector<std::string>& keep) {
    uint64_t held = 0;
    for (const auto& [key, e] : cache_) held += e.bytes;
    while (held > cache_bytes_) {
        auto oldest = cache_.end();
        for (auto it = cache_.begin(); it != cache_.end(); ++it)
            if (std::find(keep.begin(), keep.end(), it->first) == keep.end() && (oldest == cache_.end() || it->second.used < oldest->second.used)) oldest = it;
        if (oldest == cache_.end()) return;
        std::error_code ec;
        fs::remove(oldest->second.path, ec);
        held -= oldest->second.bytes;
        cache_.erase(oldest);
    }
}

bool Vision::encode(Engine& engine, const std::vector<std::string>& images, std::string& path, std::vector<int64_t>& counts,
                    std::string& err, bool& request_fault) {
    request_fault = false;
    counts.clear();
    std::vector<std::string> keys;
    std::vector<std::pair<std::string, std::string>> jobs;   // image file, part file
    std::vector<std::string> todo;
    std::lock_guard<std::mutex> lk(mu_);
    for (const std::string& img : images) {
        const std::string key = sha256_hex(img).substr(0, 32);
        keys.push_back(key);
        const auto it = cache_.find(key);
        std::error_code ec;
        if (it != cache_.end() && fs::exists(it->second.path, ec)) continue;
        if (std::find(todo.begin(), todo.end(), key) != todo.end()) continue;
        const std::string tag = random_tag();
        const std::string in = (fs::path(dir_) / (key + "-" + tag + ".img")).string();
        const std::string out = (fs::path(dir_) / (key + "-" + tag + ".part")).string();
        todo.push_back(key);
        jobs.emplace_back(in, out);
        if (write_file(in, img)) continue;
        for (const auto& job : jobs) fs::remove(job.first, ec);
        err = "cannot write the image for the encoder";
        return false;
    }
    if (!jobs.empty()) {
        std::vector<int64_t> n;
        const bool ok = engine.encode_images(jobs, n, err, request_fault);
        for (size_t k = 0; k < jobs.size(); ++k) {
            std::error_code ec;
            fs::remove(jobs[k].first, ec);
            if (ok) {
                const std::string fin = (fs::path(dir_) / (todo[k] + ".sve")).string();
                fs::rename(jobs[k].second, fin, ec);
                const uintmax_t size = fs::file_size(fin, ec);
                cache_[todo[k]] = Entry{fin, n[k], ec ? 0 : (uint64_t) size, 0};
            } else {
                fs::remove(jobs[k].second, ec);
            }
        }
        if (!ok) return false;
    }
    // the request's file: every image's rows in prompt order
    path = (fs::path(dir_) / ("req-" + random_tag() + ".sve")).string();
    std::ofstream f(path, std::ios::binary);
    for (const std::string& key : keys) {
        Entry& e = cache_[key];
        e.used = ++uses_;
        std::string blob;
        if (!read_file(e.path, blob)) {
            err = "an encoded image's file is gone";
            return false;
        }
        f.write(blob.data(), (std::streamsize) blob.size());
        counts.push_back(e.tokens);
    }
    f.close();
    if (!f) {
        err = "cannot write the request's embeddings";
        return false;
    }
    evict(keys);
    return true;
}

}  // namespace basalt::front
