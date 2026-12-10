// src/spec/markov_table.cpp - see include/basalt/spec/markov_table.hpp.
#include "basalt/spec/markov_table.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace basalt::spec {

namespace {

bool read_all(std::FILE* f, void* dst, size_t bytes) { return bytes == 0 || std::fread(dst, 1, bytes, f) == bytes; }

}  // namespace

bool MarkovTable::load(const std::string& path, std::string& err) {
    orders_.clear();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "cannot open " + path;
        return false;
    }
    char magic[4] = {};
    uint32_t version = 0, k = 0, vocab = 0;
    bool ok = read_all(f, magic, 4) && std::memcmp(magic, "BMKV", 4) == 0 && read_all(f, &version, 4) && version == 1 &&
              read_all(f, &k, 4) && k >= 1 && k <= 16 && read_all(f, &vocab, 4);
    for (uint32_t o = 1; ok && o <= k; ++o) {
        Order ord;
        ord.o = (int) o;
        uint64_t n = 0;
        ok = read_all(f, &n, 8) && n < (1ull << 31);
        if (!ok) break;
        ord.n = (size_t) n;
        ord.keys.resize(ord.n * o);
        ord.next.resize(ord.n);
        ord.share.resize(ord.n);
        ord.count.resize(ord.n);
        ok = read_all(f, ord.keys.data(), ord.keys.size() * 4) && read_all(f, ord.next.data(), ord.n * 4) &&
             read_all(f, ord.share.data(), ord.n * 4) && read_all(f, ord.count.data(), ord.n * 4);
        orders_.push_back(std::move(ord));
    }
    std::fclose(f);
    if (!ok) {
        orders_.clear();
        err = path + " is not a Markov table (version 1) or is cut short";
        return false;
    }
    vocab_ = (int) vocab;
    return true;
}

bool MarkovTable::next(const int32_t* ctx, int n, int32_t& tok, float& share, uint32_t min_count) const {
    for (int o = std::min(n, max_order()); o >= 1; --o) {
        const Order& ord = orders_[(size_t) o - 1];
        const int32_t* key = ctx + n - o;
        // binary search over the sorted contexts of o tokens
        size_t lo = 0, hi = ord.n;
        while (lo < hi) {
            const size_t mid = (lo + hi) / 2;
            const int32_t* k = ord.keys.data() + mid * (size_t) o;
            if (std::lexicographical_compare(k, k + o, key, key + o)) lo = mid + 1;
            else hi = mid;
        }
        if (lo < ord.n && std::equal(key, key + o, ord.keys.data() + lo * (size_t) o) && ord.count[lo] >= min_count) {
            tok = ord.next[lo];
            share = ord.share[lo];
            return true;
        }
    }
    return false;
}

int MarkovTable::propose(const int32_t* ctx, int n, int max_k, float stop, int32_t* out, float* chance,
                         uint32_t min_count) const {
    if (empty() || n <= 0 || max_k <= 0) return 0;
    const int K = max_order();
    std::vector<int32_t> c(ctx + std::max(0, n - K), ctx + n);
    int k = 0;
    while (k < max_k) {
        int32_t t = 0;
        float s = 0.0f;
        if (!next(c.data(), (int) c.size(), t, s, min_count)) break;
        out[k] = t;
        chance[k] = s;
        ++k;
        if (s < stop) break;
        c.push_back(t);
        if ((int) c.size() > K) c.erase(c.begin());
    }
    return k;
}

}  // namespace basalt::spec
