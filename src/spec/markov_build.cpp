// src/spec/markov_build.cpp - a model's Markov table for drafting (include/basalt/spec/markov_table.hpp, the engine's
// --draft-table) from text the model wrote itself.
//
//     markov_build CORPUS.jsonl OUT.bmkv [--order 4] [--vocab N]
//
// CORPUS.jsonl: one JSON object per line with "ids", the token ids of one of the model's answers (its own tokenizer's).
// For every context of 1..order tokens the table keeps the next token seen most often after it (ties: the smallest id),
// that token's share of the context's followers and how often the context was seen. --vocab: the model's vocabulary
// rows, recorded for the engine to check (default: one past the largest id seen).
#include "basalt/front/json.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace {

struct Row {
    std::vector<int32_t> ctx;   // the context's tokens, oldest first
    int32_t next = 0;
    float share = 0.0f;
    uint32_t count = 0;
};

// The rows of one order: every (context, next) pair sorted, then each context's run counted.
std::vector<Row> build_order(const std::vector<std::vector<int32_t>>& seqs, int o) {
    std::vector<int32_t> flat;   // o + 1 tokens a pair: the context, then the token after it
    for (const auto& s : seqs)
        for (size_t i = (size_t) o - 1; i + 1 < s.size(); ++i) flat.insert(flat.end(), s.begin() + (ptrdiff_t) (i + 1 - o), s.begin() + (ptrdiff_t) (i + 2));
    const size_t w = (size_t) o + 1, n = flat.size() / w;
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), (size_t) 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
        return std::lexicographical_compare(flat.begin() + (ptrdiff_t) (a * w), flat.begin() + (ptrdiff_t) (a * w + w),
                                            flat.begin() + (ptrdiff_t) (b * w), flat.begin() + (ptrdiff_t) (b * w + w));
    });
    std::vector<Row> rows;
    for (size_t g = 0; g < n;) {
        const int32_t* ctx = &flat[idx[g] * w];
        size_t end = g;
        while (end < n && std::equal(ctx, ctx + o, &flat[idx[end] * w])) ++end;
        // within the context the followers come in ascending order: the first longest run is the smallest id of the most
        int32_t best = 0;
        size_t best_n = 0;
        for (size_t r = g; r < end;) {
            const int32_t t = flat[idx[r] * w + (size_t) o];
            size_t q = r;
            while (q < end && flat[idx[q] * w + (size_t) o] == t) ++q;
            if (q - r > best_n) {
                best = t;
                best_n = q - r;
            }
            r = q;
        }
        Row row;
        row.ctx.assign(ctx, ctx + o);
        row.next = best;
        row.share = (float) ((double) best_n / (double) (end - g));
        row.count = (uint32_t) (end - g);
        rows.push_back(std::move(row));
        g = end;
    }
    return rows;
}

template <typename T>
void put(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof v);
}

}  // namespace

int main(int argc, char** argv) {
    std::string corpus, out;
    int order = 4;
    int64_t vocab = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--order" && i + 1 < argc) order = std::atoi(argv[++i]);
        else if (a == "--vocab" && i + 1 < argc) vocab = std::atoll(argv[++i]);
        else if (corpus.empty()) corpus = a;
        else if (out.empty()) out = a;
        else {
            std::fprintf(stderr, "markov_build: unexpected %s\n", a.c_str());
            return 2;
        }
    }
    if (corpus.empty() || out.empty() || order < 1) {
        std::fprintf(stderr, "usage: markov_build CORPUS.jsonl OUT.bmkv [--order 4] [--vocab N]\n");
        return 2;
    }
    std::ifstream in(corpus, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "markov_build: cannot read %s\n", corpus.c_str());
        return 1;
    }
    std::vector<std::vector<int32_t>> seqs;
    std::string line, err;
    size_t tokens = 0, line_no = 0;
    int64_t top = -1;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        basalt::front::Json j;
        const basalt::front::Json* ids = nullptr;
        if (!basalt::front::Json::parse(line, j, err) || !j.is_object() || (ids = j.get("ids")) == nullptr || !ids->is_array()) {
            std::fprintf(stderr, "markov_build: %s line %zu: not an object with an \"ids\" list\n", corpus.c_str(), line_no);
            return 1;
        }
        std::vector<int32_t> s;
        for (const auto& t : ids->items()) {
            if (!t.is_number() || t.as_int() < 0) {
                std::fprintf(stderr, "markov_build: %s line %zu: a token id is not a number of 0 or more\n", corpus.c_str(), line_no);
                return 1;
            }
            s.push_back((int32_t) t.as_int());
            top = std::max<int64_t>(top, t.as_int());
        }
        tokens += s.size();
        seqs.push_back(std::move(s));
    }
    if (vocab <= 0) vocab = top + 1;
    std::ofstream f(out, std::ios::binary | std::ios::trunc);
    if (!f) {
        std::fprintf(stderr, "markov_build: cannot write %s\n", out.c_str());
        return 1;
    }
    f.write("BMKV", 4);
    put(f, (uint32_t) 1);
    put(f, (uint32_t) order);
    put(f, (uint32_t) vocab);
    std::string counts;
    for (int o = 1; o <= order; ++o) {
        const std::vector<Row> rows = build_order(seqs, o);
        put(f, (uint64_t) rows.size());
        for (const Row& r : rows) f.write(reinterpret_cast<const char*>(r.ctx.data()), (std::streamsize) (r.ctx.size() * sizeof(int32_t)));
        for (const Row& r : rows) put(f, r.next);
        for (const Row& r : rows) put(f, r.share);
        for (const Row& r : rows) put(f, r.count);
        counts += (o > 1 ? ", " : "") + std::to_string(rows.size());
    }
    f.close();
    if (!f) {
        std::fprintf(stderr, "markov_build: writing %s failed\n", out.c_str());
        return 1;
    }
    std::error_code ec;
    const double mib = (double) std::filesystem::file_size(out, ec) / 1048576.0;
    std::printf("%zu answers, %zu tokens -> %s: contexts per order %s, %.1f MiB\n", seqs.size(), tokens, out.c_str(), counts.c_str(), mib);
    return 0;
}
