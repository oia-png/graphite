// tests/front/recall_probe.cpp - which passages the server would write for each question (recall.hpp):
//   recall_probe TEXT.txt QUESTIONS.txt TOKENS [END_BYTE]   (one question a line)  ->  a line "a-b a-b ..." a question
//   recall_probe FOLDER QUESTIONS.jsonl TOKENS              (a library; {"id","question","answer","quote"} a line)
//     ->  a line "id found|missed MS" a question, then the share found, the index's build time and bytes
#include "basalt/front/recall.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>

namespace {
// runs of white space as one space, none at the ends
std::string spaced(const std::string& s) {
    std::string out;
    bool gap = false;
    for (const char c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            gap = !out.empty();
            continue;
        }
        if (gap) out += ' ';
        gap = false;
        out += c;
    }
    return out;
}

double ms(std::chrono::steady_clock::time_point a) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
}

int library(const char* dir, const std::string& questions, int tokens) {
    basalt::front::Recall r;
    basalt::front::Recall::Library l;
    std::string err;
    if (!r.load(dir, err, &l)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::istringstream qs(questions);
    int n = 0, found = 0;
    double sum = 0, most = 0;
    for (std::string line; std::getline(qs, line);) {
        if (spaced(line).empty()) continue;
        basalt::front::Json q;
        if (!basalt::front::Json::parse(line, q, err) || !q.is_object()) {
            std::fprintf(stderr, "question line %d: %s\n", n + 1, err.c_str());
            return 1;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const std::string pages = r.library(q.get_string("question"), tokens);
        const double took = ms(t0);
        const std::string quote = spaced(q.get_string("quote"));
        const bool hit = !quote.empty() && spaced(pages).find(quote) != std::string::npos;
        const basalt::front::Json* id = q.get("id");
        std::printf("%s %s %.2f\n", id ? (id->is_string() ? id->str() : id->dump()).c_str() : "?", hit ? "found" : "missed", took);
        ++n;
        found += hit;
        sum += took;
        most = took > most ? took : most;
    }
    std::printf("found %d of %d (%.1f%%), a search %.2f ms (the longest %.2f), %d tokens\n", found, n, n ? 100.0 * found / n : 0.0,
                n ? sum / n : 0.0, most, tokens);
    std::printf("index: %zu files, %zu bytes of text, %zu words, built in %.0f ms, %zu bytes of memory\n", l.files, l.bytes, l.words, l.ms,
                l.ram);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const auto read = [](const char* p) {
        std::ifstream f(p, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(f), {});
    };
    if (std::filesystem::is_directory(argv[1])) return library(argv[1], read(argv[2]), std::atoi(argv[3]));
    const std::string text = read(argv[1]);
    std::istringstream qs(read(argv[2]));
    const auto t0 = std::chrono::steady_clock::now();
    basalt::front::TextIndex x;
    x.add(text);
    const auto t1 = std::chrono::steady_clock::now();
    const size_t end = argc > 4 ? (size_t) std::atoll(argv[4]) : text.size();
    int n = 0;
    for (std::string q; std::getline(qs, q); ++n) {
        for (const auto& [a, b] : x.find(q, end, std::atoi(argv[3]))) std::printf("%zu-%zu ", a, b);
        std::printf("\n");
    }
    const auto t2 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "index %.0f ms, a question %.2f ms\n", std::chrono::duration<double, std::milli>(t1 - t0).count(),
                 std::chrono::duration<double, std::milli>(t2 - t1).count() / (n ? n : 1));
    return 0;
}
