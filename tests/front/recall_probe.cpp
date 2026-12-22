// tests/front/recall_probe.cpp - which passages of a text the server would read again for each question (recall.hpp):
//   recall_probe TEXT.txt QUESTIONS.txt TOKENS [END_BYTE]   (one question a line)  ->  a line "a-b a-b ..." a question
#include "basalt/front/recall.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const auto read = [](const char* p) {
        std::ifstream f(p, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(f), {});
    };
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
