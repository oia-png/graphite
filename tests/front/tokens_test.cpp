// tests/front/tokens_test.cpp - the native front's tokenizer (include/basalt/front/tokens.hpp) on the tiny model: every
// connection thread encodes with the one Vocab of the server, so many at once must get what one alone gets.
#include "fixture.hpp"

#include "basalt/front/tokens.hpp"

#include <atomic>
#include <random>
#include <thread>

using basalt::front::Vocab;
using basalt::test::check;

int main() {
    const basalt::test::Scratch dir("front-tokens-test");
    const std::string pack = basalt::test::tiny_pack(dir);
    if (pack.empty()) return 1;
    Vocab one, shared;   // `shared` has encoded nothing when the threads start: its memo and scratch are empty
    std::string err;
    check(one.load_pack(pack, err) && shared.load_pack(pack, err), "the tokenizer loads", err);
    std::vector<int32_t> ids;
    check(one.encode("hello<|im_end|>", true, ids, err) && ids.size() == 2 && one.decode(ids) == "hello<|im_end|>", "a merged word and a special token");

    constexpr int kThreads = 16, kTexts = 200;
    std::mt19937 rng(7);
    std::vector<std::string> texts;
    std::vector<std::vector<int32_t>> want;
    for (int i = 0; i < kThreads * kTexts; ++i) {
        static const char* const words[] = {"hello", "the", "hell", " an", " in", "banana", "\n", "<|im_end|>", "0123456789", "\xC3\xA9t\xC3\xA9"};
        std::string t;
        for (int w = 0; w < 60; ++w) t += words[rng() % 10] + std::string(1, (char) ('a' + rng() % 26));
        texts.push_back(t);
        one.encode(t, true, ids, err);
        want.push_back(ids);
    }
    std::atomic<int> wrong{0}, ready{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t)
        threads.emplace_back([&, t] {
            ++ready;
            while (ready < kThreads) std::this_thread::yield();
            for (int i = 0; i < kTexts; ++i) {
                const size_t k = (size_t) (t * kTexts + i);
                std::vector<int32_t> got;
                std::string e;
                const bool ok = i % 2 ? shared.encode(texts[k], true, got, e) : shared.encode_spans(texts[k], {}, got, e);
                if (!ok || got != want[k]) ++wrong;
            }
        });
    for (std::thread& t : threads) t.join();
    check(wrong == 0, "many threads at once get what one alone gets", std::to_string(wrong) + " texts differ");
    std::printf("%d failed\n", basalt::test::fails);
    return basalt::test::fails ? 1 : 0;
}
