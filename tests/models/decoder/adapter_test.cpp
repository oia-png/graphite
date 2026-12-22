// The Llama-like decoders' adapter without a GPU: a draft model is taken only with the target's vocabulary, all of it
// compared, and a far tier is refused beside several slots.
#include "models/decoder/draft_vocab.hpp"

#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"
#include "gguf_fixture.hpp"

#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::qwen3 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    std::printf("%-90s %s\n", what, ok ? "ok" : "FAIL");
    fails += !ok;
}
}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "basalt_decoder_adapter_test";
    fs::create_directories(dir);
    // a vocabulary of n tokens whose tokens from `from` on have another prefix
    const auto file = [&](const char* name, int n, int from) {
        std::vector<std::string> t;
        for (int i = 0; i < n; ++i) t.push_back((i < from ? "t" : "u") + std::to_string(i));
        const fs::path p = dir / name;
        fixture::write(p, {fixture::str("general.architecture", "qwen3"), fixture::strarr("tokenizer.ggml.tokens", t)},
                       {{"x", {32}, 0, 1}});
        return p.string();
    };
    using basalt::GgufFile;
    using basalt::models::decoder::draft_vocab_refusal;
    {
        const GgufFile target(file("target.gguf", 1000, 1000)), same(file("same.gguf", 1000, 1000)), late(file("late.gguf", 1000, 400)),
            shorter(file("shorter.gguf", 900, 900)), longer(file("longer.gguf", 1100, 1100)), other(file("other.gguf", 900, 64));
        check(draft_vocab_refusal(same, target).empty(), "the same vocabulary is taken");
        const std::string why = draft_vocab_refusal(late, target);
        check(why.find("another vocabulary") != std::string::npos && why.find("token 400 ") != std::string::npos,
              "a vocabulary that parts late is refused, and the first token that differs named");
        check(!draft_vocab_refusal(other, target).empty(), "one whose first 64 tokens alone are the same is refused");
        check(draft_vocab_refusal(shorter, target).empty() && draft_vocab_refusal(longer, target).empty(),
              "the same tokens with fewer or more rows after them are taken");
        fixture::write(dir / "none.gguf", {fixture::str("general.architecture", "qwen3")}, {{"x", {32}, 0, 1}});
        const GgufFile none((dir / "none.gguf").string());
        check(!draft_vocab_refusal(none, target).empty() && !draft_vocab_refusal(target, none).empty(), "a file without a vocabulary is refused");
    }
    {
        const auto a = basalt::models::qwen3::make_adapter();
        const auto code = [&](int window, int running) {
            const auto o = a->make_options();
            o->kv_window = window;
            o->max_running = running;
            return a->finish_flags(*o).value_or(0);
        };
        check(code(4096, 0) == 0 && code(4096, 1) == 0 && code(0, 4) == 0, "a far tier alone and several slots alone start");
        check(code(4096, 2) == 2, "a far tier with two slots is refused");
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf(fails == 0 ? "decoder_adapter_test: ok\n" : "decoder_adapter_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
