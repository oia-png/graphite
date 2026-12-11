// tests/front/jinja_render.cpp - renders a chat template with the native front's Jinja (include/basalt/front/jinja.hpp)
// for the differential check against the Python front's /apply-template (experiments: front_diff.mjs).
//   front_jinja_render (--pack PACK.basalt | --gguf MODEL.gguf | --template FILE) --vars VARS.json
// VARS.json: the template's variables (messages, tools, add_generation_prompt, enable_thinking, bos_token, ...).
// The rendered text goes to stdout as bytes; errors to stderr with exit code 1.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/front/jinja.hpp"
#include "basalt/front/json.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {

bool slurp(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack, gguf, file, vars_path;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        if (k == "--pack") pack = argv[i + 1];
        else if (k == "--gguf") gguf = argv[i + 1];
        else if (k == "--template") file = argv[i + 1];
        else if (k == "--vars") vars_path = argv[i + 1];
    }
    std::string source, err;
    if (!pack.empty()) {
        basalt::core::ModelFile m;
        std::vector<uint8_t> bytes;
        if (!m.open(pack, err) || !m.read("tokenizer/chat_template.jinja", bytes, err)) {
            std::fprintf(stderr, "%s: %s\n", pack.c_str(), err.c_str());
            return 1;
        }
        source.assign(bytes.begin(), bytes.end());
    } else if (!gguf.empty()) {
        const basalt::GgufFile g(gguf);
        const basalt::MetaValue* t = g.get("tokenizer.chat_template");
        if (!t) {
            std::fprintf(stderr, "%s: no tokenizer.chat_template\n", gguf.c_str());
            return 1;
        }
        source = t->s;
    } else if (!file.empty() && !slurp(file, source)) {
        std::fprintf(stderr, "cannot read %s\n", file.c_str());
        return 1;
    }
    std::string vtext;
    basalt::front::Json vars = basalt::front::Json::object();
    if (!vars_path.empty() && (!slurp(vars_path, vtext) || !basalt::front::Json::parse(vtext, vars, err))) {
        std::fprintf(stderr, "%s: %s\n", vars_path.c_str(), err.c_str());
        return 1;
    }
    basalt::front::jinja::Template t;
    if (!t.parse(source, err)) {
        std::fprintf(stderr, "parse: %s\n", err.c_str());
        return 1;
    }
    std::string out;
    if (!t.render(vars, out, err)) {
        std::fprintf(stderr, "render: %s\n", err.c_str());
        return 1;
    }
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::fwrite(out.data(), 1, out.size(), stdout);
    return 0;
}
