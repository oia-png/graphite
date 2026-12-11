// front_companion: a GGUF's companion pack made by the native front (src/front/companion.cpp), for checks against the
// packs tools/convert/convert.py --companion made.
//   front_companion <gguf> [out]     out defaults to the cache path the server uses (printed)
#include "basalt/front/server.hpp"

#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: front_companion <gguf> [out]\n");
        return 2;
    }
    const std::string out = argc > 2 ? argv[2] : basalt::front::companion_path(argv[1]);
    std::printf("cache path: %s\n", basalt::front::companion_path(argv[1]).c_str());
    std::string err;
    if (!basalt::front::make_companion(argv[1], out, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    std::printf("wrote %s\n", out.c_str());
    return 0;
}
