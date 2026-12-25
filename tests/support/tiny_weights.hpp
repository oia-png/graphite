// tests/support/tiny_weights.hpp - random weights for a small pack (tiny_pack.hpp): tensors in the plain float types and in the
// formats ggml's reference quantizers write, and the routed experts with the text that lists them.
#pragma once

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "support/tiny_pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::testing {

inline constexpr uint32_t kTinyF32 = 0, kTinyF16 = 1, kTinyBF16 = 30;   ///< the ids of the types ggml.h leaves out

/// `rows` x `cols` random values, `scale` at most, in the bytes of `type`: F32, F16, BF16 or a format ggml writes (Q8_0, Q4_K,
/// MXFP4, NVFP4, MXFP8, ...). The rows are not equally large, so one taken for another shows.
inline std::vector<uint8_t> tiny_matrix(uint32_t type, int64_t rows, int64_t cols, float scale, uint32_t seed) {
    const bool plain = type == kTinyF32 || type == kTinyF16 || type == kTinyBF16;
    const size_t row = plain ? (size_t) cols * (type == kTinyF32 ? 4 : 2) : ggml_row_size((ggml_type) type, cols);
    std::vector<uint8_t> out((size_t) rows * row);
    std::vector<float> w((size_t) cols);
    uint32_t r = seed * 2654435761u + 1u;
    const auto next = [&r] {   // xorshift
        r ^= r << 13;
        r ^= r >> 17;
        r ^= r << 5;
        return r;
    };
    if (r == 0) r = 1;
    for (int64_t i = 0; i < rows; ++i) {
        const float s = scale * (0.4f + 0.6f * (float) (next() & 0xffu) / 255.0f);
        for (float& v : w) {
            const uint32_t u = next();
            v = s * ((float) (u & 0xffffu) + (float) (u >> 16) - 65535.0f) / 65535.0f;
        }
        uint8_t* dst = out.data() + (size_t) i * row;
        if (type == kTinyF32) {
            std::memcpy(dst, w.data(), row);
        } else if (plain) {
            for (int64_t c = 0; c < cols; ++c) {
                uint32_t bits;
                std::memcpy(&bits, &w[(size_t) c], sizeof bits);
                const uint16_t h = type == kTinyBF16 ? (uint16_t) (bits >> 16) : ggml_fp32_to_fp16(w[(size_t) c]);
                std::memcpy(dst + (size_t) c * 2, &h, sizeof h);
            }
        } else if (ggml_quantize_chunk((ggml_type) type, w.data(), dst, 0, 1, cols) != row) {
            std::fprintf(stderr, "tiny_matrix: ggml does not write type %u\n", type);
            std::abort();
        }
    }
    return out;
}

/// A tensor of `shape` (the row's length first or last, as the model's reader has it: `cols` says which) with random values.
inline void tiny_tensor(TinyPack& p, const std::string& name, uint32_t type, std::vector<uint64_t> shape, int64_t cols,
                        float scale = 0.02f, uint32_t seed = 0) {
    uint64_t n = 1;
    for (const uint64_t d : shape) n *= d;
    for (const char c : name) seed = seed * 31u + (uint8_t) c;
    p.tensor(name, type, std::move(shape), tiny_matrix(type, (int64_t) n / cols, cols, scale, seed));
}

/// The routed experts of one layer: its number in the pack, the formats of gate and up and of down, the widths.
struct TinyExperts {
    int layer = 0;
    int gu_type = GGML_TYPE_Q8_0, d_type = GGML_TYPE_Q8_0;
    int64_t n_embd = 0, n_ff = 0;
};

/// Puts `n_expert` random experts a layer into the pack: its sections "experts" and "experts.layout". Every expert is another
/// one: the rows of a few random ones, turned by its number. False (printed) where the formats and widths do not go together.
inline bool tiny_experts(TinyPack& p, int n_expert, const std::vector<TinyExperts>& layers, float scale = 0.02f) {
    struct Layer {
        kernels::cpu::NativeFmt f;
        uint64_t off = 0;
        std::vector<std::vector<uint8_t>> seeds;
    };
    struct Made {   // the expert built last: a piece of the section may end inside one
        size_t layer = SIZE_MAX;
        uint64_t expert = 0;
        std::vector<uint8_t> bytes;
    };
    const auto all = std::make_shared<std::vector<Layer>>();
    const auto last = std::make_shared<Made>();
    std::string text = "# experts v3 (n_expert " + std::to_string(n_expert) + ")\n";
    uint64_t end = 0;
    for (const TinyExperts& x : layers) {
        Layer l;
        std::string err;
        if (!kernels::cpu::native_fmt(x.gu_type, x.d_type, x.n_embd, x.n_ff, l.f, err)) {
            std::fprintf(stderr, "tiny_experts: layer %d: %s\n", x.layer, err.c_str());
            return false;
        }
        for (uint32_t s = 0; s < 3; ++s) {
            std::vector<uint8_t> b(l.f.bytes, 0);
            const auto put = [&](size_t off, int type, int64_t rows, int64_t cols, float size) {
                const std::vector<uint8_t> m = tiny_matrix((uint32_t) type, rows, cols, size, 1000u * (uint32_t) x.layer + 10u * s + (uint32_t) (off != 0));
                std::memcpy(b.data() + off, m.data(), m.size());
            };
            // NVFP4 keeps its codes near one and the size in the three scales at the end
            const bool gu_scaled = x.gu_type == GGML_TYPE_NVFP4, d_scaled = x.d_type == GGML_TYPE_NVFP4;
            put(0, x.gu_type, 2 * x.n_ff, x.n_embd, gu_scaled ? 1.0f : scale);
            put(l.f.down_off, x.d_type, x.n_embd, l.f.n_ffk, d_scaled ? 1.0f : scale);
            if (l.f.tail == kernels::cpu::kNvfp4Tail) {
                const float gu = gu_scaled ? scale * (1.0f + 0.25f * (float) s) : 1.0f;
                const float tail[4] = {gu, gu, d_scaled ? scale * (1.0f - 0.25f * (float) s) : 1.0f, 0.0f};
                std::memcpy(b.data() + l.f.bytes - l.f.tail, tail, sizeof tail);
            }
            l.seeds.push_back(std::move(b));
        }
        l.off = end;
        end += (uint64_t) n_expert * l.f.bytes;
        text += std::to_string(x.layer) + " " + std::to_string(x.gu_type) + " " + std::to_string(x.d_type) + " " +
                std::to_string(l.off) + " " + std::to_string(l.f.bytes) + "\n";
        all->push_back(std::move(l));
    }
    const auto make = [all, last](size_t layer, uint64_t e) -> const std::vector<uint8_t>& {
        if (last->layer == layer && last->expert == e) return last->bytes;
        const kernels::cpu::NativeFmt& f = (*all)[layer].f;
        const std::vector<uint8_t>& from = (*all)[layer].seeds[(size_t) (e % 3)];
        last->bytes.resize(f.bytes);
        uint8_t* b = last->bytes.data();
        const auto turn = [&](size_t off, size_t rows, size_t row, uint64_t by) {
            const size_t head = (size_t) (by % rows) * row, len = rows * row;
            std::memcpy(b + off, from.data() + off + head, len - head);
            std::memcpy(b + off + len - head, from.data() + off, head);
        };
        turn(0, (size_t) f.n_ff, f.gu_row, 1 + e);
        turn(f.up_off, (size_t) f.n_ff, f.up_row, 3 + 5 * e);
        turn(f.down_off, (size_t) f.n_embd, f.d_row, 2 + 3 * e);
        std::memcpy(b + f.bytes - f.tail, from.data() + f.bytes - f.tail, f.tail);
        last->layer = layer;
        last->expert = e;
        return last->bytes;
    };
    p.section("experts", end, [all, make](uint64_t off, std::vector<uint8_t>& piece) {
        for (uint64_t done = 0; done < piece.size();) {
            const uint64_t at = off + done;
            size_t l = all->size() - 1;
            while (l > 0 && (*all)[l].off > at) --l;
            const uint64_t in = at - (*all)[l].off, blob = (*all)[l].f.bytes;
            const std::vector<uint8_t>& b = make(l, in / blob);
            const uint64_t n = std::min<uint64_t>(blob - in % blob, piece.size() - done);
            std::memcpy(piece.data() + done, b.data() + in % blob, (size_t) n);
            done += n;
        }
    });
    p.section("experts.layout", text);
    return true;
}

}  // namespace basalt::testing
