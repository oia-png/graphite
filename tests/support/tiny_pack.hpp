// tests/support/tiny_pack.hpp - writes a small .basalt file for a test: the metadata, the tensors and the routed experts that
// a model's reader asks for, of values the test chooses. A large section can be made piece by piece while the file is
// written, so a pack of a few GiB takes no memory. (The layout: basalt/core/model_format.hpp.)
#pragma once

#include "basalt/core/model_format.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace basalt::testing {

class TinyPack {
public:
    /// Fills `piece`, the section's bytes from `off` on.
    using Fill = std::function<void(uint64_t off, std::vector<uint8_t>& piece)>;
    static constexpr uint64_t kPiece = 4ull << 20;   ///< the bytes of one, but the last

    explicit TinyPack(std::string arch) : arch_(std::move(arch)) {}

    /// A key of the model's metadata, its value as JSON text: 4096, true, "a name", [128, 0].
    void key(const std::string& name, const std::string& json) { put(keys_, name, json); }
    void key(const std::string& name, int64_t v) { key(name, std::to_string(v)); }
    /// A member of the metadata beside gguf_kv and tensors, as JSON text.
    void meta(const std::string& name, const std::string& json) { put(meta_, name, json); }

    /// A tensor: a ggml type id, the shape as the reader's TensorInfo has it, the bytes. One added again takes its place.
    void tensor(const std::string& name, uint32_t type, std::vector<uint64_t> shape, std::vector<uint8_t> bytes) {
        std::erase_if(tensors_, [&](const Tensor& t) { return t.name == name; });
        tensors_.push_back({name, type, std::move(shape), std::move(bytes)});
    }
    void drop_tensor(const std::string& name) {
        std::erase_if(tensors_, [&](const Tensor& t) { return t.name == name; });
    }

    void section(const std::string& name, const std::string& bytes) {
        section(name, bytes.size(), [bytes](uint64_t off, std::vector<uint8_t>& piece) {
            std::memcpy(piece.data(), bytes.data() + off, piece.size());
        });
    }
    void section(const std::string& name, uint64_t bytes, Fill fill) {
        std::erase_if(sections_, [&](const Section& s) { return s.name == name; });
        sections_.push_back({name, bytes, std::move(fill)});
    }

    /// Where a section lies in the file, once written.
    uint64_t offset(const std::string& name) const {
        for (const Section& s : sections_)
            if (s.name == name) return s.offset;
        return 0;
    }

    bool write(const std::string& path) {
        std::vector<Section> all = sections_;
        // the tensors one after another, each on a page of its own
        std::string list;
        std::vector<uint64_t> at(tensors_.size());
        uint64_t gguf = 0;
        for (size_t i = 0; i < tensors_.size(); ++i) {
            const Tensor& t = tensors_[i];
            at[i] = gguf;
            std::string shape;
            for (const uint64_t d : t.shape) shape += (shape.empty() ? "" : ",") + std::to_string(d);
            list += (i ? "," : "") + quoted(t.name) + ":{\"type_id\":" + std::to_string(t.type) + ",\"shape\":[" + shape +
                    "],\"offset\":" + std::to_string(gguf) + ",\"bytes\":" + std::to_string(t.bytes.size()) + "}";
            gguf = round_up(gguf + t.bytes.size(), core::kTensorAlign);
        }
        std::string kv, more;
        for (const auto& [k, v] : keys_) kv += (kv.empty() ? "" : ",") + quoted(k) + ":" + v;
        for (const auto& [k, v] : meta_) more += "," + quoted(k) + ":" + v;
        const std::string meta = "{\"arch\":" + quoted(arch_) + ",\"gguf_kv\":{" + kv + "},\"tensors\":{" + list + "}" + more + "}";
        all.insert(all.begin(), {{"meta", meta.size(),
                                  [&](uint64_t off, std::vector<uint8_t>& piece) { std::memcpy(piece.data(), meta.data() + off, piece.size()); }},
                                 {"gguf", gguf, [&](uint64_t off, std::vector<uint8_t>& piece) {
                                      std::fill(piece.begin(), piece.end(), uint8_t{0});
                                      for (size_t i = 0; i < tensors_.size(); ++i) {
                                          const std::vector<uint8_t>& b = tensors_[i].bytes;
                                          const uint64_t lo = std::max(off, at[i]), hi = std::min(off + piece.size(), at[i] + b.size());
                                          if (lo < hi) std::memcpy(piece.data() + (lo - off), b.data() + (lo - at[i]), (size_t) (hi - lo));
                                      }
                                  }}});
        std::vector<uint8_t> head((size_t) core::kHeaderBytes, 0);
        core::FileHeader h{};
        std::memcpy(h.magic, core::kModelMagic, sizeof h.magic);
        h.version = core::kModelVersion;
        h.n_sections = (uint32_t) all.size();
        uint64_t end = core::kHeaderBytes;
        for (size_t i = 0; i < all.size(); ++i) {
            all[i].offset = round_up(end, core::kSectionAlign);
            end = all[i].offset + all[i].bytes;
            core::SectionEntry e{};
            std::memcpy(e.name, all[i].name.data(), std::min(all[i].name.size(), sizeof e.name - 1));
            e.offset = all[i].offset;
            e.bytes = all[i].bytes;
            std::memcpy(head.data() + sizeof h + i * sizeof e, &e, sizeof e);
            for (Section& s : sections_)
                if (s.name == all[i].name) s.offset = all[i].offset;
        }
        h.file_bytes = end;
        std::memcpy(head.data(), &h, sizeof h);
        std::FILE* f = platform::open_file_utf8(path, "wb");
        if (!f) return false;
        bool ok = std::fwrite(head.data(), 1, head.size(), f) == head.size();
        std::vector<uint8_t> piece;
        for (const Section& s : all) {
            ok = ok && platform::fseek64(f, (int64_t) s.offset, SEEK_SET) == 0;
            for (uint64_t off = 0; ok && off < s.bytes; off += piece.size()) {
                piece.resize((size_t) std::min(kPiece, s.bytes - off));
                s.fill(off, piece);
                ok = std::fwrite(piece.data(), 1, piece.size(), f) == piece.size();
            }
        }
        return std::fclose(f) == 0 && ok;
    }

private:
    struct Tensor {
        std::string name;
        uint32_t type = 0;
        std::vector<uint64_t> shape;
        std::vector<uint8_t> bytes;
    };
    struct Section {
        std::string name;
        uint64_t bytes = 0;
        Fill fill;
        uint64_t offset = 0;
    };
    using Members = std::vector<std::pair<std::string, std::string>>;

    static uint64_t round_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }
    static std::string quoted(const std::string& s) { return "\"" + s + "\""; }
    static void put(Members& m, const std::string& name, const std::string& json) {
        std::erase_if(m, [&](const auto& e) { return e.first == name; });
        m.emplace_back(name, json);
    }

    std::string arch_;
    Members keys_, meta_;
    std::vector<Tensor> tensors_;
    std::vector<Section> sections_;
};

}  // namespace basalt::testing
