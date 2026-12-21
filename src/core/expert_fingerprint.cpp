// src/core/expert_fingerprint.cpp - see expert_fingerprint.hpp.
#include "basalt/core/expert_fingerprint.hpp"

#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace basalt::core {

namespace {

std::atomic<bool> g_on{false};

constexpr char kMagic[8] = {'R', 'O', 'W', 'M', 'A', 'G', '0', '1'};
constexpr int kMxfp4 = 39, kNvfp4 = 40;
constexpr size_t kMxBlock = 17;   // one E8M0 scale, then 16 bytes of 32 E2M1 codes
constexpr size_t kNvBlock = 36;   // four UE4M3 scales of 16 values each, then 32 bytes of 64 E2M1 codes
constexpr uint64_t kAlign = 4096;
constexpr uint64_t kChunk = 64ull << 20;   // a read: whole experts, about this many bytes

// a magnitude as a half-step log2 byte: 128 = 1.0, clamped to 1..255; 0 for nothing
uint8_t code_of(double mag) {
    if (!(mag > 0)) return 0;
    const long v = std::lround(2.0 * std::log2(mag)) + 128;
    return (uint8_t) std::clamp<long>(v, 1, 255);
}

double ue4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    return e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
}

// the rows of one matrix of type `t`: `n` rows of `row` bytes from `p`; `tail` the NVFP4 matrix scale
bool rows_of(int t, const uint8_t* p, int64_t n, size_t row, float tail, uint8_t* out) {
    if (t == kMxfp4) {
        if (row % kMxBlock) return false;
        for (int64_t r = 0; r < n; ++r, p += row) {
            uint8_t e = 0;
            for (size_t b = 0; b < row; b += kMxBlock) e = std::max(e, p[b]);
            out[r] = e == 0 ? 0 : (uint8_t) std::clamp(2 * ((int) e - 127) + 128, 1, 255);
        }
        return true;
    }
    if (t == kNvfp4) {
        if (row % kNvBlock) return false;
        for (int64_t r = 0; r < n; ++r, p += row) {
            uint8_t s = 0;
            for (size_t b = 0; b < row; b += kNvBlock)
                for (int g = 0; g < 4; ++g) s = std::max<uint8_t>(s, p[b + (size_t) g] & 0x7f);   // ordered as values
            out[r] = code_of(ue4m3(s) * (double) tail);
        }
        return true;
    }
    return false;
}

bool gated(const kernels::cpu::NativeFmt& f) { return !(f.relu2_cap > 0); }

}  // namespace

void set_expert_fingerprints(bool on) { g_on.store(on, std::memory_order_relaxed); }
bool expert_fingerprints() { return g_on.load(std::memory_order_relaxed); }

int fingerprint_rows(const kernels::cpu::NativeFmt& f) {
    const int up = f.up_type < 0 ? f.gu_type : f.up_type;
    const bool ok = (up == kMxfp4 || up == kNvfp4) && (f.d_type == kMxfp4 || f.d_type == kNvfp4) &&
                    (!gated(f) || f.gu_type == kMxfp4 || f.gu_type == kNvfp4);
    if (!ok || f.n_ff <= 0 || f.n_embd <= 0) return 0;
    return (int) ((gated(f) ? 2 : 1) * f.n_ff + f.n_embd);
}

bool fingerprint_blob(const kernels::cpu::NativeFmt& f, const uint8_t* blob, uint8_t* out) {
    if (fingerprint_rows(f) == 0) return false;
    const int up = f.up_type < 0 ? f.gu_type : f.up_type;
    float tail[3] = {1.f, 1.f, 1.f};   // NVFP4: the blob's last 16 bytes, {s_gate, s_up, s_down, 0}
    if (f.tail >= 16) std::memcpy(tail, blob + f.bytes - f.tail, sizeof tail);
    int64_t at = 0;
    if (gated(f)) {
        if (!rows_of(f.gu_type, blob, f.n_ff, f.gu_row, f.gu_type == kNvfp4 ? tail[0] : 1.f, out)) return false;
        at += f.n_ff;
    }
    if (!rows_of(up, blob + f.up_off, f.n_ff, f.up_row, up == kNvfp4 ? tail[1] : 1.f, out + at)) return false;
    at += f.n_ff;
    return rows_of(f.d_type, blob + f.down_off, f.n_embd, f.d_row, f.d_type == kNvfp4 ? tail[2] : 1.f, out + at);
}

const uint8_t* ExpertFingerprints::rows(int layer, int e) const {
    if (layer < 0 || (size_t) layer >= rows_.size() || rows_[(size_t) layer] == 0 || e < 0 || e >= n_expert_) return nullptr;
    return data_.data() + at_[(size_t) layer] + (uint64_t) e * rows_[(size_t) layer];
}

double ExpertFingerprints::quiet_share(int steps) const {
    uint64_t quiet = 0, all = 0;
    for (size_t l = 0; l < rows_.size(); ++l) {
        const uint32_t n = rows_[l];
        for (int e = 0; e < n_expert_ && n > 0; ++e) {
            const uint8_t* r = data_.data() + at_[l] + (uint64_t) e * n;
            const uint8_t top = *std::max_element(r, r + n);
            for (uint32_t i = 0; i < n; ++i) quiet += r[i] + steps <= top;
            all += n;
        }
    }
    return all ? (double) quiet / (double) all : 0.0;
}

bool ExpertFingerprints::open(const std::string& pack, const std::string& path, int layers, int n_expert,
                              const Source& src, std::string& err) {
    std::error_code ec;
    const uint64_t pack_bytes = (uint64_t) std::filesystem::file_size(std::filesystem::path(pack), ec);
    if (ec) { err = "row fingerprints: cannot stat " + pack; return false; }
    std::string why;
    if (load(path, pack_bytes, layers, n_expert, why)) return true;
    if (!why.empty()) basalt::log::info("basalt", "row fingerprints: %s: building them again", why.c_str());
    return build(pack, path, pack_bytes, layers, n_expert, src, err) && load(path, pack_bytes, layers, n_expert, err);
}

bool ExpertFingerprints::load(const std::string& path, uint64_t pack_bytes, int layers, int n_expert, std::string& err) {
    std::FILE* f = basalt::platform::open_file_utf8(path, "rb");
    if (!f) return false;   // not built yet: no reason to report
    FingerprintHeader h{};
    std::vector<uint32_t> rows((size_t) layers);
    bool ok = std::fread(&h, sizeof h, 1, f) == 1 && std::memcmp(h.magic, kMagic, 8) == 0 && h.version == 1 &&
              h.layers == (uint32_t) layers && h.n_expert == (uint32_t) n_expert && h.pack_bytes == pack_bytes &&
              std::fread(rows.data(), sizeof(uint32_t), rows.size(), f) == rows.size();
    uint64_t total = 0;
    std::vector<uint64_t> at((size_t) layers);
    for (int l = 0; ok && l < layers; ++l) {
        at[(size_t) l] = total;
        total += (uint64_t) rows[(size_t) l] * (uint64_t) n_expert;
    }
    std::vector<uint8_t> data(ok ? total : 0);
    ok = ok && std::fread(data.data(), 1, data.size(), f) == data.size();
    std::fclose(f);
    if (!ok) { err = path + " does not match this pack"; return false; }
    rows_ = std::move(rows), at_ = std::move(at), data_ = std::move(data), n_expert_ = n_expert;
    return true;
}

bool ExpertFingerprints::build(const std::string& pack, const std::string& path, uint64_t pack_bytes, int layers,
                               int n_expert, const Source& src, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    basalt::platform::DirectFile file;
    // the engine also maps or caches the pack, so the reads go through the file cache (as the tier's own do)
    if (!file.open(pack, err, 0, /*mapped_elsewhere=*/true)) return false;
    const std::string tmp = path + ".tmp";
    std::FILE* out = basalt::platform::open_file_utf8(tmp, "wb");
    if (!out) { err = "row fingerprints: cannot write " + tmp; return false; }
    std::vector<uint32_t> rows((size_t) layers, 0);
    for (int l = 0; l < layers; ++l) {
        const kernels::cpu::NativeFmt* f = src.fmt(l, 0);
        rows[(size_t) l] = f ? (uint32_t) fingerprint_rows(*f) : 0;
    }
    FingerprintHeader h{};
    std::memcpy(h.magic, kMagic, 8);
    h.version = 1, h.layers = (uint32_t) layers, h.n_expert = (uint32_t) n_expert, h.pack_bytes = pack_bytes;
    bool ok = std::fwrite(&h, sizeof h, 1, out) == 1 && std::fwrite(rows.data(), sizeof(uint32_t), rows.size(), out) == rows.size();
    uint8_t* buf = (uint8_t*) basalt::platform::DirectFile::alloc_aligned((size_t) (kChunk + 2 * kAlign + (32ull << 20)));
    std::vector<uint8_t> fp;
    uint64_t read_bytes = 0;
    for (int l = 0; ok && l < layers; ++l) {
        const uint32_t n = rows[(size_t) l];
        if (n == 0) continue;
        fp.assign((size_t) n, 0);
        for (int e0 = 0; ok && e0 < n_expert;) {
            // whole experts in one read of about kChunk bytes (at least one expert)
            const uint64_t first = src.offset(l, e0);
            int e1 = e0 + 1;
            while (e1 < n_expert && src.offset(l, e1) + src.bytes(l, e1) - first <= kChunk) ++e1;
            const uint64_t end = src.offset(l, e1 - 1) + src.bytes(l, e1 - 1);
            const uint64_t a0 = first / kAlign * kAlign, a1 = (end + kAlign - 1) / kAlign * kAlign;
            if (a1 - a0 > kChunk + 2 * kAlign + (32ull << 20)) { err = "row fingerprints: an expert larger than the read buffer"; ok = false; break; }
            if (!file.submit(a0, buf, (uint32_t) (a1 - a0), 1, err)) { ok = false; break; }
            platform::Completion c{};
            while (file.wait(&c, 1, -1) == 1 && c.tag == platform::DirectFile::WAKE_TAG) {}
            if (!c.ok || c.bytes < end - a0) { err = "row fingerprints: a read of " + pack + " failed"; ok = false; break; }
            read_bytes += c.bytes;
            for (int e = e0; ok && e < e1; ++e) {
                const kernels::cpu::NativeFmt* f = src.fmt(l, e);
                if (!f || fingerprint_rows(*f) != (int) n || !fingerprint_blob(*f, buf + (src.offset(l, e) - a0), fp.data()))
                    std::fill(fp.begin(), fp.end(), (uint8_t) 0);   // an expert of another format: no fingerprint
                ok = std::fwrite(fp.data(), 1, fp.size(), out) == fp.size();
            }
            e0 = e1;
        }
    }
    basalt::platform::DirectFile::free_aligned(buf);
    ok = std::fclose(out) == 0 && ok;
    if (!ok) {
        std::remove(tmp.c_str());
        if (err.empty()) err = "row fingerprints: cannot write " + tmp;
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(std::filesystem::path(tmp), std::filesystem::path(path), ec);
    if (ec) { err = "row fingerprints: cannot rename " + tmp + ": " + ec.message(); return false; }
    built_ = true;
    build_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info("basalt", "row fingerprints: %.1f GiB of experts read in %.1f s, written to %s",
                      (double) read_bytes / (1ull << 30), build_s_, path.c_str());
    return true;
}

}  // namespace basalt::core
