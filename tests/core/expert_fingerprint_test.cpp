// tests/core/expert_fingerprint_test.cpp - row fingerprints (core/expert_fingerprint.hpp): an MXFP4 gateless blob and
// an NVFP4 gated blob give each row's largest scale as a half-step log2; the file built from a synthetic pack reads
// back the same bytes, a second open loads it without building, and another pack size rebuilds it.
#include "basalt/core/expert_fingerprint.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

using basalt::kernels::cpu::NativeFmt;

// an MXFP4 gateless expert (Mistral 5's form): n_ff up rows of n_embd, then n_embd down rows of n_ff
NativeFmt mx_fmt(int n_embd, int n_ff) {
    NativeFmt f;
    f.gu_type = 39, f.d_type = 39, f.n_embd = n_embd, f.n_ff = n_ff, f.n_ffk = n_ff;
    f.gu_row = f.up_row = (size_t) n_embd / 32 * 17;
    f.d_row = (size_t) n_ff / 32 * 17;
    f.relu2_cap = 1.0f;
    f.up_off = 0;
    f.down_off = (size_t) n_ff * f.up_row;
    f.bytes = f.down_off + (size_t) n_embd * f.d_row;
    return f;
}

// row r's blocks: scales e0 + (r % 7) - (block % 3) (the row's largest is its first block's), codes 0x5a
void fill_mx(std::vector<uint8_t>& b, size_t off, int rows, size_t row, int e0) {
    for (int r = 0; r < rows; ++r)
        for (size_t k = 0; k < row / 17; ++k) {
            uint8_t* p = b.data() + off + (size_t) r * row + k * 17;
            p[0] = (uint8_t) (e0 + r % 7 - (int) (k % 3));
            std::memset(p + 1, 0x5a, 16);
        }
}

void test_mxfp4() {
    const NativeFmt f = mx_fmt(64, 128);
    check(basalt::core::fingerprint_rows(f) == 128 + 64, "MXFP4 gateless rows: up then down");
    std::vector<uint8_t> blob(f.bytes);
    fill_mx(blob, f.up_off, 128, f.up_row, 120);
    fill_mx(blob, f.down_off, 64, f.d_row, 110);
    std::vector<uint8_t> fp(192);
    check(basalt::core::fingerprint_blob(f, blob.data(), fp.data()), "MXFP4 blob read");
    bool ok = true;
    for (int r = 0; r < 128; ++r) ok = ok && fp[(size_t) r] == 2 * (120 + r % 7 - 127) + 128;
    for (int r = 0; r < 64; ++r) ok = ok && fp[(size_t) (128 + r)] == 2 * (110 + r % 7 - 127) + 128;
    check(ok, "MXFP4 rows: each row's largest E8M0 scale as a half-step log2");
}

void test_nvfp4() {
    NativeFmt f;
    f.gu_type = 40, f.d_type = 40, f.n_embd = 128, f.n_ff = 64, f.n_ffk = 64;
    f.gu_row = f.up_row = 128 / 64 * 36;
    f.d_row = 64 / 64 * 36;
    f.up_off = (size_t) 64 * f.gu_row;
    f.down_off = f.up_off + (size_t) 64 * f.up_row;
    f.tail = 16;
    f.bytes = f.down_off + (size_t) 128 * f.d_row + f.tail;
    check(basalt::core::fingerprint_rows(f) == 64 + 64 + 128, "NVFP4 gated rows: gate, up, down");
    std::vector<uint8_t> blob(f.bytes, 0);
    // every group scale 1.0 (UE4M3 0x38) but one 2.0 (0x40) in the gate's row 3
    for (size_t o = 0; o + 36 <= f.bytes - f.tail; o += 36) std::memset(blob.data() + o, 0x38, 4);
    blob[3 * f.gu_row + 2] = 0x40;
    const float tail[4] = {2.0f, 0.5f, 1.0f, 0.0f};
    std::memcpy(blob.data() + f.bytes - 16, tail, 16);
    std::vector<uint8_t> fp(256);
    check(basalt::core::fingerprint_blob(f, blob.data(), fp.data()), "NVFP4 blob read");
    check(fp[0] == 130 && fp[3] == 132, "NVFP4 gate rows: scale x s_gate (2.0 -> 130, 4.0 -> 132)");
    check(fp[64] == 126, "NVFP4 up rows: scale x s_up (0.5 -> 126)");
    check(fp[128] == 128 && fp[255] == 128, "NVFP4 down rows: scale x s_down (1.0 -> 128)");
    NativeFmt q = f;
    q.d_type = 8;   // Q8_0 down: not read
    check(basalt::core::fingerprint_rows(q) == 0, "a format it does not read gives no rows");
}

void test_file() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(BASALT_TEST_TMPDIR) / "expert_fingerprint_test";
    fs::create_directories(dir);
    const std::string pack = (dir / "pack.bin").string(), path = pack + ".rowmag";
    fs::remove(path);
    const NativeFmt f = mx_fmt(64, 128);
    const int layers = 2, n_expert = 3;
    const uint64_t base = 4096 + 100;   // blobs need no alignment of their own
    std::vector<uint8_t> file(base + (size_t) layers * n_expert * f.bytes, 0);
    for (int i = 0; i < layers * n_expert; ++i) {
        std::vector<uint8_t> b(f.bytes);
        fill_mx(b, f.up_off, 128, f.up_row, 100 + i);
        fill_mx(b, f.down_off, 64, f.d_row, 90 + i);
        std::memcpy(file.data() + base + (size_t) i * f.bytes, b.data(), b.size());
    }
    if (std::FILE* o = std::fopen(pack.c_str(), "wb")) {
        std::fwrite(file.data(), 1, file.size(), o);
        std::fclose(o);
    }
    basalt::core::ExpertFingerprints::Source src;
    src.offset = [&](int l, int e) { return base + (uint64_t) (l * n_expert + e) * f.bytes; };
    src.bytes = [&](int, int) { return (uint64_t) f.bytes; };
    src.fmt = [&](int, int) -> const NativeFmt* { return &f; };
    basalt::core::ExpertFingerprints a;
    std::string err;
    check(a.open(pack, path, layers, n_expert, src, err) && a.built(), "the first open builds the file");
    bool same = a.rows(0) == 192 && a.rows(1) == 192;
    for (int l = 0; l < layers && same; ++l)
        for (int e = 0; e < n_expert && same; ++e) {
            std::vector<uint8_t> want(192);
            basalt::core::fingerprint_blob(f, file.data() + src.offset(l, e), want.data());
            same = std::memcmp(a.rows(l, e), want.data(), 192) == 0;
        }
    check(same, "the file holds each expert's fingerprints");
    basalt::core::ExpertFingerprints b;
    check(b.open(pack, path, layers, n_expert, src, err) && !b.built(), "a second open loads without building");
    check(b.rows(1, 2) && std::memcmp(b.rows(1, 2), a.rows(1, 2), 192) == 0, "the loaded bytes are the built ones");
    if (std::FILE* o = std::fopen(pack.c_str(), "ab")) {   // another pack size: rebuilt
        std::fputc(0, o);
        std::fclose(o);
    }
    basalt::core::ExpertFingerprints c;
    check(c.open(pack, path, layers, n_expert, src, err) && c.built(), "another pack size rebuilds the file");
    check(c.quiet_share(4) > 0.0 && c.quiet_share(4) < 1.0, "the quiet share is a share");
}

}  // namespace

int main() {
    test_mxfp4();
    test_nvfp4();
    test_file();
    if (failures) {
        std::fprintf(stderr, "expert_fingerprint_test: %d failed\n", failures);
        return 1;
    }
    std::printf("expert_fingerprint_test: ok\n");
    return 0;
}
