// tests/core/table_rows_test.cpp - rows of a table in a file, read when they are named: every caller gets the file's bytes in
// the order it asked, for any number of rows and from several threads, repeated rows are read once, and a call that cannot be
// served says why and spoils nothing (host only).
#include "basalt/core/table_rows.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

using basalt::core::TableRows;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

int main() {
    constexpr int kRows = 2000, kKeep = 64;
    constexpr uint64_t kOff = 12345;   // the table starts on no page's edge
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/table_rows_test.bin";
    for (const size_t row_bytes : {(size_t) 2304, (size_t) 4200, (size_t) 10240}) {
        std::vector<uint8_t> data((size_t) kOff + (size_t) kRows * row_bytes);
        std::mt19937 rng((uint32_t) row_bytes);
        for (uint8_t& b : data) b = (uint8_t) rng();
        {
            std::ofstream f(path, std::ios::binary | std::ios::trunc);
            f.write((const char*) data.data(), (std::streamsize) (data.size() - row_bytes));   // the last row is lost
        }
        const auto same = [&](int32_t r, const uint8_t* got) {
            return std::memcmp(got, data.data() + kOff + (size_t) r * row_bytes, row_bytes) == 0;
        };
        for (const bool cached : {false, true}) {
            TableRows t;
            std::string err;
            CHECK(t.open(path, kOff, kRows, row_bytes, kKeep, err) && t.rows() == kRows && t.row_bytes() == row_bytes);
            t.beside_cached_reads(cached);
            const auto call = [&](std::mt19937& r, int n) {   // n random rows, some often: whether each came as it is, in order
                std::vector<int32_t> ids((size_t) n);
                for (int32_t& x : ids) x = (int32_t) (r() % 4 == 0 ? r() % (kRows - 1) : r() % 40);
                int next = 0;
                bool right = true;
                std::string why;
                const bool ok = t.read(ids.data(), n, [&](int i, const uint8_t* b) { right = right && i == next++ && same(ids[(size_t) i], b); }, why);
                return ok && right && next == n;
            };
            for (int w = 0; w < 200; ++w) CHECK(call(rng, 1 + (int) (rng() % 8)));
            CHECK(call(rng, 3000));   // far more than are kept
            CHECK(t.named() > t.rows_read() && t.rows_read() > 0);
            const int64_t before = t.rows_read();
            const int32_t twice[4] = {7, 9, 7, 9};
            CHECK(t.read(twice, 4, [&](int i, const uint8_t* b) { CHECK(same(twice[i], b)); }, err));
            CHECK(t.read(twice, 4, [&](int i, const uint8_t* b) { CHECK(same(twice[i], b)); }, err));
            CHECK(t.rows_read() <= before + 2);

            // rows outside the table, and one the file no longer has: an error, and the others are still right
            int took = 0;
            const int32_t outside[2] = {3, kRows}, lost[3] = {5, kRows - 1, 6};
            CHECK(!t.read(outside, 2, [&](int, const uint8_t*) { ++took; }, err) && !err.empty() && took == 0);
            err.clear();
            CHECK(!t.read(lost, 3, [&](int, const uint8_t*) { ++took; }, err) && !err.empty() && took == 0);
            for (int w = 0; w < 50; ++w) CHECK(call(rng, 1 + (int) (rng() % 100)));

            std::vector<std::thread> threads;
            std::vector<int> bad(4, 0);
            for (size_t k = 0; k < bad.size(); ++k)
                threads.emplace_back([&, k] {
                    std::mt19937 r((uint32_t) k + 100);
                    for (int w = 0; w < 100; ++w) bad[k] += !call(r, 1 + (int) (r() % 90));
                });
            for (std::thread& th : threads) th.join();
            for (const int b : bad) CHECK(b == 0);
        }
    }
    std::remove(path.c_str());
    std::printf("table_rows_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
