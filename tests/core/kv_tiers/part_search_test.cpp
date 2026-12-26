// The search of the parts' block keys for a memory zone (src/core/kv_tiers/part_search.hpp) with the scorer the Qwen4
// indexer gives it, against the search before it, written out here: the keys from pageable memory a piece at a time, one
// scoring call for all rows, every score to the host and the pick there. The same picks, bit for bit, over pieces that end
// in the middle of a part and candidates with holes; then the time of both.
//   kv_tiers_part_search_test [blocks]
#include "basalt/kernels/kvtc.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"
#include "core/kv_tiers/part_search.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace basalt::core::kv_tiers;
namespace k = basalt::kernels;

namespace {
int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                       \
        }                                                                     \
    } while (0)

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
template <class T>
T* dev(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T)), "malloc");
    return p;
}

const k::QsaShapes S = k::qsa_real_shapes();
constexpr int64_t kRows = PartSearch::kRows, kKeep = PartSearch::kKeep, kPiece = PartSearch::kPiece, kPos = 8192;

struct Card {
    float *q = nullptr, *cos_tab = nullptr, *sin_tab = nullptr;
    int32_t* steps = nullptr;
    cudaStream_t stream = nullptr;
};

bool put_steps(const Card& c, int64_t n) {
    std::vector<int32_t> h((size_t) (kRows * k::kStepCount), 0);
    for (int64_t r = 0; r < kRows; ++r) {
        int32_t* st = h.data() + r * k::kStepCount;
        st[k::kStepPos] = (int32_t) (n * S.idx_block);
        st[k::kStepNKv] = (int32_t) (n * S.idx_block + 1);
        st[k::kStepNBid] = (int32_t) n;
        st[k::kStepWidth] = (int32_t) S.idx_top_k;
    }
    return cudaMemcpyAsync(c.steps, h.data(), h.size() * 4, cudaMemcpyHostToDevice, c.stream) == cudaSuccess;
}

// what the parts' search was: `keys` are the candidates' in order
std::vector<PartSearch::Picks> before(const Card& c, const std::vector<uint16_t>& keys, uint16_t* d_half, __half* d_keys,
                                      float* d_scores) {
    const int64_t dim = S.idx_dim, all = (int64_t) keys.size() / dim;
    std::vector<PartSearch::Picks> cand((size_t) kRows);
    std::vector<float> cut((size_t) kRows, -INFINITY), h_scores;
    for (int64_t i0 = 0; i0 < all; i0 += kPiece) {
        const int64_t n = std::min(kPiece, all - i0), stride = n + 2;
        ck(cudaMemcpyAsync(d_half, keys.data() + i0 * dim, (size_t) (n * dim) * 2, cudaMemcpyHostToDevice, c.stream), "keys");
        ck(cudaMemsetAsync(d_keys + n * dim, 0, (size_t) (2 * dim) * sizeof(__half), c.stream), "tail");
        k::kvtc_pooled_rope(d_half, n, (int) dim, (int) S.n_rot, c.cos_tab, c.sin_tab, kPos, 0, d_keys, c.stream);
        CHECK(put_steps(c, n));
        k::qsa_block_scores(d_keys, dim, d_keys + (n + 1) * dim, c.q, c.steps, kRows, stride, S, d_scores, c.stream, n + 1);
        h_scores.resize((size_t) (kRows * stride));
        ck(cudaMemcpyAsync(h_scores.data(), d_scores, h_scores.size() * 4, cudaMemcpyDeviceToHost, c.stream), "scores");
        ck(cudaStreamSynchronize(c.stream), "scores");
        for (int64_t r = 0; r < kRows; ++r) {
            auto& p = cand[(size_t) r];
            const float* sc = h_scores.data() + r * stride;
            const float f = cut[(size_t) r];
            for (int64_t j = 0; j < n; ++j)
                if (sc[j] > f) p.emplace_back(sc[j], (int32_t) (i0 + j));
            if ((int64_t) p.size() > 2 * kKeep) {
                std::nth_element(p.begin(), p.begin() + kKeep, p.end(), std::greater<>());
                cut[(size_t) r] = p[(size_t) kKeep].first;
                p.resize((size_t) kKeep);
            }
        }
    }
    return cand;
}

std::vector<PartSearch::Picks> best_of(std::vector<PartSearch::Picks> all) {
    for (auto& c : all) {
        std::sort(c.begin(), c.end(), std::greater<>());
        if ((int64_t) c.size() > kKeep) c.resize((size_t) kKeep);
    }
    return all;
}
}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("part_search_test: no CUDA device\n");
        return 77;
    }
    const int64_t blocks = argc > 1 ? std::atoll(argv[1]) : 80000, dim = S.idx_dim, half = S.n_rot / 2;
    const std::string dir = basalt::platform::temp_dir() + "/part_search_test_" + std::to_string(basalt::platform::process_id());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::mt19937_64 rng(5);
    std::string err;

    // three parts of one layer: keys of small random values, one in eight a copy of another (ties)
    PartStore store;
    CHECK(store.open(dir, PartLayout{1, 1, dim}, 1ull << 34, err));
    PartPool pool;
    pool.init(1, dim);
    std::vector<std::vector<uint64_t>> chains;
    int64_t left = blocks;
    for (int p = 0; p < 3; ++p) {
        const int64_t n = p == 2 ? left : blocks / 5 * (p + 1);
        left -= n;
        std::vector<uint16_t> keys((size_t) (n * dim));
        for (int64_t b = 0; b < n; ++b) {
            if (b > 0 && rng() % 8 == 0) {
                std::copy_n(keys.begin() + (int64_t) (rng() % (uint64_t) b) * dim, dim, keys.begin() + b * dim);
                continue;
            }
            for (int64_t d = 0; d < dim; d += 4) {
                const uint64_t x = rng();   // sign, an exponent about one, the mantissa
                for (int j = 0; j < 4; ++j) keys[(size_t) (b * dim + d + j)] = (uint16_t) (((x >> (16 * j)) & 0x87ff) | 0x3000);
            }
        }
        std::vector<int32_t> ids((size_t) (n * S.idx_block));
        for (int32_t& t : ids) t = (int32_t) (rng() % 100000);
        chains.emplace_back();
        extend_chain(chains.back(), ids.data(), (int64_t) ids.size(), S.idx_block);
        const int fd = basalt::platform::open_write_utf8(store.live_path());
        const std::vector<uint8_t> rec((size_t) n, 1);
        CHECK(fd >= 0 && basalt::platform::pwrite_all(fd, rec.data(), rec.size(), 0));
        basalt::platform::close_fd(fd);
        int64_t id = 0;
        CHECK(store.keep(0, n, chains.back(), keys, id, err));
        pool.refresh(store, blocks, id, std::move(keys));
    }
    CHECK(pool.blocks() == blocks);

    Card c;
    ck(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking), "stream");
    std::vector<float> q((size_t) (kRows * S.idx_n_head * dim)), cs((size_t) ((kPos + 1) * half)), sn(cs.size());
    for (float& v : q) v = (float) (int64_t) (rng() % 2001 - 1000) / 5000.0f;
    for (int64_t p = 0; p <= kPos; ++p)
        for (int64_t i = 0; i < half; ++i) {
            const double a = (double) p * std::pow(k::qsa_freq_base(), -2.0 * (double) i / (double) S.n_rot);
            cs[(size_t) (p * half + i)] = (float) std::cos(a);
            sn[(size_t) (p * half + i)] = (float) std::sin(a);
        }
    c.q = dev<float>(q.size());
    c.cos_tab = dev<float>(cs.size());
    c.sin_tab = dev<float>(sn.size());
    c.steps = dev<int32_t>((size_t) (kRows * k::kStepCount));
    ck(cudaMemcpy(c.q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "q");
    ck(cudaMemcpy(c.cos_tab, cs.data(), cs.size() * 4, cudaMemcpyHostToDevice), "cos");
    ck(cudaMemcpy(c.sin_tab, sn.data(), sn.size() * 4, cudaMemcpyHostToDevice), "sin");
    ck(cudaDeviceSynchronize(), "up");

    PartSearch search;
    CHECK(search.reserve(dim, err));
    const auto scorer = [&](int64_t rows_a_call) -> ScoreKeys {
        return [&, rows_a_call](const __half* keys, int64_t n, int64_t rows, float* scores, int64_t stride, void* zs,
                                std::string&) {
            CHECK(rows > 0 && rows <= kRows);   // (the scores have room for no more)
            if (rows > kRows || !put_steps(c, n)) return false;
            for (int64_t r = 0; r < rows; r += rows_a_call)
                k::qsa_block_scores(keys, dim, keys + (n + 1) * dim, c.q + r * S.idx_n_head * dim, c.steps + r * k::kStepCount,
                                    std::min(rows_a_call, rows - r), stride, S, scores + r * stride, zs,
                                    rows_a_call == kRows ? n + 1 : -1);
            return true;
        };
    };
    const PartSearch::Turn turn{c.cos_tab, c.sin_tab, (int) S.n_rot, kPos};
    uint16_t* d_half = dev<uint16_t>((size_t) (kPiece * dim));
    __half* d_keys = dev<__half>((size_t) ((kPiece + 2) * dim));
    float* d_scores = dev<float>((size_t) (kRows * (kPiece + 2)));

    // the conversations that search: one along the first part, one along the last to its middle, a new one
    std::vector<std::vector<uint64_t>> live{chains[0], chains[2], {}};
    live[1].resize(live[1].size() / 2);
    for (size_t l = 0; l < live.size(); ++l) {
        pool.beside(live[l]);
        const int64_t n = pool.candidates();
        std::vector<uint16_t> keys((size_t) (n * dim));
        pool.copy_keys(0, 0, n, keys.data());
        double old_ms = 1e30, new_ms = 1e30, wide_ms = 1e30;
        std::vector<PartSearch::Picks> want, have, wide;
        for (int i = 0; i < 5; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            want = before(c, keys, d_half, d_keys, d_scores);
            old_ms = std::min(old_ms, ms_since(t0));
            t0 = std::chrono::steady_clock::now();
            CHECK(search.run(pool, 0, kRows, turn, scorer(8), c.stream, have, err));
            new_ms = std::min(new_ms, ms_since(t0));
            t0 = std::chrono::steady_clock::now();
            CHECK(search.run(pool, 0, kRows, turn, scorer(kRows), c.stream, wide, err));
            wide_ms = std::min(wide_ms, ms_since(t0));
        }
        CHECK(best_of(have) == best_of(want) && best_of(wide) == best_of(want));
        // more probe rows than a search takes: its scorer is asked for the first ones; fewer: for those
        CHECK(search.run(pool, 0, 4 * kRows, turn, scorer(8), c.stream, wide, err) && best_of(wide) == best_of(want));
        CHECK(search.run(pool, 0, 5, turn, scorer(8), c.stream, wide, err) && wide.size() == 5);
        want.resize(5);
        CHECK(best_of(wide) == best_of(want));
        CHECK(!want[0].empty() && std::isfinite(want[0][0].first));
        std::printf("part_search_test: %lld blocks a layer: %.2f ms (scored 64 rows a call: %.2f ms), before %.2f ms\n",
                    (long long) n, new_ms, wide_ms, old_ms);
    }
    // nothing to search
    pool.beside({});
    PartPool none;
    std::vector<PartSearch::Picks> picks;
    CHECK(search.run(none, 0, 5, turn, scorer(8), c.stream, picks, err) && picks.size() == 5 && picks[0].empty());

    for (void* p : {(void*) c.q, (void*) c.cos_tab, (void*) c.sin_tab, (void*) c.steps, (void*) d_half, (void*) d_keys,
                    (void*) d_scores})
        cudaFree(p);
    cudaStreamDestroy(c.stream);
    store.close();
    std::filesystem::remove_all(dir, ec);
    if (failures == 0) std::printf("part_search_test: ok\n");
    return failures == 0 ? 0 : 1;
}
