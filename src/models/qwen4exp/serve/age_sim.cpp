// src/models/qwen4exp/serve/age_sim.cpp - a quality experiment, not a cache: the K/V cells of a slot rounded by age the
// way an age-tiered cache would hold them, written back in place (fp16 KV only), so that what the model says next can be
// compared with the exact cache.  Switched on by BASALT_AGE_SIM; nothing changes without it.
//
//   BASALT_AGE_SIM="hot=4096,mid=65536,mid_bits=4,far=kitty"
//     hot       the newest positions kept exact
//     mid       positions younger than this (and older than `hot`) are rounded at mid_bits (keys per channel over a
//               page of 128 positions, values per position: the Kitty layout's groups at one width); 0: no mid tier
//     far       everything older: kitty (2 bits, the quarter of key channels with the largest sum |x| at 4), or a width
//               2..8 (every channel at that width)
// The tiers go by whole pages of 128 positions (a page belongs to the tier of its newest position).  The indexer's keys
// are left exact: only what attention reads of the selected cells is rounded.
#include "basalt/core/far/kitty.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "qfn_engine.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {
namespace {

namespace kitty = basalt::core::far::kitty;

struct AgeSim {
    bool on = false;
    int64_t hot = 4096, mid = 0;
    int mid_bits = 4, far_bits = 0;   // far_bits 0: kitty
};

AgeSim read_env() {
    AgeSim s;
    const char* v = std::getenv("BASALT_AGE_SIM");
    if (!v || !*v) return s;
    s.on = true;
    std::string t(v);
    size_t at = 0;
    while (at < t.size()) {
        const size_t end = t.find(',', at);
        const std::string kv = t.substr(at, end == std::string::npos ? std::string::npos : end - at);
        const size_t eq = kv.find('=');
        if (eq != std::string::npos) {
            const std::string k = kv.substr(0, eq), val = kv.substr(eq + 1);
            if (k == "hot") s.hot = std::atoll(val.c_str());
            else if (k == "mid") s.mid = std::atoll(val.c_str());
            else if (k == "mid_bits") s.mid_bits = std::atoi(val.c_str());
            else if (k == "far") s.far_bits = val == "kitty" ? 0 : std::atoi(val.c_str());
        }
        if (end == std::string::npos) break;
        at = end + 1;
    }
    return s;
}

// one group of n values (stride apart) rounded to `bits` between its minimum and maximum, as the codec does
void round_group(float* x, size_t stride, uint32_t n, int bits) {
    std::vector<uint8_t> codes(n);
    uint16_t s16 = 0, m16 = 0;
    kitty::encode_group(x, stride, n, bits, codes.data(), 1, s16, m16);
    for (uint32_t i = 0; i < n; ++i) x[i * stride] = kitty::decode(s16, m16, codes[i]);
}

// rows [m][dim] of keys and values of one head over one page, rounded in place
void round_page(float* k, float* v, int m, int dim, int bits, bool kitty_far) {
    if (kitty_far) {
        const kitty::Layout L = kitty::layout(dim, kitty::default_boost(dim));
        std::vector<uint8_t> block(L.size);
        kitty::encode_block(L, k, (size_t) dim, v, (size_t) dim, 0, m, block.data());
        kitty::decode_block(L, block.data(), 0, m, k, v);
        return;
    }
    for (int c = 0; c < dim; ++c) round_group(k + c, (size_t) dim, (uint32_t) m, bits);   // keys per channel
    for (int r = 0; r < m; ++r) round_group(v + (size_t) r * dim, 1, (uint32_t) dim, bits);   // values per position
}

// each slot's pages and the tier they were rounded to (0 exact, 1 mid, 2 far): a page is rounded once a tier, when it
// ages into it, as a tiered cache would move it; a read from an earlier position starts a new conversation
std::vector<std::vector<int8_t>>& page_tiers() {
    static std::vector<std::vector<int8_t>> t;
    return t;
}

}  // namespace

bool QfnEngine::age_sim(int b, int64_t positions, std::string& e, bool fresh) {
    static const AgeSim sim = read_env();
    if (!sim.on) return true;
    auto& tiers = page_tiers();
    if ((int) tiers.size() <= b) tiers.resize((size_t) b + 1);
    constexpr int kPageCells = 128;
    std::vector<int8_t>& tier = tiers[(size_t) b];
    // a read from position 0 is another conversation; a shorter extent a rewind: the pages are exact again
    if (fresh || (int64_t) tier.size() * kPageCells > positions) tier.clear();
    if (positions <= sim.hot) return true;
    basalt::core::SessionState& u = slot_state(b);
    if (cudaDeviceSynchronize() != cudaSuccess) { e = "age sim: device"; return false; }
    const int64_t pages = (positions - sim.hot) / kPageCells;   // whole pages older than the hot window
    if (pages <= 0) return true;
    // the tier each page is due, and whether any page moves at all
    std::vector<int8_t> want((size_t) pages);
    bool any = false;
    for (int64_t p = 0; p < pages; ++p) {
        const int64_t age = positions - 1 - (p * kPageCells + kPageCells - 1);
        want[(size_t) p] = (int8_t) (sim.mid <= 0 || age >= sim.mid ? 2 : 1);
        const int8_t have = (size_t) p < tier.size() ? tier[(size_t) p] : 0;
        any = any || want[(size_t) p] > have;
    }
    if (!any) return true;
    int64_t done_mid = 0, done_far = 0;
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        if (!st.k_pool || !st.v_pool || st.kv_int8 || st.kv_mode != 0) {
            e = "age sim: only a resident fp16 KV (--kv fp16): k_pool " + std::to_string(st.k_pool != nullptr) +
                " int8 " + std::to_string(st.kv_int8) + " kv_mode " + std::to_string(st.kv_mode);
            return false;
        }
        const int H = (int) g.n_head_kv, D = (int) g.head_dim;
        const int64_t block_cells = basalt::kernels::qsa_real_shapes().page_size;   // cells of one pool page
        const int64_t cells = pages * kPageCells, n_blocks = cells / block_cells;
        const size_t block_bytes = (size_t) H * block_cells * D * 2;   // one pool page of one array
        // where each pool page is: the page table's entry (in pages of this array), else the page itself
        std::vector<int32_t> table((size_t) n_blocks);
        if (st.page_table) {
            if (cudaMemcpy(table.data(), st.page_table, table.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                e = "age sim: page table";
                return false;
            }
        } else for (int64_t i = 0; i < n_blocks; ++i) table[(size_t) i] = (int32_t) (i * st.page_mul);
        for (int64_t i = 0; i < n_blocks; ++i)
            if (table[(size_t) i] < 0) { e = "age sim: a page of the range is not resident"; return false; }
        const size_t n_vals = (size_t) cells * H * D;
        std::vector<uint16_t> hk(n_vals), hv(n_vals);
        // a regular table (page i at i * page_mul) copies as one 2-D copy, else page by page
        bool regular = true;
        for (int64_t i = 0; i < n_blocks && regular; ++i) regular = table[(size_t) i] == (int32_t) (i * st.page_mul);
        const auto move = [&](bool out, uint16_t* host, uint16_t* dev) {
            uint8_t* d = reinterpret_cast<uint8_t*>(dev);
            uint8_t* h = reinterpret_cast<uint8_t*>(host);
            if (regular) {
                const size_t pitch = block_bytes * (size_t) st.page_mul;
                return (out ? cudaMemcpy2D(h, block_bytes, d, pitch, block_bytes, (size_t) n_blocks, cudaMemcpyDeviceToHost)
                            : cudaMemcpy2D(d, pitch, h, block_bytes, block_bytes, (size_t) n_blocks, cudaMemcpyHostToDevice)) == cudaSuccess;
            }
            for (int64_t i = 0; i < n_blocks; ++i) {
                uint8_t* dp = d + (size_t) table[(size_t) i] * block_bytes;
                uint8_t* hp = h + (size_t) i * block_bytes;
                if ((out ? cudaMemcpy(hp, dp, block_bytes, cudaMemcpyDeviceToHost) : cudaMemcpy(dp, hp, block_bytes, cudaMemcpyHostToDevice)) != cudaSuccess)
                    return false;
            }
            return true;
        };
        if (!move(true, hk.data(), st.k_pool) || !move(true, hv.data(), st.v_pool)) { e = "age sim: copy out"; return false; }
        // [pool page][head][cell in page][dim]: position c of head h is at ((c / bc * H + h) * bc + c % bc) * D
        const auto at = [&](int64_t c, int h) { return ((size_t) (c / block_cells * H + h) * block_cells + (size_t) (c % block_cells)) * D; };
        std::vector<float> k((size_t) kPageCells * D), v((size_t) kPageCells * D);
        for (int64_t p = 0; p < pages; ++p) {
            const int8_t have = (size_t) p < tier.size() ? tier[(size_t) p] : 0;
            if (want[(size_t) p] <= have) continue;   // rounded to this tier already
            const int64_t c0 = p * kPageCells;
            const bool far = want[(size_t) p] == 2;
            for (int h = 0; h < H; ++h) {
                for (int r = 0; r < kPageCells; ++r)
                    for (int d = 0; d < D; ++d) {
                        k[(size_t) r * D + d] = kitty::half_to_float(hk[at(c0 + r, h) + d]);
                        v[(size_t) r * D + d] = kitty::half_to_float(hv[at(c0 + r, h) + d]);
                    }
                round_page(k.data(), v.data(), kPageCells, D, far ? sim.far_bits : sim.mid_bits, far && sim.far_bits == 0);
                for (int r = 0; r < kPageCells; ++r)
                    for (int d = 0; d < D; ++d) {
                        hk[at(c0 + r, h) + d] = kitty::float_to_half(k[(size_t) r * D + d]);
                        hv[at(c0 + r, h) + d] = kitty::float_to_half(v[(size_t) r * D + d]);
                    }
            }
            if (j == 0) (far ? done_far : done_mid) += kPageCells;
        }
        if (!move(false, hk.data(), st.k_pool) || !move(false, hv.data(), st.v_pool)) { e = "age sim: copy in"; return false; }
    }
    if ((int64_t) tier.size() < pages) tier.resize((size_t) pages, 0);
    for (int64_t p = 0; p < pages; ++p) tier[(size_t) p] = std::max(tier[(size_t) p], want[(size_t) p]);
    int64_t n_mid = 0, n_far = 0;
    for (int8_t t : tier) (t == 2 ? n_far : t == 1 ? n_mid : n_mid) += t ? kPageCells : 0;
    basalt::log::info("basalt serve", "age sim: %lld positions: %lld exact, %lld at %d bits, %lld %s (this read moved %lld + %lld)",
                      (long long) positions, (long long) (positions - n_mid - n_far), (long long) n_mid, sim.mid_bits,
                      (long long) n_far, sim.far_bits == 0 ? "as Kitty pages" : (std::to_string(sim.far_bits) + " bits").c_str(),
                      (long long) done_mid, (long long) done_far);
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
