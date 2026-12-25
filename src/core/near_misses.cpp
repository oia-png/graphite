// src/core/near_misses.cpp - see include/basalt/core/near_misses.hpp.
#include "basalt/core/near_misses.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/expert_tier.hpp"

#include <algorithm>

namespace basalt::core {

namespace {
constexpr int kKeepNear = 32;
}  // namespace

bool NearMisses::open(const Gates& g, std::string& err) {
    close();
    per_ = (float) exp_flag("keep-near", kKeepNear);
    if (per_ <= 0.0f || g.layers < 1 || g.n_expert % 32 != 0) return true;   // (the kernel's blocks are of 32 experts)
    layers_ = g.layers;
    first_ = layers_;
    asked_.assign((size_t) layers_, 0);
    args_ = {};
    args_.n_expert = g.n_expert, args_.n_embd = g.n_embd, args_.k = g.k;
    args_.gate = g.gate;
    const size_t one = (size_t) g.n_expert * sizeof(float), cells = (size_t) g.layers * kRows * (size_t) g.n_expert;
    bool ok = cudaMalloc(&z_, cells * sizeof(float)) == cudaSuccess && cudaMalloc(&d_, cells) == cudaSuccess &&
              cudaHostAlloc((void**) &h_, cells, cudaHostAllocDefault) == cudaSuccess;
    if (ok && std::any_of(g.bias.begin(), g.bias.end(), [](const float* b) { return b != nullptr; })) {
        ok = cudaMalloc(&bias_, (size_t) g.layers * one) == cudaSuccess && cudaMemset(bias_, 0, (size_t) g.layers * one) == cudaSuccess;
        for (size_t l = 0; ok && l < g.bias.size() && l < (size_t) g.layers; ++l)
            ok = !g.bias[l] || cudaMemcpy(bias_ + l * (size_t) g.n_expert, g.bias[l], one, cudaMemcpyDeviceToDevice) == cudaSuccess;
    }
    if (ok) return true;
    (void) cudaGetLastError();
    close();
    err = "cannot set up the routers' near misses";
    return false;
}

void NearMisses::close() {
    for (void* p : {(void*) z_, (void*) bias_, (void*) d_})
        if (p) cudaFree(p);
    if (h_) cudaFreeHost(h_);
    z_ = bias_ = nullptr;
    d_ = h_ = nullptr;
    layers_ = rows_ = 0;
}

float* NearMisses::logits(int l, int rows) {
    if (!z_ || rows > kRows || l < 0 || l >= layers_) return nullptr;
    asked_[(size_t) l] = 1;
    first_ = std::min(first_, l);
    return z_ + (size_t) l * kRows * (size_t) args_.n_expert;
}

void NearMisses::end_window(int rows, cudaStream_t stream) {
    rows_ = z_ && rows <= kRows ? rows : 0;
    if (rows_ <= 0) return;
    kernels::router_near(z_, bias_, layers_, kRows, rows_, args_, per_, d_, stream);
    cudaMemcpyAsync(h_, d_, (size_t) layers_ * (size_t) rows_ * (size_t) args_.n_expert, cudaMemcpyDeviceToHost, stream);
}

void NearMisses::note(ExpertTier& tier, int l, int row) {
    if (row < 0 || row >= rows_ || l < 0 || l >= layers_ || !asked_[(size_t) l]) return;
    tier.near_misses(l, h_ + ((size_t) l * (size_t) rows_ + (size_t) row) * (size_t) args_.n_expert);
    noted_ += l == first_;
}

}  // namespace basalt::core
