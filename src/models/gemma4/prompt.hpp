// src/models/gemma4/prompt.hpp - the prompt path of Gemma 4: a read of more rows than a decode window runs in chunks of up
// to kChunk rows, each one forward over chunk-wide row buffers. The projections and the MLP are W8A8 products on the FP8
// tensor cores (prefill/fp8_gemm.hpp), an NVFP4 MLP W4A4 on the FP4 tensor cores (prefill/fp4_dense.hpp), the router's scores one fp32 product over the chunk, the experts W4A4 (two FP4
// terms) on the FP4 block-scaled tensor cores grouped by expert and read in place (prefill/moe_fp4.hpp) with the GELU
// gate between the two products, the attention flash style over the caches (attn_prompt); the rest are the decode
// forward's kernels over all the rows. A full layer whose keys are its values has its keys rotated once a chunk into an fp16
// buffer the attention reads in place. A chunk leaves the caches as decode windows of the same tokens would: a window
// layer's ring holds the window and a chunk, so the chunk's keys go straight to their cells. A picture's rows take the place
// of the token embeddings and are read as one chunk whose window layers attend both ways among its rows.
//
// The experts off the card pass a staging of two halves. With homes on the card a half holds a layer's RAM experts whole,
// copied in while the layer before the one before it runs. Where the card holds copies only (Gemma4Model::swept) a layer's
// experts pass it a group at a time, from their RAM places or from the pack (core::ExpertSweep), and only the ones the
// chunk's rows chose: the host waits for each layer's routing.
#pragma once

#include "basalt/core/expert_sweep.hpp"
#include "basalt/models/gemma4/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::models::gemma4 {

class Gemma4Model;
struct Geometry;

/// The prompt path's buffers, shared by the model's sessions (one read at a time), and its chunk forward.
class PromptPath {
public:
    ~PromptPath();
    bool init(const Gemma4Model& m, std::string& err);
    /// [vision] The buffers go back to the driver while a request's pictures are read (no chunk runs then: ENC comes between
    /// calls, each of which syncs its stream), and come back before the next chunk; `unpark` fails when the card no longer
    /// has their room.
    void park();
    bool unpark(std::string& err);
    /// Before a call's chunks (or picture), with experts: the experts' tables as the tier places them and the staging of the
    /// ones off the card; nothing where a sweep is open already. `windows` is set when a sweep finds no room for its
    /// staging: the rows go through decode windows then. `end` gives the staging back.
    bool begin(cudaStream_t st, bool& windows, std::string& err);
    void end();
    /// The device bytes init takes for a model of geometry `g`, MLP width `n_ff_pad` (NVFP4 or FP8), `context` positions and
    /// caches of `kv`; `mxfp8`: some layer's experts are MXFP8 (their buffers are carved too).
    static uint64_t bytes(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8);
    /// The staging of a swept prompt, for experts of `slot` bytes: two groups.
    static uint64_t sweep_bytes(uint64_t slot);
    /// One chunk: `rows` (at most kChunk) tokens at positions pos0.. through every layer, their keys and values written to
    /// `caches` ([layer]); no head. Queued on `st`; `tokens` are host memory, staged before the call returns. `paced`: decode
    /// windows run beside it (PrefillRequest::beside): its layers go out a slice at a time against the step budget
    /// (model/beside.hpp), at most two slices in flight. Throws when an expert or a token's row cannot be brought in. A
    /// swept chunk, whose layers wait for the drive, asks `stop` (it may be empty) before each: false after a yes, the
    /// chunk's rows not in the caches.
    bool chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st,
               const std::function<bool()>& stop, bool paced = false);
    /// The stream a chunk read beside decode windows runs on (the greatest priority: the windows take what it leaves).
    cudaStream_t beside_stream() const { return beside_; }
    /// One picture: its `rows` (at most kChunk) embedding rows (host [rows][n_embd]) at positions pos0.., as chunk() reads
    /// tokens but the rows as they are and the window layers' attention both ways among them.
    void picture(const float* emb, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st);

private:
    // positions pos0.. (and the tokens' rows of the embedding, when given) to the card
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    // the layers over the chunk's rows in x_, the positions staged; false when `stop` ended them early
    bool layers(int rows, int64_t pos0, bool span, const std::vector<SegKv>& caches, cudaStream_t st,
                const std::function<bool()>& stop, bool paced = false);
    struct Carve;
    void layout(Carve& c, const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8);
    // `bytes` of staging, zeroed: the products' last loads read past a blob
    bool take_staging(uint64_t bytes);
    bool begin_swept(cudaStream_t st, bool& windows, std::string& err);
    // layer l's RAM experts into staging buffer l % 2, once the layer that read it last is done
    void issue(int l);
    // a swept layer: the experts its rows chose, a group at a time
    void sweep(int l, int rows, cudaStream_t st);
    // the products of the experts [e0, e0 + n) of a layer: `pairs` pairs from pair r0 of the sorted ones on, `bounds`
    // [n + 1] theirs from 0; `blocks` as most_blocks gives them
    void products(int l, int e0, int n, const int32_t* bounds, int64_t r0, int64_t pairs, int64_t blocks, int rows,
                  cudaStream_t st);

    const Gemma4Model* m_ = nullptr;
    void* base_ = nullptr;
    int32_t* io_h_ = nullptr;          // pinned: tokens' rows [kChunk], positions [kChunk]
    cudaEvent_t staged_ = nullptr;     // the last chunk's staging read
    int32_t* io_ = nullptr;            // device: the same
    float *x_ = nullptr, *tmp_ = nullptr, *mlp_ = nullptr, *xn_ = nullptr;   // [C][E]
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *qp_ = nullptr, *att_ = nullptr;
    float *g_ = nullptr, *u_ = nullptr;                                       // [C][n_ff_pad]
    void* act_ = nullptr;                                                     // FP8 activations
    void* a4m_ = nullptr;                                                     // an NVFP4 MLP's FP4 activations
    float* gsm_ = nullptr;                                                    // and their token scales [C]
    float *rlog_ = nullptr, *rw_ = nullptr;
    int32_t *ids_ = nullptr, *bounds_ = nullptr, *tok_ = nullptr, *dst_ = nullptr, *exp_ = nullptr;
    int32_t* rel_ = nullptr;                                                  // a swept group's own bounds
    int32_t *tile_off_ = nullptr, *blk_off_ = nullptr;
    void* sort_scr_ = nullptr;
    void *a4x_ = nullptr, *a4h_ = nullptr;
    float *gsx_ = nullptr, *gsh_ = nullptr;
    void *mxx_ = nullptr, *mxh_ = nullptr;                                    // MXFP8 activation planes: tokens, H
    uint16_t* h16_ = nullptr;                                                 // H as fp16 [C k][n_ff_exp rounded up to 128]
    int32_t* mx_blk_ = nullptr;
    float* h_ = nullptr;                                                      // the experts' H [C k][n_ff_exp]
    float* ex_ = nullptr;                                                     // the experts' outputs [C k][E]
    void *k16_ = nullptr, *v16_ = nullptr;   // a full layer's keys (and an E4M3 cache's values) as fp16, [context][n_kv][hd]
    unsigned long long* tabs_ = nullptr;    // [layer][n_expert] each expert's blob for the products: its card slot or its staging
    // the staging of the experts off the card (begin .. end): two buffers of the most a layer has, a copy stream, and per
    // layer its RAM experts (staging index, host blob, bytes)
    struct Staged {
        int k;
        const uint8_t* host;
        uint64_t bytes;
    };
    std::vector<std::vector<Staged>> ram_;
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;                        // experts a buffer holds
    bool began_ = false;                     // begin ran (end gives the copies beside the homes back)
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {};
    cudaEvent_t pace_[2] = {};           // a paced chunk's last two slices
    cudaStream_t beside_ = nullptr;
    // a sweep (begin .. end, over the same staging): the bounds of a layer's sorted pairs on the host, the event behind
    // them, the blobs' addresses it gives, the stream its products run on
    core::ExpertSweep sweep_;
    int32_t* bounds_h_ = nullptr;            // pinned [n_expert + 1]
    cudaEvent_t routed_ = nullptr;
    std::vector<const uint8_t*> addr_;
    cudaStream_t on_ = nullptr;
};

}  // namespace basalt::models::gemma4
