// src/models/gemma4/session_prompt.cpp - a Gemma 4 session's prompt: the chunks of the canonical grid, an image's encoding
// and its rows.
#include "models/gemma4/session_internal.hpp"

namespace basalt::models::gemma4 {

namespace {
// The prompt path's staging goes back whichever way a call ends.
struct PromptEnd {
    PromptPath& p;
    ~PromptEnd() { p.end(); }
};
}  // namespace

// The rows a piece of a prompt has at most to go through decode windows. Where experts stay in the file, a chunk reads most
// of a layer's however few its rows, and a window the few its rows name: short pieces run as windows then.
int Session::chunk_from() const {
    constexpr int kReadFrom = 320;
    const bool reads = m_.tier() && m_.tier()->visit_reads();
    return reads ? std::max(kRows, (int) core::exp_flag("chunk-from", kReadFrom)) : kRows;   // (A/B)
}

// A prompt read in pieces of the canonical grid (each ends at the next multiple of kChunk of the absolute position): a
// piece of more rows than chunk_from() runs the prompt path, a shorter one decode windows, so a prompt's rows take the
// same arithmetic in one call or one call a piece. A piece read beside batch windows (r.beside, on a worker thread) runs
// on the prompt path's stream, paced, or (a decode window's rows) on the side scratch launched direct: it shares no
// scratch, stream or graph with the windows. A sweep stays open over the call's chunks; without room for its staging the
// call goes on in decode windows.
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::optional<core::OnDevice> on;
    if (r.beside) on.emplace(m_.device());
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "gemma4: the prompt runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    settle_experts(r.pos);
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    std::string err;
    const cudaStream_t ps = r.beside ? sh_->prompt.beside_stream() : stream_;
    if (r.beside) cudaStreamSynchronize(stream_);   // after the session's own work
    PromptPath& prompt = sh_->prompt;
    const PromptEnd end{prompt};
    bool no_room = false;
    int windows = 0;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        int n = (int) std::min<int64_t>(r.n_tokens - t0, (at / kChunk + 1) * kChunk - at);
        bool chunk = n > chunk_from() && !no_room;
        if (chunk) {
            settle_experts(at);
            if (!prompt.begin(ps, no_room, err)) return {model::Status::Error, "gemma4: " + err};
            chunk = !no_room;
        }
        if (!chunk) n = std::min(n, kRows);
        if (chunk) {   // the prompt path
            bool in = false;
            try {
                in = prompt.chunk(r.tokens + t0, n, at, caches_, ps, r.stop, r.beside);
            } catch (const std::exception& e) {
                return {model::Status::Error, std::string("gemma4: the prompt: ") + e.what()};
            }
            if (!check(err)) return {model::Status::Error, "gemma4: " + err};
            if (cudaStreamSynchronize(ps) != cudaSuccess) return {model::Status::Error, "gemma4: the prompt failed"};
            if (!m_.swept()) prompt.end();
            win_rows_ = 0;     // no drafter state and no logits for these rows
            head_rows_ = 0;
            if (!in) return {};   // stopped inside the chunk: the rings hold some of its rows, so the state stays unknown
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        } else if (r.beside) {   // the side scratch, launched direct (a graph holds the scratch it was captured on)
            if (!sh_->side) return {model::Status::Error, "gemma4: a chunk beside the windows of a start without them"};
            x_ = sh_->side.get();
            int64_t keys = 0;
            const bool staged = stage(r.tokens + t0, n, at, nullptr, keys, err);
            if (staged) body(n, 0, keys, logits_, tap_);
            x_ = sh_.get();
            if (!staged) return {model::Status::Error, "gemma4: the prompt: " + err};
            if (!check(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            win_pos_ = at;
            win_rows_ = n;
            win_row0_ = 0;
        } else {
            prompt.end();   // the windows run on the tier's whole room
            if (!forward(r.tokens + t0, n, at, 0, err)) return {model::Status::Error, "gemma4: " + err};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            win_pos_ = at;
            win_rows_ = n;
            win_row0_ = 0;
            ++windows;
        }
        core::progress_beat();   // the serve watchdog: the reports below come after many windows
        t0 += n;
        if (r.progress && (n > kRows || windows % 64 == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    if (!finish_window(err)) return {model::Status::Error, "gemma4: the prompt: " + err};
    stale_ = false;
    return {};
}

// ---- [vision] images (vision.hpp, vision_encoder.hpp): a picture's rows stand in for its <|image|> tokens' embeddings,
// read as one prompt chunk whose window layers attend both ways among them.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "gemma4: started without --vision"};
    std::string err;
    if (!enc.encode(data, bytes, rows, n_rows, err)) return {model::Status::Error, "gemma4: " + err};
    grid = {};
    return {};
}

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1 || n_rows > kChunk) return {model::Status::Error, "gemma4: a picture of more rows than a prompt chunk"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "gemma4: the prompt runs past the context"};
    if (model::Result b = kv_back(pos + n_rows); !b.ok()) return b;
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    settle_experts(pos);
    std::string err;
    bool no_room = false;
    PromptPath& prompt = sh_->prompt;
    const PromptEnd end{prompt};
    if (!prompt.begin(stream_, no_room, err)) return {model::Status::Error, "gemma4: " + err};
    if (no_room)   // (decode windows cannot attend both ways)
        return {model::Status::Refused, "gemma4: no device memory for the staging of a picture's experts"};
    stale_ = true;   // until the rows are in
    try {
        prompt.picture(rows, n_rows, pos, caches_, stream_);
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("gemma4: the picture: ") + e.what()};
    }
    if (!check(err)) return {model::Status::Error, "gemma4: " + err};
    hist_.insert(hist_.end(), (size_t) n_rows, g_.image_token);
    win_rows_ = 0;     // no drafter state and no logits for these rows
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::gemma4
