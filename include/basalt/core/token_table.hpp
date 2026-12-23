// include/basalt/core/token_table.hpp - a model's token table: whole in memory the card reads, or its rows on demand.
//
// A window's graph gathers its tokens' rows from dev() by the numbers place() gives. With the whole table those are the
// tokens. On demand the table stays in the pack, and as many of its rows as a window can name (and more) are kept in
// page-locked memory the card reads: place() reads the ones a window names that are not there, around the file cache, and
// gives every token its place's number, so a captured graph serves both. Where some experts stay on the SSD the table's
// RAM is worth more to them: a token reads a row of it, and dozens of experts. The places start with the table's first
// rows: a vocabulary's low ids are its common pieces.
//
// The tokens a drafter's chain picks on the card go through map() instead, where a row that is not kept reads as none: a
// draft made from it may be wrong, a window's rows never are.
//
// The card reads a place after place() has returned, so a place goes to another row only once the last window that named
// it is through: each call notes an event behind the window launched since the one before.
#pragma once

#include "basalt/core/file_reads.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace basalt::core {

class TokenTable {
public:
    TokenTable() = default;
    ~TokenTable() { close(); }
    TokenTable(const TokenTable&) = delete;
    TokenTable& operator=(const TokenTable&) = delete;

    /// The whole table: BF16 rows of `width` at `dev`, and at `host` (null when the card holds them), both the caller's.
    void whole(const uint16_t* dev, const uint16_t* host, int64_t rows, int64_t width);
    /// Its rows stay at `off` of the file `path`, `keep` of them in memory at once: at least as many as one place() names.
    bool on_demand(const std::string& path, uint64_t off, int64_t rows, int64_t width, int keep, std::string& err);
    void close();
    /// The pack is mapped, or read through a cached descriptor, while rows are read: they are then read through the file cache,
    /// side by side (platform::DirectFile::open says why). After on_demand(), before the first place().
    void beside_cached_reads(bool on) { cached_ = on; }

    bool partial() const { return pin_ != nullptr; }
    int places() const { return (int) owner_.size(); }
    /// What a window gathers from, by place()'s numbers.
    const uint16_t* dev() const { return dev_; }
    /// On the card: [rows] the number of each token's row, -1 for one that is not kept. Null with the whole table.
    const int32_t* map() const { return map_; }
    /// The numbers of `n` tokens' rows, into `out`; their bytes are in place on return. The window that gathers them is
    /// launched on `stream` before the next call.
    bool place(const int32_t* tokens, int n, int32_t* out, cudaStream_t stream, std::string& err);
    /// A copy of one row on the host.
    bool row(int64_t token, uint16_t* out, std::string& err);

    /// The tokens named so far, and the rows read for them.
    int64_t named() const { return named_; }
    int64_t rows_read() const { return read_; }

private:
    static constexpr int kCalls = 8;   ///< calls whose windows may be out at once
    /// The event behind the window of the last call; the windows of the calls up to `call` are through.
    bool note_last(std::string& err);
    bool finish(uint64_t call, std::string& err);
    bool open_reads(std::string& err);
    bool first_rows(std::string& err);
    void unlink(int32_t p);
    void to_front(int32_t p);

    const uint16_t* dev_ = nullptr;
    const uint16_t* host_ = nullptr;
    int64_t rows_ = 0, width_ = 0;

    uint16_t* pin_ = nullptr;            ///< [places][width] page-locked and mapped
    std::string path_;
    uint64_t off_ = 0;
    bool cached_ = false;
    std::optional<FileReads> reads_;     ///< opened by the first row it reads: the load is over by then
    std::vector<FileReads::Blob> blobs_;
    int32_t* at_ = nullptr;              ///< [row] its place, -1 none: page-locked, the card reads it as map_
    const int32_t* map_ = nullptr;
    std::vector<int32_t> owner_;         ///< [place] its row, -1 none
    std::vector<uint64_t> used_;         ///< [place] the last call that named it
    std::vector<int32_t> prev_, next_;   ///< the places by their last use, `first_` the latest
    int32_t first_ = -1, last_ = -1;
    uint64_t call_ = 0, noted_ = 0, through_ = 0;
    cudaStream_t stream_ = nullptr;      ///< the last call's
    cudaEvent_t ev_[kCalls] = {};
    uint64_t ev_call_[kCalls] = {};
    int64_t named_ = 0, read_ = 0;
};

}  // namespace basalt::core
