// include/basalt/core/table_rows.hpp - rows of a table that stays in the pack, for the host.
//
// A model whose host stages its windows' token rows needs a few rows of a large table a window and thousands a prompt chunk.
// They are read from the pack when they are named, the missing ones of a call side by side, and the ones named last stay in
// memory. The reads go around the file cache: experts read from the same pack every window would come one at a time while a
// mapped view or a cached descriptor of it is open (platform::DirectFile::open). A row is the pack's bytes in any format; the
// caller makes numbers of them. Any thread may ask. (Where the card gathers a window's rows itself: core::TokenTable.)
#pragma once

#include "basalt/core/file_reads.hpp"

#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace basalt::core {

class TableRows {
public:
    TableRows() = default;
    ~TableRows() { close(); }
    TableRows(const TableRows&) = delete;
    TableRows& operator=(const TableRows&) = delete;

    /// `rows` rows of `row_bytes` each at `off` of the file `path`, `keep` of them in memory at once. Reads nothing yet.
    bool open(const std::string& path, uint64_t off, int64_t rows, size_t row_bytes, int keep, std::string& err);
    void close();
    bool is_open() const { return mem_ != nullptr; }
    int64_t rows() const { return rows_; }
    size_t row_bytes() const { return row_bytes_; }
    /// The pack stays mapped, or open for reads through the file cache, while rows are read: they go that way too, side by
    /// side. Before the first read().
    void beside_cached_reads(bool on) { cached_ = on; }
    bool cached() const { return cached_; }

    /// Calls take(i, bytes) with the bytes of row ids[i], for every i of [0, n) in order; they are valid during that call
    /// alone. As many rows as are kept are read at once, so `n` may be larger. False (with `err`) at a row outside the table
    /// or one that cannot be read; the ones before it may have been taken.
    using Take = std::function<void(int i, const uint8_t* bytes)>;
    bool read(const int32_t* ids, int n, const Take& take, std::string& err);

    /// The rows named so far, and the ones read for them.
    int64_t named() const { return named_; }
    int64_t rows_read() const { return read_; }

private:
    bool open_reads(std::string& err);
    void to_front(int32_t p);

    std::mutex mu_;
    std::string path_;
    uint64_t off_ = 0;
    int64_t rows_ = 0;
    size_t row_bytes_ = 0;
    bool cached_ = false;
    uint8_t* mem_ = nullptr;             ///< [places][row_bytes]
    std::optional<FileReads> reads_;     ///< opened by the first row it reads
    std::vector<FileReads::Blob> blobs_;
    std::vector<int32_t> took_;          ///< the places of the blobs' rows
    std::vector<int32_t> at_;            ///< [row] its place, -1 none
    std::vector<int32_t> owner_;         ///< [place] its row, -1 none
    std::vector<uint64_t> used_;         ///< [place] the last batch that named it
    std::vector<int32_t> prev_, next_;   ///< the places by their last use, `first_` the latest
    int32_t first_ = -1, last_ = -1;
    std::vector<int32_t> batch_;         ///< the places of the batch's rows
    uint64_t batch_no_ = 0;
    int64_t named_ = 0, read_ = 0;
};

}  // namespace basalt::core
