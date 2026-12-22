// include/basalt/core/kv_tiers/part_store.hpp - the parts folder of the K/V tiers' archive: earlier conversations on disk.
//
// A part is one finished conversation, files under <dir>/parts:
//   part-<id>.kvtc   its blocks' coded records (every layer of a block in one record)
//   part-<id>.pool   its blocks' pooled keys, layer-major (the magnifier's search data)
//   part-<id>.codec  the codec that wrote the records: its identity (kvtc::Codec::id()) in hex
//   part-<id>.meta   written last; a part without one is a leftover of a write that did not finish
// Meta format 2: "2 first end record_bytes layers key_dim records_bytes keys_bytes"; record b sits at
// (b - first) * record_bytes. Format 1, the first parts: "first end record_bytes layers key_dim"; record b at
// b * record_bytes. A part of another layout (another codec calibration, another model) stays on disk but is not searched;
// so does a part whose codec mark names another codec, and a part without a mark (written before marks: its codec is
// not known; a part-<id>.codec naming the codec it was made with makes it searchable).
//
// Every part-* file counts against the disk budget; over it the parts this run cannot search go first, then the oldest.
// One engine per folder: the first to open it holds <dir>/parts/.lock until it closes, and a second runs without parts.
// Each process keeps its records of the conversation in progress in its own live-<pid>.kvtc (exact records:
// live-<pid>-L<layer>.bin), removed at its normal exit and at a later start once that process is gone; a part file no
// meta claims is only removed once it is older than a minute (it may be another process's write in progress).
#pragma once
#include "basalt/platform/file.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::kv_tiers {

/// What a part has to match to be searched.
struct PartLayout {
    uint64_t record_bytes = 0;   ///< one block's coded record, every layer
    int64_t layers = 0;          ///< attention layers with pooled keys
    int64_t key_dim = 0;         ///< a pooled key's width, fp16 values
    uint64_t codec = 0;          ///< the codec's identity a part must be marked with (0: marks neither read nor written)
};

/// The live records file of this process in the archive folder `dir` (the conversation in progress).
std::string live_records_path(const std::string& dir);
/// This process's live file of a layer's exact records (no codec) in `dir`.
std::string live_layer_path(const std::string& dir, int layer);
/// Removes the live files in `dir` whose process has ended (and the live files of earlier builds, which name no process,
/// once they are a minute old): a run killed without its exit leaves them. This process's own stay.
void remove_stale_live_files(const std::string& dir);
/// Removes this process's live files in `dir` (its normal exit; parts stay).
void remove_own_live_files(const std::string& dir);

/// One searchable part: the conversation's blocks [first, end).
struct PartInfo {
    int64_t id = 0;
    int64_t first = 0, end = 0;
    int format = 2;   ///< 1: record b at b * record_bytes; 2: at (b - first) * record_bytes
};

class PartStore {
public:
    /// The folder `dir` (created with <dir>/parts), the layout parts must have to be searched and the disk budget of the
    /// parts in bytes. Stale live files of processes that ended are removed. False with `err` when the folder cannot
    /// be made.
    /// False with `err` as well when another engine holds the folder (its lock).
    bool open(const std::string& dir, const PartLayout& layout, uint64_t budget_bytes, std::string& err);
    bool is_open() const { return !dir_.empty(); }
    /// Lets the folder go (its lock); open() may follow.
    void close();
    PartStore() = default;
    ~PartStore() { close(); }
    PartStore(const PartStore&) = delete;
    PartStore& operator=(const PartStore&) = delete;

    /// This process's file of live records (the conversation in progress, format 2 offsets).
    const std::string& live_path() const { return live_; }

    /// Reads the folder again: leftovers removed, the budget applied, the searchable parts listed oldest first. A part
    /// that cannot be read is left out with a warning; nothing here fails a request.
    void scan();
    const std::vector<PartInfo>& parts() const { return parts_; }

    /// A part's pooled keys, layer-major: layers x (end - first) x key_dim fp16 values. False when not all can be read.
    bool read_keys(const PartInfo& p, std::vector<uint16_t>& out) const;

    /// The records of `n` blocks of a part, block blocks[i] to out + i * record_bytes. False when any cannot be read.
    bool read_records(const PartInfo& p, const int64_t* blocks, int64_t n, uint8_t* out) const;

    /// Keeps the conversation of blocks [first, end): the live records file (closed by the caller, records at format 2
    /// offsets) is moved into the parts folder, `keys` (layer-major) written beside it, the meta last; then the folder is
    /// read again. False with `why`, and nothing half-written is left as a part. A fresh live file is the caller's.
    bool keep(int64_t first, int64_t end, const std::vector<uint16_t>& keys, int64_t& id, std::string& why);

private:
    std::string dir_, parts_dir_, live_;
    PartLayout layout_;
    uint64_t budget_ = 0;
    int64_t next_id_ = 1;
    int64_t unmarked_ = 0;   // the parts without a codec mark the last scan found (said once a change)
    std::vector<PartInfo> parts_;
    basalt::platform::FileLock lock_;

    std::string path(int64_t id, const char* ext) const;
    uint64_t record_offset(const PartInfo& p, int64_t block) const;
};

}  // namespace basalt::core::kv_tiers
