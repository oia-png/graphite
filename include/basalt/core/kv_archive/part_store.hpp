// include/basalt/core/kv_archive/part_store.hpp - the parts folder of the K/V archive: earlier conversations on disk.
//
// A part is one finished conversation, three files under <dir>/parts:
//   part-<id>.kvtc   its blocks' coded records (every layer of a block in one record)
//   part-<id>.pool   its blocks' pooled keys, layer-major (the magnifier's search data)
//   part-<id>.meta   written last; a part without one is a leftover of a write that did not finish
// Meta format 2: "2 first end record_bytes layers key_dim records_bytes keys_bytes"; record b sits at
// (b - first) * record_bytes. Format 1, the first parts: "first end record_bytes layers key_dim"; record b at
// b * record_bytes. A part of another layout (another codec calibration, another model) stays on disk but is not searched.
//
// Every part-* file counts against the disk budget; over it the parts this run cannot search go first, then the oldest.
// One engine per folder is the intended use; a second one is not locked out but cannot clobber the first: each process
// keeps its records of the conversation in progress in its own live-<pid>.kvtc, and a file no meta claims is only
// removed once it is older than a minute (it may be another process's write in progress).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::kv_archive {

/// What a part has to match to be searched.
struct PartLayout {
    uint64_t record_bytes = 0;   ///< one block's coded record, every layer
    int64_t layers = 0;          ///< attention layers with pooled keys
    int64_t key_dim = 0;         ///< a pooled key's width, fp16 values
};

/// The live records file of this process in the archive folder `dir` (the conversation in progress).
std::string live_records_path(const std::string& dir);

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
    bool open(const std::string& dir, const PartLayout& layout, uint64_t budget_bytes, std::string& err);
    bool is_open() const { return !dir_.empty(); }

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
    std::vector<PartInfo> parts_;

    std::string path(int64_t id, const char* ext) const;
    uint64_t record_offset(const PartInfo& p, int64_t block) const;
};

}  // namespace basalt::core::kv_archive
