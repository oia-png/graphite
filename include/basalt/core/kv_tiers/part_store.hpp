// include/basalt/core/kv_tiers/part_store.hpp - the parts folder of the K/V tiers' archive: earlier conversations on disk.
//
// A part is one finished conversation, or what one adds to a conversation other parts hold, files under <dir>/parts:
//   part-<id>.kvtc    its blocks' coded records (every layer of a block in one record)
//   part-<id>.pool    its blocks' pooled keys, layer-major (the magnifier's search data)
//   part-<id>.tokens  which tokens it holds: the conversation's token chain (token_chain.hpp), a number a block
//   part-<id>.codec   the codec that wrote the records: its identity (kvtc::Codec::id()) in hex
//   part-<id>.meta    written last and deleted first; the files of a part without one are leftovers
// Meta format 3, the last line (the line of zeros before it is an unusable part to earlier builds, which delete the files
// of a meta they cannot read): "3 first end lead record_bytes layers key_dim records_bytes keys_bytes chain used":
// blocks count from the conversation's start, record b sits at (b - first + lead) * record_bytes, `chain` numbers are in
// .tokens (0: the tokens are not known), `used` is when a conversation that holds its blocks was last kept or found kept
// already (touch(); ids and uses are one count). Blocks a memory zone takes are no use: a full zone has some of every part.
// The formats before it know no tokens: 2: "2 first end record_bytes layers key_dim records_bytes keys_bytes", record b at
// (b - first) * record_bytes; 1: "first end record_bytes layers key_dim", record b at b * record_bytes. A part of
// another layout (another codec calibration, another model) stays on disk but is not searched; so does a part whose codec
// mark names another codec, and a part without a mark (written before marks: its codec is not known; a part-<id>.codec
// naming the codec it was made with makes it searchable).
//
// The same blocks are kept once. A conversation that goes on from a part takes its place; one that leaves a part for an
// ending of its own keeps that ending alone; one that repeats what is there keeps nothing (plan()). A part whose blocks
// others hold is deleted at every reading of the folder, so a run that ended between the two steps leaves nothing double.
//
// Every part-* file counts against the disk budget; over it the parts this run cannot search go first, then the ones
// longest without use. A part is in use while one that goes on from its blocks is: an ending never outlives the
// beginning it needs. One engine per folder: the first to open it holds <dir>/parts/.lock until it closes, and a second
// runs without parts. Each process keeps its records of the conversation in progress in its own live-<pid>.kvtc (exact
// records: live-<pid>-L<layer>.bin), removed at its normal exit and at a later start once that process is gone; a part
// file no meta claims is only removed once it is older than a minute (it may be another process's write in progress).
#pragma once
#include "basalt/core/kv_tiers/token_chain.hpp"
#include "basalt/platform/file.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core::kv_tiers {

/// What a part has to match to be searched.
struct PartLayout {
    uint64_t record_bytes = 0;   ///< one block's coded record, every layer
    int64_t layers = 0;          ///< attention layers with pooled keys
    int64_t key_dim = 0;         ///< a pooled key's width, fp16 values
    uint64_t codec = 0;          ///< the codec's identity a part must be marked with (0: marks neither read nor written)
    int64_t least = 1;           ///< blocks that are worth a part: fewer that no other part holds are not kept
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

/// One searchable part: the blocks [first, end).
struct PartInfo {
    int64_t id = 0;
    int64_t first = 0, end = 0;
    int format = 3;
    int64_t lead = 0;    ///< records in the file before block `first`'s
    int64_t used = 0;    ///< the count at its last use
    std::shared_ptr<const std::vector<uint64_t>> chain;   ///< its conversation's token chain; null: not known

    /// The part's blocks that a conversation of this chain holds too.
    BlockRange shared_with(const std::vector<uint64_t>& conversation) const {
        return {first, chain ? std::min(end, common_blocks(*chain, conversation)) : first};
    }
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

    /// This process's file of live records (the conversation in progress, block b at b * record_bytes).
    const std::string& live_path() const { return live_; }

    /// Reads the folder again: leftovers and parts whose blocks others hold removed, the budget applied, the searchable
    /// parts listed, the longest without use first. A part that cannot be read is left out with a warning; nothing here
    /// fails a request.
    void scan();
    const std::vector<PartInfo>& parts() const { return parts_; }

    /// The pooled keys of a part's blocks [first, end), layer-major: layers x (end - first) x key_dim fp16 values. False
    /// when not all can be read.
    bool read_keys(const PartInfo& p, int64_t first, int64_t end, std::vector<uint16_t>& out) const;

    /// The records of `n` blocks of a part, block blocks[i] to out + i * record_bytes. False when any cannot be read.
    bool read_records(const PartInfo& p, const int64_t* blocks, int64_t n, uint8_t* out) const;

    /// The first block to keep of a conversation of `end` blocks with this chain (empty: not known); `end`: none. The
    /// blocks before it are in parts that stay beside it: those with an ending of their own worth a part. A part that
    /// holds little besides this conversation's blocks does not count: this conversation takes its place.
    int64_t plan(const std::vector<uint64_t>& chain, int64_t end) const;

    /// Keeps the blocks [first, end) of a conversation, `first` as plan() gave it: the live records file (closed by the
    /// caller) is cut at `end` and moved into the parts folder, or its records from `first` on copied when they are the
    /// smaller share, `keys` ([first, end), layer-major) and the chain written beside them, the meta last; then the
    /// folder is read again. False with `why`, and nothing half-written is left as a part. A fresh live file is the
    /// caller's.
    bool keep(int64_t first, int64_t end, const std::vector<uint64_t>& chain, const std::vector<uint16_t>& keys,
              int64_t& id, std::string& why);

    /// The parts that hold blocks of a conversation of this chain (as many as are worth a part, or half of the part's)
    /// count as used now.
    void touch(const std::vector<uint64_t>& chain);

private:
    std::string dir_, parts_dir_, live_;
    PartLayout layout_;
    uint64_t budget_ = 0;
    int64_t next_id_ = 1;    // above every id and use there is
    int64_t unmarked_ = 0;   // the parts without a codec mark the last scan found (said once a change)
    std::vector<PartInfo> parts_;
    basalt::platform::FileLock lock_;

    std::string path(int64_t id, const char* ext) const;
    uint64_t record_offset(const PartInfo& p, int64_t block) const;
    uint64_t keys_bytes(int64_t blocks) const;
    bool write_meta(const PartInfo& p, uint64_t record_file_bytes) const;
};

}  // namespace basalt::core::kv_tiers
