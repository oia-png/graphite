// src/core/table_rows.cpp - see include/basalt/core/table_rows.hpp.
#include "basalt/core/table_rows.hpp"

#include "basalt/platform/memory.hpp"

#include <algorithm>

namespace basalt::core {

bool TableRows::open(const std::string& path, uint64_t off, int64_t rows, size_t row_bytes, int keep, std::string& err) {
    close();
    if (rows < 1 || rows > INT32_MAX || row_bytes < 1) {
        err = "a table without rows";
        return false;
    }
    keep = (int) std::min<int64_t>(std::max(keep, 1), rows);
    mem_ = (uint8_t*) platform::alloc_aligned((size_t) keep * row_bytes, 64);
    if (!mem_) {
        err = "no memory for a table's rows";
        return false;
    }
    path_ = path;
    off_ = off;
    rows_ = rows;
    row_bytes_ = row_bytes;
    at_.assign((size_t) rows, -1);
    owner_.assign((size_t) keep, -1);
    used_.assign((size_t) keep, 0);
    prev_.resize((size_t) keep);
    next_.resize((size_t) keep);
    for (int i = 0; i < keep; ++i) prev_[(size_t) i] = i - 1, next_[(size_t) i] = i + 1 < keep ? i + 1 : -1;
    first_ = 0;
    last_ = keep - 1;
    return true;
}

void TableRows::close() {
    reads_.reset();
    if (mem_) platform::free_aligned(mem_);
    mem_ = nullptr;
    cached_ = false;
    rows_ = 0;
    row_bytes_ = 0;
    at_.clear();
    owner_.clear();
    used_.clear();
    prev_.clear();
    next_.clear();
    first_ = last_ = -1;
    batch_no_ = 0;
}

void TableRows::to_front(int32_t p) {
    if (p == first_) return;
    const int32_t a = prev_[(size_t) p], b = next_[(size_t) p];
    next_[(size_t) a] = b;   // (p is not the first)
    (b >= 0 ? prev_[(size_t) b] : last_) = a;
    prev_[(size_t) p] = -1;
    next_[(size_t) p] = first_;
    prev_[(size_t) first_] = p;
    first_ = p;
}

bool TableRows::open_reads(std::string& err) {
    if (reads_) return true;
    reads_.emplace();
    // a row and its ends in one read, where it fits. Through the file cache a read may block the thread that issues it: the
    // stream's own thread does
    const uint64_t piece = std::min<uint64_t>(((uint64_t) row_bytes_ + 2 * 4096 - 1) / 4096 * 4096, FileReads::kMaxPiece);
    if (!reads_->open(path_, -1, err, /*mapped_elsewhere=*/cached_, FileReads::kMaxDepth, (uint32_t) piece, 0, /*driven=*/!cached_)) {
        reads_.reset();
        return false;
    }
    return true;
}

bool TableRows::read(const int32_t* ids, int n, const Take& take, std::string& err) {
    std::lock_guard<std::mutex> g(mu_);
    for (int i = 0; i < n;) {
        // the next rows, until every place holds one of them
        ++batch_no_;
        blobs_.clear();
        took_.clear();
        batch_.clear();
        bool ok = true;
        for (int j = i; j < n; ++j) {
            const int64_t r = ids[j];
            if (r < 0 || r >= rows_) {
                err = "row " + std::to_string(r) + " is outside a table of " + std::to_string(rows_);
                ok = false;
                break;
            }
            int32_t p = at_[(size_t) r];
            if (p < 0) {
                p = last_;   // the row named longest ago gives its place
                if (used_[(size_t) p] == batch_no_) break;
                if (const int32_t o = owner_[(size_t) p]; o >= 0) at_[(size_t) o] = -1;
                owner_[(size_t) p] = (int32_t) r;
                at_[(size_t) r] = p;
                blobs_.push_back({off_ + (uint64_t) r * row_bytes_, row_bytes_, mem_ + (size_t) p * row_bytes_});
                took_.push_back(p);
            }
            used_[(size_t) p] = batch_no_;
            to_front(p);
            batch_.push_back(p);
        }
        if (ok && !blobs_.empty() && (ok = open_reads(err))) {
            reads_->start(blobs_);
            if (std::string why; !(ok = reads_->wait(why))) err = "cannot read a table's rows from the pack";
        }
        if (!ok) {   // a place without its row's bytes holds none
            for (const int32_t p : took_) {
                at_[(size_t) owner_[(size_t) p]] = -1;
                owner_[(size_t) p] = -1;
            }
            return false;
        }
        for (size_t b = 0; b < batch_.size(); ++b) take(i + (int) b, mem_ + (size_t) batch_[b] * row_bytes_);
        i += (int) batch_.size();
        named_ += (int64_t) batch_.size();
        read_ += (int64_t) blobs_.size();
    }
    return true;
}

}  // namespace basalt::core
