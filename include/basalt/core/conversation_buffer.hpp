#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

namespace basalt::core {

/// Where the bytes of a deferred buffer are (a conversation read back from disk while RAM is short): `read` hands
/// [offset, offset + count) of buffer `which` to `fn(pointer, n, absolute offset)` piece by piece, in order, each
/// piece checked; false on a read or check that fails, or when `fn` returns false.
struct ConversationDeferred {
    virtual ~ConversationDeferred() = default;
    virtual bool read(size_t which, size_t offset, size_t count,
                      const std::function<bool(const uint8_t*, size_t, size_t)>& fn) const = 0;
};

// Snapshot-owned host storage. Appending never relocates existing payloads;
// only the small segment directory can move. No sharing or copy-on-write is
// needed because a parked image and its retained active buffers have one owner.
// A deferred buffer holds no bytes: its reads go to its source (it takes no RAM until a visit, and then only the
// source's read piece); writing to it is not possible, and a resize turns it into an ordinary, empty buffer first.
class ConversationBuffer {
public:
    static constexpr size_t segment_bytes = 16 * 1024 * 1024;
    ConversationBuffer() = default;
    /// `n` bytes that stay in `source` (its buffer `which`) until read.
    void defer(std::shared_ptr<const ConversationDeferred> source, size_t which, size_t n) {
        segments_.clear();
        deferred_ = std::move(source);
        which_ = which;
        size_ = n;
    }
    bool deferred() const { return deferred_ != nullptr; }
    ConversationBuffer(std::initializer_list<uint8_t> values) {
        resize(values.size());
        visit(0, size(), [&](uint8_t* p, size_t n, size_t at) {
            std::memcpy(p, values.begin() + at, n);
            return true;
        });
    }
    ConversationBuffer(const ConversationBuffer&) = default;
    ConversationBuffer& operator=(const ConversationBuffer&) = default;
    ConversationBuffer(ConversationBuffer&& other) noexcept
        : segments_(std::move(other.segments_)), size_(std::exchange(other.size_, 0)),
          deferred_(std::move(other.deferred_)), which_(other.which_) {}
    ConversationBuffer& operator=(ConversationBuffer&& other) noexcept {
        if (this == &other) return *this;
        segments_ = std::move(other.segments_);
        size_ = std::exchange(other.size_, 0);
        deferred_ = std::move(other.deferred_);
        which_ = other.which_;
        return *this;
    }

    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    size_t bytes() const {
        size_t n = segments_.capacity() * sizeof(Segment);
        for (const auto& segment : segments_) n += segment.capacity();
        return n;
    }
    // Includes the old directory while reserve allocates its replacement.
    // Saturation makes an overflowing estimate fail admission before resize.
    size_t allocation_peak(size_t n) const {
        size_t total = bytes();
        if (n <= size_) return total;
        const size_t spare = segments_.empty() ? 0 : segments_.back().capacity() - segments_.back().size();
        const size_t extra = n - size_ - std::min(n - size_, spare);
        const size_t full = extra / segment_bytes, tail = extra % segment_bytes;
        if (!add(total, full * segment_bytes)) return SIZE_MAX;
        if (tail && !add(total, segment_capacity(tail, full ? segment_bytes :
                segments_.empty() ? 0 : segments_.back().capacity(), size_ != 0))) return SIZE_MAX;
        size_t count = segments_.size();
        if (!add(count, full + (tail != 0))) return SIZE_MAX;
        if (count > segments_.capacity() &&
            (count > SIZE_MAX / sizeof(Segment) || !add(total, count * sizeof(Segment)))) return SIZE_MAX;
        return total;
    }
    void resize(size_t n, uint8_t value = 0) { undefer(); grow_or_shrink(n, &value); }
    /// The same without writing the new bytes: for a caller that overwrites every one of them (a read from a file).
    void resize_for_overwrite(size_t n) { undefer(); grow_or_shrink(n, nullptr); }
    void pop_back() { resize(size_ - 1); }

    // fn(pointer, count, absolute_offset); false aborts a transfer immediately. (A deferred buffer cannot be written.)
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) {
        if (deferred_) return false;
        return visit_impl(*this, offset, count, fn);
    }
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) const {
        if (deferred_) {
            if (offset > size_ || count > size_ - offset) return false;
            if (!count) return true;
            return deferred_->read(which_, offset, count, [&](const uint8_t* p, size_t n, size_t at) { return fn(p, n, at); });
        }
        return visit_impl(*this, offset, count, fn);
    }
    bool read(void* target, size_t offset, size_t count) const {
        return visit(offset, count, [&](const uint8_t* p, size_t n, size_t at) {
            std::memcpy(static_cast<uint8_t*>(target) + at - offset, p, n);
            return true;
        });
    }
    bool operator==(const ConversationBuffer& other) const {
        if (size_ != other.size_) return false;
        if (deferred_ || other.deferred_) {   // compared through reads, a piece at a time
            std::vector<uint8_t> theirs;
            return visit(0, size_, [&](const uint8_t* p, size_t n, size_t at) {
                theirs.resize(n);
                return other.read(theirs.data(), at, n) && std::memcmp(p, theirs.data(), n) == 0;
            });
        }
        size_t a = 0, b = 0, x = 0, y = 0;
        while (a < segments_.size() && b < other.segments_.size()) {
            const auto& left = segments_[a];
            const auto& right = other.segments_[b];
            const size_t n = std::min(left.size() - x, right.size() - y);
            if (std::memcmp(left.data() + x, right.data() + y, n)) return false;
            x += n; y += n;
            if (x == left.size()) { ++a; x = 0; }
            if (y == right.size()) { ++b; y = 0; }
        }
        return true;
    }

private:
    // a segment's bytes are written by the caller (a fill value or a copy), never zeroed first by the vector itself
    template <class T>
    struct NoInit : std::allocator<T> {
        template <class U> struct rebind { using other = NoInit<U>; };
        NoInit() = default;
        template <class U> NoInit(const NoInit<U>&) noexcept {}
        template <class U> void construct(U* p) { ::new (static_cast<void*>(p)) U; }
        template <class U, class... A> void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
    };
    using Segment = std::vector<uint8_t, NoInit<uint8_t>>;
    // A deferred buffer that is resized becomes an ordinary one holding its bytes: read through the source (a read
    // that fails leaves zeros, as no path resizes a restored image today).
    void undefer() {
        if (!deferred_) return;
        const auto source = std::move(deferred_);
        const size_t which = which_, n = size_;
        deferred_.reset();
        segments_.clear();
        size_ = 0;
        grow_or_shrink(n, nullptr);
        for (auto& segment : segments_) std::memset(segment.data(), 0, segment.size());
        (void) source->read(which, 0, n, [&](const uint8_t* p, size_t c, size_t at) {
            return visit_impl(*this, at, c, [&](uint8_t* q, size_t m, size_t at2) {
                std::memcpy(q, p + (at2 - at), m);
                return true;
            });
        });
    }
    void grow_or_shrink(size_t n, const uint8_t* value) {
        if (n > size_) {
            const bool growing = size_ != 0;
            const size_t spare = segments_.empty() ? 0 : segments_.back().capacity() - segments_.back().size();
            const size_t extend = std::min(n - size_, spare);
            const size_t extra = n - size_ - extend;
            segments_.reserve(segments_.size() + extra / segment_bytes + (extra % segment_bytes != 0));
            if (extend) {
                if (value) segments_.back().resize(segments_.back().size() + extend, *value);
                else segments_.back().resize(segments_.back().size() + extend);
                size_ += extend;
            }
            while (size_ < n) {
                const size_t count = std::min(segment_bytes, n - size_);
                const size_t previous = segments_.empty() ? 0 : segments_.back().capacity();
                Segment segment;
                segment.reserve(segment_capacity(count, previous, growing));
                if (value) segment.resize(count, *value);
                else segment.resize(count);
                segments_.push_back(std::move(segment));
                size_ += count;
            }
        } else {
            while (!segments_.empty() && size_ - segments_.back().size() >= n) {
                size_ -= segments_.back().size();
                segments_.pop_back();
            }
            if (size_ > n) segments_.back().resize(segments_.back().size() - (size_ - n));
            size_ = n;
        }
    }
    // A fresh capture allocates exactly its payload. Later appends reserve
    // geometrically growing segments, bounded by 16 MiB. Small chat turns then
    // extend the final allocation instead of adding one transfer per turn.
    static size_t segment_capacity(size_t count, size_t previous, bool growing) {
        if (!growing) return count;
        return std::max(count, std::min(segment_bytes, std::max<size_t>(65536, std::min(previous, segment_bytes/2)*2)));
    }
    static bool add(size_t& n, size_t extra) {
        if (extra > SIZE_MAX - n) return false;
        n += extra;
        return true;
    }
    template<class Self, class Fn> static bool visit_impl(Self& self, size_t offset, size_t count, Fn fn) {
        if (offset > self.size_ || count > self.size_ - offset) return false;
        size_t begin = 0;
        for (auto& segment : self.segments_) {
            if (!count) break;
            const size_t end = begin + segment.size();
            if (offset < end) {
                const size_t n = std::min(count, end - offset);
                if (!fn(segment.data() + offset - begin, n, offset)) return false;
                offset += n; count -= n;
            }
            begin = end;
        }
        return count == 0;
    }
    std::vector<Segment> segments_;
    size_t size_ = 0;
    std::shared_ptr<const ConversationDeferred> deferred_;
    size_t which_ = 0;
};

} // namespace basalt::core
