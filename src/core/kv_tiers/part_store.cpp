// src/core/kv_tiers/part_store.cpp - the parts folder of the K/V tiers' archive (see part_store.hpp).
#include "basalt/core/kv_tiers/part_store.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/shared_memory.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>

namespace basalt::core::kv_tiers {
namespace {

constexpr int64_t kOrphanAgeSeconds = 60;   // a younger file no meta claims may be another process's write
constexpr uint64_t kCopyBytes = 8ull << 20; // a step of a records copy

bool starts_with(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

struct Meta {
    PartInfo part;               // (its id is the file's name)
    uint64_t record_bytes = 0;
    int64_t layers = 0, key_dim = 0;
    uint64_t records_bytes = 0, keys_bytes = 0;   // the files' sizes (format 1 names none)
    int64_t chain = 0;
};

/// The meta of part `id`: false when it cannot be read or parsed.
bool read_meta(const std::string& path, int64_t id, Meta& m) {
    std::FILE* f = basalt::platform::open_file_utf8(path, "r");
    if (f == nullptr) return false;
    char line[256] = {};
    while (std::fgets(line, sizeof line, f) != nullptr) {}   // the last line counts
    std::fclose(f);
    std::istringstream in(line);
    std::vector<long long> v;
    for (long long x; in >> x;) v.push_back(x);
    PartInfo& p = m.part;
    p.id = p.used = id;
    if (v.size() == 11 && v[0] == 3) {
        p.format = 3;
        p.first = v[1], p.end = v[2], p.lead = v[3], p.used = v[10];
        m.record_bytes = (uint64_t) v[4], m.layers = v[5], m.key_dim = v[6];
        m.records_bytes = (uint64_t) v[7], m.keys_bytes = (uint64_t) v[8], m.chain = v[9];
        return p.lead >= 0 && m.chain >= 0;
    }
    if (v.size() == 8 && v[0] == 2) {
        p.format = 2;
        p.first = v[1], p.end = v[2];
        m.record_bytes = (uint64_t) v[3], m.layers = v[4], m.key_dim = v[5];
        m.records_bytes = (uint64_t) v[6], m.keys_bytes = (uint64_t) v[7];
        return true;
    }
    if (v.size() == 5) {   // format 1: no version, no sizes
        p.format = 1;
        p.first = v[0], p.end = v[1];
        m.record_bytes = (uint64_t) v[2], m.layers = v[3], m.key_dim = v[4];
        return true;
    }
    return false;
}

bool write_all(const std::string& path, const void* data, uint64_t n) {
    const int fd = basalt::platform::open_write_utf8(path);
    if (fd < 0) return false;
    const bool ok = (n == 0 || basalt::platform::pwrite_all(fd, data, n, 0)) && basalt::platform::sync_fd(fd);
    basalt::platform::close_fd(fd);
    return ok;
}

bool read_all(const std::string& path, void* data, uint64_t n) {
    const int fd = basalt::platform::open_fd_utf8(path);
    if (fd < 0) return false;
    const bool ok = n == 0 || basalt::platform::pread_all(fd, data, n, 0);
    basalt::platform::close_fd(fd);
    return ok;
}

/// `n` bytes of `from`, from byte `at` on, as the file `to`.
bool copy_bytes(const std::string& from, uint64_t at, uint64_t n, const std::string& to) {
    const int in = basalt::platform::open_fd_utf8(from);
    if (in < 0) return false;
    const int out = basalt::platform::open_write_utf8(to);
    bool ok = out >= 0;
    std::vector<uint8_t> buf((size_t) std::min(n, kCopyBytes));
    for (uint64_t done = 0; ok && done < n;) {
        const uint64_t step = std::min(n - done, kCopyBytes);
        ok = basalt::platform::pread_all(in, buf.data(), step, at + done) &&
             basalt::platform::pwrite_all(out, buf.data(), step, done);
        done += step;
    }
    ok = ok && basalt::platform::sync_fd(out);
    if (out >= 0) basalt::platform::close_fd(out);
    basalt::platform::close_fd(in);
    return ok;
}

// A part's codec mark: 1 read into `id`, 0 no mark, -1 a mark that cannot be read.
int read_mark(const std::string& path, uint64_t& id) {
    uint64_t sz = 0;
    if (!basalt::platform::file_size(path, sz)) return 0;
    std::FILE* f = basalt::platform::open_file_utf8(path, "r");
    if (f == nullptr) return -1;
    char line[64] = {};
    const bool got = std::fgets(line, sizeof line, f) != nullptr;
    std::fclose(f);
    char* end = nullptr;
    id = got ? std::strtoull(line, &end, 16) : 0;
    return got && end != line ? 1 : -1;
}

std::string mark_text(uint64_t id) {
    char t[32];
    std::snprintf(t, sizeof t, "%016llx\n", (unsigned long long) id);
    return t;
}

// The order of use, the longest without it first. A part is in use as long as one that goes on from its blocks is, and
// comes after it: an ending goes before the beginning it needs.
void sort_by_use(std::vector<PartInfo>& parts, int64_t least) {
    std::stable_sort(parts.begin(), parts.end(), [](const PartInfo& a, const PartInfo& b) { return a.first > b.first; });
    std::vector<std::pair<int64_t, size_t>> use;
    for (const PartInfo& p : parts) use.emplace_back(p.used, use.size());
    for (size_t i = 0; i < parts.size(); ++i) {   // (what a part goes on from begins before it: later in this order)
        if (parts[i].first == 0 || parts[i].chain == nullptr) continue;
        for (size_t j = i + 1; j < parts.size(); ++j) {
            const BlockRange both = parts[j].shared_with(*parts[i].chain);
            if (std::min(both.end, parts[i].first) - both.first >= least) use[j].first = std::max(use[j].first, use[i].first);
        }
    }
    std::sort(use.begin(), use.end());
    std::vector<PartInfo> sorted;
    for (const auto& [when, i] : use) sorted.push_back(std::move(parts[i]));
    parts.swap(sorted);
}

}  // namespace

std::string live_records_path(const std::string& dir) {
    return dir + "/live-" + std::to_string(basalt::platform::process_id()) + ".kvtc";
}

std::string live_layer_path(const std::string& dir, int layer) {
    return dir + "/live-" + std::to_string(basalt::platform::process_id()) + "-L" + std::to_string(layer) + ".bin";
}

void remove_stale_live_files(const std::string& dir) {
    std::vector<basalt::platform::DirFile> files;
    if (!basalt::platform::list_files(dir, files)) return;
    const int64_t now = basalt::platform::file_time_now(), self = basalt::platform::process_id();
    for (const auto& f : files) {
        bool stale = false;
        if (starts_with(f.name, "live-")) {
            // live-<pid>.kvtc or live-<pid>-L<layer>.bin: its process's, kept while that process runs
            char* end = nullptr;
            const long long pid = std::strtoll(f.name.c_str() + 5, &end, 10);
            const std::string rest = end != nullptr ? std::string(end) : std::string();
            const bool ours = rest == ".kvtc" || (starts_with(rest, "-L") && rest.size() > 6 &&
                                                  rest.compare(rest.size() - 4, 4, ".bin") == 0);
            stale = ours && pid > 0 && pid != self && !basalt::platform::SharedMemoryRegion::pid_alive((uint64_t) pid);
        } else if (f.name == "kv-archive.kvtc" ||
                   (starts_with(f.name, "kv-archive-L") && f.name.size() > 4 &&
                    f.name.compare(f.name.size() - 4, 4, ".bin") == 0)) {
            stale = now - f.mtime > kOrphanAgeSeconds;   // earlier builds' live files: no owner named
        }
        if (stale) (void) basalt::platform::remove_file(dir + "/" + f.name);
    }
}

void remove_own_live_files(const std::string& dir) {
    std::vector<basalt::platform::DirFile> files;
    if (!basalt::platform::list_files(dir, files)) return;
    const std::string own = "live-" + std::to_string(basalt::platform::process_id());
    for (const auto& f : files)
        if (f.name == own + ".kvtc" || starts_with(f.name, (own + "-L").c_str()))
            (void) basalt::platform::remove_file(dir + "/" + f.name);
}

std::string PartStore::path(int64_t id, const char* ext) const {
    return parts_dir_ + "/part-" + std::to_string(id) + ext;
}

uint64_t PartStore::record_offset(const PartInfo& p, int64_t block) const {
    const int64_t at = p.format == 1 ? block : block - p.first + p.lead;
    return (uint64_t) at * layout_.record_bytes;
}

uint64_t PartStore::keys_bytes(int64_t blocks) const {
    return (uint64_t) (blocks * layout_.layers * layout_.key_dim) * 2;
}

bool PartStore::write_meta(const PartInfo& p, uint64_t record_file_bytes) const {
    std::ostringstream m;
    m << "0 0 0 0 0\n" << 3 << ' ' << p.first << ' ' << p.end << ' ' << p.lead << ' ' << layout_.record_bytes << ' '
      << layout_.layers << ' ' << layout_.key_dim << ' ' << record_file_bytes << ' ' << keys_bytes(p.end - p.first) << ' '
      << (p.chain ? p.chain->size() : 0) << ' ' << p.used << '\n';
    const std::string text = m.str(), to = path(p.id, ".meta"), tmp = to + ".tmp";
    if (write_all(tmp, text.data(), text.size()) && basalt::platform::rename_replace(tmp, to)) return true;
    (void) basalt::platform::remove_file(tmp);
    return false;
}

bool PartStore::open(const std::string& dir, const PartLayout& layout, uint64_t budget_bytes, std::string& err) {
    dir_.clear();
    parts_.clear();
    if (!basalt::platform::make_dirs(dir + "/parts")) {
        err = "K/V archive: cannot create " + dir + "/parts";
        return false;
    }
    close();
    if (!basalt::platform::try_lock_file(dir + "/parts/.lock", lock_)) {
        err = "K/V archive: another engine keeps its parts in " + dir;
        return false;
    }
    dir_ = dir;
    parts_dir_ = dir + "/parts";
    live_ = live_records_path(dir);
    layout_ = layout;
    budget_ = budget_bytes;
    remove_stale_live_files(dir);
    scan();
    return true;
}

void PartStore::close() {
    basalt::platform::unlock_file(lock_);
    lock_ = basalt::platform::FileLock{};
    dir_.clear();
    parts_dir_.clear();
    live_.clear();
    parts_.clear();
}

void PartStore::scan() {
    if (!is_open()) return;
    struct Stem {
        uint64_t bytes = 0;
        int64_t newest = 0;
        bool has_meta = false, usable = false;
        PartInfo info;
    };
    std::map<int64_t, Stem> stems;
    std::vector<basalt::platform::DirFile> files;
    (void) basalt::platform::list_files(parts_dir_, files);
    for (const auto& f : files) {
        if (!starts_with(f.name, "part-")) continue;
        const int64_t id = std::atoll(f.name.c_str() + 5);
        if (id <= 0) continue;
        Stem& s = stems[id];
        s.bytes += f.bytes;
        s.newest = std::max(s.newest, f.mtime);
    }
    const int64_t now = basalt::platform::file_time_now();
    int64_t unmarked = 0;
    for (auto& [id, s] : stems) {
        next_id_ = std::max(next_id_, id + 1);
        Meta m;
        if (!read_meta(path(id, ".meta"), id, m)) continue;
        s.has_meta = true;
        s.info = m.part;
        PartInfo& p = s.info;
        next_id_ = std::max(next_id_, p.used + 1);
        if (m.record_bytes != layout_.record_bytes || m.layers != layout_.layers || m.key_dim != layout_.key_dim ||
            p.end <= p.first)
            continue;
        uint64_t have_rec = 0, have_keys = 0;
        (void) basalt::platform::file_size(path(id, ".kvtc"), have_rec);
        (void) basalt::platform::file_size(path(id, ".pool"), have_keys);
        // the meta names the sizes written; a shorter file was cut by a power cut or a full disk
        s.usable = have_rec >= record_offset(p, p.end) && have_keys >= keys_bytes(p.end - p.first) &&
                   (p.format == 1 || (have_rec == m.records_bytes && have_keys == m.keys_bytes));
        // the codec mark: another codec's records are not searched, nor are a part's without a mark (its codec is not
        // known: decoded with another basis they would be wrong K/V under the right keys)
        if (s.usable && layout_.codec != 0) {
            uint64_t mark = 0;
            const int marked = read_mark(path(id, ".codec"), mark);
            if (marked == 0) ++unmarked;
            if (marked <= 0 || mark != layout_.codec) s.usable = false;
        }
        if (!s.usable || m.chain == 0) continue;
        for (const PartInfo& q : parts_)
            if (q.id == id && q.chain && (int64_t) q.chain->size() == m.chain) p.chain = q.chain;
        if (p.chain == nullptr) {   // (one that cannot be read: the part's tokens are not known)
            auto chain = std::make_shared<std::vector<uint64_t>>();
            uint64_t bytes = 0;
            if (basalt::platform::file_size(path(id, ".tokens"), bytes) && bytes == (uint64_t) m.chain * 8) {
                chain->resize((size_t) m.chain);
                if (read_all(path(id, ".tokens"), chain->data(), bytes)) p.chain = chain;
            }
        }
    }
    if (unmarked > 0 && unmarked != unmarked_)
        basalt::log::warn("basalt", "K/V archive: %lld parts in %s have no codec mark (made before marks): not searched; "
                          "a part-<id>.codec holding the id of the codec they were made with makes one searchable",
                          (long long) unmarked, parts_dir_.c_str());
    unmarked_ = unmarked;
    uint64_t bytes = 0;
    for (const auto& [id, s] : stems) bytes += s.bytes;
    // the meta first: a deletion cut short leaves files no meta claims
    auto remove_stem = [&](int64_t id, const Stem& s) {
        bool gone = true;
        for (const char* ext : {".meta", ".meta.tmp", ".tokens", ".codec", ".pool", ".kvtc"}) {
            uint64_t sz = 0;
            if (gone && basalt::platform::file_size(path(id, ext), sz) && !basalt::platform::remove_file(path(id, ext)))
                gone = false;
        }
        if (gone) bytes -= std::min(bytes, s.bytes);
        else basalt::log::warn("basalt", "K/V archive: part %lld could not be deleted", (long long) id);
    };
    std::vector<int64_t> order;   // the searchable parts by age
    for (const auto& [id, s] : stems) {
        if (s.usable) order.push_back(id);
        // leftovers no meta claims go once they are old enough not to be another process's write in progress
        else if (!s.has_meta && now - s.newest > kOrphanAgeSeconds) remove_stem(id, s);
    }
    // a part goes when the others hold its blocks, but for fewer than are worth a part
    for (size_t i = 0; i < order.size();) {
        const Stem& s = stems[order[i]];
        std::vector<BlockRange> own{{s.info.first, s.info.end}};
        if (s.info.chain)
            for (int64_t other : order)
                if (other != order[i]) cut_range(own, stems[other].info.shared_with(*s.info.chain));
        if (blocks_in(own) >= std::min(std::max<int64_t>(layout_.least, 1), s.info.end - s.info.first)) {
            ++i;
            continue;
        }
        remove_stem(order[i], s);
        order.erase(order.begin() + (std::ptrdiff_t) i);
    }
    // over the budget the parts this run cannot search go first, then the ones longest without use
    for (const auto& [id, s] : stems)
        if (s.has_meta && !s.usable && bytes > budget_) remove_stem(id, s);
    parts_.clear();
    for (int64_t id : order) parts_.push_back(stems[id].info);
    sort_by_use(parts_, std::max<int64_t>(layout_.least, 1));
    size_t gone = 0;
    for (; gone < parts_.size() && bytes > budget_; ++gone) remove_stem(parts_[gone].id, stems[parts_[gone].id]);
    parts_.erase(parts_.begin(), parts_.begin() + (std::ptrdiff_t) gone);
}

bool PartStore::read_keys(const PartInfo& p, int64_t first, int64_t end, std::vector<uint16_t>& out) const {
    if (first < p.first || end > p.end || first >= end) return false;
    out.resize((size_t) ((end - first) * layout_.layers * layout_.key_dim));
    const int fd = basalt::platform::open_fd_utf8(path(p.id, ".pool"));
    if (fd < 0) return false;
    const uint64_t row = (uint64_t) layout_.key_dim * 2, n = (uint64_t) (end - first) * row;
    bool ok = true;
    for (int64_t l = 0; l < layout_.layers && ok; ++l)
        ok = basalt::platform::pread_all(fd, (uint8_t*) out.data() + (uint64_t) l * n, n,
                                         (uint64_t) (l * (p.end - p.first) + first - p.first) * row);
    basalt::platform::close_fd(fd);
    return ok;
}

bool PartStore::read_records(const PartInfo& p, const int64_t* blocks, int64_t n, uint8_t* out) const {
    if (n <= 0) return true;
    const int fd = basalt::platform::open_fd_utf8(path(p.id, ".kvtc"));
    if (fd < 0) return false;
    bool ok = true;
    for (int64_t i = 0; i < n && ok; ++i)
        ok = blocks[i] >= p.first && blocks[i] < p.end &&
             basalt::platform::pread_all(fd, out + i * layout_.record_bytes, layout_.record_bytes,
                                         record_offset(p, blocks[i]));
    basalt::platform::close_fd(fd);
    return ok;
}

int64_t PartStore::plan(const std::vector<uint64_t>& chain, int64_t end) const {
    std::vector<BlockRange> fresh{{0, end}}, left{{0, end}};
    for (const PartInfo& p : parts_) {
        const BlockRange both = p.shared_with(chain);
        cut_range(fresh, both);
        if (p.end - both.end >= layout_.least) cut_range(left, both);
    }
    if (blocks_in(fresh) == 0 || blocks_in(left) < std::max<int64_t>(layout_.least, 1)) return end;
    return left.front().first;
}

bool PartStore::keep(int64_t first, int64_t end, const std::vector<uint64_t>& chain, const std::vector<uint16_t>& keys,
                     int64_t& id, std::string& why) {
    if (!is_open()) {
        why = "the parts folder is not open";
        return false;
    }
    uint64_t live_bytes = 0;
    if (!basalt::platform::file_size(live_, live_bytes) || live_bytes < (uint64_t) end * layout_.record_bytes) {
        why = "the live records file is shorter than the conversation's blocks";
        return false;
    }
    id = next_id_++;
    PartInfo p;
    p.id = p.used = id;
    p.first = first;
    p.end = end;
    p.chain = std::make_shared<std::vector<uint64_t>>(chain);
    const std::string rec = path(id, ".kvtc"), pool = path(id, ".pool"), tokens = path(id, ".tokens");
    auto undo = [&](const std::string& what) {
        for (const std::string& f : {pool, rec, tokens, path(id, ".codec")}) (void) basalt::platform::remove_file(f);
        why = what;
        return false;
    };
    if (!write_all(pool, keys.data(), (uint64_t) keys.size() * 2)) return undo("writing " + pool + " failed");
    if (!chain.empty() && !write_all(tokens, chain.data(), (uint64_t) chain.size() * 8))
        return undo("writing " + tokens + " failed");
    if (layout_.codec != 0) {
        const std::string mark = mark_text(layout_.codec);
        if (!write_all(path(id, ".codec"), mark.data(), mark.size()))
            return undo("writing the codec mark of part " + std::to_string(id) + " failed");
    }
    uint64_t rec_bytes = (uint64_t) (end - first) * layout_.record_bytes;
    if (end - first < first) {   // the smaller share is copied; else the records before it stay in the file, unused
        if (!copy_bytes(live_, (uint64_t) first * layout_.record_bytes, rec_bytes, rec)) return undo("writing " + rec + " failed");
    } else {
        p.lead = first;
        rec_bytes = (uint64_t) end * layout_.record_bytes;
        // (records past the end are of text the conversation was cut back from)
        if (live_bytes > rec_bytes && !basalt::platform::cut_file(live_, rec_bytes)) return undo("cutting " + live_ + " failed");
        if (!basalt::platform::rename_replace(live_, rec)) return undo("moving the live records to " + rec + " failed");
    }
    if (!write_meta(p, rec_bytes)) return undo("writing the meta of part " + std::to_string(id) + " failed");
    scan();
    return true;
}

void PartStore::touch(const std::vector<uint64_t>& chain) {
    for (PartInfo& p : parts_) {
        const int64_t has = p.shared_with(chain).size();
        if (has == 0 || (has < layout_.least && 2 * has < p.end - p.first)) continue;
        uint64_t rec_bytes = 0;
        PartInfo now = p;
        now.used = next_id_++;
        if (basalt::platform::file_size(path(p.id, ".kvtc"), rec_bytes) && write_meta(now, rec_bytes)) p = now;
    }
    sort_by_use(parts_, std::max<int64_t>(layout_.least, 1));
}

}  // namespace basalt::core::kv_tiers
