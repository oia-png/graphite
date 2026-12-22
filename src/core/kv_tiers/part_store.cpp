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

bool starts_with(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

/// The meta of a part: false when it cannot be read or parsed.
bool read_meta(const std::string& path, int& format, int64_t& first, int64_t& end, uint64_t& rec, int64_t& layers,
               int64_t& dim, uint64_t& rec_bytes, uint64_t& key_bytes) {
    std::FILE* f = basalt::platform::open_file_utf8(path, "r");
    if (f == nullptr) return false;
    char line[256] = {};
    const bool got = std::fgets(line, sizeof line, f) != nullptr;
    std::fclose(f);
    if (!got) return false;
    std::istringstream in(line);
    std::vector<long long> v;
    for (long long x; in >> x;) v.push_back(x);
    if (v.size() == 8 && v[0] == 2) {
        format = 2;
        first = v[1], end = v[2], rec = (uint64_t) v[3], layers = v[4], dim = v[5];
        rec_bytes = (uint64_t) v[6], key_bytes = (uint64_t) v[7];
        return true;
    }
    if (v.size() == 5) {   // format 1: no version, no sizes
        format = 1;
        first = v[0], end = v[1], rec = (uint64_t) v[2], layers = v[3], dim = v[4];
        rec_bytes = key_bytes = 0;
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
    const int64_t at = p.format == 1 ? block : block - p.first;
    return (uint64_t) at * layout_.record_bytes;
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
        int format = 0;
        int64_t first = 0, end = 0, layers = 0, dim = 0;
        uint64_t rec = 0, rec_bytes = 0, key_bytes = 0;
        if (!read_meta(path(id, ".meta"), format, first, end, rec, layers, dim, rec_bytes, key_bytes)) continue;
        s.has_meta = true;
        if (rec != layout_.record_bytes || layers != layout_.layers || dim != layout_.key_dim || end <= first) continue;
        uint64_t have_rec = 0, have_keys = 0;
        (void) basalt::platform::file_size(path(id, ".kvtc"), have_rec);
        (void) basalt::platform::file_size(path(id, ".pool"), have_keys);
        const uint64_t want_keys = (uint64_t) (end - first) * (uint64_t) layers * (uint64_t) dim * 2;
        const uint64_t want_rec = format == 1 ? (uint64_t) end * rec : (uint64_t) (end - first) * rec;
        // format 2 names the sizes it wrote; a shorter file was cut by a power cut or a full disk
        s.usable = have_rec >= want_rec && have_keys >= want_keys &&
                   (format == 1 || (have_rec == rec_bytes && have_keys == key_bytes));
        s.info = {id, first, end, format};
        // the codec mark: another codec's records are not searched, nor are a part's without a mark (its codec is not
        // known: decoded with another basis they would be wrong K/V under the right keys)
        if (s.usable && layout_.codec != 0) {
            uint64_t mark = 0;
            const int m = read_mark(path(id, ".codec"), mark);
            if (m == 0) ++unmarked;
            if (m <= 0 || mark != layout_.codec) s.usable = false;
        }
    }
    if (unmarked > 0 && unmarked != unmarked_)
        basalt::log::warn("basalt", "K/V archive: %lld parts in %s have no codec mark (made before marks): not searched; "
                          "a part-<id>.codec holding the id of the codec they were made with makes one searchable",
                          (long long) unmarked, parts_dir_.c_str());
    unmarked_ = unmarked;
    uint64_t bytes = 0;
    for (const auto& [id, s] : stems) bytes += s.bytes;
    auto remove_stem = [&](int64_t id, const Stem& s) {
        bool gone = true;
        for (const char* ext : {".kvtc", ".pool", ".codec", ".meta"}) {
            uint64_t sz = 0;
            if (basalt::platform::file_size(path(id, ext), sz) && !basalt::platform::remove_file(path(id, ext))) gone = false;
        }
        if (gone) bytes -= std::min(bytes, s.bytes);
        else basalt::log::warn("basalt", "K/V archive: part %lld could not be deleted", (long long) id);
    };
    // leftovers no meta claims go once they are old enough not to be another process's write in progress; over the
    // budget, in id order, the parts this run cannot search go first, then the oldest
    std::vector<std::pair<int64_t, const Stem*>> order;
    for (const auto& [id, s] : stems)
        if (!s.has_meta) {
            if (now - s.newest > kOrphanAgeSeconds) remove_stem(id, s);
        } else if (!s.usable) order.emplace_back(id, &s);
    for (const auto& [id, s] : stems)
        if (s.usable) order.emplace_back(id, &s);
    parts_.clear();
    for (const auto& [id, s] : order) {
        if (bytes > budget_) {
            remove_stem(id, *s);
            continue;
        }
        if (s->usable) parts_.push_back(s->info);
    }
}

bool PartStore::read_keys(const PartInfo& p, std::vector<uint16_t>& out) const {
    out.resize((size_t) ((p.end - p.first) * layout_.layers * layout_.key_dim));
    const int fd = basalt::platform::open_fd_utf8(path(p.id, ".pool"));
    if (fd < 0) return false;
    const bool ok = basalt::platform::pread_all(fd, out.data(), (uint64_t) out.size() * 2, 0);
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

bool PartStore::keep(int64_t first, int64_t end, const std::vector<uint16_t>& keys, int64_t& id, std::string& why) {
    if (!is_open()) {
        why = "the parts folder is not open";
        return false;
    }
    const uint64_t rec_bytes = (uint64_t) (end - first) * layout_.record_bytes, key_bytes = (uint64_t) keys.size() * 2;
    uint64_t live_bytes = 0;
    if (!basalt::platform::file_size(live_, live_bytes) || live_bytes < rec_bytes) {
        why = "the live records file is shorter than the conversation's blocks";
        return false;
    }
    id = next_id_++;
    const std::string rec = path(id, ".kvtc"), pool = path(id, ".pool"), meta = path(id, ".meta");
    auto undo = [&](const std::string& what) {
        (void) basalt::platform::remove_file(pool);
        (void) basalt::platform::remove_file(rec);
        (void) basalt::platform::remove_file(meta + ".tmp");
        (void) basalt::platform::remove_file(path(id, ".codec"));
        why = what;
        return false;
    };
    if (!write_all(pool, keys.data(), key_bytes)) return undo("writing " + pool + " failed");
    if (layout_.codec != 0) {
        const std::string mark = mark_text(layout_.codec);
        if (!write_all(path(id, ".codec"), mark.data(), mark.size()))
            return undo("writing the codec mark of part " + std::to_string(id) + " failed");
    }
    if (!basalt::platform::rename_replace(live_, rec)) return undo("moving the live records to " + rec + " failed");
    std::ostringstream m;
    m << 2 << ' ' << first << ' ' << end << ' ' << layout_.record_bytes << ' ' << layout_.layers << ' ' << layout_.key_dim
      << ' ' << live_bytes << ' ' << key_bytes << '\n';
    const std::string text = m.str();
    if (!write_all(meta + ".tmp", text.data(), text.size()) || !basalt::platform::rename_replace(meta + ".tmp", meta))
        return undo("writing " + meta + " failed");
    scan();
    return true;
}

}  // namespace basalt::core::kv_tiers
