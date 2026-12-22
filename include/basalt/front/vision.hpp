// include/basalt/front/vision.hpp - images in the native front (docs/design/native-front.md), the engine's own encoder
// (`--vision`, serve/engine/vision.py EngineVision): an image's bytes from a data: URL or a local file, checked to be a
// format the engine decodes (JPEG, PNG, BMP, GIF), encoded by the engine (ENC) into a .part of rows, cached by the bytes'
// SHA-256 up to a size, and a request's images joined into one embeddings file in prompt order for GENI.
#pragma once

#include "basalt/front/engine.hpp"
#include "basalt/front/json.hpp"
#include "basalt/platform/file.hpp"

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::front {

/// The SHA-256 of `data`, as hex.
std::string sha256_hex(const std::string& data);
/// Standard or URL-safe base64; false on bad input.
bool base64_decode(const std::string& in, std::string& out);
/// Removes from the folder `temp` the image folders of servers that ended without doing it (a crash), and returns how
/// many. A folder is one of those when it has a Vision's name, is no link, holds nothing but a Vision's own files, and
/// its owner file names a process that is gone and is not locked. Any other is left as it is.
size_t remove_ended_image_folders(const std::string& temp);

class Vision {
public:
    /// `cache_bytes`: how much the encoded images kept for later requests may take on disk, the least recently used
    /// going first; the default is room for about 64 images.
    explicit Vision(uint64_t cache_bytes = (uint64_t) 1 << 30);
    ~Vision();
    /// An image part's bytes (OpenAI image_url, input_image, Anthropic image source); false with `err`.
    /// `local`: the request is from this machine (serve/security.py remote_reason); only then is a local path read.
    bool read(const Json& part, std::string& bytes, std::string& err, bool local = true);
    /// The request's images through the engine's encoder (`engine` must be idle): the joined embeddings file and each
    /// image's token count. False with `err` (a refused image is the client's fault: `request_fault`). The file at `path`
    /// (which may be there after a failure too) is the caller's to delete once the request has run.
    bool encode(Engine& engine, const std::vector<std::string>& images, std::string& path, std::vector<int64_t>& counts,
                std::string& err, bool& request_fault);
    const std::string& dir() const { return dir_; }

private:
    void evict(const std::vector<std::string>& keep);   // the cache back within its size, `keep` left alone
    std::string dir_;
    platform::FileLock owner_;   // its owner file, locked while this process lives (remove_ended_image_folders)
    uint64_t cache_bytes_;
    std::mutex mu_;   // one request encodes at a time: what it found in the cache stays until its file is joined
    struct Entry {
        std::string path;
        int64_t tokens = 0;
        uint64_t bytes = 0, used = 0;   // its size, and when it last served a request (a count)
    };
    uint64_t uses_ = 0;
    std::map<std::string, Entry> cache_;   // sha256 -> the encoded image's file
};

}  // namespace basalt::front
