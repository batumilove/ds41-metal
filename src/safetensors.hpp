#pragma once
#include "engram_blocks.hpp"
#include <memory>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace ds41 {

enum class DType : uint8_t {
    F32 = 0,
    BF16 = 1,
    F16 = 2,
    F8_E4M3 = 3,
    F8_E8M0 = 4,
    I8 = 5,
    U8 = 6,
    I32 = 7,
    I64 = 8,
    UNKNOWN = 255
};

inline DType parse_dtype(std::string_view s) {
    if (s == "F32") return DType::F32;
    if (s == "BF16") return DType::BF16;
    if (s == "F16") return DType::F16;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    if (s == "F8_E8M0") return DType::F8_E8M0;
    if (s == "I8") return DType::I8;
    if (s == "U8") return DType::U8;
    if (s == "I32") return DType::I32;
    if (s == "I64") return DType::I64;
    return DType::UNKNOWN;
}

struct TensorInfo {
    std::string name;
    std::string file;
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    uint64_t data_offset = 0; // absolute byte offset in shard file
    uint64_t nbytes = 0;
};

// Tiny fast JSON scanner tailored for safetensors headers & index.json
class JsonScanner {
    const char* p_;
    const char* end_;
public:
    JsonScanner(const char* data, size_t len) : p_(data), end_(data + len) {}
    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }
    bool eof() { skip_ws(); return p_ >= end_; }
    char peek() { skip_ws(); return p_ < end_ ? *p_ : 0; }
    bool consume(char c) {
        skip_ws();
        if (p_ < end_ && *p_ == c) { ++p_; return true; }
        return false;
    }
    bool parse_string(std::string& out) {
        skip_ws();
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        while (p_ < end_ && *p_ != '"') {
            if (*p_ == '\\' && p_ + 1 < end_) {
                ++p_;
                out.push_back(*p_++);
            } else {
                out.push_back(*p_++);
            }
        }
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        return true;
    }
    bool parse_uint64(uint64_t& out) {
        skip_ws();
        if (p_ >= end_ || *p_ < '0' || *p_ > '9') return false;
        uint64_t v = 0;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
            v = v * 10 + uint64_t(*p_ - '0');
            ++p_;
        }
        out = v;
        return true;
    }
    void skip_value() {
        skip_ws();
        if (p_ >= end_) return;
        char c = *p_;
        if (c == '"') {
            std::string tmp;
            parse_string(tmp);
        } else if (c == '{') {
            ++p_;
            if (consume('}')) return;
            while (p_ < end_) {
                std::string k;
                parse_string(k);
                consume(':');
                skip_value();
                if (consume('}')) return;
                consume(',');
            }
        } else if (c == '[') {
            ++p_;
            if (consume(']')) return;
            while (p_ < end_) {
                skip_value();
                if (consume(']')) return;
                consume(',');
            }
        } else {
            while (p_ < end_ && *p_ != ',' && *p_ != '}' && *p_ != ']' && *p_ != ' ' && *p_ != '\n' && *p_ != '\r' && *p_ != '\t')
                ++p_;
        }
    }
};

struct SafetensorsRepo {
    std::string model_dir;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::unordered_map<std::string, std::shared_ptr<EngramBlocks>> blocked;
    std::vector<std::string> shard_files;

    bool load_index(const std::string& dir) {
        model_dir = dir;
        blocked.clear();
        std::string idx_path = dir + "/model.safetensors.index.json";
        int fd = ::open(idx_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        fstat(fd, &st);
        std::string buf(st.st_size, '\0');
        ssize_t got = ::pread(fd, buf.data(), st.st_size, 0);
        ::close(fd);
        if (got != st.st_size) return false;

        std::unordered_map<std::string, bool> shard_set;
        JsonScanner js(buf.data(), buf.size());
        if (!js.consume('{')) return false;
        while (!js.eof()) {
            std::string key;
            if (!js.parse_string(key)) break;
            js.consume(':');
            if (key == "weight_map") {
                if (!js.consume('{')) return false;
                while (!js.eof()) {
                    if (js.peek() == '}') { js.consume('}'); break; }
                    std::string tname, fname;
                    js.parse_string(tname);
                    js.consume(':');
                    js.parse_string(fname);
                    shard_set[fname] = true;
                    js.consume(',');
                }
            } else {
                js.skip_value();
            }
            if (js.consume('}')) break;
            js.consume(',');
        }
        shard_files.clear();
        for (auto& kv : shard_set) shard_files.push_back(kv.first);

        // Parse each shard's header (fast: only reads the tiny JSON header of each file)
        for (const auto& fn : shard_files) {
            if (!parse_shard_header(fn)) return false;
        }
        return true;
    }

    bool parse_shard_header(const std::string& fn) {
        std::string path = model_dir + "/" + fn;
        // A view sidecar contains the release names, layouts and absolute offsets
        // for an existing, read-only oQ4e shard. Original HF files still work.
        const auto view_path = path + ".view";
        int fd = ::open(view_path.c_str(), O_RDONLY);
        const bool view = fd >= 0;
        if (!view) fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat data_stat{};
        std::shared_ptr<EngramBlocks> blocks;
        if (::stat(path.c_str(), &data_stat) != 0) {
            // Only offset views over pure Engram shards may use this storage.
            // A broken link or an inaccessible original must still be an error.
            if (!view || errno!=ENOENT || ::lstat(path.c_str(), &data_stat)==0 || errno!=ENOENT) {
                ::close(fd); return false;
            }
            blocks=std::make_shared<EngramBlocks>();
            if (!blocks->open(path+".ds41z")) { ::close(fd); return false; }
            data_stat.st_size=off_t(blocks->size());
        }
        uint64_t hdr_len = 0;
        if (::pread(fd, &hdr_len, 8, 0) != 8) { ::close(fd); return false; }
        if (hdr_len > 64 * 1024 * 1024) { ::close(fd); return false; }
        std::string hdr(hdr_len, '\0');
        if (::pread(fd, hdr.data(), hdr_len, 8) != (ssize_t)hdr_len) { ::close(fd); return false; }
        ::close(fd);

        uint64_t base_off = view ? 0 : 8 + hdr_len;
        unsigned packed_tensors=0;
        JsonScanner js(hdr.data(), hdr.size());
        if (!js.consume('{')) return false;
        while (!js.eof()) {
            if (js.peek() == '}') { js.consume('}'); break; }
            std::string tname;
            if (!js.parse_string(tname)) break;
            js.consume(':');
            if (tname == "__metadata__") {
                js.skip_value();
            } else {
                TensorInfo ti;
                ti.name = tname;
                ti.file = fn;
                if (!js.consume('{')) return false;
                while (!js.eof()) {
                    if (js.peek() == '}') { js.consume('}'); break; }
                    std::string field;
                    js.parse_string(field);
                    js.consume(':');
                    if (field == "dtype") {
                        std::string dt;
                        js.parse_string(dt);
                        ti.dtype = parse_dtype(dt);
                    } else if (field == "shape") {
                        js.consume('[');
                        while (!js.eof() && js.peek() != ']') {
                            uint64_t dim = 0;
                            js.parse_uint64(dim);
                            ti.shape.push_back((int64_t)dim);
                            js.consume(',');
                        }
                        js.consume(']');
                    } else if (field == "data_offsets") {
                        js.consume('[');
                        uint64_t s = 0, e = 0;
                        js.parse_uint64(s);
                        js.consume(',');
                        js.parse_uint64(e);
                        js.consume(']');
                        if (e < s || base_off > uint64_t(data_stat.st_size) ||
                            e > uint64_t(data_stat.st_size) - base_off) return false;
                        ti.data_offset = base_off + s;
                        ti.nbytes = e - s;
                    } else {
                        js.skip_value();
                    }
                    js.consume(',');
                }
                if (blocks) {
                    if (ti.name!="layers.1.engram.embed.weight" && ti.name!="layers.1.engram.embed.scale" &&
                        ti.name!="layers.14.engram.embed.weight" && ti.name!="layers.14.engram.embed.scale")
                        return false;
                    if (++packed_tensors>2 || tensors.count(ti.name)) return false;
                }
                tensors.emplace(ti.name, std::move(ti));
            }
            js.consume(',');
        }
        if (blocks) {
            if (packed_tensors!=2) return false;
            blocked.emplace(fn,std::move(blocks));
        }
        return true;
    }

    // F_NOCACHE pread directly into destination buffer (avoids polluting macOS unified page cache!)
    bool read_tensor(const std::string& name, void* dst, size_t max_bytes) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return false;
        const auto& ti = it->second;
        if (ti.nbytes > max_bytes) return false;
        auto packed=blocked.find(ti.file);
        if (packed!=blocked.end()) return packed->second->read(ti.data_offset,dst,ti.nbytes);
        std::string path = model_dir + "/" + ti.file;
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        ::fcntl(fd, F_NOCACHE, 1);
        size_t rem = ti.nbytes;
        uint64_t off = ti.data_offset;
        uint8_t* ptr = static_cast<uint8_t*>(dst);
        while (rem > 0) {
            size_t chunk = rem > (64ULL << 20) ? (64ULL << 20) : rem;
            ssize_t r = ::pread(fd, ptr, chunk, (off_t)off);
            if (r <= 0) { ::close(fd); return false; }
            ptr += r;
            off += (uint64_t)r;
            rem -= (size_t)r;
        }
        ::close(fd);
        return true;
    }
};

} // namespace ds41
