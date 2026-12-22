#pragma once
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <zlib.h>

namespace ds41 {
// Random-access, lossless storage for an entire immutable Engram shard.
// All logical offsets, including the original header, stay unchanged.
// Little-endian file header followed by a checked table of byte offsets
// and independent zlib streams. Each stream includes its Adler checksum.
class EngramBlocks {
    static constexpr uint64_t block = 16384;
    static constexpr uint64_t header = 64;
    int fd_ = -1;
    uint64_t bytes_ = 0;
    std::vector<uint64_t> offsets_;

    bool read_all(uint64_t pos, void* out, size_t size) const {
        auto* p = static_cast<uint8_t*>(out);
        while (size) {
            const ssize_t n = ::pread(fd_,p,size,off_t(pos));
            if (n<0 && errno==EINTR) continue;
            if (n<=0) return false;
            size-=size_t(n);
            p+=n;
            pos+=uint64_t(n);
        }
        return true;
    }
public:
    EngramBlocks() = default;
    EngramBlocks(const EngramBlocks&) = delete;
    EngramBlocks& operator=(const EngramBlocks&) = delete;
    ~EngramBlocks() { if (fd_>=0) ::close(fd_); }
    uint64_t size() const { return bytes_; }
    bool open(const std::string& path) {
        if (fd_>=0) return false;
        fd_=::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
        struct stat st{};
        uint64_t h[8]{};
        if (fd_<0 || ::fstat(fd_,&st) || !S_ISREG(st.st_mode) || st.st_size<0 ||
            !read_all(0,h,header) || std::memcmp(h,"DS41Z01\0",8) || h[1]==0 ||
            h[1]>(128ull<<30) || h[2]!=block || h[3]>UINT32_MAX) return false;
        const uint64_t count=(h[1]+block-1)/block;
        const size_t table_size=(count+1)*sizeof(uint64_t);
        if (header+table_size>=uint64_t(st.st_size)) return false;
        offsets_.resize(count+1);
        if (!read_all(header,offsets_.data(),table_size) ||
            ::crc32(0,reinterpret_cast<const Bytef*>(offsets_.data()),uInt(table_size))!=h[3] ||
            offsets_.front()!=header+table_size || offsets_.back()!=uint64_t(st.st_size)) return false;
        for (size_t i=0;i<count;++i) {
            if (offsets_[i]>=offsets_[i+1] || offsets_[i+1]-offsets_[i]>block+128)
                return false;
        }
        bytes_=h[1];
        return true;
    }
    bool read(uint64_t pos, void* out, size_t length) const {
        if (!bytes_ || pos>bytes_ || length>bytes_-pos || (!out && length)) return false;
        auto* dst = static_cast<uint8_t*>(out);
        std::array<uint8_t,block+128> compressed;
        std::array<uint8_t,block> raw;
        while (length) {
            const uint64_t id=pos/block;
            const size_t within=pos%block;
            const uint64_t begin=offsets_[id],end=offsets_[id+1];
            uLong used=end-begin;
            uLongf got=block;
            const uint64_t expected=std::min(block,bytes_-id*block);
            if (!read_all(begin,compressed.data(),used) ||
                ::uncompress2(raw.data(),&got,compressed.data(),&used)!=Z_OK ||
                got!=expected || used!=end-begin) return false;
            const auto n=std::min<size_t>(length,got-within);
            std::memcpy(dst,raw.data()+within,n);
            pos+=n;
            dst+=n;
            length-=n;
        }
        return true;
    }
};
} // namespace ds41
