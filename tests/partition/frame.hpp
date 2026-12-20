#pragma once
// In-process test formats for the layer-14 cut and text prefix handoff.
// The digest detects damage in a local buffer. Remote use would also
// require an authenticated channel and explicit rollback on both hosts.
#include <CommonCrypto/CommonDigest.h>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace ds41::partition {
using Bytes = std::vector<uint8_t>;
using View = std::span<const uint8_t>;
constexpr uint32_t limit = 262144;
constexpr size_t residual = 4*5120*2, mixing = 4*4, meta = 12*4, digest = 32;
static_assert(std::endian::native==std::endian::little);

struct Plan {
    uint32_t stream, epoch, step, position, rows, trunk, leaf;
    bool valid() const {
        if (!stream || !epoch || !step || !rows || rows>8192 || position>=limit) return false;
        if (trunk==0) return leaf==0 && rows<=limit-position;
        return rows<=12 && trunk>=2 && trunk<rows && rows-trunk<=2
            && leaf>0 && leaf<trunk && rows<=limit-position;
    }
    size_t activations() const { return rows*(residual+mixing); }
    size_t bytes() const { return meta + size_t(rows)*4 + activations() + digest; }
    std::array<uint32_t,12> header() const {
        return {0x31345344u,1u,14u,stream,epoch,step,position,rows,trunk,leaf,
                uint32_t(residual),uint32_t(mixing)};
    }
};

// From position zero up to a complete encoder chunk. The test receiver
// always processes a 257-token final chunk with CED, then runs decode.
struct Prefix {
    uint32_t stream, epoch, step, rows;
    static constexpr uint32_t continuation=257;
    bool valid() const {
        return stream && epoch && step && rows>128 && rows<=limit-continuation;
    }
    size_t activations() const {
        return 20*256*1024 + 3*2*512*4 + (3*(size_t(rows)/2)+rows)*1280;
    }
    size_t bytes() const { return meta + size_t(rows)*4 + activations() + digest; }
    std::array<uint32_t,12> header() const {
        return {0x31435344u,1u,20u,stream,epoch,step,0u,rows,continuation,256u,1024u,256u};
    }
};

template<class Layout>
inline bool pack(const Layout& p, std::span<const int32_t> tokens, View activations, Bytes& frame) {
    if (!p.valid() || tokens.size()!=p.rows || activations.size()!=p.activations()) return false;
    for (int32_t t : tokens) if (t<0 || t>=129280) return false;
    auto h=p.header();
    Bytes data(p.bytes());
    std::memcpy(data.data(),h.data(),meta);
    std::memcpy(data.data()+meta,tokens.data(),tokens.size_bytes());
    std::memcpy(data.data()+meta+tokens.size_bytes(),activations.data(),activations.size());
    CC_SHA256(data.data(),CC_LONG(data.size()-digest),data.data()+data.size()-digest);
    frame.swap(data);
    return true;
}

template<class Layout>
inline bool receive(const Layout& expected, std::span<const int32_t> tokens,
                    View frame, std::span<uint8_t> target) {
    if (!expected.valid() || tokens.size()!=expected.rows || frame.size()!=expected.bytes() ||
        target.size()!=expected.activations()) return false;
    auto header=expected.header();
    if (std::memcmp(frame.data(),header.data(),meta) ||
        std::memcmp(frame.data()+meta,tokens.data(),tokens.size_bytes())) return false;
    for (int32_t t : tokens) if (t<0 || t>=129280) return false;
    uint8_t computed[digest];
    CC_SHA256(frame.data(),CC_LONG(frame.size()-digest),computed);
    if (std::memcmp(frame.data()+frame.size()-digest,computed,digest)) return false;
    std::memmove(target.data(),frame.data()+meta+tokens.size_bytes(),target.size());
    return true;
}
} // namespace ds41::partition
