// Deterministic synthetic *state*, independent of the two-stream encoder.
// No saved KV contents, production IDs, learned parameters or prompt data.
#pragma once
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace long_probe {

constexpr uint32_t limit = 262144;
using Context = std::array<uint32_t,2>;
// Different parities, powers of two, asymmetric lanes, then near capacity.
// Entries are rounded synthetic lengths selected from aggregate ranges.
constexpr std::array<Context,6> contexts{{
    {26913, 65536}, {114000, 161107}, {131071, 131072},
    {189700, 26715}, {211144, 189699}, {262071, 262070}
}};

// A bijective permutation of uint32_t, for repeatable, finite test numbers.
// The odd multiplier mixes lane, layer, buffer and row into each sample.
constexpr uint32_t sample(uint32_t j, uint32_t seed) {
    uint32_t v = (j + seed * 0x9e3779b9u) * 0x85ebca6bu;
    v ^= v >> 16;
    v *= 0xc2b2ae35u;
    return v ^ (v >> 13);
}

inline uint32_t key(unsigned lane, unsigned layer, unsigned kind) {
    assert(lane < 2 && layer < 40 && kind < 5);
    return 1 + (lane*40 + layer)*5 + kind;
}

// Signed normal BF16 numbers with magnitudes in [1/64,1). The compressed
// vectors differ by row even above 65536. No infinities, NaNs or subnormals.
inline void fill(uint16_t* dst, size_t words, uint32_t seed, uint32_t offset=0) {
    assert(dst && words + size_t(offset) <= (1ull<<28));
    for (size_t j=0;j<words;++j) {
        uint32_t x=sample(uint32_t(j)+offset,seed);
        dst[j]=uint16_t(((x>>16)&0x8000u) | ((121u+(x%6u))<<7) | ((x>>8)&127u));
    }
}

inline void fill_pair(float* dst, uint32_t seed) {
    std::array<uint16_t,512> v{};
    fill(v.data(),v.size(),seed);
    for (size_t i=0;i<v.size();++i)
        dst[i]=std::bit_cast<float>(uint32_t(v[i])<<16);
}

constexpr size_t valid_bytes(unsigned len, unsigned ratio, unsigned width) {
    assert(len <= limit && (ratio == 1 || ratio == 2) && (width == 512 || width == 128));
    return size_t(len/ratio)*width*2;
}
} // namespace long_probe
