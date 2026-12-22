#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ds41::paging {

// A bank holds a complete layer's worth of slots. A cold prefill can route
// to every expert. A decode step usually needs very few of those slots.
constexpr unsigned experts = 384;
constexpr size_t matrix_bytes = 2304 * 2560;
constexpr size_t scale_bytes = matrix_bytes / 16;
constexpr size_t packed_scale_bytes = scale_bytes / 2;
constexpr uint64_t bank_bytes = uint64_t(experts) * 3 * (matrix_bytes + packed_scale_bytes);
constexpr unsigned dedup_words = 2 + 3 * 12; // DedupExp in ds41.metal
constexpr uint64_t raw_expert_bytes = 3 * (matrix_bytes + scale_bytes);

// The resident path has additional compact scale copies. This lower bound
// alone already rules out a fully resident checkpoint on a 256 GiB Mac.
inline bool fits_resident(int layers, uint64_t budget) {
    return layers >= 0 && layers <= 40 && uint64_t(layers) * bank_bytes <= budget;
}

inline bool fits_paged(int layers, unsigned banks, unsigned seq, unsigned chunk,
                       bool packed, uint64_t budget) {
    if (!packed || layers < 1 || layers > 40 || banks == 0 || banks > unsigned(layers) ||
        chunk == 0 || chunk > 8192 || seq > 262144 || seq < 2048) return false;
    // Leave headroom for dense weights, MTP, KV, scratch space and uploads.
    const uint64_t reserve = (uint64_t(48) << 30) + uint64_t(seq) * chunk * 4;
    return banks * bank_bytes + reserve <= budget;
}

// Same 64-row x 256-byte interleave as pair_gates272(64,64,2).
// Each slot lies entirely in one of the two 192-expert slabs.
inline void pair_gate(uint8_t* dst, const uint8_t* src, unsigned gate) {
    for (size_t first = 0; first < 2304; first += 64)
        for (size_t col = 0; col < 10; ++col)
            for (size_t row = 0; row < 64; ++row)
                std::memcpy(dst + (first*20 + (col*2 + gate)*64 + row)*256,
                            src + ((first + row)*10 + col)*256, 256);
}

// The native 4-bit offset representation preserves the E8M0 exponent
// exactly. Never round or clamp an out-of-range scale.
inline bool pack_scales(uint8_t* dst, const uint8_t* src) {
    unsigned check = 0;
    for (size_t j = 0; j < packed_scale_bytes; ++j) {
        const unsigned a = unsigned(src[2*j]) - 112u, b = unsigned(src[2*j+1]) - 112u;
        check |= a | b;
        dst[j] = uint8_t(a | (b << 4));
    }
    return check < 16;
}

struct Cache {
    struct Miss { unsigned expert, slot; };
    struct Slot { unsigned key = UINT32_MAX; uint64_t last = 0; };
    std::array<Slot, experts> slots{};
    uint64_t epoch = 0, hits = 0, misses = 0;

    // The caller has completed all GPU work using this bank. Preserve all
    // hits before choosing victims, even when a miss comes first in the grid.
    // Rewriting just the physical weight index leaves the pair order, original
    // routing scores and token indices unchanged.
    template<class Fill>
    bool remap(unsigned layer, uint32_t* ids, size_t count, size_t stride, Fill fill) {
        if (layer >= 40 || !ids || !count || !stride || count > 8192u*6u ||
            (stride != 1 && (stride != dedup_words || count > 72))) return false;
        std::array<bool, experts> needed{};
        for (size_t i = 0; i < count; ++i) {
            unsigned e = ids[i*stride];
            if (e >= experts) return false;
            needed[e] = true;
        }
        const unsigned base = layer * experts;
        std::array<unsigned, experts> slot_for{};
        std::array<Miss, experts> load;
        unsigned n = 0;
        ++epoch;
        for (unsigned j = 0; j < experts; ++j) {
            auto& slot = slots[j];
            unsigned e = slot.key - base;
            if (e < experts && needed[e]) {
                slot_for[e] = j;
                needed[e] = false;
                slot.last = epoch;
                ++hits;
            }
        }
        for (unsigned e = 0; e < experts; ++e) if (needed[e]) {
            auto it = std::min_element(slots.begin(), slots.end(),
                [](const Slot& a, const Slot& b) { return a.last < b.last; });
            if (it->last == epoch) return false;
            const unsigned j = unsigned(it - slots.begin());
            slot_for[e] = j;
            load[n++] = {e, j};
            *it = {UINT32_MAX, epoch};
        }
        if (n && !fill(load.data(), n)) return false;
        for (unsigned j = 0; j < n; ++j)
            slots[load[j].slot].key = base + load[j].expert;
        misses += n;
        for (size_t i = 0; i < count; ++i) ids[i*stride] = slot_for[ids[i*stride]];
        return true;
    }
};
} // namespace ds41::paging
