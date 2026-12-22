// Generate a compact, disjoint list of copies of the existing rotation rows.
// No frequency is recomputed. Both alternate leaves share the branch position.
#pragma once
#include <cstddef>
#include <cstdint>

namespace packed_query {
constexpr size_t row = 64u * sizeof(float);
constexpr size_t capacity = 12u * row;

struct Copy {
    size_t src, dst, bytes;
};
struct Plan {
    Copy part[6]{};
    unsigned used = 0;
};

inline bool make(Plan& out, uint32_t limit, uint32_t width, uint32_t split,
                 uint32_t left, uint32_t right, const uint32_t* trunk, const uint32_t* depth) {
    out = {};
    if (!trunk || !depth || !split || split >= width || width > 12) return false;
    for (unsigned lane = 0; lane < 2; ++lane) {
        const unsigned base = lane ? split : 0, w = lane ? width-split : split;
        const unsigned pos = lane ? right : left, n = trunk[lane], d = depth[lane];
        if (pos >= limit || w > limit-pos || n == 0 || n > w || w-n > 2 ||
            !d || (n < w ? d >= n : d != 1)) return false;
        out.part[out.used++] = {pos * row, base * row, n * row};
        for (unsigned j = n; j < w; ++j) {
            out.part[out.used++] = {(pos+d) * row, (base+j) * row, row};
        }
    }
    return true;
}
} // namespace packed_query
