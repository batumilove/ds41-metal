#include "expert_cache.hpp"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
#ifdef NDEBUG
#error "The expert cache verifier requires assertions."
#endif

using namespace ds41::paging;

int main() {
    constexpr uint64_t gib = 1ull << 30;
    assert(!fits_resident(40, 256*gib) && fits_resident(40,464*gib));
    assert(fits_resident(4,64*gib) && !fits_resident(-1,464*gib));
    assert(fits_paged(40,16,262144,8192,true,222*gib));
    assert(!fits_paged(40,32,262144,8192,true,222*gib));
    assert(!fits_paged(40,4,262144,8192,false,222*gib));
    assert(!fits_paged(40,4,262145,8192,true,222*gib));
    assert(!fits_paged(40,4,2048,8193,true,222*gib));
    assert(!fits_paged(40,0,2048,1024,true,222*gib));
    assert(!fits_paged(4,5,2048,1024,true,222*gib));
    std::vector<uint8_t> a(matrix_bytes), b(matrix_bytes), pair(2*matrix_bytes);
    std::mt19937 rng(41377);
    for (auto& x : a) x = uint8_t(rng());
    for (auto& x : b) x = uint8_t(rng());
    pair_gate(pair.data(), a.data(), 0);
    pair_gate(pair.data(), b.data(), 1);
    // Independent comparison with the original Metal permutation, in words.
    for (size_t i = 0; i < matrix_bytes/4; ++i) {
        size_t at=i%640, row=i/640, sub=(at/32)%2, chunk=at/64;
        size_t off=row/64*64*1280+(chunk*256+row%64*2+sub)*32+at%32;
        assert(!std::memcmp(&a[4*i], &pair[4*off], 4));
        assert(!std::memcmp(&b[4*i], &pair[4*(off+4096)], 4));
    }
    for (size_t i=0; i<scale_bytes; ++i) a[i] = 112 + (rng() % 16);
    assert(pack_scales(b.data(), a.data()));
    for (size_t i=0; i<scale_bytes; ++i)
        assert(a[i] == 112 + ((b[i/2] >> ((i%2)*4)) & 15));
    for (unsigned v : {0u,111u,128u,255u}) {
        a[scale_bytes-1]=v;
        assert(!pack_scales(b.data(),a.data()));
    }
    Cache c;
    std::array<unsigned,experts> actual;
    actual.fill(UINT32_MAX);
    for (unsigned step=0;step<1500;++step) {
        unsigned layer = step/5 % 40;
        unsigned stride = step%2 ? dedup_words : 1;
        unsigned count = stride>1 ? 1+rng()%72 : step%10==0 ? 8192*6 : 1+rng()%900;
        std::vector<uint32_t> ids(count*stride,UINT32_MAX);
        for (unsigned i=0;i<count;++i) ids[i*stride] = rng()%experts;
        auto before=ids;
        auto fill=[&](const Cache::Miss* p,unsigned n){
            for (unsigned i=0;i<n;++i) actual[p[i].slot]=layer*experts+p[i].expert;
            return true;
        };
        assert(c.remap(layer,ids.data(),count,stride,fill));
        for (unsigned i=0;i<count;++i) {
            assert(ids[i*stride]<experts && actual[ids[i*stride]] == layer*experts+before[i*stride]);
            for (unsigned j=1;j<stride;++j) assert(ids[i*stride+j]==UINT32_MAX);
        }
        auto replay=before;
        assert(c.remap(layer,replay.data(),count,stride,[](auto,auto){return false;}));
        assert(replay==ids);
    }
    auto failed=[](auto,auto){return false;};
    uint32_t one=5;
    assert(!c.remap(0,&one,1,1,failed) && one==5);
    assert(!c.remap(0,&one,1,1,failed));
    assert(!c.remap(40,&one,1,1,failed));
    assert(!c.remap(0,&one,0,1,failed));
    assert(!c.remap(0,&one,73,dedup_words,failed));
    one=384;
    assert(!c.remap(0,&one,1,1,failed));
    std::printf("VERIFIED 1500 route sets and replays, %llu hits %llu misses, exact gate and scale packing\n",
                (unsigned long long)c.hits,(unsigned long long)c.misses);
}
