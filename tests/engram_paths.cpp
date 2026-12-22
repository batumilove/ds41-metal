#include "engram_hash.hpp"
#include <cassert>
#include <numeric>
#ifdef NDEBUG
#error "The lookup verifier requires assertions."
#endif

int main(int argc,char** argv) {
    if (argc!=3) return 2;
    ds41::SafetensorsRepo raw,packed;
    if (!raw.load_index(argv[1]) || !packed.load_index(argv[2]) ||
        !raw.blocked.empty() || packed.blocked.size()!=2) return 3;
    ds41::EngramHasher a,b;
    std::string index=std::string(argv[1])+"/engram_tables.bin";
    if (!a.init(index,raw) || !b.init(index,packed)) return 4;
    std::vector<int32_t> tokens(300);
    std::iota(tokens.begin(),tokens.end(),0);
    for (auto& t:tokens) t=(t*7+3)%256;
    a.update_tokens(tokens.data(),tokens.size(),0);
    b.update_tokens(tokens.data(),tokens.size(),0);
    size_t checked=0;
    auto compare=[&](unsigned n,auto fetch) {
        std::vector<uint16_t> left(n*6144u,0xaaaa),right(n*6144u,0xbbbb);
        fetch(a,left.data());
        fetch(b,right.data());
        assert(left==right && std::any_of(left.begin(),left.end(),[](uint16_t v){return v!=0;}));
        checked+=left.size();
    };
    for (unsigned n:{1u,5u,12u,16u,63u,64u,257u}) {
        for (int layer:{0,1})
            compare(n,[&](auto& e,auto dst){ e.fetch_engram_bf16(layer,13,n,dst); });
        compare(2*n,[&](auto& e,auto dst){ e.fetch_engram_both_bf16(5,n,dst,dst+n*6144u); });
    }
    const int32_t leaves[2]={23,145};
    for (int layer:{0,1}) for (unsigned depth:{1u,4u})
        compare(7,[&](auto& e,auto dst){ e.fetch_engram_tree_bf16(layer,11,5,leaves,2,dst,depth); });
    std::printf("VERIFIED %zu identical BF16 values across both Engram layers, sorted reads, tree leaves and dual fetch\n",checked);
}
