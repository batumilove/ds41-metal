#include "frame.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
using namespace ds41::partition;

int main() {
    std::mt19937 rng(60231);
    unsigned positive=0,negative=0;
    size_t bytes=0;
    auto check=[&](Plan p) {
        assert(p.valid());
        std::vector<int32_t> tokens(p.rows);
        for(auto& id:tokens)id=rng()%129280u;
        Bytes original(p.activations()),out(original.size(),0xa3),packet;
        for(auto& v:original)v=uint8_t(rng());
        assert(pack(p,tokens,original,packet)&&packet.size()==p.bytes());
        auto reject=[&](Plan plan,View wrong) {
            assert(!receive(plan,tokens,wrong,out));
            assert(std::all_of(out.begin(),out.end(),[](uint8_t x){return x==0xa3;}));
            ++negative;
        };
        for (Plan h : {Plan{p.stream+1,p.epoch,p.step,p.position,p.rows,p.trunk,p.leaf},
                 Plan{p.stream,p.epoch+1,p.step,p.position,p.rows,p.trunk,p.leaf},
                 Plan{p.stream,p.epoch,p.step+1,p.position,p.rows,p.trunk,p.leaf},
                 Plan{p.stream,p.epoch,p.step,p.position+1,p.rows,p.trunk,p.leaf}}) reject(h,packet);
        tokens[0]^=1;
        reject(p,packet);
        tokens[0]^=1;
        reject(p,View(packet.data(),packet.size()-1));
        for (size_t i : {size_t(0),meta-1,meta,meta+4*p.rows,packet.size()/2,
                         packet.size()-digest-1,packet.size()-1}){
            packet[i]^=0x80;reject(p,packet);packet[i]^=0x80;
        }
        assert(receive(p,tokens,packet,out)&&out==original);
        ++positive;bytes+=out.size();
    };
    for(unsigned m : {1u,2u,3u,4u,5u,7u,12u,127u,128u,129u,256u,1024u}) {
        check({1,45,2,limit-m,m,0,0});
        if(m<=12) for(unsigned leaves=1;leaves<=2;++leaves)
            for(unsigned depth=1;depth+leaves+1<m;++depth)
                check({2,46,3,9011,m,m-leaves,depth});
    }
    for(Plan p : {Plan{1,1,1,0,8193,0,0}, Plan{1,1,1,limit-1,2,0,0},
                  Plan{0,2,3,9,2,0,0}, Plan{1,2,3,9,9,4,2},
                  Plan{1,2,3,9,4,3,3}, Plan{1,2,3,9,7,0,1}}) assert(!p.valid());
    Plan max{1,2,3,0,8192,0,0};
    assert(max.valid()&&max.activations()==8192ull*40976);
    unsigned prefixes=0,prefix_rejections=0;
    for(uint32_t n:{511u,1024u}){
        Prefix p{2,3,4,n};
        assert(p.valid()&&p.bytes()==80+(n==511?6890492:8536064));
        std::vector<int32_t> tokens(n);
        for(auto& t:tokens)t=rng()%129280u;
        Bytes data(p.activations()),out(data.size(),0x92),packet;
        for(auto& t:data)t=uint8_t(rng());
        assert(pack(p,tokens,data,packet));
        auto reject=[&](Prefix expected,View view) {
            assert(!receive(expected,tokens,view,out));
            assert(std::all_of(out.begin(),out.end(),[](uint8_t x){return x==0x92;}));
            ++prefix_rejections;
        };
        reject({3,3,4,n},packet);
        reject({2,4,4,n},packet);
        reject({2,3,5,n},packet);
        reject({2,3,4,n-1},packet);
        reject(p,View(packet.data(),packet.size()-1));
        tokens.back()^=1;reject(p,packet);tokens.back()^=1;
        for(size_t j:{size_t(0),meta-1,meta+4*n,meta+4*n+20*256*1024,
                      packet.size()-digest-1,packet.size()-1}){
            packet[j]^=1;reject(p,packet);packet[j]^=1;
        }
        assert(receive(p,tokens,packet,out)&&out==data);
        tokens[0]=129280;assert(!pack(p,tokens,data,packet));
        tokens[0]=-1;assert(!pack(p,tokens,data,packet));
        ++prefixes;
    }
    Prefix longest{1,2,3,limit-Prefix::continuation};
    assert(longest.valid()&&longest.bytes()==844339276);
    ++longest.rows;assert(!longest.valid());
    longest.rows=128;assert(!longest.valid());
    std::printf("PREFIX frames=%u rejected=%u\n",prefixes,prefix_rejections);
    std::printf("VERIFIED frames=%u rejected=%u activation_bytes=%zu max_frame=%zu\n",
                positive,negative,bytes,max.bytes());
}
