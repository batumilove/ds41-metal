// Test the in-process cut on three text lengths, including both parities
// of compressed state, rejected suffixes, tree commitments and follow-ups.
#include "engine.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>

using Clock=std::chrono::steady_clock;
using ds41::partition::Plan;
using ds41::partition::Prefix;
struct Step {
    uint32_t m,trunk,leaf,commit;
    int alt;
};
constexpr std::array<Step,10> steps{{
    {1,0,0,1,-1},{4,0,0,2,-1},{5,4,1,2,0},{1,0,0,1,-1},
    {7,5,3,4,1},{1,0,0,1,-1},{8,0,0,3,-1},{12,11,4,5,0},
    {7,6,1,6,-1},{1,0,0,1,-1}}};
constexpr std::array<uint32_t,3> lengths{127,258,1027};
struct Outputs {
    std::vector<uint16_t> hidden;
    std::vector<float> logits;
};

template<class T>
static void compare(id<MTLBuffer> buf, size_t count, std::vector<T>& ref, bool save, unsigned step) {
    assert(buf && buf.contents && buf.length>=count*sizeof(T));
    auto* data=(const T*)buf.contents;
    if(save) {
        ref.assign(data,data+count);
        assert(std::any_of(ref.begin(),ref.end(),[](T x){return x!=0;}));
        return;
    }
    assert(ref.size()==count);
    if(std::memcmp(ref.data(),data,count*sizeof(T))) {
        std::fprintf(stderr,"DIFF step=%u elements=%zu\n",step,count);
        std::exit(6);
    }
}

// This handoff is valid only between encoder-only text prefill and the
// final CED chunk. Rebuild the token history instead of reusing the hash
// cache. The receiver must obtain no KV from its earlier continuation.
static void prefix_copy(ds41::DS41Engine& e, Prefix p, id<MTLBuffer> state, bool import) {
    assert(p.valid() && state && state.length>=p.activations());
    auto cb=[e.mtl.queue commandBuffer];
    auto b=[cb blitCommandEncoder];
    size_t offset=0;
    auto copy=[&](id<MTLBuffer> buffer,size_t bytes) {
        assert(buffer && bytes<=buffer.length && offset+bytes<=p.activations());
        if(import) [b copyFromBuffer:state sourceOffset:offset toBuffer:buffer destinationOffset:0 size:bytes];
        else [b copyFromBuffer:buffer sourceOffset:0 toBuffer:state destinationOffset:offset size:bytes];
        offset+=bytes;
    };
    for(int i=0;i<20;++i)copy(e.kv_caches.at(i).win_kv,256*1024);
    for(int i:{2,8,14}) {
        auto& c=e.kv_caches.at(i);
        copy(c.comp_kv_st,512*4);copy(c.comp_sc_st,512*4);
    }
    for(int i:{2,8,14,20}) {
        const auto& layer=e.layers.at(i);
        assert(layer.is_kv_source && layer.compress_ratio==(i==20?1:2));
        size_t count=p.rows/layer.compress_ratio;
        auto& c=e.kv_caches.at(i);
        copy(c.comp_kv,count*1024);copy(c.idx_k,count*256);
    }
    assert(offset==p.activations());
    [b endEncoding];[cb commit];[cb waitUntilCompleted];
    assert(cb.status==MTLCommandBufferStatusCompleted);
}

static void erase_prefix(ds41::DS41Engine& e) {
    e.reset_kv();
    assert(e.live_tokens.empty() && e.engram.seq_cache.empty());
    auto cb=[e.mtl.queue commandBuffer];
    auto clear=[cb blitCommandEncoder];
    for(auto& c:e.kv_caches) {
        if(!c.comp_kv)continue;
        [clear fillBuffer:c.comp_kv range:NSMakeRange(0,c.comp_kv.length) value:0xa4];
        [clear fillBuffer:c.idx_k range:NSMakeRange(0,c.idx_k.length) value:0xa4];
    }
    [clear endEncoding];[cb commit];[cb waitUntilCompleted];
    assert(cb.status==MTLCommandBufferStatusCompleted);
}

static void check_prefix(ds41::DS41Engine& e, std::mt19937& rng, Prefix p) {
    constexpr std::array<uint32_t,4> continuation{Prefix::continuation,1,3,5};
    std::vector<int32_t> ids(p.rows+Prefix::continuation+9);
    for(auto& t:ids)t=512+rng()%95123;
    e.test_partition=false;
    e.reset_kv();
    assert(e.cfg.ced_prefill && e.cfg.num_layers==40 && e.cfg.max_seq_len>=ids.size());
    assert(e.forward(ids.data(),p.rows,0,false,false,nullptr,false,1)==0);
    e.wait_engram_prefetch();
    assert(e.live_tokens.size()==p.rows);
    auto outgoing=e.mtl.alloc_shared(p.activations());
    prefix_copy(e,p,outgoing,false);
    ds41::partition::Bytes frame;
    std::span<const int32_t> tokens{ids.data(),p.rows};
    assert(ds41::partition::pack(p,tokens,{(const uint8_t*)outgoing.contents,p.activations()},frame));
    std::array<Outputs,continuation.size()> expected;
    size_t bf16=0,logits=0;
    for(unsigned pass=0;pass<2;pass++) {
        if(pass) {
            // The uninterrupted continuation has overwritten the original
            // scratch and ring state. Clear every cache, then import only
            // the bytes received from the encoder checkpoint.
            erase_prefix(e);
            auto incoming=e.mtl.alloc_shared(p.activations());
            assert(incoming && ds41::partition::receive(p,tokens,frame,
                   {(uint8_t*)incoming.contents,p.activations()}));
            prefix_copy(e,p,incoming,true);
            e.prepare_prompt_engram(tokens.data(),p.rows,0);
            e.live_tokens.assign(tokens.begin(),tokens.end());
        }
        uint32_t pos=p.rows;
        for(unsigned j=0;j<continuation.size();j++) {
            uint32_t m=continuation[j];
            int32_t first=e.forward(ids.data()+pos,m,pos,j>0,false,nullptr,false,j?0:2);
            assert(first>=0 && e.live_tokens.size()==pos+m);
            size_t hidden=(j?m:128u)*5120ull,head=(j?m:1u)*129280ull;
            compare(e.b_x,hidden,expected[j].hidden,!pass,j);
            compare(e.b_logits,head,expected[j].logits,!pass,j);
            if(pass){bf16+=hidden;logits+=head;}
            pos+=m;
        }
        assert(pos==ids.size() && e.live_tokens==ids);
    }
    std::printf("PREFIX rows=%u bytes=%zu tail=%u BF16=%zu logits=%zu\n",
                p.rows,frame.size(),Prefix::continuation,bf16,logits);
    std::fflush(stdout);
}

int main(int argc,char** argv) { @autoreleasepool {
    if(argc!=4)return 2;
    int layers=std::atoi(argv[2]),seed=std::atoi(argv[3]);
    if((layers!=4&&!(layers==40&&std::getenv("EXCLUSIVE_DUAL_TEST")))||seed<1)return 2;
    ds41::EngineConfig cfg;
    cfg.model_dir=argv[1];cfg.engram_bin=cfg.model_dir+"/engram_tables.bin";
    cfg.num_layers=layers;cfg.max_chunk=2048;cfg.max_seq_len=4096;
    cfg.load_lm_head=true;
    cfg.load_mtp=cfg.load_vision=false;
    cfg.ced_prefill=layers==40;
    ds41::DS41Engine e;
    if(!e.init(cfg)||e.has_mtp||e.kv_disk_on||e.radius113!=0)return 3;
    const size_t cut=(layers==4)?2:14;
    assert(e.layers.at(cut).layer_id==14 && e.layers.at(cut).engram_slot==1);
    e.mtl.multi=2;
    std::mt19937 rng(seed);
    size_t frames=0,bytes=0,num_hidden=0,num_logits=0;
    unsigned leaves[2]{},rolls[2]{};
    std::printf("TEST partition layers=%d seed=%d cut=14\n",layers,seed);
    for(unsigned r=0;r<lengths.size();r++) {
        std::array<Outputs,steps.size()+1> ref;
        std::vector<int32_t> ids(2048);
        for(auto& t:ids)t=512+rng()%95123;
        double seconds[2]{};
        for(unsigned pass=0;pass<2;pass++) {
            e.test_partition=bool(pass^(r%2));
            e.reset_kv();
            uint32_t pos=0;
            auto start=Clock::now();
            for(unsigned j=0;j<ref.size();j++) @autoreleasepool {
                Step s=j?steps[j-1]:Step{lengths[r],0,0,lengths[r],-1};
                Plan p{1+r%2,1+r,1+j,pos,s.m,s.trunk,s.leaf};
                assert(p.valid() && pos+s.m<ids.size());
                e.expected_frame=p;
                const size_t before=e.frames_received;
                int32_t first=e.forward(ids.data()+pos,s.m,pos,j>0,false,nullptr,false,0,
                                        nullptr,0,0,s.trunk,s.leaf?s.leaf:1);
                assert(first>=0 && e.frames_received==before+unsigned(e.test_partition));
                size_t n=size_t(s.m)*5120, m=(j?s.m:1u)*129280ull;
                compare(e.b_x,n,ref[j].hidden,!pass,j);
                compare(e.b_logits,m,ref[j].logits,!pass,j);
                if(pass){
                    bytes+=p.bytes();frames++;num_hidden+=n;num_logits+=m;
                }
                if(s.alt>=0) {
                    assert(s.commit==s.leaf+1 && s.trunk+unsigned(s.alt)<s.m);
                    e.commit_tree_alt(s.alt,ids[pos+s.trunk+s.alt],pos+s.leaf,s.trunk,s.leaf);
                    if(pass)++leaves[(pos+s.leaf)%2];
                } else if(s.commit<(s.trunk?s.trunk:s.m)){
                    e.rollback_r2_tail(s.commit-1,(pos+s.commit)%2!=0);
                    if(pass)++rolls[(pos+s.commit)%2];
                }
                pos+=s.commit;
            }
            seconds[unsigned(e.test_partition)]=std::chrono::duration<double>(Clock::now()-start).count();
        }
        std::printf("CUT prompt=%u plain_s=%.6f framed_s=%.6f\n",lengths[r],seconds[0],seconds[1]);
        std::fflush(stdout);
    }
    assert(leaves[0]&&leaves[1]&&rolls[0]&&rolls[1]);
    assert(frames==e.frames_received && bytes==e.frame_bytes);
    if(layers==40){
        for(Prefix p:{Prefix{1,4,1,511},Prefix{2,5,1,1024}})
            @autoreleasepool {check_prefix(e,rng,p);}
    }
    std::printf("VERIFIED partition layers=%d seed=%d frames=%zu bytes=%zu BF16=%zu logits=%zu leaves=%u,%u rollback=%u,%u\n",
        layers,seed,frames,bytes,num_hidden,num_logits,leaves[0],leaves[1],rolls[0],rolls[1]);
    return 0;
}}
