// Fill synthetic state at an exact position. Only valid history is
// identical. Unwritten rows have different finite sentinels in the two
// paths, catching accidental future reads that otherwise agree in both.
#include "fixture.hpp"

static void stage_state(DS41Engine& e, id<MTLBuffer> dest, uint32_t seed,
                        size_t valid, unsigned pattern) {
    constexpr size_t block=8ull<<20;
    assert(dest && valid && valid<=dest.length && valid%256==0 && pattern<2);
    id<MTLBuffer> tmp=e.mtl.alloc_staging(block);
    for(size_t pos=0;pos<valid;pos+=block) @autoreleasepool {
        const size_t n=std::min(block,valid-pos);
        long_probe::fill(static_cast<uint16_t*>(tmp.contents),n/2,seed,uint32_t(pos/2));
        id<MTLCommandBuffer> cb=[e.mtl.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit=[cb blitCommandEncoder];
        [blit copyFromBuffer:tmp sourceOffset:0 toBuffer:dest destinationOffset:pos size:n];
        if (pos+n==valid && valid<dest.length) {
            [blit fillBuffer:dest range:NSMakeRange(valid,dest.length-valid)
                       value:static_cast<uint8_t>(pattern?0x3e:0xbe)];
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status==MTLCommandBufferStatusCompleted);
    }
}

static void synthetic(DS41Engine& e,const Token* tokens,uint32_t len,unsigned lane,bool paired) {
    using namespace long_probe;
    assert(len>256 && len+64<=limit && e.cfg.max_seq_len==limit);
    e.reset_kv();
    e.live_tokens.assign(tokens,tokens+len);
    e.engram.update_tokens(tokens,len,0);
    unsigned sources=0;
    for(unsigned i=0;i<e.layers.size();++i){
        auto& cache=e.kv_caches[i];
        const auto& layer=e.layers[i];
        assert(cache.win_kv.length==256*512*2);
        fill(static_cast<uint16_t*>(cache.win_kv.contents),cache.win_kv.length/2,key(lane,i,0));
        if(!layer.is_kv_source){
            assert(!cache.comp_kv && !cache.idx_k);
            continue;
        }
        ++sources;
        const unsigned r=layer.compress_ratio;
        assert(r==2 || r==1);
        assert(cache.comp_kv.length==valid_bytes(limit,r,512));
        assert(cache.idx_k.length==valid_bytes(limit,r,128));
        stage_state(e,cache.comp_kv,key(lane,i,1),valid_bytes(len,r,512),paired);
        stage_state(e,cache.idx_k,key(lane,i,2),valid_bytes(len,r,128),paired);
        if(r==2 && len%2){
            assert(cache.comp_kv_st.length==2048 && cache.comp_sc_st.length==2048);
            fill_pair(static_cast<float*>(cache.comp_kv_st.contents),key(lane,i,3));
            fill_pair(static_cast<float*>(cache.comp_sc_st.contents),key(lane,i,4));
        }
    }
    assert(sources==1 && e.layers.size()==4 && e.has_mtp && e.mtp_kv_caches.size()==3 &&
           e.engram.seq_cache.size()==len && e.live_tokens.size()==len);
}
