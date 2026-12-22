// Diagnostic only. Compare independent seven-slot DSpark proposals followed by
// separate or shared target verification, including branch leaves. Every output token,
// including a correction or bonus, is sampled by the original target head.
#include "engine.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using ds41::DS41Engine;
using Token=int32_t;
using Clock=std::chrono::steady_clock;
constexpr unsigned vocab=129280, dim=5120;
using Tokens=std::vector<Token>;

#include <random>
#include "state.inc"

struct History {
    Tokens output, proposals;
    std::vector<uint32_t> commits;
    std::vector<uint32_t> logits;
    std::vector<uint16_t> hidden;
    std::vector<uint8_t> main_rows,cache;
    uint64_t state=0;
    unsigned rejects=0, odd=0, evaluated=0;
    void match(const History& other,bool detailed) const {
        assert(output==other.output && proposals==other.proposals && commits==other.commits);
        assert(state==other.state && rejects==other.rejects && odd==other.odd && evaluated==other.evaluated);
        assert(cache==other.cache && main_rows==other.main_rows);
        if(detailed) {
            assert(logits.size()==size_t(evaluated)*vocab && logits==other.logits);
            assert(hidden.size()==size_t(evaluated)*dim && hidden==other.hidden);
        }
    }
};

// Verification only. These readbacks deliberately serialize execution.
// Include only rows that became part of the committed history.
struct Readback {
    id<MTLBuffer> stage;
    id<MTLCommandBuffer> cb;
    id<MTLBlitCommandEncoder> blit;
    size_t used=0;

    explicit Readback(DS41Engine& e) {
        stage=e.mtl.alloc_staging(512u<<10);
        cb=[e.mtl.queue commandBuffer];
        blit=[cb blitCommandEncoder];
        assert(stage.contents && blit);
    }
    void add(id<MTLBuffer> src,size_t offset,size_t bytes) {
        assert(bytes && src && offset+bytes<=src.length && used+bytes<=stage.length);
        [blit copyFromBuffer:src sourceOffset:offset toBuffer:stage destinationOffset:used size:bytes];
        used+=bytes;
    }
    void finish(std::vector<uint8_t>& out) {
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status==MTLCommandBufferStatusCompleted);
        auto* bytes=static_cast<const uint8_t*>(stage.contents);
        out.insert(out.end(),bytes,bytes+used);
    }
};

struct Lane {
    History h;
    uint32_t pos=0,limit=0,pending=0,dropped=0,width=0;
    Token wrong=-1;
    const History* control=nullptr;
    unsigned phase=0, expected=0, trunk=0, depth=1;
    int wanted=-1;
    std::array<Token,8> verify{};
    float temperature=0.f;
    void begin(DS41Engine& e, const Tokens& prompt, unsigned count, float temp, uint64_t seed, unsigned index, bool packed) {
        // Recompute the last window with the actual four target layers
        // and three draft layers. Older compressed KV is synthetic.
        assert(e.cfg.max_chunk==256 && prompt.size()>512 && pos==0);
        pos=uint32_t(prompt.size()-e.cfg.max_chunk);
        synthetic(e,prompt.data(),pos,index,packed);
        assert(e.live_tokens.size()==pos && !e.mtp_main_x_ready);
        e.wrong107=-1;
        e.discarded66=0;
        e.active_count=0;
        limit=count;
        temperature=temp;
        h.state=seed^0x9e3779b97f4a7c15ULL;
        assert(!prompt.empty() && prompt.size()+limit+12 < e.cfg.max_seq_len);
        while (pos<prompt.size()) {
            unsigned n=std::min(e.cfg.max_chunk,unsigned(prompt.size()-pos));
            e.forward(prompt.data()+pos,n,pos,false,true,nullptr,false,0);
            pos+=n;
        }
        assert(pos==prompt.size() && e.live_tokens==prompt);
        auto first=e.sample_logits(0,temperature,.95f,h.state);
        assert(unsigned(first)<vocab);
        h.output.push_back(first);
    }
    void propose(DS41Engine& e,Token eos) {
        width=0;
        if (h.output.size()>limit || h.output.back()==eos) return;
        assert(e.live_tokens.size()==pos && (!pending || e.mtp_main_x_ready));
        e.wrong107=dropped ? wrong : -1;
        e.discarded66=std::min(3u,dropped);
        verify[0]=h.output.back();
        float confidence[11]={};
        Token draft[11]{},alt[2]{};
        float probability[2]{};
        e.draft_mtp(verify[0],pos-1,pending,pos-pending,draft,confidence,nullptr,7,true,
                    alt,probability,0.f,.95f,h.state);
        h.proposals.insert(h.proposals.end(),draft,draft+7);
        const unsigned room=limit+1-unsigned(h.output.size());
        // Deliberate substitutions only inside this test. The full target
        // head and sampler decide every emitted token in all three paths.
        trunk=width=expected=depth=1;
        wanted=-1;
        if(control && room>1) {
            assert(control->output.size()==1+limit);
            assert(std::equal(h.output.begin(),h.output.end(),control->output.begin()));
            const unsigned iter=unsigned(h.commits.size()), pattern=(iter+phase)%9u;
            unsigned leaves=pattern==8u ? 0u : ((pattern&1u)+1u);
            // Include 8+4, 7+5 and both reverse orders. A pair of eight
            // row plans must take the serial path without truncation.
            constexpr unsigned rows[]={8,4,7,4,8,5,8,8,7};
            trunk=std::min(rows[pattern]-leaves,room);
            width=trunk+leaves;
            if(leaves) depth=1u+((iter/2u+phase)%(trunk-1u));
            unsigned wrong_at=trunk;
            if(pattern<4u) {
                wanted=pattern==3u ? 1 : 0;
                wrong_at=depth;
            } else if(pattern==4u || pattern==5u) wrong_at=depth;
            else if(pattern==6u) wrong_at=1;
            else if(pattern==7u) wrong_at=std::min(trunk,depth+1u);
            expected=wrong_at+(wanted>=0);
            for(unsigned j=1;j<trunk;++j) {
                Token gold=control->output[h.output.size()+j-1];
                verify[j]=j<wrong_at ? gold : Token((unsigned(gold)+1)%vocab);
            }
            for(unsigned j=0;j<leaves;++j) {
                Token gold=control->output[h.output.size()+depth-1];
                verify[trunk+j]=int(j)==wanted ? gold : Token((unsigned(gold)+j+2)%vocab);
                assert(verify[trunk+j]!=verify[depth]);
            }
        }
        h.proposals.push_back(-int(width));
    }
    void commit(DS41Engine& e,unsigned offset,Token eos,bool detailed) {
        assert(width && e.mtp_main_x_ready && e.live_tokens.size()==pos+trunk);
        if (detailed) {
            auto append=[&]<typename T>(std::vector<T>& out,id<MTLBuffer> buffer,unsigned stride) {
                const size_t begin=size_t(offset)*stride, count=size_t(width)*stride;
                assert(buffer.contents && (begin+count)*sizeof(T)<=buffer.length);
                size_t old=out.size();
                out.resize(old+count);
                std::memcpy(out.data()+old,static_cast<const T*>(buffer.contents)+begin,count*sizeof(T));
            };
            append(h.logits,e.b_logits,vocab);
            append(h.hidden,e.b_x,dim);
            for(size_t j=h.logits.size()-size_t(vocab)*width;j<h.logits.size();++j)
                assert((h.logits[j]&0x7f800000u)!=0x7f800000u);
            for(size_t j=h.hidden.size()-size_t(dim)*width;j<h.hidden.size();++j)
                assert((h.hidden[j]&0x7f80u)!=0x7f80u);
        }
        h.evaluated+=width;
        pending=0;
        const unsigned start=h.evaluated-width;
        auto sample=[&](unsigned row) {
            assert(row<width);
            if (control) {
                // The serial, single-token result never sees a speculative row.
                // Check even a winning leaf's entire hidden state and head.
                const size_t n=h.output.size()-1;
                assert(n<limit && detailed);
                auto compare=[&](const auto& actual,const auto& reference,size_t stride){
                    size_t from=size_t(start+row)*stride, gold=n*stride;
                    assert(from+stride<=actual.size() && gold+stride<=reference.size());
                    if (!std::equal(actual.begin()+from,actual.begin()+from+stride,reference.begin()+gold)) {
                        std::fprintf(stderr,"Mismatch pos=%u base=%u row=%u n=%zu stride=%zu k=%u d=%u w=%u choice=%d\n",
                            pos,offset,row,n,stride,trunk,depth,width,wanted);
                        std::abort();
                    }
                };
                compare(h.hidden,control->hidden,dim);
                compare(h.logits,control->logits,vocab);
            }
            Token t=e.sample_logits(offset+row,temperature,.95f,h.state);
            assert(t!=eos && unsigned(t)<vocab);
            h.output.push_back(t);
            ++pending;
            return t;
        };
        int selected=-1;
        for(unsigned row=0;row<trunk;++row) {
            Token t=sample(row);
            if(pending==trunk) break;
            if(t==verify[pending]) continue;
            if(pending==depth) {
                for(unsigned j=0;j<width-trunk;++j) {
                    if(t!=verify[trunk+j]) continue;
                    selected=int(j);
                    e.commit_tree_alt(j,t,pos+depth,trunk,depth,offset);
                    sample(trunk+j);
                    break;
                }
            }
            break;
        }
        assert(selected==wanted);
        if (control) {
            const unsigned which=selected<0 ? 0u : 1u+unsigned(selected);
            std::printf("EVENT phase=%u step=%zu pos=%u w=%u t=%u d=%u hit=%u advance=%u offset=%u\n",
                    phase,h.commits.size(),pos,width,trunk,depth,which,pending,offset);
        }
        assert(pending==expected);
        if(control) assert(std::equal(h.output.begin(),h.output.end(),control->output.begin()));
        pos+=pending;
        h.commits.push_back(pending);
        dropped=selected<0 ? trunk-pending : 0;
        wrong=dropped ? verify[pending] : -1;
        if (dropped) {
            ++h.rejects;
            h.odd+=pos&1;
            e.rollback_r2_tail(offset+pending-1,(pos&1)!=0);
        }
        // All later rows, including their n-gram history, are speculative.
        e.live_tokens.resize(pos);
        e.engram.seq_cache.resize(pos);
        assert(h.output.size()<=limit+1);
        Readback copy(e);
        for(unsigned row=0;row<pending;++row) {
            copy.add(e.b_main_hidden,row*30720u,30720u);
            copy.add(e.b_mtp_main_x,row*10240u,10240u);
        }
        copy.finish(h.main_rows);
        assert(h.main_rows.size()==(h.output.size()-1)*40960u);
    }
    void check_committed(DS41Engine& e) {
        assert(e.live_tokens.size()==pos && e.engram.seq_cache.size()==pos);
        const unsigned start=pos-limit;
        Readback copy(e);
        for(unsigned l=0;l<e.layers.size();++l) {
            const auto& c=e.kv_caches[l];
            for(unsigned p=start;p<pos;++p) copy.add(c.win_kv,(p&255u)*1024u,1024u);
            if(!e.layers[l].is_kv_source) continue;
            unsigned r=e.layers[l].compress_ratio;
            unsigned first=start/r, n=pos/r-first;
            copy.add(c.comp_kv,first*1024u,n*1024u);
            copy.add(c.idx_k,first*256u,n*256u);
            if(r==2 && pos%2) {
                copy.add(c.comp_kv_st,0,2048);
                copy.add(c.comp_sc_st,0,2048);
            }
        }
        copy.finish(h.cache);
        // N-gram entries depend on the lane's committed IDs only.
        for(unsigned p=start;p<pos;++p) {
            const auto id=e.live_tokens[p];
            const auto want=id>=0 && id!=129264 && unsigned(id)<e.engram.vocab_size
                ? e.engram.token_map[id] : e.engram.pad_id;
            assert(e.engram.seq_cache[p]==want);
        }
        if(control) {
            assert(h.cache==control->cache);
            assert(h.main_rows==control->main_rows);
        }
    }
};

struct Result {
    std::array<Lane,2> lanes;
    unsigned joint=0,solo=0;
    double decode_ms=0, draft_ms=0, target_ms=0;
    void match(const Result& ref,bool detailed) const {
        for(int i=0;i<2;++i) {
            auto& a=lanes[i];
            auto& b=ref.lanes[i];
            a.h.match(b.h,detailed);
            assert(a.pos==b.pos && a.pending==b.pending && a.wrong==b.wrong && a.dropped==b.dropped);
        }
    }
};
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
static Result generate(DS41Engine& e,const std::array<Tokens,2>& inputs,
                       Token eos,unsigned count,int scenario,uint64_t seed,bool paired,bool details,const Result* oracle) {
    Result result;
    auto& lanes=result.lanes;
    auto flip=[&] { if(!e.exchange_prefill_sequence())std::abort(); };
    for(unsigned i : {0u,1u}){
        lanes[i].control=oracle ? &oracle->lanes[i].h : nullptr;
        lanes[i].phase=unsigned(scenario)+3u*i;
        lanes[i].begin(e,inputs[i],i ? count : count+13,((i+scenario)&1) ? .2f : 0.f,seed+13*scenario+i,i,paired);
        flip();
    }
    auto start=Clock::now();
    for(;;) @autoreleasepool {
        auto phase=Clock::now();
        for(auto& l:lanes) { l.propose(e,eos);flip(); }
        result.draft_ms+=elapsed(phase);
        auto& a=lanes[0];
        auto& b=lanes[1];
        if(!a.width && !b.width)break;
        phase=Clock::now();
        if(paired && a.width && b.width && a.width+b.width<=12u){
            Token batch[12];
            std::copy_n(a.verify.data(),a.width,batch);
            std::copy_n(b.verify.data(),b.width,batch+a.width);
            const unsigned trunks[2]={a.trunk,b.trunk},depths[2]={a.depth,b.depth};
            if (e.paired(batch,a.width+b.width,a.pos,a.width,b.pos,nullptr,trunks,depths)<0)
                std::abort();
            assert(!e.short113 && !e.scoresIndexed);
            a.commit(e,0,eos,details);
            flip();
            b.commit(e,a.width,eos,details);
            flip();
            ++result.joint;
        } else {
            for(auto& l:lanes){
                if(l.width){
                    e.forward(l.verify.data(),l.width,l.pos,true,false,nullptr,false,0,nullptr,0,0,l.trunk,l.depth);
                    assert(!e.short113 && !e.scoresIndexed);
                    l.commit(e,0,eos,details);
                    ++result.solo;
                }
                flip();
            }
        }
        result.target_ms+=elapsed(phase);
    }
    result.decode_ms=elapsed(start);
    for(auto& l:lanes){ l.check_committed(e);flip(); }
    for(unsigned i:{0u,1u}){
        auto& l=lanes[i];
        auto& live=i ? e.spare.live : e.live_tokens;
        if (oracle) {
            assert(l.h.output==l.control->output && l.h.state==l.control->state);
            assert(l.h.output.size()>l.h.commits.size()+1);
        } else {
            assert(l.h.rejects==0 && l.h.commits.size()==l.limit && l.h.evaluated==l.limit);
        }
        assert(l.pos==inputs[i].size()+l.h.output.size()-1);
        assert(live.size()==l.pos && std::equal(inputs[i].begin(),inputs[i].end(),live.begin()));
        assert(std::equal(l.h.output.begin(),l.h.output.end()-1,live.begin()+inputs[i].size()));
    }
    return result;
}

int main(int argc,char** argv) { @autoreleasepool {
    if(argc!=3)return 2;
    int layout=std::atoi(argv[2]);
    if(layout!=0 && layout!=14 && layout!=20)return 2;
    constexpr int layers=4, count=22, seed=500217;
    std::mt19937 rng(seed);
    ds41::EngineConfig cfg;
    cfg.model_dir=argv[1];cfg.engram_bin=cfg.model_dir+"/engram_tables.bin";
    cfg.num_layers=layers;cfg.test_layout=layout;cfg.max_seq_len=long_probe::limit;cfg.max_chunk=256;
    cfg.load_lm_head=cfg.load_mtp=true;
    cfg.load_vision=cfg.ced_prefill=false;
    ds41::BPETokenizer tok;
    if(!tok.init(cfg.model_dir+"/tokenizer.bin"))return 3;
    #include "shortlist.inc"
    DS41Engine e;
    if(!e.init(cfg) || !e.has_mtp || e.kv_disk_on || e.radius113!=0)return 4;
    e.second_topk=e.mtl.alloc_private_rw(e.b_idx_topk.length);
    e.second_rows=e.mtl.alloc_private_rw(e.mtl.rows318.length);
    e.draft_top3=true;e.mtl.multi=2;
    e.second_tree_kv=e.mtl.alloc_private_rw(e.b_tree_comp_kv.length);
    e.second_tree_idx=e.mtl.alloc_private_rw(e.b_tree_idx_k.length);
    assert(e.second_tree_kv && e.second_tree_idx && e.second_tree_kv!=e.b_tree_comp_kv &&
           e.second_tree_idx!=e.b_tree_idx_k);
    std::printf("TEST-TREE layers=%d count=%d seed=%d layout=%d\n",layers,count,seed,layout);
    uint64_t scores=0,hidden=0,cache=0,pending=0;
    unsigned emitted=0,joint=0,rejected=0,odd=0;
    for(unsigned scenario=0;scenario<long_probe::contexts.size();scenario++) {
        std::array<Tokens,2> inputs;
        for(unsigned i:{0u,1u}) {
            inputs[i].resize(long_probe::contexts[scenario][i]);
            for(auto& id:inputs[i]) id=256+rng()%31000;
        }
        std::printf("INPUT scenario=%d rows=%zu,%zu\n",scenario,inputs[0].size(),inputs[1].size());
        std::fflush(stdout);
        auto gold=generate(e,inputs,-1,count,int(scenario),seed,false,true,nullptr);
        assert(gold.solo==57 && !gold.joint);
        for(unsigned reverse:{0u,1u}) {
            std::array<Result,2> results;
            for(unsigned turn:{0u,1u}) {
                unsigned mode=turn^reverse;
                std::printf("START scenario=%u order=%u paired=%u\n",scenario,reverse,mode);
                std::fflush(stdout);
                results[mode]=generate(e,inputs,-1,count,int(scenario),seed,mode,true,&gold);
            }
            auto& ref=results[0];
            auto& merged=results[1];
            merged.match(ref,true);
            assert(merged.joint>0 && !ref.joint);
            assert(ref.solo==merged.joint*2+merged.solo);
            unsigned n=0, r=0, o=0, tokens=0;
            for(auto& l:ref.lanes) {
                assert(l.h.output.size()==1+l.limit && l.h.proposals.size()==l.h.commits.size()*8);
                scores+=l.h.logits.size();
                hidden+=l.h.hidden.size();
                cache+=l.h.cache.size();
                pending+=l.h.main_rows.size();
                tokens+=l.limit;
                r+=l.h.rejects;
                o+=l.h.odd;
                n+=l.h.evaluated;
            }
            emitted+=tokens;
            rejected+=r;
            odd+=o;
            joint+=merged.joint;
            std::printf("MATCH-TREE scenario=%u first=%u joint=%u solo=%u commits=%u,%u rows=%u tokens=%u rejects=%u odd=%u\n",
                        scenario,reverse,merged.joint,merged.solo,
                        unsigned(ref.lanes[0].h.commits.size()),unsigned(ref.lanes[1].h.commits.size()),
                        n,tokens,r,o);
            std::fflush(stdout);
        }
    }
    std::printf("VERIFIED-TREE layers=%d emitted=%u joint=%u rejects=%u odd=%u BF16=%llu logits=%llu cache=%llu pending=%llu\n",
                layers,emitted,joint,rejected,odd,(unsigned long long)hidden,(unsigned long long)scores,
                (unsigned long long)cache,(unsigned long long)pending);
    return 0;
}}
