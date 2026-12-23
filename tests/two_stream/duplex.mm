// Diagnostic only. Compare independent five-slot DSpark proposals followed by
// separate or shared, straight-line target verification. Every output token,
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

struct History {
    Tokens output, proposals;
    std::vector<uint32_t> commits;
    std::vector<uint32_t> logits;
    std::vector<uint16_t> hidden;
    uint64_t state=0;
    unsigned rejects=0, odd=0, evaluated=0;
    void match(const History& other,bool detailed) const {
        assert(output==other.output && proposals==other.proposals && commits==other.commits);
        assert(state==other.state && rejects==other.rejects && odd==other.odd && evaluated==other.evaluated);
        if(detailed) {
            assert(logits.size()==size_t(evaluated)*vocab && logits==other.logits);
            assert(hidden.size()==size_t(evaluated)*dim && hidden==other.hidden);
        }
    }
};

struct Lane {
    History h;
    uint32_t pos=0,limit=0,pending=0,dropped=0,width=0;
    Token wrong=-1;
    std::array<Token,6> verify{};
    float temperature=0.f;
    void begin(DS41Engine& e, const Tokens& prompt, unsigned count, float temp, uint64_t seed) {
        e.reset_kv();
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
        e.draft_mtp(verify[0],pos-1,pending,pos-pending,draft,confidence,nullptr,5,true,
                    alt,probability,0.f,.95f,h.state);
        h.proposals.insert(h.proposals.end(),draft,draft+5);
        const unsigned room=limit+1-unsigned(h.output.size());
        float reach=1.f;
        width=1;
        while(width<room && width<verify.size() && reach>.20f) {
            const unsigned k=width-1;
            assert(unsigned(draft[k])<vocab && std::isfinite(confidence[k]));
            verify[width++]=draft[k];
            reach*=std::clamp(confidence[k],0.f,1.f);
        }
        h.proposals.push_back(-int(width));
    }
    void commit(DS41Engine& e,unsigned offset,Token eos,bool detailed) {
        assert(width && e.mtp_main_x_ready && e.live_tokens.size()==pos+width);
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
        }
        h.evaluated+=width;
        pending=0;
        for(unsigned i=0;i<width;++i) {
            Token t=e.sample_logits(offset+i,temperature,.95f,h.state);
            assert(unsigned(t)<vocab);
            h.output.push_back(t);
            ++pending;
            if (t==eos || pending==width || t!=verify[pending]) break;
        }
        pos+=pending;
        h.commits.push_back(pending);
        dropped=width-pending;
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
    }
};

struct Result {
    std::array<Lane,2> lanes;
    unsigned joint=0,solo=0;
    double decode_ms=0, draft_ms=0, target_ms=0;
    void match(const Result& ref,bool detailed) const {
        for(int i:{0,1})lanes[i].h.match(ref.lanes[i].h,detailed);
    }
};
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
static Result generate(DS41Engine& e,const std::array<Tokens,2>& inputs,
                       Token eos,unsigned count,int scenario,uint64_t seed,bool paired,bool details) {
    Result result;
    auto& lanes=result.lanes;
    auto flip=[&] { if(!e.exchange_prefill_sequence())std::abort(); };
    for(unsigned i : {0u,1u}){
        lanes[i].begin(e,inputs[i],i ? count : count+13,((i+scenario)&1) ? .2f : 0.f,seed+13*scenario+i);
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
        if(paired && a.width && b.width){
            Token batch[12];
            std::copy_n(a.verify.data(),a.width,batch);
            std::copy_n(b.verify.data(),b.width,batch+a.width);
            if (e.paired(batch,a.width+b.width,a.pos,a.width,b.pos,nullptr) < 0) std::abort();
            assert(!e.short113 && !e.scoresIndexed);
            a.commit(e,0,eos,details);
            flip();
            b.commit(e,a.width,eos,details);
            flip();
            ++result.joint;
        } else {
            for(auto& l:lanes){
                if(l.width){
                    e.forward(l.verify.data(),l.width,l.pos,true,false,nullptr,false,0);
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
    for(unsigned i:{0u,1u}){
        auto& l=lanes[i];
        auto& live=i ? e.spare.live : e.live_tokens;
        assert(l.pos==inputs[i].size()+l.h.output.size()-1);
        assert(live.size()==l.pos && std::equal(inputs[i].begin(),inputs[i].end(),live.begin()));
        assert(std::equal(l.h.output.begin(),l.h.output.end()-1,live.begin()+inputs[i].size()));
    }
    return result;
}

int main(int argc,char** argv) { @autoreleasepool {
    if(argc!=5)return 2;
    int layers=std::atoi(argv[2]),count=std::atoi(argv[3]),seed=std::atoi(argv[4]);
    if((layers!=4 && !(layers==40 && std::getenv("EXCLUSIVE_DUAL_TEST"))) ||
       count<12 || count>128 || seed<1)return 2;
    ds41::EngineConfig cfg;
    cfg.model_dir=argv[1];cfg.engram_bin=cfg.model_dir+"/engram_tables.bin";
    cfg.num_layers=layers;cfg.max_seq_len=4096;cfg.max_chunk=256;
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
    std::printf("TEST layers=%d count=%d seed=%d\n",layers,count,seed);
    uint64_t scores=0,hidden=0;
    unsigned emitted=0,joint=0,rejected=0,odd=0;
    for(int scenario:{0,1}) {
        std::array<Tokens,2> inputs;
        for(unsigned i:{0u,1u}) {
            std::string prompt="Greenhouse maintenance archive.\n";
            for(unsigned j=0;j<(scenario ? (i?83u:97u) : (i?5u:2u));j++)
                prompt+="Bed "+std::to_string(j+1)+" used "+std::to_string((seed+i+7*j)%49+5)+" liters yesterday.\n";
            prompt+=i ? "Write a full TypeScript module to summarize these records, including detailed tests." :
                         "Write a stepwise guide to irrigation audits. Include worked examples and a seasonal plan.";
            inputs[i]=tok.encode_chat({{"user",prompt}},false);
        }
        std::printf("INPUT scenario=%d rows=%zu,%zu\n",scenario,inputs[0].size(),inputs[1].size());
        std::fflush(stdout);
        auto ref=generate(e,inputs,tok.eos_id,count,scenario,seed,false,true);
        {
            auto merged=generate(e,inputs,tok.eos_id,count,scenario,seed,true,true);
            merged.match(ref,true);
            assert(merged.joint>0 && !ref.joint);
            assert(ref.solo==merged.joint*2+merged.solo);
            for(auto& l:ref.lanes) {
                scores+=l.h.logits.size();
                hidden+=l.h.hidden.size();
                emitted+=unsigned(l.h.output.size()-1);
                rejected+=l.h.rejects;
                odd+=l.h.odd;
            }
            joint+=merged.joint;
            std::printf("PARITY scenario=%d joint=%u solo=%u commits=%u,%u\n",scenario,merged.joint,merged.solo,
                        unsigned(ref.lanes[0].h.commits.size()),unsigned(ref.lanes[1].h.commits.size()));
            std::fflush(stdout);
        }
        // Replay the same two requests in both orders without copying logits.
        for(int r:{0,1}){
            unsigned first=(scenario+r)&1;
            std::array<Result,2> got;
            for(unsigned pass:{0u,1u}){
                unsigned mode=first^pass;
                got[mode]=generate(e,inputs,tok.eos_id,count,scenario,seed,mode,false);
                got[mode].match(ref,false);
            }
            std::printf("PAIR %d %u %zu %zu %.5f %.5f %.5f %.5f %.5f %.5f\n",scenario,first,
                        ref.lanes[0].h.output.size()-1,ref.lanes[1].h.output.size()-1,
                        got[0].decode_ms,got[1].decode_ms,got[0].draft_ms,got[1].draft_ms,
                        got[0].target_ms,got[1].target_ms);
            std::fflush(stdout);
        }
    }
    std::printf("VERIFIED duplex layers=%d emitted=%u joint=%u rejects=%u odd=%u BF16=%llu logits=%llu\n",
                layers,emitted,joint,rejected,odd,(unsigned long long)hidden,(unsigned long long)scores);
    return 0;
}}
