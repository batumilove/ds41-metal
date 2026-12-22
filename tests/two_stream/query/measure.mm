// Compare three paths using the same four physical layers, full head and
// synthetic histories. Verify each row and a final serial read after each path.
#include "engine.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using ds41::DS41Engine;
using Token=int32_t;
using Shape=std::array<unsigned,2>;
using Input=std::array<std::vector<Token>,2>;
constexpr unsigned vocab=129280, dim=5120;
#include "state.inc"

struct Step {
    Shape width;
    std::vector<uint16_t> words;
    std::vector<uint32_t> scores;
    double wall[3]{},gpu[3]{};
    explicit Step(Shape w):width(w){}
    void observe(DS41Engine& e, unsigned n, unsigned offset, bool control) {
        assert(!e.scoresIndexed && !e.short113 && !e.failed113);
        const auto* hidden=static_cast<const uint16_t*>(e.b_x.contents);
        const auto* logits=static_cast<const uint32_t*>(e.b_logits.contents);
        const size_t h=n*dim, s=n*vocab;
        if(control) {
            assert(words.size()==offset*dim && scores.size()==offset*vocab);
            assert(std::any_of(hidden,hidden+h,[](auto x){return x!=0;}));
            for(size_t i=0;i<h;i++)assert((hidden[i]&0x7f80u)!=0x7f80u);
            for(size_t i=0;i<s;i++)assert((logits[i]&0x7f800000u)!=0x7f800000u);
            words.insert(words.end(),hidden,hidden+h);
            scores.insert(scores.end(),logits,logits+s);
        } else {
            assert(words.size()>=(offset+n)*dim && scores.size()>=(offset+n)*vocab);
            assert(std::memcmp(words.data()+offset*dim,hidden,h*2)==0);
            assert(std::memcmp(scores.data()+offset*vocab,logits,s*4)==0);
        }
    }
};

static void run(DS41Engine& e,const Input& input,Shape start,std::vector<Step>& jobs,unsigned mode) {
    assert(mode<=2);
    e.join_query=(mode==2);
    for(unsigned lane:{0u,1u}) {
        synthetic(e,input[lane].data(),start[lane],lane,mode!=0);
        assert(e.exchange_prefill_sequence());
    }
    for(auto& j:jobs) @autoreleasepool {
        const auto w=j.width;
        assert(start[0]+w[0]<=long_probe::limit && start[1]+w[1]<=long_probe::limit);
        const Token* a=input[0].data()+start[0];
        const Token* b=input[1].data()+start[1];
        double ms=0;
        if(mode && &j!=&jobs.back()) {
            const unsigned depth[]={1,1};
            Token tokens[12];
            assert(w[0]+w[1]<=12);
            std::copy_n(a,w[0],tokens);
            std::copy_n(b,w[1],tokens+w[0]);
            if (e.paired(tokens,w[0]+w[1],start[0],w[0],start[1],&ms,w.data(),depth)<0)
                std::abort();
            j.gpu[mode]=e.probe_gpu_ms;
            j.wall[mode]=ms;
            j.observe(e,w[0]+w[1],0,false);
        } else {
            for(unsigned i:{0u,1u}) {
                e.forward(i?b:a,w[i],start[i],true,false,&ms,false,0);
                j.gpu[mode]+=e.probe_gpu_ms;
                j.wall[mode]+=ms;
                j.observe(e,w[i],i?w[0]:0,!mode);
                assert(e.exchange_prefill_sequence());
            }
        }
        assert(j.words.size()==(w[0]+w[1])*dim && j.scores.size()==(w[0]+w[1])*vocab);
        assert(std::isfinite(j.wall[mode]) && std::isfinite(j.gpu[mode]) &&
               j.gpu[mode]>0 && j.wall[mode]+.01>=j.gpu[mode]);
        start[0]+=w[0];start[1]+=w[1];
        assert(e.live_tokens.size()==start[0] && e.spare.live.size()==start[1]);
    }
    for (unsigned i:{0u,1u}) {
        const auto& live=i ? e.spare.live : e.live_tokens;
        assert(std::equal(live.begin(),live.end(),input[i].begin()));
    }
}

int main(int argc,char** argv) { @autoreleasepool {
    if(argc!=3)return 2;
    int layout=std::atoi(argv[2]);
    if(layout!=0 && layout!=14 && layout!=20)return 2;
    constexpr unsigned seed=519015;
    ds41::EngineConfig cfg;
    cfg.model_dir=argv[1];cfg.engram_bin=cfg.model_dir+"/engram_tables.bin";
    cfg.num_layers=4;cfg.test_layout=layout;cfg.max_seq_len=long_probe::limit;cfg.max_chunk=256;
    cfg.load_lm_head=cfg.load_mtp=true;
    cfg.load_vision=cfg.ced_prefill=false;
    ds41::BPETokenizer tok;
    if(!tok.init(cfg.model_dir+"/tokenizer.bin"))return 3;
    #include "shortlist.inc"
    DS41Engine e;
    if(!e.init(cfg) || !e.has_mtp || e.kv_disk_on || e.radius113!=0)return 4;
    e.second_topk=e.mtl.alloc_private_rw(e.b_idx_topk.length);
    e.second_rows=e.mtl.alloc_private_rw(e.mtl.rows318.length);
    e.second_tree_kv=e.mtl.alloc_private_rw(e.b_tree_comp_kv.length);
    e.second_tree_idx=e.mtl.alloc_private_rw(e.b_tree_idx_k.length);
    e.draft_top3=true;e.mtl.multi=2;
    std::mt19937 rng(seed);
    Input input;
    for(auto& v:input) {
        v.resize(cfg.max_seq_len);
        for(auto& token:v)token=256+(rng()%31000);
    }
    std::vector<Shape> contexts={{263,334},{8931,9262}};
    contexts.insert(contexts.end(),long_probe::contexts.begin(),long_probe::contexts.end());
    unsigned rows=0,checks=0,sentinels=0;
    std::printf("QUERY layout=%d layers=4 seed=%u\n",layout,seed);
    for(auto ctx:contexts) {
        std::vector<Shape> shapes={{1,1},{2,3},{4,4},{5,3},{6,6},{7,1},{3,2},{1,4},
            {4,5},{5,5},{2,2},{3,3},{8,4},{9,1},{1,11}};
        std::shuffle(shapes.begin()+1,shapes.end(),rng);
        for(unsigned rev:{0u,1u}) {
            std::vector<Step> jobs;
            for(auto w:shapes)jobs.emplace_back(w);
            jobs.emplace_back(Shape{1,1});
            run(e,input,ctx,jobs,0);
            run(e,input,ctx,jobs,1+rev);
            run(e,input,ctx,jobs,2-rev);
            for(auto& j:jobs) {
                rows+=j.width[0]+j.width[1];
                if(&j==&jobs.back()){sentinels++;continue;}
                std::printf("Q %u %u %u %u %u %.6f %.6f %.6f %.6f %.6f %.6f\n",ctx[0],ctx[1],
                    rev,j.width[0],j.width[1],j.wall[0],j.wall[1],j.wall[2],j.gpu[0],j.gpu[1],j.gpu[2]);
                checks++;
            }
            std::fflush(stdout);
        }
    }
    std::printf("VERIFIED-QUERY layout=%d steps=%u sentinels=%u rows=%u hidden=%u logits=%llu\n",
                layout,checks,sentinels,rows,rows*dim,(unsigned long long)rows*vocab);
}}
