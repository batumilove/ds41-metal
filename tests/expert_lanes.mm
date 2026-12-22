// Compare the paged paired target with two independent ordered forwards.
// The private slice build can also load MTP for a synthetic four-layer test.
#include "engine.hpp"
#include "expert_pager.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#ifdef NDEBUG
#error "The expert lane verifier requires assertions."
#endif

using ds41::DS41Engine;
constexpr size_t vocab = 129280;
using Results = std::vector<float>;

static Results run(DS41Engine& e, bool both) {
    Results logits;
    auto flip = [&] { assert(e.exchange_prefill_sequence()); };
    auto record = [&](unsigned width) {
        assert(e.restore113());
        auto row = static_cast<const float*>(e.b_logits.contents);
        assert(std::all_of(row,row+width*vocab,[](float x){ return std::isfinite(x); }));
        logits.insert(logits.end(),row,row+width*vocab);
    };
    for (int lane=0;lane<2;++lane) {
        e.reset_kv();
        flip();
    }
    // A recoverable decline and a missing history have different semantics.
    // Neither may write to the fresh lanes before the first valid step.
    if (both) {
        int32_t ids[]{300,301};
        assert(e.paired(nullptr,2,0,1,0,nullptr)==-1);
        e.radius113=2.45f;
        assert(e.paired(ids,2,0,1,0,nullptr)==-1);
        e.radius113=0.f;
        assert(e.paired(ids,2,1,1,0,nullptr)==-2);
        assert(e.paired(ids,2,0,1,1,nullptr)==-2);
        assert(e.live_tokens.empty() && e.spare.live.empty());
        assert(e.engram.seq_cache.empty() && e.spare.seq.empty());
    }
    std::mt19937 rng(412);
    unsigned a=0,b=0;
    for (const auto& widths : {std::pair{2u,3u},{1u,4u},{5u,2u},{6u,6u},{2u,1u},{1u,1u}}) {
        const auto [m,n] = widths;
        int32_t x[12];
        for (auto& t:x) t=300+rng()%50000;
        double ms=0;
        if (both) {
            assert(e.paired(x,m+n,a,m,b,&ms)>=0);
            record(m+n);
        } else {
            assert(e.forward(x,m,a,true,false,&ms,false,0)>=0);
            record(m);
            flip();
            assert(e.forward(x+m,n,b,true,false,&ms,false,0)>=0);
            record(n);
            flip();
        }
        a+=m;
        b+=n;
        assert(e.live_tokens.size()==a && e.spare.live.size()==b);
        std::printf("%s rows=%u,%u pos=%u,%u\n",both?"paired":"serial",m,n,a,b);
        std::fflush(stdout);
    }
    return logits;
}

int main(int argc, char** argv) {
    if (argc!=2 && argc!=3) return 2;
    const bool full = argc==3 && std::string(argv[2])=="--full";
    if (argc==3 && (!full || !std::getenv("EXCLUSIVE_DUAL_TEST"))) return 2;
    @autoreleasepool {
        ds41::EngineConfig cfg;
        cfg.model_dir=argv[1];
        cfg.engram_bin=cfg.model_dir+"/engram_tables.bin";
        cfg.num_layers=full?40:4;
        cfg.expert_banks=full?12:1;
        cfg.load_mtp=cfg.dual_decode=true;
        cfg.max_chunk=256;
        cfg.max_seq_len=4096;
        cfg.load_vision=cfg.ced_prefill=false;
        DS41Engine e;
        assert(e.init(cfg) && e.has_mtp && e.second_topk && e.second_rows && !e.kv_disk_on);
        e.mtl.multi=2;
        const auto serial=run(e,false);
        const auto paired=run(e,true);
        assert(serial.size()==34*vocab && serial.size()==paired.size());
        for (size_t j=0;j<serial.size();++j) if (std::memcmp(&serial[j],&paired[j],sizeof(float))) {
            std::fprintf(stderr,"Mismatch row=%zu logit=%zu serial=%a paired=%a\n",
                         j/vocab,j%vocab,serial[j],paired[j]);
            return 1;
        }
        uint64_t hits=0,misses=0;
        for (const auto& bank:e.expert_pager->banks) {
            hits+=bank.cache.hits;
            misses+=bank.cache.misses;
        }
        std::printf("VERIFIED paged lanes layers=%d logits=%zu hits=%llu misses=%llu read=%.2f GiB\n",
                    cfg.num_layers,serial.size(),(unsigned long long)hits,(unsigned long long)misses,
                    double(misses*ds41::paging::raw_expert_bytes)/(1ull<<30));
    }
}
