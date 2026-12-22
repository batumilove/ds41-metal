// Four real layers, identical synthetic inputs, no server, no production caches.
// Compare every restored logit. A single bank forces evictions across layers.
#include "engine.hpp"
#include "expert_pager.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#ifdef NDEBUG
#error "The expert parity verifier requires assertions."
#endif

namespace {
constexpr unsigned vocab=129280;
using RowSet = std::vector<float>;
static std::vector<RowSet> collect(const std::string& model, unsigned banks) {
    @autoreleasepool {
        ds41::EngineConfig cfg;
        cfg.model_dir=model;
        cfg.engram_bin=model+"/engram_tables.bin";
        cfg.num_layers=4;
        cfg.max_seq_len=4096;
        cfg.max_chunk=512;
        cfg.load_mtp=false;
        cfg.load_vision=false;
        cfg.ced_prefill=false;
        cfg.expert_banks=banks;
        ds41::DS41Engine e;
        assert(e.init(cfg));
        assert(!e.has_mtp && !e.kv_disk_on);
        std::vector<RowSet> out;
        std::mt19937 rng(377);
        std::vector<int32_t> input(512);
        unsigned pos=0;
        unsigned cases=0;
        for (unsigned m : {1u,16u,2u,3u,4u,5u,8u,12u,13u,257u,1u,6u}) {
            for (auto& v : input) v=300+rng()%50000;
            bool verify=m<=12 && cases!=0;
            double ms=0;
            auto token=e.forward(input.data(),m,pos,verify,false,verify?&ms:nullptr,false,0);
            assert(token>=0 && token<int(vocab) && e.restore113());
            const float* x=static_cast<const float*>(e.b_logits.contents);
            out.emplace_back(x,x+vocab*(verify?m:1u));
            assert(std::all_of(out.back().begin(),out.back().end(),[](float v){return std::isfinite(v);}));
            std::printf("banks=%u step=%u width=%u pos=%u token=%d\n",banks,cases,m,pos,token);
            std::fflush(stdout);
            pos+=m;
            ++cases;
        }
        if (banks) {
            auto& c=e.expert_pager->banks[0].cache;
            assert(c.hits>0 && c.misses>384);
            std::printf("Bank hits %llu misses %llu\n",(unsigned long long)c.hits,(unsigned long long)c.misses);
        }
        return out;
    }
}
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    auto baseline=collect(argv[1],0);
    auto paged=collect(argv[1],1);
    assert(baseline.size()==paged.size());
    size_t checked=0;
    for (size_t i=0;i<baseline.size();++i) {
        auto& a=baseline[i];
        auto& b=paged[i];
        assert(a.size()==b.size());
        if (std::memcmp(a.data(),b.data(),a.size()*sizeof(float))) {
            for (size_t j=0;j<a.size();++j) if (std::memcmp(&a[j],&b[j],4)) {
                std::fprintf(stderr,"Mismatch step=%zu logit=%zu resident=%a paged=%a\n",i,j,a[j],b[j]);
                return 1;
            }
        }
        checked+=a.size();
    }
    std::printf("VERIFIED %zu bit-identical logits over %zu steps, four layers\n",checked,baseline.size());
}
