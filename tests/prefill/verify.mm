#include "engine.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr uint32_t dim = 5120, vocab = 129280;
constexpr std::array<uint32_t, 7> steps{1, 2, 3, 4, 5, 6, 7};
constexpr std::array<uint32_t, 12> lengths{15, 16, 17, 64, 127, 255, 256, 257, 511, 1023, 1024, 2048};

template<class T>
static void compare(std::vector<T>& reference, id<MTLBuffer> buffer, size_t count,
                    bool first, uint32_t prompt, unsigned step, const char* label) {
    assert(buffer.contents && buffer.length >= count * sizeof(T));
    const T* p = static_cast<const T*>(buffer.contents);
    if (first) {
        assert(reference.empty());
        reference.assign(p,p+count);
        assert(std::any_of(reference.begin(),reference.end(),[](T v){return v!=0;}));
        return;
    }
    assert(reference.size() == count);
    if (!std::memcmp(reference.data(),p,count*sizeof(T))) return;
    size_t i=0;
    while (i<count && !std::memcmp(reference.data()+i,p+i,sizeof(T))) ++i;
    std::fprintf(stderr,"MISMATCH %s prefill=%u step=%u element=%zu\n",label,prompt,step,i);
    std::exit(5);
}

struct Expected {
    std::vector<uint16_t> hidden;
    std::vector<float> logits;
};

int main(int argc, char** argv) { @autoreleasepool {
    if (argc!=5) return 2;
    const int layers=std::atoi(argv[2]), repeats=std::atoi(argv[3]), seed=std::atoi(argv[4]);
    if ((layers!=4 && !(layers==40 && std::getenv("EXCLUSIVE_DUAL_TEST"))) ||
        repeats<2 || repeats>20 || repeats%2 || seed<=0) return 2;
    ds41::EngineConfig cfg;
    cfg.model_dir=argv[1];
    cfg.engram_bin=cfg.model_dir+"/engram_tables.bin";
    cfg.num_layers=layers;
    cfg.load_lm_head=true;
    cfg.load_vision=cfg.load_mtp=cfg.ced_prefill=false;
    cfg.max_seq_len=4096;
    cfg.max_chunk=2048;
    ds41::DS41Engine e;
    if (!e.init(cfg) || e.has_mtp || e.kv_disk_on || e.radius113!=0) return 3;
    e.mtl.multi=2;
    for(const auto& layer:e.layers) assert(layer.gates_paired && layer.topk_experts==6);
    std::mt19937 rng(seed);
    std::vector<int32_t> ids(cfg.max_seq_len);
    std::printf("TEST layers=%d seed=%d repeats=%d\n",layers,seed,repeats);
    uint64_t tokens=0,scores=0,pairs=0;
    for (uint32_t prompt : lengths) {
        unsigned order=rng()%2;
        for (int r=0;r<repeats;++r) {
            for(auto& id:ids) id=512+rng()%95123u;
            const unsigned first=order^(r&1);
            std::array<Expected,steps.size()+1> reference;
            double prefill[2]{},decode[2]{};
            for(unsigned pass=0;pass<2;++pass) @autoreleasepool {
                const unsigned which=first^pass;
                e.original_experts=which==0;
                e.short_dispatches=e.narrow_dispatches=0;
                uint32_t pos=0;
                for(unsigned step=0;step<reference.size();++step) {
                    uint32_t m=step ? steps[step-1] : prompt;
                    auto start=Clock::now();
                    e.forward(ids.data()+pos,m,pos,step!=0,false,nullptr,false,0);
                    double seconds=std::chrono::duration<double>(Clock::now()-start).count();
                    assert(std::isfinite(seconds) && seconds>0);
                    (step ? decode[which] : prefill[which]) += seconds;
                    auto& expected=reference[step];
                    uint32_t n=step?m:1;
                    compare(expected.hidden,e.b_x,m*dim,pass==0,prompt,step,"BF16");
                    compare(expected.logits,e.b_logits,n*vocab,pass==0,prompt,step,"logits");
                    if (pass) {
                        tokens+=m;
                        scores+=uint64_t(n)*vocab;
                    }
                    pos+=m;
                }
                const bool tiled=which && prompt>=16 && prompt<1024;
                assert(e.short_dispatches == (tiled ? unsigned(layers) : 0u));
                assert(e.narrow_dispatches == (which ? 4u*layers : 0u));
            }
            ++pairs;
            std::printf("PREFILL %u %d %u %.9f %.9f %.9f %.9f\n",prompt,r,first,
                        prefill[0],prefill[1],decode[0],decode[1]);
            std::fflush(stdout);
        }
    }
    std::printf("VERIFIED prefill layers=%d pairs=%llu BF16=%llu logits=%llu\n",
                layers,(unsigned long long)pairs,(unsigned long long)(tokens*dim),(unsigned long long)scores);
    return 0;
}}
