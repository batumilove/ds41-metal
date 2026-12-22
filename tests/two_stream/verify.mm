#include "engine.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

using ds41::DS41Engine;
using Token = int32_t;
using Tensor = std::vector<uint16_t>;
using Clock = std::chrono::steady_clock;
constexpr unsigned dim = 5120;
constexpr unsigned chunk = 256;
constexpr unsigned vocab = 129280;

struct Step {
    uint32_t width[2];
    double time[2] = {};
    double gpu[2] = {};
    Tensor result[2];
    std::vector<uint32_t> logits[2];
    explicit Step(std::array<uint32_t,2> w) : width{w[0],w[1]} {}
};

static Tensor rows(DS41Engine& e, unsigned w) {
    auto* p = static_cast<const uint16_t*>(e.b_x.contents);
    return Tensor(p, p+size_t(w)*dim);
}

static void prefill(DS41Engine& e, const Token* tok, uint32_t len) {
    e.reset_kv();
    for (uint32_t i=0; i<len; i+=chunk)
        e.forward(tok+i, std::min(chunk,len-i), i, false, false, nullptr, false, 0);
}

static void run(DS41Engine& e, const std::array<std::vector<Token>,2>& sequences,
                uint32_t pa, uint32_t pb, std::vector<Step>& jobs, bool paired) {
    uint32_t start[2]={pa,pb};
    prefill(e,sequences[0].data(),pa);
    assert(e.exchange_prefill_sequence());
    prefill(e,sequences[1].data(),pb);
    assert(e.exchange_prefill_sequence());
    for (auto& job: jobs) {
        auto w=job.width;
        const Token* a=sequences[0].data()+start[0];
        const Token* b=sequences[1].data()+start[1];
        double ms=0, msb=0;
        auto& result=job.result[paired];
        result.clear();
        auto& bits=job.logits[paired];
        bits.clear();
        auto observe=[&](unsigned n) {
            if (!e.cfg.load_lm_head) return;
            size_t offset=bits.size();
            bits.resize(offset+size_t(n)*vocab);
            memcpy(bits.data()+offset,e.b_logits.contents,size_t(n)*vocab*4);
        };
        // The last step reads each stream using its ordinary isolated
        // method to catch stale writes that only affect the next token.
        if (paired && &job!=&jobs.back()) {
            Token both[12];
            std::copy_n(a,w[0],both);
            std::copy_n(b,w[1],both+w[0]);
            if (e.paired(both,w[0]+w[1],start[0],w[0],start[1],&ms) < 0) std::abort();
            result=rows(e,w[0]+w[1]);
            observe(w[0]+w[1]);
            job.gpu[paired]=e.probe_gpu_ms;
        } else {
            e.forward(a,w[0],start[0],true,false,&ms,false,0);
            result=rows(e,w[0]);
            observe(w[0]);
            job.gpu[paired]=e.probe_gpu_ms;
            assert(e.exchange_prefill_sequence());
            e.forward(b,w[1],start[1],true,false,&msb,false,0);
            const auto other=rows(e,w[1]);
            observe(w[1]);
            job.gpu[paired]+=e.probe_gpu_ms;
            result.insert(result.end(),other.begin(),other.end());
            assert(e.exchange_prefill_sequence());
        }
        job.time[paired]=ms+msb;
        start[0]+=w[0]; start[1]+=w[1];
        assert(e.live_tokens.size()==start[0] && e.spare.live.size()==start[1]);
    }
    for (int k=0; k<2; ++k) {
        const auto& live = k ? e.spare.live : e.live_tokens;
        assert(std::equal(live.begin(),live.end(),sequences[k].begin()));
    }
}

int main(int argc,char** argv) {
    @autoreleasepool {
        if (argc<2 || argc>6) return 2;
        const int layers=argc>2 ? std::atoi(argv[2]) : 4;
        const int rounds=argc>3 ? std::atoi(argv[3]) : 1;
        const int seed=argc>4 ? std::atoi(argv[4]) : 913657;
        const int layout=argc>5 ? std::atoi(argv[5]) : 0;
        if (layout && (layers!=4 || (layout!=14 && layout!=20))) return 2;
        if (layers<1 || layers>40 || rounds<1 || rounds>8) return 2;
        if (layers>4 && !std::getenv("EXCLUSIVE_DUAL_TEST")) return 2;
        ds41::EngineConfig cfg;
        cfg.model_dir=argv[1];
        cfg.engram_bin=cfg.model_dir+"/engram_tables.bin";
        cfg.num_layers=layers;
        cfg.test_layout=layout;
        cfg.load_lm_head=true;
        cfg.load_mtp=false;
        cfg.load_vision=false;
        cfg.max_seq_len=4096;
        cfg.max_chunk=chunk;
        cfg.ced_prefill=false;
        DS41Engine e;
        if (!e.init(cfg)) return 3;
        e.mtl.multi=2;
        e.second_topk=e.mtl.alloc_private_rw(e.b_idx_topk.length);
        e.second_rows=e.mtl.alloc_private_rw(e.mtl.rows318.length);
        std::mt19937 rng(seed);
        std::array<std::vector<Token>,2> seq;
        for (auto& v:seq) {
            v.resize(cfg.max_seq_len);
            for (auto& t:v) t=256+(rng()%31000);
        }
        unsigned rows_checked=0, steps=0, sentinels=0;
        double serial=0, paired=0, gpu[2]{};
        using Shape = std::array<uint32_t,2>;
        std::printf("TEST layers=%d layout=%d seed=%d rounds=%d head=%d\n",layers,layout,seed,rounds,int(cfg.load_lm_head));
        for (int repeat=0; repeat<rounds; ++repeat) {
            if (repeat) for (auto& v:seq) for (auto& t:v) t=256+(rng()%31000);
            for (auto context: {Shape{5,11},Shape{189,263},Shape{1023,1126},Shape{2154,1989}}) {
                std::vector<Step> jobs;
                for (auto w: {Shape{1,1},Shape{2,3},Shape{4,4},Shape{5,3},Shape{6,6},
                              Shape{7,1},Shape{3,2},Shape{1,4},Shape{4,5},Shape{5,5},Shape{2,2},Shape{3,3},
                              Shape{8,4},Shape{9,1},Shape{1,11}})
                    jobs.emplace_back(w);
                std::shuffle(jobs.begin()+1,jobs.end(),rng);
                jobs.emplace_back(Shape{1,1});
                for (int reverse=0; reverse<2; ++reverse) {
                bool flip=(repeat+reverse)%2;
                run(e,seq,context[0],context[1],jobs,flip);
                run(e,seq,context[0],context[1],jobs,!flip);
                for (auto& job:jobs) {
                    const auto& ref=job.result[0];
                    const auto& trial=job.result[1];
                    assert(ref.size()==trial.size());
                    if (ref!=trial) {
                        auto diff=std::mismatch(ref.begin(),ref.end(),trial.begin());
                        size_t offset=diff.first-ref.begin();
                        size_t errors=0;
                        for (size_t j=0; j<ref.size(); j++) errors+=ref[j]!=trial[j];
                        std::fprintf(stderr,"DIVERGED step=%u layers=%d prefix=%u,%u width=%u,%u row=%zu col=%zu differences=%zu\n",
                            steps,layers,context[0],context[1],job.width[0],job.width[1],offset/dim,offset%dim,errors);
                        return 4;
                    }
                    if (job.logits[0]!=job.logits[1]) {
                        const auto& u=job.logits[0];
                        const auto& v=job.logits[1];
                        assert(u.size()==v.size());
                        size_t offset=std::mismatch(u.begin(),u.end(),v.begin()).first-u.begin();
                        std::fprintf(stderr,"LOGITS DIVERGED step=%u width=%u,%u row=%zu col=%zu\n",
                            steps,job.width[0],job.width[1],offset/vocab,offset%vocab);
                        return 5;
                    }
                    assert(job.logits[0].size()==size_t(job.width[0]+job.width[1])*vocab);
                    assert(std::any_of(ref.begin(),ref.end(),[](uint16_t x){return x!=0;}));
                    rows_checked+=job.width[0]+job.width[1];
                    if (&job==&jobs.back()) { ++sentinels; continue; }
                    serial+=job.time[0]; paired+=job.time[1];
                    gpu[0]+=job.gpu[0]; gpu[1]+=job.gpu[1];
                    std::printf("PAIR %d %d %u %u %u %u %.5f %.5f %.5f %.5f\n",repeat,int(flip),context[0],context[1],
                        job.width[0],job.width[1],job.time[0],job.time[1],job.gpu[0],job.gpu[1]);
                    ++steps;
                }
                std::fflush(stdout);
                }
            }
        }
        std::printf("VERIFIED layers=%d layout=%d steps=%u sentinels=%u rows=%u BF16=%u logits=%llu serial_ms=%.3f paired_ms=%.3f gpu_serial=%.3f gpu_paired=%.3f\n",
                    layers,layout,steps,sentinels,rows_checked,rows_checked*dim,
                    static_cast<unsigned long long>(rows_checked)*vocab,serial,paired,gpu[0],gpu[1]);
    }
}
