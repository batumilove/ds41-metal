#include <cassert>
#include <random>
#include <array>
using Gate = ds41::RequestGate;
using namespace std::chrono_literals;

struct Result {
    std::vector<int32_t> ids;
    std::string why, error;
    unsigned pauses, encoder_yields;
    int cached, mtp;
    bool cancelled;
    double pause_s, decode_pause_s;
};

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc!=4) return 2;
        int count = std::atoi(argv[2]), seed = std::atoi(argv[3]);
        const bool inputs_only=std::string(argv[2])=="inputs-only";
        if (inputs_only) count=40;
        if (count!=4 && !(count==40 && (inputs_only || std::getenv("EXCLUSIVE_DUAL_TEST")))) return 2;
        ds41::EngineConfig cfg;
        cfg.model_dir=argv[1];
        cfg.engram_bin=cfg.model_dir+"/engram_tables.bin";
        cfg.num_layers=count;
        cfg.load_vision=false;
        cfg.max_seq_len=count==40 ? 16384 : 4096;
        cfg.max_chunk=count==40 ? 8192 : 256;
        cfg.ced_prefill=count==40;
        ds41::BPETokenizer tok;
        if (!tok.init(cfg.model_dir+"/tokenizer.bin")) return 3;
        // SHORTLIST
        ds41::DS41Engine eng;
        if (!inputs_only && (!eng.init(cfg) || !eng.has_mtp || eng.kv_disk_on)) return 4;
        std::mt19937 rng(seed);
        std::array<std::vector<int32_t>,2> prompts;
        std::array<std::vector<ds41::EncodedImageSpan>,2> spans;
        auto sample = [&](int lane, int mode, Gate& gate, bool first, bool cancel) -> Result {
            @autoreleasepool {
                ds41::GateGuard guard(gate,true,true,true,{});
                assert(guard.acquired);
                if (first) {
                    auto until=Gate::Clock::now()+5s;
                    while (!gate.status().queued) {
                        assert(Gate::Clock::now()<until);
                        std::this_thread::yield();
                    }
                }
                observed.clear();
                ChatReq req;
                req.seed=seed+10*mode+lane;
                req.profile.pool=mode==2 && lane ? 16 : 0;
                req.profile.mtp=mode==3 && lane ? 0 : 1;
                req.thinking=false;
                float temperature = mode==0 ? 0.f : .2f;
                auto r=run_generate(eng,tok,prompts[lane],lane?29:46,temperature,.95f,
                    true,true,false,{},nullptr,&spans[lane],[&]{return cancel && observed.size()>=8;},&req,&guard);
                guard.result=r.cancelled ? Gate::Result::Cancelled :
                    (r.error_code.empty()?Gate::Result::Done:Gate::Result::Error);
                return Result{observed,r.finish_reason,r.error_code,guard.ticket.pauses,r.encoder_yields,
                    r.cached_tokens,r.mtp_cycles,r.cancelled,r.pause_s,r.decode_pause_s};
            }
        };
        int tokens=0, drafts=0;
        unsigned switches=0, encoder_yields=0;
        for (int mode=0;mode<(count==4 ? 6 : 5);++mode) {
            for (int j=0;j<2;++j) {
                auto& p=prompts[j];
                if (count==40) {
                    // Main prompt minus the final token and the 128-token
                    // suffix snapshot gives 8,320 or exactly 4,096 rows.
                    // Exercise the real layer-8 cut and async next chunk.
                    const size_t n=mode==0 ? (j?4225:8449) : (j?147:607);
                    std::string label=j?"Canal":"Orchard";
                    std::string data;
                    for (size_t k=0;k<n/5;++k)
                        data+=label+" "+std::to_string(k)+": reading "+std::to_string(rng()%98)+" units.\n";
                    auto header=tok.encode(data);
                    p=tok.encode_chat({{"user","\nFor the readings above, write a field technician's "
                        "handbook on quality control. Include a numbered list of fifteen detailed steps."}},false);
                    assert(p.size()<n && p[0]==tok.bos_id && p[1]==tok.user_id && p.back()==tok.think_end_id);
                    assert(header.size()>=n-p.size());
                    p.insert(p.begin()+2,header.begin(),header.begin()+(n-p.size()));
                    assert(p.size()==n);
                    continue;
                }
                p.resize(j?147:607);
                for (auto& i:p) i=320+(rng()%31000);
                p[0]=tok.bos_id;
                p[1]=tok.user_id;
                p.back()=tok.assistant_id;
                if (mode==5) {
                    // Two distinct image inputs. The first crosses a chunk
                    // boundary, so another request overwrites the image mask
                    // before the remainder of its image can be processed.
                    auto& span=spans[j].emplace_back();
                    span.start_pos=j ? 9 : 241;
                    span.n_llm_h=4;
                    span.n_llm_w=7;
                    span.n_tokens=ds41::VisionEncoder::num_image_tokens(span.n_llm_h,span.n_llm_w);
                    span.content_hash=seed+j+1;
                    span.embeds=eng.mtl.alloc_shared(size_t(span.n_tokens)*5120*2);
                    auto values=static_cast<uint16_t*>(span.embeds.contents);
                    assert(values && span.start_pos+span.n_tokens<p.size());
                    for(unsigned k=0;k<span.n_tokens*5120u;++k)
                        values[k]=ds41::float_to_bf16_rne(float(int(rng()%201u)-100)/8192.f);
                    std::fill_n(p.begin()+span.start_pos,span.n_tokens,129264);
                }
            }
            if (inputs_only) {
                std::printf("PROMPTS mode=%d rows=%zu,%zu\n",mode,prompts[0].size(),prompts[1].size());
                continue;
            }
            eng.kv_snapshots.clear();
            Gate solo;
            std::array<Result,2> ref,trial;
            eng.cfg.yield_prefill=false;
            for (int j=0;j<2;++j) ref[j]=sample(j,mode,solo,false,false);
            eng.cfg.yield_prefill=true;
            // Start from an empty LRU for both paths. A second pass also
            // exercises the exact-prefix predictor and MTP window restore.
            eng.kv_snapshots.clear();
            Gate gate(12s,120s,0ms);
            std::thread t([&]{trial[0]=sample(0,mode,gate,true,false);});
            auto deadline=Gate::Clock::now()+5s;
            while (!gate.status().active) {
                assert(Gate::Clock::now()<deadline);
                std::this_thread::yield();
            }
            trial[1]=sample(1,mode,gate,false,mode==4);
            t.join();
            for (int j=0;j<2;++j) {
                const auto& a=ref[j]; const auto& b=trial[j];
                assert(a.cached==0 && b.cached==0 && !a.cancelled && !a.encoder_yields);
                if (count==40) assert(a.error.empty() && b.error.empty());
                if (mode==4 && j) {
                    assert(b.cancelled && b.ids.size()>=8 && b.ids.size()<=a.ids.size() &&
                           std::equal(b.ids.begin(),b.ids.end(),a.ids.begin()));
                } else if (a.ids!=b.ids || a.why!=b.why || a.error!=b.error || b.cancelled) {
                    auto ix=std::mismatch(a.ids.begin(),a.ids.end(),b.ids.begin(),b.ids.end());
                    std::fprintf(stderr,"DIVERGED mode=%d lane=%d first_difference=%td reference=%zu interleaved=%zu\n",
                        mode,j,ix.first-a.ids.begin(),a.ids.size(),b.ids.size());
                    return 5;
                }
                assert(a.ids.size()>=8 && b.pauses>0 && b.pause_s>0);
                assert(b.encoder_yields<=b.pauses);
                encoder_yields+=b.encoder_yields;
                tokens+=b.ids.size();
                drafts+=b.mtp;
            }
            if ((count==4 && mode!=5) || mode==0) assert(trial[0].encoder_yields && trial[1].encoder_yields);
            else assert(!trial[0].encoder_yields && !trial[1].encoder_yields);
            auto status=gate.status();
            assert(!status.active && !status.queued && !status.paused && status.handoffs>=4);
            switches+=status.handoffs;
            std::printf("SLICE mode=%d generated=%zu,%zu pauses=%u,%u decode_paused=%.4f,%.4f mtp=%d,%d cancelled=%llu\n",
                        mode,trial[0].ids.size(),trial[1].ids.size(),trial[0].pauses,trial[1].pauses,
                        trial[0].decode_pause_s,trial[1].decode_pause_s,trial[0].mtp,trial[1].mtp,
                        (unsigned long long)status.cancelled);
            std::fflush(stdout);
            if (mode==4) assert(status.cancelled==1);
            else {
                for (int j=0;j<2;++j) {
                    auto again=sample(j,mode,solo,false,false);
                    assert(again.cached==int(prompts[j].size())-1);
                    if (again.ids!=ref[j].ids) {
                        std::fprintf(stderr,"WARM DIVERGENCE mode=%d lane=%d\n",mode,j);
                        return 6;
                    }
                }
            }
        }
        if (inputs_only) return 0;
        assert(drafts>0);
        assert(encoder_yields>=(count==4 ? 10u : 2u));
        std::printf("VERIFIED slice layers=%d seed=%d tokens=%d mtp_steps=%d handoffs=%u encoder_yields=%u\n",
                    count,seed,tokens,drafts,switches,encoder_yields);
    }
}
