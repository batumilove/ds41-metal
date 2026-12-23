// Appended to the production request logic by generate_slice.py. Compare
// complete token streams across a real pair of request-owning threads.
#include <cassert>
#include <array>
#include <chrono>
#include <thread>
#ifdef NDEBUG
#error "Request verification requires assertions"
#endif

using namespace std::chrono_literals;
using Gate=ds41::RequestGate;
struct Reply {
    std::vector<int32_t> tokens;
    std::string finish, error;
    unsigned packed_odd;
};

int main(int argc,char** argv) {
    if (argc!=2 && argc!=3) return 2;
    const bool full=argc==3 && std::string(argv[2])=="--full";
    if (argc==3 && (!full || !std::getenv("EXCLUSIVE_DUAL_TEST"))) return 2;
    @autoreleasepool {
        ds41::EngineConfig cfg;
        cfg.model_dir=argv[1];
        cfg.engram_bin=cfg.model_dir+"/engram_tables.bin";
        cfg.num_layers=full?40:4;
        cfg.expert_banks=full?12:1;
        cfg.load_mtp=cfg.dual_decode=true;
        cfg.load_vision=cfg.ced_prefill=false;
        cfg.max_chunk=256;
        cfg.max_seq_len=4096;
        ds41::BPETokenizer tok;
        assert(tok.init(cfg.model_dir+"/tokenizer.bin"));
        // SHORTLIST
        ds41::DS41Engine eng;
        assert(eng.init(cfg) && eng.has_mtp && eng.second_topk && eng.second_rows && !eng.kv_disk_on);
        std::array<std::vector<int32_t>,2> prompts;
        prompts[0]=tok.encode_chat({{"user","Describe three recipes using mushrooms."}},false);
        prompts[1]=tok.encode_chat({{"user","Explain CPU cache misses with a small code example."}},false);
        unsigned tested=0,rollback_count=0;
        for (int mode=0;mode<2;++mode) {
            // Zero-length slices force prefill handoffs. Long slices start
            // pairing from the queue and repeatedly use the suspended lane.
            Gate gate(12s,120s,mode?0s:3600s);
            DualPairCoordinator coord;
            auto request=[&](int lane,bool concurrent) -> Reply {
                @autoreleasepool {
                    ChatReq req;
                    req.seed=20261222+7*mode+lane;
                    req.temperature=mode?.7f:.2f;
                    req.max_tokens=lane?19:24;
                    req.thinking=false;
                    // Stress the straight trunk and misses on both lanes.
                    // Keep actual MTP, the full target sampler and its RNG.
                    req.profile.cost=0;
                    req.profile.max_draft=3;
                    req.profile.sample_tree=-1;
                    req.profile.series=req.profile.branch=req.profile.policy=req.profile.phrase=0;
                    req.profile.mix=0;
                    req.profile.cache=0;
                    assert(dual_request_eligible(req,true));
                    ds41::GateGuard guard(gate,true,true,false,{},concurrent,dual_profile_key(req));
                    assert(guard.acquired);
                    if (concurrent && !lane) {
                        auto until=Gate::Clock::now()+10s;
                        while (!gate.status().queued) {
                            assert(Gate::Clock::now()<until);
                            std::this_thread::yield();
                        }
                    }
                    observed.clear();
                    packed_odd=0;
                    auto r=run_generate(eng,tok,prompts[lane],req.max_tokens,req.temperature,
                        req.top_p,true,false,false,{},nullptr,nullptr,nullptr,&req,&guard,
                        concurrent?&coord:nullptr);
                    // Four layers feeding the real head can propose arbitrary
                    // byte fragments. Check them with an independent decoder.
                    std::string raw;
                    for (auto id : observed) {
                        assert(id >= 0 && uint32_t(id) < tok.vocab_size);
                        if (id != tok.think_start_id && id != tok.think_end_id)
                            raw += tok.decode_token(id);
                    }
                    const bool valid = [[NSString alloc] initWithBytes:raw.data()
                        length:raw.size() encoding:NSUTF8StringEncoding] != nil;
                    if (r.cancelled || r.cached_tokens || !r.error_code.empty() || !valid) {
                        // Report only control fields, never token IDs or text.
                        std::fprintf(stderr,
                            "[request-check] layers=%d mode=%d lane=%d concurrent=%d paired=%llu "
                            "finish=%s code=%s cancelled=%d cached=%d count=%d observed=%zu utf8=%d\n",
                            cfg.num_layers,mode,lane,int(concurrent),(unsigned long long)coord.paired_count(),
                            r.finish_reason.c_str(),r.error_code.c_str(),int(r.cancelled),r.cached_tokens,
                            r.completion_tokens,observed.size(),int(valid));
                    }
                    assert(!r.cancelled && !r.cached_tokens);
                    // Only this fixed-seed truncated stack reaches an invalid
                    // byte sequence. Require the precise rejection in both
                    // schedules, with no exception for a real 40-layer run.
                    if (!full && mode==0 && lane==0) {
                        assert(!valid && observed.size()==17);
                        assert(r.error_code=="invalid_utf8" && r.finish_reason=="error");
                    } else {
                        assert(valid && r.error_code.empty());
                        assert(r.finish_reason=="stop" || r.finish_reason=="length");
                        if (!full) assert(r.finish_reason=="length" && r.completion_tokens==req.max_tokens);
                    }
                    assert(size_t(r.completion_tokens)==observed.size() && !observed.empty());
                    assert(r.pause_s==guard.ticket.paused_s && r.decode_pause_s>=0);
                    guard.result=r.error_code.empty()?Gate::Result::Done:Gate::Result::Error;
                    return {observed,r.finish_reason,r.error_code,packed_odd};
                }
            };
            const Reply serial[2]={request(0,false),request(1,false)};
            Reply paired[2];
            std::thread a([&]{paired[0]=request(0,true);});
            auto until=Gate::Clock::now()+10s;
            while (!gate.status().active) {
                assert(Gate::Clock::now()<until);
                std::this_thread::yield();
            }
            std::thread b([&]{paired[1]=request(1,true);});
            a.join();
            b.join();
            for(int j=0;j<2;++j) {
                assert(serial[j].finish==paired[j].finish && serial[j].error==paired[j].error &&
                       serial[j].tokens==paired[j].tokens);
                tested+=unsigned(paired[j].tokens.size());
                rollback_count+=paired[j].packed_odd;
            }
            const auto state=gate.status();
            std::printf("mode=%d paired=%llu declined=%llu tokens=%zu,%zu packed_odd=%u,%u\n",
                mode,(unsigned long long)coord.paired_count(),(unsigned long long)coord.declined_count(),
                paired[0].tokens.size(),paired[1].tokens.size(),paired[0].packed_odd,paired[1].packed_odd);
            std::fflush(stdout);
            const unsigned expected_errors=(!full && mode==0)?2:0;
            assert(state.finished==4-expected_errors && state.errors==expected_errors);
            assert(!state.active && !state.queued && !state.paused && !state.finishing &&
                   !state.cancelled && !state.refused);
            assert(coord.paired_count()>1);
        }
        assert(rollback_count>0);
        std::printf("VERIFIED requests layers=%d identical_tokens=%u packed_odd=%u\n",
                    cfg.num_layers,tested,rollback_count);
    }
}
