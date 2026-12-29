// Exercise the serving loop, sampler, sequence exchange and r2 rollback with
// scripted target logits. No model initialization, listener or disk cache.
#define main ds41_unused_server_main
#include "../../src/server.mm"
#undef main
#include <cassert>

using namespace std::chrono_literals;
using Gate = ds41::RequestGate;
using Tokens = std::vector<int32_t>;
constexpr unsigned prompt_len[] = {65536, 200000};
constexpr int32_t eos = 257, end_thought = 258;
static const std::string tool[] = {"lookup_alpha","lookup_beta"};
static const std::string value[] = {"Alpha","Beta"};

static std::string request_body(int lane, bool stream=true) {
    return std::string(R"({"stream":)")+(stream ? "true" : "false")+
        R"(,"seed":902,"max_tokens":512,"messages":[{"role":"user","content":"Look up )"
        + value[lane] + R"("}],"tools":[{"type":"function","function":{"name":")" + tool[lane] +
        R"(","parameters":{"type":"object","properties":{"key":{"type":"string"}}}}}]})";
}

static ChatReq request(int lane, float temp) {
    auto req = parse_chat_req(request_body(lane));
    assert(req.tool_names.size()==1 && req.tool_names[0]==tool[lane]);
    req.seed = 991+lane;
    req.temperature = temp;
    return req;
}

static void check_eligibility() {
    auto a = request(0,1.f), b = request(1,1.f);
    assert(dual_request_eligible(a,true) && dual_request_eligible(b,true));
    assert(dual_profile_key(a)==dual_profile_key(b) && !dual_request_eligible(a,false));
    b.temperature = .3f;
    assert(dual_profile_key(a)!=dual_profile_key(b));
    b = a;
    b.profile.max_draft--;
    assert(dual_profile_key(a)!=dual_profile_key(b));
    b.profile.mtp = 0;
    assert(!dual_request_eligible(b,true));
    a.max_tokens = 7;
    assert(!dual_request_eligible(a,true));
    auto image = parse_chat_req(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]})");
    assert(!image.image_urls.empty() && !dual_request_eligible(image,true));
}

struct Scripted : ds41::DS41Engine {
    Tokens script[2];
    unsigned odd[2]{}, batches=0;
    bool sample, fail_batch=false;
    int half_close_fd=-1;
    explicit Scripted(bool sampled) : sample(sampled) {
        cfg.dual_decode = has_mtp = true;
        cfg.max_chunk = cfg.max_seq_len = 262144;
        cfg.num_layers = 3;
        mtl.device = MTLCreateSystemDefaultDevice();
        mtl.queue = [mtl.device newCommandQueue];
        assert(mtl.device && mtl.queue && !kv_disk_on);
        auto buf = [&](size_t bytes) {
            auto b = [mtl.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            assert(b);
            return b;
        };
        b_argmax = buf(256);
        b_conf = buf(256);
        b_logits = buf(12*129280*4);
        b_active_map = buf(129280*4);
        b_main_hidden = buf(48);
        b_mtp_main_x = buf(48);
        layers.resize(3);
        for (auto* caches : {&kv_caches,&mtp_kv_caches}) {
            caches->resize(3);
            for (auto& c : *caches) c.win_kv=buf(256*1024);
        }
        kv_caches[2].comp_kv_st=buf(2048);
        kv_caches[2].comp_sc_st=buf(2048);
        b_r2_snap_kv[0]=buf(12*2048);
        b_r2_snap_gt[0]=buf(12*2048);
        for (int lane : {0,1}) {
            // Different lengths force one stream to keep decoding alone.
            script[lane].assign(lane ? 109 : 73, 'a'+lane);
            script[lane].push_back(end_thought);
            std::string call = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\""+tool[lane]+
                "\">\n<｜DSML｜ parameter name=\"key\" string=\"true\">"+value[lane]+
                "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
            for (unsigned char c : call) script[lane].push_back(c);
        }
    }
    static int lane_id(const Tokens& ids) {
        assert(!ids.empty() && (ids[0]=='A'||ids[0]=='B'));
        return ids[0]-'A';
    }
    int32_t at(int lane, unsigned i) const {
        return i<script[lane].size() ? script[lane][i] : eos;
    }
    int32_t score(unsigned row, int lane, unsigned i) {
        const int32_t id = at(lane,i);
        static_cast<int32_t*>(b_argmax.contents)[row]=id;
        if (sample) {
            auto p = static_cast<float*>(b_logits.contents)+size_t(row)*129280;
            std::fill_n(p,129280,-100.f);
            p[id]=1.f;
            // Exercise the real per-request RNG on the reasoning prefix.
            if (id=='a'+lane && i<70) p['X'+lane]=.98f;
        }
        return id;
    }
    void target(Tokens& ids, const int32_t* input, unsigned pos, unsigned n,
                unsigned base, id<MTLBuffer> hidden) {
        const int lane = lane_id(ids);
        assert(pos>=prompt_len[lane] && ids.size()>=pos && base+n<=12);
        ids.resize(pos);
        ids.insert(ids.end(),input,input+n);
        for (unsigned j=0; j<n; ++j) {
            score(base+j,lane,pos-prompt_len[lane]+j+1);
            // Mark each packed row with the corresponding absolute position.
            static_cast<float*>(b_r2_snap_kv[0].contents)[(base+j)*512]=float(pos+j+1);
            static_cast<uint32_t*>(hidden.contents)[j]=pos+j+1;
        }
    }
    int32_t forward(const int32_t* input, unsigned n, unsigned pos, bool all, bool seed,
                    double* ms, bool, int=-1, const std::vector<ds41::EncodedImageSpan>* = nullptr,
                    unsigned=0, unsigned=0, unsigned trunk=0, unsigned=1,
                    const std::function<bool()>& = {}) {
        if (!ms) {
            assert(!all && pos==live_tokens.size());
            live_tokens.insert(live_tokens.end(),input,input+n);
            const int lane = lane_id(live_tokens);
            if (live_tokens.size()<prompt_len[lane]) return 0;
            assert(seed && live_tokens.size()==prompt_len[lane]);
            return score(0,lane,0);
        }
        assert(!trunk);
        target(live_tokens,input,pos,n,0,b_mtp_main_x);
        mtp_main_x_ready=!seed;
        *ms=0;
        return static_cast<int32_t*>(b_argmax.contents)[n-1];
    }
    int32_t paired(const int32_t* input, unsigned n, unsigned pos, unsigned split,
                   unsigned other, double* ms) {
        assert(!radius113 && lane_id(live_tokens)!=lane_id(spare.live));
        target(live_tokens,input,pos,split,0,b_mtp_main_x);
        target(spare.live,input+split,other,n-split,split,spare.mtp_x);
        mtp_main_x_ready=spare.projected=true;
        ++batches;
        // Simulate a peer EOF while both sequences are in a shared pass.
        // Keep its read side open to observe how the handler terminates.
        if (half_close_fd>=0 && batches==3) assert(!::shutdown(half_close_fd, SHUT_WR));
        if (fail_batch && batches==3) return -2; // Both histories have changed.
        *ms=0;
        return static_cast<int32_t*>(b_argmax.contents)[n-1];
    }
    void rollback_r2_tail(unsigned row, bool partial) {
        DS41Engine::rollback_r2_tail(row,partial);
        if (partial) {
            const int lane=lane_id(live_tokens);
            const auto committed=unsigned(*static_cast<float*>(kv_caches[2].comp_kv_st.contents));
            assert(committed>prompt_len[lane] && committed<=live_tokens.size() && (committed&1));
            ++odd[lane];
        }
    }
    void flush_mtp(unsigned n, unsigned start) {
        assert(n && mtp_main_x_ready);
        assert(static_cast<uint32_t*>(b_mtp_main_x.contents)[n-1]==start+n);
        mtp_main_x_ready=false;
    }
    void draft_mtp(int32_t, unsigned start, unsigned n, unsigned base, int32_t* out,
                   float* conf, double* ms, unsigned width, bool, int32_t*, float*,
                   float, float, uint64_t) {
        if (n) flush_mtp(n,base);
        const int lane=lane_id(live_tokens);
        const unsigned i=start+1-prompt_len[lane];
        auto ranks=static_cast<int32_t*>(b_argmax.contents);
        auto probs=static_cast<float*>(b_conf.contents);
        for (unsigned j=0;j<width;++j) {
            out[j]=at(lane,i+j+1);
            if (j==i%5) out[j]='!'; // Force rejections in both lanes.
            conf[j]=.97f;
            ranks[16+3*j]=out[j];
            probs[16+3*j]=.97f;
            probs[17+3*j]=.02f;
            probs[18+3*j]=.01f;
        }
        *ms=0;
    }
};

struct Trace {
    GenStats st;
    std::string reasoning, content;
    void compare(const Trace& serial, int lane) const {
        assert(st.finish_reason=="tool_calls" && st.error_code.empty() && !st.cancelled);
        assert(st.completion_tokens==serial.st.completion_tokens && (st.mtp_cycles || st.copy_cycles));
        assert(st.reasoning==serial.st.reasoning && st.content==serial.st.content);
        assert(reasoning==st.reasoning && content==st.content && !reasoning.empty());
        assert(st.tool_calls.size()==1 && serial.st.tool_calls.size()==1);
        const auto& call=st.tool_calls.front();
        assert(call.name==tool[lane] && call.name==serial.st.tool_calls.front().name);
        assert(call.arguments_json=="{\"key\":\""+value[lane]+"\"}" &&
               call.arguments_json==serial.st.tool_calls.front().arguments_json);
    }
};

enum CacheMode { Cold, FollowUp, Replay };

static void exercise(const ds41::BPETokenizer& tok, float temp, int cancel, bool fail=false,
                     CacheMode cache=Cold) {
    Scripted e(temp>0);
    Gate gate(12s,120s,60s);
    DualPairCoordinator coord;
    ChatReq req[2]={request(0,temp),request(1,temp)};
    auto sample = [&](int lane, Trace& result, ds41::GateGuard& g, bool paired) {
        @autoreleasepool {
            auto& r=req[lane];
            assert(g.acquired);
            Tokens ids(prompt_len[lane],'A'+lane);
            // A changed last token reuses the KV prefix with fresh transition
            // hints. An exact replay can be entirely copy-only.
            if (paired && cache==FollowUp) ids.back()='C'+lane;
            result.st=run_generate(e,tok,ids,r.max_tokens,r.temperature,r.top_p,true,cache!=Cold,
                r.thinking,r.stop_seqs,[&](const std::string& text, bool reasoning) {
                    (reasoning ? result.reasoning : result.content)+=text;
                },nullptr,[&] { return paired && lane==cancel && coord.paired_count()>=3; },
                &r,&g,&coord);
            g.result=result.st.cancelled ? Gate::Result::Cancelled :
                (result.st.error_code.empty() ? Gate::Result::Done : Gate::Result::Error);
        }
    };
    Trace serial[2], concurrent[2];
    for (int lane : {0,1}) {
        ds41::GateGuard g(gate,true,true,false,{});
        sample(lane,serial[lane],g,false);
    }
    assert(e.batches==0);
    e.odd[0]=e.odd[1]=0;
    e.fail_batch=fail;
    std::thread guest;
    {
        ds41::GateGuard a(gate,true,true,false,{},true,dual_profile_key(req[0]));
        guest=std::thread([&] {
            ds41::GateGuard b(gate,true,true,false,{},true,dual_profile_key(req[1]));
            sample(1,concurrent[1],b,true);
        });
        auto deadline=Gate::Clock::now()+5s;
        while (!gate.status().queued) {
            assert(Gate::Clock::now()<deadline);
            std::this_thread::yield();
        }
        sample(0,concurrent[0],a,true);
    }
    guest.join();
    auto st=gate.status();
    assert(!st.active && !st.paused && !st.queued && !coord.waiting());
    assert(st.cancelled==unsigned(cancel>=0) && st.errors==(fail?2u:0u));
    assert(st.finished+st.cancelled+st.errors==4);
    assert(e.batches==coord.paired_count()+unsigned(fail));
    if (cache==Replay) assert(!e.batches);
    else assert(e.batches>=3);
    for (int lane : {0,1}) {
        auto& result=concurrent[lane];
        assert(!serial[lane].st.cached_tokens);
        assert(unsigned(result.st.cached_tokens)==(cache!=Cold ? prompt_len[lane]-1 : 0));
        if (fail) {
            assert(e.batches==3 && coord.paired_count()==2);
            assert(result.st.error_code=="paired_verification_failed" &&
                   result.st.finish_reason=="error" && result.st.tool_calls.empty());
            assert(chat_model_error_sse(result.st).find("server_error")!=std::string::npos);
            // A fresh request must not inherit a discarded proposal or KV.
            Trace next;
            ds41::GateGuard g(gate,true,true,false,{});
            sample(lane,next,g,false);
            next.compare(serial[lane],lane);
        } else if (lane==cancel) {
            assert(result.st.cancelled && result.st.tool_calls.empty());
        } else {
            result.compare(serial[lane],lane);
            if (cache==Replay) assert(!result.st.mtp_cycles && result.st.copy_cycles);
            else assert(result.st.decode_pause_s>0 && e.odd[lane]);
        }
    }
    std::printf("generation parity temp=%.2f cancelled=%d injected_failure=%d cache=%d batches=%u odd-rollbacks=%u,%u\n",
                temp,cancel,int(fail),int(cache),e.batches,e.odd[0],e.odd[1]);
}

// Pin the reserved positions in run_generate's pos + 14 sequence guard.
constexpr unsigned sequence_margin = 14;
#include "http_handler.inc"

// All three cases finish with the same remaining sequence space. Actual
// EOS and configured stops still allow recovery of a reasoning call.
static void test_reasoning_boundary(ds41::BPETokenizer tok) {
    tok.id_to_str['Z']=R"(<|DSML| calls><|DSML| invoke name="lookup_alpha"></|DSML| invoke></|DSML| calls>)";
    enum Exit { Guard, Eos, Stop };
    for (auto exit : {Guard,Eos,Stop}) {
        Scripted eng(false);
        eng.script[0]=exit==Stop ? Tokens{'Z',end_thought,'!'} : Tokens{'Z'};
        eng.cfg.max_seq_len=prompt_len[0]+sequence_margin+(exit==Guard ? 0 : exit==Eos ? 1 : 2);
        const auto next_id=g_call_counter.load();
        auto st=run_generate(eng,tok,Tokens(prompt_len[0],'A'),3,0.f,1.f,true,false,true,{"!"},nullptr);
        assert(st.completion_tokens==(exit==Stop ? 3 : 1) && !st.cancelled && st.content.empty());
        assert(g_call_counter.load()==next_id+unsigned(exit!=Guard));
        if (exit!=Guard) {
            assert(st.finish_reason=="tool_calls" && st.tool_calls.size()==1 &&
                   st.tool_calls[0].name=="lookup_alpha" && st.error_code.empty());
        } else {
            assert(st.tool_calls.empty() && st.error_code=="inference_tool_protocol_error");
        }
    }
}

int main() {
    @autoreleasepool {
        alarm(60);
        check_eligibility();
        ds41::BPETokenizer tok;
        tok.vocab_size=256;
        tok.eos_id=eos;
        tok.think_end_id=end_thought;
        for (int i=0;i<256;i++) {
            tok.byte_to_id[i]=i;
            tok.id_to_str.emplace_back(1,char(i));
        }
        exercise(tok,0.f,-1);
        exercise(tok,.3f,-1);
        exercise(tok,1.f,-1);
        exercise(tok,1.f,0);
        exercise(tok,1.f,1);
        exercise(tok,1.f,-1,true);
        exercise(tok,1.f,-1,false,FollowUp);
        exercise(tok,1.f,-1,false,Replay);
        test_stream_buffer();
        test_reasoning_boundary(tok);
        for (auto cutoff : {Cutoff::Output, Cutoff::EarlyOutput, Cutoff::Sequence})
            for (bool responses : {false,true})
                for (bool stream : {false,true}) test_truncated_tool(tok,responses,stream,cutoff);
        const auto ready=test_http(tok,true,true);
        test_http(tok,true,false);
        test_http(tok,false,false);
        test_http(tok,true,true,0);
        test_http(tok,true,true,1);
        test_http(tok,true,false,1); // Non-streaming clients can half-close.
        test_http(tok,true,false,-1,true);
        for (int slow : {0,1}) {
            const auto delayed=test_http(tok,true,true,-1,false,slow);
            assert(ready==delayed);
        }
        test_http(tok,true,true,-1,false,0,true);
    }
}
