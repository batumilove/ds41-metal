#pragma once
#include "engram_hash.hpp"
#include "metal_ctx.hpp"
#include "vision.hpp"
#include "safetensors.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <sys/stat.h>
#include "sampling.hpp"
#include "prefill_pair.hpp"

namespace ds41 {

struct FP8Weight {
    id<MTLBuffer> meta345=nil;
    id<MTLBuffer> data78=nil,meta78=nil;
    id<MTLBuffer> packed = nil;
    id<MTLBuffer> w = nil;
    id<MTLBuffer> s = nil;
    uint32_t N = 0, K = 0;
};

struct LayerWeights {
    id<MTLBuffer> view1=nil, view2=nil, view3=nil;
    uint32_t idx13[384]={}, idx2[384]={};
    int layer_id = 0;
    int compress_ratio = 0;
    bool is_kv_source = false;
    bool is_index_source = false;
    int engram_slot = -1;
    uint32_t n_routed_experts = 384;
    uint32_t topk_experts = 6;

    id<MTLBuffer> hc_attn_fn = nil, hc_attn_base = nil, hc_attn_scale = nil;
    id<MTLBuffer> hc_ffn_fn = nil,  hc_ffn_base = nil,  hc_ffn_scale = nil;
    id<MTLBuffer> attn_norm = nil, ffn_norm = nil;
    id<MTLBuffer> attn_sink = nil;
    FP8Weight wq_a, wq_b, wkv, wo_a, wo_b;
    id<MTLBuffer> q_norm = nil, kv_norm = nil;

    id<MTLBuffer> comp_wkv = nil, comp_wgate = nil, comp_norm = nil;
    FP8Weight idx_wq_b;
    id<MTLBuffer> idx_weights_proj = nil;
    id<MTLBuffer> idx_wk = nil, idx_k_norm = nil;

    FP8Weight eng_wkv;
    id<MTLBuffer> eng_q_weight = nil, eng_k_weight = nil;

    id<MTLBuffer> gate_w = nil, gate_bias = nil, gate_bias_vl = nil;
    FP8Weight shared_w1, shared_w2, shared_w3;
    id<MTLBuffer> exp_w1 = nil, exp_s1 = nil;
    bool gates_paired=false;
    id<MTLBuffer> exp_w3 = nil, exp_s3 = nil;
    id<MTLBuffer> exp_w2 = nil, exp_s2 = nil;
};

struct LayerKVCache {
    id<MTLBuffer> win_kv = nil;
    id<MTLBuffer> comp_kv = nil;
    id<MTLBuffer> comp_kv_st = nil;
    id<MTLBuffer> comp_sc_st = nil;
    id<MTLBuffer> idx_k = nil;
};

struct ImageSpanSig {
    uint32_t start_pos = 0;
    uint32_t n_tokens = 0;
    uint64_t hash = 0;
    bool operator==(const ImageSpanSig& o) const {
        return start_pos == o.start_pos && n_tokens == o.n_tokens && hash == o.hash;
    }
};

// Small next-token predictor owned by an existing KV snapshot. It sees
// only the verifier's top logits and a hash of the preceding suffix. It
// never stores a completion, sampled answer, RNG state or hidden activations.
struct TransitionHints {
    struct Forecast {
        int32_t id[4] = {-1,-1,-1,-1};
        float score[4] = {};
        uint16_t epoch=0, seen=0, agree=0;
        bool spare=false;
    };
    int32_t last_input=-1;
    uint16_t epoch=0;
    std::unordered_map<uint64_t, Forecast> table;
    static constexpr size_t limit=32768;
    static constexpr int orders[7]={2,3,4,5,7,13,24};
    void begin(int32_t last) {
        if(last!=last_input || epoch==65535) {
            table.clear();
            epoch=0;
            last_input=last;
        }
        // Reclaim space at request boundaries. Rank live entries
        // by how often and how recently this exact prompt used them.
        if(table.size()>limit*7/8){
            std::vector<std::pair<int32_t,uint64_t>> rank;
            rank.reserve(table.size());
            for(const auto& [key,v]:table) {
                const int age=int(epoch)-int(v.epoch);
                int value=std::min(16,int(v.agree))*3+std::min(8,int(v.seen))
                          -std::min(32,age)*2-(v.spare?12:0);
                rank.emplace_back(value,key);
            }
            const size_t n=rank.size()-limit*5/8;
            std::nth_element(rank.begin(),rank.begin()+n,rank.end());
            for(size_t i=0;i<n;i++)table.erase(rank[i].second);
        }
        ++epoch;
    }
    // Hash only generated context, with a separate start-of-generation bit.
    // Different prompts never share this table. A collision can spoil a
    // prediction, but the target always checks and samples the actual token.
    static uint64_t key(const std::vector<int32_t>& gen,const int32_t* ext,int n,int order) {
        const size_t len=gen.size()+size_t(n);
        const size_t from=len>size_t(order)?len-order:0;
        uint64_t h=from?0x70551a42b5431a50ull:0x8f64cd782ea750c9ull;
        for(size_t j=from;j<len;j++) {
            const int32_t t=j<gen.size()?gen[j]:ext[j-gen.size()];
            h=(h^uint32_t(t+1))*0x100000001b3ull;
        }
        return h;
    }
    void learn(const std::vector<int32_t>& gen,int32_t arg,const float* lg,float temp,bool spare=false,const ScoreIndex* active=nullptr) {
        if(gen.empty() || uint32_t(arg)>=129280u)return;
        Forecast x;
        x.id[0]=arg;
        x.epoch=epoch;
        x.spare=spare;
        // Store FP32 logit differences, not the previous draw. At inference
        // a private copy of the new request's own RNG selects a proposal.
        if(lg) {
            const float hi=lg[arg];
            if(!std::isfinite(hi))return;
            const float floor=hi-std::min(8.f, 8.f*std::max(temp,.3f));
            auto bound=vdupq_n_f32(floor);
            auto visit=[&](int j){
                    if(j==arg || !(lg[j]>=floor))return;
                    const float score=lg[j]-hi;
                    for(int z=1;z<4;z++)if(x.id[z]<0 || score>x.score[z]) {
                        for(int y=3;y>z;y--){x.id[y]=x.id[y-1];x.score[y]=x.score[y-1];}
                        x.score[z]=score;x.id[z]=j;break;
                    }
            };
            if(active && active->available()) {
                for(uint32_t k=0;k<active->count;k++)visit(int(active->ids[k]));
            }else for(int i=0;i<129280;i+=16){
                auto a=vmaxq_f32(vld1q_f32(lg+i),vld1q_f32(lg+i+4));
                auto b=vmaxq_f32(vld1q_f32(lg+i+8),vld1q_f32(lg+i+12));
                if(vminvq_u32(vcltq_f32(vmaxq_f32(a,b),bound)))continue;
                for(int j=i;j<i+16;j++)visit(j);
            }
        }
        for(int order:orders) {
            if(spare && order<4)continue;
            x.agree=0;
            uint64_t h=key(gen,nullptr,0,order);
            auto it=table.find(h);
            if(it!=table.end()){
                x.seen=uint16_t(std::min(65535,1+int(it->second.seen)));
                if(spare && !it->second.spare) {
                    if(gen.size()<=size_t(order))break;
                    continue;
                }
                x.agree=uint16_t(std::min(65535,int(it->second.agree)+int(x.id[0]==it->second.id[0])));
                it->second=x;
            } else if(table.size()<(spare?limit*3/4:limit)) {
                x.seen=1;table.emplace(h,x);
            }
            if(gen.size()<=size_t(order))break;
        }
    }
    static int32_t pick(const Forecast& f,float temp,float top_p,double u,float& trust) {
        trust=1.f;
        if(temp<=1.e-4f || f.id[1]<0)return f.id[0];
        double p[4]={1.,0.,0.,0.};
        int count=1;
        double total=1.;
        while(count<4 && f.id[count]>=0){
            p[count]=std::exp(double(f.score[count])/temp);
            total+=p[count++];
        }
        double included=p[0];int keep=1;
        while(keep<count && included<top_p*total)included+=p[keep++];
        double t=included*u;
        for(int i=0;i<keep;i++){
            if((t-=p[i])<=0. || i+1==keep){trust=float(p[i]/total);return f.id[i];}
        }
        return f.id[0];
    }
    const Forecast* find(const std::vector<int32_t>& gen,const int32_t* dst,int n,int min_order,int& match) const {
        size_t len=gen.size()+size_t(n);
        size_t last=0;
        for(int j=6;j>=0;--j){
            const int order=orders[j];
            const size_t used=std::min(len,size_t(order));
            if(used==last)continue;
            last=used;
            if(order<min_order && used!=len)break;
            auto it=table.find(key(gen,dst,n,order));
            if(it==table.end())continue;
            const Forecast& f=it->second;
            if(f.spare && (f.epoch==epoch || (used<5 && used!=len)))continue;
            if(f.epoch==epoch && used<7u)continue;
            match=used==len?32:int(used);
            return &f;
        }
        return nullptr;
    }
    // Combine a verified-context predictor with a fresh neural draft. Short
    // suffix matches require corroboration. The neural draft remains available
    // on a miss, and every output still requires a normal verifier evaluation.
    struct Vote {
        int32_t token=-1;
        int length=0;
        float p=0, reliability=0;
        bool exact=false;
    };
    Vote lookup(const std::vector<int32_t>& gen,const int32_t* dst,int n,
                float temp,float top_p,double u) const {
        Vote v;
        auto f=find(gen,dst,n,2,v.length);
        if(!f)return v;
        v.token=pick(*f,temp,top_p,u,v.p);
        v.exact=v.length==32;
        int m=v.length;
        float stable=(float(f->agree)+1.f)/(float(f->seen)+1.f);
        float a=m==32?.998f:m>=24?.985f:m>=13?.95f:m>=7?.87f:m>=5?.78f:m>=4?.71f:m>=3?.61f:.46f;
        if(!v.exact)a*=.83f+.17f*stable;
        if(f->epoch==epoch)a*=.84f;
        if(f->spare && !v.exact)a*=.90f;
        v.reliability=a*(.68f+.32f*v.p);
        return v;
    }
    // A one-sided vote for the next token can be quite unreliable. Ask
    // DSpark to check those short matches before spending verification rows.
    int run(const std::vector<int32_t>& gen,int32_t* dst,int cap,float temp,float top_p,
            uint64_t rng,int mode,float gate)const {
        if(gen.empty() || cap<2 || table.empty())return 0;
        float cum=1.f,expected=1.f,best=0.f;
        int pos=0,first=0;
        for(int i=0;i<cap;i++) {
            auto v=lookup(gen,dst,i,temp,top_p,temp<=1.e-4f?0.:ds41::next_uniform(rng));
            if(v.token<0)break;
            if(!i)first=v.length;
            if(!i && first<7)return 0;
            if(i && v.length<5)break;
            if(i && v.p<.45f && v.length<13)break;
            dst[i]=v.token;
            float r=v.reliability;
            if(v.exact)r=.975f+.025f*r;
            else if(i>=2 && v.length>=7)r=std::max(r,.945f);
            else if(i>=1 && v.length>=13)r=std::max(r,.97f);
            cum*=r;
            expected+=cum;
            const float rate=expected/(24.6f+4.04f*float(i+1));
            if(rate>best){best=rate;pos=i+1;}
        }
        if(pos<3 || (first<13 && pos<5) || best<gate)return 0;
        if(first<24 && (best<gate*1.07f || pos<5))return 0;
        return pos;
    }
    void vote(const std::vector<int32_t>& gen,const int32_t* dst,int count,int cap,
              float temp,float top_p,uint64_t rng,int mode,Vote* result)const {
        if(gen.empty() || table.empty())return;
        int32_t path[11]={};
        for(int j=0;j<cap;++j){
            const auto v=lookup(gen,path,j,temp,top_p,temp>1.e-4f?ds41::next_uniform(rng):0.);
            result[j]=v;
            if(j<count)path[j]=dst[j];
            else if(v.token>=0)path[j]=v.token;
            else break;
        }
    }
    static float adjust(const Vote& v,int32_t id,float ds,int& streak) {
        if(v.token!=id){
            streak=0;
            if(v.length>=7 && v.reliability>.77f)ds*=.88f;
            return ds;
        }
        ++streak;
        float p=v.reliability;
        float fraction=p*p*(streak>=2?.92f:.65f);
        return std::min(.997f,ds+fraction*(1.f-ds));
    }
    // A fresh neural draft gives a second source of evidence. Consider
    // switching to the local predictor at any point of the neural trunk.
    // Score each continuation in units of expected output per millisecond.
    // IDs from the current target evaluation remain the sole authority.
    struct PathChoice {
        int keep=0, count=0;
        int32_t tokens[11]={};
        float gain=0.f;
    };
    template<class Latency>
    PathChoice blend(const std::vector<int32_t>& gen,const int32_t* ids,const float* probs,
                     int width,int room,int mode,const float* cum,const float* sum,
                     const Vote* votes,float temp,float top_p,uint64_t rng,
                     float best_rate,float draft_ms,const Latency& latency)const {
        PathChoice result;
        if(gen.empty() || table.empty() || room<2 || epoch<2)return result;
        constexpr bool loose=false;
        constexpr bool change=true;
        int streak=0;
        int32_t path[11]={};
        for(int pivot=0;pivot<=width && pivot<room;++pivot) {
            if(pivot){
                path[pivot-1]=ids[pivot-1];
                streak=(votes[pivot-1].token==ids[pivot-1]) ? streak+1 : 0;
                if(temp>1.e-4f)ds41::next_uniform(rng);
            }
            if(cum[pivot]<.20f)break;
            const Vote& start=votes[pivot];
            if(start.token<0)continue;
            if(start.length<5 && (streak<2 || start.length<3))continue;
            if(streak<1 && start.length<7)continue;
            if(pivot<width && start.token!=ids[pivot]) {
                if(!change)continue;
                if(start.length<7 && (streak<3 || start.length<5))continue;
            }
            int matched=streak;
            float mass=cum[pivot],gain=sum[pivot];
            uint64_t sampler=rng;
            bool following=true;
            for(int i=pivot;i<room;++i) {
                double u=temp>1.e-4f?ds41::next_uniform(sampler):0.;
                auto v=following?votes[i]:lookup(gen,path,i,temp,top_p,u);
                if(v.token<0 || (v.length<4 && !v.exact))break;
                if(i>pivot && v.length<5 && matched<3)break;
                float chance=v.reliability;
                if(following && i<width) {
                    if(ids[i]==v.token){
                        ++matched;
                        chance=std::max(chance,cum[i+1]/std::max(cum[i],1.e-9f));
                    } else {
                        if(!change)break;
                        float neural=cum[i+1]/std::max(cum[i],1.e-9f);
                        if(neural>.78f && !v.exact)break;
                        if(v.length<7 && (neural>.48f || matched<2))break;
                        if(!v.exact)chance*=std::max(.35f,1.f-neural*.75f);
                        following=false;
                        matched=0;
                    }
                } else {
                    if(matched<1 && v.length<7 && !v.exact)break;
                    if(matched>=2 && v.length>=7)chance=std::max(chance,.94f);
                    else if(matched>=3 && v.length>=5)chance=std::max(chance,.855f);
                    if(v.length>=13)chance=std::max(chance,.946f);
                    following=false;
                }
                if(v.exact)chance=.985f+.015f*chance;
                if(loose)chance=1.f-(1.f-chance)*.70f;
                if(chance<.28f)break;
                path[i]=v.token;
                mass*=chance;
                gain+=mass;
                const float rate=gain/(draft_ms+float(latency(i+2)));
                if(rate>best_rate*(loose?1.006f:1.025f) && rate>result.gain) {
                    result.keep=pivot;result.count=i+1;result.gain=rate;
                    std::copy_n(path,i+1,result.tokens);
                }
                if(mass<.12f)break;
            }
        }
        return result;
    }


};

struct KVSnapshot {
    std::shared_ptr<TransitionHints> transitions;
    std::vector<int32_t> tokens;
    std::vector<ImageSpanSig> img_sigs;
    std::vector<uint16_t> win_kv;      // [num_layers * 256 * 512]
    std::vector<uint16_t> mtp_win_kv;  // [3 * 256 * 512]
    id<MTLBuffer> comp_kv[4] = {nil, nil, nil, nil};
    id<MTLBuffer> idx_k[4]   = {nil, nil, nil, nil};
    size_t comp_kv_bytes[4]  = {0, 0, 0, 0};
    size_t idx_k_bytes[4]    = {0, 0, 0, 0};
    float r2_kv_st[3][512];
    float r2_sc_st[3][512];
    bool has_mtp_kv = false;
    bool pinned = false;
    std::string disk_path;   // warm or cold tier file holding this snapshot ("" = memory only)
    bool disk_ok = true;     // false = memory only: a checkpoint that no request reads back
    uint64_t used = 0;       // seconds since the epoch of the last save or match
};

struct EngineConfig {
    std::string model_dir;
    std::string shader_path = "shaders/ds41.metal";
    std::string engram_bin  = "engram_tables.bin";
    int num_layers = 40;
    bool load_lm_head = true;
    bool load_mtp = true;
    bool load_vision = true;
    bool ced_prefill = true;
    uint32_t max_seq_len = 131072;
    // Prefix KV disk tiers. An empty warm directory disables both tiers.
    std::string kv_warm_dir;
    std::string kv_cold_dir;
    uint64_t kv_warm_bytes = 12ULL << 30;
    uint64_t kv_cold_bytes = 0;          // 0 = no cap
    uint32_t kv_cold_after_s = 4u * 60u * 60u;
    uint64_t kv_cold_direct_bytes = 64ULL << 20;   // entries at least this large are written to the cold tier at once
    bool yield_prefill = true;
    // Opt in to paired target verification for compatible resident chats.
    bool dual_decode = false;
    // M1 B=2 continuous decode lanes. 0/1 keep the serial/legacy paths.
    uint32_t batch_decode = 0;
    // M1 B=2 prefill pairing. 2 enables the resident lane prefill coordinator
    // and the row-packed per-row-lane forward for eligible text pairs; other
    // shapes keep the exact solo-forward fallback.
    uint32_t batch_prefill = 0;
    bool lane_mode() const { return batch_decode >= 2u || batch_prefill >= 2u; }
    uint32_t max_chunk = 8192;
    std::vector<int32_t> shortlist_ids;
};


// Per-call row-packed pair state prepared by forward_prefill_pair().
// lane index 0 = primary (current lane buffers: kv_caches, live_tokens,
// engram.seq_cache, b_main_hidden/b_mtp_main_x); 1 = spare lane buffers
// (spare.kv, spare.live, spare.seq, spare.hidden/spare.mtp_x).
struct PrefillPairRun {
    bool active = false;
    uint32_t lane_rows[2] = {0, 0};    // full chunk rows per lane
    uint32_t lane_start[2] = {0, 0};   // full chunk start position per lane
    uint32_t rows_tail[2] = {0, 0};    // active rows for layers >= 20 after CED
    uint32_t start_tail[2] = {0, 0};   // active start for layers >= 20 after CED
    uint32_t eff_ced = 0;              // 0 none, 1 encoder only, 2 tail128
    bool seed_mtp[2] = {false, false};
    const int32_t* lane_tokens[2] = {nullptr, nullptr};
    id<MTLBuffer> desc_full = nil, desc_tail = nil, desc_comp = nil;
};

struct DS41Engine {
    bool prime234(const LayerWeights&,id<MTLBuffer>,unsigned,id<MTLBuffer>,id<MTLBuffer>);
    id<MTLBuffer> q234=nil,mix234=nil;
    std::vector<int32_t> slots234=std::vector<int32_t>(129280u,-1);

    id<MTLBuffer> draftQ235=nil,draftMix235=nil;
    std::vector<int32_t> order235;

    id<MTLBuffer> hi113=nil,side113=nil,rho113=nil,tr113=nil;
    id<MTLBuffer> z113=nil,bound113=nil,work113=nil,ids113=nil;
    float radius113=0.f;
    id<MTLBuffer> scoreIndex=nil;
    bool scoresIndexed=false;
    uint32_t short113=0;
    const ScoreIndex* activeScores(uint32_t slot) const {
        return scoresIndexed && slot<short113 ? static_cast<const ScoreIndex*>(scoreIndex.contents)+slot : nullptr;
    }
    bool failed113=false;
    bool gpu_context_failed=false;
    bool restore113();
    id<MTLBuffer> map66=nil,input66=nil,raw66=nil,kv66=nil;
    uint32_t discarded66=0;
    int32_t wrong107=-1;
    id<MTLBuffer> sim107=nil,offset107=nil;
    bool parallel_top3=true, fast_attention=true;
    EngineConfig cfg;
    MetalCtx mtl;
    SafetensorsRepo repo;
    EngramHasher engram;
    VisionEncoder vision;

    id<MTLBuffer> embed_w = nil;
    id<MTLBuffer> norm_w  = nil;
    id<MTLBuffer> head_w  = nil;

    // DSpark MTP (3 stages: mtp.0..2)
    bool has_mtp = false;
    bool mtp_main_x_ready = false;
    FP8Weight mtp_main_proj;          // [5120, 15360]
    id<MTLBuffer> mtp_main_norm = nil; // BF16 [5120]
    id<MTLBuffer> mtp_out_norm = nil;  // BF16 [5120]
    id<MTLBuffer> mtp_markov_embed = nil; // BF16 [129280, 256]
    id<MTLBuffer> mtp_markov_head  = nil; // BF16 [129280, 256]
    id<MTLBuffer> mtp_conf_proj    = nil; // BF16 [1, 5376]
    id<MTLBuffer> head_w_short = nil;
    id<MTLBuffer> mtp_markov_head_short = nil;
    id<MTLBuffer> b_markov_table=nil, b_markov_tags=nil;
    bool use_markov_table=true;
    id<MTLBuffer> b_short_map = nil, b_active_map = nil;
    id<MTLBuffer> head_main[2]={nil,nil}, head_side[2]={nil,nil};
    bool use_head12=true;
    uint32_t active_count=0;
    bool draft_top3=false;
    uint32_t shortlist_size = 0;
    std::vector<uint8_t> in_shortlist;
    std::vector<LayerWeights> mtp_layers;
    std::vector<LayerKVCache> mtp_kv_caches;

    id<MTLBuffer> freqs_swa  = nil;
    id<MTLBuffer> freqs_comp = nil;

    std::vector<LayerWeights> layers;
    std::vector<LayerKVCache> kv_caches;

    // Optional second sequence. A long text prefill can also yield just
    // before layer 8, which supplies a new compressed KV and sparse index.
    struct SpareSequence {
        std::vector<LayerKVCache> kv, mtp;
        std::vector<int32_t> live, seq;
        id<MTLBuffer> hidden = nil, mtp_x = nil, active_map = nil;
        id<MTLBuffer> residual = nil, mixing = nil, norm = nil, inverse = nil, engram14 = nil;
        bool encoder_disabled = false;
        uint32_t active_count = 0, discarded = 0;
        int32_t wrong = -1;
        bool projected = false;
        uint32_t disk_tokens = 0;
        bool disabled = false;
    } spare;
    // M1 lane model: stable lane ids 0 and 1 map to the working sequence
    // (primary) and the parked sequence (spare). Every successful
    // exchange_prefill_sequence() toggles the selected lane and swaps the
    // complete sequence state, including KV, MTP KV, history, engram cache
    // and pending projection flags. lane_sampler persists per lane across
    // exchanges; sampler scratch buffers remain shared and per-step.
    uint32_t current_lane_id = 0;
    struct LaneSamplerState {
        uint64_t rng = 0x9E3779B97F4A7C15ULL;
        float temperature = 0.f;
        float top_p = 1.f;
        bool greedy = false;
    } lane_sampler[2];
    // Bit n is set while a forward/paired Metal command buffer for lane n may
    // reference that lane's swapped buffers. Snapshot writes and restores
    // refuse to run while any lane's GPU work is in flight.
    std::atomic<uint32_t> gpu_inflight_lanes{0};
    struct GpuLaneBusy {
        std::atomic<uint32_t>* mask;
        uint32_t bits;
        GpuLaneBusy(std::atomic<uint32_t>& m, uint32_t b) : mask(&m), bits(b) {
            mask->fetch_or(bits, std::memory_order_acq_rel);
        }
        ~GpuLaneBusy() { mask->fetch_and(~bits, std::memory_order_acq_rel); }
        GpuLaneBusy(const GpuLaneBusy&) = delete;
        GpuLaneBusy& operator=(const GpuLaneBusy&) = delete;
    };
    uint32_t lane_disk_last(uint32_t lane_id) const;
    void set_lane_disk_last(uint32_t lane_id, uint32_t value);
    bool reset_lane(uint32_t lane_id);
    bool reserve_encoder_checkpoint();
    bool exchange_prefill_sequence();
    bool select_lane(uint32_t lane_id);

    // Exact two-stream target verification primitive. Each lane keeps its own
    // KV, engram and MTP state. The caller must coordinate sampling and commit
    // state and must provide both sequence buffers. Returns the last argmax,
    // -1 for a preflight decline, or -2 when both sequences must be discarded.
    id<MTLBuffer> second_topk = nil, second_rows = nil;
    double probe_gpu_ms = 0;
    int32_t paired(const int32_t* token_ids, uint32_t M, uint32_t start_pos,
                   uint32_t split, uint32_t other_start, double* gpu_ms_out);

    // M1 prefill pairing. The two resident lanes' chunks are submitted
    // together; when row-packed kernels are unavailable this runs each lane's
    // exact solo forward on its own lane state (blocker names the cause).
    PrefillBlockers prefill_pair_blockers() const;
    PrefillPairOutcome forward_prefill_pair(const PrefillPairRequest& first,
                                            const PrefillPairRequest& second);

    // Reusable scratchpads (zero runtime allocations!)
    id<MTLBuffer> b_pair_desc[3] = {nil, nil, nil};
    id<MTLBuffer> b_tok_ids = nil;
    id<MTLBuffer> b_h = nil, b_h_tmp = nil;
    id<MTLBuffer> b_pre = nil, b_pre_next = nil;
    id<MTLBuffer> b_post = nil, b_comb = nil;
    id<MTLBuffer> b_inv_rms = nil, b_hc_mixes = nil;
    id<MTLBuffer> b_x = nil;
    id<MTLBuffer> b_qr = nil, b_qr_norm = nil;
    id<MTLBuffer> b_q = nil, b_attn_o = nil;
    id<MTLBuffer> b_kv = nil, b_kv_norm = nil, b_win_concat = nil;
    id<MTLBuffer> b_wo_a = nil, b_sub_out = nil;
    id<MTLBuffer> b_comp_kv_raw = nil, b_comp_gate_raw = nil;
    id<MTLBuffer> b_latent = nil;
    id<MTLBuffer> b_idx_q = nil, b_idx_w = nil;
    id<MTLBuffer> b_idx_scores = nil, b_idx_topk = nil, b_idx_hist = nil;
    id<MTLBuffer> b_tree_comp_kv = nil, b_tree_idx_k = nil, b_tree_tmp_idx = nil;
    id<MTLBuffer> b_eng_in[2] = {nil, nil};
    id<MTLBuffer> b_eng_kv = nil;
    id<MTLBuffer> b_gate_scores = nil;
    id<MTLBuffer> b_pair_tok = nil, b_pair_exp = nil, b_pair_w = nil;
    id<MTLBuffer> b_moe_mid = nil;
    id<MTLBuffer> b_moe_sorted_tok = nil, b_moe_sorted_w = nil, b_moe_pair_to_s = nil;
    id<MTLBuffer> b_moe_tiles = nil, b_moe_tiles32 = nil, b_moe_ind_w13 = nil, b_moe_ind_w2 = nil, b_moe_sorted_out = nil, b_moe_dedup = nil;
    id<MTLBuffer> b_sh_mid = nil, b_sh_out = nil;
    id<MTLBuffer> b_main_hidden = nil;   // [max_chunk, 15360] BF16 (from layers 37,38,39)
    id<MTLBuffer> b_mtp_main_x  = nil;   // [max_chunk, 5120] BF16
    id<MTLBuffer> b_logits = nil;        // [12, 129280] F32 (Shared for t>0)
    id<MTLBuffer> b_logits_mtp = nil;    // [11, 129280] F32 (Private for MTP!)
    id<MTLBuffer> b_markov_bias = nil;   // [129280] F32
    id<MTLBuffer> b_argmax = nil;        // [8] int32
    id<MTLBuffer> b_tg_vals = nil, b_tg_idxs = nil, b_conf = nil;
    id<MTLBuffer> b_img_mask = nil;
    id<MTLBuffer> b_dummy = nil;
    id<MTLSharedEvent> eng_event[2] = {nil, nil};
    uint64_t eng_event_val[2] = {0, 0};
    id<MTLBuffer> b_eng_next[2] = {nil, nil};
    id<MTLSharedEvent> eng_next_ev[2] = {nil, nil};
    uint64_t eng_next_val[2] = {0, 0};
    dispatch_group_t eng_prefetch_grp = nullptr;
    uint32_t eng_prefetch_start = UINT32_MAX, eng_prefetch_M = 0;

    // Snapshot for compressor r=2 rollback on rejected MTP drafts (3 layers x 4KB = 12KB)
    id<MTLBuffer> b_r2_snap_kv[3] = {nil, nil, nil};
    id<MTLBuffer> b_r2_snap_gt[3] = {nil, nil, nil};
    float snap_comp_kv[3][512];
    float snap_comp_sc[3][512];

    // Prefix KV Cache Snapshots (5.6 MB/snapshot, zero-copy reuse of append-only comp_kv/idx_k!)
    std::vector<int32_t> live_tokens;
    std::vector<KVSnapshot> kv_snapshots;
    void save_kv_snapshot(const std::vector<int32_t>& seq, uint32_t len, bool mtp_seeded, bool pinned = false,
                          const std::vector<ImageSpanSig>* img_sigs = nullptr, bool disk_ok = true,
                          uint32_t lane_id = 0);
    uint32_t restore_best_prefix(const std::vector<int32_t>& prompt_ids, bool& out_mtp_seeded, bool need_mtp,
                                 const std::vector<ImageSpanSig>* img_sigs = nullptr, uint32_t lane_id = 0);
    uint32_t find_longest_common_prefix(const std::vector<int32_t>& prompt_ids, uint32_t max_len,
                                        const std::vector<ImageSpanSig>* img_sigs = nullptr) const;

    bool init(const EngineConfig& config);
    void reset_kv();

    // Prefix KV disk tiers: warm on a local SSD, cold on a second directory.
    id<MTLCommandQueue> kv_disk_queue = nil;   // staging blits run beside inference, not behind it on the shared queue
    struct KvDiskEntry {
        std::vector<int32_t> tokens;
        bool has_mtp_kv = false;
        bool cold = false;
        std::string path;
        dev_t device = 0;
        ino_t inode = 0;
        uint64_t bytes = 0;
        uint64_t used = 0;   // seconds since the epoch of the last store, load or lookup
        uint8_t moving = 0;  // 0 idle, 1 to warm, 2 to cold, 3 being deleted (set while a plan is carried out)
        bool pinned = false;
    };
    std::vector<KvDiskEntry> kv_disk_index;
    // Protected by kv_disk_mu. Coalesce spills before GPU staging or SSD I/O.
    std::unordered_map<std::string, std::vector<int32_t>> kv_disk_pending;
    std::condition_variable kv_disk_pending_cv;
    std::string kv_fingerprint;
    bool kv_disk_on = false;
    uint32_t kv_disk_last = 0;   // tokens restored from disk by the most recent prefix lookup
    uint32_t kv_window_tokens = 0;
    std::mutex kv_disk_mu;
    std::mutex kv_disk_write_mu;
    std::atomic<int> kv_disk_inflight{0};
    struct KvReadFailure {
        enum Code { None, Missing, Invalid, Foreign, Replaced } code = None;
        struct stat file {};
    };
    void kv_disk_init();
    void kv_disk_scan_dir(const std::string& dir, bool cold);
    id<MTLBuffer> kv_disk_serialize(const KVSnapshot& snap) const;
    bool kv_disk_store(KVSnapshot& snap, bool wait, uint32_t lane_id = 0);
    bool kv_disk_load(const KvDiskEntry& match, KVSnapshot& snap, KvReadFailure& failure, uint32_t lane_id = 0);
    bool kv_disk_find(const std::vector<int32_t>& prompt_ids, uint32_t min_len,
                      uint32_t max_len, bool need_mtp, KvDiskEntry& match);
    void kv_disk_enforce();
    void kv_disk_spill(KVSnapshot& snap);
    void kv_disk_flush_all(double budget_s);
    void kv_disk_wait_idle(double budget_s);
    void kv_disk_drain(double budget_s);
    void kv_disk_promote_async(const std::string& path);
    void kv_disk_drop(const KvDiskEntry& match, const KvReadFailure& failure);

    // Forward M tokens starting at start_pos.
    // If return_all_logits is true (M<=12), computes logits+argmax for all M tokens in b_logits/b_argmax.
    // Returns argmax token for last position (M-1).
    // ced_mode: -1=auto (start_pos==0 && M>128), 0=none, 1=multi-chunk encoder only (skip L20..39), 2=final chunk tail128
    void wait_engram_prefetch();
    void engram_fetch_signal(uint32_t layer_slot, uint32_t start_pos, uint32_t M,
                             uint16_t* dst, id<MTLSharedEvent> ev, uint64_t ev_val,
                             bool is_tree, uint32_t trunk_len, int32_t lt0, int32_t lt1,
                             uint32_t n_alt, uint32_t leaf_depth,
                             std::chrono::steady_clock::time_point dispatched);
    bool check_cb_done(id<MTLCommandBuffer> cb, const char* what);
    void prepare_prompt_engram(const int32_t* token_ids, uint32_t count, uint32_t start_pos = 0);

    int32_t forward(const int32_t* token_ids, uint32_t M, uint32_t start_pos,
                    bool return_all_logits = false, bool seed_mtp_kv = false,
                    double* gpu_ms_out = nullptr, bool greedy_only = false, int ced_mode = -1,
                    const std::vector<EncodedImageSpan>* image_spans = nullptr,
                    uint32_t prefetch_start = 0, uint32_t prefetch_M = 0,
                    uint32_t trunk_len = 0, uint32_t leaf_depth = 1,
                    const std::function<bool()>& encoder_checkpoint = {},
                    const PrefillPairRun* pair = nullptr);
    void engram_fetch_pair_signal(uint32_t layer_slot, const PrefillPairRun& pair,
                                  uint16_t* dst, id<MTLSharedEvent> ev, uint64_t ev_val,
                                  std::chrono::steady_clock::time_point dispatched);

    // Run 3-layer DSpark MTP draft from last accepted token + main_hidden slot -> outputs B_draft token IDs (+ optional top-2 alt0/alt1 for V15 tree speculation).
    void flush_mtp(uint32_t count, uint32_t start);
    void rollback_r2_tail(uint32_t accepted_idx, bool new_pos_is_odd);
    void commit_tree_alt(uint32_t alt_idx, int32_t alt_tok, uint32_t alt_pos, uint32_t trunk_len, uint32_t leaf_depth);
    void draft_mtp(int32_t last_tok, uint32_t start_pos, uint32_t n_new_mh, uint32_t mh_base_pos,
                   int32_t* out_drafts, float* out_conf = nullptr, double* gpu_ms_out = nullptr,
                   uint32_t B_draft = 5, bool use_shortlist = false,
                   int32_t* out_alt = nullptr, float* out_alt_prob = nullptr,
                   float coupled_temp = 0.f, float top_p = 1.f, uint64_t rng = 0u);

    // Sample token from b_logits[slot] (greedy if temperature <= 0, else top-p)
    int32_t sample_logits(uint32_t slot, float temperature, float top_p, uint64_t& rng_state);
};

} // namespace ds41
