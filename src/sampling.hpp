#pragma once
#include "arm64_kernels.h"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace ds41 {
// A conservative subset of the already-scored BF16 logits. Retain the
// complete dense buffer for the ordinary scan, audit and fallback.
// Sort by token before the first CPU read so exponent sums and tie breaks
// are independent of the order of Metal workgroups.
struct ScoreIndex {
    uint32_t count;
    uint32_t ids[255];
    bool available() const {return count>0u && count<=255u;}
    int32_t prepare(const float* scores) {
        if(available())std::sort(ids,ids+count);
        // The reference GPU reduction compares the two halves in place,
        // resolving ties first by reversed lane bits and then by token.
        auto before=[](uint32_t a,uint32_t b){
            uint32_t x=__builtin_bitreverse32(a&255u);
            uint32_t y=__builtin_bitreverse32(b&255u);
            return x!=y?x<y:a<b;
        };
        uint32_t win=0;
        float high=-1.e30f;
        auto visit=[&](uint32_t j){
            float score=scores[j];
            if(score>high || (score==high && before(j,win))){
                high=score;
                win=j;
            }
        };
        if(available()){
            for(uint32_t i=0;i<count;++i)visit(ids[i]);
        }else{
            for(uint32_t j=0;j<129280;++j)visit(j);
        }
        return int32_t(win);
    }
};
static_assert(sizeof(ScoreIndex)==1024);

inline double next_uniform(uint64_t& state) {
    auto s=state;
    s^=s>>12; s^=s<<25; s^=s>>27;
    state=s;
    return double((s*2685821657736338717ULL)>>11)*(1.0/9007199254740992.0);
}

// Find the complete nucleus without exponentiating 129,280 entries for a
// sharp distribution. The discarded region still has a conservative upper
// bound on its entire mass. If either bound could change the cut, use the
// regular full-vocabulary path. Advance the RNG only after that proof.
inline int32_t sample_small_nucleus(const float* logits, int n, float temperature,
                                    float top_p, uint64_t& rng, const ScoreIndex* active=nullptr, int32_t best=-1) {
    if (!(temperature>1.e-4f && temperature<=.45f && top_p>0.f && top_p<1.f) || n<32 || n%16)
        return -1;
    constexpr int cap=768;
    alignas(64) float ex[cap];
    alignas(64) ds41_cand_t a[cap];
    bool indexed=active && active->available() && n==129280 && uint32_t(best)<129280u;
    const float hi=indexed?logits[best]:arm64_max_f32(logits,n);
    if(!std::isfinite(hi) || std::abs(hi)>1.e4f)return -1;
    // Omitted scores are at least 22 temperature units below the maximum.
    // Use the next lower float. exp(-22) is about 2.79e-10. Rounding the
    // normalized score or its exponential cannot exceed the bound below.
    const float floor=std::nextafter(float(double(hi)-22.*double(temperature)),-INFINITY);
    const float scale=1.f/temperature;
    int size=0;
    auto vfloor=vdupq_n_f32(floor);
    if(indexed) {
        for(uint32_t i=0;i<active->count;i++) {
            const uint32_t j=active->ids[i];
            if(logits[j]<floor)continue;
            if(!std::isfinite(logits[j]))return -1;
            ex[size]=(logits[j]-hi)*scale;
            a[size++].tok=j;
        }
    }else for(int i=0;i<n;i+=16){
        auto a0=vmaxq_f32(vld1q_f32(logits+i),vld1q_f32(logits+i+4));
        auto a1=vmaxq_f32(vld1q_f32(logits+i+8),vld1q_f32(logits+i+12));
        auto mx=vmaxq_f32(a0,a1);
        // An unordered comparison (NaN) must use the full path.
        if(vminvq_u32(vcltq_f32(mx,vfloor)))continue;
        if(size+16>cap)return -1;
        for(int j=i;j<i+16;j++)if(!(logits[j]<floor)){
            if(!std::isfinite(logits[j]))return -1;
            ex[size]=(logits[j]-hi)*scale;
            a[size].tok=j;
            size++;
        }
    }
    if(!size)return -1;
    vvexpf(ex,ex,&size);
    double total=0.;
    for(int j=0;j<size;j++){a[j].prob=ex[j];total+=ex[j];}
    double lo=top_p*total-1.e-10*total,upper=top_p*(total+double(n-size)*4.e-10)+1.e-10*total;
    if(upper<=1.){
        for(int j=0;j<size;j++)if(logits[a[j].tok]==hi){next_uniform(rng);return a[j].tok;}
    }
    std::sort(a,a+size,[&](const ds41_cand_t& x,const ds41_cand_t& y){
        if(x.prob!=y.prob)return x.prob>y.prob;
        return logits[x.tok]==logits[y.tok] ? x.tok<y.tok : logits[x.tok]>logits[y.tok];
    });
    double sum=0.;
    for(int j=0;j<size;j++){
        sum+=a[j].prob;
        if(sum<lo)continue;
        if(sum<upper || a[j].prob<=4.e-10f)return -1;
        double z=sum*next_uniform(rng);
        for(int t=0;t<=j;t++)if((z-=a[t].prob)<=0.)return a[t].tok;
        return a[j].tok;
    }
    return -1;
}

// The vocabulary is small enough to include all its mass in the nucleus
// normalization. Never discard high-ID tokens just because a buffer filled up.
inline int32_t sample_nucleus(const float* logits, int n, float temperature, float top_p, uint64_t& rng) {
    struct Scratch {
        std::vector<float> prob;
        std::vector<ds41_cand_t> sorted;
    };
    static thread_local Scratch s;
    s.prob.resize(n);
    s.sorted.resize(n);
    const float largest=arm64_max_f32(logits,n);
    const float shift=-largest, scale=1.f/temperature;
    auto prob=s.prob.data();
    for(int i=0;i<n;i++) prob[i]=(logits[i]+shift)*scale;
    vvexpf(prob,prob,&n);
    double total=0.;
    float64x2_t lo=vdupq_n_f64(0.), hi=lo;
    int t=0;
    for(;t+4<=n;t+=4) {
        auto v=vld1q_f32(prob+t);
        lo=vaddq_f64(lo,vcvt_f64_f32(vget_low_f32(v)));
        hi=vaddq_f64(hi,vcvt_f64_f32(vget_high_f32(v)));
    }
    total=vaddvq_f64(vaddq_f64(lo,hi));
    for(;t<n;++t)total+=prob[t];
    const double u=next_uniform(rng);
    if (!(total>0.f) || !std::isfinite(total)) return int(std::max_element(logits,logits+n)-logits);
    // A single token crossing the cutoff is common at low temperatures.
    const double cutoff=total*std::clamp(top_p,0.f,1.f);
    if (cutoff<=1.f) {
        for(int i=0;i<n;++i)if (logits[i]==largest)return i;
    }
    const auto cmp=[logits](const ds41_cand_t& a,const ds41_cand_t& b){
        if(a.prob!=b.prob) return a.prob>b.prob;
        return logits[a.tok]==logits[b.tok] ? a.tok<b.tok : logits[a.tok]>logits[b.tok];
    };
    // Widen the threshold only when it fails to cover the entire nucleus.
    auto cand=s.sorted.data();
    int used=0;double mass=0;
    for(float floor:{0.0001f,0.0000001f,0.f}) {
        used=0; mass=0;
        auto add=[&](int j){
            if(prob[j]>floor){cand[used].tok=j; cand[used].prob=prob[j]; mass+=prob[j]; ++used;}
        };
        int i=0;
        for(;i+16<=n;i+=16) {
            auto a=vmaxq_f32(vld1q_f32(prob+i),vld1q_f32(prob+i+4));
            auto b=vmaxq_f32(vld1q_f32(prob+i+8),vld1q_f32(prob+i+12));
            if(vmaxvq_f32(vmaxq_f32(a,b))>floor)for(int k=i;k<i+16;++k)add(k);
        }
        for(;i<n;++i)add(i);
        if(mass>=cutoff)break;
    }
    if(!used) return int(std::max_element(logits,logits+n)-logits);
    if (used>2048) {
        // Locate the cutoff and the sampled order statistic by mass,
        // avoiding a full vocabulary sort on high-entropy outputs.
        auto select=[&](double value, double& csum)->int32_t {
            int begin=0,end=used;
            csum=0.;
            while(end-begin>64) {
                const int middle=begin+(end-begin)/2;
                std::nth_element(cand+begin,cand+middle,cand+end,cmp);
                double prefix=csum;
                for(int i=begin;i<middle;++i)prefix+=cand[i].prob;
                if(value<=prefix)end=middle;
                else {begin=middle;csum=prefix;}
            }
            std::sort(cand+begin,cand+end,cmp);
            for(int i=begin;i<end;++i)if((csum+=cand[i].prob)>=value)return cand[i].tok;
            return cand[end-1].tok;
        };
        double included=0.,partial=0.;
        select(cutoff,included);
        return select(u*included,partial);
    }
    std::sort(cand,cand+used,cmp);
    int keep=0; double included=0.;
    while(keep<used && included<cutoff)included+=cand[keep++].prob;
    double x=u*included;
    for(int j=0;j<keep;++j)if ((x-=cand[j].prob)<=0.)return cand[j].tok;
    return cand[std::max(0,keep-1)].tok;
}
}
