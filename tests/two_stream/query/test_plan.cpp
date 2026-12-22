#include "query_plan.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdint>
using namespace packed_query;
int main() {
    constexpr unsigned limit=262144;
    unsigned passed=0, denied=0;
    for (unsigned a=1;a<12;a++) for (unsigned b=1;a+b<=12;b++)
    for (unsigned u=0;u<=2 && u<a;u++) for (unsigned v=0;v<=2 && v<b;v++)
    for (unsigned d=1;d<=(u?a-u-1:1);d++) for (unsigned e=1;e<=(v?b-v-1:1);e++)
    for (unsigned p:{0u,1u,507u,65536u,limit-a,limit-a-1})
    for (unsigned q:{65537u,65536u,17u,0u,limit-b,limit-b-1}) {
        const unsigned n[2]={a-u,b-v}, depth[2]={d,e};
        Plan plan;
        assert(make(plan,limit,a+b,a,p,q,n,depth));
        assert(plan.used==2+u+v);
        unsigned row_no=0;
        for (unsigned k=0;k<plan.used;k++) {
            auto part=plan.part[k];
            assert(part.dst==row_no*row && part.src%row==0 && part.bytes && part.bytes%row==0);
            assert(part.dst+part.bytes<=capacity && part.src+part.bytes<=row*limit);
            for (unsigned j=0;j<part.bytes/row;j++,row_no++) {
                unsigned lane=row_no>=a, i=row_no-(lane?a:0);
                unsigned want=(lane?q:p)+(i<n[lane]?i:depth[lane]);
                assert(want==part.src/row+j);
                for (size_t stride:{1280u*2u,32768u*2u})
                    assert((lane?a:0)*stride+i*stride==row_no*stride && (row_no+1)*stride<=12*stride);
            }
        }
        assert(row_no==a+b);
        assert(!make(plan,limit,a+b,a,limit-a+1,q,n,depth));
        assert(!make(plan,limit,a+b,a,p,limit-b+1,n,depth));
        assert(!make(plan,limit,a+b,a,p,UINT32_MAX,n,depth));
        assert(!make(plan,limit,a+b,a,UINT32_MAX,q,n,depth));
        passed++;denied+=4;
    }
    for(unsigned w=0;w<=14;w++) for(unsigned split=0;split<=14;split++)
    for(unsigned n=0;n<=14;n++) for(unsigned depth=0;depth<=14;depth++) {
        Plan plan;
        unsigned t[2]={n,w>=split?w-split:0}, d[2]={depth,1};
        bool valid=split>0 && split<w && w<=12 && n>0 &&
            ((split==n && depth==1) || ((split==n+1 || split==n+2) && depth>=1 && depth<n));
        assert(make(plan,limit,w,split,0,1,t,d)==valid);
        denied+=!valid;
    }
    Plan plan;
    unsigned arg[2]={1,1};
    assert(!make(plan,limit,2,1,0,0,nullptr,arg));
    assert(!make(plan,limit,2,1,0,0,arg,nullptr));
    std::printf("rotation plans %u invalid cases %u\n",passed,denied+2);
}
