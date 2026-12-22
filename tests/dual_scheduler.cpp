#include "dual_scheduler.hpp"
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>
#ifdef NDEBUG
#error "Dual scheduler tests require assertions"
#endif

using Gate = ds41::RequestGate;
using Guard = ds41::GateGuard;
using namespace std::chrono_literals;

struct FakeEngine {
    struct { bool dual_decode = true; } cfg;
    int lane = 0;
    int exchanges = 0;
    unsigned paired_calls = 0;
    int rc = 0;
    bool exchange_prefill_sequence() { lane ^= 1; ++exchanges; return true; }
    int32_t paired(const int32_t* ids, uint32_t n, uint32_t pos, uint32_t split,
                   uint32_t other_pos, double* ms) {
        ++paired_calls;
        assert(n == 5 && split == (lane ? 2u : 3u));
        assert(int(pos)-int(other_pos) == (lane ? 10 : -10));
        for (unsigned i=0;i<n;++i) {
            const int expected = i<split ? lane : 1-lane;
            assert(ids[i]==(expected+1)*100+int(i<split ? i : i-split));
        }
        *ms = 1.25;
        return rc;
    }
};

template<class Check>
static void until(Check check) {
    auto end = Gate::Clock::now()+5s;
    while (!check()) {
        assert(Gate::Clock::now()<end);
        std::this_thread::yield();
    }
}

enum class Scenario { Normal, Copy, Wide, Cancel, Preflight, Fatal, Terminal };

// Enter the second context via either prefill slicing or immediate decode
// admission. Both orders must restore the same active lane and packed rows.
static void run(bool prefill, Scenario scenario) {
    Gate gate(12s, 120s, 1h);
    DualPairCoordinator coord;
    FakeEngine engine;
    unsigned rounds[2]{};
    const int leader = prefill ? 0 : 1;
    auto request = [&](int lane) {
        if (lane) until([&]{return gate.status().active;});
        Guard g(gate,true,true,false,{},true,23);
        assert(g.acquired);
        auto& t = g.ticket;
        auto exchange = [&] { return engine.exchange_prefill_sequence(); };
        int32_t ids[11]{};
        for(int i=0;i<11;++i) ids[i]=(lane+1)*100+i;
        if (!lane) {
            until([&]{return gate.status().queued;});
            if (prefill) t.slice -= 2h;
            else t.decoding = true;
            assert(gate.yield_if_due(t,exchange));
            t.decoding = true;
        } else {
            assert(engine.lane==lane && t.paired);
            t.decoding = true;
            if (prefill) {
                // A paused prefill has no ready decode rows.
                assert(!coord.begin(engine,g,ids,2,20).valid() && !coord.waiting());
                t.slice -= 2h;
                assert(gate.yield_if_due(t,exchange));
            }
        }
        assert(engine.lane==lane);
        const bool proposer=lane==leader;
        for(unsigned i=0;i<5;++i) {
            assert(engine.lane==lane);
            unsigned width=lane?2:3;
            if (!proposer && i==2) {
                assert(coord.waiting());
                if (scenario==Scenario::Cancel) return;
                if (scenario==Scenario::Copy) {
                    coord.finish_turn(engine,g);
                    continue;
                }
                if (scenario==Scenario::Wide) width=11;
                if (scenario==Scenario::Fatal) engine.rc=-2;
                if (scenario==Scenario::Preflight) engine.rc=-1;
            }
            auto step=coord.begin(engine,g,ids,width,10+10*lane+i);
            assert(engine.lane==lane);
            if (step.role==DualPairStep::Failed) {
                assert(i==2 && scenario==Scenario::Fatal);
                g.result=Gate::Result::Error;
                return;
            }
            if (step.valid()) {
                ++rounds[lane];
                assert((step.role==DualPairStep::First)==proposer);
                assert(step.row_base==(proposer ? (lane?3u:2u) : 0u));
                assert(step.gpu_ms==1.25);
            }
            if (!proposer && i==2) {
                engine.rc=0;
                if (scenario==Scenario::Terminal) {
                    g.result=Gate::Result::Done;
                    return;
                }
            }
            if (coord.waiting()) coord.finish_turn(engine,g);
        }
        g.result=Gate::Result::Done;
    };
    std::thread a(request,0), b(request,1);
    a.join();
    b.join();
    const bool fatal=scenario==Scenario::Fatal, cancel=scenario==Scenario::Cancel;
    const unsigned want=fatal||cancel?2:(scenario==Scenario::Terminal?3:
                        (scenario==Scenario::Normal?5:4));
    assert(!coord.waiting() && coord.paired_count()==want && rounds[0]==want && rounds[1]==want);
    assert(engine.paired_calls==want+unsigned(fatal || scenario==Scenario::Preflight));
    assert(coord.declined_count()==unsigned(want==4 || cancel));
    const auto state=gate.status();
    assert(!state.active && !state.paused && !state.queued && !state.finishing);
    assert(state.finished==(fatal?0u:2u-unsigned(cancel)) &&
           state.cancelled==unsigned(cancel) && state.errors==unsigned(fatal)*2);
    std::printf("prefill=%d scenario=%d paired=%u declined=%llu errors=%llu\n",
                prefill,int(scenario),want,(unsigned long long)coord.declined_count(),
                (unsigned long long)state.errors);
}

static void priority() {
    Gate gate(12s,120s,1h);
    DualPairCoordinator coord;
    FakeEngine engine;
    int32_t ids[]={1,2};
    std::thread oldest,match;
    std::atomic<unsigned> order{0};
    {
        Guard g(gate,true,true,false,{},true,31);
        g.ticket.decoding=true;
        for (int i=0;i<1000;++i)
            assert(!coord.begin(engine,g,ids,2,i).valid());
        oldest=std::thread([&]{
            Guard other(gate,true,true,false,{},true,32);
            assert(other.acquired && order++==0);
        });
        until([&]{return gate.status().queued==1;});
        match=std::thread([&]{
            Guard other(gate,true,true,false,{},true,31);
            assert(other.acquired && order++==1);
        });
        until([&]{return gate.status().queued==2;});
        assert(!gate.due(g.ticket) && !gate.offer(g.ticket));
        assert(!coord.begin(engine,g,ids,2,1000).valid());
    }
    oldest.join();
    match.join();
    assert(order==2 && !engine.exchanges && !coord.paired_count());
}

static void separate_delivery() {
    Gate gate;
    {
        Guard first(gate,true,true,false,{},true,35);
        gate.finish_inference(first.ticket);
        auto after=gate.status();
        assert(!after.active && after.finishing==1 && after.finished==0);
        assert(after.json().find("\"finishing\":1")!=std::string::npos);
        {
            Guard next(gate,true,true,false,{},true,35);
            assert(next.acquired && !next.ticket.paired && gate.status().finishing==1);
            next.result=Gate::Result::Done;
        }
        assert(gate.status().finished==1 && gate.status().finishing==1);
        // Simulate a disconnected client during its final write.
    }
    auto drained=gate.status();
    assert(!drained.finishing && drained.cancelled==1 && drained.finished==1);
}

int main() {
    priority();
    separate_delivery();
    for(bool prefill:{true,false})
        for(auto s:{Scenario::Normal,Scenario::Copy,Scenario::Wide,Scenario::Cancel,
                    Scenario::Preflight,Scenario::Fatal,Scenario::Terminal}) run(prefill,s);
    std::puts("VERIFIED both lane orders, 14 pair scenarios, admission priority and final delivery");
}
