#include "dual_scheduler.hpp"
#include <cassert>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

struct FakeEngine {
    struct { bool dual_decode = false; } cfg;
    int lane = 0;
    int exchanges = 0;
    int paired_calls = 0;
    float radius113 = 0;
    bool sparse_pair = false;
    std::vector<int32_t> packed;
    FakeEngine() { cfg.dual_decode = true; }
    bool exchange_prefill_sequence() { lane ^= 1; ++exchanges; return true; }
    int32_t paired(const int32_t* ids, uint32_t n, uint32_t, uint32_t split, uint32_t, double* ms) {
        ++paired_calls;
        sparse_pair |= radius113 != 0;
        packed.assign(ids, ids+n);
        assert(split > 0 && split < n);
        if (ms) *ms = 1.25;
        return 0;
    }
};

static void wait_for_guest(ds41::RequestGate& gate) {
    const auto deadline=ds41::RequestGate::Clock::now()+std::chrono::seconds(3);
    while (gate.status().queued==0) {
        assert(ds41::RequestGate::Clock::now()<deadline);
        std::this_thread::yield();
    }
}

static void wait_for_owner(ds41::RequestGate& gate) {
    const auto deadline=ds41::RequestGate::Clock::now()+std::chrono::seconds(3);
    while (!gate.status().active) {
        assert(ds41::RequestGate::Clock::now()<deadline);
        std::this_thread::yield();
    }
}

// Simulate two requests with prefill already complete. A paged prefill can
// consume its entire time slice before either lane makes its first proposal.
// Both threads must keep their own lane across every subsequent handoff.
static void ongoing_pair(bool prefill_yield, bool decline, bool early_exit) {
    using namespace std::chrono_literals;
    ds41::RequestGate gate(2s, 1s, 1ms);
    DualPairCoordinator coord;
    FakeEngine engine;
    std::atomic<bool> entered{false};
    unsigned rounds[2]{};
    int32_t a[]={101,102,103};
    int32_t b[]={201,202};
    auto run = [&](int lane) {
        if (lane) while (!entered.load()) std::this_thread::yield();
        ds41::GateGuard g(gate, true, true, false, {}, true, 23);
        assert(g.acquired);
        if (!lane) {
            entered.store(true);
            wait_for_guest(gate);
            if (prefill_yield) {
                g.ticket.slice-=1s;
                assert(gate.yield_if_due(g.ticket,[&]{return engine.exchange_prefill_sequence();}));
            }
        }
        assert(engine.lane==lane);
        const int leader=prefill_yield?1:0;
        for (unsigned i=0;i<5;++i) {
            assert(engine.lane==lane);
            if (early_exit && lane!=leader && i==2) {
                g.result=ds41::RequestGate::Result::Cancelled;
                return;
            }
            if (decline && lane!=leader && i==1) {
                coord.decline_if_waiting(engine,g);
                assert(engine.lane==lane);
                continue;
            }
            engine.radius113=4.5f;
            auto step=coord.begin(engine,g,lane?b:a,lane?2:3,10+i,23);
            assert(engine.lane==lane);
            if (step.valid()) {
                ++rounds[lane];
                assert((step.role==DualPairStep::First)==(lane==leader));
                assert(step.row_base==(lane==leader ? (lane?3u:2u) : 0u));
                coord.after_commit(engine,g,step);
                assert(engine.lane==lane);
            }
        }
        g.result=ds41::RequestGate::Result::Done;
    };
    std::thread first(run,0),second(run,1);
    first.join();
    second.join();
    const unsigned want=early_exit?2u:(decline?4u:5u);
    std::printf("prefill=%d decline=%d exit=%d paired=%llu wanted=%u\n",prefill_yield,
                decline,early_exit,(unsigned long long)coord.paired_count(),want);
    std::fflush(stdout);
    assert(rounds[0]==want && rounds[1]==want && coord.paired_count()==want);
    assert(!engine.sparse_pair);
    auto state=gate.status();
    assert(!state.active && !state.queued && !state.paused);
    assert(state.finished==2-unsigned(early_exit) && state.cancelled==unsigned(early_exit));
}

static void test_pair_handoff() {
    ds41::RequestGate gate(std::chrono::seconds(2), std::chrono::seconds(1),
                           std::chrono::seconds(1), 15, 5);
    DualPairCoordinator coord;
    FakeEngine engine;
    DualPairStep first, second;
    int32_t a[] = {1,2,3};
    int32_t b[] = {4,5};

    std::thread ta([&] {
        ds41::GateGuard g(gate, true, true, false, {}, true, 7);
        assert(g.acquired);
        wait_for_guest(gate);
        first = coord.begin(engine, g, a, 3, 10, 7);
        assert(first.role == DualPairStep::First);
        assert(first.row_base == 2 && first.gpu_ms == 1.25);
        coord.after_commit(engine, g, first);
    });
    std::thread tb([&] {
        wait_for_owner(gate);
        ds41::GateGuard g(gate, true, true, false, {}, true, 7);
        assert(g.acquired);
        second = coord.begin(engine, g, b, 2, 20, 7);
        assert(second.role == DualPairStep::Second);
        assert(second.row_base == 0 && second.gpu_ms == 1.25);
        coord.after_commit(engine, g, second);
    });
    ta.join();
    tb.join();
    assert(engine.paired_calls == 1);
    assert((engine.packed == std::vector<int32_t>{4,5,1,2,3}));
    assert(coord.paired_count() == 1);
}

static void test_decline_handshake() {
    ds41::RequestGate gate(std::chrono::seconds(2), std::chrono::seconds(1),
                           std::chrono::seconds(1), 15, 5);
    DualPairCoordinator coord;
    FakeEngine engine;
    DualPairStep first;
    int32_t a[] = {1,2};
    std::thread ta([&] {
        ds41::GateGuard g(gate, true, true, false, {}, true, 9);
        assert(g.acquired);
        wait_for_guest(gate);
        first = coord.begin(engine, g, a, 2, 10, 9);
        assert(first.role == DualPairStep::None);
    });
    std::thread tb([&] {
        wait_for_owner(gate);
        ds41::GateGuard g(gate, true, true, false, {}, true, 9);
        assert(g.acquired);
        coord.decline_if_waiting(engine, g);
    });
    ta.join();
    tb.join();
    assert(engine.paired_calls == 0);
}

static void test_incompatible_request_stays_serial() {
    ds41::RequestGate gate(std::chrono::seconds(2), std::chrono::seconds(1),
                           std::chrono::seconds(1), 15, 5);
    DualPairCoordinator coord;
    FakeEngine engine;
    DualPairStep first, second;
    int32_t a[] = {1,2};
    int32_t b[] = {3,4};
    std::thread ta([&] {
        ds41::GateGuard g(gate, true, true, false, {}, true, 11);
        assert(g.acquired);
        wait_for_guest(gate);
        first = coord.begin(engine, g, a, 2, 10, 11);
        assert(!first.valid());
    });
    std::thread tb([&] {
        wait_for_owner(gate);
        ds41::GateGuard g(gate, true, true, false, {}, true, 12);
        assert(g.acquired);
        second = coord.begin(engine, g, b, 2, 20, 12);
        assert(!second.valid());
    });
    ta.join();
    tb.join();
    assert(engine.paired_calls == 0);
}

static void test_width_decline_handshake() {
    ds41::RequestGate gate(std::chrono::seconds(2), std::chrono::seconds(1),
                           std::chrono::seconds(1), 15, 5);
    DualPairCoordinator coord;
    FakeEngine engine;
    DualPairStep first, second;
    int32_t a[8] = {1,2,3,4,5,6,7,8};
    int32_t b[5] = {9,10,11,12,13};
    std::thread ta([&] {
        ds41::GateGuard g(gate, true, true, false, {}, true, 13);
        assert(g.acquired);
        wait_for_guest(gate);
        first = coord.begin(engine, g, a, 8, 10, 13);
        assert(!first.valid());
    });
    std::thread tb([&] {
        wait_for_owner(gate);
        ds41::GateGuard g(gate, true, true, false, {}, true, 13);
        assert(g.acquired);
        second = coord.begin(engine, g, b, 5, 20, 13);
        assert(!second.valid());
    });
    ta.join();
    tb.join();
    assert(engine.paired_calls == 0);
}

static void test_queue_priority() {
    ds41::RequestGate gate;
    DualPairCoordinator coord;
    FakeEngine engine;
    int32_t ids[]={1,2};
    std::thread oldest,match;
    std::atomic<unsigned> order{0};
    {
        ds41::GateGuard g(gate,true,true,false,{},true,31);
        assert(g.acquired);
        for (int i=0;i<1000;i++)
            assert(!coord.begin(engine,g,ids,2,i,31).valid());
        oldest=std::thread([&]{
            ds41::GateGuard other(gate,true,true,false,{},true,32);
            assert(other.acquired && order++==0);
        });
        wait_for_guest(gate);
        match=std::thread([&]{
            ds41::GateGuard other(gate,true,true,false,{},true,31);
            assert(other.acquired && order++==1);
        });
        auto deadline=ds41::RequestGate::Clock::now()+std::chrono::seconds(3);
        while(gate.status().queued<2) {
            assert(ds41::RequestGate::Clock::now()<deadline);
            std::this_thread::yield();
        }
        assert(!gate.can_offer_dual(g.ticket,31));
        assert(!coord.begin(engine,g,ids,2,1000,31).valid());
    }
    oldest.join();
    match.join();
    assert(order==2 && !engine.exchanges && !coord.paired_count());
}

int main() {
    test_pair_handoff();
    test_decline_handshake();
    test_incompatible_request_stays_serial();
    test_width_decline_handshake();
    test_queue_priority();
    for (bool prefill : {false,true}) {
        ongoing_pair(prefill,false,false);
        ongoing_pair(prefill,true,false);
        ongoing_pair(prefill,false,true);
    }
    return 0;
}
