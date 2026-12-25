#include "dual_scheduler.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace std::chrono_literals;
using Gate = ds41::RequestGate;
using Guard = ds41::GateGuard;

struct FakeEngine {
    struct { bool dual_decode = true; uint32_t batch_decode = 0; } cfg;
    int lane = 0, exchanges = 0, calls = 0;
    bool decline = false;
    int32_t fail_code = 0;
    unsigned reset_mask = 0, resets = 0;
    bool reset_lane(uint32_t id) {
        assert(id < 2);
        ++resets;
        reset_mask |= 1u << id;
        return true;
    }
    uint32_t pos[2]{}, split = 0;
    std::vector<int32_t> packed;
    bool exchange_prefill_sequence() { lane ^= 1; ++exchanges; return true; }
    int32_t paired(const int32_t* ids, uint32_t n, uint32_t start, uint32_t width,
                   uint32_t other, double* ms) {
        ++calls;
        assert(width >= 2 && n >= width+2 && n <= 12);
        if (decline) return -1;
        if (fail_code < 0) { int32_t code = fail_code; fail_code = 0; return code; }
        pos[lane] = start;
        pos[1-lane] = other;
        split = width;
        packed.assign(ids, ids+n);
        *ms = 1.25;
        return 0;
    }
};

static void queued(Gate& gate, unsigned n) {
    auto deadline = Gate::Clock::now() + 3s;
    while (gate.status().queued != n) {
        assert(Gate::Clock::now() < deadline);
        std::this_thread::yield();
    }
}

static void test_no_wait() {
    Gate gate;
    Guard g(gate, true, true, false, {}, true, 7);
    g.ticket.decoding = true;
    DualPairCoordinator coord;
    FakeEngine e;
    int32_t ids[] = {1, 2};
    auto start = Gate::Clock::now();
    for (int i=0; i<4; ++i)
        assert(!coord.begin(e, g, ids, 2, 10).valid());
    const auto elapsed = Gate::Clock::now() - start;
    // The old timed rendezvous cost a full second for four lone proposals.
    assert(elapsed < 500ms && !coord.waiting() && !e.exchanges && !e.calls);
    assert(!coord.paired_count() && !coord.declined_count());
    std::printf("four solo proposals %.3f ms\n", Gate::seconds(elapsed)*1000);
}

static void test_output_only() {
    Gate gate;
    // A pending socket write no longer owns KV. Reporting a late failure
    // must not release a subsequent request's slot or change its result.
    Gate::Ticket next(true,true,true);
    {
        Guard slow(gate,true,true,true,{},true,7);
        assert(slow.acquired);
        gate.finish_inference(slow.ticket);
        auto st=gate.status();
        assert(st.admit==2 && st.finishing==1 && !st.active && !st.finished);
        assert(gate.acquire(next));
        slow.result=Gate::Result::Cancelled;
    }
    auto st=gate.status();
    assert(st.active && !st.finishing && st.cancelled==1 && !st.finished);
    gate.release(next);
    st=gate.status();
    assert(st.finished==1 && st.cancelled==1 && !st.active && !st.finishing);
}

static void test_repeated_pairs() {
    Gate gate;
    FakeEngine e;
    DualPairCoordinator coord;
    constexpr int rounds = 200;
    auto width = [](int i) { return 2u + unsigned(i%9); };
    auto pos = [](int lane, int i) { return (lane ? 200000u : 65536u) + unsigned(i)*3; };
    auto tokens = [&](int lane, int i) {
        return std::vector<int32_t>(lane ? 12-width(i) : width(i), 1000*lane+i);
    };
    auto check = [&](int lane, int i, DualPairStep step) {
        assert(e.lane == lane && e.calls == i+1 && step.gpu_ms == 1.25);
        assert(step.role == (lane ? DualPairStep::First : DualPairStep::Second));
        assert(step.row_base == (lane ? width(i) : 0));
        assert(e.pos[lane] == pos(lane,i) && e.split == width(i));
        auto rows = tokens(lane,i);
        assert(e.packed.size() == 12 && std::equal(rows.begin(),rows.end(),
                                                  e.packed.begin()+step.row_base));
    };
    std::thread guest;
    {
        Guard a(gate, true, true, false, {}, true, 7);
        a.ticket.decoding = true;
        guest = std::thread([&] {
            Guard b(gate, true, true, false, {}, true, 7);
            assert(b.acquired && b.ticket.paired && e.lane == 1);
            int32_t ids[] = {1,2};
            // No dispatch when disabled or before the new stream finishes prefill.
            assert(!coord.begin(e, b, ids, 2, 0).valid());
            b.ticket.decoding = true;
            e.cfg.dual_decode = false;
            assert(!coord.begin(e, b, ids, 2, 0).valid());
            e.cfg.dual_decode = true;
            for (int i=0; i<rounds; ++i) {
                auto v = tokens(1,i);
                check(1,i,coord.begin(e,b,v.data(),v.size(),pos(1,i)));
                assert(!coord.waiting());
                coord.finish_turn(e,b);
            }
            b.result = Gate::Result::Done;
        });
        queued(gate,1);
        assert(!gate.yield_if_due(a.ticket,[]{ return false; })); // no spare memory
        assert(gate.yield_if_due(a.ticket,[&]{return e.exchange_prefill_sequence();}));
        for (int i=0; i<rounds; ++i) {
            assert(coord.waiting() && e.lane == 0 && a.ticket.paired);
            auto v = tokens(0,i);
            check(0,i,coord.begin(e,a,v.data(),v.size(),pos(0,i)));
            coord.finish_turn(e,a);
        }
        assert(!a.ticket.paired && e.lane == 0 && !coord.waiting());
        a.result = Gate::Result::Done;
    }
    guest.join();
    assert(coord.paired_count() == rounds && !coord.declined_count());
    auto st = gate.status();
    assert(st.finished == 2 && !st.queued && !st.paused && !st.active);
    assert(st.handoffs == 1+2*rounds && e.exchanges == 2+2*rounds);
}

enum class Path { Wide, Skip, Refuse, CancelBefore, CancelAfter, Error, GuestCancel };

static void test_recovery(Path path) {
    Gate gate;
    FakeEngine e;
    DualPairCoordinator coord;
    int32_t ids[12] = {1,2,3,4,5,6,7,8,9,10,11,12};
    std::thread guest;
    {
        Guard a(gate, true, true, false, {}, true, 11);
        a.ticket.decoding = true;
        guest = std::thread([&] {
            Guard b(gate, true, true, false, {}, true, 11);
            assert(b.acquired && b.ticket.paired && e.lane == 1);
            b.ticket.decoding = true;
            if (path == Path::GuestCancel) return;
            auto step = coord.begin(e,b,ids,5,213);
            assert(!coord.waiting() && e.lane == 1);
            assert(step.valid() == (path == Path::CancelAfter || path == Path::Error));
            if (step.valid()) assert(step.row_base == 3 && e.packed[3] == ids[0]);
            b.result = Gate::Result::Done;
        });
        queued(gate,1);
        assert(gate.yield_if_due(a.ticket,[&]{return e.exchange_prefill_sequence();}));
        assert(e.lane == 0 && coord.waiting() == (path != Path::GuestCancel));
        if (path != Path::CancelBefore) {
            e.decline = path == Path::Refuse;
            if (path != Path::Skip) {
                auto step = coord.begin(e,a,ids,path == Path::Wide ? 8 : 3,132);
                assert(step.valid() == (path == Path::CancelAfter || path == Path::Error));
            }
            if (path == Path::Error) a.result = Gate::Result::Error;
            else if (path != Path::CancelAfter) {
                // Includes no proposal (tree, copy, schema or single-token step).
                coord.finish_turn(e,a);
                assert(e.lane == 0 && !a.ticket.paired && !coord.waiting());
                a.result = Gate::Result::Done;
            }
        } // Cancellation or error releases the gate without finish_turn().
    }
    guest.join();
    auto st = gate.status();
    assert(!coord.waiting() && st.admit == 2 && !st.active && !st.paused && !st.queued);
    assert(st.cancelled == unsigned(path == Path::CancelBefore || path == Path::CancelAfter ||
                                    path == Path::GuestCancel));
    assert(st.errors == unsigned(path == Path::Error));
    assert(coord.paired_count() == unsigned(path == Path::CancelAfter || path == Path::Error));
    assert(coord.declined_count() == unsigned(path != Path::GuestCancel && !coord.paired_count()));
    assert(e.calls == int(coord.paired_count()) + int(path == Path::Refuse));
    Guard next(gate,true,true,false,{},true,11);
    assert(next.acquired && !next.ticket.paired && !coord.waiting());
}

static void test_queue_order(bool priority) {
    // The compatible peer cannot jump over an older or higher-priority ticket.
    Gate gate(12s,120s,60s);
    std::thread mismatch, match;
    int order = 0;
    {
        Guard a(gate,true,true,false,{},true,7);
        a.ticket.decoding = true;
        auto client = [&](bool same) {
            Guard g(gate,!same || !priority,true,false,{},true,same ? 7 : 9);
            assert(g.acquired && !g.ticket.paired && ++order == (same ? 2 : 1));
        };
        if (priority) match = std::thread(client,true);
        else mismatch = std::thread(client,false);
        queued(gate,1);
        if (priority) mismatch = std::thread(client,false);
        else match = std::thread(client,true);
        queued(gate,2);
        assert(!gate.due(a.ticket) && !gate.pair_offer(a.ticket));
    }
    mismatch.join();
    match.join();
    assert(order == 2 && !gate.status().handoffs);
}

static void test_ordinary_slices(bool prefill) {
    Gate gate(12s,120s,0ms);
    FakeEngine e;
    DualPairCoordinator coord;
    Guard a(gate,true,true,false,{},true,7);
    a.ticket.decoding = !prefill;
    std::thread guest([&] {
        Guard b(gate,true,true,false,{},true,prefill ? 7 : 8);
        b.ticket.decoding = true;
        int32_t ids[2]{};
        assert(!coord.begin(e,b,ids,2,12).valid());
        assert(!coord.waiting() && !coord.declined_count() && e.lane == 1);
    });
    queued(gate,1);
    assert(gate.yield_if_due(a.ticket,[&]{return e.exchange_prefill_sequence();}));
    guest.join();
    assert(!e.calls && e.lane == 0 && !a.ticket.paired);
}

static void test_head_changes_during_allocation() {
    Gate gate;
    FakeEngine e;
    std::thread background, urgent;
    {
        Guard owner(gate,true,true,false,{},true,7);
        owner.ticket.decoding=true;
        background=std::thread([&]{ Guard g(gate,false,true,false,{},true,7); });
        queued(gate,1);
        assert(gate.due(owner.ticket));
        assert(!gate.yield_if_due(owner.ticket,[&] {
            if (!e.exchanges) {
                urgent=std::thread([&]{ Guard g(gate,true,true,false,{},true,9); });
                queued(gate,2);
            }
            return e.exchange_prefill_sequence();
        }));
        assert(e.exchanges==2 && e.lane==0 && gate.status().queued==2);
    }
    urgent.join();
    background.join();
}

static void test_backlog() {
    // Force ordinary yields alongside pairing, then replace residents as
    // requests finish or disconnect. A third request must never consume a
    // parked proposal, even when the profile and position happen to match.
    Gate gate(12s,120s,0ms);
    FakeEngine e;
    DualPairCoordinator coord;
    int resident[2]={-1,-1}, started=0;
    auto run = [&](Guard& g, int id) {
        assert(g.acquired && started++ == id && resident[e.lane] == -1);
        resident[e.lane]=id;
        g.ticket.decoding=true;
        for (int i=0; i<30+id; ++i) {
            if (!coord.waiting())
                gate.yield_if_due(g.ticket,[&]{return e.exchange_prefill_sequence();});
            assert(resident[e.lane]==id);
            if ((id+i)%7) {
                std::vector<int32_t> ids(2+(id+i)%7,100*id+i);
                auto step=coord.begin(e,g,ids.data(),ids.size(),300+i);
                assert(resident[e.lane]==id);
                if (step.valid()) {
                    assert(e.pos[e.lane]==unsigned(300+i));
                    assert(step.row_base+ids.size()<=e.packed.size());
                    assert(std::equal(ids.begin(),ids.end(),e.packed.begin()+step.row_base));
                }
            }
            if (id%3==2 && i==8) break;
            if (i==29+id) {
                g.result=Gate::Result::Done;
                break;
            }
            coord.finish_turn(e,g);
        }
        assert(resident[e.lane]==id);
        resident[e.lane]=-1;
    };
    std::vector<std::thread> clients;
    {
        Guard first(gate,true,true,false,{},true,0);
        for (int id=1; id<12; ++id) {
            clients.emplace_back([&,id] {
                Guard g(gate,true,true,false,{},true,id/4);
                run(g,id);
            });
            queued(gate,id);
        }
        run(first,0);
    }
    for (auto& c:clients) c.join();
    auto st=gate.status();
    assert(st.finished==8 && st.cancelled==4 && st.admit==2 && !st.errors);
    assert(coord.paired_count() && coord.declined_count() && !coord.waiting());
    assert(resident[0]==-1 && resident[1]==-1);
}


static void test_batch_lane_slots() {
    Gate gate(12s,120s,60s,15.0,5.0,2);
    FakeEngine e;
    e.cfg.batch_decode = 2;
    e.cfg.dual_decode = false;
    {
        Guard a(gate,true,true,false,{},true,7);
        assert(a.acquired && a.ticket.lane == 0);
        assert(gate.decode_lane_capacity() == 2 && gate.join_decode(a.ticket) == 0);
        a.ticket.decoding = true;
        int guest_lane = -1;
        std::thread guest([&] {
            Guard b(gate,true,true,false,{},true,7);
            assert(b.acquired && b.ticket.paired && b.ticket.lane == 1);
            guest_lane = gate.join_decode(b.ticket);
            assert(guest_lane == 1);
            b.result = Gate::Result::Done;
        });
        queued(gate, 1);
        assert(gate.yield_if_due(a.ticket,[&]{ return e.exchange_prefill_sequence(); }));
        guest.join();
        assert(guest_lane == 1 && a.ticket.lane == 0 && e.lane == 0);
        assert(gate.join_decode(a.ticket) == 0);
        a.result = Gate::Result::Done;
    }
    auto st = gate.status();
    assert(!st.active && !st.paused && !st.queued && st.finished == 2 && st.handoffs == 1);
}

static void test_batch_lane_reuse() {
    Gate gate(12s,240s,60s,15.0,5.0,2);
    FakeEngine e;
    e.cfg.batch_decode = 2;
    e.cfg.dual_decode = false;
    int lane_b = -1, lane_c = -1;
    {
        Guard a(gate,true,true,false,{},true,7);
        assert(a.acquired && a.ticket.lane == 0);
        a.ticket.decoding = true;
        std::thread b([&] {
            Guard g(gate,true,true,false,{},true,7);
            assert(g.acquired && g.ticket.lane == 1 && g.ticket.paired);
            lane_b = g.ticket.lane;
            gate.finish_inference(g.ticket);
            g.result = Gate::Result::Cancelled;
        });
        queued(gate, 1);
        assert(gate.yield_if_due(a.ticket,[&]{ return e.exchange_prefill_sequence(); }));
        b.join();
        assert(lane_b == 1 && a.ticket.lane == 0 && e.lane == 0);
        std::thread c([&] {
            Guard g(gate,true,true,false,{},true,7);
            assert(g.acquired && g.ticket.lane == 1 && g.ticket.paired);
            lane_c = g.ticket.lane;
            g.result = Gate::Result::Done;
        });
        queued(gate, 1);
        assert(gate.yield_if_due(a.ticket,[&]{ return e.exchange_prefill_sequence(); }));
        c.join();
        assert(lane_c == 1 && a.ticket.lane == 0 && e.lane == 0);
        a.result = Gate::Result::Done;
    }
    auto st = gate.status();
    assert(!st.active && !st.paused && !st.queued && st.cancelled == 1 && st.handoffs == 2);
    Guard d(gate,true,true,false,{},true,7);
    assert(d.acquired && d.ticket.lane == 0);
    assert(gate.join_decode(d.ticket) == 0);
    d.result = Gate::Result::Done;
}

static void test_batch_isolation(int32_t code, unsigned expected_mask,
                                 bool a_valid, bool b_valid, unsigned expected_resets) {
    Gate gate(12s,120s,60s,15.0,5.0,2);
    FakeEngine e;
    e.cfg.batch_decode = 2;
    e.cfg.dual_decode = false;
    DualPairCoordinator coord;
    int32_t ids[12] = {1,2,3,4,5,6,7,8,9,10,11,12};
    DualPairStep b_step{}, a_step{};
    std::thread b;
    {
        Guard a(gate,true,true,false,{},true,11);
        assert(a.acquired && a.ticket.lane == 0);
        a.ticket.decoding = true;
        b = std::thread([&] {
            Guard g(gate,true,true,false,{},true,11);
            assert(g.acquired && g.ticket.paired && g.ticket.lane == 1);
            g.ticket.decoding = true;
            b_step = coord.begin(e, g, ids, 5, 213);
            if (b_step.valid()) {
                assert(b_step.row_base == (b_valid ? 3u : 0u));
                coord.finish_turn(e, g);
                g.result = Gate::Result::Done;
            } else {
                assert(b_step.role == DualPairStep::Failed || b_step.role == DualPairStep::None);
                g.result = b_step.role == DualPairStep::Failed ? Gate::Result::Error : Gate::Result::Done;
            }
        });
        queued(gate, 1);
        assert(gate.yield_if_due(a.ticket,[&]{ return e.exchange_prefill_sequence(); }));
        assert(e.lane == 0 && coord.waiting());
        e.fail_code = code;
        a_step = coord.begin(e, a, ids, 3, 132);
        if (code == -1) {
            assert(a_step.role == DualPairStep::None);
            coord.finish_turn(e, a);
            assert(a.ticket.lane == 0 && !coord.waiting());
            a.result = Gate::Result::Done;
        } else if (a_valid) {
            assert(a_step.valid() && a_step.row_base == 0 && a_step.role == DualPairStep::Second);
            coord.finish_turn(e, a);
            assert(a.ticket.lane == 0);
            a.result = Gate::Result::Done;
        } else {
            assert(a_step.role == DualPairStep::Failed);
            a.result = Gate::Result::Error;
        }
    }
    if (code == -1) {
        // The proposer falls back to its serial step after the decline.
        b.join();
        assert(!coord.waiting() && coord.paired_count() == 0 && coord.declined_count() == 1);
        assert(e.reset_mask == 0 && e.resets == 0);
        return;
    }
    b.join();
    if (expected_mask == 1u) {
        assert(b_step.valid() && b_step.row_base == 3u && a_step.role == DualPairStep::Failed);
        assert(coord.isolated_count() == 1);
    } else if (expected_mask == 2u) {
        assert(a_step.valid() && a_step.row_base == 0u && b_step.role == DualPairStep::Failed);
        assert(coord.isolated_count() == 1);
    } else {
        assert(a_step.role == DualPairStep::Failed && b_step.role == DualPairStep::Failed);
        assert(coord.isolated_count() == 0);
    }
    assert(e.reset_mask == expected_mask && e.resets == expected_resets);
    assert(coord.paired_count() == 0);
    auto st = gate.status();
    assert(!st.active && !st.paused && !st.queued && !coord.waiting());
    assert(st.errors == (expected_mask == 3u ? 2u : 1u));
}

int main() {
    alarm(20); // A broken handoff must fail the test instead of hanging CI.
    test_no_wait();
    test_output_only();
    test_repeated_pairs();
    for (auto path : {Path::Wide,Path::Skip,Path::Refuse,Path::CancelBefore,
                      Path::CancelAfter,Path::Error,Path::GuestCancel})
        test_recovery(path);
    for (bool flag : {false,true}) {
        test_queue_order(flag);
        test_ordinary_slices(flag);
    }
    test_backlog();
    test_head_changes_during_allocation();
    test_batch_lane_slots();
    test_batch_lane_reuse();
    test_batch_isolation(-1, 0u, true, false, 0u);
    test_batch_isolation(-3, 1u, false, true, 1u);
    test_batch_isolation(-4, 2u, true, false, 1u);
    test_batch_isolation(-2, 3u, false, false, 2u);
    std::puts("dual scheduler passed");
}
