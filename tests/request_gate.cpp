#include "../src/request_gate.hpp"
#include <cassert>
#include <iostream>
#include <thread>
using namespace std::chrono_literals;
using Gate = ds41::RequestGate;
using Ticket = Gate::Ticket;

static void queued(Gate& gate, unsigned n) {
    auto deadline = Gate::Clock::now() + 3s;
    while (gate.status().queued != n) {
        assert(Gate::Clock::now() < deadline);
        std::this_thread::yield();
    }
}

static void order(Gate::Duration age, bool interactive_first) {
    Gate gate(age);
    Ticket owner(true, false, false);
    assert(gate.acquire(owner));
    int sequence[2]{};
    int idx = 0;
    auto client = [&](int id, bool stream) {
        Ticket t(stream, false, false);
        assert(gate.acquire(t));
        sequence[idx++] = id;
        gate.release(t);
    };
    std::thread bg(client, 1, false);
    queued(gate, 1);
    std::thread fg(client, 2, true);
    queued(gate, 2);
    assert(!gate.try_lock());
    gate.release(owner);
    bg.join();
    fg.join();
    assert(idx == 2 && sequence[0] == (interactive_first ? 2 : 1));
    assert(gate.status().finished == 3 && gate.status().admit == 2);
}

static void alternating(bool owner_done) {
    Gate gate(12s,120s,0ms);
    Ticket a(false,false,true);
    assert(gate.acquire(a));
    int active = 1, spare = 0, exchanges = 0;
    auto exchange = [&]() {
        std::swap(active,spare);
        ++exchanges;
        return true;
    };
    std::thread guest([&] {
        Ticket b(true,true,true);
        assert(gate.acquire(b) && active == 0 && b.paired);
        for (int i=0; i<150; ++i) {
            assert(active == i*2);
            active += 2;
            auto st = gate.status();
            assert(st.paused==1 && st.active==1 && !st.admit);
            Ticket extra(false,true,true);
            assert(!gate.acquire(extra) && extra.refused);
            assert(gate.yield_if_due(b,exchange));
        }
        assert(b.paired != owner_done);
        assert(active == 300 && b.pauses == 150);
        gate.release(b, Gate::Result::Cancelled);
    });
    queued(gate,1);
    assert(!gate.yield_if_due(a,[]{return false;}));  // allocation declined
    for (int i=0; i<150; ++i) {
        assert(gate.yield_if_due(a,exchange) && a.paired);
        assert(active == 1 + i*2);
        active += 2;
    }
    if (!owner_done) {
        assert(gate.yield_if_due(a,exchange));
        assert(!a.paired && active == 301);
    }
    gate.release(a);
    guest.join();
    auto st = gate.status();
    assert(st.handoffs == (owner_done ? 300u : 301u));
    assert(exchanges == int(st.handoffs)+1 && st.refused==150);
    assert(st.finished==1 && st.cancelled==1 && st.admit==2);
    assert(!st.queued && !st.paused && !st.active);
}

static void first_turn() {
    Gate gate;
    Ticket a(true,true,true);
    assert(gate.acquire(a));
    int active=1,spare=2;
    auto exchange=[&]{ std::swap(active,spare); return true; };
    std::thread guest([&] {
        Ticket b(true,true,true);
        assert(gate.acquire(b) && b.paired && active==2);
        b.slice=Gate::Clock::now()-3s;
        assert(!gate.due(b) && !gate.yield_if_due(b,exchange));
        b.slice=Gate::Clock::now()-5s;
        assert(gate.yield_if_due(b,exchange) && active==2 && !b.paired);
        gate.release(b);
    });
    queued(gate,1);
    a.slice=Gate::Clock::now();
    assert(!gate.due(a) && !gate.yield_if_due(a,exchange));
    a.slice=Gate::Clock::now()-3s;
    assert(gate.yield_if_due(a,exchange) && active==1 && a.paired);
    gate.release(a);
    guest.join();
    assert(gate.status().finished==2 && gate.status().handoffs==2);
}

static void pressure() {
    Gate gate(12s,30ms,4s,.010,.005);
    Ticket a(false,false,true);
    assert(gate.acquire(a));
    std::thread guest([&] {
        Ticket b(true,true,true);
        assert(gate.acquire(b));
        gate.release(b);
    });
    queued(gate,1);
    std::this_thread::sleep_for(15ms);
    assert(gate.status().hold && gate.status().admit==0);
    gate.release(a);
    guest.join();
    assert(gate.status().hold && gate.status().admit==1);
    Ticket idle(true,false,true), excess(true,true,true);
    assert(gate.acquire(idle));
    assert(!gate.acquire(excess) && excess.refused);
    gate.release(idle);
    std::this_thread::sleep_for(35ms);
    assert(!gate.status().hold && gate.status().admit==2 && !gate.status().samples);
}

// Keep a full queue while tools finish and a client submits new work. Requests
// reaching the gate without fleet admission enabled may exceed two in number.
// At most two contexts can be active or suspended at once. Control enrollment
// order separately from OS wakeup order. Cancellation must not strand the owner.
static void backlog(unsigned depth, unsigned drop, bool eligible_front, bool sliced) {
    assert(depth >= 4 && drop > 0 && drop < depth);
    Gate gate(12s,120s,0ms);
    Ticket owner(true,true,false);
    assert(gate.acquire(owner));
    std::atomic<bool> cancelled{false};
    std::vector<std::thread> clients;
    std::vector<unsigned> served;
    auto join = [&](unsigned k) {
        clients.emplace_back([&,k] {
            Ticket t(true, k != 0 || eligible_front, false);
            bool ok = gate.acquire(t,[&] {return k == drop && cancelled.load();});
            if (k == drop) {
                assert(!ok && !t.refused);
                return;
            }
            assert(ok);
            auto st = gate.status();
            assert(st.active == 1 && st.paused == unsigned(t.paired));
            assert(!gate.try_lock());
            served.push_back(k);
            gate.release(t);
        });
    };
    for (unsigned k=0; k<depth; ++k) {
        join(k);
        queued(gate,k+1);
    }
    assert(gate.status().urgent == depth && gate.status().admit == 0);
    Ticket managed(true,true,true);
    assert(!gate.acquire(managed) && managed.refused);
    cancelled = true;
    queued(gate,depth-1);
    assert(gate.status().cancelled == 1 && gate.can_offer(owner) == eligible_front);
    if (!eligible_front) assert(!gate.offer(owner));
    bool share = sliced && eligible_front;
    if (share) {
        assert(gate.offer(owner) && served.size() == 1 && served[0] == 0);
        assert(!owner.paired && gate.status().paused == 0);
    }
    // A returning tool does not retain the position of the first call.
    // Replenish the queue, including an ordinary retry behind older streams.
    for (unsigned k=depth; k<2*depth; ++k) {
        join(k);
        queued(gate,share ? depth-1 : k);
        if (share) assert(gate.offer(owner));
    }
    gate.release(owner);
    for (auto& c : clients) c.join();
    std::vector<unsigned> expected;
    for (unsigned k=0; k<2*depth; ++k) if (k != drop) expected.push_back(k);
    assert(served == expected);
    auto st = gate.status();
    assert(!st.active && !st.paused && !st.queued && st.admit == 2);
    assert(st.finished == 2*depth && st.refused == 1 && st.cancelled == 1);
    assert(st.handoffs == (share ? 1+depth : 0));
    Ticket retry(true,true,true);
    assert(gate.acquire(retry));
    gate.release(retry);
}

int main() {
    {
        Gate normal, fast(12s,120s,1500ms);
        Ticket t(false,true,false);
        assert(normal.budget(t)==2s && fast.budget(t)==1500ms);
        t.paired=true;
        assert(normal.budget(t)==4s && fast.budget(t)==1500ms);
    }
    using ds41::fleet_admission;
    assert(ds41::local_chat_inputs({}));
    assert(ds41::local_chat_inputs({"data:image/png;base64,AA==","Aw=="}));
    assert(!ds41::local_chat_inputs({"data:image/png;base64,AA==","https://example.invalid/photo"}));
    assert(!ds41::local_chat_inputs({"http://example.invalid/photo"}));
    assert(fleet_admission("POST /v1/responses HTTP/1.1\r\nX-DS41-Admission:  FLEET\t\r\nOther: text"));
    assert(!fleet_admission("POST / HTTP/1.1\r\nOther: X-DS41-Admission: fleet"));
    assert(!fleet_admission("POST / HTTP/1.1\r\nx-ds41-admission: fleetish"));
    assert(!fleet_admission("POST / HTTP/1.1"));
    order(1h, true);
    order(0ms, false);
    alternating(true);
    alternating(false);
    first_turn();
    pressure();
    for (unsigned depth : {6,13,17,24}) {
        for (unsigned drop : {1u,depth/2,depth-1}) {
            backlog(depth,drop,true,false);
            backlog(depth,drop,true,true);
            backlog(depth,drop,false,true);
        }
    }
    for (int n=0; n<80; ++n) {
        Gate gate;
        Ticket owner(true,false,true);
        assert(gate.acquire(owner));
        assert(!gate.can_offer(owner));
        std::thread guest([&]() {
            Ticket t(true,true,true);
            assert(gate.acquire(t));
            auto st = gate.status();
            assert(st.paused == 1 && st.active == 1 && st.admit == 0);
            assert(!gate.try_lock() && !gate.can_offer(t) && !gate.offer(t));
            gate.release(t, Gate::Result::Done);
        });
        queued(gate, 1);
        Ticket overflow(false, false, true);
        assert(!gate.acquire(overflow) && overflow.refused);
        assert(gate.can_offer(owner) && gate.offer(owner));
        guest.join();
        assert(owner.pauses == 1 && owner.paused_s > 0);
        assert(gate.status().active == 1 && gate.status().paused == 0);
        gate.release(owner);
        assert(gate.status().handoffs == 1 && gate.status().finished == 2 && gate.status().refused == 1);
        assert(gate.try_lock());
        assert(!gate.status().active);
        gate.unlock();
    }
    {
        Gate gate;
        Ticket owner(true,false,false);
        assert(gate.acquire(owner));
        std::atomic<bool> cancel{false};
        std::thread t([&]() {
            Ticket waiter(true,true,false);
            assert(!gate.acquire(waiter, [&]() {return cancel.load();}));
        });
        queued(gate, 1);
        cancel = true;
        gate.offer(owner);  // cancellation may win before reservation or after it
        t.join();
        assert(gate.status().cancelled == 1 && gate.status().active == 1);
        assert(!gate.can_offer(owner));
        gate.release(owner, Gate::Result::Error);
        assert(gate.status().errors == 1 && gate.status().admit == 2);
    }
    Gate gate;
    std::atomic<int> owners{0};
    std::vector<std::thread> clients;
    for (int i=0; i<12; ++i) clients.emplace_back([&,i] {
        for (int k=0; k<120; ++k) {
            Ticket t(i%2, false, false);
            assert(gate.acquire(t));
            assert(++owners == 1);
            assert(gate.status().active == 1);
            assert(--owners == 0);
            gate.release(t);
        }
    });
    for (auto& t: clients) t.join();
    assert(gate.status().finished == 1440);
    std::cout << gate.status().json() << "\n";
}
