#include "dual_scheduler.hpp"
#include <cassert>
#include <chrono>
#include <thread>
#include <vector>

struct FakeEngine {
    struct { bool dual_decode = false; } cfg;
    int lane = 0;
    int exchanges = 0;
    int paired_calls = 0;
    std::vector<int32_t> packed;
    FakeEngine() { cfg.dual_decode = true; }
    bool exchange_prefill_sequence() { lane ^= 1; ++exchanges; return true; }
    int32_t paired(const int32_t* ids, uint32_t n, uint32_t, uint32_t split, uint32_t, double* ms) {
        ++paired_calls;
        packed.assign(ids, ids+n);
        assert(split > 0 && split < n);
        if (ms) *ms = 1.25;
        return 0;
    }
};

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
        first = coord.begin(engine, g, a, 3, 10, 7);
        assert(first.role == DualPairStep::First);
        assert(first.row_base == 2 && first.gpu_ms == 1.25);
        coord.after_commit(engine, g, first);
    });
    std::thread tb([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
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
        first = coord.begin(engine, g, a, 2, 10, 9);
        assert(first.role == DualPairStep::None);
    });
    std::thread tb([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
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
        first = coord.begin(engine, g, a, 2, 10, 11);
        assert(!first.valid());
    });
    std::thread tb([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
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
        first = coord.begin(engine, g, a, 8, 10, 13);
        assert(!first.valid());
    });
    std::thread tb([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        ds41::GateGuard g(gate, true, true, false, {}, true, 13);
        assert(g.acquired);
        second = coord.begin(engine, g, b, 5, 20, 13);
        assert(!second.valid());
    });
    ta.join();
    tb.join();
    assert(engine.paired_calls == 0);
}

int main() {
    test_pair_handoff();
    test_decline_handshake();
    test_incompatible_request_stays_serial();
    test_width_decline_handshake();
    return 0;
}
