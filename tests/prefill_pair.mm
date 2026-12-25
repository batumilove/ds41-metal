#include "engine.hpp"
#include "prefill_pair.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <thread>
#include <vector>

using namespace std::chrono_literals;
using Gate = ds41::RequestGate;
using Guard = ds41::GateGuard;

// Synthetic prefill executor: no model, no weights, deterministic per-lane
// row state. Row-packed mode interleaves both chunks' rows through one plan
// with a per-row lane id; fallback mode runs each lane's exact solo forward.
struct SyntheticPrefill {
    struct Config {
        uint32_t batch_prefill = 2;
        bool lane_mode() const { return true; }
    } cfg;
    uint32_t current_lane_id = 0;
    bool row_packed = true;
    uint64_t pair_calls = 0;
    int32_t acc[2] = {0x1234, 0x5678};
    std::map<uint32_t, int32_t> kv[2];

    bool select_lane(uint32_t id) {
        if (id > 1) return false;
        current_lane_id = id;
        return true;
    }
    void exchange_prefill_sequence() { current_lane_id ^= 1u; }
    void apply_row(uint32_t lane, uint32_t pos, int32_t tok) {
        uint64_t x = uint64_t(uint32_t(acc[lane]));
        x = x * 1315423911ull ^ (uint64_t(uint32_t(tok)) + uint64_t(pos) * 2654435761ull + lane * 0x9e3779b9ull);
        acc[lane] = int32_t(uint32_t(x ^ (x >> 32)));
        kv[lane][pos] = acc[lane];
    }
    int32_t solo(const ds41::PrefillPairRequest& r) {
        assert(r.lane == 0 || r.lane == 1);
        for (uint32_t i = 0; i < r.count; ++i)
            apply_row(uint32_t(r.lane), r.start_pos + i, r.tokens[i]);
        return acc[r.lane];
    }
    ds41::PrefillPairOutcome forward_prefill_pair(const ds41::PrefillPairRequest& first,
                                                  const ds41::PrefillPairRequest& second) {
        ++pair_calls;
        ds41::PrefillPairOutcome out;
        assert(first.lane != second.lane && first.run_key == second.run_key);
        if (!row_packed) {
            out.blocker = "synthetic single-lane kernel blocker";
            out.row_packed = false;
            out.next_tok[0] = solo(first);
            out.next_tok[1] = solo(second);
            out.ok[0] = out.ok[1] = true;
            return out;
        }
        // One combined forward with a per-row lane map. Interleave the two
        // chunks so a wrong lane tag or row order changes both KV and outputs.
        out.blocker = nullptr;
        out.row_packed = true;
        const ds41::PrefillPairRequest* reqs[2] = {&first, &second};
        const uint32_t max_rows = std::max(first.count, second.count);
        uint32_t done[2] = {0, 0};
        for (uint32_t i = 0; i < max_rows; ++i) {
            for (int k = 0; k < 2; ++k) {
                const auto& r = *reqs[k];
                if (i >= r.count) continue;
                apply_row(uint32_t(r.lane), r.start_pos + i, r.tokens[i]);
                done[k] = i + 1;
            }
        }
        out.ok[0] = done[0] == first.count;
        out.ok[1] = done[1] == second.count;
        out.next_tok[0] = acc[first.lane];
        out.next_tok[1] = acc[second.lane];
        return out;
    }
};

static const std::vector<int32_t> kChunk[2][2] = {
    {{11,12,13,14,15}, {16,17,18}},
    {{21,22,23}, {24,25,26,27,28,29}},
};
static const uint32_t kPos[2][2] = {{64, 4096}, {32, 1000}};

struct Result {
    int32_t tok[2][2]{};
    bool paired[2][2]{{false,false},{false,false}};
};

static void run_pair_trial(bool row_packed, bool batch_on, Result& got, SyntheticPrefill& e,
                           ds41::PrefillPairCoordinator& coord) {
    Gate gate(12s, 120s, 20ms, 15.0, 5.0, 2);
    auto lane_loop = [&](Guard& g, int lane) {
        assert(g.acquired && g.ticket.lane == lane);
        e.select_lane(uint32_t(lane));
        for (int c = 0; c < 2; ++c) {
            ds41::PrefillPairRequest req;
            req.lane = lane;
            req.tokens = kChunk[lane][c].data();
            req.count = uint32_t(kChunk[lane][c].size());
            req.start_pos = kPos[lane][c];
            req.seed_mtp = false;
            req.ced_mode = 0;
            req.run_key = 0xABCDEFull;
            auto r = coord.begin(e, g, req);
            if (r.valid()) {
                got.paired[lane][c] = true;
                got.tok[lane][c] = r.next_tok;
            } else {
                got.paired[lane][c] = false;
                got.tok[lane][c] = e.solo(req);
            }
            if (c == 0) {
                // Let the peer become resident, then hand over at the chunk
                // boundary (the server's offer_turn path).
                if (lane == 0) {
                    for (int i = 0; i < 100 && gate.status().queued == 0; ++i) std::this_thread::sleep_for(1ms);
                }
                std::this_thread::sleep_for(35ms);
                Gate::Ticket& t = g.ticket;
                bool yielded = gate.yield_if_due(t, [&] { e.exchange_prefill_sequence(); return true; });
                (void)yielded;
            }
        }
    };
    std::thread tb([&] {
        Guard g(gate, true, true, false, {}, true, 7);
        lane_loop(g, 1);
        g.result = Gate::Result::Done;
    });
    {
        Guard g(gate, true, true, false, {}, true, 7);
        lane_loop(g, 0);
        g.result = Gate::Result::Done;
    }
    tb.join();
    assert(!gate.status().active && !gate.status().paused);
}

static void test_pair(bool row_packed) {
    // Serial reference: each lane runs its two chunks as solo forwards.
    SyntheticPrefill ref;
    ref.row_packed = row_packed;
    int32_t want_tok[2][2];
    for (int lane = 0; lane < 2; ++lane)
        for (int c = 0; c < 2; ++c) {
            ds41::PrefillPairRequest r;
            r.lane = lane;
            r.tokens = kChunk[lane][c].data();
            r.count = uint32_t(kChunk[lane][c].size());
            r.start_pos = kPos[lane][c];
            want_tok[lane][c] = ref.solo(r);
        }
    SyntheticPrefill e;
    e.row_packed = row_packed;
    ds41::PrefillPairCoordinator coord;
    Result got;
    run_pair_trial(row_packed, true, got, e, coord);
    for (int lane = 0; lane < 2; ++lane) {
        for (int c = 0; c < 2; ++c) {
            assert(got.tok[lane][c] == want_tok[lane][c]);
        }
        assert(e.kv[lane] == ref.kv[lane]);
        assert(e.acc[lane] == ref.acc[lane]);
    }
    // The second lane's first chunk pairs with the first lane's second chunk;
    // the first chunks and the final chunk stay solo at chunk boundaries.
    assert(e.pair_calls == 1 && coord.paired_count() == 1);
    if (row_packed) assert(coord.fallback_count() == 0);
    else assert(coord.fallback_count() == 1);
    assert(coord.solo_count() >= 2);
    // Both sides of the shared call get its result: the proposer resumes
    // with its stored outcome and the active lane consumes its own half.
    assert(got.paired[0][1] && got.paired[1][0]);
    (void)row_packed;
}

static void test_flag_off() {
    SyntheticPrefill e;
    e.cfg.batch_prefill = 1;
    Gate gate(12s, 120s, 20ms, 15.0, 5.0, 2);
    Guard g(gate, true, true, false, {}, true, 7);
    ds41::PrefillPairCoordinator coord;
    ds41::PrefillPairRequest r;
    r.lane = g.ticket.lane;
    r.tokens = kChunk[0][0].data();
    r.count = uint32_t(kChunk[0][0].size());
    r.start_pos = kPos[0][0];
    auto res = coord.begin(e, g, r);
    assert(!res.valid() && e.pair_calls == 0 && !coord.waiting());
    assert(coord.paired_count() == 0 && coord.solo_count() == 0);
}

static void test_production_blockers() {
    ds41::DS41Engine eng;
    auto blockers = eng.prefill_pair_blockers();
    assert(!blockers.supported && blockers.reason);
    assert(std::strstr(blockers.reason, "attention") && std::strstr(blockers.reason, "indexer"));
    int32_t toks[2] = {7, 8};
    ds41::PrefillPairRequest a, b;
    a.lane = b.lane = 0; // same lane is never a valid pair
    a.tokens = b.tokens = toks;
    a.count = b.count = 2;
    auto invalid = eng.forward_prefill_pair(a, b);
    assert(!invalid.ok[0] && !invalid.ok[1] && invalid.blocker && !invalid.row_packed);
    a.lane = 0; b.lane = 1;
    a.count = 0;
    auto empty = eng.forward_prefill_pair(a, b);
    assert(!empty.ok[0] && !empty.ok[1] && empty.blocker);
}

int main() {
    @autoreleasepool {
        test_pair(true);
        test_pair(false);
        test_flag_off();
        test_production_blockers();
        std::puts("Prefill pair verified: synthetic row-packed and serial-fallback paths match serial per-lane KV/output; production blockers reported");
    }
    return 0;
}
