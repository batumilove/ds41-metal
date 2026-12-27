#include "engine.hpp"
#include "prefill_pair.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <algorithm>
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
    uint64_t solo_calls = 0;
    int last_pair_lanes[2] = {-1, -1};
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
        ++solo_calls;
        for (uint32_t i = 0; i < r.count; ++i)
            apply_row(uint32_t(r.lane), r.start_pos + i, r.tokens[i]);
        return acc[r.lane];
    }
    ds41::PrefillPairOutcome forward_prefill_pair(const ds41::PrefillPairRequest& first,
                                                  const ds41::PrefillPairRequest& second) {
        ++pair_calls;
        last_pair_lanes[0] = first.lane;
        last_pair_lanes[1] = second.lane;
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

static void capture_pfpair(FILE* log, char* first, size_t cap, int& lines) {
    std::rewind(log);
    char line[512];
    lines = 0;
    if (cap) first[0] = '\0';
    while (std::fgets(line, sizeof line, log)) {
        if (!std::strstr(line, "[pfpair]")) continue;
        if (lines == 0 && cap) {
            std::strncpy(first, line, cap - 1);
            first[cap - 1] = '\0';
        }
        ++lines;
    }
}

static void test_gate_coadmission(bool row_packed) {
    SyntheticPrefill e;
    e.row_packed = row_packed;
    Gate gate(12s, 120s, 10s, 15.0, 5.0, 2, true);
    ds41::PrefillPairCoordinator coord;
    FILE* log = std::tmpfile();
    assert(log);
    ds41::PrefillPairRequest req[2];
    for (int lane = 0; lane < 2; ++lane) {
        req[lane].lane = lane;
        req[lane].tokens = kChunk[lane][0].data();
        req[lane].count = uint32_t(kChunk[lane][0].size());
        req[lane].start_pos = kPos[lane][0];
        req[lane].seed_mtp = false;
        req[lane].ced_mode = 0;
        req[lane].run_key = 0xABCDEFull;
    }
    ds41::PrefillForwardDecision d1{}, d2{};
    std::thread tb([&] {
        Guard g(gate, true, true, false, {}, false, 0);
        assert(g.acquired && g.ticket.lane == 1);
        e.select_lane(1);
        d2 = ds41::prefill_forward_decide(&coord, e, &g, req[1], true,
                                          ds41::PrefillPairReason::DISABLED,
                                          [&] { return e.solo(req[1]); }, log);
        g.result = Gate::Result::Done;
    });
    Guard g0(gate, true, true, false, {}, false, 0);
    assert(g0.acquired && g0.ticket.lane == 0);
    for (int i = 0; i < 2000 && gate.status().queued != 1; ++i)
        std::this_thread::sleep_for(1ms);
    assert(gate.status().queued == 1);
    e.select_lane(0);
    d1 = ds41::prefill_forward_decide(&coord, e, &g0, req[0], true,
                                      ds41::PrefillPairReason::DISABLED,
                                      [&] { return e.solo(req[0]); }, log);
    g0.result = Gate::Result::Done;
    tb.join();
    assert(d1.ok && d2.ok);

    assert(e.pair_calls == 1);
    assert(e.last_pair_lanes[0] == 0 && e.last_pair_lanes[1] == 1);
    assert(coord.paired_count() == 1 && coord.solo_count() == 0 && !coord.waiting());
    assert(d1.forwarded_pair && d2.forwarded_pair);
    assert(d1.logged != d2.logged);
    if (row_packed) {
        assert(e.solo_calls == 0);
        assert(coord.fallback_count() == 0);
        assert(d1.row_packed && d2.row_packed);
    } else {
        assert(coord.fallback_count() == 1);
        assert(!d1.row_packed && !d2.row_packed);
    }

    for (int lane = 0; lane < 2; ++lane) {
        SyntheticPrefill one;
        one.row_packed = row_packed;
        const int32_t want = one.solo(req[lane]);
        const int32_t got = lane == 0 ? d1.next_tok : d2.next_tok;
        assert(got == want);
        assert(one.acc[lane] == e.acc[lane]);
        assert(one.kv[lane] == e.kv[lane]);
    }

    char first[512];
    int lines = 0;
    capture_pfpair(log, first, sizeof first, lines);
    std::fclose(log);
    assert(lines == 1);
    char expect[192];
    std::snprintf(expect, sizeof expect,
                  "[pfpair] fwd=1 %s reason=%s lanes=0,1 rows=%u,%u elapsed_us=",
                  row_packed ? "packed" : "fallback",
                  row_packed ? "NONE" : "DISABLED",
                  uint32_t(kChunk[0][0].size()), uint32_t(kChunk[1][0].size()));
    assert(std::strstr(first, expect) == first);
    if (row_packed) assert(std::strstr(first, "packed reason=NONE") != nullptr);
}

static void test_gate_single_solo() {
    SyntheticPrefill e;
    Gate gate(12s, 120s, 10s, 15.0, 5.0, 2, true);
    ds41::PrefillPairCoordinator coord;
    FILE* log = std::tmpfile();
    assert(log);
    Guard g(gate, true, true, false, {}, false, 0);
    assert(g.acquired && g.ticket.lane == 0);
    e.select_lane(0);
    ds41::PrefillPairRequest req;
    req.lane = 0;
    req.tokens = kChunk[0][0].data();
    req.count = uint32_t(kChunk[0][0].size());
    req.start_pos = kPos[0][0];
    req.run_key = 0xABCDEFull;
    const auto t0 = std::chrono::steady_clock::now();
    auto d = ds41::prefill_forward_decide(&coord, e, &g, req, true,
                                          ds41::PrefillPairReason::DISABLED,
                                          [&] { return e.solo(req); }, log);
    const double wall_us = std::chrono::duration<double, std::micro>(
                               std::chrono::steady_clock::now() - t0).count();
    assert(d.ok && !d.forwarded_pair && !d.row_packed && d.logged);
    assert(d.reason == ds41::PrefillPairReason::NO_PEER_RESIDENT);
    assert(d.waited_us == 0 && wall_us < 10000.0);
    assert(e.pair_calls == 0 && e.solo_calls == 1);
    assert(coord.paired_count() == 0 && coord.solo_count() == 1 && !coord.waiting());
    g.result = Gate::Result::Done;

    char first[512];
    int lines = 0;
    capture_pfpair(log, first, sizeof first, lines);
    std::fclose(log);
    assert(lines == 1);
    char expect[192];
    std::snprintf(expect, sizeof expect,
                  "[pfpair] fwd=1 fallback reason=NO_PEER_RESIDENT lanes=0,-1 rows=%u,0 elapsed_us=",
                  uint32_t(kChunk[0][0].size()));
    assert(std::strstr(first, expect) == first);
    assert(std::strstr(first, " waited_us=0\n") != nullptr);
}

static unsigned long long pfpair_waited_us(const char* line) {
    const char* w = std::strstr(line, " waited_us=");
    assert(w);
    return std::strtoull(w + std::strlen(" waited_us="), nullptr, 10);
}

// (a) Two requests arriving ~10 ms apart: the first lane is still preparing
// when the second queues at the gate; co-admission packs both within the
// bounded wait and the packed line records the positive hold.
static void test_gate_bounded_wait_pair() {
    SyntheticPrefill e;
    Gate gate(12s, 120s, 10s, 15.0, 5.0, 2, true);
    ds41::PrefillPairCoordinator coord;
    FILE* log = std::tmpfile();
    assert(log);
    ds41::PrefillPairRequest req[2];
    for (int lane = 0; lane < 2; ++lane) {
        req[lane].lane = lane;
        req[lane].tokens = kChunk[lane][0].data();
        req[lane].count = uint32_t(kChunk[lane][0].size());
        req[lane].start_pos = kPos[lane][0];
        req[lane].seed_mtp = false;
        req[lane].ced_mode = 0;
        req[lane].run_key = 0xABCDEFull;
    }
    ds41::PrefillForwardDecision d0{}, d1{};
    std::thread tb([&] {
        std::this_thread::sleep_for(10ms);
        Guard g(gate, true, true, false, {}, false, 0);
        assert(g.acquired && g.ticket.lane == 1);
        e.select_lane(1);
        std::this_thread::sleep_for(4ms);
        d1 = ds41::prefill_forward_decide(&coord, e, &g, req[1], true,
                                          ds41::PrefillPairReason::DISABLED,
                                          [&] { return e.solo(req[1]); }, log);
        g.result = Gate::Result::Done;
    });
    Guard g0(gate, true, true, false, {}, false, 0);
    assert(g0.acquired && g0.ticket.lane == 0);
    std::this_thread::sleep_for(12ms);
    assert(gate.status().queued == 1);
    e.select_lane(0);
    d0 = ds41::prefill_forward_decide(&coord, e, &g0, req[0], true,
                                      ds41::PrefillPairReason::DISABLED,
                                      [&] { return e.solo(req[0]); }, log);
    g0.result = Gate::Result::Done;
    tb.join();
    assert(d0.ok && d1.ok);
    assert(e.pair_calls == 1);
    assert(e.last_pair_lanes[0] == 0 && e.last_pair_lanes[1] == 1);
    assert(coord.paired_count() == 1 && coord.solo_count() == 0 && !coord.waiting());
    assert(d0.forwarded_pair && d1.forwarded_pair);
    assert(d0.logged != d1.logged);
    for (int lane = 0; lane < 2; ++lane) {
        SyntheticPrefill one;
        const int32_t want = one.solo(req[lane]);
        const int32_t got = lane == 0 ? d0.next_tok : d1.next_tok;
        assert(got == want);
        assert(one.acc[lane] == e.acc[lane]);
        assert(one.kv[lane] == e.kv[lane]);
    }
    char first[512];
    int lines = 0;
    capture_pfpair(log, first, sizeof first, lines);
    std::fclose(log);
    assert(lines == 1);
    assert(std::strstr(first, "[pfpair] fwd=1 packed reason=NONE lanes=0,1 rows=5,3") ==
           first);
    const unsigned long long waited = pfpair_waited_us(first);
    assert(waited > 0);
    assert(waited <= uint64_t(ds41::prefill_pair_peer_wait_ms) * 1000 + 1000);
}

// (b) A request arriving 60 ms later: the first runs solo immediately, the
// wait is not extended past the 20 ms bound, and the second runs solo too.
static void test_gate_bounded_wait_late() {
    SyntheticPrefill e;
    Gate gate(12s, 120s, 10s, 15.0, 5.0, 2, true);
    ds41::PrefillPairCoordinator coord;
    FILE* log = std::tmpfile();
    assert(log);
    ds41::PrefillPairRequest req[2];
    for (int lane = 0; lane < 2; ++lane) {
        req[lane].lane = lane;
        req[lane].tokens = kChunk[lane][0].data();
        req[lane].count = uint32_t(kChunk[lane][0].size());
        req[lane].start_pos = kPos[lane][0];
        req[lane].seed_mtp = false;
        req[lane].ced_mode = 0;
        req[lane].run_key = 0xABCDEFull;
    }
    ds41::PrefillForwardDecision d0{}, d1{};
    std::thread tb([&] {
        std::this_thread::sleep_for(60ms);
        Guard g(gate, true, true, false, {}, false, 0);
        assert(g.acquired);
        ds41::PrefillPairRequest q = req[0];
        q.lane = g.ticket.lane;
        q.tokens = kChunk[q.lane][0].data();
        q.count = uint32_t(kChunk[q.lane][0].size());
        e.select_lane(uint32_t(q.lane));
        d1 = ds41::prefill_forward_decide(&coord, e, &g, q, true,
                                          ds41::PrefillPairReason::DISABLED,
                                          [&] { return e.solo(q); }, log);
        g.result = Gate::Result::Done;
    });
    double wall_us = 0.0;
    {
        Guard g0(gate, true, true, false, {}, false, 0);
        assert(g0.acquired && g0.ticket.lane == 0);
        e.select_lane(0);
        const auto t0 = std::chrono::steady_clock::now();
        d0 = ds41::prefill_forward_decide(&coord, e, &g0, req[0], true,
                                          ds41::PrefillPairReason::DISABLED,
                                          [&] { return e.solo(req[0]); }, log);
        wall_us = std::chrono::duration<double, std::micro>(
                      std::chrono::steady_clock::now() - t0).count();
        g0.result = Gate::Result::Done;
    }
    tb.join();
    assert(d0.ok && d1.ok);
    assert(d0.reason == ds41::PrefillPairReason::NO_PEER_RESIDENT);
    assert(d1.reason == ds41::PrefillPairReason::NO_PEER_RESIDENT);
    assert(d0.waited_us == 0);
    assert(d0.waited_us <= uint64_t(ds41::prefill_pair_peer_wait_ms) * 1000);
    assert(wall_us < double(ds41::prefill_pair_peer_wait_ms) * 1000.0);
    assert(e.pair_calls == 0 && coord.paired_count() == 0);
    assert(coord.solo_count() == 2);

    char first[512];
    int lines = 0;
    capture_pfpair(log, first, sizeof first, lines);
    std::fclose(log);
    assert(lines == 2);
    char expect[192];
    std::snprintf(expect, sizeof expect,
                  "[pfpair] fwd=1 fallback reason=NO_PEER_RESIDENT lanes=0,-1 rows=%u,0 elapsed_us=",
                  uint32_t(kChunk[0][0].size()));
    assert(std::strstr(first, expect) == first);
    assert(pfpair_waited_us(first) == 0);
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


// ============================================================================
// Descriptor parity gate (synthetic, no model / no GPU arithmetic).
//
// Mirrors the row-packed prefill layout used by DS41Engine::forward() with
// --batch-prefill 2: two lane states, per-row RowDesc descriptors from
// PrefillPairPlan (the exact buffers handed to the Metal kernels), per-lane
// KV/window/compressor/indexer state, CED tail compaction, per-lane Engram
// rows/live tokens and per-lane MTP seeding. Batched execution is compared
// against two independent solo prefills. All arithmetic is integer/wrapping
// and deterministic, so parity is exact (no tolerance).
// ============================================================================

struct ModelState {
    std::map<uint32_t, uint32_t> hidden;          // final layer hidden per position
    std::map<uint32_t, uint32_t> comp_kv[2];      // context 0=r2, 1=r1
    std::map<uint32_t, uint32_t> idx_k[2];
    std::map<uint32_t, uint32_t> ring[5];         // per pseudo-layer ring slot -> value
    std::vector<int32_t> live;
    std::vector<int32_t> seq;
    std::map<uint32_t, uint32_t> engram[2];       // layer slot 0/1 -> position -> row value
    std::map<uint32_t, uint32_t> mtp[3];          // ring slot -> value
    uint32_t r2_kv_state = 0x1234567u;
    uint32_t r2_sc_state = 0x89abcdeu;
    bool projected = false;

    bool operator==(const ModelState& o) const {
        if (hidden != o.hidden || live != o.live || seq != o.seq ||
            r2_kv_state != o.r2_kv_state || r2_sc_state != o.r2_sc_state ||
            projected != o.projected) return false;
        for (int i = 0; i < 2; ++i)
            if (comp_kv[i] != o.comp_kv[i] || idx_k[i] != o.idx_k[i] || engram[i] != o.engram[i]) return false;
        for (int i = 0; i < 5; ++i) if (ring[i] != o.ring[i]) return false;
        for (int i = 0; i < 3; ++i) if (mtp[i] != o.mtp[i]) return false;
        return true;
    }
};

static uint32_t mmix(uint32_t a, uint32_t b, uint32_t c = 0u, uint32_t d = 0u) {
    uint64_t x = uint64_t(a) * 0x9E3779B185EBCA87ull;
    x ^= uint64_t(b) + 0xC2B2AE3D27D4EB4Full + (x << 6) + (x >> 2);
    x ^= uint64_t(c) + 0x165667B19E3779F9ull + (x << 6) + (x >> 2);
    x ^= uint64_t(d) + 0x85EBCA77C2B2AE63ull + (x << 6) + (x >> 2);
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33;
    return uint32_t(x ^ (x >> 32));
}

struct ModelRow {
    uint32_t lane, pos, r, lane_rows, lane_start, win_buf_base, win_start_pos, kv_out_row, ring_write;
};

static std::vector<ModelRow> solo_rows(uint32_t rows, uint32_t start, bool tail_phase) {
    std::vector<ModelRow> v(rows);
    const uint32_t prefix = tail_phase ? 0u : std::min(start, 128u);
    const uint32_t win_start = tail_phase ? start : (start - prefix);
    for (uint32_t r = 0; r < rows; ++r) {
        ModelRow& d = v[r];
        d.lane = 0;
        d.pos = start + r;
        d.r = r;
        d.lane_rows = rows;
        d.lane_start = start;
        d.win_buf_base = 0;
        d.win_start_pos = win_start;
        d.kv_out_row = prefix + r;
        d.ring_write = (r >= ((rows > 128u) ? (rows - 128u) : 0u)) ? 1u : 0u;
    }
    return v;
}

static std::vector<ModelRow> plan_rows(const ds41::PrefillRowDesc* src, uint32_t n) {
    std::vector<ModelRow> v(n);
    for (uint32_t i = 0; i < n; ++i) {
        v[i] = {src[i].lane, src[i].pos, src[i].r, src[i].lane_rows, src[i].lane_start,
                src[i].win_buf_base, src[i].win_start_pos, src[i].kv_out_row, src[i].ring_write};
    }
    return v;
}

static void model_engram(ModelState* st, uint32_t lane, const int32_t* toks, uint32_t count, uint32_t start) {
    ModelState& s = st[lane];
    if (s.seq.size() < size_t(start) + count) s.seq.resize(size_t(start) + count, 2);
    for (uint32_t i = 0; i < count; ++i) s.seq[start + i] = toks[i];
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t pos = start + i;
        for (int slot = 0; slot < 2; ++slot) {
            uint32_t v = mmix(uint32_t(toks[i]), pos, uint32_t(slot), 0xE17u);
            for (uint32_t sh = 1; sh <= 3; ++sh) {
                const uint32_t t = (pos >= sh) ? uint32_t(s.seq[pos - sh]) : 2u;
                v = mmix(v, t, sh, uint32_t(slot));
            }
            s.engram[slot][pos] = v;
        }
    }
    if (s.live.size() < size_t(start) + count) s.live.resize(size_t(start) + count, 0);
    for (uint32_t i = 0; i < count; ++i) s.live[start + i] = toks[i];
    if (s.live.size() > size_t(start) + count) s.live.resize(size_t(start) + count);
}

static uint32_t comp_context_read(const ModelState& st, int ctx, uint32_t ratio, uint32_t pos,
                                  uint32_t comp_len, uint32_t topk) {
    const uint32_t n = std::min((pos + 1u) / ratio, comp_len);
    if (n == 0u || topk == 0u) return 0x1111u;
    std::vector<uint32_t> idx;
    if (n <= topk) {
        idx.resize(n);
        for (uint32_t i = 0; i < n; ++i) idx[i] = i;
    } else {
        std::vector<uint32_t> cand(n);
        for (uint32_t i = 0; i < n; ++i) cand[i] = i;
        std::sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) {
            auto ka = st.idx_k[ctx].find(a), kb = st.idx_k[ctx].find(b);
            uint32_t va = (ka == st.idx_k[ctx].end()) ? 0u : ka->second;
            uint32_t vb = (kb == st.idx_k[ctx].end()) ? 0u : kb->second;
            if (va != vb) return va > vb;
            return a < b;
        });
        idx.assign(cand.begin(), cand.begin() + topk);
        std::sort(idx.begin(), idx.end());
    }
    uint32_t acc = 0x2222u;
    for (uint32_t i : idx) {
        auto it = st.comp_kv[ctx].find(i);
        const uint32_t v = (it == st.comp_kv[ctx].end()) ? 0u : it->second;
        acc = mmix(acc, v, i, uint32_t(ctx));
    }
    return acc;
}

// Runs one pseudo-layer over contexts (either one lane [solo] or both lanes
// [paired row plan]). st points to the two lane states; solo uses st[0].
static void model_attention_layer(ModelState* st, const std::vector<ModelRow>& rows,
                                  const std::vector<uint32_t>& h_in, uint32_t layer,
                                  uint32_t ratio, int comp_ctx, uint32_t topk_max,
                                  bool final_layer, std::vector<uint32_t>& h_out,
                                  const std::vector<int32_t>& tok) {
    const uint32_t nr = uint32_t(rows.size());
    std::vector<uint32_t> kn(nr);
    for (uint32_t i = 0; i < nr; ++i) {
        const ModelRow& d = rows[i];
        kn[i] = mmix(h_in[i], d.pos, layer, 0x99u);
    }
    uint32_t win_size = 0;
    for (const auto& d : rows) win_size = std::max(win_size, d.kv_out_row + 1u);
    std::vector<uint32_t> winbuf(win_size, 0u);
    // Copy each lane's old ring prefix into the unified window buffer.
    for (uint32_t l = 0; l < 2u; ++l) {
        const ModelRow* first = nullptr;
        for (const auto& d : rows) if (d.lane == l) { first = &d; break; }
        if (!first) continue;
        const uint32_t prefix_cnt = first->lane_start - first->win_start_pos;
        for (uint32_t k = 0; k < prefix_cnt; ++k) {
            const uint32_t p = first->win_start_pos + k;
            auto it = st[l].ring[layer].find(p & 255u);
            winbuf[first->win_buf_base + k] = (it == st[l].ring[layer].end()) ? 0u : it->second;
        }
    }
    // Current chunk normalized keys -> window buffer + gated ring write.
    for (uint32_t i = 0; i < nr; ++i) {
        const ModelRow& d = rows[i];
        winbuf[d.kv_out_row] = kn[i];
        if (d.ring_write) st[d.lane].ring[layer][d.pos & 255u] = kn[i];
    }
    h_out.resize(nr);
    for (uint32_t i = 0; i < nr; ++i) {
        const ModelRow& d = rows[i];
        const uint32_t cur = d.pos;
        uint32_t win_start = (cur + 1u > 128u) ? (cur + 1u - 128u) : 0u;
        win_start = std::max(win_start, d.win_start_pos);
        uint32_t acc = 0xCAFEu;
        for (uint32_t p = win_start; p <= cur; ++p) {
            const uint32_t slot = p - d.win_start_pos + d.win_buf_base;
            acc = mmix(acc, winbuf[slot], p, layer);
        }
        if (ratio > 0u && topk_max > 0u) {
            const uint32_t comp_len = (d.lane_start + d.lane_rows) / ratio;
            const uint32_t topk_row = std::min(topk_max, comp_len);
            const uint32_t cval = comp_context_read(st[d.lane], comp_ctx, ratio, cur, comp_len, topk_row);
            acc = mmix(acc, cval, cur, 0xC0u);
        }
        h_out[i] = mmix(acc, h_in[i], layer, 0u);
    }
    if (final_layer) {
        for (uint32_t i = 0; i < nr; ++i) st[rows[i].lane].hidden[rows[i].pos] = h_out[i];
    }
}

static void model_comp_r2(ModelState* st, const std::vector<ModelRow>& full_rows,
                          const std::vector<uint32_t>& h_full,
                          const std::vector<ModelRow>& comp_rows,
                          const uint32_t lane_rows[2], const uint32_t lane_start[2]) {
    const uint32_t nr = uint32_t(full_rows.size());
    std::vector<uint32_t> rawk(nr), rawg(nr), latent(nr);
    for (uint32_t i = 0; i < nr; ++i) {
        latent[i] = mmix(h_full[i], full_rows[i].pos, 1u, 0x44u);
        rawk[i] = mmix(latent[i], 1u, 0x51u);
        rawg[i] = mmix(latent[i], 1u, 0x52u);
    }
    for (const auto& d : comp_rows) {
        const uint32_t lane = d.lane, start = lane_start[lane];
        const uint32_t row_base = d.win_buf_base;
        const uint32_t out_local = d.r;
        const uint32_t p1 = (start / 2u + out_local) * 2u + 1u;
        const uint32_t p0 = p1 - 1u;
        uint32_t k0, g0;
        if (p0 >= start) {
            const uint32_t r0 = row_base + (p0 - start);
            k0 = rawk[r0]; g0 = rawg[r0];
        } else {
            k0 = st[lane].r2_kv_state; g0 = st[lane].r2_sc_state;
        }
        const uint32_t r1 = row_base + (p1 - start);
        const uint32_t k1 = rawk[r1], g1 = rawg[r1];
        const uint32_t t = start / 2u + out_local;
        const uint32_t pooled = mmix(mmix(k0, g0, t, 0u), mmix(k1, g1, t, 1u), t, 0x55u);
        st[lane].comp_kv[0][t] = mmix(pooled, 0u, 0x61u);
        st[lane].idx_k[0][t] = mmix(pooled, 0u, 0x62u);
    }
    // Save odd trailing row per lane for the next chunk's first pair.
    (void)lane_rows;
    for (uint32_t l = 0; l < 2u; ++l) {
        if (((lane_start[l] + lane_rows[l]) & 1u) == 0u || lane_rows[l] == 0u) continue;
        const uint32_t base = (l == 0u) ? 0u : lane_rows[0];
        st[l].r2_kv_state = rawk[base + lane_rows[l] - 1u];
        st[l].r2_sc_state = rawg[base + lane_rows[l] - 1u];
    }
}

static void model_comp_r1(ModelState* st, const std::vector<ModelRow>& full_rows,
                          const std::vector<uint32_t>& h_full) {
    for (uint32_t i = 0; i < full_rows.size(); ++i) {
        const ModelRow& d = full_rows[i];
        const uint32_t latent = mmix(h_full[i], d.pos, 2u, 0x44u);
        const uint32_t raw = mmix(latent, 2u, 0x51u);
        const uint32_t norm = mmix(raw, 2u, 0x53u);
        st[d.lane].idx_k[1][d.pos] = mmix(norm, 0x62u);
        st[d.lane].comp_kv[1][d.pos] = mmix(norm, 0x61u);
    }
}

static void model_mtp_seed(ModelState* st, uint32_t lane, const std::vector<ModelRow>& active_rows,
                           const std::vector<uint32_t>& h_active) {
    for (int s = 0; s < 3; ++s) {
        for (uint32_t i = 0; i < active_rows.size(); ++i) {
            const ModelRow& d = active_rows[i];
            if (d.lane != lane) continue;
            const uint32_t v = mmix(h_active[i], uint32_t(s), 0x77u);
            st[lane].mtp[s][d.pos & 255u] = v;
        }
    }
}

static int32_t model_last_token(const ModelState& st, uint32_t start, uint32_t rows) {
    const uint32_t last_pos = start + rows - 1u;
    auto it = st.hidden.find(last_pos);
    const uint32_t v = (it == st.hidden.end()) ? 0u : it->second;
    return int32_t(mmix(v, last_pos, 0xA1u));
}

// One chunk run as a standalone lane (solo reference).
static int32_t model_run_solo(ModelState& st, const std::vector<int32_t>& toks,
                              uint32_t start, uint32_t eff_ced, bool seed_mtp) {
    ModelState* lanes[2] = {&st, nullptr};
    (void)lanes;
    const uint32_t M = uint32_t(toks.size());
    model_engram(&st, 0, toks.data(), M, start);
    // Pre-CED layers 0 (ratio 0) and 1 (ratio 2).
    std::vector<ModelRow> full = solo_rows(M, start, false);
    std::vector<uint32_t> h(M);
    for (uint32_t r = 0; r < M; ++r) h[r] = mmix(uint32_t(toks[r]), start + r, 0u, 0xE11u);
    {
        std::vector<uint32_t> nh;
        model_attention_layer(&st, full, h, 0u, 0u, 0, 0u, false, nh, toks);
        h.swap(nh);
    }
    {
        std::vector<ModelRow> comp;
        ModelState* stp = &st;
        const uint32_t n0 = (start + M) / 2u - start / 2u;
        comp.resize(n0);
        for (uint32_t r = 0; r < n0; ++r) {
            comp[r] = {0u, start, r, M, start, 0u, 0u, 0u, 0u};
        }
        uint32_t lr[2] = {M, 0u}, ls[2] = {start, 0u};
        model_comp_r2(stp, full, h, comp, lr, ls);
        const uint32_t comp_len = (start + M) / 2u;
        const uint32_t topk = std::min(512u, comp_len);
        std::vector<uint32_t> nh;
        model_attention_layer(&st, full, h, 1u, 2u, 0, topk, false, nh, toks);
        h.swap(nh);
    }
    // CED layer 2 (ratio 1). Always precomputes compressed KV for full chunk.
    bool encoder_only = (eff_ced == 1u);
    uint32_t active_start = start, active_rows = M;
    std::vector<ModelRow> act = full;
    {
        model_comp_r1(&st, full, h);
        if (eff_ced == 2u) {
            const uint32_t tail = std::min(128u, M), skip = M - tail;
            std::vector<uint32_t> tail_h(tail);
            for (uint32_t r = 0; r < tail; ++r) tail_h[r] = h[skip + r];
            h.swap(tail_h);
            active_rows = tail;
            active_start = start + skip;
            act = solo_rows(active_rows, active_start, true);
        }
        if (!encoder_only) {
            const uint32_t comp_len = (active_start + active_rows) / 1u;
            const uint32_t topk = std::min(512u, comp_len);
            std::vector<uint32_t> nh;
            model_attention_layer(&st, act, h, 2u, 1u, 1, topk, false, nh, toks);
            h.swap(nh);
        }
    }
    if (encoder_only) return 0;
    for (uint32_t layer = 3; layer <= 4; ++layer) {
        const uint32_t comp_len = (active_start + active_rows) / 1u;
        const uint32_t topk = std::min(512u, comp_len);
        std::vector<uint32_t> nh;
        model_attention_layer(&st, act, h, layer, 1u, 1, topk, layer == 4u, nh, toks);
        h.swap(nh);
    }
    if (seed_mtp) model_mtp_seed(&st, 0, act, h);
    return model_last_token(st, active_start, active_rows);
}

// The same chunk executed as one row-packed paired forward using the shared
// PrefillPairPlan descriptors (exactly what the engine uploads to the GPU).
static void model_run_pair(ModelState st[2], const int32_t* toks[2], uint32_t counts[2],
                           uint32_t starts[2], uint32_t eff_ced, const bool seed[2],
                           int32_t next_out[2]) {
    const uint32_t M = counts[0] + counts[1];
    for (uint32_t l = 0; l < 2u; ++l) model_engram(st, l, toks[l], counts[l], starts[l]);
    std::vector<ds41::PrefillRowDesc> full_d(M), tail_d(M), comp_d(M);
    ds41::PrefillPairPlan plan;
    plan.fill(full_d.data(), tail_d.data(), comp_d.data(), counts, starts, eff_ced);
    std::vector<ModelRow> full = plan_rows(full_d.data(), M);
    std::vector<int32_t> all_toks(M);
    for (uint32_t i = 0; i < counts[0]; ++i) all_toks[i] = toks[0][i];
    for (uint32_t i = 0; i < counts[1]; ++i) all_toks[counts[0] + i] = toks[1][i];
    std::vector<uint32_t> h(M);
    for (uint32_t m = 0; m < M; ++m) h[m] = mmix(uint32_t(all_toks[m]), full[m].pos, 0u, 0xE11u);
    // Layer 0: ratio 0, both lanes' rows in one plan.
    {
        std::vector<uint32_t> nh;
        model_attention_layer(st, full, h, 0u, 0u, 0, 0u, false, nh, all_toks);
        h.swap(nh);
    }
    // Layer 1: ratio 2 kv source, compressor descriptor rows packed lanes.
    {
        const uint32_t comp_n = ((starts[0] + counts[0]) / 2u - starts[0] / 2u) +
                                ((starts[1] + counts[1]) / 2u - starts[1] / 2u);
        std::vector<ModelRow> comp = plan_rows(comp_d.data(), comp_n);
        model_comp_r2(st, full, h, comp, counts, starts);
        const uint32_t cmax = std::max((starts[0] + counts[0]) / 2u, (starts[1] + counts[1]) / 2u);
        const uint32_t topk = std::min(512u, cmax);
        std::vector<uint32_t> nh;
        model_attention_layer(st, full, h, 1u, 2u, 0, topk, false, nh, all_toks);
        h.swap(nh);
    }
    // Layer 2: ratio 1 (CED layer). Precompute for all full rows; compact tail.
    bool encoder_only = (eff_ced == 1u);
    uint32_t act_rows[2] = {counts[0], counts[1]};
    uint32_t act_start[2] = {starts[0], starts[1]};
    std::vector<ModelRow> act = full;
    {
        model_comp_r1(st, full, h);
        if (eff_ced == 2u) {
            const uint32_t t0 = std::min(128u, counts[0]), t1 = std::min(128u, counts[1]);
            const uint32_t s0 = counts[0] - t0, s1 = counts[1] - t1;
            std::vector<uint32_t> th(t0 + t1);
            for (uint32_t r = 0; r < t0; ++r) th[r] = h[s0 + r];
            for (uint32_t r = 0; r < t1; ++r) th[t0 + r] = h[counts[0] + s1 + r];
            h.swap(th);
            act_rows[0] = t0; act_rows[1] = t1;
            act_start[0] = starts[0] + s0; act_start[1] = starts[1] + s1;
            act = plan_rows(tail_d.data(), t0 + t1);
        }
        if (!encoder_only) {
            const uint32_t cmax = std::max(act_start[0] + act_rows[0], act_start[1] + act_rows[1]);
            const uint32_t topk = std::min(512u, cmax);
            std::vector<uint32_t> nh;
            model_attention_layer(st, act, h, 2u, 1u, 1, topk, false, nh, all_toks);
            h.swap(nh);
        }
    }
    if (encoder_only) {
        next_out[0] = next_out[1] = 0;
        return;
    }
    for (uint32_t layer = 3; layer <= 4; ++layer) {
        const uint32_t cmax = std::max(act_start[0] + act_rows[0], act_start[1] + act_rows[1]);
        const uint32_t topk = std::min(512u, cmax);
        std::vector<uint32_t> nh;
        model_attention_layer(st, act, h, layer, 1u, 1, topk, layer == 4u, nh, all_toks);
        h.swap(nh);
    }
    for (uint32_t l = 0; l < 2u; ++l) {
        if (seed[l]) model_mtp_seed(st, l, act, h);
        next_out[l] = model_last_token(st[l], act_start[l], act_rows[l]);
    }
}

static std::vector<int32_t> token_run(uint32_t seed, uint32_t n) {
    std::vector<int32_t> v(n);
    uint32_t x = seed;
    for (uint32_t i = 0; i < n; ++i) {
        x = mmix(x, i, seed);
        v[i] = int32_t(100u + (x % 120000u));
    }
    return v;
}

static void test_descriptor_parity() {
    auto run_case = [&](const char* name, uint32_t w0, uint32_t w1, uint32_t c0, uint32_t c1,
                        uint32_t eff_ced, bool seed0, bool seed1) {
        ModelState base[2];
        auto warm0 = token_run(0x1001u + c0, w0);
        auto warm1 = token_run(0x2002u + c1, w1);
        model_run_solo(base[0], warm0, 0, 0, false);
        model_run_solo(base[1], warm1, 0, 0, false);
        auto toks0 = token_run(0x3003u + c0 + eff_ced, c0);
        auto toks1 = token_run(0x4004u + c1 + eff_ced, c1);
        ModelState ref[2] = {base[0], base[1]};
        const int32_t want[2] = {
            model_run_solo(ref[0], toks0, w0, eff_ced, seed0),
            model_run_solo(ref[1], toks1, w1, eff_ced, seed1)
        };
        ModelState got[2] = {base[0], base[1]};
        const int32_t* pt[2] = {toks0.data(), toks1.data()};
        uint32_t counts[2] = {c0, c1}, starts[2] = {w0, w1};
        bool seeds[2] = {seed0, seed1};
        int32_t next[2] = {-1, -1};
        model_run_pair(got, pt, counts, starts, eff_ced, seeds, next);
        for (int l = 0; l < 2; ++l) {
            if (!(got[l] == ref[l])) {
                const ModelState& g = got[l]; const ModelState& r = ref[l];
                std::fprintf(stderr, "descriptor parity mismatch case=%s lane=%d hidden=%d live=%d seq=%d r2=%d/%d eng=%d/%d mtp=%d/%d\n",
                             name, l, int(g.hidden==r.hidden), int(g.live==r.live), int(g.seq==r.seq),
                             int(g.r2_kv_state==r.r2_kv_state), int(g.r2_sc_state==r.r2_sc_state),
                             int(g.engram[0]==r.engram[0]), int(g.engram[1]==r.engram[1]),
                             int(g.mtp[0]==r.mtp[0]), int(g.mtp[1]==r.mtp[1]));
                for (int c=0;c<2;c++) std::fprintf(stderr, " comp[%d]=%d idx[%d]=%d", c, int(g.comp_kv[c]==r.comp_kv[c]), c, int(g.idx_k[c]==r.idx_k[c]));
                for (int c=0;c<5;c++) std::fprintf(stderr, " ring[%d]=%d", c, int(g.ring[c]==r.ring[c]));
                std::fprintf(stderr, "\n");
                std::abort();
            }
            if (next[l] != want[l]) {
                std::fprintf(stderr, "descriptor next-token mismatch case=%s lane=%d got=%d want=%d\n",
                             name, l, next[l], want[l]);
                std::abort();
            }
        }
        std::printf("descriptor parity %s: exact (rows %u+%u, starts %u+%u, ced=%u, seed %d/%d)\n",
                    name, c0, c1, w0, w1, eff_ced, int(seed0), int(seed1));
    };
    run_case("ced0_diff_len_start", 140, 260, 30, 45, 0, true, false);
    run_case("ced2_diff_tail", 140, 260, 50, 300, 2, true, true);
    run_case("ced2_both_long", 33, 7, 170, 200, 2, false, true);
    run_case("ced1_encoder_only", 140, 260, 40, 150, 1, true, true);
    run_case("ced0_topk_over_512", 140, 260, 600, 530, 0, true, false);
}

static void test_pair_eligibility() {
    std::vector<int32_t> a(30, 1), b(40, 2);
    ds41::PrefillPairRequest x, y;
    x.lane = 0; y.lane = 1; x.tokens = a.data(); y.tokens = b.data();
    x.count = 30; y.count = 40; x.start_pos = 10; y.start_pos = 20;
    x.run_key = y.run_key = 7; x.ced_mode = y.ced_mode = 0;
    auto ok = ds41::prefill_row_packed_eligible(x, y, 8192, 131072);
    assert(ok.row_packed && !ok.fallback);
    // Short chunks keep the single-lane small-batch kernels.
    x.count = 12;
    auto short_e = ds41::prefill_row_packed_eligible(x, y, 8192, 131072);
    assert(!short_e.row_packed && std::strstr(short_e.fallback, "count <= 12"));
    x.count = 30;
    // Checkpoint threshold stays on the exact serial fallback.
    x.count = 4096;
    auto ckpt = ds41::prefill_row_packed_eligible(x, y, 8192, 131072);
    assert(!ckpt.row_packed && std::strstr(ckpt.fallback, "checkpoint"));
    x.count = 30;
    // Mixed CED modes, option hashes and combined scratch bound fall back.
    x.ced_mode = 2;
    auto mixed = ds41::prefill_row_packed_eligible(x, y, 8192, 131072);
    assert(!mixed.row_packed && std::strstr(mixed.fallback, "CED"));
    x.ced_mode = 0;
    x.run_key = 8;
    auto rk = ds41::prefill_row_packed_eligible(x, y, 8192, 131072);
    assert(!rk.row_packed && std::strstr(rk.fallback, "options"));
    x.run_key = 7;
    auto scratch = ds41::prefill_row_packed_eligible(x, y, 60, 131072);
    assert(!scratch.row_packed && std::strstr(scratch.fallback, "bounds"));
    // Invalid pair metadata is rejected as invalid before any execution.
    y.lane = 0;
    auto bad = ds41::prefill_row_packed_eligible(x, y, 8192, 131072);
    assert(!bad.row_packed && std::strstr(bad.fallback, "invalid"));
    // Closed-set [pfpair] reason code mapping for every engine blocker.
    using R = ds41::PrefillPairReason;
    assert(ds41::prefill_pair_reason_from_blocker(short_e.fallback) == R::COUNT_LE12);
    assert(ds41::prefill_pair_reason_from_blocker(ckpt.fallback) == R::COUNT_GT4095);
    assert(ds41::prefill_pair_reason_from_blocker(mixed.fallback) == R::CED_PHASE);
    assert(ds41::prefill_pair_reason_from_blocker(rk.fallback) == R::MIXED_MISMATCH);
    assert(ds41::prefill_pair_reason_from_blocker(scratch.fallback) == R::MIXED_MISMATCH);
    assert(ds41::prefill_pair_reason_from_blocker(bad.fallback) == R::MIXED_MISMATCH);
    assert(ds41::prefill_pair_reason_from_blocker("spare lane MTP state is not resident") == R::MTP_STATE);
    assert(ds41::prefill_pair_reason_from_blocker("spare lane KV state is not resident") == R::SPARE_STATE);
    assert(ds41::prefill_pair_reason_from_blocker("requests resolve to different effective CED modes") == R::CED_PHASE);
    assert(std::strcmp(ds41::prefill_pair_reason_code(R::NO_PEER_RESIDENT), "NO_PEER_RESIDENT") == 0);
    assert(std::strcmp(ds41::prefill_pair_reason_code(R::PEER_NOT_READY), "PEER_NOT_READY") == 0);
    assert(std::strcmp(ds41::prefill_pair_reason_code(R::NONE), "NONE") == 0);
}

static void test_production_blockers() {
    ds41::DS41Engine eng;
    auto blockers = eng.prefill_pair_blockers();
    assert(blockers.supported && blockers.reason);
    assert(std::strstr(blockers.reason, "row-packed") && std::strstr(blockers.reason, "fallback"));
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
        test_gate_coadmission(true);
        test_gate_coadmission(false);
        test_gate_bounded_wait_pair();
        test_gate_bounded_wait_late();
        test_gate_single_solo();
        test_flag_off();
        test_pair_eligibility();
        test_descriptor_parity();
        test_production_blockers();
        std::puts("Prefill pair verified: synthetic row-packed and serial-fallback paths match serial per-lane KV/output; descriptor plan parity exact; eligibility fallbacks and production blockers reported");
    }
    return 0;
}
