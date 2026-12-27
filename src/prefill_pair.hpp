#pragma once

// M1 prefill pairing (--batch-prefill 2).
//
// Two resident lanes alternate ownership through RequestGate. While both are
// in prefill, one lane can publish its next chunk, yield, and let the peer
// consume both chunks through DS41Engine::forward_prefill_pair(). Eligible
// pairs run both lanes' rows in one forward with per-row lane descriptors
// (attention, indexer/compressor, KV writes, Engram input, MTP seeding);
// ineligible pairs keep the exact solo-forward serial fallback. See
// docs/batch-prefill.md for the supported shapes and kernel list.

#include "request_gate.hpp"
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <optional>

namespace ds41 {

struct PrefillPairRequest {
    int32_t lane = -1;          // stable resident lane id: 0 or 1
    const int32_t* tokens = nullptr;
    uint32_t count = 0;
    uint32_t start_pos = 0;
    bool seed_mtp = false;
    int ced_mode = 0;
    // Hash of the per-request engine options that a solo forward would use.
    // Pairing is declined when two requests differ.
    uint64_t run_key = 0;
};

struct PrefillPairOutcome {
    bool ok[2] = {false, false};       // indexed by first/second argument
    int32_t next_tok[2] = {0, 0};
    double gpu_ms = 0;
    bool row_packed = false;           // true only when rows ran in one forward
    const char* blocker = nullptr;     // null when the row-packed path ran
};

// Per-row lane descriptor shared with shaders/ds41.metal RowDesc.
struct PrefillRowDesc {
    uint32_t lane, pos, r, lane_rows, lane_start, win_buf_base, win_start_pos, kv_out_row, ring_write;
};

// Builds the device row descriptors for a row-packed pair (full chunk phase,
// CED tail phase, and compressor r=2 outputs). Rows of each lane are
// contiguous, lane 0 first. All arithmetic is exact integer placement.
struct PrefillPairPlan {
    uint32_t rows_tail[2] = {0, 0};
    uint32_t start_tail[2] = {0, 0};

    void fill(PrefillRowDesc* full, PrefillRowDesc* tail, PrefillRowDesc* comp,
              const uint32_t rows[2], const uint32_t start[2], uint32_t eff_ced) {
        const uint32_t full_base[2] = {0u, rows[0]};
        for (uint32_t l = 0; l < 2u; ++l) {
            if (eff_ced == 2u) {
                rows_tail[l] = rows[l] < 128u ? rows[l] : 128u;
                start_tail[l] = start[l] + (rows[l] - rows_tail[l]);
            } else {
                rows_tail[l] = rows[l];
                start_tail[l] = start[l];
            }
        }
        if (full) {
            uint32_t base = 0u;
            for (uint32_t l = 0; l < 2u; ++l) {
                const uint32_t nr = rows[l], st = start[l];
                const uint32_t prefix = st < 128u ? st : 128u;
                const uint32_t wbase = base;
                const uint32_t wstart = st - prefix;
                const uint32_t wstart_ring = (nr > 128u) ? (nr - 128u) : 0u;
                for (uint32_t r = 0; r < nr; ++r) {
                    PrefillRowDesc& d = full[full_base[l] + r];
                    d.lane = l;
                    d.pos = st + r;
                    d.r = r;
                    d.lane_rows = nr;
                    d.lane_start = st;
                    d.win_buf_base = wbase;
                    d.win_start_pos = wstart;
                    d.kv_out_row = wbase + prefix + r;
                    d.ring_write = (r >= wstart_ring) ? 1u : 0u;
                }
                base += prefix + nr;
            }
        }
        if (tail && eff_ced == 2u) {
            uint32_t tbase = 0u;
            for (uint32_t l = 0; l < 2u; ++l) {
                const uint32_t nr = rows_tail[l], st = start_tail[l];
                for (uint32_t r = 0; r < nr; ++r) {
                    PrefillRowDesc& d = tail[tbase + r];
                    d.lane = l;
                    d.pos = st + r;
                    d.r = r;
                    d.lane_rows = nr;
                    d.lane_start = st;
                    d.win_buf_base = tbase;
                    d.win_start_pos = st;
                    d.kv_out_row = tbase + r;
                    d.ring_write = 1u;
                }
                tbase += nr;
            }
        }
        if (comp) {
            uint32_t cbase = 0u;
            for (uint32_t l = 0; l < 2u; ++l) {
                const uint32_t st = start[l], nr = rows[l];
                const uint32_t n = (st + nr) / 2u - st / 2u;
                for (uint32_t r = 0; r < n; ++r) {
                    PrefillRowDesc& d = comp[cbase + r];
                    d.lane = l;
                    d.pos = st;
                    d.r = r;
                    d.lane_rows = nr;
                    d.lane_start = st;
                    d.win_buf_base = full_base[l];
                    d.win_start_pos = 0u;
                    d.kv_out_row = 0u;
                    d.ring_write = 0u;
                }
                cbase += n;
            }
        }
    }
};

struct PrefillBlockers {
    bool supported = false;
    const char* reason = nullptr;
};

// Row-packed eligibility: true when forward_prefill_pair() runs both lanes'
// rows through one forward with the per-row lane descriptor. Everything else
// keeps the exact solo-forward serial fallback.
struct PrefillPairEligibility {
    bool row_packed = false;
    const char* fallback = nullptr;
};

inline PrefillPairEligibility prefill_row_packed_eligible(const PrefillPairRequest& a,
                                                          const PrefillPairRequest& b,
                                                          uint32_t max_chunk,
                                                          uint32_t max_seq_len) {
    PrefillPairEligibility e;
    if ((a.lane != 0 && a.lane != 1) || (b.lane != 0 && b.lane != 1) ||
        a.lane == b.lane || !a.tokens || !b.tokens || a.count == 0 || b.count == 0) {
        e.fallback = "invalid prefill pair request";
        return e;
    }
    if (a.count > max_chunk || b.count > max_chunk ||
        a.start_pos >= max_seq_len || b.start_pos >= max_seq_len ||
        a.count > max_seq_len - a.start_pos || b.count > max_seq_len - b.start_pos ||
        uint64_t(a.count) + b.count > max_chunk) {
        e.fallback = "pair exceeds chunk or sequence bounds";
        return e;
    }
    if (a.run_key != b.run_key) {
        e.fallback = "requests use different engine options";
        return e;
    }
    if (a.count <= 12u || b.count <= 12u) {
        e.fallback = "short chunks use the single-lane small-batch kernels (count <= 12)";
        return e;
    }
    if (a.count > 4095u || b.count > 4095u) {
        e.fallback = "chunk reaches the layer-8 encoder checkpoint threshold (count > 4095)";
        return e;
    }
    if (a.ced_mode != b.ced_mode) {
        e.fallback = "requests use different CED modes";
        return e;
    }
    e.row_packed = true;
    return e;
}

struct PrefillPairResult {
    enum Status { NotPaired, Done, Failed } status = NotPaired;
    int32_t next_tok = 0;
    double gpu_ms = 0;
    bool valid() const { return status != NotPaired; }
};

class PrefillPairCoordinator {
    struct Proposal {
        PrefillPairRequest req;
        PrefillPairResult result{};
        bool executed = false;
    };
    // Only the current RequestGate owner touches pending. RequestGate's mutex
    // orders the handoff between the two resident lanes.
    std::optional<Proposal> pending;
    std::atomic<uint64_t> paired_calls{0};
    std::atomic<uint64_t> fallbacks{0};
    std::atomic<uint64_t> declined{0};
    std::atomic<uint64_t> solo_chunks{0};

    template<class Engine>
    static bool handoff(Engine& eng, GateGuard& guard) {
        if (!guard.gate.pair_offer_prefill(guard.ticket)) return false;
        if (!eng.select_lane(uint32_t(guard.ticket.lane))) std::abort();
        return true;
    }

public:
    bool waiting() const { return pending.has_value(); }

    template<class Engine>
    PrefillPairResult begin(Engine& eng, GateGuard& guard, const PrefillPairRequest& req) {
        const auto& t = guard.ticket;
        if (eng.cfg.batch_prefill < 2u || !guard.acquired || t.lane < 0 || t.lane > 1 ||
            int32_t(req.lane) != t.lane || !req.tokens || req.count == 0)
            return {};

        // The peer published a chunk and yielded. Consume both chunks unless
        // their per-request engine options differ; mismatched options must run
        // on their own thread so configure()'s settings match.
        if (pending && !pending->executed && pending->req.lane != req.lane) {
            if (pending->req.run_key != req.run_key) {
                ++declined;
                return {};
            }
            PrefillPairOutcome out = eng.forward_prefill_pair(pending->req, req);
            pending->result.status = out.ok[0] ? PrefillPairResult::Done : PrefillPairResult::Failed;
            pending->result.next_tok = out.next_tok[0];
            pending->result.gpu_ms = out.gpu_ms;
            pending->executed = true;
            ++paired_calls;
            if (out.blocker) ++fallbacks;
            PrefillPairResult mine;
            mine.status = out.ok[1] ? PrefillPairResult::Done : PrefillPairResult::Failed;
            mine.next_tok = out.next_tok[1];
            mine.gpu_ms = out.gpu_ms;
            return mine;
        }
        // A peer's executed proposal is waiting for that peer to resume.
        if (pending && pending->req.lane != req.lane) {
            ++solo_chunks;
            return {};
        }
        // Our own proposal returned without a peer consuming it.
        if (pending) pending.reset();

        pending.emplace();
        pending->req = req;
        const bool offered = handoff(eng, guard);
        if (pending && pending->req.lane == req.lane) {
            const bool executed = pending->executed;
            PrefillPairResult result = pending->result;
            pending.reset();
            if (executed) return result;
            if (offered) ++declined;
        }
        ++solo_chunks;
        return {};
    }

    uint64_t paired_count() const { return paired_calls.load(std::memory_order_relaxed); }
    uint64_t fallback_count() const { return fallbacks.load(std::memory_order_relaxed); }
    uint64_t declined_count() const { return declined.load(std::memory_order_relaxed); }
    uint64_t solo_count() const { return solo_chunks.load(std::memory_order_relaxed); }
};

} // namespace ds41
