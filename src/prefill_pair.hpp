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
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <optional>
#include <thread>
#include <utility>

namespace ds41 {

// Bounded hold for a prefill peer under --batch-prefill 2. When a forward
// would fall back because an admitted peer is not ready, or a compatible
// queued request has not been admitted yet, the lane waits at most this long
// in short slices, re-checking the gate and re-deciding. Solo requests (no
// admitted/queued peer) never wait.
inline constexpr uint32_t prefill_pair_peer_wait_ms = 20;
inline constexpr auto prefill_pair_peer_wait_slice = std::chrono::microseconds(250);

// Closed set of [pfpair] reason codes. NONE is only used by a packed forward;
// every fallback carries exactly one of these codes.
enum class PrefillPairReason : uint8_t {
    NONE,
    NO_PEER_RESIDENT,
    PEER_NOT_READY,
    COUNT_LE12,
    COUNT_GT4095,
    MIXED_MISMATCH,
    MTP_STATE,
    CED_PHASE,
    DISABLED,
    SPARE_STATE,
};

inline const char* prefill_pair_reason_code(PrefillPairReason r) {
    switch (r) {
        case PrefillPairReason::NONE: return "NONE";
        case PrefillPairReason::NO_PEER_RESIDENT: return "NO_PEER_RESIDENT";
        case PrefillPairReason::PEER_NOT_READY: return "PEER_NOT_READY";
        case PrefillPairReason::COUNT_LE12: return "COUNT_LE12";
        case PrefillPairReason::COUNT_GT4095: return "COUNT_GT4095";
        case PrefillPairReason::MIXED_MISMATCH: return "MIXED_MISMATCH";
        case PrefillPairReason::MTP_STATE: return "MTP_STATE";
        case PrefillPairReason::CED_PHASE: return "CED_PHASE";
        case PrefillPairReason::DISABLED: return "DISABLED";
        case PrefillPairReason::SPARE_STATE: return "SPARE_STATE";
    }
    return "DISABLED";
}

inline PrefillPairReason prefill_pair_reason_from_blocker(const char* blocker) {
    if (!blocker || !*blocker) return PrefillPairReason::DISABLED;
    if (std::strstr(blocker, "count <= 12")) return PrefillPairReason::COUNT_LE12;
    if (std::strstr(blocker, "count > 4095") || std::strstr(blocker, "checkpoint threshold"))
        return PrefillPairReason::COUNT_GT4095;
    if (std::strstr(blocker, "CED")) return PrefillPairReason::CED_PHASE;
    if (std::strstr(blocker, "MTP state")) return PrefillPairReason::MTP_STATE;
    if (std::strstr(blocker, "spare lane KV")) return PrefillPairReason::SPARE_STATE;
    if (std::strstr(blocker, "engine options") || std::strstr(blocker, "bounds") ||
        std::strstr(blocker, "invalid prefill pair"))
        return PrefillPairReason::MIXED_MISMATCH;
    return PrefillPairReason::DISABLED;
}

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
    bool row_packed = false;
    // True only on the caller that actually ran forward_prefill_pair(); the
    // proposer resumed with the stored outcome returns false so the single
    // [pfpair] line is emitted once per pair forward.
    bool forwarded = false;
    PrefillPairReason reason = PrefillPairReason::DISABLED;
    int peer_lane = -1;
    uint32_t peer_rows = 0;
    uint64_t waited_us = 0;        // bounded hold before this pair executed
    bool declined = false;         // offered to a peer but not consumed
    bool valid() const { return status != NotPaired; }
};

class PrefillPairCoordinator {
    struct Proposal {
        PrefillPairRequest req;
        PrefillPairResult result{};
        PrefillPairReason reject = PrefillPairReason::NONE;
        bool executed = false;
        uint64_t wait_base_us = 0;
        std::chrono::steady_clock::time_point t0{};
    };
    // Only the current RequestGate owner touches pending. RequestGate's mutex
    // orders the handoff between the two resident lanes.
    std::optional<Proposal> pending;
    std::atomic<uint64_t> paired_calls{0};
    std::atomic<uint64_t> fallbacks{0};
    std::atomic<uint64_t> declined{0};
    std::atomic<uint64_t> solo_chunks{0};
    std::atomic<uint64_t> fwd_seq{0};

    static PrefillPairReason reason_from_offer(RequestGate::PrefillOffer offer) {
        switch (offer) {
            case RequestGate::PrefillOffer::Offered: return PrefillPairReason::NONE;
            case RequestGate::PrefillOffer::NoPeer: return PrefillPairReason::NO_PEER_RESIDENT;
            case RequestGate::PrefillOffer::PeerNotReady: return PrefillPairReason::PEER_NOT_READY;
            case RequestGate::PrefillOffer::Mismatch: return PrefillPairReason::MIXED_MISMATCH;
            case RequestGate::PrefillOffer::Disabled: return PrefillPairReason::DISABLED;
        }
        return PrefillPairReason::DISABLED;
    }

    template<class Engine>
    static bool handoff(Engine& eng, GateGuard& guard, PrefillPairReason& reason) {
        const auto offer = guard.gate.pair_offer_prefill(guard.ticket);
        if (offer != RequestGate::PrefillOffer::Offered) {
            reason = reason_from_offer(offer);
            return false;
        }
        if (!eng.select_lane(uint32_t(guard.ticket.lane))) std::abort();
        reason = PrefillPairReason::NONE;
        return true;
    }

public:
    bool waiting() const { return pending.has_value(); }
    uint64_t next_forward_index() {
        return fwd_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    }

    template<class Engine>
    PrefillPairResult begin(Engine& eng, GateGuard& guard, const PrefillPairRequest& req,
                            uint64_t prior_wait_us = 0, bool account = true) {
        PrefillPairResult none;
        const auto& t = guard.ticket;
        if (eng.cfg.batch_prefill < 2u || !guard.acquired || t.lane < 0 || t.lane > 1 ||
            int32_t(req.lane) != t.lane || !req.tokens || req.count == 0) {
            none.reason = PrefillPairReason::DISABLED;
            return none;
        }

        // The peer published a chunk and yielded. Consume both chunks unless
        // their per-request engine options differ; mismatched options must run
        // on their own thread so configure()'s settings match.
        if (pending && !pending->executed && pending->req.lane != req.lane) {
            if (pending->req.run_key != req.run_key) {
                if (account) ++declined;
                pending->reject = PrefillPairReason::MIXED_MISMATCH;
                none.reason = PrefillPairReason::MIXED_MISMATCH;
                none.declined = true;
                return none;
            }
            const double waited_now = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - pending->t0).count();
            const uint64_t waited = pending->wait_base_us +
                uint64_t(waited_now < 0.0 ? 0.0 : waited_now + 0.5);
            PrefillPairOutcome out = eng.forward_prefill_pair(pending->req, req);
            const PrefillPairReason reason = out.row_packed
                ? PrefillPairReason::NONE
                : prefill_pair_reason_from_blocker(out.blocker);
            pending->result.status = out.ok[0] ? PrefillPairResult::Done
                                               : PrefillPairResult::Failed;
            pending->result.next_tok = out.next_tok[0];
            pending->result.gpu_ms = out.gpu_ms;
            pending->result.row_packed = out.row_packed;
            pending->result.forwarded = false;
            pending->result.reason = reason;
            pending->result.peer_lane = req.lane;
            pending->result.peer_rows = req.count;
            pending->result.waited_us = waited;
            pending->executed = true;
            ++paired_calls;
            if (out.blocker) ++fallbacks;
            PrefillPairResult mine;
            mine.status = out.ok[1] ? PrefillPairResult::Done : PrefillPairResult::Failed;
            mine.next_tok = out.next_tok[1];
            mine.gpu_ms = out.gpu_ms;
            mine.row_packed = out.row_packed;
            mine.forwarded = true;
            mine.reason = reason;
            mine.peer_lane = pending->req.lane;
            mine.peer_rows = pending->req.count;
            mine.waited_us = waited;
            return mine;
        }
        // A peer's executed proposal is waiting for that peer to resume.
        if (pending && pending->req.lane != req.lane) {
            if (account) ++solo_chunks;
            none.reason = PrefillPairReason::PEER_NOT_READY;
            return none;
        }
        // Our own proposal returned without a peer consuming it.
        if (pending) pending.reset();

        pending.emplace();
        pending->req = req;
        pending->wait_base_us = prior_wait_us;
        pending->t0 = std::chrono::steady_clock::now();
        PrefillPairReason handoff_reason = PrefillPairReason::DISABLED;
        const bool offered = handoff(eng, guard, handoff_reason);
        if (pending && pending->req.lane == req.lane) {
            const bool executed = pending->executed;
            PrefillPairResult result = pending->result;
            const PrefillPairReason reject = pending->reject;
            pending.reset();
            if (executed) return result;
            if (offered && reject == PrefillPairReason::NONE) {
                if (account) ++declined;
                none.declined = true;
            }
            none.reason = reject != PrefillPairReason::NONE
                ? reject
                : (offered ? PrefillPairReason::PEER_NOT_READY : handoff_reason);
        } else {
            none.reason = offered ? PrefillPairReason::PEER_NOT_READY : handoff_reason;
        }
        if (account) ++solo_chunks;
        return none;
    }

    void note_solo_fallback(bool declined_offer) {
        if (declined_offer) ++declined;
        ++solo_chunks;
    }

    uint64_t paired_count() const { return paired_calls.load(std::memory_order_relaxed); }
    uint64_t fallback_count() const { return fallbacks.load(std::memory_order_relaxed); }
    uint64_t declined_count() const { return declined.load(std::memory_order_relaxed); }
    uint64_t solo_count() const { return solo_chunks.load(std::memory_order_relaxed); }
};

struct PrefillForwardDecision {
    bool ok = false;
    int32_t next_tok = 0;
    bool row_packed = false;
    bool forwarded_pair = false;
    PrefillPairReason reason = PrefillPairReason::DISABLED;
    uint64_t waited_us = 0;
    bool logged = false;
};

inline void prefill_pair_log(FILE* out, uint64_t fwd, bool packed, PrefillPairReason reason,
                             int lane_a, int lane_b, uint32_t rows_a, uint32_t rows_b,
                             double elapsed_us, double waited_us = 0.0) {
    if (!out) return;
    const long long us = (long long)(elapsed_us < 0.0 ? 0.0 : elapsed_us + 0.5);
    const long long w = (long long)(waited_us < 0.0 ? 0.0 : waited_us + 0.5);
    std::fprintf(out, "[pfpair] fwd=%llu %s reason=%s lanes=%d,%d rows=%u,%u elapsed_us=%lld waited_us=%lld\n",
                 (unsigned long long)fwd, packed ? "packed" : "fallback",
                 prefill_pair_reason_code(reason), lane_a, lane_b, rows_a, rows_b, us, w);
    std::fflush(out);
}

inline uint64_t prefill_pair_standalone_fwd() {
    static std::atomic<uint64_t> seq{0};
    return seq.fetch_add(1, std::memory_order_relaxed) + 1;
}

// The single decision point for every prefill forward under --batch-prefill 2.
// candidate=false carries a closed-set blocked_reason and runs the exact solo
// forward; otherwise the coordinator either consumes a pair forward (packed or
// serial fallback) or returns NotPaired with its own reason and the solo
// forward runs. Exactly one [pfpair] line is logged per logged forward
// decision; a proposer resumed by its peer's forward is not logged twice.
//
// Bounded peer wait: a PEER_NOT_READY decision while a resident peer lane is
// admitted, or a NO_PEER_RESIDENT decision while a compatible request is
// queued at the gate, is retried in short slices up to
// prefill_pair_peer_wait_ms. The wait is logged as waited_us. A solo request
// (no admitted or queued peer) never waits and forwards immediately.
template<class Engine, class SoloForward>
inline PrefillForwardDecision prefill_forward_decide(
    PrefillPairCoordinator* coord, Engine& eng, GateGuard* guard,
    const PrefillPairRequest& req, bool candidate, PrefillPairReason blocked_reason,
    SoloForward&& solo, FILE* log_out = stdout) {
    PrefillForwardDecision d;
    if (eng.cfg.batch_prefill < 2u) {
        const int32_t ret = solo();
        d.ok = ret >= 0;
        d.next_tok = ret;
        d.reason = PrefillPairReason::DISABLED;
        return d;
    }
    const bool try_pair = candidate && coord && guard;
    if (!try_pair) {
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t ret = solo();
        const double us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0).count();
        const uint64_t fwd = coord ? coord->next_forward_index()
                                   : prefill_pair_standalone_fwd();
        d.ok = ret >= 0;
        d.next_tok = ret;
        d.reason = blocked_reason;
        d.logged = true;
        prefill_pair_log(log_out, fwd, false, blocked_reason, req.lane, -1,
                         req.count, 0, us, 0.0);
        return d;
    }
    const auto wait_t0 = std::chrono::steady_clock::now();
    const auto deadline = wait_t0 + std::chrono::milliseconds(prefill_pair_peer_wait_ms);
    PrefillPairResult r;
    uint64_t prior_us = 0;
    for (;;) {
        r = coord->begin(eng, *guard, req, prior_us, false);
        if (r.valid()) break;
        const auto now = std::chrono::steady_clock::now();
        bool waitable = false;
        if (r.reason == PrefillPairReason::PEER_NOT_READY)
            waitable = guard->gate.prefill_peer_admitted(guard->ticket);
        else if (r.reason == PrefillPairReason::NO_PEER_RESIDENT)
            waitable = guard->gate.prefill_peer_queued(guard->ticket);
        if (!waitable || now >= deadline) {
            coord->note_solo_fallback(r.declined);
            break;
        }
        const auto remain = deadline - now;
        const auto slice = remain < prefill_pair_peer_wait_slice ? remain
                                                                  : prefill_pair_peer_wait_slice;
        std::this_thread::sleep_for(slice);
        prior_us = uint64_t(std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - wait_t0).count());
    }
    if (r.valid()) {
        d.ok = r.status == PrefillPairResult::Done;
        d.next_tok = d.ok ? r.next_tok : -1;
        d.forwarded_pair = true;
        d.row_packed = r.row_packed;
        d.reason = r.row_packed ? PrefillPairReason::NONE : r.reason;
        if (r.forwarded) {
            int a = req.lane, b = r.peer_lane;
            uint32_t ra = req.count, rb = r.peer_rows;
            if (b >= 0 && b < a) {
                std::swap(a, b);
                std::swap(ra, rb);
            }
            d.logged = true;
            prefill_pair_log(log_out, coord->next_forward_index(), r.row_packed, d.reason,
                             a, b, ra, rb, r.gpu_ms * 1000.0, double(r.waited_us));
        }
        return d;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t ret = solo();
    const double us = std::chrono::duration<double, std::micro>(
                          std::chrono::steady_clock::now() - t0).count();
    const double waited_us = std::chrono::duration<double, std::micro>(
                                 t0 - wait_t0).count();
    const uint64_t fwd = coord->next_forward_index();
    d.ok = ret >= 0;
    d.next_tok = ret;
    d.reason = r.reason;
    d.waited_us = uint64_t(waited_us < 0.0 ? 0.0 : waited_us + 0.5);
    d.logged = true;
    prefill_pair_log(log_out, fwd, false, d.reason, req.lane, -1, req.count, 0, us, waited_us);
    return d;
}

} // namespace ds41
