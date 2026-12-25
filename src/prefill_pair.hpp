#pragma once

// M1 prefill pairing (--batch-prefill 2).
//
// Two resident lanes alternate ownership through RequestGate. While both are
// in prefill, one lane can publish its next chunk, yield, and let the peer
// consume both chunks through DS41Engine::forward_prefill_pair(). The engine
// reports which components are per-row (shared) and which remain per-lane.
// This build leaves the attention/indexer/KV kernels serial and falls back to
// two solo forwards inside that call; see docs/batch-prefill.md.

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

struct PrefillBlockers {
    bool supported = false;
    const char* reason = nullptr;
};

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
