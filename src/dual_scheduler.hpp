#pragma once

#include "request_gate.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <optional>

// One coordinator per physical engine. Only the current RequestGate owner
// touches the proposal or the engine. The gate's mutex publishes both to
// the next owner. Only the counters are read outside the gate (capacity).
struct DualPairStep {
    enum Role { None, First, Second, Failed } role = None;
    uint32_t row_base = 0;
    double gpu_ms = 0;
    bool valid() const { return role == First || role == Second; }
};

class DualPairCoordinator {
    struct Proposal {
        uint32_t pos, width;
        std::array<int32_t, 12> tokens{};
        DualPairStep result{};
        int lane = -1;
    };
    std::optional<Proposal> pending;
    std::atomic<uint64_t> paired_steps{0};
    std::atomic<uint64_t> declined_steps{0};
    std::atomic<uint64_t> isolated_failures{0};

    template<class Engine>
    static bool handoff(Engine& eng, ds41::GateGuard& guard) {
        if (!guard.gate.pair_offer(guard.ticket)) return false;
        // Both sequences were already allocated at admission. Restore our
        // lane even when the peer has finished, disconnected or failed.
        if (!eng.exchange_prefill_sequence()) std::abort();
        return true;
    }

public:
    bool waiting() const { return pending.has_value(); }

    template<class Engine>
    DualPairStep begin(Engine& eng, ds41::GateGuard& guard,
                       const int32_t* tokens, uint32_t width, uint32_t pos) {
        const auto& t = guard.ticket;
        if (!(eng.cfg.dual_decode || eng.cfg.batch_decode >= 2) ||
            !t.paired || !t.dual_eligible || !t.decoding ||
            !tokens || width < 2 || width > 12) return {};

        if (!pending) {
            if (width > 10) return {}; // A second proposal needs at least two rows.
            // No sleeps and no search through the queue. Only a compatible
            // resident decoder can take this turn. A peer still doing
            // prefill keeps the ordinary time slice.
            pending.emplace(Proposal{pos, width});
            pending->lane = t.lane;
            std::copy_n(tokens, width, pending->tokens.begin());
            const bool offered = handoff(eng, guard);
            const auto result = pending->result;
            pending.reset();
            if (offered && result.role == DualPairStep::None) ++declined_steps;
            return result;
        }

        // The active lane commits first. Leave the full scores and rollback
        // rows untouched until the parked lane has sampled its own suffix.
        const uint32_t total = width + pending->width;
        if (total > 12) return {};
        std::array<int32_t, 12> both;
        std::copy_n(tokens, width, both.begin());
        std::copy_n(pending->tokens.begin(), pending->width, both.begin() + width);
        double ms = 0;
        const int32_t rc = eng.paired(both.data(), total, pos, width, pending->pos, &ms);
        if (rc == -1) return {}; // Preflight declined, both histories are intact.
        const bool batch = eng.cfg.batch_decode >= 2;
        if (rc < 0) {
            if (batch && (rc == -3 || rc == -4)) {
                // Only one lane failed or partially wrote its KV. Reset that
                // lane before it can sample or save; the other lane's rows
                // are complete and it continues with its own suffix.
                if (rc == -3) {
                    if (t.lane >= 0) eng.reset_lane(uint32_t(t.lane));
                    pending->result = {DualPairStep::First, width, ms};
                    ++isolated_failures;
                    return {DualPairStep::Failed};
                }
                if (pending->lane >= 0) eng.reset_lane(uint32_t(pending->lane));
                pending->result = {DualPairStep::Failed};
                ++isolated_failures;
                return {DualPairStep::Second, 0, ms};
            }
            if (batch) {
                if (t.lane >= 0) eng.reset_lane(uint32_t(t.lane));
                if (pending->lane >= 0) eng.reset_lane(uint32_t(pending->lane));
            }
            // Missing history or partial KV writes make a retry unsafe.
            // Both requests stop before sampling or saving a snapshot.
            pending->result = {DualPairStep::Failed};
            return pending->result;
        }
        pending->result = {DualPairStep::First, width, ms};
        ++paired_steps;
        return {DualPairStep::Second, 0, ms};
    }

    // Call after consuming the current step, including a tree, tool-schema
    // draft, or single-token fallback. Releasing the gate on an early exit
    // also wakes the proposer. No waiter can outlive a request.
    template<class Engine>
    void finish_turn(Engine& eng, ds41::GateGuard& guard) {
        if (pending && !handoff(eng, guard)) std::abort();
    }

    uint64_t paired_count() const { return paired_steps.load(std::memory_order_relaxed); }
    uint64_t declined_count() const { return declined_steps.load(std::memory_order_relaxed); }
    uint64_t isolated_count() const { return isolated_failures.load(std::memory_order_relaxed); }
};
