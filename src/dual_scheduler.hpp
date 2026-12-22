#pragma once

#include "request_gate.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>

// Coordinate one target-verification step at a time. A new guest starts in
// the spare lane. Later rounds resume the same two requests. The second
// request runs the paired GPU primitive, then hands control back so each
// request can sample and commit its own lane. An incompatible proposal
// takes the decline path and both requests continue serially.
struct DualPairStep {
    enum Role { None, First, Second } role = None;
    std::shared_ptr<void> round;
    uint32_t row_base = 0;
    double gpu_ms = 0;
    bool valid() const { return role != None; }
};

class DualPairCoordinator {
    struct Proposal {
        ds41::RequestGate::Ticket* owner = nullptr;
        uint32_t pos = 0, width = 0;
        uint64_t key = 0;
        std::array<int32_t, 12> tokens{};
    };
    struct Round {
        Proposal first;
        bool executed = false;
        bool aborted = false;
        bool waiting = false;
        uint32_t second_width = 0;
        double gpu_ms = 0;
    };
    std::mutex mu;
    std::shared_ptr<Round> pending;
    std::atomic<uint64_t> paired_steps{0};
    std::atomic<uint64_t> declined_steps{0};

    static std::shared_ptr<Round> as_round(const DualPairStep& step) {
        return std::static_pointer_cast<Round>(step.round);
    }

public:
    template<class Engine>
    DualPairStep begin(Engine& eng, ds41::GateGuard& guard,
                       const int32_t* tokens, uint32_t width, uint32_t pos,
                       uint64_t key) {
        DualPairStep out;
        if (!eng.cfg.dual_decode || !guard.ticket.dual_eligible ||
            !width || width > 12u || !tokens) return out;

        std::shared_ptr<Round> round;
        bool first = false;
        bool reject_waiting = false;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (!pending) {
                if (!guard.gate.can_offer_dual(guard.ticket,key)) return out;
                round = std::make_shared<Round>();
                round->first.owner = &guard.ticket;
                round->first.pos = pos;
                round->first.width = width;
                round->first.key = key;
                std::copy_n(tokens, width, round->first.tokens.data());
                pending = round;
                first = true;
            } else {
                round = pending;
                if (round->first.owner == &guard.ticket ||
                    round->first.key != key || round->first.width + width > 12u) {
                    reject_waiting = round->first.owner != &guard.ticket &&
                        round->first.key == key && round->first.width + width > 12u;
                }
            }
        }

        if (reject_waiting) {
            decline_if_waiting(eng, guard);
            return out;
        }
        if (!first && (!round || round->first.owner == &guard.ticket || round->first.key != key))
            return out;

        if (first) {
            // Only install a fresh sequence for a new guest. A suspended
            // partner restores its own lane upon return from its last yield.
            const bool initial = !guard.ticket.paired;
            if (initial && !eng.exchange_prefill_sequence()) {
                std::lock_guard<std::mutex> lk(mu);
                if (pending == round) pending.reset();
                return out;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                round->waiting = true;
            }
            const bool moved = guard.gate.offer_dual(guard.ticket, key);
            {
                std::lock_guard<std::mutex> lk(mu);
                round->waiting = false;
            }
            if (!moved) {
                if (initial && !eng.exchange_prefill_sequence()) std::abort();
                std::lock_guard<std::mutex> lk(mu);
                if (pending == round) pending.reset();
                return out;
            }
            if (!eng.exchange_prefill_sequence()) std::abort();
            bool aborted = false;
            {
                std::lock_guard<std::mutex> lk(mu);
                aborted = round->aborted || !round->executed;
                if (!aborted) {
                    out.role = DualPairStep::First;
                    out.round = round;
                    out.row_base = round->second_width;
                    out.gpu_ms = round->gpu_ms;
                    return out;
                }
                ++declined_steps;
                if (pending == round) pending.reset();
                // A prefill yield or peer exit is already a complete turn.
                // Only an explicit decline has a second handshake to finish.
                if (!round->aborted) return out;
            }
            // The second request may be waiting in pair_offer. Complete the
            // decline handshake before returning to serial execution.
            const bool back = guard.gate.pair_offer(guard.ticket);
            if (back && !eng.exchange_prefill_sequence()) std::abort();
            return out;
        }

        std::array<int32_t, 12> both{};
        std::copy_n(tokens, width, both.data());
        std::copy_n(round->first.tokens.data(), round->first.width, both.data() + width);
        double gpu = 0;
        // Both samplers need the same complete head after the lane exchange,
        // which discards the per-forward sparse projection metadata.
        eng.radius113 = 0.f;
        const int32_t rc = eng.paired(both.data(), width + round->first.width,
                                      pos, width, round->first.pos, &gpu);
        {
            std::lock_guard<std::mutex> lk(mu);
            if (rc < 0) round->aborted = true;
            else {
                round->executed = true;
                round->second_width = width;
                round->gpu_ms = gpu;
                ++paired_steps;
            }
        }
        const bool moved = guard.gate.pair_offer(guard.ticket);
        if (!moved) return out;
        if (!eng.exchange_prefill_sequence()) std::abort();
        if (rc < 0) return out;
        out.role = DualPairStep::Second;
        out.round = round;
        out.row_base = 0;
        out.gpu_ms = gpu;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (pending == round) pending.reset();
        }
        return out;
    }

    template<class Engine>
    void after_commit(Engine& eng, ds41::GateGuard& guard,
                      const DualPairStep& step) {
        if (!step.valid()) return;
        if (step.role == DualPairStep::Second) {
            std::lock_guard<std::mutex> lk(mu);
            if (pending == as_round(step)) pending.reset();
        }
        const bool moved = guard.gate.pair_offer(guard.ticket);
        if (moved && !eng.exchange_prefill_sequence()) std::abort();
    }

    template<class Engine>
    void decline_if_waiting(Engine& eng, ds41::GateGuard& guard) {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (!pending || pending->first.owner == &guard.ticket || !pending->waiting) return;
            pending->aborted = true;
        }
        const bool moved = guard.gate.pair_offer(guard.ticket);
        if (!moved) return;
        if (!eng.exchange_prefill_sequence()) std::abort();
        const bool back = guard.gate.pair_offer(guard.ticket);
        if (back && !eng.exchange_prefill_sequence()) std::abort();
    }

    uint64_t paired_count() const { return paired_steps.load(std::memory_order_relaxed); }
    uint64_t declined_count() const { return declined_steps.load(std::memory_order_relaxed); }
};
