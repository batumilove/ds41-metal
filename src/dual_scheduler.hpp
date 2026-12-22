#pragma once

#include "request_gate.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>

// Coordinates one exact target-verification step between two compatible
// requests. The first request moves its engine state into the spare lane and
// waits. The second request runs the paired GPU primitive, then hands control
// back so each request can sample and commit its own lane. Requests that do
// not reach the same eligible point use the decline handshake and continue
// through the ordinary serial path.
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
    static constexpr auto partner_wait = std::chrono::milliseconds(250);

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
            if (!guard.gate.wait_for_dual_partner(guard.ticket, key, partner_wait)) {
                std::lock_guard<std::mutex> lk(mu);
                if (pending == round) pending.reset();
                return out;
            }
            if (!eng.exchange_prefill_sequence()) {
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
                eng.exchange_prefill_sequence();
                std::lock_guard<std::mutex> lk(mu);
                if (pending == round) pending.reset();
                return out;
            }
            eng.exchange_prefill_sequence();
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
            }
            // The second request may be waiting in pair_offer. Complete the
            // decline handshake before returning to serial execution.
            const bool back = guard.gate.pair_offer(guard.ticket);
            if (back) eng.exchange_prefill_sequence();
            return out;
        }

        std::array<int32_t, 12> both{};
        std::copy_n(tokens, width, both.data());
        std::copy_n(round->first.tokens.data(), round->first.width, both.data() + width);
        double gpu = 0;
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
        eng.exchange_prefill_sequence();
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
        if (moved) eng.exchange_prefill_sequence();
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
        eng.exchange_prefill_sequence();
        const bool back = guard.gate.pair_offer(guard.ticket);
        if (back) eng.exchange_prefill_sequence();
    }

    uint64_t paired_count() const { return paired_steps.load(std::memory_order_relaxed); }
    uint64_t declined_count() const { return declined_steps.load(std::memory_order_relaxed); }
};
