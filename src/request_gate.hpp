#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace ds41 {

// The gate is the sole owner of the physical engine. At most two requests
// can hold sequence buffers. They may alternate only after complete GPU
// work at an encoder checkpoint or between complete generation steps.
class RequestGate {
public:
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;
    using Duration = Clock::duration;
    static double seconds(Duration d) { return std::chrono::duration<double>(d).count(); }
    static int64_t epoch_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }
    struct Ticket {
        bool interactive = false;
        bool guest_eligible = false;
        bool paired = false;
        bool dual_eligible = false;
        bool decoding = false;
        bool output_only = false;
        uint64_t dual_key = 0;
        bool fleet = false;
        bool refused = false;
        int lane = -1;
        Time arrived{};
        Time started{};
        Time slice{};
        double wait_s = 0;
        double paused_s = 0;
        unsigned pauses = 0;
        Ticket(bool high, bool eligible, bool managed) :
            interactive(high), guest_eligible(eligible), fleet(managed) {}
        double active_seconds(Time now = Clock::now()) const {
            return std::max(0., seconds(now-started)-paused_s);
        }
    };
    // Why pair_offer_prefill() did or did not transfer ownership. Only the
    // Offered result suspends the caller; the rest map to [pfpair] codes.
    enum class PrefillOffer : uint8_t {
        Offered, NoPeer, PeerNotReady, Mismatch, Disabled
    };
    struct Status {
        unsigned active, paused, queued, urgent, admit, finishing;
        uint64_t finished, cancelled, refused, errors, handoffs;
        double active_s, oldest_s, median_s;
        unsigned samples;
        bool hold;
        std::string json() const {
            std::ostringstream s;
            s << "{\"schema\":1,\"utc_ms\":" << epoch_ms()
              << ",\"inference_slots\":1,\"session_limit\":2,\"active\":" << active
              << ",\"paused\":" << paused << ",\"queued\":" << queued
              << ",\"queued_interactive\":" << urgent << ",\"admit\":" << admit
              << ",\"finishing\":" << finishing
              << ",\"hold\":" << (hold ? "true" : "false")
              << ",\"active_s\":" << active_s << ",\"oldest_wait_s\":" << oldest_s
              << ",\"wait_samples\":" << samples << ",\"wait_p50_s\":" << median_s
              << ",\"completed\":" << finished << ",\"cancelled\":" << cancelled
              << ",\"errors\":" << errors << ",\"refused\":" << refused
              << ",\"handoffs\":" << handoffs << "}";
            return s.str();
        }
    };
private:
    std::mutex mu;
    std::condition_variable cv;
    // Only one resident can be waiting for the engine. Don't wake every
    // queued HTTP request on each pair of decode steps.
    std::condition_variable turn;
    std::deque<Ticket*> pending;
    Ticket* active = nullptr;
    Ticket* suspended = nullptr;
    Ticket* reserved = nullptr;
    unsigned lane_capacity = 0;
    bool prefill_pair = false;
    Ticket* lane_owner[2] = {nullptr, nullptr};
    int idle_lane = 0;
    unsigned finishing = 0;
    bool maintenance = false;
    std::atomic<unsigned> eligible_waiting{0};
    std::deque<double> waits;
    uint64_t completed = 0, cancelled = 0, refused = 0, errors = 0, handoffs = 0;
    Duration age, recover, quantum;
    double high_s, low_s;
    bool pressure = false;
    Time low_since{}, idle_since = Clock::now();

    double median() const {
        if (waits.empty()) return 0;
        std::vector<double> v(waits.begin(), waits.end());
        std::sort(v.begin(), v.end());
        return (v[(v.size()-1)/2]+v[v.size()/2])/2;
    }
    Ticket* next(Time now) const {
        if (pending.empty()) return nullptr;
        if (reserved) return reserved;
        if (now - pending.front()->arrived >= age) return pending.front();
        for (auto* t : pending) if (t->interactive) return t;
        return pending.front();
    }
    static bool compatible(const Ticket& a, const Ticket& b) {
        return a.dual_eligible && b.dual_eligible && a.dual_key == b.dual_key;
    }
    Status state(Time now) {
        const auto queued = unsigned(pending.size());
        const auto running = unsigned(active != nullptr);
        const auto paused = unsigned(suspended != nullptr);
        const unsigned load = running + paused + queued;
        if (!load && now - idle_since >= recover) {
            pressure = false;
            low_since = {};
            waits.clear();
        }
        double md = median();
        double oldest = queued ? seconds(now - pending.front()->arrived) : 0;
        if (oldest > high_s || (waits.size() >= 5 && md > high_s)) {
            pressure = true;
            low_since = {};
        } else if (pressure && md <= low_s && oldest <= low_s) {
            if (low_since == Time{}) low_since = now;
            if (now - low_since >= recover) pressure = false;
        } else low_since = {};
        // Always admit one when idle to avoid a stale feedback deadlock.
        const unsigned limit = pressure ? 1 : 2;
        const unsigned avail = load < limit ? limit - load : 0;
        return {running, paused, queued, unsigned(std::count_if(pending.begin(), pending.end(),
                [](auto* p) { return p->interactive; })), avail, finishing, completed, cancelled,
                refused, errors, handoffs, active ? active->active_seconds(now) : 0,
                oldest, md, unsigned(waits.size()), pressure};
    }
    void remove(Ticket& t) {
        auto i = std::find(pending.begin(), pending.end(), &t);
        if (i != pending.end()) {
            pending.erase(i);
            if (t.guest_eligible) eligible_waiting.fetch_sub(1, std::memory_order_relaxed);
        }
    }
    int assign_lane_locked(Ticket& t) {
        if (lane_capacity < 2) return -1;
        if (t.lane >= 0 && t.lane < 2 && lane_owner[t.lane] == &t) return t.lane;
        t.lane = -1;
        int free = -1;
        const bool none_used = !lane_owner[0] && !lane_owner[1];
        if (none_used) free = (idle_lane >= 0 && idle_lane < 2) ? idle_lane : 0;
        else for (int i = 0; i < 2; ++i) if (!lane_owner[i]) { free = i; break; }
        if (free < 0) return -1;
        t.lane = free;
        lane_owner[free] = &t;
        return free;
    }
    void leave_lane_locked(Ticket& t) {
        if (t.lane >= 0 && t.lane < 2 && lane_owner[t.lane] == &t) {
            lane_owner[t.lane] = nullptr;
            idle_lane = t.lane;
        }
        t.lane = -1;
    }
    void resume() {
        active = suspended;
        suspended = nullptr;
        reserved = nullptr;
        if (!active && pending.empty()) idle_since = Clock::now();
        if (active) turn.notify_one();
        else cv.notify_all();
    }
    void return_slot(Ticket& t) {
        if (active != &t) std::abort();
        leave_lane_locked(t);
        state(Clock::now());
        resume();
    }
    void suspend(std::unique_lock<std::mutex>& lk, Ticket& t, Time begin) {
        active = suspended;
        if (active) ++handoffs;
        suspended = &t;
        if (active) turn.notify_one();
        else cv.notify_all();
        turn.wait(lk, [&]{ return active == &t; });
        t.paired = suspended != nullptr;
        t.slice = Clock::now();
        t.paused_s += seconds(t.slice-begin);
        ++t.pauses;
    }
public:
    explicit RequestGate(Duration starvation_limit = std::chrono::seconds(12),
                         Duration recovery = std::chrono::seconds(120),
                         Duration slice = std::chrono::seconds(4),
                         double high = 15, double low = 5,
                         unsigned decode_lanes = 0,
                         bool prefill_pair_lanes = false)
        : lane_capacity(std::min(decode_lanes, 2u)),
          prefill_pair(prefill_pair_lanes),
          age(starvation_limit), recover(recovery), quantum(slice), high_s(high), low_s(low) {}
    bool acquire(Ticket& t, const std::function<bool()>& abort = {}) {
        std::unique_lock<std::mutex> lk(mu);
        t.arrived = Clock::now();
        const Status before = state(t.arrived);
        if (t.fleet && !before.admit) {
            ++refused;
            t.refused = true;
            return false;
        }
        pending.push_back(&t);
        cv.notify_all();
        if (t.guest_eligible) eligible_waiting.fetch_add(1, std::memory_order_relaxed);
        for (;;) {
            if (abort && abort()) {
                ++cancelled;
                remove(t);
                if (reserved == &t) { leave_lane_locked(t); resume(); }
                else {
                    if (!active && pending.empty()) idle_since = Clock::now();
                    cv.notify_all();
                }
                return false;
            }
            auto now = Clock::now();
            if (!maintenance && !active && next(now) == &t) {
                remove(t);
                reserved = nullptr;
                active = &t;
                t.started = t.slice = now;
                t.paired = suspended != nullptr;
                if (t.paired) ++handoffs;
                assign_lane_locked(t);
                t.wait_s = seconds(now-t.arrived);
                waits.push_back(t.wait_s);
                if (waits.size() > 10) waits.pop_front();
                state(now);
                return true;
            }
            cv.wait_for(lk, std::chrono::milliseconds(50));
        }
    }
    enum class Result { Done, Cancelled, Error };
    // No more engine access after this call. The handler still owns the
    // socket and reports a single final result after delivering the response.
    void finish_inference(Ticket& t) {
        std::lock_guard<std::mutex> lk(mu);
        return_slot(t);
        t.output_only = true;
        ++finishing;
    }
    void release(Ticket& t, Result result = Result::Done) {
        std::lock_guard<std::mutex> lk(mu);
        if (t.output_only) {
            t.output_only = false;
            --finishing;
        } else return_slot(t);
        if (result == Result::Done) ++completed;
        else if (result == Result::Cancelled) ++cancelled;
        else ++errors;
    }
    // Cheap poll before allocating the second sequence. Recheck under lock
    // after the buffers are ready, since the waiting client can disconnect.
    bool can_offer(const Ticket& t) {
        if (!t.paired && !eligible_waiting.load(std::memory_order_relaxed)) return false;
        std::lock_guard<std::mutex> lk(mu);
        if (active != &t) return false;
        auto now = Clock::now();
        if (suspended) return now-t.slice >= quantum;
        auto* p = next(now);
        return p && p->guest_eligible;
    }
    // Give a newly waiting client its first turn sooner. Once both
    // clients have started, keep the full slice to limit switch overhead.
    Duration budget(const Ticket& t) const {
        return t.paired ? quantum : std::min(quantum,Duration(std::chrono::seconds(2)));
    }
    bool due(const Ticket& t) {
        if (!t.paired && !eligible_waiting.load(std::memory_order_relaxed)) return false;
        // At a safe decode boundary, admit a compatible head-of-queue
        // without waiting for the ordinary time slice to expire. Never
        // bypass an earlier or higher priority request to find a partner.
        if (!t.paired && t.dual_eligible && t.decoding) {
            std::lock_guard<std::mutex> lk(mu);
            auto* p = next(Clock::now());
            if (active == &t && !suspended && p && p->guest_eligible &&
                compatible(t,*p)) return true;
        }
        return Clock::now()-t.slice >= budget(t) && can_offer(t);
    }
    bool offer(Ticket& t) {
        std::unique_lock<std::mutex> lk(mu);
        auto begin = Clock::now();
        if (active != &t) return false;
        if (suspended) {
            if (begin-t.slice < quantum) return false;
        } else {
            auto* p = next(begin);
            if (!p || !p->guest_eligible) return false;
            // The head may have changed while allocating the second KV.
            if (t.dual_eligible && t.decoding && begin-t.slice < budget(t) &&
                !compatible(t,*p)) return false;
            reserved = p;
            if (lane_capacity >= 2 && p->lane < 0) assign_lane_locked(*p);
        }
        suspend(lk, t, begin);
        return true;
    }
    // Transfer ownership only between two resident streams at complete
    // decode boundaries. A queued request cannot replace either stream.
    bool pair_offer(Ticket& t) {
        std::unique_lock<std::mutex> lk(mu);
        if (active != &t || !suspended || !t.decoding || !suspended->decoding ||
            !compatible(t,*suspended)) return false;
        suspend(lk, t, Clock::now());
        return true;
    }
    // Non-blocking probes for the bounded prefill peer wait. They never
    // transfer ownership or mutate admission state; the caller re-runs the
    // normal offer/acquire path and re-decides after a short slice.
    bool prefill_peer_admitted(const Ticket& t) {
        std::lock_guard<std::mutex> lk(mu);
        return active == &t && suspended != nullptr;
    }
    bool prefill_peer_queued(const Ticket& t) {
        std::lock_guard<std::mutex> lk(mu);
        if (active != &t || t.output_only || suspended) return false;
        if (!prefill_pair || lane_capacity < 2 || t.lane < 0 || t.lane > 1 || t.decoding)
            return false;
        auto* p = next(Clock::now());
        if (!p || p == &t || !p->guest_eligible) return false;
        if (t.dual_eligible && p->dual_eligible && !compatible(t, *p)) return false;
        if (p->lane < 0 && lane_owner[0] && lane_owner[1]) return false;
        return true;
    }
    // Transfer ownership between two resident lanes during prefill. Both
    // lanes must hold distinct resident slots and neither may be decoding.
    // With --batch-prefill 2 an active prefill lane whose proposal is pending
    // may also co-admit the next eligible queued request as the second
    // resident lane, so the coordinator can pack both chunks in one forward.
    // Admission caps (lane_capacity 2, state limit, fleet refusal), the dual
    // compatibility key and the decode lane rules are unchanged.
    PrefillOffer pair_offer_prefill(Ticket& t) {
        std::unique_lock<std::mutex> lk(mu);
        if (active != &t || t.output_only) return PrefillOffer::Disabled;
        if (suspended) {
            if (t.lane < 0 || t.lane > 1 || suspended->lane < 0 || suspended->lane > 1 ||
                t.lane == suspended->lane || t.decoding || suspended->decoding ||
                suspended->output_only) return PrefillOffer::PeerNotReady;
            suspend(lk, t, Clock::now());
            return PrefillOffer::Offered;
        }
        if (!prefill_pair || lane_capacity < 2 || t.lane < 0 || t.lane > 1 || t.decoding)
            return PrefillOffer::Disabled;
        auto now = Clock::now();
        auto* p = next(now);
        if (!p || p == &t || !p->guest_eligible) return PrefillOffer::NoPeer;
        if (t.dual_eligible && p->dual_eligible && !compatible(t, *p))
            return PrefillOffer::Mismatch;
        if (p->lane < 0 && assign_lane_locked(*p) < 0) return PrefillOffer::NoPeer;
        reserved = p;
        suspend(lk, t, now);
        return PrefillOffer::Offered;
    }
    // Install a fresh guest sequence once. For subsequent handoffs the
    // resuming thread swaps back its own state, including after cancellation.
    // Keep Metal allocation, command completion and swaps outside the mutex.
    template<class Exchange>
    bool yield_if_due(Ticket& t, Exchange exchange) {
        if (!due(t)) return false;
        const bool initial = !t.paired;
        if (initial && !exchange()) return false;
        const bool yielded = offer(t);
        if ((initial || yielded) && !exchange()) std::abort();
        return yielded;
    }
    // Explicit resident lane slots for the B=2 decode scheduler. Slots are
    // assigned when a ticket joins the resident set at a decode boundary and
    // released when it leaves in finish_inference/release. join_decode is
    // idempotent for an already resident ticket.
    int join_decode(Ticket& t) {
        std::lock_guard<std::mutex> lk(mu);
        if (lane_capacity < 2) return -1;
        if (t.lane >= 0 && t.lane < 2 && lane_owner[t.lane] == &t) return t.lane;
        if (active != &t && suspended != &t && reserved != &t) return -1;
        return assign_lane_locked(t);
    }
    void leave_decode(Ticket& t) {
        std::lock_guard<std::mutex> lk(mu);
        leave_lane_locked(t);
    }
    unsigned decode_lane_capacity() const { return lane_capacity; }
    Status status() {
        std::lock_guard<std::mutex> lk(mu);
        return state(Clock::now());
    }
    bool try_lock() {
        std::lock_guard<std::mutex> lk(mu);
        if (maintenance || active || suspended || !pending.empty()) return false;
        maintenance = true;
        return true;
    }
    void unlock() {
        std::lock_guard<std::mutex> lk(mu);
        maintenance = false;
        cv.notify_all();
    }
};

struct GateGuard {
    RequestGate& gate;
    RequestGate::Ticket ticket;
    bool acquired;
    RequestGate::Result result = RequestGate::Result::Cancelled;
    GateGuard(RequestGate& g, bool high, bool small, bool fleet,
              const std::function<bool()>& abort, bool dual = false, uint64_t dual_key = 0) :
        gate(g), ticket(high, small, fleet) {
        ticket.dual_eligible = dual;
        ticket.dual_key = dual_key;
        acquired = g.acquire(ticket, abort);
    }
    GateGuard(const GateGuard&) = delete;
    GateGuard& operator=(const GateGuard&) = delete;
    ~GateGuard() { if (acquired) gate.release(ticket, result); }
};

// Only local payloads can join a running request. Do not block a suspended
// client on a network fetch. Raw base64 also uses the local decoder.
inline bool local_chat_inputs(const std::vector<std::string>& urls) {
    return std::none_of(urls.begin(),urls.end(),[](const std::string& url) {
        return url.starts_with("http://") || url.starts_with("https://");
    });
}

// Only a complete header field opts a caller into retryable admission.
inline bool fleet_admission(const std::string& header) {
    size_t begin = header.find("\r\n");
    while (begin != std::string::npos) {
        begin += 2;
        auto end = header.find("\r\n", begin);
        std::string field = header.substr(begin, end - begin);
        auto colon = field.find(':');
        if (colon != std::string::npos) {
            for (char& c : field) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
            if (field.compare(0, colon, "x-ds41-admission") == 0) {
                auto a = field.find_first_not_of(" \t", colon+1);
                return a != std::string::npos &&
                    field.substr(a, field.find_last_not_of(" \t")-a+1) == "fleet";
            }
        }
        begin = end;
    }
    return false;
}

}  // namespace ds41
