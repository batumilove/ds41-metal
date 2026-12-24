#include "engine.hpp"
#include <cassert>
#include <cstdio>

// Allocate the same five KV buffer types as production, with no weights.
int main() {
    @autoreleasepool {
        ds41::DS41Engine e;
        e.mtl.device = MTLCreateSystemDefaultDevice();
        assert(e.mtl.device);
        e.mtl.queue = [e.mtl.device newCommandQueue];
        e.kv_caches.resize(40);
        e.mtp_kv_caches.resize(3);
        auto shared = [&](size_t n) {return [e.mtl.device newBufferWithLength:n options:MTLResourceStorageModeShared];};
        auto priv = [&](size_t n) {return [e.mtl.device newBufferWithLength:n options:MTLResourceStorageModePrivate];};
        e.b_active_map = shared(129280*4);
        e.b_main_hidden = priv(15360*2*12);
        e.b_mtp_main_x = priv(5120*2*12);
        e.b_h=priv(256*4*5120*2);
        e.b_pre=priv(256*4*4);
        e.b_x=priv(256*5120*2);
        e.b_inv_rms=priv(256*4);
        e.b_eng_in[1]=shared(256*6144*2);
        e.b_eng_next[1]=shared(256*6144*2);
        assert(e.reserve_encoder_checkpoint());
        auto spare=e.spare.residual;
        assert(e.reserve_encoder_checkpoint() && e.spare.residual==spare);
        assert(e.spare.engram14.storageMode==MTLStorageModeShared);
        assert(e.spare.norm.storageMode==MTLStorageModePrivate);
        for (auto& v : e.kv_caches) v.win_kv=shared(256*512*2);
        for (auto& v : e.mtp_kv_caches) v.win_kv=shared(256*512*2);
        for (int i : {2,8,14,20}) {
            auto& c = e.kv_caches[i];
            size_t len = i == 20 ? 4096 : 2048;
            c.comp_kv = priv(len * 512 * 2);
            c.idx_k = priv(len * 128 * 2);
            if (i != 20) {
                c.comp_kv_st = shared(2048);
                c.comp_sc_st = shared(2048);
            }
        }
        auto scratch = shared(e.b_h.length);
        auto pass = [&](unsigned char v, bool write) {
            auto check = [&](id<MTLBuffer> b) {
                if (!b) return;
                assert(scratch.length>=b.length);
                auto cb = [e.mtl.queue commandBuffer];
                auto bl = [cb blitCommandEncoder];
                if (write) [bl fillBuffer:b range:NSMakeRange(0,b.length) value:v];
                else [bl copyFromBuffer:b sourceOffset:0 toBuffer:scratch destinationOffset:0 size:b.length];
                [bl endEncoding];
                [cb commit]; [cb waitUntilCompleted];
                assert(cb.status == MTLCommandBufferStatusCompleted);
                if (!write) {
                    const auto* ptr = static_cast<const unsigned char*>(scratch.contents);
                    for (size_t j=0; j<b.length; ++j) assert(ptr[j]==v);
                }
            };
            for (auto* list : {&e.kv_caches, &e.mtp_kv_caches})
                for (auto& c : *list)
                    for (id<MTLBuffer> b : {c.win_kv,c.comp_kv_st,c.comp_sc_st,c.comp_kv,c.idx_k})
                        check(b);
            for (id<MTLBuffer> b : {e.b_active_map,e.b_main_hidden,e.b_mtp_main_x}) check(b);
            for (id<MTLBuffer> b : {e.b_h,e.b_pre,e.b_x,e.b_inv_rms,e.b_eng_in[1]}) check(b);
            if (write) {
                e.live_tokens.assign(1027, v);
                e.engram.seq_cache.assign(2049, v + 1);
                e.kv_disk_last = 1000 * v;
                e.active_count = v+5;
                e.mtp_main_x_ready = (v==65);
                e.discarded66 = v%3;
                e.wrong107 = v+3;
            } else {
                assert(e.live_tokens == std::vector<int32_t>(1027, v));
                assert(e.engram.seq_cache == std::vector<int32_t>(2049, v+1));
                assert(e.kv_disk_last == 1000u * v);
                assert(e.active_count==v+5u && e.mtp_main_x_ready==(v==65));
                assert(e.discarded66==v%3u && e.wrong107==v+3);
            }
        };
        auto original = e.kv_caches[8].comp_kv;
        pass(65, true);
        e.eng_prefetch_grp = dispatch_group_create();
        e.eng_prefetch_M = 32;
        e.eng_prefetch_start = 101;
        assert(e.exchange_prefill_sequence());
        assert(e.eng_prefetch_M == 0 && !e.eng_prefetch_grp);
        assert(e.kv_caches[8].comp_kv != original);
        assert(e.kv_caches[8].comp_kv.storageMode == MTLStorageModePrivate);
        assert(e.mtp_kv_caches.size()==3 && e.kv_caches.size()==40);
        assert(e.live_tokens.empty() && e.engram.seq_cache.empty() && !e.kv_disk_last);
        assert(!e.active_count && !e.mtp_main_x_ready && e.wrong107==-1 && !e.discarded66);
        assert(e.b_h==spare);
        // A prefetch hit by the guest rotates the workspace while the
        // original layer-14 input must stay intact.
        std::swap(e.b_eng_in[1],e.b_eng_next[1]);
        pass(133, true);
        for (int i=0; i<4; ++i) {
            assert(e.exchange_prefill_sequence());
            assert((e.kv_caches[8].comp_kv==original)==(i%2==0));
            pass(i%2 ? 133 : 65, false);
        }
        // Invalid second-lane history must be detected before the active
        // lane truncates a previous draft or changes its n-gram history.
        e.has_mtp=true;
        e.second_topk=priv(256);
        e.second_rows=priv(256);
        assert(e.second_topk && e.second_rows);
        const auto a=e.live_tokens, b=e.spare.live;
        const auto seq=e.engram.seq_cache, peer=e.spare.seq;
        const int32_t pair[]={1,2,3,4};
        assert(e.paired(pair,4,1000,2,1028,nullptr)==-2);
        assert(e.paired(pair,4,1028,2,1000,nullptr)==-2);
        e.spare.seq.resize(999);
        assert(e.paired(pair,4,1000,2,1000,nullptr)==-2);
        e.spare.seq=peer;
        e.radius113=2.45f;
        assert(e.paired(pair,4,1000,2,1000,nullptr)==-1);
        assert(a==e.live_tokens && b==e.spare.live);
        assert(seq==e.engram.seq_cache && peer==e.spare.seq);
        // Exercise the real paired error path after both input rows have
        // been appended. No layers, weights or GPU dispatches are needed.
        e.cfg.num_layers=0;
        e.radius113=0;
        e.b_tok_ids=shared(sizeof(pair));
        e.mtl.queue=nil;
        assert(e.paired(pair,4,1000,2,1000,nullptr)==-2);
        assert(!e.mtl.ordered && e.live_tokens.size()==1002 && e.spare.live.size()==1002);
        assert(e.live_tokens.back()==2 && e.spare.live.back()==4);

        // Per-lane snapshot save/restore and isolation at B=2. Each lane owns
        // its KV and history; saving or restoring one lane never mutates the
        // other lane's buffers or live token bookkeeping.
        e.cfg.batch_decode = 2;
        e.cfg.num_layers = 40;
        e.layers.resize(40);
        for (int l : {2,8,14,20}) {
            e.layers[l].is_kv_source = true;
            e.layers[l].compress_ratio = l == 20 ? 1 : 2;
        }
        auto fill_current = [&](unsigned char v) {
            for (auto& c : e.kv_caches) std::memset([c.win_kv contents], v, 256u * 512u * 2u);
            for (auto& c : e.mtp_kv_caches) std::memset([c.win_kv contents], v, 256u * 512u * 2u);
            for (int l : {2,8,14}) {
                if (e.kv_caches[l].comp_kv_st)
                    std::memset([e.kv_caches[l].comp_kv_st contents], v, 512u * 4u);
                if (e.kv_caches[l].comp_sc_st)
                    std::memset([e.kv_caches[l].comp_sc_st contents], v, 512u * 4u);
            }
        };
        auto fill_spare = [&](unsigned char v) {
            for (auto& c : e.spare.kv) std::memset([c.win_kv contents], v, 256u * 512u * 2u);
            for (auto& c : e.spare.mtp) std::memset([c.win_kv contents], v, 256u * 512u * 2u);
            for (int l : {2,8,14}) {
                if (e.spare.kv[l].comp_kv_st)
                    std::memset([e.spare.kv[l].comp_kv_st contents], v, 512u * 4u);
                if (e.spare.kv[l].comp_sc_st)
                    std::memset([e.spare.kv[l].comp_sc_st contents], v, 512u * 4u);
            }
        };
        auto check_current = [&](unsigned char v) {
            for (auto& c : e.kv_caches) assert(((const unsigned char*)[c.win_kv contents])[0] == v);
            for (int l : {2,8,14})
                if (e.kv_caches[l].comp_kv_st)
                    assert(((const unsigned char*)[e.kv_caches[l].comp_kv_st contents])[5] == v);
        };
        auto check_spare = [&](unsigned char v) {
            for (auto& c : e.spare.kv) assert(((const unsigned char*)[c.win_kv contents])[0] == v);
            for (int l : {2,8,14})
                if (e.spare.kv[l].comp_kv_st)
                    assert(((const unsigned char*)[e.spare.kv[l].comp_kv_st contents])[5] == v);
        };
        assert(e.select_lane(0));
        fill_current(0x11);
        const std::vector<int32_t> seqA = {10,11,12,13,14};
        const std::vector<int32_t> seqB = {20,21,22,23,24};
        std::vector<int32_t> promptA = seqA, promptB = seqB;
        promptA.push_back(99); promptB.push_back(98);
        const size_t snaps = e.kv_snapshots.size();
        e.save_kv_snapshot(seqA, uint32_t(seqA.size()), false, false, nullptr, true, 0);
        assert(e.kv_snapshots.size() == snaps + 1);
        assert(e.select_lane(1));
        fill_current(0x22);
        e.live_tokens = seqB;
        e.engram.seq_cache.assign(seqB.begin(), seqB.end());
        assert(e.select_lane(0));
        // Save lane 1 while lane 0 is selected: explicit lane id reads the
        // parked lane without changing the current lane.
        e.save_kv_snapshot(seqB, uint32_t(seqB.size()), false, false, nullptr, true, 1);
        assert(e.kv_snapshots.size() == snaps + 2 && e.current_lane_id == 0);
        // Mutate both lanes after saving.
        fill_current(0x33);
        fill_spare(0x44);
        e.spare.live = {77,78};
        e.spare.seq = {55,56};
        // Restore lane 0: lane 1's parked KV/history stays untouched.
        bool seeded = true;
        assert(e.restore_best_prefix(promptA, seeded, false, nullptr, 0) == seqA.size());
        assert(!seeded && e.current_lane_id == 0);
        check_current(0x11);
        check_spare(0x44);
        assert(e.live_tokens == seqA && e.spare.live == std::vector<int32_t>({77,78}));
        // Restore lane 1 while lane 0 stays selected: lane 0 is untouched.
        assert(e.restore_best_prefix(promptB, seeded, false, nullptr, 1) == seqB.size());
        check_current(0x11);
        check_spare(0x22);
        assert(e.live_tokens == seqA && e.spare.live == seqB);
        // No snapshot save, restore or lane reset while any lane's GPU work
        // may still reference swapped buffers.
        e.gpu_inflight_lanes.store(3u);
        e.save_kv_snapshot(seqA, uint32_t(seqA.size()), false, false, nullptr, true, 0);
        assert(e.kv_snapshots.size() == snaps + 2);
        assert(e.restore_best_prefix(promptA, seeded, false, nullptr, 0) == 0);
        assert(!e.reset_lane(1));
        check_current(0x11);
        check_spare(0x22);
        e.gpu_inflight_lanes.store(0u);
        // Resetting the parked lane clears only that lane.
        assert(e.reset_lane(1));
        assert(e.spare.live.empty() && e.spare.seq.empty());
        check_current(0x11);
        check_spare(0x00);
        assert(e.live_tokens == seqA);
        // Per-lane disk markers follow the selected lane across exchange.
        e.set_lane_disk_last(0, 123);
        e.set_lane_disk_last(1, 456);
        assert(e.lane_disk_last(0) == 123 && e.lane_disk_last(1) == 456);
        assert(e.select_lane(1) && e.kv_disk_last == 456);
        assert(e.select_lane(0) && e.kv_disk_last == 123);
        std::puts("Two Metal sequences verified including residuals, normalization, rotated Engram input, KV, MTP, history, paired preflight and per-lane snapshots");
    }
}
