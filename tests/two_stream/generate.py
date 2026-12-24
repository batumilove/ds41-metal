"""Build a standalone paired target verifier from the checked-out forward pass.

No switch is added to the production binary. Both single and paired methods
are compiled together. Only independent attention work is split. A change to
one of the referenced layouts must be audited before updating these guards.
"""
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parents[2]
src = root / 'src'
if sys.argv[1:] not in ([],['--drafts']):
    raise SystemExit('Usage: generate.py [--drafts]')
drafts = bool(sys.argv[1:])
out = root / ('build/duplex' if drafts else 'build/dual')
out.mkdir(parents=True, exist_ok=True)
h = (src/'engine.hpp').read_text()
s = (src/'engine.mm').read_text()
# Production may already expose the paired primitive after the ordinary
# engine methods. The diagnostic generator emits its own copy before the
# flush boundary, so remove that trailing production definition first.
_existing_pair = s.find('int32_t DS41Engine::paired(')
_flush = s.find('void DS41Engine::flush_mtp(')
if _existing_pair >= 0 and (_flush < 0 or _existing_pair > _flush):
    # The production definition reopens ds41 after the original namespace
    # closes. Remove that wrapper together with the trailing definition.
    _pair_ns = s.rfind('namespace ds41 {', 0, _existing_pair)
    if _pair_ns >= 0 and not s[_pair_ns + len('namespace ds41 {'):_existing_pair].strip():
        s = s[:_pair_ns]
    else:
        s = s[:_existing_pair]


def once(s, a, b):
    if s.count(a) != 1:
        raise RuntimeError('engine layout changed: '+a[:60])
    return s.replace(a,b)


def piece(a,b):
    left = s.index(a, forward)
    return s[left:s.index(b,left)]


decl = """int32_t paired(const int32_t* token_ids, uint32_t M, uint32_t start_pos,
                   uint32_t split, uint32_t other_start, double* gpu_ms_out)"""
if 'int32_t paired(' not in h:
    h = once(h, '    void wait_engram_prefetch();', '''    id<MTLBuffer> second_topk = nil, second_rows = nil;
    double probe_gpu_ms = 0;
    '''+decl+''';
    void wait_engram_prefetch();''')
# A four-layer diagnostic can exercise the second engram, the uncompressed
# source and the later independent indexer. These are synthetic stacks, and
# never substitute for all 40 layers in release qualification.
h = once(h, 'struct EngineConfig {', 'struct EngineConfig {\n    int test_layout = 0;')
a = s.index('        L.layer_id = i;')
b = s.index('        load_layer_common(mtl, repo, p, L);',a)
s = s[:a]+'''        int physical = i;
        if (cfg.num_layers == 4 && i >= 2) {
            if (cfg.test_layout == 14) physical = i+12;
            if (cfg.test_layout == 20) physical = i==2 ? 20 : 24;
        }
'''+re.sub(r'\bi\b','physical',s[a:b])+s[b:]
s = once(s,'bool overlap_l14 = (cfg.num_layers > 14);',
         'bool overlap_l14 = (cfg.num_layers > 14 || cfg.test_layout == 14);')
s = once(s,'if (i == 14 && overlap_l14)', 'if (layers[i].layer_id == 14 && overlap_l14)')
# The synthetic stack can put the ratio-one layer 20 in slot 2. The
# normal rollback table assumes slot 2 has a partially filled pair.
# Mirror the save path, which only snapshots ratio-two KV sources.
marker = '''        if (r2_layers[r] >= cfg.num_layers) continue;
        const float* sk ='''
s = once(s,marker,'''        if (r2_layers[r] >= cfg.num_layers) continue;
        const auto& source = layers[r2_layers[r]];
        if (!source.is_kv_source || source.compress_ratio != 2) continue;
        const float* sk =''')
if drafts:
    # The four-layer diagnostic observes the last three available residuals.
    # At 40 layers these are 37, 38 and 39, exactly as in the serving path.
    for before,after in [
        ('cfg.num_layers == 40 || cfg.num_layers == 0','cfg.num_layers == 40 || cfg.num_layers == 4'),
        ('i == 37 || i == 38 || i == 39','i >= cfg.num_layers-3'),
        ('uint32_t slot = uint32_t(i - 37);','uint32_t slot = uint32_t(i - (cfg.num_layers-3));'),
        ('i + 1 == 37 || i + 1 == 38 || i + 1 == 39','i + 1 >= cfg.num_layers-3'),
        ('has_mtp && cfg.num_layers==40 && !order235.empty()','has_mtp && !order235.empty()')
    ]:
        s=once(s,before,after)
    server=(src/'server.mm').read_text()
    shortlist=server[server.index('        // Build zero-quantization All-ASCII'):server.index('        ds41::DS41Engine eng;')]
    (out/'shortlist.inc').write_text(shortlist)
forward = s.index('int32_t DS41Engine::forward(')
end = s.index('void DS41Engine::flush_mtp(', forward)
dual = decl.replace('int32_t paired(', 'int32_t DS41Engine::paired(')+''' {
    @autoreleasepool {
        GpuLaneBusy lane_busy(gpu_inflight_lanes, 3u);
        if (gpu_context_failed) {
            failed113 = true;
            mtl.ordered = false;
            return -2;
        }
        if (!split || split>=M || M>12 || M>cfg.max_chunk || has_mtp || !cfg.load_lm_head ||
            spare.kv.size()!=kv_caches.size() || !spare.hidden || !spare.mtp_x ||
            !b_main_hidden || !b_mtp_main_x || start_pos>=cfg.max_seq_len ||
            other_start>=cfg.max_seq_len || split>cfg.max_seq_len-start_pos ||
            M-split>cfg.max_seq_len-other_start || !second_topk || !second_rows ||
            !token_ids || radius113!=0.f)
            return -1;
        // A gap cannot be recovered by ordinary forward(), which would
        // fill missing history with padding. Reject before changing either lane.
        const bool lane0_gap = live_tokens.size()<start_pos || engram.seq_cache.size()<start_pos;
        const bool lane1_gap = spare.live.size()<other_start || spare.seq.size()<other_start;
        if (lane0_gap || lane1_gap) {
            if (cfg.batch_decode < 2u || (lane0_gap && lane1_gap)) return -2;
            return lane0_gap ? -3 : -4;
        }
        auto t0 = std::chrono::steady_clock::now();
        const bool return_all_logits=true, seed_mtp_kv=false, greedy_only=false;
        constexpr int ced_mode=0;
        const std::vector<EncodedImageSpan>* image_spans=nullptr;
        constexpr bool is_tree=false;
        constexpr uint32_t n_alt=0, tree_trunk=0, leaf_depth=1;
        dispatch_group_t eng_grp=nullptr;
        mtl.ordered=true;
        wait_engram_prefetch();
        // Each stream owns its compressed n-gram history. Only the destination
        // for this step's lookup vectors is packed. No cross-stream n-grams.
        for (unsigned lane=0; lane<2; ++lane) {
            const uint32_t a = lane ? split : 0;
            const uint32_t w = lane ? M-split : split;
            const uint32_t pos = lane ? other_start : start_pos;
            auto& live = lane ? spare.live : live_tokens;
            // A preceding speculative verification may have left uncommitted
            // tail rows in the lane's bookkeeping vector. The next target
            // step is authoritative at its committed position, so discard
            // that tail before appending this step's rows.
            if (live.size() > pos) live.resize(pos);
            live.insert(live.end(),token_ids+a,token_ids+a+w);
            if (lane) engram.seq_cache.swap(spare.seq);
            engram.update_tokens(token_ids+a,w,pos);
            for (unsigned k=0; k<2; ++k) {
                if (cfg.num_layers <= (k ? 14 : 1) && !(k && cfg.test_layout==14)) continue;
                auto* dst=static_cast<uint16_t*>(b_eng_in[k].contents)+6144u*a;
                engram.fetch_engram_bf16(k,pos,w,dst);
            }
            if (lane) engram.seq_cache.swap(spare.seq);
        }
'''
dual += piece('        std::memcpy([b_tok_ids contents]', '        id<MTLBuffer> shared_comp_kv')
encoder = '        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];'
dual = once(dual,encoder,encoder+'''
        if (!enc) {
            mtl.ordered=false;
            return -2;
        }''')
dual += '''        id<MTLBuffer> comp[2]={b_dummy,b_dummy}, index[2]={b_dummy,b_dummy};
        uint32_t topk[2]={0,0};
        bool ready[2]={false,false}, pre_already_ready=false, ced_encoder_only=false;
        for (int i=0; i<cfg.num_layers; ++i) {
            const auto& L=layers[i];
            id<MTLBuffer> freqs=(L.compress_ratio>0) ? freqs_comp : freqs_swa;
'''
dual += piece('            if (L.engram_slot >= 0)', '            // WAVE 1:')
dual += '''            constexpr bool hit234=false, layer20_ced_precomputed=false;
            if (!pre_already_ready) {
'''
dual += piece('                encode_hc_rms(mtl, enc, cur_h, b_inv_rms, cur_M);', '            uint32_t comp_len = 0')
# The target's RMS and dense layers consume one packed row array. Neither
# projection here uses sequence positions. Separate rotation happens later.
projection = piece('            if(!hit234)encode_hc_dots', '            // Only small ordered batches')
projection = projection.replace('if (do_kv_src)', 'if (L.is_kv_source)').replace('if (ratio == 2)', 'if (L.compress_ratio == 2)').replace('if (do_idx_src)', 'if (L.is_index_source)')
dual += projection
dual += '''            encode_hc_sinkhorn(mtl, enc, b_hc_mixes, L.hc_attn_scale, L.hc_attn_base, nxt_pre, b_post, b_comb, cur_M);
            membar(mtl,enc);
            for (unsigned lane=0; lane<2; ++lane) {
                const size_t base = lane ? split : 0;
                const uint32_t cur_M=lane ? M-split : split;
                const uint32_t cur_start_pos=lane ? other_start : start_pos;
                const uint32_t eff_trunk=cur_M;
                auto& C=lane ? spare.kv[i] : kv_caches[i];
                auto& shared_topk_len=topk[lane];
                auto& ready318=ready[lane];
                auto& shared_comp_kv=comp[lane];
                auto& shared_idx_k=index[lane];
                size_t shared_alt_comp_off=0, shared_alt_idx_off=0;
                uint32_t shared_alt_comp_pos=0xffffffffu;
                id<MTLBuffer> b_idx_topk = lane ? second_topk : this->b_idx_topk;
                id<MTLBuffer> packed_rows = lane ? second_rows : mtl.rows318;
'''
dual += piece('            uint32_t comp_len = 0', '            if(!hit234)encode_hc_dots')
attention = piece('            // Only small ordered batches', '            encode_wo_a(mtl, enc, b_attn_o')
attention = '\n'.join(l for l in attention.splitlines() if 'encode_hc_sinkhorn(' not in l)
attention = attention.replace('mtl.rows318','packed_rows')
# The compressor's second projection buffer becomes scratch for idx_k
# after pooling. Keep that later scratch at zero for each independent lane.
for name, size, slot, expected in [
        ('b_qr', '1280*2', 0,1), ('b_kv','512*2',0,1),
        ('b_comp_kv_raw','512*(ratio==2?4:2)',0,5),
        ('b_comp_gate_raw','512*4',1,4),('b_idx_w','32*2',2,2),
        ('b_attn_o','64*512*2',6,2),('b_attn_o','64*512*2',5,2)]:
    pattern = rf'mtl\.set_buf\(enc,\s*{name},\s*0,\s*{slot}\)'
    attention,n = re.subn(pattern, f'mtl.set_buf(enc,{name},base*{size},{slot})',attention)
    if n!=expected:
        raise RuntimeError(f'check {name} slot {slot}, {n} bindings instead of {expected}')
# All rows in this experiment are committed. No speculative tree or draft
# rollback buffers are consumed. When the two requests have different lengths
# their window writes, positions, top-k reuse and r2 tails are independent.
dual += attention+'''
                membar(mtl,enc);
            }
'''
dual += s[s.index('            encode_wo_a(mtl, enc, b_attn_o', forward):end]
if drafts:
    dual=once(dual,'M>cfg.max_chunk || has_mtp ||','M>cfg.max_chunk || !has_mtp ||')
    # Rejected prefixes need the correct lane's odd compressed KV tail.
    for field in ('kv','gt'):
        name='b_r2_snap_'+field+'[rs] offset:'
        dual=once(dual,name+'0',name+'base*512u*4u')
    # Split both pending hidden tensors before the queue signals completion.
    # Rows excluded by a later rejection remain available to the ordinary
    # draft path. It receives the same pending/discarded counts as in serial.
    marker='        [enc endEncoding];\n        [cb commit];'
    dual=once(dual,marker,'''        [enc endEncoding];
        auto blit=[cb blitCommandEncoder];
        if (!mtp_main_x_ready || !blit) {
            mtl.ordered=false;
            return -2;
        }
        [blit copyFromBuffer:b_main_hidden sourceOffset:split*15360u*2u
                    toBuffer:spare.hidden destinationOffset:0 size:(M-split)*15360u*2u];
        [blit copyFromBuffer:b_mtp_main_x sourceOffset:split*5120u*2u
                    toBuffer:spare.mtp_x destinationOffset:0 size:(M-split)*5120u*2u];
        [blit endEncoding];
        spare.projected=true;
        [cb commit];''')
# Record both Engram splits, the optional prefill checkpoint before
# layer eight and the final command buffer. Only the final wait publishes
# a step time. The paired decode path has no prefill checkpoint.
serial = s[forward:end]
serial = once(serial,'        bool overlap_l1  =', '''        id<MTLCommandBuffer> earlier[3]={nil,nil,nil};
        unsigned pieces=0;
        bool overlap_l1  =''')
split = '\n                [cb commit];'
if serial.count(split)!=3 or serial.count('[cb commit];')!=4 or dual.count('[cb commit];')!=1:
    raise RuntimeError('Audit the verifier command buffer boundaries')
serial = serial.replace(split,'''
                if (pieces>=3) std::abort();
                earlier[pieces++]=cb; [cb commit];''')
marker = '\n        if (eng_grp) dispatch_group_wait(eng_grp, DISPATCH_TIME_FOREVER);'
timing = '''
        probe_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime)*1e3;
        if (cb.status!=MTLCommandBufferStatusCompleted) std::abort();'''
serial = once(serial, marker, marker+timing+'''
        for (unsigned p=0; p<pieces; ++p) {
            auto c=earlier[p];
            if (c.status!=MTLCommandBufferStatusCompleted) std::abort();
            probe_gpu_ms += (c.GPUEndTime-c.GPUStartTime)*1e3;
        }''')
# A failed shared command can leave both histories partially updated.
# The paired pass always uses full scores, so no interval-index restoration.
a=dual.index('        if(short113 && cb.status!=MTLCommandBufferStatusCompleted){')
b=dual.index('        double ms = std::chrono',a)
dual=dual[:a]+r'''        probe_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime)*1e3;
        const auto* ids=static_cast<const int32_t*>(b_argmax.contents);
        if (!check_cb_done(cb, "Metal paired forward")) {
            wait_engram_prefetch();
            return -2;
        }
        if (std::any_of(ids,ids+M,[](int32_t id){ return uint32_t(id)>=129280u; })) {
            if (cfg.batch_decode >= 2u) {
                const bool bad0=std::any_of(ids,ids+split,[](int32_t id){ return uint32_t(id)>=129280u; });
                const bool bad1=std::any_of(ids+split,ids+M,[](int32_t id){ return uint32_t(id)>=129280u; });
                if (bad0 != bad1) {
                    std::fprintf(stderr,"[dual] Metal verification failed on lane %d\n", bad0 ? 0 : 1);
                    mtl.ordered=false;
                    return bad0 ? -3 : -4;
                }
            }
            std::fprintf(stderr,"[dual] Metal verification failed, discarding both sequences\n");
            mtl.ordered=false;
            return -2;
        }
'''+dual[b:]
s = s[:forward]+serial+dual+s[end:]
# Same output observation buffer for both methods, after the last RMS.
s = once(s,'b_x             = mtl.alloc_private_rw','b_x             = mtl.alloc_shared')
if s.count('{') != s.count('}'):
    raise RuntimeError('generated engine has unbalanced braces')
if s.count('int32_t DS41Engine::paired(') != 1:
    raise RuntimeError('generated engine must contain exactly one paired definition')
if not s.rstrip().endswith('} // namespace ds41'):
    raise RuntimeError('generated engine missing namespace terminator')
(out/'engine.hpp').write_text(h)
(out/'engine.mm').write_text(s)
