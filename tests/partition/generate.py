"""Generate an offline layer-boundary round trip. Never linked into the server."""
from pathlib import Path
import re

root=Path(__file__).resolve().parents[2]
out=root/'build/partition'
out.mkdir(parents=True,exist_ok=True)
h=(root/'src/engine.hpp').read_text()
s=(root/'src/engine.mm').read_text()


def once(text,a,b):
    if text.count(a)!=1:
        raise RuntimeError('Engine layout changed at '+a[:64])
    return text.replace(a,b)


h='#include "frame.hpp"\n'+once(h,'    void wait_engram_prefetch();','''    bool test_partition = false;
    partition::Plan expected_frame{};
    uint64_t frames_received = 0, frame_bytes = 0;
    void wait_engram_prefetch();''')
# Four-layer mode exercises the physical second engram and its next layer.
# Keep the logical KV-source slot at index two for the reduced test model.
a=s.index('        L.layer_id = i;')
b=s.index('        load_layer_common(mtl, repo, p, L);',a)
s=s[:a]+'''        const int physical=cfg.num_layers==4 && i>=2 ? i+12 : i;
'''+re.sub(r'\bi\b','physical',s[a:b])+s[b:]
# The isolated prefix producer needs layer 20's normalization and the
# compressor and index keys, but none of its query or expert weights.
# These changes apply solely to the verifier and only to its 21-layer mode.
s=once(s,'    norm_w  = load_buf(mtl, repo, "norm.weight");',
         '    if (cfg.num_layers!=21) norm_w = load_buf(mtl, repo, "norm.weight");')
s=once(s,'        load_layer_common(mtl, repo, p, L);',
         '''        if(cfg.num_layers==21 && i==20) {
            L.attn_norm=load_buf(mtl,repo,p+"attn_norm.weight");
        } else load_layer_common(mtl, repo, p, L);''')
s=once(s,'        if (L.is_index_source) {\n            L.idx_wq_b',
         '        if (L.is_index_source && !(cfg.num_layers==21 && i==20)) {\n            L.idx_wq_b')
s=once(s,'        mtl.ordered=(return_all_logits || gpu_ms_out!=nullptr) && M<=12;',
         '''        if(cfg.num_layers==21 && (ced_mode!=1 || !cfg.ced_prefill || cfg.load_lm_head ||
                cfg.load_vision || has_mtp || seed_mtp_kv || image_spans || trunk_len ||
                return_all_logits || M>cfg.max_chunk || M<=128 || start_pos>cfg.max_seq_len-M))
            std::abort();
        mtl.ordered=(return_all_logits || gpu_ms_out!=nullptr) && M<=12;''')
s=once(s,'bool overlap_l14 = (cfg.num_layers > 14);',
         'bool overlap_l14 = (cfg.num_layers > 14 || cfg.num_layers == 4);')
s=once(s,'b_x             = mtl.alloc_private_rw','b_x             = mtl.alloc_shared')
s=once(s,'        if (eng_grp) dispatch_group_wait(eng_grp, DISPATCH_TIME_FOREVER);\n        if(short113 && cb.status!=MTLCommandBufferStatusCompleted){',
         '''        if (eng_grp) dispatch_group_wait(eng_grp, DISPATCH_TIME_FOREVER);
        if(cb.status!=MTLCommandBufferStatusCompleted)std::abort();
        if(short113 && cb.status!=MTLCommandBufferStatusCompleted){''')
needle='''            } else if (i == 14 && overlap_l14) {
                [enc endEncoding];
                [cb commit];
                cb = [mtl.queue commandBuffer];
                [cb encodeWaitForEvent:chunk_event14 value:l14_ev];'''
s=once(s,needle,'''            } else if (layers[i].layer_id == 14 && overlap_l14) {
                [enc endEncoding];
                if (test_partition) {
                    if (cur_start_pos!=start_pos || cur_M!=M || has_img_in_chunk || pre_already_ready ||
                        !layers[i].is_kv_source || !layers[i].is_index_source ||
                        layers[i].engram_slot!=1 || layers[i].compress_ratio!=2) std::abort();
                    const size_t n=size_t(M)*partition::residual;
                    const size_t d=size_t(M)*partition::mixing;
                    id<MTLBuffer> outgoing=mtl.alloc_shared(n+d),incoming=mtl.alloc_shared(n+d);
                    if(!outgoing || !incoming)std::abort();
                    id<MTLBlitCommandEncoder> pack=[cb blitCommandEncoder];
                    [pack copyFromBuffer:cur_h sourceOffset:0 toBuffer:outgoing destinationOffset:0 size:n];
                    [pack copyFromBuffer:cur_pre sourceOffset:0 toBuffer:outgoing destinationOffset:n size:d];
                    [pack endEncoding];
                    // Overwrite both residuals and prevent accidental reuse of
                    // the preceding projection, norms or sparse index source.
                    id<MTLBlitCommandEncoder> clear=[cb blitCommandEncoder];
                    [clear fillBuffer:cur_h range:NSMakeRange(0,n) value:0xcc];
                    [clear fillBuffer:cur_pre range:NSMakeRange(0,d) value:0xcc];
                    [clear fillBuffer:b_x range:NSMakeRange(0,size_t(M)*10240) value:0xcc];
                    [clear fillBuffer:b_inv_rms range:NSMakeRange(0,size_t(M)*4) value:0xcc];
                    [clear endEncoding];
                    [cb commit];[cb waitUntilCompleted];
                    if (cb.status!=MTLCommandBufferStatusCompleted)std::abort();
                    partition::Plan actual{expected_frame.stream,expected_frame.epoch,expected_frame.step,
                        start_pos,M,is_tree?trunk_len:0u,is_tree?leaf_depth:0u};
                    partition::Bytes packet;
                    if(!partition::pack(actual,{token_ids,M},{(const uint8_t*)outgoing.contents,n+d},packet)
                       || !partition::receive(expected_frame,{token_ids,M},packet,{(uint8_t*)incoming.contents,n+d})
                       || std::memcmp(outgoing.contents,incoming.contents,n+d))std::abort();
                    ++frames_received;frame_bytes+=packet.size();
                    shared_comp_kv=b_dummy;shared_idx_k=b_dummy;
                    shared_alt_comp_off=shared_alt_idx_off=0;
                    shared_alt_comp_pos=0xffffffffu;shared_topk_len=0;ready318=false;
                    cb=[mtl.queue commandBuffer];
                    id<MTLBlitCommandEncoder> unpack=[cb blitCommandEncoder];
                    [unpack copyFromBuffer:incoming sourceOffset:0 toBuffer:cur_h destinationOffset:0 size:n];
                    [unpack copyFromBuffer:incoming sourceOffset:n toBuffer:cur_pre destinationOffset:0 size:d];
                    [unpack endEncoding];
                } else {
                    [cb commit];
                    cb = [mtl.queue commandBuffer];
                }
                [cb encodeWaitForEvent:chunk_event14 value:l14_ev];''')
(out/'engine.hpp').write_text(h)
(out/'engine.mm').write_text(s)
