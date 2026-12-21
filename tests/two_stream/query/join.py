"""Add optional shared normalization and query projection to the two-stream test."""
import re

def once(s,a,b):
    if s.count(a)!=1:
        raise RuntimeError('Unexpected layout: '+a[:90])
    return s.replace(a,b)

def joined(h,s):
    h=once(h,'    double probe_gpu_ms = 0;', '''    bool join_query=true;
    id<MTLBuffer> packed_swa=nil, packed_comp=nil;
    double probe_gpu_ms = 0;''')
    s='#include "query_plan.hpp"\n'+s
    alloc='    b_qr            = mtl.alloc_private_rw('
    s=once(s,alloc,'''    packed_swa = mtl.alloc_private_rw(packed_query::capacity);
    packed_comp = mtl.alloc_private_rw(packed_query::capacity);
'''+alloc)
    start=s.index('int32_t DS41Engine::paired(')
    end=s.index('void DS41Engine::flush_mtp(',start)
    a=s[start:end]
    # Reject invalid positions before the engram lookup. Check subtraction to
    # avoid wrapping the sum near UINT32_MAX, even on the control path.
    a=once(a,'start_pos+split>cfg.max_seq_len ||\n            other_start+(M-split)>cfg.max_seq_len',
           '''start_pos>=cfg.max_seq_len ||
            other_start>=cfg.max_seq_len || split>cfg.max_seq_len-start_pos ||
            M-split>cfg.max_seq_len-other_start''')
    cb='        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];'
    a=once(a,cb,cb+'''
        if (join_query) {
            packed_query::Plan order;
            if (!packed_query::make(order,cfg.max_seq_len,M,split,start_pos,other_start,trunk,depth))
                std::abort();
            auto blit=[cb blitCommandEncoder];
            if (!blit) std::abort();
            for (unsigned c=0;c<2;++c) {
                id<MTLBuffer> src=c?freqs_comp:freqs_swa;
                id<MTLBuffer> dst=c?packed_comp:packed_swa;
                for (unsigned k=0;k<order.used;++k) {
                    const auto& part=order.part[k];
                    if (part.src+part.bytes>src.length || part.dst+part.bytes>dst.length) std::abort();
                    [blit copyFromBuffer:src sourceOffset:part.src toBuffer:dst
                          destinationOffset:part.dst size:part.bytes];
                }
            }
            [blit endEncoding];
        }''')
    anchor='            encode_hc_sinkhorn(mtl, enc, b_hc_mixes, L.hc_attn_scale'
    a=once(a,anchor,'''            unsigned projections=0;
            if (join_query) {
                if (!mtl.ordered || M>12u || !(mtl.dense&1u)) std::abort();
                NormParams NP{M,1280,1e-20f};
                mtl.set_pso(enc,PSO_q163_3);
                mtl.set_buf(enc,b_qr,0,0);mtl.set_buf(enc,L.q_norm,0,1);
                mtl.set_buf(enc,b_qr_norm,0,2);mtl.set_bytes(enc,&NP,sizeof(NP),3);
                mtl.disp_tg(enc,MTLSizeMake(M,1,1),MTLSizeMake(256,1,1));
            }
'''+anchor)
    a=once(a,'if(!hit234){\n                NormParams NP{cur_M, 1280, 1e-20f};',
             'if(!join_query && !hit234){\n                NormParams NP{cur_M, 1280, 1e-20f};')
    fn='            auto project_query=[&](){'
    a=once(a,fn,fn+'''
                if (join_query) {
                    if (!lane) {
                        if (projections++ || !dense_apply(mtl,enc,b_qr_norm,L.wq_b,b_q,M,0u,
                            L.compress_ratio ? packed_comp : packed_swa,0u,0u,1u)) std::abort();
                    } else if (projections!=1u) std::abort();
                    return;
                }''')
    a=once(a,'b_qr_norm, L.idx_wq_b, b_idx_q, cur_M);',
           'b_qr_norm, L.idx_wq_b, b_idx_q, cur_M, join_query ? base*1280u*2u : 0);')
    a,changes=re.subn(r'mtl\.set_buf\(enc,\s*b_q,\s*0,\s*0\)',
                      'mtl.set_buf(enc,b_q,join_query ? base*32768u*2u : 0,0)',a)
    if changes!=5 or a.count('mtl.set_buf(enc, b_q, 0, 4)')!=1:
        raise RuntimeError('Unexpected query read or write bindings')
    a=once(a,'            encode_wo_a(mtl, enc, b_attn_o,',
           '''            if (projections!=unsigned(join_query)) std::abort();
            encode_wo_a(mtl, enc, b_attn_o,''')
    return h,s[:start]+a+s[end:]
