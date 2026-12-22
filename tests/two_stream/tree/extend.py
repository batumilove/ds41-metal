"""Add alternate leaves only to an isolated two-stream verifier.

The lanes share projection work and serially reuse temporary attention
scratch. Each lane owns its history, carried offsets and commit buffers.
"""

def once(s,a,b):
    if s.count(a)!=1:
        raise RuntimeError("Unexpected verifier layout at "+a[:72])
    return s.replace(a,b)

def engine(h,s):
    decl='uint32_t split, uint32_t other_start, double* gpu_ms_out)'
    signature='''uint32_t split, uint32_t other_start, double* gpu_ms_out,
                   const uint32_t* trunk, const uint32_t* depth)'''
    h=once(h,decl,signature)
    h=once(h,'    double probe_gpu_ms = 0;', '''    id<MTLBuffer> second_tree_kv=nil, second_tree_idx=nil;
    double probe_gpu_ms = 0;''')
    s=once(s,decl,signature)
    start=s.index('int32_t DS41Engine::paired(')
    end=s.index('void DS41Engine::flush_mtp(',start)
    a=s[start:end]
    a=once(a,'''        constexpr bool is_tree=false;
        constexpr uint32_t n_alt=0, tree_trunk=0, leaf_depth=1;''',
    '''        if (!trunk || !depth || !second_tree_kv || !second_tree_idx)
            std::abort();
        size_t alt_co[2]={},alt_io[2]={};
        uint32_t alt_p[2]={0xffffffffu,0xffffffffu};''')
    a=once(a,'''            live.insert(live.end(),token_ids+a,token_ids+a+w);''',
    '''            const uint32_t n=trunk[lane], d=depth[lane];
            if (!n || n>w || w-n>2 || !d || (n<w && d>=n) || (n==w && d!=1))
                std::abort();
            live.insert(live.end(),token_ids+a,token_ids+a+n);''')
    a=once(a,'engram.update_tokens(token_ids+a,w,pos);','engram.update_tokens(token_ids+a,n,pos);')
    a=once(a,'engram.fetch_engram_bf16(k,pos,w,dst);',
    '''if (n==w) engram.fetch_engram_bf16(k,pos,w,dst);
                else engram.fetch_engram_tree_bf16(k,pos,n,token_ids+a+n,w-n,dst,d);''')
    a=once(a,'                const uint32_t eff_trunk=cur_M;', '''                const uint32_t eff_trunk=trunk[lane];
                const uint32_t n_alt=cur_M-eff_trunk;
                const bool is_tree=n_alt!=0, is_prefill=cur_M>8;
                const uint32_t tree_trunk=is_tree?eff_trunk:0, leaf_depth=depth[lane];
                id<MTLBuffer> b_tree_comp_kv=lane?second_tree_kv:this->b_tree_comp_kv;
                id<MTLBuffer> b_tree_idx_k=lane?second_tree_idx:this->b_tree_idx_k;''')
    a=once(a,'''                size_t shared_alt_comp_off=0, shared_alt_idx_off=0;
                uint32_t shared_alt_comp_pos=0xffffffffu;''',
    '''                // Non-source layers reuse the same branch as their KV source.
                auto& shared_alt_comp_off=alt_co[lane];
                auto& shared_alt_idx_off=alt_io[lane];
                auto& shared_alt_comp_pos=alt_p[lane];''')
    s=s[:start]+a+s[end:]
    # The generated test relocates layer 20 into slot 2. Source scratch
    # uses the stack slot in both methods, including the serial control.
    commit='uint32_t alt_pos, uint32_t trunk_len, uint32_t leaf_depth)'
    ext='''uint32_t alt_pos, uint32_t trunk_len, uint32_t leaf_depth,
                         uint32_t packed_base'''
    h=once(h,commit,ext+'=0)')
    s=once(s,commit,ext+')')
    left=s.index('void DS41Engine::commit_tree_alt(')
    right=s.index('void DS41Engine::draft_mtp(', left)
    v=s[left:right]
    v=once(v,'if (alt_idx >= 2u) return;', '''if (alt_idx>=2u || !leaf_depth || leaf_depth>=trunk_len ||
        packed_base+trunk_len+alt_idx>=12u) std::abort();
    // Snapshots and sampled logits still use packed row numbers. The
    // hidden tensors have already been moved to lane-local storage.
    id<MTLBuffer> saved_kv=packed_base?second_tree_kv:b_tree_comp_kv;
    id<MTLBuffer> saved_idx=packed_base?second_tree_idx:b_tree_idx_k;''')
    v=once(v,'rollback_r2_tail(trunk_len + alt_idx, true);',
           'rollback_r2_tail(packed_base + trunk_len + alt_idx, true);')
    i=v.index('        if ((alt_pos & 1u) == 1u) {')
    j=v.index('        if (has_mtp) {',i)
    v=v[:i]+'''        const int source[4]={2,8,14,20};
        for (unsigned r=0;r<4;++r) {
            const int l=source[r];
            if (l>=cfg.num_layers || !layers[l].is_kv_source) continue;
            const unsigned ratio=layers[l].compress_ratio;
            if (ratio!=1 && ratio!=2) std::abort();
            if (ratio==2 && !(alt_pos&1u)) continue;
            const size_t src=2u*r+alt_idx,dst=alt_pos/ratio;
            [blit copyFromBuffer:saved_kv sourceOffset:src*1024
                    toBuffer:kv_caches[l].comp_kv destinationOffset:dst*1024 size:1024];
            [blit copyFromBuffer:saved_idx sourceOffset:src*256
                    toBuffer:kv_caches[l].idx_k destinationOffset:dst*256 size:256];
        }
'''+v[j:]
    v=once(v,'[cb waitUntilCompleted];','''[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted)std::abort();''')
    s=s[:left]+v+s[right:]
    return h,s
