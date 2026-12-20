#pragma once
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dispatch/dispatch.h>

namespace ds41 {

enum PsoId : uint32_t {
    PSO_hc_mixes_dots_multi,
    PSO_moe_gate_scores_multi,
    PSO_bf16_gemv_multi_f32,
    PSO_bf16_gemv_multi_bf16,
    PSO_mapped_draft_5,
    PSO_mapped_draft_7,
    PSO_mapped_draft_9,
    PSO_mapped_draft_11,
    PSO_exact_index_select,
    PSO_pack_head12,
    PSO_head12_m1_g4,
    PSO_head12_m2_g4,
    PSO_head12_m3_g4,
    PSO_head12_m4_g4,
    PSO_head12_m5_g4,
    PSO_head12_m6_g4,
    PSO_head12_m7_g4,
    PSO_head12_m8_g4,
    PSO_head12_m9_g4,
    PSO_head12_m10_g4,
    PSO_head12_m11_g4,
    PSO_head12_m12_g4,
    PSO_route_compact,
    PSO_activation_signature,
    PSO_stable_moe_build_buckets_and_tiles_v8,
    PSO_stable_moe_build_buckets_and_tiles_v13,
    PSO_reduce_top3_parallel,
    PSO_tile_softmax,
    PSO_qa_2_1,
    PSO_va_4_2,
    PSO_qk_1_1_1,
    PSO_qk_2_1_1,
    PSO_qk_3_2_0,
    PSO_qk_4_2_1,
    PSO_qk_5_2_1,
    PSO_qk_6_2_1,
    PSO_qk_7_2_1,
    PSO_qk_8_2_1,
    PSO_qk_9_2_0,
    PSO_qk_10_1_0,
    PSO_qk_11_1_1,
    PSO_qk_12_1_0,
    PSO_sh_mma_1_16_2,
    PSO_sh_mma_2_16_2,
    PSO_sh_mma_2_8_1,
    PSO_rs_fused_k3,
    PSO_rs_fused_k6,
    PSO_m16_w13_2_2_6_1,
    PSO_m16_w2_4_1_4_1,
    PSO_dense19_query_2_4_1_0,
    PSO_dense19_query_3_4_2_1,
    PSO_dense19_query_4_2_1_1,
    PSO_dense19_query_5_2_1_0,
    PSO_dense19_query_7_2_1_0,
    PSO_dense19_group_2_4_1_1,
    PSO_dense19_group_3_4_2_1,
    PSO_dense19_group_4_2_1_1,
    PSO_dense19_group_5_2_1_1,
    PSO_dense19_group_7_2_1_0,
    PSO_dense19_share_3_4_2_1,
    PSO_dense19_share_4_4_1_1,
    PSO_dense19_share_5_2_1_0,
    PSO_fp8_gemv_v12_m8,
    PSO_shared_w13_v4_m1,
    PSO_moe_gate_scores_ordered,
    PSO_vec30a_query_8_2_1_1,
    PSO_vec30b_query_9_2_1_0,
    PSO_vec30a_query_10_2_1_1,
    PSO_vec30b_group_8_2_1_1,
    PSO_vec30b_group_9_2_1_0,
    PSO_vec30b_project_8_2_1_1,
    PSO_vec30b_project_9_2_1_0,
    PSO_vec30a_project_10_2_1_1,
    PSO_vec30b_share_8_2_1_0,
    PSO_vec30b_share_9_2_1_0,
    PSO_vec30b_share_10_2_1_1,
    PSO_strips33b_query_11_2_1_0_2_1,
    PSO_strips33b_query_12_2_1_0_2_1,
    PSO_strips33b_group_10_2_1_1_2_1,
    PSO_strips33b_group_11_2_1_1_2_1,
    PSO_strips33b_group_12_2_1_1_2_1,
    PSO_strips33b_project_11_2_1_1_2_1,
    PSO_strips33b_project_12_2_1_1_2_1,
    PSO_strips33b_share_11_2_1_0_2_1,
    PSO_strips33b_share_12_2_1_0_2_1,
    PSO_stripe_fuse_2_1_1_2_0,
    PSO_stripe_fuse_3_1_1_2_0,
    PSO_stripe_fuse_4_1_1_2_0,
    PSO_stripe_fuse_5_1_1_2_0,
    PSO_stripe_fuse_10_2_2_3_1,
    PSO_stripe_fuse_11_2_2_3_1,
    PSO_stripe_fuse_12_2_2_3_1,
    PSO_stripe_shared_7_2_1_1_0,
    PSO_stripe_shared_8_1_1_1_0,
    PSO_stripe_shared_9_1_2_1_1,
    PSO_stripe_shared_10_1_2_1_1,
    PSO_stripe_shared_11_2_2_1_0,
    PSO_stripe_shared_12_2_2_1_0,
    PSO_subset37_m5,
    PSO_subset37_m7,
    PSO_subset37_m9,
    PSO_subset37_m11,
    PSO_restore37,
    PSO_gate39_2_4_0,
    PSO_short44_4_0_0_0,
    PSO_short44_2_0_1_1,
    PSO_rs_a_8,
    PSO_rs_m_8_k3,
    PSO_rs_m_8_k6,
    PSO_rs_finish_8,
    PSO_analyze78,
    PSO_compact78,
    PSO_verify78,
    PSO_dense78_query_1_2_1_1_9,
    PSO_dense78_query_2_2_1_1_9,
    PSO_dense78_query_3_2_1_1_9,
    PSO_dense78_query_4_2_1_1_9,
    PSO_dense78_query_5_4_1_1_9,
    PSO_dense78_query_6_4_1_1_9,
    PSO_dense78_query_7_4_1_1_9,
    PSO_dense78_group_1_2_1_1_9,
    PSO_dense78_group_2_2_1_1_9,
    PSO_dense78_group_3_2_1_1_9,
    PSO_dense78_group_4_2_1_1_9,
    PSO_dense78_group_5_4_1_1_9,
    PSO_dense78_group_6_4_1_1_9,
    PSO_dense78_group_7_4_1_1_9,
    PSO_dense78_project_1_2_1_1_9,
    PSO_dense78_project_2_2_1_1_9,
    PSO_dense78_project_3_2_1_1_9,
    PSO_dense78_project_4_2_1_1_9,
    PSO_dense78_project_5_4_1_1_9,
    PSO_dense78_project_6_4_1_1_9,
    PSO_dense78_project_7_4_1_1_9,
    PSO_s69_w13_2_2_6_1,
    PSO_s69_w2_4_1_4_1,
    PSO_mark66,
    PSO_aux66,
    PSO_dspark_aux66,
    PSO_idx93_1024_11_1_1_0,
    PSO_q94_2_1_8_2_0_0,
    PSO_v94_2_2_5_1_0,
    PSO_partial100_4_0_0_0_0,
    PSO_partial100_2_2_1_0_0,
    PSO_q101_2_1_8_2_0,
    PSO_v101_2_2_2_1_0,
    PSO_v101_4_2_2_0_0,
    PSO_compare107,
    PSO_bias107,
    PSO_draft114_8_4_4_0,
    PSO_anchor108,
    PSO_gather108,
    PSO_refine108,
    PSO_interval108_5,
    PSO_transpose110,
    PSO_reorder109_5,
    PSO_mul109_5_2,
    PSO_mul109_5_3,
    PSO_mul109_5_4,
    PSO_mul109_5_5,
    PSO_mul109_5_6,
    PSO_mul109_5_7,
    PSO_mul109_5_8,
    PSO_mul109_5_9,
    PSO_mul109_5_10,
    PSO_mul109_5_11,
    PSO_mul109_5_12,
    PSO_mark123_4_0,
    PSO_band125_w13_9,
    PSO_sum155_13_rs_a_8,
    PSO_sum155_13_rs_m_8_k6,
    PSO_q163_3,
    PSO_kv163_3,
    PSO_anchor219,
    PSO_refine219,
    PSO_solo219,
    PSO_prime234,
    PSO_apply234,
    PSO_save234,
    PSO_get234,
    PSO_layout283,
    PSO_prepare280,
    PSO_order283,
    PSO_dot283_1,
    PSO_dot283_2,
    PSO_dot283_3,
    PSO_dot283_4,
    PSO_dot283_5,
    PSO_dot283_6,
    PSO_dot283_7,
    PSO_dot283_8,
    PSO_dot283_9,
    PSO_dot283_10,
    PSO_dot283_11,
    PSO_dot283_12,
    PSO_finish283,
    PSO_pair_gates272,
    PSO_apply_gates272,
    PSO_verify_gates272,
    PSO_prefill_gates272_16,
    PSO_prefill_gates272_32,
    PSO_single_gates272,
    PSO_common97_1_1_9,
    PSO_dense78_share_1_2_1_1_9,
    PSO_common97_2_1_9,
    PSO_dense78_share_2_2_1_1_9,
    PSO_read318_8_1,
    PSO_many318_8_1,
    PSO_few318_8_1,
    PSO_pack318_8_1,
    PSO_lengths345,
    PSO_compact345,
    PSO_verify342,
    PSO_small345_2_query_1_2_1_1_9,
    PSO_small345_2_query_2_2_1_1_9,
    PSO_small345_2_query_3_2_1_1_9,
    PSO_small345_2_group_1_2_1_1_9,
    PSO_small345_2_group_2_2_1_1_9,
    PSO_small345_2_group_3_2_1_1_9,
    PSO_small345_2_project_1_2_1_1_9,
    PSO_small345_2_project_2_2_1_1_9,
    PSO_small345_2_project_3_2_1_1_9,
    PSO_g400_2_1_1,
    PSO_g400_2_1_2,
    PSO_g400_2_1_3,
    PSO_g400_2_1_4,
    PSO_d400_4_1_1,
    PSO_d400_4_1_2,
    PSO_d400_4_1_3,
    PSO_d400_4_1_4,
    PSO_route_short_prefill,
    PSO_prefill_gates_8,
    PSO_prefill_down_8,
    PSO_prefill_down_16,
    PSO_pack_fp8_mma,
    PSO_packed_linear_1,
    PSO_packed_linear_2,
    PSO_packed_group_1,
    PSO_packed_group_2,
    PSO_packed_query_1,
    PSO_packed_query_2,
    PSO_bf16_add_bias_inplace,
    PSO_bf16_add_residual_bias_inplace,
    PSO_bf16_gelu_bias_inplace,
    PSO_bf16_gemm_prefill_mpp_moe_gate,
    PSO_bf16_gemm_prefill_mpp_to_bf16,
    PSO_bf16_gemm_prefill_mpp_to_f32,
    PSO_bf16_gemv_to_bf16,
    PSO_bf16_gemv_to_f32,
    PSO_bf16_head_fast_argmax_m10,
    PSO_bf16_head_fast_argmax_m11,
    PSO_bf16_head_fast_argmax_m12,
    PSO_bf16_head_fast_argmax_m2,
    PSO_bf16_head_fast_argmax_m3,
    PSO_bf16_head_fast_argmax_m4,
    PSO_bf16_head_fast_argmax_m5,
    PSO_bf16_head_fast_argmax_m6,
    PSO_bf16_head_fast_argmax_m7,
    PSO_bf16_head_fast_argmax_m8,
    PSO_bf16_head_fast_argmax_m9,
    PSO_bf16_head_m1,
    PSO_bf16_head_m10,
    PSO_bf16_head_m11,
    PSO_bf16_head_m12,
    PSO_bf16_head_m1_fast_argmax,
    PSO_bf16_head_m2,
    PSO_bf16_head_m3,
    PSO_bf16_head_m4,
    PSO_bf16_head_m5,
    PSO_bf16_head_m6,
    PSO_bf16_head_m7,
    PSO_bf16_head_m8,
    PSO_bf16_head_m9,
    PSO_collect_hc_mean,
    PSO_compressor_r2_pool,
    PSO_compressor_r2_pool_alt_v15,
    PSO_compressor_r2_save_tail,
    PSO_copy_bf16_slice,
    PSO_copy_f32_slice,
    PSO_copy_ring_to_linear,
    PSO_csa2_pv_32x64_mma,
    PSO_csa2_pv_64x64_mpp_v13,
    PSO_csa2_qk_32x64_mma,
    PSO_csa2_qk_64x64_mpp_v13,
    PSO_csa2_softmax_32,
    PSO_csa2_softmax_64_v13,
    PSO_csa2_sparse_attn_decode_v4,
    PSO_dspark_attn_v3,
    PSO_dspark_confidence_n,
    PSO_embed_lookup_expand_hc,
    PSO_engram_gate_add,
    PSO_engram_gate_add_masked,
    PSO_fp8_gemm_prefill_mpp_v13_64x64,
    PSO_fp8_gemv_v10_m8,
    PSO_fp8_gemv_v12_m10,
    PSO_fp8_gemv_v12_m11,
    PSO_fp8_gemv_v12_m12,
    PSO_fp8_gemv_v12_m9,
    PSO_fp8_gemv_v4_m1,
    PSO_fp8_gemv_v4_m2,
    PSO_fp8_gemv_v4_m3,
    PSO_fp8_gemv_v4_m4,
    PSO_fp8_gemv_v4_m5,
    PSO_fp8_gemv_v4_m6,
    PSO_fp8_gemv_v4_m7,
    PSO_gather_bf16_rows,
    PSO_hc_mixes_dots_parallel,
    PSO_hc_mixes_dots_prefill,
    PSO_hc_post_residual,
    PSO_hc_post_rms_pre_norm,
    PSO_hc_pre_rmsnorm,
    PSO_hc_rms_only,
    PSO_hc_sinkhorn_finish,
    PSO_indexer_scores_mma,
    PSO_indexer_clear_hist_v15,
    PSO_indexer_scores_mpp_v15,
    PSO_indexer_select_topk_fast,
    PSO_indexer_topk_pass1_v15,
    PSO_indexer_topk_pass2_v15,
    PSO_kv_norm_rope_win_write,
    PSO_logits_argmax,
    PSO_markov_add_argmax_tg_v10,
    PSO_cached_markov_top3,
    PSO_markov_add_top3_tg_v15,
    PSO_moe_build_buckets_and_tiles_v13,
    PSO_moe_build_buckets_and_tiles_v8,
    PSO_moe_gate_scores_parallel,
    PSO_moe_gate_select_and_dedup,
    PSO_moe_gate_select_topk,
    PSO_moe_gate_select_topk_vl,
    PSO_moe_reduce_hc_post_residual,
    PSO_moe_reduce_hc_post_rms_pre_norm,
    PSO_moe_reduce_pairs_add_shared,
    PSO_moe_unpermute_add_shared,
    PSO_mxfp4_grouped_w13_swiglu_mpp_16,
    PSO_mxfp4_grouped_w13_swiglu_mpp_32_v13,
    PSO_mxfp4_grouped_w2_mpp_32,
    PSO_mxfp4_moe_w13_dedup_v13,
    PSO_mxfp4_moe_w13_swiglu,
    PSO_mxfp4_moe_w2_dedup_v13,
    PSO_mxfp4_moe_w2_reduce_add_shared,
    PSO_overwrite_hc_embed_span,
    PSO_reduce_tg_argmax,
    PSO_reduce_tg_argmax_multi,
    PSO_reduce_tg_argmax_step,
    PSO_reduce_tg_argmax_step_mapped,
    PSO_reduce_tg_top3_step_v15,
    PSO_rmsnorm_bf16,
    PSO_rope_apply,
    PSO_save_r2_verify_snap,
    PSO_shared_fp8_w13_swiglu,
    PSO_shared_w13_swiglu_prefill_mpp_v13,
    PSO_shared_w13_swiglu_prefill_mpp_v8,
    PSO_shared_w13_v12_m10,
    PSO_shared_w13_v12_m11,
    PSO_shared_w13_v12_m12,
    PSO_shared_w13_v12_m8,
    PSO_shared_w13_v12_m9,
    PSO_shared_w13_v2_m1,
    PSO_shared_w13_v4_m2,
    PSO_shared_w13_v4_m3,
    PSO_shared_w13_v4_m4,
    PSO_shared_w13_v4_m5,
    PSO_shared_w13_v4_m6,
    PSO_shared_w13_v4_m7,
    PSO_vit_aligner_unfold_3x3,
    PSO_vit_patch_embed_bf16,
    PSO_vit_qkv_rope_split,
    PSO_vit_sdpa_bidirectional,
    PSO_vit_swiglu_split,
    PSO_window_kv_write,
    PSO_wo_a_fp8_general,
    PSO_wo_a_fp8_prefill_mpp_v13,
    PSO_wo_a_fp8_prefill_mpp_v8,
    PSO_wo_a_fp8_v12_m10,
    PSO_wo_a_fp8_v12_m11,
    PSO_wo_a_fp8_v12_m12,
    PSO_wo_a_fp8_v12_m8,
    PSO_wo_a_fp8_v12_m9,
    PSO_wo_a_fp8_v4_m1,
    PSO_wo_a_fp8_v4_m2,
    PSO_wo_a_fp8_v4_m3,
    PSO_wo_a_fp8_v4_m4,
    PSO_wo_a_fp8_v4_m5,
    PSO_wo_a_fp8_v4_m6,
    PSO_wo_a_fp8_v4_m7,
    PSO_wq_b_rope_v12_m10,
    PSO_wq_b_rope_v12_m11,
    PSO_wq_b_rope_v12_m12,
    PSO_wq_b_rope_v12_m8,
    PSO_wq_b_rope_v12_m9,
    PSO_wq_b_rope_v4_m1,
    PSO_wq_b_rope_v4_m2,
    PSO_wq_b_rope_v4_m3,
    PSO_wq_b_rope_v4_m4,
    PSO_wq_b_rope_v4_m5,
    PSO_wq_b_rope_v4_m6,
    PSO_wq_b_rope_v4_m7,
    PSO_COUNT
};

static const char* const kPsoNames[PSO_COUNT] = {
    "hc_mixes_dots_multi",
    "moe_gate_scores_multi",
    "bf16_gemv_multi_f32",
    "bf16_gemv_multi_bf16",
    "mapped_draft_5",
    "mapped_draft_7",
    "mapped_draft_9",
    "mapped_draft_11",
    "exact_index_select",
    "pack_head12",
    "head12_m1_g4",
    "head12_m2_g4",
    "head12_m3_g4",
    "head12_m4_g4",
    "head12_m5_g4",
    "head12_m6_g4",
    "head12_m7_g4",
    "head12_m8_g4",
    "head12_m9_g4",
    "head12_m10_g4",
    "head12_m11_g4",
    "head12_m12_g4",
    "route_compact",
    "activation_signature",
    "stable_moe_build_buckets_and_tiles_v8",
    "stable_moe_build_buckets_and_tiles_v13",
    "reduce_top3_parallel",
    "tile_softmax",
    "qa_2_1",
    "va_4_2",
    "qk_1_1_1",
    "qk_2_1_1",
    "qk_3_2_0",
    "qk_4_2_1",
    "qk_5_2_1",
    "qk_6_2_1",
    "qk_7_2_1",
    "qk_8_2_1",
    "qk_9_2_0",
    "qk_10_1_0",
    "qk_11_1_1",
    "qk_12_1_0",
    "sh_mma_1_16_2",
    "sh_mma_2_16_2",
    "sh_mma_2_8_1",
    "rs_fused_k3",
    "rs_fused_k6",
    "m16_w13_2_2_6_1",
    "m16_w2_4_1_4_1",
    "dense19_query_2_4_1_0",
    "dense19_query_3_4_2_1",
    "dense19_query_4_2_1_1",
    "dense19_query_5_2_1_0",
    "dense19_query_7_2_1_0",
    "dense19_group_2_4_1_1",
    "dense19_group_3_4_2_1",
    "dense19_group_4_2_1_1",
    "dense19_group_5_2_1_1",
    "dense19_group_7_2_1_0",
    "dense19_share_3_4_2_1",
    "dense19_share_4_4_1_1",
    "dense19_share_5_2_1_0",
    "fp8_gemv_v12_m8",
    "shared_w13_v4_m1",
    "moe_gate_scores_ordered",
    "vec30a_query_8_2_1_1",
    "vec30b_query_9_2_1_0",
    "vec30a_query_10_2_1_1",
    "vec30b_group_8_2_1_1",
    "vec30b_group_9_2_1_0",
    "vec30b_project_8_2_1_1",
    "vec30b_project_9_2_1_0",
    "vec30a_project_10_2_1_1",
    "vec30b_share_8_2_1_0",
    "vec30b_share_9_2_1_0",
    "vec30b_share_10_2_1_1",
    "strips33b_query_11_2_1_0_2_1",
    "strips33b_query_12_2_1_0_2_1",
    "strips33b_group_10_2_1_1_2_1",
    "strips33b_group_11_2_1_1_2_1",
    "strips33b_group_12_2_1_1_2_1",
    "strips33b_project_11_2_1_1_2_1",
    "strips33b_project_12_2_1_1_2_1",
    "strips33b_share_11_2_1_0_2_1",
    "strips33b_share_12_2_1_0_2_1",
    "stripe_fuse_2_1_1_2_0",
    "stripe_fuse_3_1_1_2_0",
    "stripe_fuse_4_1_1_2_0",
    "stripe_fuse_5_1_1_2_0",
    "stripe_fuse_10_2_2_3_1",
    "stripe_fuse_11_2_2_3_1",
    "stripe_fuse_12_2_2_3_1",
    "stripe_shared_7_2_1_1_0",
    "stripe_shared_8_1_1_1_0",
    "stripe_shared_9_1_2_1_1",
    "stripe_shared_10_1_2_1_1",
    "stripe_shared_11_2_2_1_0",
    "stripe_shared_12_2_2_1_0",
    "subset37_m5",
    "subset37_m7",
    "subset37_m9",
    "subset37_m11",
    "restore37",
    "gate39_2_4_0",
    "short44_4_0_0_0",
    "short44_2_0_1_1",
    "rs_a_8",
    "rs_m_8_k3",
    "rs_m_8_k6",
    "rs_finish_8",
    "analyze78",
    "compact78",
    "verify78",
    "dense78_query_1_2_1_1_9",
    "dense78_query_2_2_1_1_9",
    "dense78_query_3_2_1_1_9",
    "dense78_query_4_2_1_1_9",
    "dense78_query_5_4_1_1_9",
    "dense78_query_6_4_1_1_9",
    "dense78_query_7_4_1_1_9",
    "dense78_group_1_2_1_1_9",
    "dense78_group_2_2_1_1_9",
    "dense78_group_3_2_1_1_9",
    "dense78_group_4_2_1_1_9",
    "dense78_group_5_4_1_1_9",
    "dense78_group_6_4_1_1_9",
    "dense78_group_7_4_1_1_9",
    "dense78_project_1_2_1_1_9",
    "dense78_project_2_2_1_1_9",
    "dense78_project_3_2_1_1_9",
    "dense78_project_4_2_1_1_9",
    "dense78_project_5_4_1_1_9",
    "dense78_project_6_4_1_1_9",
    "dense78_project_7_4_1_1_9",
    "s69_w13_2_2_6_1",
    "s69_w2_4_1_4_1",
    "mark66",
    "aux66",
    "dspark_aux66",
    "idx93_1024_11_1_1_0",
    "q94_2_1_8_2_0_0",
    "v94_2_2_5_1_0",
    "partial100_4_0_0_0_0",
    "partial100_2_2_1_0_0",
    "q101_2_1_8_2_0",
    "v101_2_2_2_1_0",
    "v101_4_2_2_0_0",
    "compare107",
    "bias107",
    "draft114_8_4_4_0",
    "anchor108",
    "gather108",
    "refine108",
    "interval108_5",
    "transpose110",
    "reorder109_5",
    "mul109_5_2",
    "mul109_5_3",
    "mul109_5_4",
    "mul109_5_5",
    "mul109_5_6",
    "mul109_5_7",
    "mul109_5_8",
    "mul109_5_9",
    "mul109_5_10",
    "mul109_5_11",
    "mul109_5_12",
    "mark123_4_0",
    "band125_w13_9",
    "sum155_13_rs_a_8",
    "sum155_13_rs_m_8_k6",
    "q163_3",
    "kv163_3",
    "anchor219",
    "refine219",
    "solo219",
    "prime234",
    "apply234",
    "save234",
    "get234",
    "layout283",
    "prepare280",
    "order283",
    "dot283_1",
    "dot283_2",
    "dot283_3",
    "dot283_4",
    "dot283_5",
    "dot283_6",
    "dot283_7",
    "dot283_8",
    "dot283_9",
    "dot283_10",
    "dot283_11",
    "dot283_12",
    "finish283",
    "pair_gates272",
    "apply_gates272",
    "verify_gates272",
    "prefill_gates272_16",
    "prefill_gates272_32",
    "single_gates272",
    "common97_1_1_9",
    "dense78_share_1_2_1_1_9",
    "common97_2_1_9",
    "dense78_share_2_2_1_1_9",
    "read318_8_1",
    "many318_8_1",
    "few318_8_1",
    "pack318_8_1",
    "lengths345",
    "compact345",
    "verify342",
    "small345_2_query_1_2_1_1_9",
    "small345_2_query_2_2_1_1_9",
    "small345_2_query_3_2_1_1_9",
    "small345_2_group_1_2_1_1_9",
    "small345_2_group_2_2_1_1_9",
    "small345_2_group_3_2_1_1_9",
    "small345_2_project_1_2_1_1_9",
    "small345_2_project_2_2_1_1_9",
    "small345_2_project_3_2_1_1_9",
    "g400_2_1_1",
    "g400_2_1_2",
    "g400_2_1_3",
    "g400_2_1_4",
    "d400_4_1_1",
    "d400_4_1_2",
    "d400_4_1_3",
    "d400_4_1_4",
    "route_short_prefill",
    "prefill_gates_8",
    "prefill_down_8",
    "prefill_down_16",
    "pack_fp8_mma",
    "packed_linear_1",
    "packed_linear_2",
    "packed_group_1",
    "packed_group_2",
    "packed_query_1",
    "packed_query_2",
    "bf16_add_bias_inplace",
    "bf16_add_residual_bias_inplace",
    "bf16_gelu_bias_inplace",
    "bf16_gemm_prefill_mpp_moe_gate",
    "bf16_gemm_prefill_mpp_to_bf16",
    "bf16_gemm_prefill_mpp_to_f32",
    "bf16_gemv_to_bf16",
    "bf16_gemv_to_f32",
    "bf16_head_fast_argmax_m10",
    "bf16_head_fast_argmax_m11",
    "bf16_head_fast_argmax_m12",
    "bf16_head_fast_argmax_m2",
    "bf16_head_fast_argmax_m3",
    "bf16_head_fast_argmax_m4",
    "bf16_head_fast_argmax_m5",
    "bf16_head_fast_argmax_m6",
    "bf16_head_fast_argmax_m7",
    "bf16_head_fast_argmax_m8",
    "bf16_head_fast_argmax_m9",
    "bf16_head_m1",
    "bf16_head_m10",
    "bf16_head_m11",
    "bf16_head_m12",
    "bf16_head_m1_fast_argmax",
    "bf16_head_m2",
    "bf16_head_m3",
    "bf16_head_m4",
    "bf16_head_m5",
    "bf16_head_m6",
    "bf16_head_m7",
    "bf16_head_m8",
    "bf16_head_m9",
    "collect_hc_mean",
    "compressor_r2_pool",
    "compressor_r2_pool_alt_v15",
    "compressor_r2_save_tail",
    "copy_bf16_slice",
    "copy_f32_slice",
    "copy_ring_to_linear",
    "csa2_pv_32x64_mma",
    "csa2_pv_64x64_mpp_v13",
    "csa2_qk_32x64_mma",
    "csa2_qk_64x64_mpp_v13",
    "csa2_softmax_32",
    "csa2_softmax_64_v13",
    "csa2_sparse_attn_decode_v4",
    "dspark_attn_v3",
    "dspark_confidence_n",
    "embed_lookup_expand_hc",
    "engram_gate_add",
    "engram_gate_add_masked",
    "fp8_gemm_prefill_mpp_v13_64x64",
    "fp8_gemv_v10_m8",
    "fp8_gemv_v12_m10",
    "fp8_gemv_v12_m11",
    "fp8_gemv_v12_m12",
    "fp8_gemv_v12_m9",
    "fp8_gemv_v4_m1",
    "fp8_gemv_v4_m2",
    "fp8_gemv_v4_m3",
    "fp8_gemv_v4_m4",
    "fp8_gemv_v4_m5",
    "fp8_gemv_v4_m6",
    "fp8_gemv_v4_m7",
    "gather_bf16_rows",
    "hc_mixes_dots_parallel",
    "hc_mixes_dots_prefill",
    "hc_post_residual",
    "hc_post_rms_pre_norm",
    "hc_pre_rmsnorm",
    "hc_rms_only",
    "hc_sinkhorn_finish",
    "indexer_scores_mma",
    "indexer_clear_hist_v15",
    "indexer_scores_mpp_v15",
    "indexer_select_topk_fast",
    "indexer_topk_pass1_v15",
    "indexer_topk_pass2_v15",
    "kv_norm_rope_win_write",
    "logits_argmax",
    "markov_add_argmax_tg_v10",
    "cached_markov_top3",
    "markov_add_top3_tg_v15",
    "moe_build_buckets_and_tiles_v13",
    "moe_build_buckets_and_tiles_v8",
    "moe_gate_scores_parallel",
    "moe_gate_select_and_dedup",
    "moe_gate_select_topk",
    "moe_gate_select_topk_vl",
    "moe_reduce_hc_post_residual",
    "moe_reduce_hc_post_rms_pre_norm",
    "moe_reduce_pairs_add_shared",
    "moe_unpermute_add_shared",
    "mxfp4_grouped_w13_swiglu_mpp_16",
    "mxfp4_grouped_w13_swiglu_mpp_32_v13",
    "mxfp4_grouped_w2_mpp_32",
    "mxfp4_moe_w13_dedup_v13",
    "mxfp4_moe_w13_swiglu",
    "mxfp4_moe_w2_dedup_v13",
    "mxfp4_moe_w2_reduce_add_shared",
    "overwrite_hc_embed_span",
    "reduce_tg_argmax",
    "reduce_tg_argmax_multi",
    "reduce_tg_argmax_step",
    "reduce_tg_argmax_step_mapped",
    "reduce_tg_top3_step_v15",
    "rmsnorm_bf16",
    "rope_apply",
    "save_r2_verify_snap",
    "shared_fp8_w13_swiglu",
    "shared_w13_swiglu_prefill_mpp_v13",
    "shared_w13_swiglu_prefill_mpp_v8",
    "shared_w13_v12_m10",
    "shared_w13_v12_m11",
    "shared_w13_v12_m12",
    "shared_w13_v12_m8",
    "shared_w13_v12_m9",
    "shared_w13_v2_m1",
    "shared_w13_v4_m2",
    "shared_w13_v4_m3",
    "shared_w13_v4_m4",
    "shared_w13_v4_m5",
    "shared_w13_v4_m6",
    "shared_w13_v4_m7",
    "vit_aligner_unfold_3x3",
    "vit_patch_embed_bf16",
    "vit_qkv_rope_split",
    "vit_sdpa_bidirectional",
    "vit_swiglu_split",
    "window_kv_write",
    "wo_a_fp8_general",
    "wo_a_fp8_prefill_mpp_v13",
    "wo_a_fp8_prefill_mpp_v8",
    "wo_a_fp8_v12_m10",
    "wo_a_fp8_v12_m11",
    "wo_a_fp8_v12_m12",
    "wo_a_fp8_v12_m8",
    "wo_a_fp8_v12_m9",
    "wo_a_fp8_v4_m1",
    "wo_a_fp8_v4_m2",
    "wo_a_fp8_v4_m3",
    "wo_a_fp8_v4_m4",
    "wo_a_fp8_v4_m5",
    "wo_a_fp8_v4_m6",
    "wo_a_fp8_v4_m7",
    "wq_b_rope_v12_m10",
    "wq_b_rope_v12_m11",
    "wq_b_rope_v12_m12",
    "wq_b_rope_v12_m8",
    "wq_b_rope_v12_m9",
    "wq_b_rope_v4_m1",
    "wq_b_rope_v4_m2",
    "wq_b_rope_v4_m3",
    "wq_b_rope_v4_m4",
    "wq_b_rope_v4_m5",
    "wq_b_rope_v4_m6",
    "wq_b_rope_v4_m7",
};

// Cached direct C IMP function pointers for MTLComputeCommandEncoder (bypasses objc_msgSend!)
struct MetalEncImp {
    using SetPsoFn   = void (*)(__unsafe_unretained id, SEL, __unsafe_unretained id);
    using SetBufFn   = void (*)(__unsafe_unretained id, SEL, __unsafe_unretained id, NSUInteger, NSUInteger);
    using SetBytesFn = void (*)(__unsafe_unretained id, SEL, const void*, NSUInteger, NSUInteger);
    using DispTgFn   = void (*)(__unsafe_unretained id, SEL, MTLSize, MTLSize);
    using DispThFn   = void (*)(__unsafe_unretained id, SEL, MTLSize, MTLSize);
    using DispIndFn  = void (*)(__unsafe_unretained id, SEL, __unsafe_unretained id, NSUInteger, MTLSize);
    using BarrierFn  = void (*)(__unsafe_unretained id, SEL, MTLBarrierScope);

    bool       ready = false;
    SEL        sel_set_pso = nullptr, sel_set_buf = nullptr, sel_set_bytes = nullptr;
    SEL        sel_disp_tg = nullptr, sel_disp_th = nullptr, sel_disp_ind = nullptr, sel_barrier = nullptr;
    SetPsoFn   fn_set_pso   = nullptr;
    SetBufFn   fn_set_buf   = nullptr;
    SetBytesFn fn_set_bytes = nullptr;
    DispTgFn   fn_disp_tg   = nullptr;
    DispThFn   fn_disp_th   = nullptr;
    DispIndFn  fn_disp_ind  = nullptr;
    BarrierFn  fn_barrier   = nullptr;

    void bind(__unsafe_unretained id<MTLComputeCommandEncoder> enc) {
        if (__builtin_expect(ready, 1)) return;
        Class cls = object_getClass(enc);
        sel_set_pso   = @selector(setComputePipelineState:);
        sel_set_buf   = @selector(setBuffer:offset:atIndex:);
        sel_set_bytes = @selector(setBytes:length:atIndex:);
        sel_disp_tg   = @selector(dispatchThreadgroups:threadsPerThreadgroup:);
        sel_disp_th   = @selector(dispatchThreads:threadsPerThreadgroup:);
        sel_disp_ind  = @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:);
        sel_barrier   = @selector(memoryBarrierWithScope:);
        fn_set_pso    = (SetPsoFn)class_getMethodImplementation(cls, sel_set_pso);
        fn_set_buf    = (SetBufFn)class_getMethodImplementation(cls, sel_set_buf);
        fn_set_bytes  = (SetBytesFn)class_getMethodImplementation(cls, sel_set_bytes);
        fn_disp_tg    = (DispTgFn)class_getMethodImplementation(cls, sel_disp_tg);
        fn_disp_th    = (DispThFn)class_getMethodImplementation(cls, sel_disp_th);
        fn_disp_ind   = (DispIndFn)class_getMethodImplementation(cls, sel_disp_ind);
        fn_barrier    = (BarrierFn)class_getMethodImplementation(cls, sel_barrier);
        ready = (fn_set_pso && fn_set_buf && fn_set_bytes && fn_disp_tg && fn_disp_th && fn_disp_ind && fn_barrier);
    }
};

struct MetalCtx {
    id<MTLBuffer> rows318=nil;
    bool ordered=false;
    uint32_t dense=7u;
    uint32_t optimized_experts=3u;
    uint32_t shmma=13u;
    bool qkv=true,fast_rms=true,quick_sample=true;
    bool pack_scales = std::getenv("DS41_RAW_SCALES")==nullptr;
    uint32_t mma_from=8, multi=0, stable=1, fastgate=1;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso_owned[PSO_COUNT];
    __unsafe_unretained id<MTLComputePipelineState> pso_fast[PSO_COUNT];
    MetalEncImp imp;

    id<MTLBuffer> __strong * all_buffers = nullptr;
    size_t all_buf_cnt = 0;
    size_t all_buf_cap = 0;
    id<MTLResidencySet> residency_set = nil;

    MetalCtx() {
        for (uint32_t i = 0; i < PSO_COUNT; ++i) { pso_owned[i] = nil; pso_fast[i] = nil; }
    }

    ~MetalCtx() {
        if (all_buffers) {
            for (size_t i = 0; i < all_buf_cnt; ++i) all_buffers[i] = nil;
            delete[] all_buffers;
        }
    }

    inline void track_buffer(id<MTLBuffer> b) {
        if (__builtin_expect(all_buf_cnt == all_buf_cap, 0)) {
            size_t ncap = all_buf_cap ? (all_buf_cap * 2u) : 512u;
            id<MTLBuffer> __strong * nb = new id<MTLBuffer>[ncap];
            for (size_t i = 0; i < all_buf_cnt; ++i) nb[i] = all_buffers[i];
            for (size_t i = all_buf_cnt; i < ncap; ++i) nb[i] = nil;
            delete[] all_buffers;
            all_buffers = nb;
            all_buf_cap = ncap;
        }
        all_buffers[all_buf_cnt++] = b;
    }

    bool init(const char* shader_path) {
        device = MTLCreateSystemDefaultDevice();
        if (!device) { std::fprintf(stderr, "No Metal device\n"); return false; }
        queue = [device newCommandQueue];
        if (!queue) { std::fprintf(stderr, "No command queue\n"); return false; }

        // Pure POSIX C shader file read (zero std::ifstream/stringstream overhead)
        int fd = ::open(shader_path, O_RDONLY);
        if (fd < 0) { std::fprintf(stderr, "Cannot open shader: %s\n", shader_path); return false; }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); return false; }
        size_t sz = (size_t)st.st_size;
        char* buf = (char*)std::malloc(sz + 1u);
        if (!buf) { ::close(fd); return false; }
        size_t got = 0;
        while (got < sz) {
            ssize_t r = ::read(fd, buf + got, sz - got);
            if (r <= 0) break;
            got += (size_t)r;
        }
        ::close(fd);
        buf[got] = '\0';

        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
        } else {
            opts.languageVersion = MTLLanguageVersion3_2;
        }
        opts.mathMode = MTLMathModeFast;
        if (pack_scales) opts.preprocessorMacros=@{@"DS41_PACK_SCALES":@1};
        NSString* nssrc = [[NSString alloc] initWithBytesNoCopy:buf length:got encoding:NSUTF8StringEncoding freeWhenDone:YES];
        library = [device newLibraryWithSource:nssrc options:opts error:&err];
        if (!library) {
            std::fprintf(stderr, "Metal compile error:\n%s\n", [[err localizedDescription] UTF8String]);
            return false;
        }
        return true;
    }

    // Parallel prewarm of all active PSOs across CPU cores at startup
    void prewarm_all_psos() {
        id<MTLDevice> dev = device;
        id<MTLLibrary> lib = library;
        id<MTLComputePipelineState> __strong * owned = pso_owned;
        __unsafe_unretained id<MTLComputePipelineState>* fast = pso_fast;
        dispatch_apply(PSO_COUNT, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
            @autoreleasepool {
                NSString* fn_name = [NSString stringWithUTF8String:kPsoNames[idx]];
                id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
                if (!fn) {
                    std::fprintf(stderr, "Metal function not found: %s\n", kPsoNames[idx]);
                    std::abort();
                }
                NSError* err = nil;
                MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
                desc.computeFunction = fn;
                desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                id<MTLComputePipelineState> state = [dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
                if (!state) {
                    std::fprintf(stderr, "PSO error (%s): %s\n", kPsoNames[idx], [[err localizedDescription] UTF8String]);
                    std::abort();
                }
                owned[idx] = state;
                fast[idx]  = state;
            }
        });
        // Bind encoder C IMP pointers once from a probe encoder
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            imp.bind(enc);
            [enc endEncoding];
        }
    }

    // O(1) zero-ARC flat C array PSO lookup!
    inline id<MTLComputePipelineState> pso(PsoId id) const {
        return pso_fast[id];
    }

    // Direct C IMP encoder helpers (zero objc_msgSend in 40-layer loop!)
    inline void set_pso(__unsafe_unretained id<MTLComputeCommandEncoder> enc, PsoId id) const {
        imp.fn_set_pso(enc, imp.sel_set_pso, pso_fast[id]);
    }
    inline void set_buf(__unsafe_unretained id<MTLComputeCommandEncoder> enc, __unsafe_unretained id<MTLBuffer> b, NSUInteger off, NSUInteger idx) const {
        imp.fn_set_buf(enc, imp.sel_set_buf, b, off, idx);
    }
    inline void set_bytes(__unsafe_unretained id<MTLComputeCommandEncoder> enc, const void* ptr, NSUInteger len, NSUInteger idx) const {
        imp.fn_set_bytes(enc, imp.sel_set_bytes, ptr, len, idx);
    }
    inline void disp_tg(__unsafe_unretained id<MTLComputeCommandEncoder> enc, MTLSize grid, MTLSize tg) const {
        imp.fn_disp_tg(enc, imp.sel_disp_tg, grid, tg);
    }
    inline void disp_th(__unsafe_unretained id<MTLComputeCommandEncoder> enc, MTLSize grid, MTLSize tg) const {
        imp.fn_disp_th(enc, imp.sel_disp_th, grid, tg);
    }
    inline void disp_ind(__unsafe_unretained id<MTLComputeCommandEncoder> enc, __unsafe_unretained id<MTLBuffer> ind, NSUInteger off, MTLSize tg) const {
        imp.fn_disp_ind(enc, imp.sel_disp_ind, ind, off, tg);
    }
    inline void barrier(__unsafe_unretained id<MTLComputeCommandEncoder> enc) const {
        imp.fn_barrier(enc, imp.sel_barrier, MTLBarrierScopeBuffers);
    }

    id<MTLBuffer> alloc_shared(size_t bytes) {
        size_t aligned = (bytes + 255ULL) & ~255ULL;
        if (aligned == 0) aligned = 256;
        id<MTLBuffer> b = [device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        if (!b) { std::fprintf(stderr, "Failed to allocate %zu bytes Shared MTLBuffer\n", aligned); std::abort(); }
        track_buffer(b);
        return b;
    }

    id<MTLBuffer> alloc_private_ro(size_t bytes) {
        size_t aligned = (bytes + 255ULL) & ~255ULL;
        if (aligned == 0) aligned = 256;
        id<MTLBuffer> b = [device newBufferWithLength:aligned
                                              options:(MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked)];
        if (!b) { std::fprintf(stderr, "Failed to allocate %zu bytes PrivateRO MTLBuffer\n", aligned); std::abort(); }
        track_buffer(b);
        return b;
    }

    id<MTLBuffer> alloc_private_rw(size_t bytes) {
        size_t aligned = (bytes + 255ULL) & ~255ULL;
        if (aligned == 0) aligned = 256;
        id<MTLBuffer> b = [device newBufferWithLength:aligned options:MTLResourceStorageModePrivate];
        if (!b) { std::fprintf(stderr, "Failed to allocate %zu bytes PrivateRW MTLBuffer\n", aligned); std::abort(); }
        track_buffer(b);
        return b;
    }

    id<MTLBuffer> alloc_staging(size_t bytes) {
        size_t aligned = (bytes + 255ULL) & ~255ULL;
        if (aligned == 0) aligned = 256;
        id<MTLBuffer> b = [device newBufferWithLength:aligned options:MTLResourceStorageModeShared];
        if (!b) { std::fprintf(stderr, "Failed to allocate %zu bytes Staging MTLBuffer\n", aligned); std::abort(); }
        return b;
    }

    id<MTLBuffer> upload_private_ro(id<MTLBuffer> staging, size_t bytes) {
        id<MTLBuffer> dst = alloc_private_ro(bytes);
        if (bytes > 0) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:staging sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        return dst;
    }

    void commit_residency() {
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
            desc.label = @"ds41-resident-weights";
            desc.initialCapacity = all_buf_cnt;
            NSError* err = nil;
            residency_set = [device newResidencySetWithDescriptor:desc error:&err];
            if (!residency_set || err) {
                std::fprintf(stderr, "MTLResidencySet warning: %s\n", err ? [[err localizedDescription] UTF8String] : "nil");
                return;
            }
            for (size_t i = 0; i < all_buf_cnt; ++i) {
                if (all_buffers[i]) [residency_set addAllocation:all_buffers[i]];
            }
            [residency_set commit];
            [residency_set requestResidency];
            [queue addResidencySet:residency_set];
            std::printf("Pinned %zu Metal buffers (%.1f GiB / %.1f GiB max working set) in MTLResidencySet\n",
                        all_buf_cnt,
                        double(residency_set.allocatedSize) / (1024.0 * 1024.0 * 1024.0),
                        double(device.recommendedMaxWorkingSetSize) / (1024.0 * 1024.0 * 1024.0));
            std::fflush(stdout);
        }
    }
};

} // namespace ds41
