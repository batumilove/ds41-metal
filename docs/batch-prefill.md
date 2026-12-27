# M1 prefill pairing (`--batch-prefill 2`)

Status on `feat/batch2-prefill`: eligible text pairs now run **both lanes'
rows in one row-packed forward** through `DS41Engine::forward_prefill_pair()`
(per-row lane descriptors for attention, indexer, compressor, KV writes and
Engram input; per-lane MTP seeding, CED tail compaction and LM-head gather).
The exact serial solo-forward path remains the fallback for every shape the
row-packed kernels do not cover. With the flag off (default) the path is
identical to `feat/batch2-decode`.

## What is now truly batched (one forward, one weight pass)

Two resident lanes' chunks are packed as lane-contiguous row blocks: primary
(current lane buffers: `kv_caches`, `live_tokens`, `engram.seq_cache`,
`b_main_hidden`/`b_mtp_main_x`) rows `[0, M0)`, then spare lane buffers
(`spare.kv`, `spare.live`, `spare.seq`, `spare.hidden`/`spare.mtp_x`) rows
`[M0, M0+M1)`. Embeddings, HC norms/mixes/residuals, dense projections,
shared experts, routed MoE, LM-head matrix multiply and all row-local scratch
are the existing `M`-row kernels, now launched once for `M = M0 + M1`.

`PrefillRowDesc` (`src/prefill_pair.hpp:41`, mirrored at
`shaders/ds41.metal:173`) is filled by the shared `PrefillPairPlan::fill()`
(`src/prefill_pair.hpp:48`, called at `src/engine.mm:9084`) into three shared
device buffers (`b_pair_desc[0..2]`): full-chunk rows, CED tail rows, and
compressor r=2 output rows. Fields: lane id (0 primary / 1 spare), absolute
position, row-in-lane, active lane rows/start, unified-window base row and
window start position, normalized-K output row, and ring-write gate. Kernels
receive it as a device buffer indexed by row; when `use_rows == 0` they take
the unchanged scalar path.

Kernel changes (`shaders/ds41.metal`, host dispatch in `src/engine.mm`):

| Component | Kernel (shader line) | Row-mapped behavior | Host site |
| --- | --- | --- | --- |
| KV write + RoPE | `kv_norm_rope_win_write` 4654 | per-row position, window buffer output row, ring-write gate, lane ring buffer (`win_kv1`) | forward write_window 6667/6682 (pair), 6682-6693 (scalar) |
| Compressor r=2 | `compressor_r2_pool` 851 | per-output-row lane, lane start, local out index, lane row base, lane state buffers; latent rows packed lane 0 then 1 | 6697-6708 |
| Compressor tail | `compressor_r2_save_tail` 918 | two tiny per-lane dispatches (same command buffer); not row-mapped | 6710-6718 |
| Indexer scores | `indexer_scores_mma` 4941 | per-row lane K buffer (`K1`), row `comp_len`, causal `pos`, row score stride | 6974-6982 |
| Indexer select | `exact_index_select` 10358 | per-row `pos`/ratio, `comp_len`, `topk`, score/topk strides | 6988-6993 |
| Attention (M>12, compressed) | `csa2_qk_64x64_mpp_v13` 9189, `csa2_softmax_64_v13` 9295, `csa2_pv_64x64_mpp_v13` 9344 | per-row `pos`, window start/base, row `topk`, lane `comp_kv` (`comp_kv1`), inverse-RoPE `pos` | 7111-7145 |
| Attention (32x64 MMA fallback) | `csa2_qk_32x64_mma` 5323, `csa2_softmax_32` 5450, `csa2_pv_32x64_mma` 5499 | same row fields | 7150-7183 |
| Attention (ratio-0 SWA layers, topk=0) | `csa2_sparse_attn_decode_v4` 4712 | per-row `pos`, window start/base; lane comp buffer if topk>0 | 7082-7102 |
| Engram input | CPU row pack `engram_fetch_pair_signal` 5090 | updates each lane's `seq_cache` (`engram.seq_cache` / `spare.seq`), fetches lane 0 into rows starting 0 and lane 1 at `M0*6144` in `b_eng_in[0/1]`; the existing Engram GEMM/gate reads `M` packed rows | forward 6037-6054 |
| MTP seeding | `collect_hc_mean` per lane, packed `mtp_main_proj`, per-lane `kv_norm_rope_win_write` | layer 37-39 hidden rows collected into each lane's `b_main_hidden`/`spare.hidden`; seeded lanes' rows packed through `b_sub_out` for one shared `mtp_main_proj`; each seeded lane writes its own `mtp_kv_caches`/`spare.mtp` ring at its own active start | 6486-6500, 7284-7365 |
| CED | `prep_pair_ced` 6285-6378 | at layer 20 ratio 1: full chunk rows compressed for both lanes into each lane's `idx_k`/`comp_kv`; each lane's `min(128, M_l)` tail compacted into packed tail rows (`copy_bf16_slice`/`copy_f32_slice`); tail descriptors used for layers 20-39 | 6380-6390 |
| LM head | one `bf16_head_m2`/`head12_m2` + `logits_argmax` | each lane's last active row copied to `b_sub_out` rows 0/1; one head pass over `M=2` writes `b_argmax[0..1]` | 7379-7405 |

`b_win_concat` is sized `max_chunk + 256` rows (`src/engine.mm:3452`) so both
lanes' `<=128`-row old-ring prefix copies plus both active chunks fit in one
unified window buffer; prefix copies use the existing `copy_ring_to_linear`
per lane into `b_win_concat` at the descriptor base, and attention reads one
buffer with per-row `win_buf_base`/`win_start_pos`.

Small elementwise/compressor-write helpers remain two per-lane dispatches
inside the same command buffer, not fallbacks: `rope_apply` on Q/idx-Q/comp
latent/idx-K (positions differ per lane), compressed `idx_k` RMSNorm and
`window_kv_write` into `comp_kv` (buffer offsets differ), compressor
`save_tail`, CED tail copies, and MTP KV writes. They carry no shared weight
traffic; the weight-bearing GEMMs/MoE/attention/indexer and the Engram input
GEMM are single dispatches over both lanes.

Layer-8 encoder checkpoint: deferred for the batched forward. Paired chunks
are restricted to `count <= 4095` (each below the solo `M >= 4096`
checkpoint threshold), the batched call passes an empty `encoder_checkpoint`
callback, and both lanes are served together so there is no other lane to
yield to at layer 8. With `--batch-prefill` off or in the fallback, the solo
callback path is unchanged.

Per-lane `cb.status`: the row-packed path uses one command buffer; its
status/error gates both lanes together (`out.ok[0] == out.ok[1]`). The serial
fallback runs each lane's own `forward()` and keeps independent per-lane
`ok`/`next_tok` results.

## What still falls back

`prefill_row_packed_eligible()` (`src/prefill_pair.hpp:143`) is called at
`src/engine.mm:9041`; ineligible valid pairs run the exact serial solo
fallback below with the reason in `PrefillPairOutcome::blocker` (counted as
`prefill_pair_fallbacks`):

- either chunk `count <= 12`: the single-lane small-batch kernels (`hit234`,
  `direct_ring`, fused `wq_b_rope`, tile/sparse attention) are not row-lane
  mapped;
- either chunk `count > 4095`: reaches the layer-8 encoder checkpoint
  threshold (checkpoint/yield semantics stay on solo);
- different `ced_mode` or different effective CED mode (auto mode resolves by
  `start_pos == 0 && count > 128`), or different `run_key` (engine options);
- combined rows `M0 + M1 > max_chunk` (scratch capacity);
- missing spare-lane KV/MTP state (`spare.kv`, `spare.mtp`, `spare.hidden`,
  `spare.mtp_x`);
- images (pair requests carry no `image_spans`; server already excludes
  `has_images`), encoder-only staging chunks, and non-zero `next_start`/
  `next_chunk` prefetch chunks (server pairing conditions);
- `batch_prefill < 2` (coordinator returns `NotPaired` before the engine).

Invalid pair metadata (non-0/1 or equal lanes, null tokens, zero count,
chunk/sequence bounds, mismatched `run_key`) returns `ok=false` with
`blocker = "invalid prefill pair request"` before execution.

The fallback itself is unchanged and exact by construction: both lanes'
exact solo `forward()` runs on their own lane state with serial `select_lane()`
switching and origin-lane restore.

## Parity gate (synthetic, no model, no GPU kernels)

`make test-prefill-pair` builds `tests/prefill_pair.mm`. Existing tests keep
covering the coordinator handoff (row-packed synthetic vs serial fallback vs
solo reference) and flag-off `NotPaired`. New tests:

- `test_descriptor_parity`: builds `PrefillPairPlan` descriptors (the same
  code/format the engine uploads to the GPU) and runs a deterministic
  wrapping-integer CPU model of the row descriptors through one batched plan
  versus two independent solo prefills, with per-lane hidden states, KV/window
  rings per pseudo-layer, compressor `comp_kv`/`idx_k` contexts, Engram rows,
  live tokens, MTP rings and r2 tail state. Cases: `ced0_diff_len_start`
  (rows 30+45, starts 140+260, per-lane seed true/false);
  `ced2_diff_tail` (50+300, starts 140+260, tail 50/128, both seeded);
  `ced2_both_long` (170+200, starts 33+7, false/true);
  `ced1_encoder_only` (40+150); `ced0_topk_over_512` (600+530, exercises
  top-k selection beyond 512 with different lane `comp_len`). All compare
  **exactly** (integer arithmetic, zero tolerance) for per-lane hidden/KV/
  comp/idx/ring/Engram/MTP/live and next tokens.
- `test_pair_eligibility`: asserts row-packed for a normal pair and fallback
  reasons for `count <= 12`, `count > 4095` checkpoint threshold, mixed CED,
  option hash, combined scratch bound, and invalid pair metadata.
- `test_production_blockers`: checks `prefill_pair_blockers().supported` and
  invalid-pair rejection.

Offline suite run after the change:
`make` (zero warnings), `make test-queue`, `make test-dual-scheduler`,
`make test-sequences`, `make test-dual-generation`, `make test-metal`
(398 pipelines), `make test-prefill-pair`,
`python3 -B tests/test_verifiers.py`, and
`python3 -B -m unittest discover -s tests/two_stream -p test_http_pair.py`
all pass. The two-stream generator strips the pair-only forward extension
before auditing/building the bounded paired-decode verifier; production
`paired()` stays byte-identical to the generated `--drafts` body.

Not performed in this task: loading weights, executing the modified Metal
kernels, or starting a server (the sub-agent constraints forbid GPU work,
`~/.omlx-deepseek` access, and binding 8005). The synthetic gate proves the
descriptor plan/semantics and per-lane placement; real kernel parity must be
confirmed by the model-backed verifiers before enabling in production.

## Window measurement protocol (not yet run)

1. Model-backed verifiers first, in an exclusive window on mac-horse (never
   against the live 8005 service): build the candidate into an isolated
   directory and run the 40-layer prefill/slice/dual/duplex/partition
   verifiers from `tests/VERIFIERS.md` (`make prefill-verifier
   slice-verifier dual-verifier duplex-verifier partition-verifier`, then
   the driver commands with `WEIGHTS`); require exact outputs/KV agreement
   and all assertions enabled. If any model-backed verifier differs between
   `--batch-prefill` off/on for the same prompts, stop: do not measure or
   enable row-packed.
2. Replay with two concurrent 300-token follow-ups: isolated candidate,
   `--batch-decode 2`, text-only fresh 300-token follow-ups (no cached
   prefix), two resident lanes started together, identical prompt bytes/seed
   for both lanes. Run B=1 serialized prefills (control) and B=2
   `--batch-prefill 2`, 8-12 trials each, alternating order.
3. Record from the server logs/status: per-request `prefill` wall from
   `[req]` lines and `/v1/capacity` `prefill_paired_calls` /
   `prefill_pair_fallbacks` / `prefill_pair_solo`; require paired_calls
   increments for every paired chunk and `prefill_pair_fallbacks == 0` on
   the B=2 run (otherwise the measurement is still the serial path).
   Optionally add `[layer]` timing totals from the diagnostic build.
4. Expected from `docs/window-2-results.md` / `docs/window-4-results.md`
   (ops main): ~304 new tokens solo forward ~604 ms, split ~301 ms in
   L0-19 (111 ms fixed + 0.76 ms/token) and 197-209 ms in L20-39 (flat in
   M). Two solos ~1.21 s. Row-packed ~606 rows should pay L0-19 once
   (~111 + 0.76*606 ~= 572 ms) and L20-39 once (~200 ms), ~0.77 s, so the
   second lane's ~0.32 s fixed cost disappears (~35% lower pair prefill
   wall). **Stop if the second lane's fixed-cost saving does not appear**:
   report the measured solo vs batched prefill wall, paired/fallback
   counters and logs; do not enable the flag or claim the speedup.
