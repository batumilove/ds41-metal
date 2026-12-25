# M1 prefill pairing (`--batch-prefill 2`)

Status on `feat/batch2-prefill`: the flag, resident-lane prefill coordinator,
engine preflight and a synthetic parity gate are implemented. **Full
row-packed prefill is not enabled**: the attention, indexer and KV-write
kernels still assume one sequence per forward, so
`DS41Engine::forward_prefill_pair()` reports the blockers and executes each
lane's exact solo forward on its own lane state. With the flag off (default)
the code path is identical to `feat/batch2-decode`.

## Architecture

Per row (shared in one forward once kernels are row-lane aware):

- embeddings, HC norms/mixes/residuals, dense projections (`wq_a`, `wq_b`,
  `wo_a`, `wo_b`, `wkv`), shared experts and routed MoE (`moe_*` kernels);
- row-local scratch (`b_h`, `b_pre`, `b_x`, `b_qr`, `b_kv`, `b_q`, `b_attn_o`,
  `b_sub_out`, MoE workspaces), which are already indexed by `M` rows;
- Engram input rows, once the feeder fills each lane's row slice
  (`b_eng_in[*]` rows `[base, base+count)`).

Per lane (kept separate; never merged across lanes):

- KV cache identity and window ring (`win_kv`, `comp_kv`, `comp_kv_st`,
  `comp_sc_st`, `idx_k`), positions (`start_pos + row`), compressed-row
  starts/parity and `pos & 255` window slots;
- attention and indexer inputs/outputs (`b_idx_q`, `b_idx_scores`,
  `b_idx_topk`, `b_win_concat`, `b_kv_norm`, `b_latent`), plus each lane's
  `topk_len`, `ready318` and index selection;
- MTP seeding (`mtp_main_proj`, `mtp_kv_caches[0..2].win_kv`), `live_tokens`,
  Engram `seq_cache`, and the layer-8 encoder checkpoint (deferred while
  batched; paired chunks are restricted to `count <= 4095`, below the
  checkpoint threshold, so `encoder_checkpoint` would not fire in a solo
  forward either);
- per-request engine options (hashed into `PrefillPairRequest::run_key`);
  requests with different option hashes are not paired.

Scheduling (`src/prefill_pair.hpp`, `RequestGate::pair_offer_prefill`,
`run_generate` in `src/server.mm`):

1. A resident lane reaching a text prefill chunk (`next_start == 0`,
   `next_chunk == 0`, no images, count <= 4095, `--batch-prefill 2`) builds
   a `PrefillPairRequest` and calls `PrefillPairCoordinator::begin`.
2. With no peer proposal, it publishes its chunk and offers the gate to the
   other resident lane (`pair_offer_prefill` requires distinct lanes 0/1,
   both in prefill and not decoding). The peer's `begin` consumes both
   requests in `DS41Engine::forward_prefill_pair(first, second)`, stores the
   parked lane's result, and continues with its own result. When the parked
   lane resumes, it reads the stored result. If no peer reached prefill, the
   proposal is dropped and the lane runs its solo forward.
3. Failures are per lane (`PrefillPairResult::Failed`); only that request
   gets an error, the peer keeps its own result.

## Parity gate (synthetic, no model)

`make test-prefill-pair` builds `tests/prefill_pair.mm`:

- `SyntheticPrefill` keeps deterministic per-lane row accumulators and KV
  maps. Its row-packed mode interleaves both chunks' rows through one plan
  with a per-row lane id and positions; its fallback mode runs each lane's
  solo rows. Two synthetic token sequences of different lengths and start
  positions run through the real `RequestGate` + `PrefillPairCoordinator`
  two-thread handoff. Serial solo execution of the same chunks is the
  reference. Per-lane KV maps and output IDs match **exactly** (integer
  arithmetic, no tolerance). The test also checks flag-off returns
  `NotPaired` without touching the engine and that the production engine
  reports its blockers and declines invalid pairs.
- The production fallback is exact by construction: it calls the same
  `DS41Engine::forward()` with the same arguments on the same lane state
  (selecting lane 0/1 and restoring the executor lane), with no prefetch
  arguments and no checkpoint callback (both absent in the paired
  conditions). A model-backed parity run was not performed: this work was
  not allowed to load weights, touch the GPU or start a server.

Offline checks run after the change: `make test-queue`,
`test-dual-scheduler`, `test-sequences`, `test-dual-generation`,
`test-metal`, `test-prefill-pair`, `python3 -B tests/test_verifiers.py`,
`python3 -B -m unittest discover -s tests/two_stream -p test_http_pair.py`.

## What blocks full batching

Every kernel below reads or writes sequence state through one pointer or one
position base, so rows from two lanes cannot be mixed without a rewrite:

| Component | Kernel(s) in `shaders/ds41.metal` | Assumption |
| --- | --- | --- |
| Indexer scores | `indexer_scores` 898, `indexer_scores_mma` 4884, `indexer_scores_mpp_v15` 9507 | one `idx_k` pointer, scalar `start_pos`, `comp_len` |
| Indexer select | `indexer_select_topk` 930, `indexer_select_topk_fast` 6089, `exact_index_select` 10224, `idx93_1024_11_1_1_0` 14261 | row position/compressed length from scalar params |
| Attention (prefill) | `csa2_qk_64x64_mpp_v13` 9084, `csa2_softmax_64_v13` 9179, `csa2_pv_64x64_mpp_v13` 9221; `csa2_qk_32x64_mma` 5248, `csa2_softmax_32` 5363, `csa2_pv_32x64_mma` 5405 | one `win_kv`, one `comp_kv`, one `start_pos`/`win_base` |
| Attention (small/decode/tree) | `csa2_sparse_attn` 746, `csa2_sparse_attn_decode_v4` 4666, `q163_3` 15683, `kv163_3` 15718, `q94_*` 14402, `v94_*` 14464, `q101_*` 14755, `v101_*` 14818/14880, `qa_2_1` 10727, `va_4_2` 10735, `tile_softmax` 10645, `pack318_8_1` 16949, `read318_8_1` 16814 | `pos & 255` ring slot, one KV base, one window base |
| KV writes | `window_kv_write` 730, `kv_norm_rope_win_write` 4620, `rope_apply` 706, `copy_ring_to_linear` 5955 | destination KV buffer and position base are scalars |
| Compressed KV | `compressor_r2_pool` 834, `compressor_r2_save_tail` 884, `compressor_r2_pool_alt_v15` 9866 | pairs are formed from one `start_pos` parity/stream |
| MTP seed | `kv_norm_rope_win_write` 4620 at `src/engine.mm:6920` | one `mtp_kv_caches[s]` set |
| Engram feeder | `engram_fetch_signal`/`update_tokens` (`src/engine.mm:6010-6100`) | one `seq_cache`, one feed per forward |

Dispatch sites in `DS41Engine::forward` (`src/engine.mm:5975-7090`):
layer-8 checkpoint 6173-6190, CED encoder tail 6210-6295, KV/compressor
writes 6410-6500, indexer scores/selection 6620-6650, attention 6650-6810,
MTP seeding 6906-6935. `paired()`'s per-lane loop (`src/engine.mm:8825-9000`)
is the decode-specific precedent; it still issues two scalar-parameter
dispatches per lane rather than one row-packed dispatch.

Exact kernel change list for the row-packed path:

1. Extend `AttnParams`, `IndexerParams`, `KvFusedParams`, `CompR2Params` and
   `Csa2MmaParams` with a per-row `uint8_t lane[row]` (or `int32_t`), two (or
   up to `B`) position bases, and per-lane buffer bases/pointers for
   `win_kv`, `comp_kv`, `comp_kv_st`, `comp_sc_st`, `idx_k`.
2. In `window_kv_write`, `kv_norm_rope_win_write`, `rope_apply` and
   `compressor_r2_pool*`/`save_tail`: select destination KV and position from
   `lane[row]`, use lane's parity/compressed-row start, and compute each
   lane's row slice independently (rows of a lane remain contiguous).
3. In `indexer_scores*`/`select*`/`exact_index_select`/`idx93`: index
   `idx_k` through `lane[row]`, use lane `comp_len`, `topk_len`, `start_pos`.
4. In all attention kernels: select `win_kv`/`comp_kv` base and `start_pos`
   (and `win_base`, `win_base_pos`, `alt` buffers) per row, replace scalar
   `pos` with `start_pos[lane] + row_in_lane` when computing `pos & 255`.
5. Add a per-lane row map / lane selection to the MTP seed loop and the
   Engram feeder; wait on both lanes' Engram events; invoke or defer the
   layer-8 checkpoint once per lane.
6. In `forward`, keep row-generic projections/MoE on total `M`, split the
   per-lane blocks above by lane row range, and run the LM head/argmax once
   per lane's last row (return two `next_tok` values).
7. Re-run the synthetic row-packed parity test and a model-backed four-layer
   serial-vs-batched check before enabling `row_packed=true`.

## Window measurement (two concurrent 300-token follow-ups)

Not measured in this task: the sub-agent constraints forbid loading weights,
running a `ds41-server` binary, and any GPU work. The protocol for a future
exclusive window on mac-horse:

- same isolated candidate, `--batch-decode 2`, text-only fresh 300-token
  follow-ups (no cached prefix), two resident lanes started together;
- run B=1 (solo serialized prefills) and B=2 (`--batch-prefill 2`), 8-12
  trials each, record `forward` wall from `[req]`/server logs and `[layer]`
  totals; keep seed/prompt bytes identical.

Predicted from `docs/window-2-results.md` (ops main): at ~304 new tokens a
solo forward is 604.1 ms, split about 301 ms in layers 0-19 (111 ms fixed +
0.76 ms/token) and 197-209 ms in layers 20-39 (expert-weight traffic, flat
in M). Two solo forwards = ~1.21 s. A row-packed pair of ~600 rows should
pay layers 0-19 once (~111 + 0.76 * 600 ~= 567 ms) and layers 20-39 once
(~200 ms), ~0.77 s, saving ~0.44 s (the second lane's fixed cost, ~35%).
With the current serial fallback, B=2 is expected to measure the same as
B=1 (two solo forwards inside the coordinator); that measurement is the
honest gate until the kernel rewrite above lands.
