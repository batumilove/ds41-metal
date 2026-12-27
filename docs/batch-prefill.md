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

`PrefillRowDesc` (`src/prefill_pair.hpp:91`, mirrored at
`shaders/ds41.metal:173`) is filled by the shared `PrefillPairPlan::fill()`
(`src/prefill_pair.hpp:102`, called at `src/engine.mm:9084`) into three shared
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

`prefill_row_packed_eligible()` (`src/prefill_pair.hpp:192`) is called at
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

## Gate co-admission (`--batch-prefill 2`)

Previously the request gate only gave a queued request a resident lane when
the active request yielded at a chunk/decode boundary, so the first prefill
request ran its whole chunk solo before the second was resident; the
coordinator never saw a pair. With `--batch-prefill 2` this is fixed in
`src/request_gate.hpp`:

- `RequestGate` takes `prefill_pair_lanes` (`src/request_gate.hpp:206`, stored
  at `:208`); the server passes `cfg.batch_prefill >= 2u` when constructing
  `infer_gate` (`src/server.mm:3535-3538`). With the flag off the constructor
  argument is false and every gate rule is identical to the base branch.
- `RequestGate::pair_offer_prefill()` (`src/request_gate.hpp:333`) keeps its
  existing branch for an already-suspended resident peer (distinct lanes,
  neither decoding). When no peer is suspended, `prefill_pair_lanes` is on,
  `lane_capacity == 2`, and the active ticket is in prefill, it co-admits the
  next eligible queued request (`next(now)` and `guest_eligible`, the same
  offer eligibility rule): it checks the dual compatibility key when both
  tickets are dual-eligible (`PrefillOffer::Mismatch` otherwise,
  `src/request_gate.hpp:349`), assigns that ticket a resident `Ticket.lane`
  via `assign_lane_locked()` (`:350`), reserves it (`:351`) and suspends the
  active ticket (`:352`). The queued request then wakes in `acquire()` with
  its `Ticket.lane` already set; both lanes are resident before either
  prefill forward starts. Admission caps (two lanes, state admission limit,
  fleet refusal), the decode lane rules in `offer()`/`pair_offer()`/
  `join_decode()`, and the dual `compatible()` key for decode pairing are
  unchanged. If no eligible queued peer exists the call returns
  `NoPeer` and the active request runs the exact solo forward.
- Because co-admission switches lanes without a `yield_if_due()` exchange,
  `run_generate()` selects the ticket's lane once at entry when
  `cfg.batch_prefill >= 2u` (`src/server.mm:1350-1354`). The guest's
  `forward_prefill_pair()` executes with the guest's lane current; the
  proposer's `handoff()` selects its own lane when it resumes, exactly as at
  ordinary chunk-boundary handoffs. A failed lane selection reports
  `lane_select_failed` (`src/server.mm:942`) instead of corrupting state.

## Bounded gate timing (peer wait and earlier admission)

Two bounded timing changes raise pair engagement without new kernels:

- **Bounded peer wait** (`prefill_pair_peer_wait_ms = 20`,
  `src/prefill_pair.hpp:32`): in `prefill_forward_decide()`
  (`src/prefill_pair.hpp:444`) a decision that would log `PEER_NOT_READY`
  while `RequestGate::prefill_peer_admitted()` (`src/request_gate.hpp:329`)
  reports a resident peer lane is held for at most 20 ms in 250 us slices,
  re-checking the gate and re-deciding through `PrefillPairCoordinator::begin()`
  (`src/prefill_pair.hpp:304`, retry accounting via
  `note_solo_fallback()` at `src/prefill_pair.hpp:393`). If the peer becomes
  ready inside the bound the pair packs; otherwise the exact existing serial
  fallback runs. Solo requests (no admitted peer) never wait and forward
  immediately (`waited_us=0`).
- **Earlier admission** (`RequestGate::prefill_peer_queued()`,
  `src/request_gate.hpp:333`): when the decision would log
  `NO_PEER_RESIDENT` and a compatible resident/queued peer is present, the
  wait loop re-runs `RequestGate::pair_offer_prefill()`
  (`src/request_gate.hpp:351`) so the queued request is assigned the resident
  peer lane before the first lane's forward starts, then re-decides within the
  same 20 ms bound. Admission caps (lane capacity 2, state admission limit,
  fleet refusal), the dual compatibility key, decode lane rules and `guest_eligible`
  are unchanged; if no peer can be admitted, the exact solo fallback runs
  immediately.
- The wait is visible as `waited_us=<us>` on every `[pfpair]` line
  (`prefill_pair_log()` at `src/prefill_pair.hpp:414`) and in
  `PrefillForwardDecision::waited_us`; `elapsed_us` still measures only the
  forward itself. The server decision call sites are unchanged
  (`src/server.mm:1660`, `src/server.mm:1712`).

All three outcomes remain exact: packed forward, engine serial fallback for
ineligible pairs, and solo forward for a single request (or an incompatible
peer). `PrefillPairCoordinator::begin()` (`src/prefill_pair.hpp:290`) returns
the closed-set reason code with every outcome and marks only the thread that
actually ran `forward_prefill_pair()` with `forwarded=true`; the resumed
proposer consumes the stored result without logging a duplicate line.

## `[pfpair]` observability

Every prefill-forward decision with `--batch-prefill 2` goes through one
function, `prefill_forward_decide()` (`src/prefill_pair.hpp:404`, called for
each chunk at `src/server.mm:1660` and for the remaining single-token tail at
`src/server.mm:1712`). It logs exactly one line per decision (never per
token):

```
[pfpair] fwd=<n> packed|fallback reason=<code> lanes=<a,b> rows=<r1,r2> elapsed_us=<us> waited_us=<us>
```

- `fwd=<n>` is a monotonic decision sequence number (`PrefillPairCoordinator::
  next_forward_index()`, `src/prefill_pair.hpp:285`; the coordinator is shared
  by the whole server). `n` increases by one per logged decision.
- `packed` means `forward_prefill_pair()` executed both lanes' rows in one
  row-packed forward; its reason is always `NONE`. `fallback` means either
  the engine's exact serial pair fallback ran (`lanes`/`rows` show both
  lanes) or a solo forward ran (`b = -1`, `r2 = 0`).
- `lanes=<a,b>` and `rows=<r1,r2>` identify the lane ids and chunk row counts.
  For a pair they are ordered by ascending lane id (`0,1`), so `r1` is lane
  0's rows and `r2` is lane 1's rows; for a solo forward `lanes=a,-1
  rows=r1,0`.
- `elapsed_us` is the wall time of the forward decision: the paired
  row-packed forward (or both serial fallback forwards) as measured around
  `forward_prefill_pair()`, or the solo `eng.forward()` call. It excludes the
  pre-forward tokenization/prefix restore.
- `waited_us` is the bounded peer hold charged to the decision (see below).
  For a packed pair it is the time from the proposer's pending proposal to
  the peer's `forward_prefill_pair()` start, plus any wait slices before the
  proposal was admitted; for a solo fallback it is the total bounded wait
  before the solo forward. It is `0` for immediate forwards (flag-off paths
  emit no line).
- The format is emitted by `prefill_pair_log()` (`src/prefill_pair.hpp:381`)
  to stdout with a flush; flag-off runs emit no `[pfpair]` lines.

Closed enum `PrefillPairReason` (`src/prefill_pair.hpp:27`), code strings in
`prefill_pair_reason_code()` (`:40`) and engine-blocker mapping in
`prefill_pair_reason_from_blocker()` (`:56`):

| Code | Meaning |
| --- | --- |
| `NONE` | packed forward ran (never paired with `fallback`) |
| `NO_PEER_RESIDENT` | no resident peer lane and no eligible queued request to co-admit; solo forward |
| `PEER_NOT_READY` | a resident peer exists but is decoding, has an already-executed proposal, or the handoff was not consumed; solo forward |
| `COUNT_LE12` | pair declined because a chunk is `<= 12` tokens (small-batch kernels), or the trailing single-token prefill tail |
| `COUNT_GT4095` | pair declined because a chunk is `> 4095` tokens (layer-8 encoder checkpoint threshold) |
| `MIXED_MISMATCH` | different `run_key`/engine options, invalid pair metadata, combined/bounds overflow, or dual-key mismatch in the gate |
| `MTP_STATE` | spare lane MTP state is not resident (`spare.mtp`, `spare.hidden`, `spare.mtp_x`) |
| `CED_PHASE` | different `ced_mode` or effective CED mode, encoder-only staging, or non-zero `next_start`/`next_chunk` prefetch chunk |
| `DISABLED` | pairing disabled for this decision (flag off, no owner/lane, images, spare lane disabled, or an unmapped engine blocker) |
| `SPARE_STATE` | spare lane KV state is not resident (`spare.kv` empty or size mismatch) |

Reading an A/B log: expect one `packed reason=NONE lanes=0,1 rows=<r0>,<r1>`
line per co-scheduled chunk pair, with both rows matching the two requests'
new-token chunks, and a separate `fallback reason=COUNT_LE12 lanes=a,-1
rows=1,0` line for each trailing single-token forward if prefix-cache
splitting took that path. `NO_PEER_RESIDENT` on both requests of an
overlapping pair means the second request was not queued when the first
reached its decision; `PEER_NOT_READY` means the peer was resident but had
already left prefill; `MIXED_MISMATCH` means options/CED keys differed. The
server `/v1/capacity` `prefill_paired_calls` increments once per packed or
serial-fallback pair decision, `prefill_pair_fallbacks` counts engine serial
fallbacks inside those calls, and `prefill_pair_solo` counts solo decisions.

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
- `test_pair_eligibility`: asserts row-packed for a normal pair, fallback
  reasons for `count <= 12`, `count > 4095` checkpoint threshold, mixed CED,
  option hash, combined scratch bound, and invalid pair metadata, plus the
  closed-set `[pfpair]` reason-code mapping.
- `test_gate_coadmission` (row-packed and serial-fallback): two prefill
  requests arrive together (`prefill_pair_lanes=true`, long quantum); the
  second is queued before the first calls its decision. Asserts both tickets
  hold resident lanes 0 and 1, the synthetic pair call sees lanes 0,1 before
  either forward starts, outputs/KV equal the serial reference, and exactly
  one `[pfpair] fwd=1 packed reason=NONE lanes=0,1 rows=5,3 elapsed_us=...`
  line (or `fallback reason=DISABLED` for the synthetic blocker) is captured.
- `test_gate_bounded_wait_pair`: two requests arriving ~10 ms apart; the
  second queues while the first is still preparing, co-admission packs both,
  and the packed `[pfpair]` line carries `packed reason=NONE lanes=0,1
  rows=5,3` with `0 < waited_us <= prefill_pair_peer_wait_ms`.
- `test_gate_bounded_wait_late`: a request arriving 60 ms later; the first
  runs solo immediately with `waited_us == 0` and the decision wall time stays
  below the 20 ms bound (no unbounded wait); the second also runs solo.
- `test_gate_single_solo`: one prefill request with no peer stays solo:
  `pair_calls == 0`, `prefill_pair_solo` increments, the decision wall time
  stays under 10 ms, `waited_us == 0`, and the captured line is
  `[pfpair] fwd=1 fallback reason=NO_PEER_RESIDENT lanes=0,-1 rows=5,0
  elapsed_us=... waited_us=0`.
- `test_production_blockers`: checks `prefill_pair_blockers().supported` and
  invalid-pair rejection.

The gate flag-off path is unchanged: `prefill_pair_lanes` defaults to false
and the server passes false when `cfg.batch_prefill < 2u`, so the gate,
server and coordinator still take the base-branch serial/decode-lane paths.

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
2. Replay with two concurrent follow-ups: isolated candidate,
   `--batch-decode 2` (plus `--batch-prefill 2` for B=2), text-only
   330-token fresh follow-ups (no cached prefix) and, separately, the
   window-5 shape of two ~1,680-token follow-ups on ~55K-token cached
   prefixes; two resident lanes started together, identical prompt
   bytes/seed for both lanes. Run B=1 serialized prefills (control) and B=2
   `--batch-prefill 2`, 8-12 trials each, alternating order.
3. Record from the server logs/status: per-request `prefill` wall from
   `[req]` lines, the `[pfpair]` lines (require `packed reason=NONE
   lanes=0,1` with both rows matching for each concurrent pair; a
   `fallback` line carries the closed reason code), and `/v1/capacity`
   `prefill_paired_calls` / `prefill_pair_fallbacks` /
   `prefill_pair_declined` / `prefill_pair_solo`; require paired_calls
   increments for every paired chunk and `prefill_pair_fallbacks == 0` on
   the B=2 run (otherwise the measurement is still the serial path).
   Optionally add `[layer]` timing totals from the diagnostic build.
4. A/B expectation after bounded gate timing (window-6 rerun): engagement
   should rise from the measured 6/12 concurrent pairs toward most pairs
   (target >=9-10/12) as the 8 follow-up `PEER_NOT_READY` and 4
   `NO_PEER_RESIDENT` main-chunk fallbacks shrink to mostly `CED_PHASE`/
   `COUNT_LE12` priming and tail entries; the packed line now also carries
   `waited_us` (<~20 ms for waits that resolved, remainder of the 20 ms bound
   for misses). With most pairs packed, the round wall should move from
   -2.7% (large) / -3.8% (small) toward the window-6 ceiling: about -20%
   (~2.4 s) for the agent-sized ~350-token shape and about -11% (~6.5 s) for
   the ~1,680-token shape (optimistic compound ceiling ~-28% / ~-17%). The
   per-pair packed-forward saving itself is unchanged (-24% small, -11%
   large). Stop and do not deploy if engagement stays near half or the
   median round-wall gain stays in the 3-5% range; report paired/fallback
   counters, `[pfpair]` reasons/`waited_us`, identical `new_tokens`, and
   restored production.
