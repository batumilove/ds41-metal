# ds41-metal

> **Fork development branch.** The December 20, 2026 reference build was
> `d54dd7f` (candidate375d). Later commits require separate qualification. See
> [PROVENANCE.md](PROVENANCE.md) for the build hash and evidence.

This C, ARM64, Objective-C++ and Metal 4 server runs `DeepSeek-V4.1-Flash`
at its original FP8, MXFP4 and BF16 checkpoint precision on a 512 GB Apple
M3 Ultra. Serving uses no Python runtime.

## Serving several agents

There is one physical inference slot. A request releases it when the reply
finishes, including a tool call. The client runs the tool. Its follow-up
enters as another request and can reuse an exact cached prefix. No slot is
reserved between calls.

By default, the server time-slices two resident sequences. A second
text request can start after two seconds of active work. Once both
requests are running, each takes a turn of roughly four seconds.
Handoffs occur only at a safe boundary, so a turn can run longer.
Text prompt chunks with at least 4,096 rows have an
extra boundary before layer 8. The request log records these switches in
`encoder_yields`, a subset of `yields`.
The first request keeps its state during the pause. Chat Completions
requests with text or inline images can join another request. A Responses
request or chat that must retrieve a remote image can yield to such a
chat but cannot join as the second request. Image requests can switch
only after image encoding, between prompt chunks or generation steps.
`--no-prefill-yield` turns off both prefill and decode switching.

### Opt-in two-stream batching

`--dual-decode` lets two compatible Chat Completions requests share a
target verification pass on one loaded model. Each keeps its own KV
cache, draft history, sampler, tool schema, output stream and stop rules.
The ready line reports `dual_primitive=1` when the scratch buffers exist
and `dual_scheduler=paired-compatible` when pairing is enabled. Omit
`--dual-decode` for ordinary time slicing. Disabling MTP or yielding also
disables pairing.

A single decoder never waits for a partner. At a decode boundary it can
admit the next compatible chat immediately, respecting queue priority
and aging. After both prompts are ready, the engine combines straight
neural proposals when their total width is at most 12 rows. Tool names,
arguments and seeds can differ. Sampling settings, thinking mode and
draft profiles must match. Images, Responses requests, copy-only or
schema-only steps, tree branches, single-token steps and oversize pairs
use regular verification. Either request can finish or disconnect first.

The `dual_paired` and `dual_declined` counters in `GET /v1/capacity` count
shared passes and unmatched offers. Each successful batch counts once
for both streams. An unsupported batch shape uses separate verification.
Missing history or a failed shared GPU command ends both affected requests
with `paired_verification_failed` to keep incomplete caches out of later steps.

For eligible chats, a full streaming socket can hold up to 256 KiB of
unsent events per request. The server cancels that stream if the buffer
would overflow or writes keep making no progress for five seconds.
The engine is free for other work during final delivery of SSE or JSON.
`finishing` counts those responses until delivery succeeds or fails.
If a client disconnects during final delivery, the server increments
`cancelled` and logs a `[delivery]` entry with the request ID.
When draining traffic, wait for `active`, `paused`, `queued` and `finishing`
to reach zero.

### Queue and admission

Streaming requests and chats with at most four output tokens have priority
until the oldest queued request has waited 12 seconds. That rule chooses
the next eligible request. It cannot evict two resident sequences.

* Read `GET /v1/capacity` for aggregate queue, pause and wait counters.
  The normal API authorization applies. A read makes no reservation.
* Send `X-DS41-Admission: fleet` on each actual request for an atomic
  admission decision. Busy responses use HTTP 429 and `Retry-After: 5`.
  Other clients can still queue. Their load counts toward the fleet limit.
* The ceiling is two requests, dropping to one under pressure. The gate
  checks the oldest wait and the median of up to ten starts. It enters
  pressure above 15 seconds (five samples for the median) and recovers
  after two minutes at or below five seconds or two idle minutes.
  Generation speed includes pauses. Separate counters report initial wait,
  suspended time and active time.

## Server flags

* `--dual-decode` enables two-stream pairing, described above.
* `--incremental-tokenize` reuses cached prefix tokenization for appended
  prompts. It is off by default. Production has used it since 2026-12-25
  through the launcher. The overlap-verified splice gives token-for-token
  equal output; on 100K-token follow-ups tokenization fell from 0.08 s to
  0.00 s.
* Engram fetches run on a serial feeder and work queue. Each fetch prints an
  `[engram]` timing line to stderr (`layer`, `M`, `start_pos`, `unique`,
  `us`, `ev`). This replaced the concurrent fetch path behind the 2026-12-23
  GPU timeout. PR #5 contains the fix.
* `DS41_FLOOR_TIMING=1` is a diagnostic environment variable. It prints
  `[floor]` per request and `[smallm]` and `[layer]` per forward. It is off
  by default; behaviour is identical when off.

### Draft-only flags (not deployed)

Neither flag is on `main` or in production.

* `--batch-decode 2` (fork PR #6, closed) enables two resident decode lanes.
  Model-backed parity passed. An exact replay gained 1.1% over the paired
  scheduler, which was not worth deploying.
* `--batch-prefill 2` (fork PR #10, draft) row-packs eligible prefill chunks
  from two resident lanes into one forward with per-row lane descriptors,
  falling back to solo for other shapes. A `[pfpair]` decision log records
  pairing. Parity passed. Concurrent 350-token follow-ups measured -5% A/B
  with 6 of 12 pairs packed; engagement is limited by request arrival
  timing. Not deployed.

## Prefix KV disk tiers

Disk tiers are off by default. Assign private directories with
`--kv-warm-dir` and `--kv-cold-dir`. The December 20 reference used a
2 GiB warm cap,
1,500,000 MiB cold cap, 900 seconds to cool and `--kv-cold-direct-mb 64`.
Snapshots at or above that threshold go directly to cold storage when it
is available. They stay there on a hit. Files contain request state and
need the same access controls as prompts. Keep diagnostic tiers separate.

Give each cache directory one writer. The candidate keeps the version 2
file format and stages each write in one shared Metal buffer. On restore
it fills a provisional snapshot directly, then installs it only after the
file and token checks pass. It checks the indexed file identity and full
token key before migration or eviction. Snapshot files have no checksum
over the KV payload. These checks do not detect arbitrary payload damage
or make concurrently modifying the cache from another process safe.

## Offline checks

```sh
make test-queue test-dual-scheduler test-dual-generation
make test-disk test-sequences test-metal
python3 -B tests/test_verifiers.py
python3 -B -m unittest discover -s tests/two_stream -p test_http_pair.py
make prefill-verifier slice-verifier dual-verifier duplex-verifier
```

These commands do not load weights. The generation test drives the real
HTTP handler over private socket pairs with scripted model scores.
See the [test guide](tests/VERIFIERS.md) for the separate full-model
correctness and performance checks required before deployment.

![BugBunny.ai V15 Benchmark Card](docs/benchmark_card.png)

## Historical upstream V15 benchmarks (one 512 GB M3 Ultra)

These upstream measurements predate the fork and its fresh-prompt protocol.

| Workload (`C1`, `stream=true`) | Context | Prefill (PP) | Decode (TG) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Tools (DSML, `t=0`)** | 616 | 608 tok/s | **107.1 tok/s** | +58% vs quantized single-M3-Ultra record |
| **Code (short ctx)** | 64 | — | **97.5 tok/s** | `85.9 tok/s` @ `t=0.6`, `72.7 tok/s` C++ think |
| **Prose (short ctx)** | 74 | — | **60.1 tok/s** | Matches 2.5-bit quantized record at native precision |
| **Long Context (`31K–37K`)** | 36,741 | **1,314 tok/s** | **64.2 tok/s** | `98.2%` of M3 Ultra physical FLOP peak; cold = warm |
| **Long Context (`65K`)** | 65,257 | **1,231 tok/s** | **58.1 tok/s** | `M2 = 31.6 ms` across 40 layers |
| **Long Context (`124K`)** | 124,293 | **1,229 tok/s** | **61.6 tok/s** | Only `+3.1 ms` added to `M2` vs 64-tok context |

## Architecture Highlights

- **Metal 4 MPP Kernels (`shaders/ds41.metal`)**: 4-SG FP8-LUT dense prefill (`25.78 TFLOP/s` = `98.2%` of M3 Ultra's measured `26.26 TFLOP/s` ceiling), mixed-tile `BM=32/16` MXFP4 grouped MoE, 1-pass 64-head CSA2 attention (`M >= 8`), K-loaded-once MPP sparse indexer, and 100% deterministic 32-TG parallel Top-K.
- **Zero-Stall NVMe Engram Pipeline (`src/engram_hash.hpp`, `src/arm64_kernels.h`)**: 3-pass 10-bit LSD radix sort + deduplicated 64-way sorted `pread` + ARMv8.6-A `bfcvtn` inline ASM dequantization + staggered L1/L14 double-buffered async prefetch (`0.0s` cold vs warm penalty).
- **Lossless Speculative Decoding (`src/engine.mm`, `src/server.mm`)**: Single-command-buffer 3-layer DSpark MTP (`3.9 ms` draft) + 100% lossless 1-level tree verification (`alt0/alt1` + O(1) prompt bigram leaf) + online Bayesian `(K, n_alt)` optimizer + rolling 3/4/5-gram copy drafter.
- **Bare-Metal Runtime (`src/metal_ctx.hpp`, `src/arm64_kernels.h`, `src/vision.hpp`)**: Direct C `IMP` Metal dispatch (zero `objc_msgSend` in the 40-layer loop), 12.9 µs NEON/ASM top-p sampler, native Metal Vision encoder, and OpenAI-compatible `/v1/chat/completions` + `/v1/responses` APIs with in-RAM KV prefix snapshots (`5.6 MB`).

## Requirements

- macOS 26+ with Metal 4 SDK (`clang++`, Xcode Command Line Tools)
- Apple Silicon Mac with **512 GB unified memory** (about 314.6 GiB pinned for the deployed 262,144-token configuration, plus working space)
- `DeepSeek-V4.1-Flash` FP8/MXFP4 safetensors checkpoint

## Quick Start

```bash
# 1. Build the native server
make

# 2. Generate tokenizer.bin and engram_tables.bin from your model directory (one-time, ~1s)
python3 scripts/prepare_assets.py --model-dir /path/to/DeepSeek-V4.1-Flash-FP8

# 3. Serve OpenAI Chat Completions + Responses API (131K context, native Vision & DSML Tools)
./build/ds41-server \
  --model-dir /path/to/DeepSeek-V4.1-Flash-FP8 \
  --host 127.0.0.1 \
  --port 18088 \
  --max-seq-len 131072
```

Verify all 9 end-to-end API suites (Chat, SSE, Tools, Vision OCR, Responses API, KV cache):

```bash
python3 tests/test_api.py
```

## License

MIT — [Sequester AG](https://github.com/Sequester-AG) / [BugBunny.ai](https://bugbunny.ai)
