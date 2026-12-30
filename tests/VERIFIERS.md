# Engine verifier guide

Build from the repository root on Apple Silicon with the Metal 4 SDK.

## Offline checks without model weights

`make test-dual-scheduler` runs the CPU scheduler under AddressSanitizer
and UndefinedBehaviorSanitizer. It checks immediate solo progress, 200
consecutive pairs, queue priority, width and memory declines, cancellation,
errors and slot reuse with a backlog. A watchdog bounds the handoff tests.

`make test-dual-generation` uses small local Metal buffers, scripted target
scores and a byte tokenizer. It exercises the serving loop, target sampler,
sequence exchange, compressed-cache rollback, prefix snapshots and DSML
tool calls at 65,536 and 200,000 synthetic token positions. Greedy and
seeded runs must reproduce serial text and arguments. A changed final
input token exercises warm follow-ups. Exact replays can use only cached
predictions and legitimately produce zero paired steps.

The truncation cases put a complete tool block in reasoning before a
partial answer. An output cap must return Chat `length` or Responses
`incomplete`. When the sequence guard stops a shorter prefix, the server
must return `inference_tool_protocol_error` via HTTP 502 or a stream error.
Neither path may assign a tool ID, emit a call, store it for continuation
or train transition hints on the rejected output. The tests exercise both
APIs in JSON and SSE modes over private socket pairs and check request
accounting and prefix snapshots. A separate test leaves the same space
at the sequence boundary with three different exits. Only actual EOS
and configured stops permit recovery of the reasoning call.
The [protocol suite](reliability/README.md) checks tag spellings, byte
boundaries, UTF-8 errors and complete answer calls on the final token.

The same test runs the server's HTTP handler over local socket pairs
with two SSE clients, a mix of SSE and JSON, and batching disabled.
It half-closes either stream during verification and checks that the
surviving client finishes. A JSON client that half-closes its request
must still receive its reply. A shared failure after both histories
change must produce an SSE error and HTTP 502 for JSON, release both
sequences and allow fresh requests to succeed. The slow-reader cases use
small socket buffers and withhold reads from one stream until its peer
finishes. The inference slot must be free at that point.
The slow stream must then deliver the same seeded deltas in order, or
count a late disconnect once. The transport test also forces partial
writes, a buffer overflow, recovery after a pause in reading and a
simulated timeout. It checks that the admission callback cannot send
bytes while holding the queue lock.
No port is opened.
The simulated timings do not measure model performance. Diagnostic builds
with `DS41_FLOOR_TIMING=1` print `[floor]` per request and `[smallm]` and
`[layer]` per forward; flag-off runs print none and behave identically.

`make test-queue` is CPU-only and requires no model files. It checks
single-owner access, ordered streaming starts, priority aging, cancellation,
handoffs, retryable fleet admission and pressure recovery. In the sustained
queue tests, 6, 13, 17 or 24 waiting calls are joined by an equal number
of new calls while an owner is active. A managed retry can enter after
the backlog drains. An older ineligible guest cannot be skipped by a
younger eligible stream. A new request after a tool call has no reserved
position. These tests validate order of admission, not completion order
or observed time to first token.

`make test-incremental-tokenize` compiles the tokenizer and the incremental
prompt cache offline (no model weights, Metal, or server socket). It reads
`tokenizer.bin` read-only from `DS41_TEST_TOKENIZER` or the local prepared
weights path and skips if that file is absent. It compares full and
incremental chat prompts across assistant/tool extensions, unicode, numbers,
special-token prefix splits, invalid UTF-8 and LRU eviction. It asserts the
incremental output is token-for-token equal to full tokenization and that
mismatch/unsafe-boundary cases fall back to full tokenization.

`make test-disk` creates a private temporary directory, uses real Metal
buffers without loading a model, and tests file identity, damaged keys,
startup cleanup, concurrent spill coalescing, caps and tier migration.
Run `./build/disk-test /path/to/private-test-mount` on a separate, empty
test volume to require a real cross-device migration. The verifier creates
its own subdirectory and rejects a mount on the same device as the warm
directory. Never point tests at serving directories or the live cold volume.

```sh
make prefill-verifier slice-verifier dual-verifier duplex-verifier partition-verifier
make test-partition-frame
make test-queue test-dual-scheduler test-dual-generation
make test-metal
python3 -B tests/test_verifiers.py
python3 -B -m unittest discover -s tests/two_stream -p test_http_pair.py
```

Python unit-test discovery stays offline. Run `tests/test_api.py` as a
script only against a dedicated server configured for those end-to-end
tests. That script expects authentication and vision support.

## Model-backed verification

Use an isolated machine or an approved maintenance period with enough
memory. A four-layer probe still pins tens of gigabytes. The standalone
drivers use synthetic sequences, the local model directory and the normal
shader path. They neither listen on a port nor use production disk tiers.

Use a fresh private directory to capture each trial. The following examples
assume `WEIGHTS` points to the prepared model directory including
`tokenizer.bin` and `engram_tables.bin`.

```sh
set -eu
umask 077
trial=$(mktemp -d)
build/prefill/verify "$WEIGHTS" 4 2 259763 >"$trial/prefill.log" 2>&1
python3 -B tests/prefill/summarize.py "$trial/prefill.log"
build/slice/verify "$WEIGHTS" 4 791213 >"$trial/slice.log" 2>&1
tail -1 "$trial/slice.log"
build/slice/verify "$WEIGHTS" inputs-only 791213
build/dual/verify "$WEIGHTS" 4 1 968215 0 >"$trial/dual.log" 2>&1
python3 -B tests/two_stream/summarize.py "$trial/dual.log"
build/duplex/verify "$WEIGHTS" 4 12 981147 >"$trial/duplex.log" 2>&1
python3 -B tests/two_stream/duplex_summary.py "$trial/duplex.log"
build/partition/verify "$WEIGHTS" 4 60231 >"$trial/partition.log" 2>&1
python3 -B tests/partition/summarize.py "$trial/partition.log"
```

Model-backed verifier logs now contain `[engram]` timing lines from the
Engram feeder; the summarisers skip lines that start with `[engram]`.

`make test-metal` compiles the library and the pipeline table through
the same runtime APIs as the server without loading the model or submitting
any Metal commands.

For a server candidate, confirm `dual_scheduler=paired-compatible` with
`--dual-decode` and `dual_scheduler=serial` without it. The dual and duplex
drivers check the target primitive. The HTTP path also needs separate
qualification with concurrent tool-declaring chats, independent seeds,
long contexts, interrupted clients and a serial control. Check differences
in `dual_paired` over the concurrent interval, exact outputs, queue wait,
first token time and aggregate completion tokens per wall second. Avoid
drawing a speed conclusion from an exact replay that used cached proposals.

The 40-layer variants and the 21-layer prefix producer require an exclusive
window. The operations runner
sets `EXCLUSIVE_DUAL_TEST` only after checking that the production service
has stopped. Keep assertions enabled in Python and C++. Never treat an
incomplete log or successful build as a passing comparison.

### Optional two-client HTTP check

Only in a separately approved model window, use a dedicated, otherwise
idle candidate listening on IPv4 loopback with `--dual-decode`. The
following example assumes test port 18099 and a 262,144-token limit.
If authentication is enabled, supply `HTTP_PAIR_API_KEY` through the
existing protected environment. Keep production listeners out of this test.

```sh
python3 -B tests/two_stream/http_pair.py --port 18099 --pairs 2
python3 -B tests/two_stream/http_pair.py --port 18099 --padding-words 65000 199000
```

The client uses fresh prompts, distinct seeds and different synthetic
tools. It executes no tool. Each concurrent trial must produce two complete
SSE streams, the expected calls, matching arguments and a positive
`dual_paired` delta. Separate serial replays must match content, reasoning
and token counts. The padding option counts words. Check the reported
prompt token counts for actual context lengths. Aggregate rate divides
both completions by the concurrent wall time including prefill. Replays
can hit cached predictions. Measure any speedup against a separate
fresh-prompt run with ordinary scheduling under matched conditions.

### What each model-backed probe covers

| Probe | Comparison | Scope |
| --- | --- | --- |
| prefill | Both expert dispatches against the earlier dispatches in alternating order | Twelve lengths from 15 to 2,048, plus ordered steps of widths one to seven. Every BF16 hidden value, last prefill logits and all continuation logits. CED disabled. |
| slice | Isolated and interleaved generations, including cancellation | Real request gate and generation loop, forced frequent switches, independent RNG and sequence state |
| dual | Serial and packed target forwards with both orders | Four pairs of context lengths, 15 width pairs each, then independent one-row continuations. Full logits and BF16 hidden values. |
| duplex | Two independent five-slot drafts with serial or paired target verification | Two synthetic workloads, greedy and sampled, rejections and odd-tail rollbacks. Compare proposals, full logits, hidden values, RNG state, emitted IDs and commit lengths. Timing replays omit the full-array copies. |
| partition | Uninterrupted target versus a local round trip before layer 14 | Carry the four residual streams and four mixing values per row. Compare hidden values, full logits, rejected trunks, tree leaves and follow-ups after overwriting the original scratch buffers. |

The partition trial runs entirely in one process. At four layers it loads
physical layers 0, 1, 14 and 15. At forty layers the cut follows layer 13.
Both sides have the same token history and their local KV state. Each
frame includes row IDs, tree shape, sequence, epoch, step, position and a
SHA-256 integrity check. This trial does not implement a network transport,
peer authentication or two-device rollback.
Local timings include synchronization and copies. They cannot predict
throughput between two Macs.

The 40-layer partition test also saves two text prefixes after encoder-only
prefill. It first runs the uninterrupted continuation, erases all windows,
compressed keys, index keys, partial pairs and token history, then imports
only the framed prefix. It compares all 128 final tail rows, next-token
logits and three ordered follow-ups for prefixes of 511 and 1,024 rows.
The final 257-token chunk uses CED. This probe excludes vision, draft
generation, arbitrary final chunk sizes and remote execution.

The independent 21-layer mode of the partition verifier accepts only a
filtered index of 46,722 tensors from the prepared 1214 checkpoint. It
loads the input embedding, layers 0 through 19, and only the normalization,
compressor and index-key tensors at layer 20. The generator applies these
changes in the verifier build directory. The production loader stays
unchanged. Use `inventory` in place of the layer count for a metadata-only
check of the filtered directory without initializing Metal.

Use seed 60231 for both runs. Both encoders use the same deterministic
prefixes, an 8,192-row chunk and a 262,144-row context limit. Compare the
two ordered `FRAME` lengths and SHA-256 digests and require both completion
records. The isolated producer reports the byte counts of its residency
set and device allocations at the end of the test. Check peak system memory
and storage pressure separately before trying a smaller Mac.

The slice driver's `inputs-only` mode validates the ten synthetic prompts
using only the tokenizer. The first full-model pair contains 8,449 and
4,225 tokens, exercising the 8,192-row chunk and the 4,096-row threshold
before layer 8. Short pairs stay below the threshold. Every comparison
starts with an empty prefix cache and uses a serial reference with
switching disabled. A second pass checks warm continuations. The
four-layer test moves the checkpoint to layer 2 and 128 rows. Its extra
pair inserts synthetic image embeddings and checks that one image split
across two chunks survives a switch to a different image. It does not run
the vision encoder. The private API test uses actual PNGs.

The four-layer draft tests relocate inputs to the available residuals.
For rollback, the generated verifier checks the compression ratio at each
slot. The layer 20 fixture occupies slot 2 and writes complete rows. It
has no unfinished pair to restore on an odd rejection. The layer 2 and
layer 14 fixtures both restore their pending pair.
Only the 40-layer runs use the production layer positions. The dual and
duplex drivers generate test-only engine code. They exclude HTTP, tree
decisions, disk and shared-prefix work. Their throughput ratios describe
those experiments only. The fresh-generation protocol measures the
unmodified HTTP server separately and counts all attempts.

## Alternate branches and uneven batches

The separate four-layer [tree verifier](two_stream/tree/verify.mm) compares
single-token decoding, serial speculative verification and two concurrent
requests sharing one target pass. It has its own build directory. It
leaves the normal server, dual and duplex builds alone. The driver reads the
model directly. Run only with capacity available for a four-layer test,
using a private directory and no competing inference.

```sh
set -euC
umask 077
trial=$(mktemp -d)
python3 -B tests/two_stream/tree/build.py "$trial/bin"
python3 -B tests/two_stream/tree/summary.py test
for layout in 0 14 20
do
    "$trial/bin/verify" "$WEIGHTS" "$layout" >"$trial/$layout.log" 2>&1
done
python3 -B tests/two_stream/tree/summary.py "$trial/0.log" "$trial/14.log" "$trial/20.log"
```

Each stack contains layers 0 and 1. The three choices add layers 2 and 3,
14 and 15, or 20 and 24. The last group exercises an uncompressed source
followed by a different indexer. The history before a 256-token suffix is
synthetic. The two lanes use distinct histories, and unused compressed
rows have different sentinels between test paths. The last pair of inputs
starts near the 262,144-token limit.

The driver compares seven-slot draft predictions between the two speculative
paths, then deliberately sets up both hits and misses using the single-token
control. Each lane may use up to eight rows. A combined width above 12
runs the two complete plans separately. Both branches can win on the same
step, at different depths and with different key/value compression parity.
Both execution orders must agree. The verifier checks the committed target
scores and hidden state, sampling state, pending draft inputs, window and
compressed cache rows, index keys, pending half-pairs and token history.
The summary independently reconstructs all steps and offsets. Only complete
logs count. The controlled proposals and synchronous readbacks make these
correctness checks unsuitable for speed or answer-quality comparisons.

## Sharing query projection between two requests

The [shared query test](two_stream/query/join.py) runs one normalization
and one query matrix projection per layer. Each lane retains its own
attention, index, cache, window and branch state. Before dispatch, a blit
copies the original rotation rows for each lane. Alternate leaves use the
row at their branch position. Two 3,072-byte buffers hold those rows. The
unchanged ordered kernels read the combined rows. The serial engine and
the HTTP server have no shared query option.

The CPU tests cover valid splits and branches, out-of-range positions,
incomplete or inconsistent timing logs, and isolation from the serial
forward pass. To reproduce both private builds on macOS, run from the
repository root with an empty output directory. The model runs need
enough free memory for a separate four-layer engine and a quiet GPU.

```sh
set -euC
umask 077
trial=$(mktemp -d)
python3 -B tests/test_verifiers.py
for kind in tree measure
do
    python3 -B tests/two_stream/query/prepare.py "$kind" "$trial/$kind"
    for layout in 0 14 20
    do
        "$trial/$kind/verify" "$WEIGHTS" "$layout" >"$trial/$kind/$layout.log" 2>&1
    done
done
python3 -B tests/two_stream/tree/summary.py "$trial/tree/"*.log
python3 -B tests/two_stream/query/report.py "$trial/measure/"*.log
```

The first build uses the alternate-branch verifier. The second uses
eight pairs of synthetic histories, 15 width pairs per history, and both
orders for the two paired methods. Every group starts with an independent
serial control. Each paired method must match all hidden states, all
129,280 scores per row, and a final serial step on each lane. Timing
includes packing and the final command buffer wait. State initialization,
readback comparisons and the serial sentinel are outside timing.

The comparison between paired methods uses the geometric mean of elapsed
time ratios and resamples complete layout and history groups. The serial
comparison is descriptive because the serial control always runs first.
These data measure prescribed target steps on four layers. Scheduling,
draft generation, real traffic and full-model throughput require separate
tests.
