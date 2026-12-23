# Running with paged experts

The full 40-layer model with all routed weights resident uses about
315 GiB at a 262,144-token context. A 256 GiB Mac cannot hold that set.
Use `--expert-banks N` to keep a bounded number of routed weights on
the GPU. Omitting the option keeps the resident loader. Both modes reject
configurations whose routed weights alone exceed the Metal budget.

## Prepare a private trial

Use a dedicated directory with the exact model revision, tokenizer and
engram tables. For the 1214 oQ4e layout the complete native directory
contains 82 original shards, 82 matching offset views, the derived dense
data and its view, the native index and both binary assets. Their total is
513,379,001,503 bytes (478.12 GiB). Copy the contents of shard symlinks
when moving between Macs. Preserve the relative file names. A link to a
file on the source Mac will break on the destination. Verify every file
against the source manifest before running. Do not mix views, indexes
or scales from other revisions. Reserve extra disk space for the OS and
other services. Measure actual available space after clearing caches.
APFS snapshots can retain deleted blocks. Compare remaining bytes and
the free-space reserve with physical filesystem free space. An estimate
that includes purgeable blocks can overstate immediately writable space.
Keep partially copied shards separate from the final model. Verify each
resumed prefix, publish only a complete directory and independently read
back the destination after the transfer exits.

### Optional lossless storage for Engram tables

The two large, read-only Engram shards can instead be stored in 16 KiB
zlib blocks. This affects only disk storage and lookup time. The complete
safetensors byte stream, including its original header and scales, must
round-trip to the trusted SHA-256 digest. The reader uses the unmodified
offset views. Provide either the ordinary shard or its `.ds41z` companion
named after that shard in the destination directory. The ordinary file
takes precedence. Never substitute compressed bytes for a safetensors
file. A missing view, other tensor type, damaged table or damaged block
stops loading or generation. Disk KV tiers are disabled for this layout
because their normal fingerprint requires the original shard headers.

Use a separate destination for the compressed files. Leave the original
model directory intact. Repeat for each pure Engram shard with its own
known byte count and digest from the original revision. The following
commands require Python 3.9 or newer. The server needs only system zlib.

```sh
make test-engram-blocks
python3 -B scripts/engram_blocks.py pack "$original" --out "$destination.ds41z" \
  --bytes "$original_bytes" --sha256 "$original_sha256"
python3 -B scripts/engram_blocks.py verify "$destination.ds41z" \
  --bytes "$original_bytes" --sha256 "$original_sha256"
```

To restore an ordinary shard, use `unpack` with the same size and digest
and an unused `--out` path. Recheck free space before doing so. The
original shard is larger and the source remains in place.

### Start a bounded trial

Check Metal's recommended working set, free memory, swap and competing
processes. Each bank holds 384 complete expert slots (6.53 GiB). Twelve
banks reserve 78.31 GiB for those slots. Allow for the remaining weights,
working buffers, KV and temporary allocations. The startup guard is a
budget check. It cannot account for other processes allocating memory.
Keep disk KV off during qualification.

```sh
make
make test-expert-cache test-metal test-dual-scheduler
make expert-scales expert-parity expert-lanes expert-requests
weights="$HOME/.local/share/ds41-zebra/weights"
./build/expert-scales "$weights"
./build/expert-parity "$weights"
./build/expert-lanes "$weights"
./build/expert-requests "$weights"
```

`expert-scales` reads every routed E8M0 exponent at background disk
priority. It compares 16,986,931,200 values with the result of packing
and decoding them, without creating Metal buffers. It requires the full
checkpoint, even for experts that a short session would never select.

`expert-parity` compares restored logits with the regular loader
over four real layers. One bank forces eviction. `expert-lanes` compares two
independent ordered sequences to paired execution with draft weights
loaded on a synthetic four-layer stack. `expert-requests` runs the server's request
loop with two threads. It uses straight proposals and fixed seeds to test
repeated pairing, prefill handoffs, unequal lengths and rejected drafts at
odd positions. Compare the complete token streams and inspect the final
VERIFIED lines.

The four-layer request test feeds the real vocabulary head from a
truncated stack. For checkpoint 1214 its first fixed-seed request
(mode 0, lane 0) reaches invalid UTF-8 on token 17. A separate Foundation
decoder must confirm the invalid bytes, and both serial and paired runs
must return the same token IDs, `invalid_utf8` and finish reason `error`.
The gate must record two errors in that mode while the other lane
completes normally. All three other four-layer cases must reach their
token caps successfully. The 40-layer run requires valid text and zero
errors in both modes. Treat every other error, differing termination
point, missing paired step or missing rollback as a failed check. Keep
the aggregate `[request-check]` lines for diagnosis. Do not change the
server's output validation to make a synthetic test pass.

For the real 40-layer comparisons, reserve a private machine or an
exclusive window. Both full tests use twelve banks.

```sh
EXCLUSIVE_DUAL_TEST=1 ./build/expert-lanes "$weights" --full
EXCLUSIVE_DUAL_TEST=1 ./build/expert-requests "$weights" --full
```

The 40-layer tests compare serial and paired execution of the paged
model. A four-layer comparison cannot establish equivalence with a
fully resident 40-layer server.

### Private API and foreground use

From the release root, check that other inference workers are idle.
The optional Python launcher uses only the standard library and the
macOS command line tools. It requires an unused loopback port (default
18088), 32 GiB physically free and an estimated 144 GiB of available
memory. Its 12-bank, 8,192-token profile has no disk KV. The preflight
checks file presence and resources. Verify the full manifest separately.
The launcher locks the checkpoint directory during a run. This prevents
another copy of the launcher from loading the same model on a different
port. A direct invocation of the native binary does not take this lock.

```sh
python3 -B scripts/paged_local.py --model-dir "$weights" --preflight
python3 -B scripts/paged_local.py --model-dir "$weights" --verify "$(mktemp -d)/trial"
python3 -B scripts/paged_local.py --model-dir "$weights" --verify-tools "$(mktemp -d)/trial"
python3 -B scripts/paged_local.py --model-dir "$weights" --serve
```

The verification command uses two independent starts with empty caches.
It verifies the child owns the listener, the model alias, a short answer,
a structured tool proposal, and identical streamed text and code in serial
and concurrent runs. It checks that a joint target step occurred, no
requests failed and both sessions drained. The tool is never executed.
Compare wall rates for the full panel separately from the generation
rate for each request. The check stops both processes and prints aggregate
JSON records. The private trial directory contains each server log.

The separate `--verify-tools` comparison uses two new cold starts for
different tool schemas. It checks the exact function names and arguments,
token counts, reply text and finish reasons across both schedules. Only
generated call IDs may differ. The model proposes calls without executing
them. The ordinary text pair requires a positive joint-step count. Tool-schema
drafts may consume a step as a copy proposal, so the tool comparison records
the joint-step count without requiring it to be positive. Both checks wait
through final response delivery, including the finishing counter.

The foreground command prints the local API base and a temporary
`key_file` path. Configure the local client with model `deepseek-1214` and
the bearer token read from that file. Keep the file private. Drain requests,
then press Control-C in the launcher to release memory and remove the key.
No process is registered for automatic startup. Keep existing listeners
and production routing unchanged.

### Check against a resident result

Each command below starts and stops its own private paged server. Choose
new evidence directories and let the previous process finish first.
The `resident` mode uses a saved reference from a 40-layer M3 Ultra
run of checkpoint 1214. It does not allocate an all-resident model or
make a second network request to another machine.

```sh
trial=$(mktemp -d)
python3 -B tests/paged_reference.py --model-dir "$weights" --evidence "$trial/reference" resident
python3 -B tests/paged_reference.py --model-dir "$weights" --evidence "$trial/api" api
```

The reference has a 41-token input and 1,024 greedy output tokens.
The [comparison](../tests/paged_reference.py) checks the SHA-256 of
the streamed text and reasoning fields, token counts, finish reason and
zero prefix reuse. A match establishes equality for this completion.
For any mismatch, retain both receipts and investigate before claiming
equivalence. Do not regenerate the expected digest from the paged run.

The `api` mode runs the nine [API suites](../tests/test_api.py) with
local authentication, a 900-second socket timeout and no HTTP proxy
or redirects. These cover chat, stopping, vision, tool calls and
continuations, prefix reuse, streaming and the Responses API. Tool
results are synthetic. No external tools execute. Both modes check
that all requests drain before stopping the child.

## What changes

After the gate has selected the original six experts from all 384, the
engine waits for the command buffer, keeps every hit, and reads missing
expert rows directly from the local checkpoint. Layers share banks by
layer index modulo bank count. Each bank evicts the least recently used
slot outside the current set. A full prefill can require every slot in a
bank. The engine rewrites only physical slot numbers. It retains routing
scores, activation order, all FP8, MXFP4 and BF16 values and full target
verification. The paired gate layout is a byte permutation. Packed E8M0
scales are checked for exact reconstruction. MTP stays resident.

A cold step can read several GiB. The extra synchronization and SSD reads
can dominate latency. Resident-mode benchmark numbers do not predict
paged throughput. Leave `DS41_RAW_SCALES` unset. On invalid layouts,
out-of-range scales, short reads or failed Metal submissions, stop the
trial and verify the complete checkpoint and working set. A fatal paging
failure stops the process before it can sample from stale weights.
Restart only a verified build with a fresh in-memory cache.
