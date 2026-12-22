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
APFS snapshots can retain deleted blocks.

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
make test-expert-cache test-metal
make expert-parity expert-lanes
weights="$HOME/.local/share/ds41-zebra/weights"
./build/expert-parity "$weights"
./build/expert-lanes "$weights"
```

The first diagnostic compares restored logits with the regular loader
over four real layers. One bank forces eviction. The second compares two
independent ordered sequences to paired execution with draft weights
loaded on a synthetic four-layer stack. Inspect the final VERIFIED lines.
For the real 40-layer paired comparison, reserve a private machine or an
exclusive window and run
`EXCLUSIVE_DUAL_TEST=1 ./build/expert-lanes "$weights" --full`.
It uses twelve banks. A partial test cannot establish full-model parity.

For an isolated API check on an unused loopback port, run from the
release directory. Keep existing listener addresses and production
routing unchanged.

```sh
./build/ds41-server --model-dir "$weights" \
  --tokenizer-bin "$weights/tokenizer.bin" --engram-bin "$weights/engram_tables.bin" \
  --expert-banks 12 --max-seq-len 8192 --dual-decode \
  --host 127.0.0.1 --port 18088
```

Verify the startup residency line, `/v1/models`, a short deterministic
completion and two unrelated simultaneous completions. Compare decoded
tokens against a trusted reference. Record wall time, memory pressure,
swap and generated tokens per second for one and two sessions. Stop this
private process to release its banks. There is no change to the weight
files, service settings or startup jobs.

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
