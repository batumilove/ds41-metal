# Provenance of the engine fork

Commit `d54dd7f0610149bfde8c627834baa79a74f5ba14` is the source of
`candidate375d`, deployed on mac-horse on December 20, 2026. The deployed
tree includes the following work on top of `Sequester-AG/ds41-metal`
commit `fd0fd9b8`.

- loading the checkpoint at its original precision (FP8, MXFP4, BF16) with
  scale checks at load time, and the tokenizers this weights layout needs;
- dispatch, scheduler and speculative-decoding changes selected by measurement;
- the prefix KV snapshot pool with pinned system-prefix and turn-boundary
  checkpoints;
- the warm and cold disk tiers for those snapshots (see the README section
  "Prefix KV disk tiers"), second round: migrations, promotions and cap moves
  run outside the lookup lock and promotions run on the writer thread; pinned
  checkpoints are persisted; an entry whose load fails is dropped; files that
  fail validation are removed at scan while unreadable ones are left alone;
  leftover `.tmp` files are cleaned at start; the warm cap cools entries to cold
  instead of deleting them when there is room; the caps hold at rest; the
  fingerprint covers every weight shard's size and header;
- third round: the header is versioned and a file another build wrote is kept,
  never removed; entries of 64 MiB or more go to the cold tier at once and are
  never promoted back; the document-end checkpoint of a prefill is written only
  after a cold prefill; the warm tier is capped at 2 GiB in production.

## Reproducible build

With Apple clang from the command line tools and the macOS SDK, `make` at
`d54dd7f` produced a binary with SHA-256

    c636c01b61a30e64758bf1fc5f94796a59e88c326f651997530ee6602f1a9599

The deployed `build/ds41-server` has the same digest. Later builds have
their own manifests and test results.

## Start flags used in production

    --max-seq-len 262144
    --kv-warm-dir <dir>      warm tier on the local SSD (cap with --kv-warm-mb)
    --kv-warm-mb 2048
    --kv-cold-dir /Volumes/KVColdData/kv --kv-cold-after-s 900 --kv-cold-mb 1500000

The cold tier lives in a single-file APFS image on an external USB SSD, mounted
under /Volumes so that an absent drive leaves the engine without a cold tier
rather than writing to the internal disk.

## Test evidence

[The cache report](docs/kv-cache-tiers-tests.txt) covers this exact
binary on December 20, 2026. All 44 checks passed, covering hot, warm and cold hits,
spill on eviction, restart, promotion, migration, both caps, damaged and foreign
files, hard kill, images, interleaved sessions, background writes, tiers off by
default, an unusable warm directory, caps that hold at rest, cooling instead of
deletion, persisted pinning, removal of invalid files and temporary leftovers, a
build-change fingerprint, and a file damaged while running.

## Development after candidate375d

The fork uses `main` for the complete engine. The local `origin` remote
tracks upstream and `fork` tracks this fork. The older `kv-cache-tiers`
branch has only the disk-tier patch. Its upstream loader cannot read this
deployment's converted weights.

Later work includes request admission and time sharing, stronger snapshot
identity checks, coalescing of duplicate queued writes, and dispatch
specialization for small expert groups. Synthetic diagnostics compare
full logits and hidden values in isolation. See the
[verifier guide](tests/VERIFIERS.md) for their limits. These changes do
not modify the downloaded weights. A deployment requires its own
qualification and a separate release decision.

## Private paged variant

The [paged loader](docs/paged-experts.md) starts from fork commit
`5b3b162c5037d7cf7f0c597e32eb730af90433c7`. The later tool-compatible
scheduler and transport changes come from the MIT release
`candidate377tools1`. Its manifest records origin
`190a3246b03f4b5c87efd0694ec448746c000542` and has SHA-256
`fde979823e4730d703713059a4fa0e1899844ff75e4f9f0500aff6f967aa5918`.
All 19 files matched both the staged and installed release. The paged
variant retains that release's request gate, pairing coordinator and
shaders. It adds bounded expert storage, optional lossless Engram blocks,
working-set checks and a separate local launcher.

Keep the target's binary digest, source manifest and test results
together. The resident disk-tier report above applies only to the older
build. The paged profile uses memory-only KV. Its [verification
procedure](tests/VERIFIERS.md) includes full and partial layer checks.

License: MIT, as upstream. The original checkpoint is not part of this
repository.
