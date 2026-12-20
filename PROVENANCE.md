# Provenance of the `production` branch

This branch is the complete source tree of release `candidate375d`, the engine
deployed on the Mac Studio (mac-horse) on 2026-12-19. It contains every
modification this project made on top of upstream `Sequester-AG/ds41-metal`
commit `fd0fd9b8`, not only the KV disk tiers:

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

With Apple clang from the command line tools and the macOS SDK, `make` in this
tree produces a binary with SHA-256

    c636c01b61a30e64758bf1fc5f94796a59e88c326f651997530ee6602f1a9599

which is byte-identical to `build/ds41-server` of the deployed release.

## Start flags used in production

    --max-seq-len 262144
    --kv-warm-dir <dir>      warm tier on the local SSD (cap with --kv-warm-mb)
    --kv-warm-mb 2048
    --kv-cold-dir /Volumes/KVColdData/kv --kv-cold-after-s 900 --kv-cold-mb 1500000

The cold tier lives in a single-file APFS image on an external USB SSD, mounted
under /Volumes so that an absent drive leaves the engine without a cold tier
rather than writing to the internal disk.

## Test evidence

`docs/kv-cache-tiers-tests.txt` is the scenario suite run against this exact
binary on 2026-12-20: 44 of 44 checks passed, covering hot, warm and cold hits,
spill on eviction, restart, promotion, migration, both caps, damaged and foreign
files, hard kill, images, interleaved sessions, background writes, tiers off by
default, an unusable warm directory, caps that hold at rest, cooling instead of
deletion, persisted pinning, removal of invalid files and temporary leftovers, a
build-change fingerprint, and a file damaged while running.

## Branches

- `main`: upstream, unchanged.
- `kv-cache-tiers`: upstream plus only the KV disk tiers; it builds, but the
  unmodified upstream loader does not accept this project's converted weights,
  so its binary cannot run where this tree runs.
- `production`: this branch.

License: MIT, as upstream. The original checkpoint is not part of this
repository.
