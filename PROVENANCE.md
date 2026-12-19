# Provenance of the `production` branch

This branch is the complete source tree of release `candidate373c`, the engine
deployed on the Mac Studio (mac-horse) on 2026-12-19. It contains every
modification this project made on top of upstream `Sequester-AG/ds41-metal`
commit `fd0fd9b8`, not only the KV disk tiers:

- loading the checkpoint at its original precision (FP8, MXFP4, BF16) with
  scale checks at load time, and the tokenizers this weights layout needs;
- dispatch, scheduler and speculative-decoding changes selected by measurement;
- the prefix KV snapshot pool with pinned system-prefix and turn-boundary
  checkpoints;
- the warm and cold disk tiers for those snapshots (see the README section
  "Prefix KV disk tiers").

## Reproducible build

With Apple clang from the command line tools and the macOS SDK, `make` in this
tree produces a binary with SHA-256

    b922681ac30bdd92081e15c507dd4edc72bef49019cae8c619742145014fd325

which is byte-identical to `build/ds41-server` of the deployed release.

## Start flags used in production

    --max-seq-len 262144
    --kv-warm-dir <dir>      warm tier on the local SSD (cap with --kv-warm-mb)
    --kv-warm-mb 6144

The cold tier (`--kv-cold-dir`, `--kv-cold-mb`, `--kv-cold-after-s`) is
implemented and tested but off in production until a second volume exists.

## Test evidence

`docs/kv-cache-tiers-tests.txt` is the scenario suite run against this exact
binary on 2026-12-19: 33 of 33 checks passed, covering hot, warm and cold hits,
spill on eviction, restart, promotion, migration, both caps, damaged and foreign
files, hard kill, images, interleaved sessions, background writes, tiers off by
default, and an unusable warm directory.

## Branches

- `main`: upstream, unchanged.
- `kv-cache-tiers`: upstream plus only the KV disk tiers; it builds, but the
  unmodified upstream loader does not accept this project's converted weights,
  so its binary cannot run where this tree runs.
- `production`: this branch.

License: MIT, as upstream. The original checkpoint is not part of this
repository.
