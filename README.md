# ds41-metal

> **This is the `production` branch of a fork.** It carries every modification this
> deployment made on top of upstream, including prefix KV disk tiers. See
> [PROVENANCE.md](PROVENANCE.md) for what differs, the reproducible build hash and
> the test evidence.

Bare-metal **C / ARM64 ASM / Objective-C++ / Metal 4** inference server for **100% unquantized** `DeepSeek-V4.1-Flash` (`FP8 + MXFP4 + BF16`) on a single **Apple M3 Ultra (512 GB)** — **416 KB binary, zero quantization, zero Python at runtime**.

![BugBunny.ai V15 Benchmark Card](docs/benchmark_card.png)

## V15 Benchmarks (`1× Apple M3 Ultra 512 GB`, 100% Unquantized)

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
- Apple Silicon Mac with **512 GB unified memory** (pins `294.5 GB` via `MTLResidencySet`, zero swap)
- `DeepSeek-V4.1-Flash` FP8/MXFP4 safetensors checkpoint

## Quick Start

```bash
# 1. Build the 416 KB bare-metal server
make

# 2. Generate tokenizer.bin and engram_tables.bin from your model directory (one-time, ~1s)
python3 scripts/prepare_assets.py --model-dir /path/to/DeepSeek-V4.1-Flash-FP8

# 3. Serve OpenAI Chat Completions + Responses API (131K context, native Vision & DSML Tools)
./build/ds41-server \
  --model-dir /path/to/DeepSeek-V4.1-Flash-FP8 \
  --host 0.0.0.0 \
  --port 18088 \
  --max-seq-len 131072
```

Verify all 9 end-to-end API suites (Chat, SSE, Tools, Vision OCR, Responses API, KV cache):

```bash
python3 tests/test_api.py
```

## License

MIT — [Sequester AG](https://github.com/Sequester-AG) / [BugBunny.ai](https://bugbunny.ai)
