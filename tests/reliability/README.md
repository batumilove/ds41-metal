# Native protocol regression checks

Run on macOS with the matching Apple command-line toolchain:

```sh
cd tests/reliability
DS41_SDK_PATH=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk python3 build_harness.py
DS41_PROTOCOL_TEST_BINARY="$PWD/protocol-server" python3 test_protocol.py
```

The harness compiles the exact server parser, formatter, streaming and cancellation code with AddressSanitizer and UndefinedBehaviorSanitizer. It does not load model weights or require network access. A local socket pair checks write order for a slow receiver and cancellation when the pending output exceeds its limit. The shared-verification error must terminate streaming and Responses requests with an explicit server error.

On macOS hosts whose command-line linker cannot read a newer SDK stub architecture, pass a compatible installed SDK explicitly:

```sh
make DS41_SDK_PATH=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
```

Tokenizer parity was checked separately against the model's `tokenizer.json` using Python tokenizers 0.22.2: 1,904 exact token-ID comparisons, including all configured added tokens and long inputs up to 512 KiB. The optimized BPE merger additionally passed 5,040 comparisons against the original scan algorithm, including tied ranks and invalidated heap entries, and 800 concurrent encodes under ASan/UBSan. Runtime inference has no Python tokenizer dependency.
