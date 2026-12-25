CXX      := $(shell /usr/bin/xcrun --find clang++)
DS41_SDK_PATH ?= $(shell /usr/bin/xcrun --show-sdk-path)
CXXFLAGS := -isysroot "$(DS41_SDK_PATH)" -O3 -std=c++20 -mcpu=apple-m3 -fno-exceptions -fno-rtti -fno-math-errno -fno-trapping-math -fomit-frame-pointer -flto -Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations
OBJCXX   := -ObjC++ -fobjc-arc
LDFLAGS  := -framework Accelerate -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO -lpthread

all: build/ds41-server

build/ds41-server: src/request_gate.hpp src/dual_scheduler.hpp src/safetensors.hpp src/metal_ctx.hpp src/arm64_kernels.h src/engram_hash.hpp src/tokenizer.hpp src/vision.hpp src/engine.hpp src/engine.mm src/server.mm src/tool_draft.hpp src/sampling.hpp src/tokenizer_split.mm src/tokenizer_split.hpp shaders/ds41.metal
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Isrc src/engine.mm src/server.mm src/tokenizer_split.mm $(LDFLAGS) -o $@

clean:
	rm -rf build/*

.PHONY: test-queue test-sequences test-disk test-metal test-dual-scheduler test-incremental-tokenize test-engram-prefetch
test-dual-scheduler:
	mkdir -p build
	$(CXX) -isysroot "$(DS41_SDK_PATH)" -std=c++20 -Wall -Wextra -Werror -O1 -g -fsanitize=address,undefined tests/dual_scheduler.cpp -Isrc -o build/dual-scheduler-test
	./build/dual-scheduler-test
.PHONY: test-dual-generation
test-dual-generation:
	mkdir -p build
	sed -n '/^        std::vector<StoredResponseState> resp_store;/,/^        while (g_kv_stop.load()/p' src/server.mm | sed '$$d' > build/client-handler.inc
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Isrc -Ibuild src/engine.mm src/tokenizer_split.mm tests/two_stream/generation.mm $(LDFLAGS) -o build/dual-generation-test
	./build/dual-generation-test

test-metal:
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Isrc tests/compile_metal.mm $(LDFLAGS) -o build/compile-metal
	./build/compile-metal

test-queue:
	mkdir -p build
	$(CXX) -isysroot "$(DS41_SDK_PATH)" -std=c++20 -Wall -Wextra -Werror -fno-exceptions -O1 -g -fsanitize=address,undefined tests/request_gate.cpp -o build/request-gate-test
	./build/request-gate-test

test-sequences:
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Isrc src/engine.mm src/tokenizer_split.mm tests/sequence_swap.mm $(LDFLAGS) -o build/sequence-test
	./build/sequence-test

test-engram-prefetch:
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Isrc src/engine.mm src/tokenizer_split.mm tests/engram_prefetch.mm $(LDFLAGS) -o build/engram-prefetch-test
	./build/engram-prefetch-test

test-disk:
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Isrc src/engine.mm src/tokenizer_split.mm tests/disk_restore.mm $(LDFLAGS) -o build/disk-test
	./build/disk-test

test-incremental-tokenize:
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Isrc src/tokenizer_split.mm tests/incremental_tokenize.mm $(LDFLAGS) -o build/incremental-tokenize-test
	./build/incremental-tokenize-test "$${DS41_TEST_TOKENIZER:-$$HOME/.omlx-deepseek/native/weights/tokenizer.bin}"

.PHONY: dual-verifier
dual-verifier:
	python3 -B tests/two_stream/generate.py
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Ibuild/dual -Isrc build/dual/engine.mm src/tokenizer_split.mm tests/two_stream/verify.mm $(LDFLAGS) -o build/dual/verify

.PHONY: slice-verifier
slice-verifier:
	python3 -B tests/generate_slice.py
	$(CXX) $(CXXFLAGS) -Wno-unused-function $(OBJCXX) -Isrc build/slice/engine.mm src/tokenizer_split.mm build/slice/driver.mm $(LDFLAGS) -o build/slice/verify

.PHONY: partition-verifier test-partition-frame
test-partition-frame:
	mkdir -p build/partition
	$(CXX) -isysroot "$(DS41_SDK_PATH)" -std=c++20 -O1 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer tests/partition/frame_test.cpp -o build/partition/frame-test
	UBSAN_OPTIONS=halt_on_error=1 ./build/partition/frame-test

partition-verifier:
	python3 -B tests/partition/generate.py
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Ibuild/partition -Itests/partition -Isrc build/partition/engine.mm src/tokenizer_split.mm tests/partition/verify.mm $(LDFLAGS) -o build/partition/verify

.PHONY: prefill-verifier
prefill-verifier:
	python3 -B tests/prefill/generate.py
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Ibuild/prefill -Isrc build/prefill/engine.mm src/tokenizer_split.mm tests/prefill/verify.mm $(LDFLAGS) -o build/prefill/verify

.PHONY: duplex-verifier
duplex-verifier:
	python3 -B tests/two_stream/generate.py --drafts
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Ibuild/duplex -Isrc build/duplex/engine.mm src/tokenizer_split.mm tests/two_stream/duplex.mm $(LDFLAGS) -o build/duplex/verify
