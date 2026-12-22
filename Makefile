CXX      := $(shell /usr/bin/xcrun --find clang++)
DS41_SDK_PATH ?= $(shell /usr/bin/xcrun --show-sdk-path)
CXXFLAGS := -isysroot "$(DS41_SDK_PATH)" -O3 -std=c++20 -mcpu=apple-m3 -fno-exceptions -fno-rtti -fno-math-errno -fno-trapping-math -fomit-frame-pointer -flto -Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations
OBJCXX   := -ObjC++ -fobjc-arc
LDFLAGS  := -framework Accelerate -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO -lpthread -lz

all: build/ds41-server

build/ds41-server: src/engram_blocks.hpp src/expert_cache.hpp src/expert_pager.hpp src/request_gate.hpp src/dual_scheduler.hpp src/safetensors.hpp src/metal_ctx.hpp src/arm64_kernels.h src/engram_hash.hpp src/tokenizer.hpp src/vision.hpp src/engine.hpp src/engine.mm src/server.mm src/tool_draft.hpp src/sampling.hpp src/tokenizer_split.mm src/tokenizer_split.hpp shaders/ds41.metal
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Isrc src/engine.mm src/server.mm src/tokenizer_split.mm $(LDFLAGS) -o $@

clean:
	rm -rf build/*

.PHONY: test-queue test-sequences test-disk test-metal test-dual-scheduler
test-dual-scheduler:
	mkdir -p build
	$(CXX) -isysroot "$(DS41_SDK_PATH)" -std=c++20 -Wall -Wextra -Werror -O1 -g -fsanitize=address,undefined tests/dual_scheduler.cpp -Isrc -o build/dual-scheduler-test
	./build/dual-scheduler-test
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

test-disk:
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Isrc src/engine.mm src/tokenizer_split.mm tests/disk_restore.mm $(LDFLAGS) -o build/disk-test
	./build/disk-test

.PHONY: dual-verifier
dual-verifier:
	python3 -B tests/two_stream/generate.py
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Ibuild/dual -Isrc build/dual/engine.mm src/tokenizer_split.mm tests/two_stream/verify.mm $(LDFLAGS) -o build/dual/verify

.PHONY: slice-sources slice-verifier
slice-sources:
	python3 -B tests/generate_slice.py

slice-verifier: slice-sources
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

.PHONY: test-expert-cache
test-expert-cache:
	mkdir -p build
	$(CXX) -isysroot "$(DS41_SDK_PATH)" -Isrc -std=c++20 -Wall -Wextra -Werror -O1 -g -fsanitize=address,undefined tests/expert_cache.cpp -o build/expert-cache-test
	UBSAN_OPTIONS=halt_on_error=1 ./build/expert-cache-test

.PHONY: expert-scales
expert-scales:
	mkdir -p build
	$(CXX) $(CXXFLAGS) -Isrc tests/expert_scales.cpp -lz -o build/expert-scales

.PHONY: expert-parity
expert-parity:
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Isrc src/engine.mm src/tokenizer_split.mm tests/expert_parity.mm $(LDFLAGS) -o build/expert-parity

.PHONY: expert-lanes
expert-lanes: slice-sources
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Isrc build/slice/engine.mm src/tokenizer_split.mm tests/expert_lanes.mm $(LDFLAGS) -o build/expert-lanes

.PHONY: expert-requests
expert-requests: slice-sources
	$(CXX) $(CXXFLAGS) -Wno-unused-function $(OBJCXX) -Isrc build/slice/engine.mm src/tokenizer_split.mm build/slice/requests.mm $(LDFLAGS) -o build/expert-requests

.PHONY: test-engram-blocks
test-engram-blocks:
	mkdir -p build
	$(CXX) -isysroot "$(DS41_SDK_PATH)" -Isrc -std=c++20 -Wall -Wextra -Werror -O1 -g -fsanitize=address,undefined tests/engram_blocks.cpp -lz -o build/engram-blocks-test
	$(CXX) -isysroot "$(DS41_SDK_PATH)" -Isrc -std=c++20 -mcpu=apple-m3 -Wall -Wextra -Werror -Wno-unused-parameter -O1 -g -fsanitize=address,undefined -fblocks tests/engram_paths.cpp -lz -o build/engram-paths-test
	UBSAN_OPTIONS=halt_on_error=1 python3 -B tests/test_engram_blocks.py
