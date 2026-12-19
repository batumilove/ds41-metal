CXX      := $(shell /usr/bin/xcrun --find clang++)
DS41_SDK_PATH ?= $(shell /usr/bin/xcrun --show-sdk-path)
CXXFLAGS := -isysroot "$(DS41_SDK_PATH)" -O3 -std=c++20 -mcpu=apple-m3 -fno-exceptions -fno-rtti -fno-math-errno -fno-trapping-math -fomit-frame-pointer -flto -Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations
OBJCXX   := -ObjC++ -fobjc-arc
LDFLAGS  := -framework Accelerate -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO -lpthread

all: build/ds41-server

build/ds41-server: src/safetensors.hpp src/metal_ctx.hpp src/arm64_kernels.h src/engram_hash.hpp src/tokenizer.hpp src/vision.hpp src/engine.hpp src/engine.mm src/server.mm src/tool_draft.hpp src/sampling.hpp src/tokenizer_split.mm src/tokenizer_split.hpp shaders/ds41.metal
	mkdir -p build
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(OBJCXX) -Isrc src/engine.mm src/server.mm src/tokenizer_split.mm $(LDFLAGS) -o $@

clean:
	rm -rf build/*
