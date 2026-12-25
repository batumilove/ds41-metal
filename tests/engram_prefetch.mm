// Offline synthetic Engram prefetch check: no weights, model or GPU work.
// Two consecutive chunks are fetched through the prefetch rotation and must
// match the serial fetch byte for byte, including after a handoff clears and
// re-arms the pending prefetch.
#include "engine.hpp"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

using ds41::DS41Engine;

static void make_layer(ds41::EngramMmapLayer& layer, const std::string& dir,
                       const char* tag, uint64_t rows) {
    auto create = [&](const std::string& path, size_t bytes, uint32_t seed) {
        int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
        assert(fd >= 0);
        std::vector<uint8_t> data(bytes);
        uint32_t x = seed;
        for (auto& v : data) {
            x = x * 1664525u + 1013904223u;
            v = uint8_t(x >> 24);
        }
        size_t done = 0;
        while (done < bytes) {
            ssize_t n = ::write(fd, data.data() + done, bytes - done);
            assert(n > 0);
            done += size_t(n);
        }
        return fd;
    };
    const std::string wp = dir + "/" + tag + ".w";
    const std::string sp = dir + "/" + tag + ".s";
    layer.fd_w = create(wp, size_t(rows) * 256u, 0x1234u);
    layer.fd_s = create(sp, size_t(rows) * 8u, 0xabcd124u);
    layer.map_w_len = size_t(rows) * 256u;
    layer.map_s_len = size_t(rows) * 8u;
    void* mw = ::mmap(nullptr, layer.map_w_len, PROT_READ, MAP_SHARED, layer.fd_w, 0);
    void* ms = ::mmap(nullptr, layer.map_s_len, PROT_READ, MAP_SHARED, layer.fd_s, 0);
    assert(mw != MAP_FAILED && ms != MAP_FAILED);
    layer.map_w = static_cast<const uint8_t*>(mw);
    layer.map_s = static_cast<const uint8_t*>(ms);
    layer.off_w = 0;
    layer.off_s = 0;
    layer.num_rows = rows;
}

static void init_synthetic(ds41::EngramHasher& engram, const std::string& dir) {
    constexpr uint32_t vocab = 512;
    engram.n_layers = 2;
    engram.max_ngram = 4;
    engram.n_heads = 8;
    engram.n_hash_cols = 24;
    engram.vocab_size = vocab;
    engram.comp_vocab = vocab;
    engram.pad_id = 2;
    engram.layer_ids = {1, 14};
    engram.token_map.resize(vocab);
    for (uint32_t i = 0; i < vocab; ++i) engram.token_map[i] = int32_t(i);
    engram.primes.resize(size_t(engram.n_layers) * engram.n_hash_cols);
    engram.offsets.resize(engram.primes.size());
    engram.multipliers.resize(size_t(engram.n_layers) * engram.max_ngram);
    for (uint32_t s = 0; s < engram.n_layers; ++s) {
        for (uint32_t c = 0; c < engram.n_hash_cols; ++c) {
            const size_t i = size_t(s) * engram.n_hash_cols + c;
            engram.primes[i] = 4093 + int64_t(i) * 2;
            engram.offsets[i] = int64_t((c * 13u + s * 7u) % 300u);
        }
        for (uint32_t n = 0; n < engram.max_ngram; ++n)
            engram.multipliers[size_t(s) * engram.max_ngram + n] = 3 + int64_t(n) * 2 + int64_t(s);
    }
    for (int b = 0; b < 256; ++b) {
        uint32_t sign = (uint32_t(b) & 0x80u) << 24;
        uint32_t exp = (uint32_t(b) >> 3) & 0x0Fu;
        uint32_t man = uint32_t(b) & 0x07u;
        if (exp == 0u) {
            float v = float(man) / 512.0f;
            engram.fp8_lut[b] = (b & 0x80) ? -v : v;
        } else if (exp == 15u && man == 7u) {
            engram.fp8_lut[b] = 0.0f;
        } else {
            uint32_t fb = sign | ((exp + 120u) << 23) | (man << 20);
            std::memcpy(&engram.fp8_lut[b], &fb, 4);
        }
    }
    make_layer(engram.ssd_layers[0], dir, "l1", 8192);
    make_layer(engram.ssd_layers[1], dir, "l14", 8192);
}

static uint16_t* alloc_rows(size_t count) {
    uint16_t* p = nullptr;
    assert(::posix_memalign((void**)&p, 64, count * sizeof(uint16_t)) == 0);
    std::memset(p, 0, count * sizeof(uint16_t));
    return p;
}

static void same_rows(const uint16_t* expected, id<MTLBuffer> buffer, size_t count) {
    assert(buffer && buffer.length >= count * sizeof(uint16_t));
    assert(std::memcmp(expected, buffer.contents, count * sizeof(uint16_t)) == 0);
}

static void wait_ready(DS41Engine& e, uint64_t l1, uint64_t l14) {
    assert(e.eng_prefetch_grp);
    dispatch_group_wait(e.eng_prefetch_grp, DISPATCH_TIME_FOREVER);
    assert(e.eng_next_ev[0].signaledValue == e.eng_next_val[0]);
    assert(e.eng_next_ev[1].signaledValue == e.eng_next_val[1]);
    assert(l1 <= e.eng_next_val[0] && l14 <= e.eng_next_val[1]);
}

int main() {
    @autoreleasepool {
        char tmp[] = "/tmp/ds41-engram-prefetch.XXXXXX";
        assert(::mkdtemp(tmp) != nullptr);
        const std::string dir = tmp;
        constexpr uint32_t M1 = 24, M2 = 32, M = M1 + M2;

        DS41Engine e;
        e.mtl.device = MTLCreateSystemDefaultDevice();
        assert(e.mtl.device);
        e.mtl.queue = [e.mtl.device newCommandQueue];
        assert(e.mtl.queue);
        init_synthetic(e.engram, dir);
        for (const char* name : {"/l1.w", "/l1.s", "/l14.w", "/l14.s"})
            ::unlink((dir + name).c_str());
        ::rmdir(dir.c_str());
        e.engram.preallocate_scratch(M);

        const size_t bytes = size_t(M2) * 6144u * sizeof(uint16_t);
        for (int k = 0; k < 2; ++k) {
            e.b_eng_in[k] = [e.mtl.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            e.b_eng_next[k] = [e.mtl.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            e.eng_event[k] = [e.mtl.device newSharedEvent];
            e.eng_next_ev[k] = [e.mtl.device newSharedEvent];
            assert(e.b_eng_in[k] && e.b_eng_next[k] && e.eng_event[k] && e.eng_next_ev[k]);
        }

        std::vector<int32_t> ids(M);
        for (uint32_t i = 0; i < M; ++i) ids[i] = int32_t(10u + (i * 7u) % 400u);
        e.engram.update_tokens(ids.data(), M, 0);

        uint16_t* serial1[2] = {alloc_rows(size_t(M1) * 6144u), alloc_rows(size_t(M1) * 6144u)};
        uint16_t* serial2[2] = {alloc_rows(size_t(M2) * 6144u), alloc_rows(size_t(M2) * 6144u)};
        for (int k = 0; k < 2; ++k) {
            e.engram.fetch_engram_bf16(uint32_t(k), 0, M1, serial1[k]);
            e.engram.fetch_engram_bf16(uint32_t(k), M1, M2, serial2[k]);
        }

        uint64_t l1 = 0, l14 = 0;
        dispatch_group_t grp = nullptr;
        e.arm_engram_prefetch(0, M1, true, true);
        assert(e.eng_prefetch_M == M1 && e.eng_prefetch_start == 0);
        assert(e.eng_next_val[0] == 1 && e.eng_next_val[1] == 1);
        wait_ready(e, 1, 1);
        assert(e.take_engram_prefetch(0, M1, l1, l14, grp));
        assert(l1 == e.eng_event_val[0] && l14 == e.eng_event_val[1]);
        assert(e.eng_event[0].signaledValue >= l1 && e.eng_event[1].signaledValue >= l14);
        assert(e.eng_prefetch_M == 0 && e.eng_prefetch_start == UINT32_MAX && !e.eng_prefetch_grp);
        for (int k = 0; k < 2; ++k) same_rows(serial1[k], e.b_eng_in[k], size_t(M1) * 6144u);

        e.arm_engram_prefetch(M1, M2, true, true, grp);
        assert(e.eng_prefetch_M == M2 && e.eng_prefetch_start == M1);
        wait_ready(e, 1, 1);
        assert(e.take_engram_prefetch(M1, M2, l1, l14, grp));
        assert(l1 == e.eng_event_val[0] && l14 == e.eng_event_val[1]);
        for (int k = 0; k < 2; ++k) same_rows(serial2[k], e.b_eng_in[k], size_t(M2) * 6144u);

        // A handoff waits for and drops the pending prefetch. Re-arming after
        // it returns must refetch the same rows, not reuse overwritten scratch.
        e.arm_engram_prefetch(0, M1, true, true);
        wait_ready(e, 1, 1);
        assert(e.take_engram_prefetch(0, M1, l1, l14, grp));
        uint64_t before[2] = {e.eng_next_val[0], e.eng_next_val[1]};
        e.arm_engram_prefetch(M1, M2, true, true, grp);
        wait_ready(e, before[0], before[1]);
        const uint64_t armed[2] = {e.eng_next_val[0], e.eng_next_val[1]};
        e.wait_engram_prefetch();
        assert(!e.eng_prefetch_grp && e.eng_prefetch_M == 0 && e.eng_prefetch_start == UINT32_MAX);
        for (int k = 0; k < 2; ++k)
            std::memset(e.b_eng_next[k].contents, 0xAA, size_t(M2) * 6144u * sizeof(uint16_t));
        e.arm_engram_prefetch(M1, M2, true, true);
        assert(e.eng_next_val[0] == armed[0] + 1 && e.eng_next_val[1] == armed[1] + 1);
        wait_ready(e, armed[0] + 1, armed[1] + 1);
        assert(e.take_engram_prefetch(M1, M2, l1, l14, grp));
        assert(l1 == e.eng_event_val[0] && l14 == e.eng_event_val[1]);
        assert(e.eng_event[0].signaledValue >= l1 && e.eng_event[1].signaledValue >= l14);
        for (int k = 0; k < 2; ++k) same_rows(serial2[k], e.b_eng_in[k], size_t(M2) * 6144u);
        for (int k = 0; k < 2; ++k) {
            std::free(serial1[k]);
            std::free(serial2[k]);
        }
        std::puts("VERIFIED synthetic Engram prefetch: two chunks and handoff re-arm match serial rows");
    }
    return 0;
}
