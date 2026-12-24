#pragma once
#include "safetensors.hpp"
#include "arm64_kernels.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace ds41 {

struct EngramMmapLayer {
    int fd_w = -1, fd_s = -1;
    const uint8_t* map_w = nullptr; size_t map_w_len = 0; uint64_t off_w = 0;
    const uint8_t* map_s = nullptr; size_t map_s_len = 0; uint64_t off_s = 0;
    uint64_t num_rows = 0;

    ~EngramMmapLayer() {
        if (map_w && map_w != MAP_FAILED) munmap((void*)map_w, map_w_len);
        if (map_s && map_s != MAP_FAILED) munmap((void*)map_s, map_s_len);
        if (fd_w >= 0) close(fd_w);
        if (fd_s >= 0) close(fd_s);
    }

    bool open_from_repo(const SafetensorsRepo& repo, int layer_id) {
        std::string kw = "layers." + std::to_string(layer_id) + ".engram.embed.weight";
        std::string ks = "layers." + std::to_string(layer_id) + ".engram.embed.scale";
        auto itw = repo.tensors.find(kw);
        auto its = repo.tensors.find(ks);
        if (itw == repo.tensors.end() || its == repo.tensors.end()) return false;
        num_rows = (uint64_t)itw->second.shape[0];

        auto map_file = [](const std::string& path, int& fd, const uint8_t*& ptr, size_t& len) -> bool {
            fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) return false;
            struct stat st{};
            fstat(fd, &st);
            len = (size_t)st.st_size;
            void* p = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p == MAP_FAILED) { ::close(fd); fd = -1; return false; }
            ::madvise(p, len, MADV_RANDOM);
            ptr = static_cast<const uint8_t*>(p);
            return true;
        };

        off_w = itw->second.data_offset;
        off_s = its->second.data_offset;
        if (!map_file(repo.model_dir + "/" + itw->second.file, fd_w, map_w, map_w_len)) return false;
        if (!map_file(repo.model_dir + "/" + its->second.file, fd_s, map_s, map_s_len)) return false;
        return true;
    }
};

struct EngramHasher {
    uint32_t vocab_size = 0;
    uint32_t comp_vocab = 0;
    int32_t  pad_id = 2;
    uint32_t n_layers = 0;
    uint32_t max_ngram = 4;
    uint32_t n_heads = 8;
    uint32_t n_hash_cols = 24; // (max_ngram - 1) * n_heads
    std::vector<uint32_t> layer_ids;
    std::vector<int32_t>  token_map;
    std::vector<int64_t>  primes;      // [n_layers * n_hash_cols]
    std::vector<int64_t>  offsets;     // [n_layers * n_hash_cols]
    std::vector<int64_t>  multipliers; // [n_layers * max_ngram]

    std::vector<int32_t>  seq_cache;   // compressed token ids for current sequence
    EngramMmapLayer       ssd_layers[2];
    float                 fp8_lut[256];
    mutable ds41_eng_req_t* scratch_reqs = nullptr;
    mutable ds41_eng_req_t* scratch_tmp  = nullptr;
    mutable ds41_eng_run_t* scratch_runs = nullptr;
    mutable size_t          scratch_cap  = 0;
    mutable dispatch_once_t feeder_once = 0;
    mutable dispatch_queue_t feeder_q = nullptr;
    mutable dispatch_queue_t work_q = nullptr;
    inline static int feeder_key = 0;

    ~EngramHasher() {
        std::free(scratch_reqs);
        std::free(scratch_tmp);
        std::free(scratch_runs);
    }

    inline void ensure_scratch(size_t n) const {
        if (__builtin_expect(n > scratch_cap, 0)) {
            std::free(scratch_reqs); std::free(scratch_tmp); std::free(scratch_runs);
            scratch_cap = (n + 4095u) & ~4095u;
            posix_memalign((void**)&scratch_reqs, 64, scratch_cap * sizeof(ds41_eng_req_t));
            posix_memalign((void**)&scratch_tmp,  64, scratch_cap * sizeof(ds41_eng_req_t));
            posix_memalign((void**)&scratch_runs, 64, scratch_cap * sizeof(ds41_eng_run_t));
        }
    }

    void preallocate_scratch(uint32_t max_M) {
        if (n_hash_cols == 0u) return;
        ensure_scratch(size_t(max_M) * n_hash_cols);
    }

    void ensure_feeder_queue() const {
        dispatch_once(&feeder_once, ^{
            dispatch_queue_t q = dispatch_queue_create("ds41.engram.feeder", DISPATCH_QUEUE_SERIAL);
            dispatch_queue_t w = dispatch_queue_create("ds41.engram.work", DISPATCH_QUEUE_CONCURRENT);
            if (q) {
                dispatch_queue_set_specific(q, &feeder_key, &feeder_key, nullptr);
            }
            feeder_q = q;
            work_q = w;
        });
    }

    bool on_feeder_queue() const {
        return dispatch_get_specific(&feeder_key) != nullptr;
    }

    dispatch_queue_t feeder_queue() const {
        ensure_feeder_queue();
        return feeder_q;
    }

    dispatch_queue_t work_queue() const {
        ensure_feeder_queue();
        return work_q;
    }

    bool init(const std::string& bin_path, const SafetensorsRepo& repo) {
        ensure_feeder_queue();
        // Build exact FP8 E4M3FN LUT
        for (int b = 0; b < 256; ++b) {
            uint32_t sign = (uint32_t(b) & 0x80u) << 24;
            uint32_t exp = (uint32_t(b) >> 3) & 0x0Fu;
            uint32_t man = uint32_t(b) & 0x07u;
            if (exp == 0u) {
                float v = float(man) / 512.0f;
                fp8_lut[b] = (b & 0x80) ? -v : v;
            } else if (exp == 15u && man == 7u) {
                fp8_lut[b] = 0.0f;
            } else {
                uint32_t fb = sign | ((exp + 120u) << 23) | (man << 20);
                std::memcpy(&fp8_lut[b], &fb, 4);
            }
        }

        FILE* f = std::fopen(bin_path.c_str(), "rb");
        if (!f) return false;
        char magic[4];
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "ENG1", 4) != 0) { std::fclose(f); return false; }
        std::fread(&vocab_size, 4, 1, f);
        std::fread(&comp_vocab, 4, 1, f);
        std::fread(&pad_id, 4, 1, f);
        std::fread(&n_layers, 4, 1, f);
        std::fread(&max_ngram, 4, 1, f);
        std::fread(&n_heads, 4, 1, f);
        n_hash_cols = (max_ngram - 1) * n_heads;

        layer_ids.resize(n_layers);
        token_map.resize(vocab_size);
        primes.resize(n_layers * n_hash_cols);
        offsets.resize(n_layers * n_hash_cols);
        multipliers.resize(n_layers * max_ngram);

        std::fread(layer_ids.data(), 4, n_layers, f);
        std::fread(token_map.data(), 4, vocab_size, f);
        std::fread(primes.data(), 8, n_layers * n_hash_cols, f);
        std::fread(offsets.data(), 8, n_layers * n_hash_cols, f);
        std::fread(multipliers.data(), 8, n_layers * max_ngram, f);
        std::fclose(f);

        for (uint32_t i = 0; i < n_layers && i < 2; ++i) {
            if (!ssd_layers[i].open_from_repo(repo, (int)layer_ids[i])) return false;
        }
        return true;
    }

    void reset() { seq_cache.clear(); }

    // Append tokens at start_pos and fetch dequantized BF16 engram features [M, 6144] for layer_slot (0=L1, 1=L14)
    void update_tokens(const int32_t* token_ids, uint32_t M, uint32_t start_pos) {
        if (seq_cache.size() < start_pos + M) seq_cache.resize(start_pos + M, pad_id);
        for (uint32_t m = 0; m < M; ++m) {
            int32_t tid = token_ids[m];
            seq_cache[start_pos + m] = (tid >= 0 && tid != 129264 && uint32_t(tid) < vocab_size) ? token_map[tid] : pad_id;
        }
    }

    inline void fetch_one_col(uint32_t layer_slot, uint32_t start_pos, uint32_t m, uint32_t col, uint16_t* dst_bf16) const {
        const auto& ssd = ssd_layers[layer_slot];
        const int64_t* mult = multipliers.data() + layer_slot * max_ngram;
        const int64_t* prm  = primes.data() + layer_slot * n_hash_cols;
        const int64_t* off  = offsets.data() + layer_slot * n_hash_cols;
        const uint8_t* base_w = ssd.map_w + ssd.off_w;
        const uint8_t* base_s = ssd.map_s + ssd.off_s;

        uint32_t pos = start_pos + m;
        uint32_t ng = 1u + (col / n_heads);
        int64_t t0 = int64_t(seq_cache[pos]);
        int64_t rolling = t0 * mult[0];
        for (uint32_t sh = 1u; sh <= ng; ++sh) {
            int64_t tk = (pos >= sh) ? int64_t(seq_cache[pos - sh]) : int64_t(pad_id);
            rolling ^= (tk * mult[sh]);
        }
        int64_t p = prm[col];
        int64_t rem = rolling % p;
        if (rem < 0) rem += p;
        uint64_t row = uint64_t(rem + off[col]);
        if (row >= ssd.num_rows) row = 0;

        const uint8_t* wr = base_w + row * 256ULL;
        const uint8_t* sr = base_s + row * 8ULL;
        uint16_t* dst = dst_bf16 + size_t(m) * (n_hash_cols * 256u) + size_t(col) * 256u;
        arm64_engram_dequant_256(wr, sr, fp8_lut, dst);
    }

    inline uint64_t compute_row(uint32_t layer_slot, uint32_t pos, uint32_t col) const {
        const auto& ssd = ssd_layers[layer_slot];
        const int64_t* mult = multipliers.data() + layer_slot * max_ngram;
        const int64_t* prm  = primes.data() + layer_slot * n_hash_cols;
        const int64_t* off  = offsets.data() + layer_slot * n_hash_cols;
        uint32_t ng = 1u + (col / n_heads);
        int64_t rolling = int64_t(seq_cache[pos]) * mult[0];
        for (uint32_t sh = 1u; sh <= ng; ++sh) {
            int64_t tk = (pos >= sh) ? int64_t(seq_cache[pos - sh]) : int64_t(pad_id);
            rolling ^= (tk * mult[sh]);
        }
        int64_t p = prm[col];
        int64_t rem = rolling % p;
        if (rem < 0) rem += p;
        uint64_t row = uint64_t(rem + off[col]);
        return (row < ssd.num_rows) ? row : 0ULL;
    }

    inline void dequant_row_bf16(uint32_t layer_slot, uint64_t row, uint16_t* dst256) const {
        const auto& ssd = ssd_layers[layer_slot];
        uint8_t wr[256];
        ::pread(ssd.fd_w, wr, 256u, off_t(ssd.off_w + row * 256ULL));
        const uint8_t* sr = (ssd.map_s + ssd.off_s) + row * 8ULL;
        arm64_engram_dequant_256(wr, sr, fp8_lut, dst256);
    }

    void fetch_engram_bf16_raw(uint32_t layer_slot, uint32_t start_pos, uint32_t M, uint16_t* dst_bf16,
                               uint64_t* unique_out) const {
        dispatch_queue_t q = work_queue();
        if (M >= 64u) {
            // V14: Zero-heap C 3-pass LSD radix sort + 64-way sorted pread + AArch64 BFCVTN ASM dequant.
            // Fan-outs use the private work queue inside one serial feeder block, so scratch_* has a single writer.
            size_t total = size_t(M) * n_hash_cols;
            ensure_scratch(total);
            ds41_eng_req_t* rp = scratch_reqs;
            ds41_eng_run_t* up = scratch_runs;
            uint32_t hash_workers = 16u;
            uint32_t m_per = (M + hash_workers - 1u) / hash_workers;
            dispatch_apply(hash_workers, q, ^(size_t wid) {
                uint32_t ms = uint32_t(wid * m_per);
                uint32_t me = (ms + m_per < M) ? (ms + m_per) : M;
                for (uint32_t m = ms; m < me; ++m) {
                    uint32_t pos = start_pos + m;
                    uint32_t base_idx = m * n_hash_cols;
                    for (uint32_t c = 0; c < n_hash_cols; ++c) {
                        rp[base_idx + c].row     = compute_row(layer_slot, pos, c);
                        rp[base_idx + c].out_idx = base_idx + c;
                    }
                }
            });
            arm64_engram_radix_sort(rp, scratch_tmp, total);
            size_t n_uniq = 0;
            for (size_t i = 0; i < total; ) {
                uint64_t r = rp[i].row;
                size_t j = i + 1;
                while (j < total && rp[j].row == r) ++j;
                up[n_uniq].row       = r;
                up[n_uniq].req_start = uint32_t(i);
                up[n_uniq].req_count = uint32_t(j - i);
                ++n_uniq;
                i = j;
            }
            uint32_t n_workers = 64u;
            size_t per = (n_uniq + n_workers - 1u) / n_workers;
            dispatch_apply(n_workers, q, ^(size_t cid) {
                size_t s = cid * per;
                size_t e = (s + per < n_uniq) ? (s + per) : n_uniq;
                uint16_t tmp[256];
                for (size_t u = s; u < e; ++u) {
                    const ds41_eng_run_t run = up[u];
                    if (run.req_count == 1u) {
                        dequant_row_bf16(layer_slot, run.row, dst_bf16 + size_t(rp[run.req_start].out_idx) * 256u);
                    } else {
                        dequant_row_bf16(layer_slot, run.row, tmp);
                        for (uint32_t k = 0; k < run.req_count; ++k) {
                            std::memcpy(dst_bf16 + size_t(rp[run.req_start + k].out_idx) * 256u, tmp, 512u);
                        }
                    }
                }
            });
            if (unique_out) *unique_out = n_uniq;
        } else if (M >= 16u) {
            uint32_t n_chunks = 24u;
            uint32_t per = (M + n_chunks - 1u) / n_chunks;
            dispatch_apply(n_chunks, q, ^(size_t cid) {
                size_t s = cid * per;
                size_t e = (s + per < M) ? (s + per) : size_t(M);
                for (size_t m = s; m < e; ++m)
                    for (uint32_t c = 0; c < n_hash_cols; ++c)
                        fetch_one_col(layer_slot, start_pos, uint32_t(m), c, dst_bf16);
            });
            if (unique_out) *unique_out = size_t(M) * n_hash_cols;
        } else {
            size_t total = size_t(M) * n_hash_cols;
            dispatch_apply(total, q, ^(size_t idx) {
                uint32_t m = uint32_t(idx / n_hash_cols);
                uint32_t c = uint32_t(idx % n_hash_cols);
                fetch_one_col(layer_slot, start_pos, m, c, dst_bf16);
            });
            if (unique_out) *unique_out = total;
        }
    }

    void fetch_engram_bf16(uint32_t layer_slot, uint32_t start_pos, uint32_t M, uint16_t* dst_bf16,
                           uint64_t* unique_out = nullptr) const {
        ensure_feeder_queue();
        if (on_feeder_queue() || !feeder_q) {
            fetch_engram_bf16_raw(layer_slot, start_pos, M, dst_bf16, unique_out);
            return;
        }
        const auto dispatched = std::chrono::steady_clock::now();
        __block uint64_t unique_rows = 0;
        const EngramHasher* self = this;
        dispatch_sync(feeder_q, ^{
            self->fetch_engram_bf16_raw(layer_slot, start_pos, M, dst_bf16, &unique_rows);
        });
        if (unique_out) *unique_out = unique_rows;
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - dispatched).count();
        std::fprintf(stderr, "[engram] layer=%u M=%u start_pos=%u unique=%llu us=%lld ev=0\n",
                     layer_slot == 0u ? 1u : 14u, M, start_pos,
                     (unsigned long long)unique_rows, (long long)us);
    }

    // V15 Tree Leaf Engram fetch: slots 0..trunk_len-1 use seq_cache[start_pos+m],
    // leaves inherit all parent tokens through start_pos+leaf_depth-1.
    void fetch_engram_tree_bf16_raw(uint32_t layer_slot, uint32_t start_pos, uint32_t trunk_len,
                                    const int32_t* leaf_toks, uint32_t n_alt, uint16_t* dst_bf16,
                                    uint32_t leaf_depth, uint64_t* unique_out) const {
        uint32_t M = trunk_len + n_alt;
        dispatch_queue_t q = work_queue();
        size_t total = size_t(M) * n_hash_cols;
        dispatch_apply(total, q, ^(size_t idx) {
            uint32_t m = uint32_t(idx / n_hash_cols);
            uint32_t c = uint32_t(idx % n_hash_cols);
            if (m < trunk_len) {
                fetch_one_col(layer_slot, start_pos, m, c, dst_bf16);
            } else {
                const auto& ssd = ssd_layers[layer_slot];
                const int64_t* mult = multipliers.data() + layer_slot * max_ngram;
                const int64_t* prm  = primes.data() + layer_slot * n_hash_cols;
                const int64_t* off  = offsets.data() + layer_slot * n_hash_cols;
                int32_t raw_tid = leaf_toks[m - trunk_len];
                int32_t ct0 = (raw_tid >= 0 && raw_tid != 129264 && uint32_t(raw_tid) < vocab_size) ? token_map[raw_tid] : pad_id;
                uint32_t ng = 1u + (c / n_heads);
                int64_t rolling = int64_t(ct0) * mult[0];
                for (uint32_t sh = 1u; sh <= ng; ++sh) {
                    int64_t tk = (start_pos + leaf_depth >= sh) ? int64_t(seq_cache[start_pos + leaf_depth - sh]) : int64_t(pad_id);
                    rolling ^= (tk * mult[sh]);
                }
                int64_t p = prm[c];
                int64_t rem = rolling % p;
                if (rem < 0) rem += p;
                uint64_t row = uint64_t(rem + off[c]);
                if (row >= ssd.num_rows) row = 0ULL;
                const uint8_t* wr = (ssd.map_w + ssd.off_w) + row * 256ULL;
                const uint8_t* sr = (ssd.map_s + ssd.off_s) + row * 8ULL;
                uint16_t* dst = dst_bf16 + size_t(m) * (n_hash_cols * 256u) + size_t(c) * 256u;
                arm64_engram_dequant_256(wr, sr, fp8_lut, dst);
            }
        });
        if (unique_out) *unique_out = total;
    }

    void fetch_engram_tree_bf16(uint32_t layer_slot, uint32_t start_pos, uint32_t trunk_len,
                                const int32_t* leaf_toks, uint32_t n_alt, uint16_t* dst_bf16, uint32_t leaf_depth,
                                uint64_t* unique_out = nullptr) const {
        ensure_feeder_queue();
        if (on_feeder_queue() || !feeder_q) {
            fetch_engram_tree_bf16_raw(layer_slot, start_pos, trunk_len, leaf_toks, n_alt, dst_bf16, leaf_depth, unique_out);
            return;
        }
        const auto dispatched = std::chrono::steady_clock::now();
        __block uint64_t unique_rows = 0;
        const EngramHasher* self = this;
        dispatch_sync(feeder_q, ^{
            self->fetch_engram_tree_bf16_raw(layer_slot, start_pos, trunk_len, leaf_toks, n_alt,
                                             dst_bf16, leaf_depth, &unique_rows);
        });
        if (unique_out) *unique_out = unique_rows;
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - dispatched).count();
        std::fprintf(stderr, "[engram] layer=%u M=%u start_pos=%u unique=%llu us=%lld ev=0\n",
                     layer_slot == 0u ? 1u : 14u, trunk_len + n_alt, start_pos,
                     (unsigned long long)unique_rows, (long long)us);
    }

    // Fetch BOTH Engram layers (0=L1, 1=L14) with one parallel fan-out on the private work queue.
    void fetch_engram_both_bf16_raw(uint32_t start_pos, uint32_t M, uint16_t* dst0, uint16_t* dst1,
                                    uint64_t* unique_out) const {
        dispatch_queue_t q = work_queue();
        if (M >= 16u) {
            uint32_t n_chunks = 24u;
            uint32_t total_toks = M * 2u;
            uint32_t per = (total_toks + n_chunks - 1u) / n_chunks;
            dispatch_apply(n_chunks, q, ^(size_t cid) {
                size_t s = cid * per;
                size_t e = (s + per < total_toks) ? (s + per) : size_t(total_toks);
                for (size_t t = s; t < e; ++t) {
                    uint32_t ls = uint32_t(t >= M ? 1u : 0u);
                    uint32_t m  = uint32_t(t >= M ? (t - M) : t);
                    uint16_t* dst = (ls == 0u) ? dst0 : dst1;
                    for (uint32_t c = 0; c < n_hash_cols; ++c)
                        fetch_one_col(ls, start_pos, m, c, dst);
                }
            });
        } else {
            size_t per_layer = size_t(M) * n_hash_cols;
            dispatch_apply(per_layer * 2u, q, ^(size_t idx) {
                uint32_t ls = (idx >= per_layer) ? 1u : 0u;
                size_t rem  = (ls == 0u) ? idx : (idx - per_layer);
                uint32_t m  = uint32_t(rem / n_hash_cols);
                uint32_t c  = uint32_t(rem % n_hash_cols);
                fetch_one_col(ls, start_pos, m, c, (ls == 0u) ? dst0 : dst1);
            });
        }
        if (unique_out) *unique_out = size_t(M) * n_hash_cols;
    }

    void fetch_engram_both_bf16(uint32_t start_pos, uint32_t M, uint16_t* dst0, uint16_t* dst1) const {
        ensure_feeder_queue();
        if (on_feeder_queue() || !feeder_q) {
            fetch_engram_both_bf16_raw(start_pos, M, dst0, dst1, nullptr);
            return;
        }
        const auto dispatched = std::chrono::steady_clock::now();
        __block uint64_t unique_rows = 0;
        const EngramHasher* self = this;
        dispatch_sync(feeder_q, ^{
            self->fetch_engram_both_bf16_raw(start_pos, M, dst0, dst1, &unique_rows);
        });
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - dispatched).count();
        std::fprintf(stderr, "[engram] layer=1 M=%u start_pos=%u unique=%llu us=%lld ev=0\n",
                     M, start_pos, (unsigned long long)unique_rows, (long long)us);
        std::fprintf(stderr, "[engram] layer=14 M=%u start_pos=%u unique=%llu us=%lld ev=0\n",
                     M, start_pos, (unsigned long long)unique_rows, (long long)us);
    }
};

} // namespace ds41
