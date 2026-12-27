#include "engine.hpp"
#include "sampling.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <thread>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <CommonCrypto/CommonDigest.h>

namespace ds41 {


// ---- Prefix KV disk tiers ---------------------------------------------------
// One file per snapshot: header, tokens, sliding windows, compressor state, then
// the compressed KV and indexer keys of the four KV source layers. Every file is
// bound to the weights, tokenizer and KV layout by a fingerprint in its header,
// so a file written under anything else is ignored, never loaded.

namespace {

struct KvFileHeader {
    char magic[8];
    uint32_t version, num_layers, n_tokens, has_mtp_kv, n_imgs, flags;
    uint32_t kv_src[4];
    uint32_t compress[4];
    uint64_t comp_bytes[4];
    uint64_t idx_bytes[4];
    uint64_t tokens_hash;
    char fingerprint[64];
    uint64_t window_tokens;
    uint64_t reserved[5];
};

uint64_t kv_tokens_hash(const std::vector<int32_t>& tokens) {
    uint64_t h = 1469598103934665603ULL;
    for (int32_t t : tokens)
        for (int b = 0; b < 4; ++b) {
            h ^= uint64_t((uint32_t(t) >> (8 * b)) & 0xffu);
            h *= 1099511628211ULL;
        }
    return h;
}

std::string kv_hex(uint64_t v) {
    static const char* digits = "0123456789abcdef";
    std::string s(16, '0');
    for (int i = 15; i >= 0; --i) {
        s[size_t(i)] = digits[v & 0xfu];
        v >>= 4;
    }
    return s;
}

std::string kv_digest_bytes(const void* data, size_t size) {
    unsigned char md[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, (CC_LONG)size, md);
    static const char* digits = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (unsigned char c : md) {
        s += digits[c >> 4];
        s += digits[c & 15];
    }
    return s;
}

std::string kv_digest_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::string();
    std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return kv_digest_bytes(data.data(), data.size());
}

uint64_t kv_now_s() {
    return uint64_t(std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
}

bool kv_read_full(int fd, void* out, size_t size) {
    size_t done = 0;
    while (done < size) {
        ssize_t r = ::read(fd, (char*)out + done, size - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += size_t(r);
    }
    return true;
}

bool kv_make_dirs(const std::string& dir) {
    if (dir.empty()) return false;
    for (size_t i = 1; i < dir.size(); ++i) {
        if (dir[i] == '/' && i > 1) {
            const std::string part = dir.substr(0, i);
            if (::mkdir(part.c_str(), 0700) != 0 && errno != EEXIST) return false;
        }
    }
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) return false;
    struct stat st;
    return ::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string kv_basename(const std::string& path) {
    const size_t p = path.find_last_of('/');
    return p == std::string::npos ? path : path.substr(p + 1);
}

bool kv_same_file(const struct stat& a, const struct stat& b) {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size &&
        a.st_mtimespec.tv_sec == b.st_mtimespec.tv_sec && a.st_mtimespec.tv_nsec == b.st_mtimespec.tv_nsec &&
        a.st_ctimespec.tv_sec == b.st_ctimespec.tv_sec && a.st_ctimespec.tv_nsec == b.st_ctimespec.tv_nsec;
}

bool kv_copy_file(int in, int out) {
    std::vector<char> buf(1u << 20);
    for (;;) {
        ssize_t r = ::read(in, buf.data(), buf.size());
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) return true;
        ssize_t done = 0;
        while (done < r) {
            ssize_t w = ::write(out, buf.data() + done, size_t(r - done));
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                done = -1;
                break;
            }
            done += w;
        }
        if (done < 0) break;
    }
    return false;
}

// Renaming changes ctime. Verify that the destination still names the
// exact file the writer closed, never just a file of the right length.
bool kv_published(const std::string& path, const struct stat& staged, struct stat& published) {
    return ::lstat(path.c_str(), &published) == 0 && S_ISREG(published.st_mode) &&
           published.st_nlink == 1 && published.st_dev == staged.st_dev &&
           published.st_ino == staged.st_ino && published.st_size == staged.st_size;
}

// Publish complete files only. A foreign build may own the same token filename.
bool kv_move_file(const std::string& from, const std::string& to, const struct stat& expected,
                  struct stat& published) {
    struct stat current {};
    if (::lstat(from.c_str(), &current) || !kv_same_file(expected, current)) return false;
    if (::renamex_np(from.c_str(), to.c_str(), RENAME_EXCL) == 0)
        return kv_published(to, expected, published);
    if (errno != EXDEV) return false;
    const int in = ::open(from.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (in < 0) return false;
    std::string tmp = to + ".XXXXXX.tmp";
    int out = ::mkstemps(tmp.data(), 4);
    struct stat before {}, after {};
    bool ok = out >= 0 && ::fstat(in, &before) == 0 && kv_same_file(before, expected) &&
              kv_copy_file(in, out) && ::lstat(from.c_str(), &after) == 0 && kv_same_file(before, after);
    ::close(in);
    if (out < 0) return false;
    struct stat staged {};
    const timespec times[2] = {expected.st_atimespec, expected.st_mtimespec};
    if (ok) ok = ::futimens(out, times) == 0 && ::fstat(out, &staged) == 0 &&
                 staged.st_size == expected.st_size;
    if (::close(out) != 0) ok = false;
    if (!ok || ::renamex_np(tmp.c_str(), to.c_str(), RENAME_EXCL) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    if (!kv_published(to, staged, published)) return false;
    // A reader may still touch the original, or it may have been replaced
    // while the destination was being published. Never remove a replacement.
    if (::lstat(from.c_str(), &current) || !kv_same_file(expected, current)) return true;
    if (::unlink(from.c_str()) != 0 && errno != ENOENT)
        std::printf("[kv-disk] moved but could not remove source: %s\n", kv_basename(from).c_str());
    return true;
}

bool kv_header_ok(const KvFileHeader& h, const std::string& fingerprint, int num_layers, uint32_t max_seq_len, uint32_t window_tokens) {
    static const int kv_src_layers[4] = {2, 8, 14, 20};
    if (std::memcmp(h.magic, "DSKV0001", 8) != 0) return false;
    if ((h.version != 1u && h.version != 2u) || h.num_layers != (uint32_t)num_layers || h.n_imgs != 0u || (h.flags & ~1u) != 0u || h.has_mtp_kv > 1u) return false;
    if (h.n_tokens == 0u || h.n_tokens >= max_seq_len || h.window_tokens == 0u || h.window_tokens != window_tokens) return false;
    for (int s = 0; s < 4; ++s) {
        if (h.kv_src[s] != (uint32_t)kv_src_layers[s] || h.compress[s] != (s == 3 ? 1u : 2u)) return false;
        const uint64_t comp = uint64_t(h.n_tokens / h.compress[s]);
        if (h.comp_bytes[s] != comp * 512u * 2u || h.idx_bytes[s] != comp * 128u * 2u) return false;
    }
    return true;
}

bool kv_fingerprint_ok(const KvFileHeader& h, const std::string& fingerprint) {
    return std::memcmp(h.fingerprint, fingerprint.c_str(), 64) == 0;
}

uint64_t kv_file_bytes(const KvFileHeader& h, int num_layers) {
    uint64_t payload = 0;
    for (int s = 0; s < 4; ++s) payload += h.comp_bytes[s] + h.idx_bytes[s];
    return uint64_t(sizeof(KvFileHeader)) + uint64_t(h.n_tokens) * 4u + uint64_t(num_layers) * uint64_t(h.window_tokens) * 512u * 2u
         + (h.has_mtp_kv ? 3u * uint64_t(h.window_tokens) * 512u * 2u : 0u) + 2u * 3u * 512u * 4u + payload;
}

// The index may outlive a path. Check the current inode and the entire
// logical key before a move or eviction, without holding the lookup lock.
enum class KvOwnership { Current, Stale, Retry };
KvOwnership kv_ownership(const DS41Engine& eng, const DS41Engine::KvDiskEntry& entry,
                         struct stat& st) {
    const int fd = ::open(entry.path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return errno == ENOENT || errno == ELOOP ? KvOwnership::Stale : KvOwnership::Retry;
    struct Close { int fd; ~Close() { ::close(fd); } } close{fd};
    if (::fstat(fd, &st)) return KvOwnership::Retry;
    if (!S_ISREG(st.st_mode) || st.st_dev != entry.device || st.st_ino != entry.inode ||
        st.st_nlink != 1 || uint64_t(st.st_size) != entry.bytes) return KvOwnership::Stale;
    KvFileHeader h;
    if (!kv_read_full(fd, &h, sizeof(h))) return KvOwnership::Retry;
    if (!kv_fingerprint_ok(h, eng.kv_fingerprint) ||
        !kv_header_ok(h, eng.kv_fingerprint, eng.cfg.num_layers, eng.cfg.max_seq_len, eng.kv_window_tokens) ||
        kv_file_bytes(h, eng.cfg.num_layers) != entry.bytes || h.n_tokens != entry.tokens.size() ||
        bool(h.has_mtp_kv) != entry.has_mtp_kv || bool(h.flags & 1u) != entry.pinned ||
        kv_tokens_hash(entry.tokens) != h.tokens_hash) return KvOwnership::Stale;
    int32_t block[1024];
    for (size_t i = 0; i < entry.tokens.size();) {
        size_t n = std::min<size_t>(1024, entry.tokens.size()-i);
        if (!kv_read_full(fd, block, n*sizeof(int32_t))) return KvOwnership::Retry;
        if (std::memcmp(block, entry.tokens.data()+i, n*sizeof(int32_t))) return KvOwnership::Stale;
        i += n;
    }
    struct stat last {};
    return ::lstat(entry.path.c_str(), &last) == 0 && kv_same_file(st, last)
        ? KvOwnership::Current : KvOwnership::Retry;
}

// Remove temporary files left by a killed write. Called at start, before any write runs.
size_t kv_clean_tmp(const std::string& dir) {
    DIR* d = ::opendir(dir.c_str());
    if (!d) return 0;
    size_t removed = 0;
    while (struct dirent* ent = ::readdir(d)) {
        const std::string name = ent->d_name;
        // Only the old ".kv.tmp" and mkstemps(".kv.XXXXXX.tmp") forms
        // belong to this engine. Leave other files and links alone.
        const size_t p = name.rfind(".kv.");
        if (p == std::string::npos || p == 0 ||
            (name.substr(p) != ".kv.tmp" &&
             (p + 14 != name.size() || name.compare(p+10, 4, ".tmp") != 0))) continue;
        const auto path = dir + "/" + name;
        struct stat st {};
        if (::lstat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
            st.st_nlink == 1 && ::unlink(path.c_str()) == 0) ++removed;
    }
    ::closedir(d);
    if (removed) std::printf("[kv-disk] removed %zu leftover temporary file(s) in %s\n", removed, dir.c_str());
    return removed;
}

// Bytes of the entries of one tier. Entries in transit count for the tier they are moving to.
uint64_t kv_tier_bytes(const std::vector<DS41Engine::KvDiskEntry>& index, bool cold) {
    uint64_t sum = 0;
    for (const auto& e : index) {
        if (e.moving == 3u) continue;
        const bool tier = e.moving ? e.moving == 2u : e.cold;
        if (tier == cold) sum += e.bytes;
    }
    return sum;
}

struct KvMove {
    size_t idx;
    std::string from, to;
    bool to_cold, cooled;
    uint64_t idle;
};
struct KvErase {
    size_t idx;
    bool forget_only = false;
};

// Caps and tier moves. The caller holds kv_disk_mu. Nothing is copied here:
// the plan lists the files to move or delete, and kv_disk_enforce() does that
// work outside the lock, so a slow or absent cold volume cannot stall lookups.
void kv_plan_locked(std::vector<DS41Engine::KvDiskEntry>& index, const EngineConfig& cfg, std::vector<KvMove>& moves, std::vector<KvErase>& erases) {
    const uint64_t now = kv_now_s();
    const auto room_for = [&](uint64_t bytes) {
        return !cfg.kv_cold_dir.empty() && (!cfg.kv_cold_bytes || kv_tier_bytes(index, true) + bytes <= cfg.kv_cold_bytes);
    };
    // 1. Cold cap: the least recently used cold entry is deleted until the tier fits,
    //    so that entries arriving below find room and the cap holds at rest.
    if (cfg.kv_cold_bytes) {
        while (kv_tier_bytes(index, true) > cfg.kv_cold_bytes) {
            int victim = -1;
            for (size_t i = 0; i < index.size(); ++i)
                if (index[i].cold && !index[i].moving && (victim < 0 || index[i].used < index[size_t(victim)].used)) victim = int(i);
            if (victim < 0) break;
            erases.push_back(KvErase{size_t(victim)});
            index[size_t(victim)].moving = 3u;
        }
    }
    // 2. Idle warm entries move to the cold tier; pinned entries stay; an idle entry
    //    that would not fit is deleted, because it can no longer be kept anywhere.
    if (!cfg.kv_cold_dir.empty()) {
        for (size_t i = 0; i < index.size(); ++i) {
            auto& e = index[i];
            if (e.cold || e.moving || e.pinned || now - e.used < cfg.kv_cold_after_s) continue;
            if (room_for(e.bytes)) {
                moves.push_back(KvMove{i, e.path, cfg.kv_cold_dir + "/" + kv_basename(e.path), true, false, now - e.used});
                e.moving = 2u;
            } else {
                erases.push_back(KvErase{i});
                e.moving = 3u;
            }
        }
    }
    // 3. Cold entries used lately go back to the warm tier when they fit.
    for (size_t i = 0; i < index.size(); ++i) {
        auto& e = index[i];
        if (!e.cold || e.moving || e.bytes >= cfg.kv_cold_direct_bytes || now - e.used >= cfg.kv_cold_after_s) continue;
        if (kv_tier_bytes(index, false) + e.bytes > cfg.kv_warm_bytes) continue;
        moves.push_back(KvMove{i, e.path, cfg.kv_warm_dir + "/" + kv_basename(e.path), false, false, 0});
        e.moving = 1u;
    }
    // 4. Warm cap: the least recently used entry that is not pinned goes to the cold
    //    tier when that tier has room, otherwise it is deleted. Pinned entries stay.
    if (cfg.kv_warm_bytes) {
        while (kv_tier_bytes(index, false) > cfg.kv_warm_bytes) {
            int victim = -1;
            for (size_t i = 0; i < index.size(); ++i)
                if (!index[i].cold && !index[i].pinned && !index[i].moving && (victim < 0 || index[i].used < index[size_t(victim)].used)) victim = int(i);
            if (victim < 0) break;
            auto& e = index[size_t(victim)];
            if (room_for(e.bytes)) {
                moves.push_back(KvMove{size_t(victim), e.path, cfg.kv_cold_dir + "/" + kv_basename(e.path), true, true, 0});
                e.moving = 2u;
            } else {
                erases.push_back(KvErase{size_t(victim)});
                e.moving = 3u;
            }
        }
    }
}

} // namespace

struct GemmParams { uint32_t M, N, K; };
struct GroupParams { uint32_t M, G, R, D; };
struct NormParams { uint32_t M, D; float eps; };
struct HcParams { uint32_t M, D, hc, sinkhorn_iters; float norm_eps, hc_eps; };
struct RopeParams { uint32_t M, H, D, rope_dim, start_pos, inverse, stride_pos; uint32_t trunk_len = 0, leaf_depth = 1; };
struct MoeGateParams { uint32_t M, E, K, topk; float route_scale; uint32_t wide_w2=0; };
struct MoeParams { uint32_t M, N, K, topk, num_pairs; float swiglu_limit; };
struct MoeHcFusedParams { uint32_t M, D, topk; float eps; };
struct GatherParams     { uint32_t V_short, K; };
static_assert(sizeof(PrefillRowDesc) == 9 * 4, "PrefillRowDesc matches shaders/ds41.metal RowDesc");
struct Csa2MmaParams { uint32_t M, H, D, win_size, comp_len, topk_comp, start_pos, is_prefill, h_offset, stride_k, win_base_pos; float scale; uint32_t use_rows = 0, ratio = 0, topk_stride = 0; };
struct RingCopyParams { uint32_t old_start, old_cnt, win_size; };
struct WqbRopeParams { uint32_t M, N, K, start_pos; uint32_t trunk_len = 0, leaf_depth = 1; };
struct MarkovStepParams {
    uint32_t step,V,D;
    float temperature=0.f,top_p=1.f,u=0.f;
};
struct KvFusedParams { uint32_t M; uint32_t start_pos; uint32_t win_size; uint32_t write_ring_start; float eps; uint32_t trunk_len = 0, leaf_depth = 1; uint32_t use_rows = 0; };
struct AttnParams {
    uint32_t M, H, D, win_size, comp_len, topk_comp;
    uint32_t start_pos, is_prefill, win_base_pos; float scale;
    uint32_t trunk_len = 0, leaf_depth = 1, alt_comp_pos = 0xFFFFFFFFu, stop_at = 0;
    uint32_t use_rows = 0, ratio = 0, topk_stride = 0;
};
struct EngramParams { uint32_t M, D, hc; float eps, clamp_val; };
struct CompR2Params { uint32_t M, D, start_pos; float eps; uint32_t use_rows = 0; };
struct IndexerParams {
    uint32_t M, H, D, comp_len, ratio, topk;
    uint32_t start_pos, offset, is_prefill, use_cand;
    uint32_t is_cand_src, cand_topk_blocks, cand_block_size;
    float weight_scale;
    uint32_t trunk_len = 0, leaf_depth = 1, alt_comp_pos = 0xFFFFFFFFu;
    uint32_t use_rows = 0, score_stride = 0, topk_stride = 0;
};

static id<MTLBuffer> build_rope_table(MetalCtx& mtl, uint32_t dim, uint32_t max_seq,
                                      uint32_t orig_seq, double base, double factor,
                                      double beta_fast, double beta_slow) {
    size_t bytes = size_t(max_seq) * dim * sizeof(float);
    @autoreleasepool {
    id<MTLBuffer> buf = mtl.alloc_staging(bytes);
    float* out = (float*)[buf contents];
    uint32_t half = dim / 2;
    std::vector<double> inv_freq(half);
    for (uint32_t i = 0; i < half; ++i)
        inv_freq[i] = 1.0 / std::pow(base, double(2 * i) / double(dim));
    if (orig_seq > 0) {
        auto corrected = [&](double rot) {
            return double(dim) * std::log(double(orig_seq) / (rot * 2.0 * M_PI)) / (2.0 * std::log(base));
        };
        double low  = std::max(std::floor(corrected(beta_fast)), 0.0);
        double high = std::min(std::ceil(corrected(beta_slow)), double(dim - 1));
        for (uint32_t i = 0; i < half; ++i) {
            double ramp = std::clamp((double(i) - low) / std::max(high - low, 1e-3), 0.0, 1.0);
            double smooth = 1.0 - ramp;
            inv_freq[i] = (inv_freq[i] / factor) * (1.0 - smooth) + inv_freq[i] * smooth;
        }
    }
    for (uint32_t pos = 0; pos < max_seq; ++pos) {
        for (uint32_t i = 0; i < half; ++i) {
            double ang = double(pos) * inv_freq[i];
            out[size_t(pos) * dim + 2 * i]     = float(std::cos(ang));
            out[size_t(pos) * dim + 2 * i + 1] = float(std::sin(ang));
        }
    }
    return mtl.upload_private_ro(buf, bytes);
    }
}

static id<MTLBuffer> load_buf(MetalCtx& mtl, const SafetensorsRepo& repo, const std::string& name) {
    auto it = repo.tensors.find(name);
    if (it == repo.tensors.end()) {
        std::fprintf(stderr, "Missing tensor: %s\n", name.c_str());
        std::abort();
    }
    @autoreleasepool {
        id<MTLBuffer> stg = mtl.alloc_staging(it->second.nbytes);
        if (!repo.read_tensor(name, [stg contents], it->second.nbytes)) {
            std::fprintf(stderr, "Failed reading tensor: %s\n", name.c_str());
            std::abort();
        }
        return mtl.upload_private_ro(stg, it->second.nbytes);
    }
}

static FP8Weight load_fp8(MetalCtx& mtl, const SafetensorsRepo& repo, const std::string& prefix) {
    FP8Weight fw;
    auto it = repo.tensors.find(prefix + ".weight");
    if (it == repo.tensors.end()) {
        std::fprintf(stderr, "Missing FP8 weight: %s.weight\n", prefix.c_str());
        std::abort();
    }
    fw.N = (uint32_t)it->second.shape[0];
    fw.K = (uint32_t)it->second.shape[1];
    fw.w = load_buf(mtl, repo, prefix + ".weight");
    fw.s = load_buf(mtl, repo, prefix + ".scale");
    if ((fw.N==8192 && fw.K==4096) || (fw.N==5120 && (fw.K==8192 || fw.K==2304)) ||
        (fw.N==32768 && fw.K==1280) || (fw.N==2304 && fw.K==5120)) {
        // A second, losslessly interleaved view for large verification blocks.
        size_t bytes=size_t(fw.N)*fw.K;
        fw.packed=mtl.alloc_private_ro(bytes);
        @autoreleasepool {
            auto cb=[mtl.queue commandBuffer];auto enc=[cb computeCommandEncoder];
            mtl.set_pso(enc,PSO_pack_fp8_mma);
            mtl.set_buf(enc,fw.w,0,0);
            mtl.set_buf(enc,fw.packed,0,1);
            mtl.set_bytes(enc,&fw.K,sizeof(fw.K),2);
            mtl.disp_th(enc,MTLSizeMake(bytes/8,1,1),MTLSizeMake(256,1,1));
            [enc endEncoding];[cb commit];[cb waitUntilCompleted];
            if(cb.status!=MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr,"Metal FP8 packing failed\n");std::abort();
            }
        }
    }
    if((fw.N==32768u && fw.K==1280u) || (fw.N==8192u && fw.K==4096u) || (fw.N==5120u && fw.K==8192u) ||
       (prefix.find("shared_experts.")!=std::string::npos &&
         ((fw.K==5120u && fw.N==2304u)||(fw.K==2304u && fw.N==5120u))))@autoreleasepool{
        const size_t bytes=size_t(fw.K)*fw.N;
        const uint32_t groups=uint32_t(bytes/512);
        if(fw.K%256 || fw.N%2 || !groups)std::abort();
        const uint32_t dims[2]={fw.K,groups};
        fw.data78=mtl.alloc_private_ro(bytes/8*7);
        auto desc=mtl.alloc_staging(bytes/64);
        auto masks=mtl.alloc_staging(bytes/8);
        auto errors=mtl.alloc_staging(4);
        *(uint32_t*)errors.contents=0;
        auto run=[&](PsoId key,std::initializer_list<id<MTLBuffer>> inputs){
            auto cb=[mtl.queue commandBuffer];auto enc=[cb computeCommandEncoder];
            mtl.set_pso(enc,key);
            uint32_t ix=0;
            for(auto b:inputs)mtl.set_buf(enc,b,0,ix++);
            mtl.set_bytes(enc,dims,sizeof(dims),ix);
            mtl.disp_th(enc,MTLSizeMake(bytes/16,1,1),MTLSizeMake(256,1,1));
            [enc endEncoding];[cb commit];[cb waitUntilCompleted];
            if(cb.status!=MTLCommandBufferStatusCompleted){
                std::fprintf(stderr,"Projection layout failure %s\n",cb.error.localizedDescription.UTF8String);
                std::abort();
            }
        };
        run(PSO_analyze78,{fw.w,fw.data78,desc,masks});
        auto pairs=(uint32_t*)desc.contents;
        uint32_t stream=0;
        for(uint32_t j=0;j<groups;++j){
            pairs[2*j+1]=stream;
            stream+=__builtin_popcount(pairs[2*j]);
        }
        fw.meta78=mtl.alloc_private_ro(8ULL*groups+2ULL*(stream+1));
        run(PSO_compact78,{desc,masks,fw.meta78});
        run(PSO_verify78,{fw.w,fw.data78,fw.meta78,errors});
        if(*(uint32_t*)errors.contents){
            std::fprintf(stderr,"Byte mismatch in exact FP8 layout for %s\n",prefix.c_str());
            std::abort();
        }
        if(fw.N==32768u || fw.K==4096u || fw.K==8192u){
            run(PSO_lengths345,{masks,desc});
            uint32_t cursor=0;
            for(uint32_t j=0;j<groups;j++){
                const uint32_t raw=pairs[2*j+1];
                if(raw>1)std::abort();
                if(raw)cursor=(cursor+1u)&~1u;
                pairs[2*j+1]=cursor|(raw<<31u);
                cursor+=uint32_t(__builtin_popcount(pairs[2*j]))<<raw;
            }
            if(cursor>65u*groups || cursor>=0x80000000u)std::abort();
            const size_t length=(8ULL*groups+cursor+2ULL+7ULL)&~7ULL;
            fw.meta345=mtl.alloc_private_ro(length);
            if(!fw.meta345 || fw.meta345.length<length)std::abort();
            run(PSO_compact345,{desc,masks,fw.meta345});
            run(PSO_verify342,{fw.w,fw.data78,fw.meta345,errors});
            if(*(uint32_t*)errors.contents){
                std::fprintf(stderr,"FP8 exception verification failed for %s\n",prefix.c_str());
                std::abort();
            }
        }
    }
    return fw;
}

static bool is_in(int v, std::initializer_list<int> lst) {
    for (int x : lst) if (x == v) return true;
    return false;
}

static void load_layer_common(MetalCtx& mtl, const SafetensorsRepo& repo,
                              const std::string& p, LayerWeights& L) {
    L.hc_attn_fn    = load_buf(mtl, repo, p + "hc_attn_fn");
    L.hc_attn_base  = load_buf(mtl, repo, p + "hc_attn_base");
    L.hc_attn_scale = load_buf(mtl, repo, p + "hc_attn_scale");
    L.hc_ffn_fn     = load_buf(mtl, repo, p + "hc_ffn_fn");
    L.hc_ffn_base   = load_buf(mtl, repo, p + "hc_ffn_base");
    L.hc_ffn_scale  = load_buf(mtl, repo, p + "hc_ffn_scale");
    L.attn_norm     = load_buf(mtl, repo, p + "attn_norm.weight");
    L.ffn_norm      = load_buf(mtl, repo, p + "ffn_norm.weight");

    L.attn_sink = load_buf(mtl, repo, p + "attn.attn_sink");
    L.wq_a      = load_fp8(mtl, repo, p + "attn.wq_a");
    L.q_norm    = load_buf(mtl, repo, p + "attn.q_norm.weight");
    L.wq_b      = load_fp8(mtl, repo, p + "attn.wq_b");
    L.wkv       = load_fp8(mtl, repo, p + "attn.wkv");
    L.kv_norm   = load_buf(mtl, repo, p + "attn.kv_norm.weight");
    L.wo_a      = load_fp8(mtl, repo, p + "attn.wo_a");
    L.wo_b      = load_fp8(mtl, repo, p + "attn.wo_b");

    L.gate_w    = load_buf(mtl, repo, p + "ffn.gate.weight");
    L.gate_bias = load_buf(mtl, repo, p + "ffn.gate.bias");
    L.gate_bias_vl = load_buf(mtl, repo, p + "ffn.gate.bias_vl");
    L.shared_w1 = load_fp8(mtl, repo, p + "ffn.shared_experts.w1");
    L.shared_w2 = load_fp8(mtl, repo, p + "ffn.shared_experts.w2");
    L.shared_w3 = load_fp8(mtl, repo, p + "ffn.shared_experts.w3");

    const uint32_t E = L.n_routed_experts;
    const size_t w13_e_bytes = size_t(2304) * 2560;
    const size_t s13_e_bytes = size_t(2304) * 160;
    const size_t w2_e_bytes  = size_t(5120) * 1152;
    const size_t s2_e_bytes  = size_t(5120) * 72;

    @autoreleasepool {
    id<MTLBuffer> stg_w1 = mtl.alloc_staging(E * w13_e_bytes);
    id<MTLBuffer> stg_s1 = mtl.alloc_staging(E * s13_e_bytes);
    id<MTLBuffer> stg_w3 = mtl.alloc_staging(E * w13_e_bytes);
    id<MTLBuffer> stg_s3 = mtl.alloc_staging(E * s13_e_bytes);
    id<MTLBuffer> stg_w2 = mtl.alloc_staging(E * w2_e_bytes);
    id<MTLBuffer> stg_s2 = mtl.alloc_staging(E * s2_e_bytes);

    uint8_t* pw1 = (uint8_t*)[stg_w1 contents];
    uint8_t* ps1 = (uint8_t*)[stg_s1 contents];
    uint8_t* pw3 = (uint8_t*)[stg_w3 contents];
    uint8_t* ps3 = (uint8_t*)[stg_s3 contents];
    uint8_t* pw2 = (uint8_t*)[stg_w2 contents];
    uint8_t* ps2 = (uint8_t*)[stg_s2 contents];

    constexpr int NTH = 16;
    std::vector<std::thread> threads;
    for (int t = 0; t < NTH; ++t) {
        threads.emplace_back([&, t]() {
            std::unordered_map<std::string, int> fds;
            auto read_fast = [&](const std::string& tname, uint8_t* dst, size_t expected) {
                const auto& ti = repo.tensors.at(tname);
                int fd;
                auto it = fds.find(ti.file);
                if (it == fds.end()) {
                    std::string fp = repo.model_dir + "/" + ti.file;
                    fd = ::open(fp.c_str(), O_RDONLY);
                    ::fcntl(fd, F_NOCACHE, 1);
                    fds[ti.file] = fd;
                } else {
                    fd = it->second;
                }
                ssize_t r = ::pread(fd, dst, expected, (off_t)ti.data_offset);
                if (r != (ssize_t)expected) {
                    std::fprintf(stderr, "Short pread on %s\n", tname.c_str());
                    std::abort();
                }
            };
            for (uint32_t e = t; e < E; e += NTH) {
                std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
                read_fast(ep + "w1.weight", pw1 + e * w13_e_bytes, w13_e_bytes);
                read_fast(ep + "w1.scale",  ps1 + e * s13_e_bytes, s13_e_bytes);
                read_fast(ep + "w3.weight", pw3 + e * w13_e_bytes, w13_e_bytes);
                read_fast(ep + "w3.scale",  ps3 + e * s13_e_bytes, s13_e_bytes);
                read_fast(ep + "w2.weight", pw2 + e * w2_e_bytes,  w2_e_bytes);
                read_fast(ep + "w2.scale",  ps2 + e * s2_e_bytes,  s2_e_bytes);
            }
            for (auto& kv : fds) ::close(kv.second);
        });
    }
    for (auto& th : threads) th.join();

    // The full checkpoint was scanned first. Check every scale at load
    // time as well. No rounding, truncation or clipping is permitted.
    auto pack_exponents=[&](uint8_t* raw, size_t count, uint8_t base) {
        if(!mtl.pack_scales)return count;
        auto low=vdupq_n_u8(base),mask=vdupq_n_u8(15),errors=vdupq_n_u8(0);
        for(size_t j=0;j<count;j+=32) {
            auto ab=vld2q_u8(raw+j);
            auto a=vsubq_u8(ab.val[0],low), b=vsubq_u8(ab.val[1],low);
            auto pair=vorrq_u8(a,vshlq_n_u8(b,4));
            auto check_a=vaddq_u8(vandq_u8(pair,mask),low);
            auto check_b=vaddq_u8(vshrq_n_u8(pair,4),low);
            errors=vorrq_u8(errors,vorrq_u8(veorq_u8(ab.val[0],check_a),veorq_u8(ab.val[1],check_b)));
            vst1q_u8(raw+j/2,pair);
        }
        if(vmaxvq_u8(errors)!=0u) {
            std::fprintf(stderr,"E8M0 range mismatch at layer %d, launch with DS41_RAW_SCALES=1\n",L.layer_id);
            std::exit(2);
        }
        return count/2;
    };
    const size_t s1_size=pack_exponents(ps1,E*s13_e_bytes,L.topk_experts==3u?111:112);
    const size_t s3_size=pack_exponents(ps3,E*s13_e_bytes,L.topk_experts==3u?111:112);
    const size_t s2_size=pack_exponents(ps2,E*s2_e_bytes,112);
    // A narrow scale code is an exact offset in [119,122]. Tables that
    // need other values retain the original verified 4-bit representation.
    // The two gate matrices may be reordered at upload, with every original bit checked.
    if(E==384u && mtl.pack_scales && L.topk_experts==6u) {
        constexpr uint32_t count69=2304u*160u;
        static_assert(count69==5120u*72u);
        auto compact69=[&](const uint8_t* x,const uint8_t* y,uint32_t* descriptor,id<MTLBuffer> __strong &a,id<MTLBuffer> __strong &b) {
            auto is_small=[&](const uint8_t* p) {
                if(!p)return true;
                uint8x16_t check=vdupq_n_u8(0);
                for(uint32_t j=0;j<count69/2;j+=16) {
                    uint8x16_t data=vld1q_u8(p+j);
                    uint8x16_t lo=vandq_u8(data,vdupq_n_u8(15));
                    uint8x16_t hi=vshrq_n_u8(data,4);
                    check=vorrq_u8(check,vorrq_u8(vsubq_u8(lo,vdupq_n_u8(7)),vsubq_u8(hi,vdupq_n_u8(7))));
                }
                return vmaxvq_u8(check)<4;
            };
            uint32_t required=0;
            for(uint32_t i=0;i<E;i++){
                size_t off=size_t(i)*(count69/2u);
                bool ok=is_small(x+off) && (!y || is_small(y+off));
                descriptor[i]=required | (ok?0x80000000u:0u);
                required+=ok?count69/4u:count69/2u;
            }
            if(required>E*(count69/2u))std::abort();
            auto make=[&](const uint8_t* src) {
                auto tmp=mtl.alloc_staging(required);
                auto dest=(uint8_t*)tmp.contents;
                for(uint32_t i=0;i<E;i++) {
                    auto p=src+size_t(i)*(count69/2u);
                    auto codes=dest+(descriptor[i]&0x7fffffffu);
                    if(!(descriptor[i]>>31)){
                        memcpy(codes,p,count69/2u);
                        if(memcmp(codes,p,count69/2u))std::abort();
                        continue;
                    }
                    uint8x16_t errors=vdupq_n_u8(0);
                    for(uint32_t j=0;j<count69/2;j+=32) {
                        auto pair=vld2q_u8(p+j);
                        auto byte=[](uint8x16_t v) {
                            v=vsubq_u8(v,vdupq_n_u8(0x77));
                            return vorrq_u8(vandq_u8(v,vdupq_n_u8(3)),vshrq_n_u8(v,2));
                        };
                        uint8x16_t code=vorrq_u8(byte(pair.val[0]),vshlq_n_u8(byte(pair.val[1]),4));
                        vst1q_u8(codes+j/2,code);
                        auto undo=[](uint8x16_t v){
                            auto lo=vandq_u8(v,vdupq_n_u8(3));
                            auto hi=vshlq_n_u8(vandq_u8(v,vdupq_n_u8(12)),2);
                            return vaddq_u8(vorrq_u8(lo,hi),vdupq_n_u8(0x77));
                        };
                        auto saved=vld1q_u8(codes+j/2);
                        auto a0=undo(saved),a1=undo(vshrq_n_u8(saved,4));
                        errors=vorrq_u8(errors,vorrq_u8(veorq_u8(a0,pair.val[0]),veorq_u8(a1,pair.val[1])));
                    }
                    if(vmaxvq_u8(errors))std::abort();
                }
                auto result=mtl.alloc_private_ro(required);
                auto batch=[mtl.queue commandBuffer];auto copy=[batch blitCommandEncoder];
                [copy copyFromBuffer:tmp sourceOffset:0 toBuffer:result destinationOffset:0 size:required];
                [copy endEncoding];[batch commit];[batch waitUntilCompleted];
                if(batch.status!=MTLCommandBufferStatusCompleted)std::abort();
                return result;
            };
            a=make(x);if(y)b=make(y);
        };
        compact69(ps1,ps3,L.idx13,L.view1,L.view3);
        compact69(ps2,nullptr,L.idx2,L.view2,L.view2);
    }

    L.exp_w1 = mtl.alloc_private_ro(E * w13_e_bytes);
    L.exp_s1 = mtl.alloc_private_ro(s1_size);
    L.exp_w3 = mtl.alloc_private_ro(E * w13_e_bytes);
    L.exp_s3 = mtl.alloc_private_ro(s3_size);
    L.exp_w2 = mtl.alloc_private_ro(E * w2_e_bytes);
    L.exp_s2 = mtl.alloc_private_ro(s2_size);
    L.gates_paired=L.view1 && L.view3 && E==384u && L.topk_experts==6u;
    if(L.gates_paired){
        const size_t n=E*w13_e_bytes;
        if(n!=2264924160ull || L.exp_w1.length!=n || L.exp_w3.length!=n ||
           stg_w1.length!=n || stg_w3.length!=n)std::abort();
        auto errors=mtl.alloc_staging(4);
        if(!errors || !errors.contents)std::abort();
        *(uint32_t*)errors.contents=0;
        unsigned params[4]={64,64,2,0};
        // Separate, completed submissions make the private untracked
        // destination visible before its byte-for-byte check.
        for(unsigned pass=0;pass<2;pass++)@autoreleasepool{
            auto cmd=[mtl.queue commandBuffer];
            auto en=[cmd computeCommandEncoder];
            if(!cmd || !en)std::abort();
            mtl.set_pso(en,pass?PSO_verify_gates272:PSO_pair_gates272);
            if(!pass)mtl.set_bytes(en,params,sizeof(params),4);
            for(unsigned j=0;j<2;j++){
                mtl.set_buf(en,stg_w1,j*(n/2),0);
                mtl.set_buf(en,stg_w3,j*(n/2),1);
                mtl.set_buf(en,j?L.exp_w3:L.exp_w1,0,2);
                mtl.set_buf(en,errors,0,3);
                mtl.disp_th(en,MTLSizeMake(n/(pass?16u:8u),1,1),MTLSizeMake(256,1,1));
            }
            [en endEncoding];[cmd commit];[cmd waitUntilCompleted];
            if(cmd.status!=MTLCommandBufferStatusCompleted || *(uint32_t*)errors.contents){
                std::fprintf(stderr,"Paired expert upload verification failed at layer %d\n",L.layer_id);
                std::abort();
            }
        }
    }

    id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    if(!L.gates_paired)[bl copyFromBuffer:stg_w1 sourceOffset:0 toBuffer:L.exp_w1 destinationOffset:0 size:E * w13_e_bytes];
    [bl copyFromBuffer:stg_s1 sourceOffset:0 toBuffer:L.exp_s1 destinationOffset:0 size:s1_size];
    if(!L.gates_paired)[bl copyFromBuffer:stg_w3 sourceOffset:0 toBuffer:L.exp_w3 destinationOffset:0 size:E * w13_e_bytes];
    [bl copyFromBuffer:stg_s3 sourceOffset:0 toBuffer:L.exp_s3 destinationOffset:0 size:s3_size];
    [bl copyFromBuffer:stg_w2 sourceOffset:0 toBuffer:L.exp_w2 destinationOffset:0 size:E * w2_e_bytes];
    [bl copyFromBuffer:stg_s2 sourceOffset:0 toBuffer:L.exp_s2 destinationOffset:0 size:s2_size];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    }
}

bool DS41Engine::init(const EngineConfig& config) {
    cfg = config;
    auto t0 = std::chrono::steady_clock::now();
    if (!mtl.init(cfg.shader_path.c_str())) return false;
    if (!repo.load_index(cfg.model_dir)) {
        std::fprintf(stderr, "Failed to load safetensors index from %s\n", cfg.model_dir.c_str());
        return false;
    }
    if (!engram.init(cfg.engram_bin, repo)) {
        std::fprintf(stderr, "Failed to init Engram hasher\n");
        return false;
    }
    engram.preallocate_scratch(cfg.max_chunk);

    mtl.prewarm_all_psos();

    freqs_swa  = build_rope_table(mtl, 64, cfg.max_seq_len, 0,     10000.0,  16.0, 32.0, 1.0);
    freqs_comp = build_rope_table(mtl, 64, cfg.max_seq_len, 65536, 160000.0, 16.0, 32.0, 1.0);

    embed_w = load_buf(mtl, repo, "embed.weight");
    norm_w  = load_buf(mtl, repo, "norm.weight");
    if (cfg.load_lm_head) head_w = load_buf(mtl, repo, "head.weight");

    layers.resize(cfg.num_layers);
    kv_caches.resize(cfg.num_layers);
    for (int i = 0; i < cfg.num_layers; ++i) {
        auto& L = layers[i];
        L.layer_id = i;
        L.compress_ratio = (i < 2) ? 0 : (i < 20 ? 2 : 1);
        L.is_kv_source = is_in(i, {2, 8, 14, 20});
        L.is_index_source = is_in(i, {2, 8, 14, 20, 24, 28, 32, 36});
        L.engram_slot = (i == 1) ? 0 : ((i == 14) ? 1 : -1);
        L.n_routed_experts = 384;
        L.topk_experts = 6;

        std::string p = "layers." + std::to_string(i) + ".";
        load_layer_common(mtl, repo, p, L);
        if (L.is_kv_source) {
            L.comp_wkv  = load_buf(mtl, repo, p + "attn.compressor.wkv.weight");
            L.comp_norm = load_buf(mtl, repo, p + "attn.compressor.norm.weight");
            if (L.compress_ratio > 1) L.comp_wgate = load_buf(mtl, repo, p + "attn.compressor.wgate.weight");
            L.idx_wk     = load_buf(mtl, repo, p + "attn.indexer.wk.weight");
            L.idx_k_norm = load_buf(mtl, repo, p + "attn.indexer.k_norm.weight");
        }
        if (L.is_index_source) {
            L.idx_wq_b         = load_fp8(mtl, repo, p + "attn.indexer.wq_b");
            L.idx_weights_proj = load_buf(mtl, repo, p + "attn.indexer.weights_proj.weight");
        }
        if (L.engram_slot >= 0) {
            L.eng_wkv      = load_fp8(mtl, repo, p + "engram.wkv");
            L.eng_q_weight = load_buf(mtl, repo, p + "engram.q_weight");
            L.eng_k_weight = load_buf(mtl, repo, p + "engram.k_weight");
        }

        auto& C = kv_caches[i];
        C.win_kv = mtl.alloc_shared(256ULL * 512ULL * 2ULL);
        if (L.is_kv_source) {
            uint32_t max_comp = cfg.max_seq_len / L.compress_ratio;
            C.comp_kv = mtl.alloc_private_rw(size_t(max_comp) * 512ULL * 2ULL);
            C.idx_k   = mtl.alloc_private_rw(size_t(max_comp) * 128ULL * 2ULL);
            if (L.compress_ratio > 1) {
                C.comp_kv_st = mtl.alloc_shared(512ULL * 4ULL);
                C.comp_sc_st = mtl.alloc_shared(512ULL * 4ULL);
            }
        }
        if ((i + 1) % 8 == 0 || i + 1 == cfg.num_layers) {
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("Loaded %d/%d layers (%.1fs)\n", i + 1, cfg.num_layers, s);
            std::fflush(stdout);
        }
    }

    // Load 3 DSpark MTP layers if requested & full 40 layers loaded
    if (cfg.load_mtp && (cfg.num_layers == 40 || cfg.num_layers == 0) && repo.tensors.count("mtp.0.main_proj.weight")) {
        mtp_main_proj    = load_fp8(mtl, repo, "mtp.0.main_proj");
        mtp_main_norm    = load_buf(mtl, repo, "mtp.0.main_norm.weight");
        mtp_out_norm     = load_buf(mtl, repo, "mtp.2.norm.weight");
        mtp_markov_embed = load_buf(mtl, repo, "mtp.2.markov_head.embed.weight");
        mtp_markov_head  = load_buf(mtl, repo, "mtp.2.markov_head.head.weight");
        mtp_conf_proj    = load_buf(mtl, repo, "mtp.2.confidence_head.proj.weight");
        mtp_layers.resize(3);
        mtp_kv_caches.resize(3);
        for (int s = 0; s < 3; ++s) {
            auto& ML = mtp_layers[s];
            ML.layer_id = 40 + s;
            ML.compress_ratio = 0;
            ML.n_routed_experts = 128;
            ML.topk_experts = 3;
            load_layer_common(mtl, repo, "mtp." + std::to_string(s) + ".", ML);
            mtp_kv_caches[s].win_kv = mtl.alloc_shared(256ULL * 512ULL * 2ULL);
        }
        has_mtp = true;
        b_markov_table=mtl.alloc_private_rw(size_t(2048)*129280*4);
        b_markov_tags=mtl.alloc_shared(size_t(2048)*1010*4);
        std::memset([b_markov_tags contents],0,size_t(2048)*1010*4);
        // Build zero-quantization packed auxiliary draft head & Markov head on GPU (~3ms!)
        if (head_w && mtp_markov_head && !cfg.shortlist_ids.empty()) {
            std::vector<int32_t> sids = cfg.shortlist_ids;
            in_shortlist.assign(129280, 0);
            for (int32_t id : sids) if (id >= 0 && id < 129280) in_shortlist[size_t(id)] = 1;
            // Keep the ordinary ASCII eligibility rule. Only the auxiliary
            // projection uses this fixed vocabulary of individual token IDs.
            // SHA-256, little-endian 32-bit entries: 6edb4417223560ac60897a1e740238d0fdeb3fbb0a3391aff002e11ff6cc2c70
            if(sids.size()==76140u){
                static constexpr int32_t auxiliary_ids[]={
                1,129245,128392,128576,2513,327,5514,5970,9615,1297,13057,11720,2934,11471,496,68612,4692,5785,15971,45189,
                26139,13294,40945,22337,17259,25607,4441,16846,25968,16386,6320,127194,28732,44737,113960,123437,1997,30850,10241,41806,
                56414,78674,5035,36323,25784,14066,14635,110704,52595,59957,43574,121790,38473,64583,117864,13642,64280,10467,37075,36518,
                26099,42667,18241,71890,83302,81083,82113,96135,121933,73162,101069,110695,95895,63290,70895,77981,70716,24201,49584,88138,
                62975,19183,31414,37208,91520,10473,48014,86579,27577,63746,81500,60213,61147,67654,125310,55042,63688,109989,111267,42490,
                52449,64863,25301,61924,74244,41298,14978,121107,113489,74987,19378,69773,24370,65161,57915,82073,41182,69664,95405,40297,
                41696,33865,68095,119280,101442,90152,44729,38906,2,129194,128681,128577,1918,2042,8455,8791,18620,14069,4023,2923,
                37684,5903,25310,17218,1280,23239,19456,71040,11349,68061,7845,55864,64852,33435,25280,21781,24623,10825,115222,19306,
                82958,9621,52348,4734,30732,6037,2930,5993,47681,86269,36060,91970,24905,78914,46383,19198,26886,92778,21096,44026,
                47827,88351,43808,40632,38777,38024,28491,49475,101916,39276,75866,112281,78077,102720,80195,21501,23660,106413,79940,20620,
                62855,87653,32365,36974,22417,122096,99642,6275,35920,40733,45077,52172,116391,18194,99214,14711,4729,43812,100063,16541,
                118451,126351,46012,50787,31250,68022,70456,49765,95569,34161,31094,102461,78365,37347,48092,83807,119605,4261,35797,71475,
                46825,33746,39826,84231,90648,80968,65054,53227,77585,34129,122010,100606,42751,122396,104134,66768,0,129058,128342,128578,
                1810,5300,10649,4563,5784,13236,8728,21589,33034,6432,28337,8796,2743,15613,36448,20018,19094,6100,28558,25963,
                11570,15174,35761,41148,15769,110974,34708,103669,20961,14398,24487,78575,78355,19526,111019,29114,89939,90954,29693,95406,
                63709,36968,11672,33242,57657,33311,48679,51726,8285,20051,95651,7969,82112,75017,47901,95726,34079,78642,125926,24663,
                118973,126522,26305,15935,6255,35135,41928,61234,79879,93559,39999,78831,20031,14183,74603,32467,22320,90831,101022,101545,
                49126,32922,28698,13501,68835,53175,14579,80452,41193,22317,115469,112253,40330,94048,80155,33402,112106,12730,121304,116923,
                45593,82725,92231,23896,78027,49170,84954,76257,44088,44688,9192,25620,15933,49290,69974,110715,82407,72438,55894,114421,
                30998,20140,39796,34629,128822,129054,128349,128582,1602,4761,2118,37419,10532,10077,11284,6822,36952,19844,13467,46467,
                84390,12227,2379,7851,2015,10170,20421,17824,2247,13226,67297,51422,25490,4775,31554,23000,39072,93857,14583,34425,
                39627,9579,50459,36789,78870,8033,31436,70530,78412,116135,1852,58338,25937,59471,94477,94710,60666,14251,17932,38660,
                122801,43263,45580,95432,70219,24438,30743,93807,14641,61561,25234,121513,24354,45870,68802,60051,31541,59245,57807,32480,
                47981,20393,43088,61605,58713,47235,36449,74713,121763,88497,103772,45513,110651,82440,69824,75049,39509,29100,11138,100995,
                25675,65938,84240,11962,27922,81151,72059,100095,117521,7507,11449,87224,46883,59197,56653,95820,28089,48866,118562,37861,
                46644,93886,44657,42888,27777,118143,97245,100549,52956,102046,47745,51653,128815,129238,128620,128583,1093,6337,6292,18826,
                10200,6528,1283,19930,3097,32651,15699,17732,15379,13638,11370,4130,87309,13039,21514,5540,33138,11024,14467,33271,
                10337,21562,90468,81975,4554,14434,81031,47682,8565,34749,110411,14278,7773,4422,17760,5315,95803,23734,56867,71356,
                60461,40838,43185,12058,105907,62161,18016,13170,8344,80478,32253,33585,50707,47053,19320,4185,23285,36742,35374,27146,
                58988,45601,75281,32157,27532,86234,92530,17099,117275,31583,27964,81628,91343,4814,18662,92381,33739,79250,54077,81199,
                91432,31906,70365,51341,21970,42244,21856,80766,16784,89311,108157,75808,26478,127810,58417,56890,51543,74283,115559,59345,
                73702,60691,53410,119524,27337,73226,96643,30208,79689,64644,32907,98455,12302,11282,54522,42998,95064,96759,78606,77164,
                128818,128906,128536,128584,6243,1048,1133,4989,25532,8003,1675,11150,11768,1590,43792,6990,1044,28770,19436,53046,
                26999,6390,87986,15098,4934,10876,42351,33171,82940,70926,71558,17722,27967,3458,36750,2998,24297,25378,12111,13152,
                11676,33477,22869,75810,33230,23870,52179,59880,8938,59481,34164,38659,111655,45420,125378,51248,102465,107446,55763,85648,
                61264,58168,54935,125906,104571,62940,10763,15397,45015,12463,112745,32071,61005,31720,59579,19333,37275,4034,31954,109678,
                17690,17886,22762,23996,99728,56355,59968,112938,6953,16682,46613,63833,72768,110741,105793,107090,95985,119325,119442,77929,
                43262,18423,37980,30825,22577,71478,69418,119919,53750,24261,79611,44686,120974,33030,64827,109063,33373,77910,85638,88535,
                118577,64716,80391,70272,44856,53618,108238,79017,129277,129122,128214,128586,2111,5803,49861,19541,4096,1166,18548,8480,
                39386,24090,39138,3408,12794,46505,30551,69799,42487,21214,84358,15434,829,22041,20900,20142,86617,19817,14544,90445,
                1859,79218,46675,120647,11551,6962,24372,16841,37027,114058,15635,63697,44342,84833,22926,32351,8867,75952,59005,37477,
                73310,63617,41139,7136,54221,36363,6560,29660,104740,30201,37188,91568,103921,123452,105110,20040,61952,116786,36724,10431,
                93256,103020,108795,31924,54632,119780,74044,99485,53773,64816,72726,111412,31291,101739,90922,103558,70664,118687,35750,67402,
                92422,18133,60499,23521,105825,45914,22319,55205,71425,67090,26000,66457,69379,53258,74405,25022,7107,51892,20138,109807,
                29396,31589,125140,113532,50789,46919,24137,126915,87947,91486,80362,112706,37851,65942,19656,127901,128817,128966,128608,128588,
                292,4632,9428,5182,7973,7093,9365,3941,25019,16788,22932,11305,10186,1185,24024,22797,1035,46733,44165,17324,
                3429,19195,82213,21600,15122,33711,3089,119461,8839,32970,76079,11169,9468,22787,28809,78013,8111,63750,62349,84864,
                22281,99749,27939,29066,71414,55774,97372,127062,80589,20460,9620,1658,24834,111475,30333,24399,3424,54529,113359,46238,
                19270,112609,107244,79315,89466,11850,16663,55523,33259,54134,82215,54054,101528,99617,28840,56942,25432,49678,58176,52742,
                68299,56660,79360,80595,92250,69727,42231,102162,121671,12950,21186,16030,108153,39748,18313,103143,49982,37200,11622,59694,
                62897,98229,12366,121693,37431,61660,17471,78552,82180,75348,22064,60847,39672,31310,86169,74812,70869,92317,41384,110270,
                108165,48669,54274,27325,128821,129188,128710,128589,69,77,1164,4001,8984,8239,7536,7569,17665,17005,33612,11135,
                24860,3960,4295,3830,54900,17034,6055,29381,26655,29485,37154,57319,111085,23639,19388,86672,8113,38779,23812,40688,
                29225,30481,64067,24612,13891,4283,24149,33027,81447,104763,42694,22171,8956,99791,6332,4751,100299,9948,96248,36349,
                88122,9536,36339,61630,27486,103641,52906,55022,34000,38760,20863,16715,14064,91767,90561,76245,89564,43919,60517,105178,
                19112,40396,41057,13646,32038,51656,75239,20642,40761,126487,47653,115061,101188,29031,77765,14824,46699,71078,69247,72635,
                85559,89191,30611,116667,32783,66393,111317,74330,37880,82933,77693,48648,95634,56441,60349,47389,125336,38905,68935,39314,
                6159,92167,47805,94548,114893,29956,28522,112241,55949,5850,30294,117746,128829,129192,128163,128590,1557,2339,12927,6823,
                4546,4861,4895,12515,8493,3570,3386,8546,13586,54492,12761,17336,30700,81409,13489,29679,4126,26444,14768,22894,
                42965,23359,9999,50836,21944,1804,10845,1005,74371,6087,47734,22555,13590,73864,43537,27269,52131,87793,94920,53158,
                62027,105272,6618,13831,10088,35335,11540,40232,18280,105966,16725,12282,56265,30930,121240,14938,75871,32701,14254,53367,
                83509,76449,8703,31825,106723,31330,116625,61401,107948,99399,14797,110224,114949,52064,87661,54589,51614,56195,20535,16586,
                65251,37394,92010,74198,18842,113285,73569,15250,96363,41290,68157,96457,83440,29013,127732,35046,16445,71538,15266,119420,
                38123,30109,54315,78634,106163,36896,57586,9279,96724,90555,51418,71863,88203,28679,91822,70458,86610,53493,23025,77828,
                128820,128437,128534,128592,1258,1153,5925,7004,10531,9628,18920,7073,1197,2521,13942,17780,62818,19749,8051,18023,
                19043,27639,94878,25352,12896,40280,29005,18339,17084,43786,3450,74510,31148,8760,70839,21307,65174,48218,79523,22825,
                76061,36290,2375,27183,101506,16676,21647,92879,4020,50024,14996,16171,28603,109654,51111,41718,88226,76981,26369,15668,
                38243,65458,122738,102381,61220,90475,42262,80757,29941,88647,24481,74138,31410,11051,54762,22770,33892,19818,88554,45948,
                75006,65648,74776,96722,52121,33396,95002,98264,28672,84434,115218,84674,12766,69595,27519,62091,79960,109889,39815,36879,
                111233,106272,71643,47884,93795,66046,53999,18334,30198,36260,35054,19235,108134,85439,64212,67054,19674,7443,35735,59014,
                38810,58935,50396,25489,28870,94494,97500,59260,128819,128973,128327,128593,1202,462,7097,2800,4610,5895,12947,18654,
                36738,13724,20855,1259,1976,13973,1370,7805,18715,9237,18235,14406,10306,27760,25978,36042,45007,46037,81666,78392,
                4236,7056,2244,12894,84335,73267,89682,25434,21658,15481,11759,85883,18101,27829,84331,83133,68416,49856,80149,15903,
                94723,36680,31891,10130,109006,23027,27287,50954,67812,81939,70174,55773,29442,82473,21594,7458,51600,34279,33581,52741,
                106511,71249,12041,110340,10211,99062,60845,65717,10775,48585,26345,65733,8138,84476,99927,67494,29911,30209,69634,43549,
                44704,24654,19207,77070,212,86054,62386,24934,73166,87693,79624,109686,21319,91721,37190,122650,11509,83671,32173,21774,
                30541,84849,50797,86373,120784,126495,86898,101949,19390,19833,69089,85239,67686,61891,16223,37690,128825,129036,128290,128594,
                38,612,3475,5562,26639,12236,16405,19534,45678,25711,12390,21534,24957,15565,17843,10156,32663,35907,3753,28684,
                39454,123172,29999,21031,29955,10519,13941,26088,13933,69589,31083,111582,29399,23423,24917,32016,67681,27707,38849,30671,
                49436,7946,70583,85412,61810,66688,16099,10743,17844,13373,50156,50511,57392,27847,71165,24384,60918,42718,58364,52510,
                68424,42603,122624,64858,89019,49595,114358,86779,49690,70366,30145,66175,109816,99131,33297,30695,37518,72007,27137,99790,
                30546,46713,92657,113542,34132,67449,58401,55905,25811,102852,73249,67189,89830,77997,95689,100639,21700,61225,82771,117033,
                37842,104689,88204,103237,48343,66497,107770,32772,98578,99242,77046,42364,121024,24912,92985,51467,111750,47699,95665,35688,
                82193,49805,106397,65999,129278,129134,128253,128596,5356,5191,1900,5159,14031,23950,15792,7011,15450,27372,18319,24570,
                15599,27899,7984,65498,17777,43661,33126,6764,5338,15179,20624,20192,32105,7562,10753,10726,50294,38094,24591,46290,
                38086,96980,115746,7114,102038,21351,15172,99587,21009,41411,42064,38770,15984,33825,20835,47864,69382,13021,2341,63641,
                74898,30736,53792,27860,87319,85537,67121,33383,60224,95922,13180,42774,100172,115754,39628,46725,9133,72717,59591,65948,
                82165,116608,104400,8251,58763,92630,103054,39909,10371,19209,50671,3900,27223,49507,60719,15549,23629,34325,59305,88989,
                76682,6771,116334,101014,37309,77590,79634,115115,70921,19694,79221,49550,41674,84413,82494,100151,87335,41788,94335,65467,
                47663,97802,83477,73637,98173,122750,94912,106484,27333,28255,15043,23500,129276,129101,128434,128597,1505,3549,4104,7165,
                488,971,7629,34527,15330,13507,26373,17077,21303,35152,20227,5194,1238,11052,25325,32797,4269,38598,29011,49980,
                43943,19544,33256,7082,36898,28125,10322,30188,3680,9008,104943,37762,6411,56714,33149,81399,98659,87293,30506,34443,
                28411,46700,9432,48867,60354,28893,125790,25772,22308,9873,91244,8849,107336,46410,14187,28723,37976,25106,87784,25416,
                83038,16076,119140,44448,54896,21035,58117,47121,76014,67259,57792,65306,36233,120126,112189,66694,80107,35637,67982,18549,
                70347,53449,99867,38201,80410,24437,47092,117428,82854,29327,97001,110118,53770,51309,56364,41651,95750,27388,18673,58185,
                71786,82620,33940,102345,13884,66511,57460,70919,66166,39847,90750,59486,39846,109188,115429,40340,60941,118823,82075,49056,
                128846,128937,128196,128599,62,4603,1248,9702,3130,3683,100065,12033,4470,12865,19856,2030,12525,6680,8401,13851,
                26836,15659,17253,10370,44888,9921,17386,100742,19894,69016,29957,6140,10381,108584,41842,30727,51658,21141,22416,59431,
                20265,73973,45380,13533,59413,61511,11406,8794,79316,33918,73098,60146,40528,32121,17095,15096,25138,7255,58749,6552,
                67578,123899,53130,58900,67549,26178,71095,72855,72892,20959,30830,93749,126865,100815,68361,15784,37751,35743,47729,14415,
                122094,2476,90466,63300,35724,36653,59989,88095,108224,69614,70402,32346,35109,71410,3397,54161,6612,97863,122166,20631,
                26457,13346,105584,44111,51424,114052,13743,100552,63539,56372,114203,99907,87333,48016,10522,92834,63236,116505,52393,31486,
                78952,26325,20985,32654,49533,30167,94542,81397,129266,129236,128097,128600,1749,87,5403,16429,4738,1610,7236,4488,
                5097,4550,44564,22920,1876,3502,16222,3198,50027,31002,5362,1601,2385,17348,26843,17159,46649,5561,31206,33824,
                94915,64419,54721,127818,14436,28303,54880,25002,48758,55172,37338,20370,11581,37826,25088,54683,117601,43227,96044,17731,
                51313,66226,3493,2983,71351,5342,72005,28266,36615,47750,22772,16253,32127,106625,98301,67288,102741,52853,33497,31457,
                80655,29974,102818,14422,49210,8797,34206,23377,32183,32806,22363,8155,94046,75509,46554,40611,23250,121701,9138,77355,
                21530,64186,117280,33251,51890,83290,58767,27397,61303,100253,127271,60101,106525,67873,86568,99297,55325,74144,18021,40324,
                114957,94812,29832,72894,40583,87826,24850,81735,47231,50730,71634,112613,48504,84990,101624,111294,128816,129227,128682,128601,
                868,367,4337,7767,10027,1844,4653,12356,1572,37546,16988,40799,6418,37432,30698,24522,12846,117341,23735,78403,
                28138,26934,39283,32748,47595,115460,2260,16726,21936,127969,50691,27529,80298,10592,76975,87346,10004,50835,46562,42004,
                12707,33623,32522,89368,66667,121846,121462,26520,112386,77061,60605,90960,63979,44359,76351,55854,17640,81219,12162,69127,
                6417,23921,127854,72681,37836,9005,52266,61750,27698,39022,41485,61702,118483,82482,12140,19093,103409,25795,10139,66913,
                121498,35503,105390,24109,41824,35502,36471,110051,49842,89505,10007,91260,125039,19604,125761,31305,89590,94145,72013,127716,
                120742,66783,116525,46950,127321,64476,33571,16720,99065,34211,69570,81179,99170,24026,112232,97157,65555,88382,78958,107623,
                117583,61523,19239,18706,129273,128848,128656,128602,9952,8499,5185,7627,3014,2303,8341,10122,4676,17782,33981,27299,
                10475,2802,14257,5425,14689,2964,30194,14376,27343,41446,6814,27858,8148,8294,113708,5602,13301,6636,82362,30827,
                92331,96234,82174,99292,15432,28850,1308,53074,16058,8015,44071,63898,100428,28836,64001,28771,48919,35471,7630,50872,
                13658,125951,23936,109312,66247,107848,30585,105757,42061,64027,52858,39487,16971,10497,81679,126303,75638,110770,124444,28935,
                30785,97726,31933,69226,41241,66654,21954,28552,55499,20937,73628,87683,17684,9460,79180,21945,16169,98378,29323,49576,
                57104,64153,104885,49304,28442,5298,94291,32680,104645,69086,30845,17766,71980,55329,56142,22697,58925,114793,46469,69610,
                17028,56835,122706,29743,36200,101461,92616,111702,21245,38983,122527,111650,128264,129112,128794,128605,1349,5085,3155,3096,
                5203,12779,11347,4680,46905,10108,8594,2673,39059,9001,9028,35984,10761,34609,46716,2536,48399,15679,24751,12026,
                28106,3444,44011,46252,8222,15906,22328,87928,16008,12076,49512,35312,79038,21493,18074,35762,6423,38694,65291,13216,
                54238,67954,25137,69275,2003,53731,91693,16802,30875,39979,2969,7454,28170,122091,11752,14876,66555,37918,7808,99900,
                21047,71907,28622,123968,16952,108477,38971,61929,39837,59099,68818,69220,86937,120984,96118,27902,19837,76053,53949,63484,
                102481,120481,30265,98054,121342,26732,103381,46166,98756,45721,30596,67378,23829,100182,39903,72815,13793,119398,39186,53481,
                30725,75709,110629,43192,24669,92667,43370,55677,104063,48687,123393,60118,77662,91068,43280,53313,208,93678,67157,122519,
                128401,128972,128631,128617,342,4480,5071,7169,5375,551,13308,12561,6968,12789,8218,2011,8717,14650,11244,27043,
                5026,20512,24358,69921,12542,45396,23708,55862,23476,28766,29606,1314,15277,8196,13858,60572,20579,50729,69652,116930,
                91114,50363,58394,60592,23908,72466,28420,9012,30640,87785,42144,52891,73036,41643,27768,41866,63683,53656,80536,21575,
                80883,44749,12800,82671,46168,108070,33441,35241,15569,79841,51215,120937,33589,20517,59280,40385,15649,103117,97413,52105,
                16072,14558,23504,81234,7820,72135,99049,115397,94082,78678,71732,111945,25888,99293,73042,37042,15327,87751,113097,117370,
                46054,45739,29367,71562,89649,54821,126041,71792,40410,20614,52278,102306,70117,45817,68674,75428,42840,83047,69444,72807,
                39398,60765,90829,17977,69439,98214,58008,63846,128657,128904,128512,128621,3051,5675,4343,5480,1878,10704,4796,4033,
                11818,4701,5223,6090,56630,98576,45987,11385,22651,29015,34517,7397,22760,12612,23565,5228,32494,36887,9440,6582,
                101936,1929,27218,7785,19403,46736,81507,43995,108431,20678,25212,93041,73530,60648,30008,65918,113479,102790,12181,79396,
                32380,8116,36488,55081,29260,116999,49551,20954,73295,33185,35718,102488,23201,62832,41569,12335,56166,79786,30590,41954,
                64175,17653,99190,21410,108856,14505,27955,18287,81631,106748,90632,18071,79095,107899,31912,41984,127390,90487,55795,37125,
                88360,29988,19188,30553,27692,52900,97195,61979,26825,45953,66477,20011,5941,36705,86895,100893,81347,86342,115394,77056,
                52166,64353,49529,11109,28965,55578,72399,31058,41348,83004,75314,42912,66208,97779,37416,78766,128267,128870,128106,128623,
                1116,2740,6485,2112,31973,12642,18598,19058,4913,10881,28086,34172,13898,54340,16449,3829,23207,90816,12697,88399,
                36905,26320,27510,14225,14971,51793,26872,19477,16242,21150,28041,78772,12299,83831,35894,3793,26680,115103,35731,15291,
                19265,17087,5520,29798,20177,86684,56637,68707,8193,69582,55744,45596,114191,33602,62891,24636,88797,65091,112851,98582,
                122268,66789,110495,57999,39213,41155,41526,83493,88486,17169,66055,79276,99638,115357,21902,29136,92195,102750,18484,100325,
                75893,30454,9420,101301,125040,20262,9239,33395,116877,19054,39652,22844,15816,78548,33463,119083,63816,17129,16870,32533,
                105055,46473,110710,97643,57127,16867,44174,78401,125144,92442,35684,79264,4638,97271,31332,43716,126397,75385,54160,93968,
                54002,93708,65486,80603,129274,129212,128396,128624,70,74,2839,1946,8977,705,12893,878,28437,21470,5885,9145,
                14143,15589,32002,6065,87437,7002,1693,21010,17139,3255,45706,15399,66107,86176,112319,97251,18022,10129,15678,40417,
                86207,3010,22487,16877,50530,41572,17605,10388,42301,48140,8970,33289,54309,60240,38778,62009,13571,34310,48551,76821,
                22600,34147,7567,62929,56606,5824,6344,30285,34880,70017,30020,37959,10384,85443,15439,32976,34215,8927,91992,55943,
                106347,95393,60514,71277,122133,105880,107648,24632,35934,100403,108828,17128,104142,26981,113323,26569,36296,66143,27175,93102,
                77821,101818,95745,45253,18794,109625,38606,13903,91210,60793,70275,40244,111029,23622,28396,31751,70118,69179,88935,87566,
                71986,53917,98814,122930,91141,42141,77314,113922,43490,79957,41168,54172,128619,129045,128518,128626,37,42936,852,1930,
                5664,1189,1054,1831,2950,11761,20760,1188,7508,21577,14332,2554,50474,29266,21398,52216,5024,56367,41069,24397,
                9278,33645,5042,52503,13211,109257,76551,1444,30499,60414,39550,83750,64850,86335,78587,78824,80665,20993,26587,2001,
                13455,79490,3383,30997,39690,4395,21414,50130,12710,120955,87861,5007,60459,101376,53184,19230,21475,13266,107434,77876,
                29207,97891,65958,34158,25145,56098,104659,29298,6356,83237,69626,87575,47026,24690,11965,119629,32992,68630,107928,17918,
                37928,70861,21555,50900,118703,92038,26206,114256,41325,24061,17618,110275,48988,42203,69284,13972,123335,8724,46812,43154,
                118918,36704,37257,44676,33610,15655,30184,35316,49910,108120,99550,121678,67826,60124,91440,123502,94286,106800,67511,56952,
                128661,128960,128216,128629,1910,2296,3104,10463,423,18333,7080,16064,12713,17437,1422,1021,5819,1111,30397,1181,
                25402,13959,26219,7761,3689,49293,12166,116815,34340,118440,99137,21899,60567,47995,47642,51633,86238,58523,51501,48492,
                21689,89504,20651,26411,88816,35292,30663,62790,18181,69764,64100,106041,23382,17713,19999,66594,4049,79951,6843,3380,
                122763,18354,35665,89073,50454,46524,44222,103370,6051,106353,37772,5804,17955,92988,10693,63799,33065,103163,108371,51045,
                88042,13756,54954,20497,11225,89567,126712,116944,79343,81420,114512,39512,213,115045,74470,26148,36404,21980,96822,40239,
                33656,66360,106873,69630,40658,98891,58277,72687,90274,22759,108213,115786,62360,106209,54605,99855,67969,60996,74820,62980,
                20986,71612,125298,21706,94573,22446,122607,39380,129275,128907,128375,128633,458,2142,3083,15281,8325,16132,5991,9395,
                19267,26976,6033,725,3823,15184,24393,18573,4535,38140,14478,47200,36284,24496,18867,23054,95998,5728,44248,10998,
                17785,62596,96526,11689,14498,96651,29989,75632,19607,27754,42522,93078,77451,43375,30787,39918,12365,51615,20953,11306,
                23768,9653,99601,21507,21457,70380,49142,43687,8149,56159,32868,21953,53414,106933,110571,71963,53118,90054,16055,34641,
                49303,104594,9499,75939,77724,51705,69283,77800,124233,118465,54237,58688,93438,114984,95147,103964,77208,9801,24019,90063,
                83139,93812,73037,33064,62105,106589,47168,49444,36753,28075,9874,45441,43673,106509,55088,19739,57957,98475,38007,39679,
                105895,22219,91468,93602,52788,53964,72805,53985,48082,110989,20343,125594,52072,14330,39675,124733,128637,129094,128643,128640,
                1600,370,6685,9352,7110,14584,20450,6313,29295,21136,37524,18145,37665,17508,57907,3571,27208,21469,63915,42208,
                122359,44870,25648,19985,25314,122485,106894,5246,26826,64176,26163,45597,24667,22117,986,122610,104122,18714,8503,17469,
                120509,83618,4160,72585,4292,21585,62093,19741,64447,60906,124104,57916,18439,94566,29023,20902,70376,30682,38932,69995,
                56907,6049,95275,42147,51089,1389,30058,21053,16538,81311,53327,27165,90450,112564,42432,32187,16255,18763,68644,55372,
                50020,112752,115274,32228,120050,45331,23176,75162,34004,60157,108031,35386,124189,77622,50930,64501,68222,115792,54932,73851,
                127857,40860,59070,71209,101616,37151,43613,21222,123399,98797,120011,88589,92476,21177,79304,114974,109497,56967,52126,79311,
                41981,24130,28628,66062,128321,129178,128136,128641,1733,12070,3361,1346,7263,7229,6187,20269,34972,32973,20454,32573,
                18894,19352,19462,10557,11828,16512,28352,18192,3623,26562,7323,22574,23535,13442,17090,94786,21983,19943,72487,16626,
                45026,1763,21655,7613,24092,9848,10220,29884,12631,41626,75685,86542,47596,38088,15298,20851,5939,81136,71178,57721,
                4908,83446,29233,73235,71343,13836,33561,75945,55607,96168,72572,84920,76023,54934,87302,38073,31419,71413,109540,61402,
                6180,72395,110227,13777,30480,46103,32889,104537,106405,97477,7005,105201,3792,47853,49032,98213,13947,10603,32709,55545,
                19156,113116,7841,76365,75201,38170,9539,36504,19185,40512,76204,66553,78776,23399,60581,38543,52948,105448,68351,125797,
                88636,97320,100843,56941,50995,92569,108353,29378,51953,125195,23240,77623,128591,129242,128107,128644,1950,5002,793,20829,
                8843,4246,9318,9860,29478,16665,17183,9775,38574,37090,2276,9470,17804,16507,9976,10281,23206,23243,31317,11452,
                33398,22547,29864,46750,46774,61003,6842,107087,23689,6588,35343,14515,33310,8889,99986,29694,24769,9800,15190,73476,
                58575,50686,77970,84960,5805,20833,17898,55352,27973,64036,101633,17057,45605,52846,16949,32980,43953,49182,88085,24506,
                9067,16019,112984,97563,54466,52486,98662,24259,20824,40853,69199,76273,19003,14008,102407,32764,22613,58937,65370,79509,
                114794,126944,17208,115132,26879,41215,88612,121673,21026,53010,64123,102380,29600,51719,114845,112887,61843,38089,11979,92626,
                38355,64752,59367,85514,87106,46514,92639,41357,86570,44948,64756,29154,59699,41795,21512,50855,9893,119819,26959,109059,
                128666,129208,128709,128645,4433,3682,3818,11516,1154,14889,4215,7701,7746,3211,10045,8481,12318,19642,18572,35043,
                2289,26918,25804,65124,2093,5593,18567,24316,26698,80948,6544,48435,78157,20636,17275,8998,42690,40816,42650,90990,
                27451,36096,10063,11215,88064,75681,1426,15065,10289,21309,26724,56550,36984,86228,36714,39730,78223,1773,88362,2666,
                37067,74596,123191,124910,112324,116865,11183,9872,33983,36271,56668,96094,59569,69351,2791,121603,68363,78254,97379,39806,
                2211,20280,103257,48513,112552,110450,65665,116338,82433,117865,37216,11484,18783,56102,14673,32295,121095,66083,36335,83056,
                88862,107341,76963,16666,91666,89316,24443,101595,52719,87742,53416,81895,15641,60141,108451,56787,72758,81559,43045,114624,
                67138,116679,102881,82150,62407,47364,50184,66645,128256,128685,128361,128648,1955,4688,7842,6111,4321,2502,9332,14078,
                1807,11707,23621,33389,2268,40287,1808,21129,999,35108,87369,14623,10056,11067,3853,83358,1233,26894,9174,12757,
                78141,3604,5476,28221,71029,41624,40470,16265,89779,62024,37352,38685,31707,62995,101503,20704,13439,62736,20725,55057,
                31107,24187,43136,9349,68211,72964,29374,114968,21710,105240,73963,55904,72693,29393,64247,118683,53601,87394,112615,37320,
                119251,63850,29417,73970,101090,81920,65326,100853,19581,54430,88044,49906,50060,113650,122431,42321,99853,113855,77470,47501,
                20874,91890,46029,74678,32421,38440,93683,21464,95258,100687,23412,126910,109000,38196,35435,79376,58993,90711,42828,28135,
                39709,102213,57820,88169,67912,123954,61482,52611,73144,118607,5377,19664,49123,71018,21572,48173,128516,129193,128771,128650,
                266,314,3240,3338,8123,6559,4646,36490,3638,15593,15985,28413,4570,10445,4578,37176,48012,2091,4370,6853,
                40530,24243,24433,6075,28232,27239,68082,5670,43838,43689,66570,22224,30116,55228,36257,12077,12253,103959,18776,64933,
                19546,42324,45641,108900,112624,103607,20169,104461,88520,15204,26989,44773,18696,3538,10911,114110,90552,29573,35806,50182,
                100912,57995,88678,71964,84250,24937,3044,29153,80184,12151,3349,65075,51903,107080,60641,9106,92728,62534,32562,55933,
                91283,69736,28077,93856,94616,5439,75233,84863,39134,22253,65002,49375,65447,28476,49616,49520,41755,54017,95323,39500,
                24360,64033,91462,3875,109831,21296,102696,113873,58657,64134,85393,24830,114349,42003,115590,29885,25645,48618,16446,18144,
                125846,95668,96974,25390,128188,129080,128326,128651,1872,3980,8521,4933,11920,14645,8996,6450,95394,31413,13372,10193,
                10565,16674,14632,7403,6102,49256,17612,47484,19042,19409,56255,74873,29083,98244,23120,42570,57873,16567,92521,42370,
                44576,111249,91294,106204,112301,80987,20504,96038,13677,71923,10113,68056,14220,104463,83821,22753,61720,50640,10516,109871,
                28240,20340,59112,26327,58800,43108,48023,83982,16874,19912,25388,40929,26910,14580,85663,87136,28408,40544,20298,32727,
                76356,31724,58596,83650,40907,61535,50798,36107,19955,124498,47839,65074,119789,37044,104268,37097,85756,39970,34118,16439,
                85719,62670,7108,40673,104086,112768,53674,50330,85256,39090,36736,41767,104760,118044,46717,75639,34582,50216,125180,47602,
                100288,58744,98189,26441,39367,37829,39127,108994,39926,56181,36996,113467,128502,129248,128442,128652,3701,6810,8577,7574,
                6555,2405,9047,13759,6939,2468,78369,14134,7466,4826,20481,22150,15628,2909,22307,51542,24960,12511,36672,29553,
                21126,41545,105495,95297,88953,52960,27610,63700,27345,40331,3790,27462,35682,19861,63255,100808,8379,9089,35271,61556,
                64897,30000,96636,41374,44100,85728,34672,15600,120614,9654,46914,75091,5534,22110,58812,126705,59215,56289,12202,82383,
                83444,32106,33192,79800,87043,27159,23706,105726,19655,83879,37533,67725,61585,44396,124907,108432,126279,36301,13608,25636,
                115516,54729,92776,93473,82285,61966,99796,60340,33048,115903,51498,21941,45702,119401,101634,60392,27859,72668,126257,39779,
                16370,70294,47411,85275,114064,54698,121190,58818,94481,82697,66498,108702,32132,67103,103445,113517,24551,78375,23364,47942,
                128801,128874,128034,128654,86,9305,416,2396,2851,8181,634,6895,16005,7420,16176,16696,19328,1640,17029,9309,
                23858,41294,25403,26362,29618,20931,21645,1033,13325,19968,12221,11030,24865,24735,3274,47818,23053,23939,28979,25224,
                25273,26602,73791,81889,112236,36495,38074,11682,2944,72708,6144,63124,28701,77881,84925,22047,20110,47669,24534,102471,
                38178,90079,32137,32060,33708,77607,122835,27375,26805,12930,49377,108791,91506,19743,28475,45620,85823,68696,23033,77394,
                27035,12105,21610,31942,45994,42042,115884,39972,123334,32646,119155,89020,50728,38079,78277,92701,70217,38771,76665,109577,
                119478,30970,47218,62352,27430,7871,82936,15686,120051,74546,126647,11681,25791,108970,70502,109735,64659,49709,62613,40012,
                89740,112344,62711,36043,37223,85036,54593,47440,128765,129197,128415,128655,36,5354,5367,821,7414,5112,9878,3603,
                7363,7539,4584,23047,7959,35357,39244,23568,18321,17015,7431,49731,16013,26760,17143,14035,12185,101893,43112,1599,
                32005,6621,21337,14791,29193,43371,53150,68731,116249,36636,54788,51328,52705,79998,29229,32687,112070,110022,45786,54171,
                89104,12975,95331,99431,47878,46602,5975,55176,60978,54846,12439,59994,49695,54343,55909,45557,71039,106299,73296,88880,
                89229,60547,54096,74993,13886,55948,114909,105870,34947,110293,50680,127359,84963,25197,73548,21001,122970,72817,88852,75872,
                111496,5778,41459,90817,48113,93269,99669,17481,54960,113159,9707,30730,12436,88610,59158,123675,20252,31552,13054,70046,
                59246,107585,62015,111727,35085,92279,49691,39784,123187,38556,20074,19699,92281,92180,100435,61949,128247,129016,128724,128659,
                1559,5292,76,90812,8064,3517,8904,35977,12039,22685,17587,30063,28731,1028,15644,8516,10404,69958,17215,62863,
                17819,9130,17628,45844,80073,2956,91254,28003,30373,43096,23916,79083,7463,125134,36430,26875,53544,9125,68521,34696,
                8091,11093,19096,72618,20474,7609,21262,70525,84082,29549,39023,48901,52810,103564,90517,59347,57158,29028,14834,90551,
                31389,63178,104993,13290,39284,1562,25410,114844,61144,92637,91956,53684,2836,60283,15660,94501,33924,47903,61905,92642,
                90420,123373,59195,3212,59859,74545,74721,42226,19448,60915,96917,37180,43865,47589,63605,117610,47352,18970,57728,29278,
                97047,47475,34942,75172,20815,65897,82692,27227,60959,33681,66396,107184,82282,114875,20126,63719,71246,80019,94780,58066,
                18466,35760,108420,105488,128686,129191,128677,128663,7633,2315,7498,4226,8029,1697,8454,6103,15239,17261,7387,27068,
                14092,23926,2690,99938,14037,25625,25317,18877,7500,28389,2640,46555,13662,5976,107972,10009,20338,1969,18243,91012,
                54255,46900,47157,8534,20894,21783,10640,92796,12607,36926,88242,35477,42872,60737,36788,100219,68405,74685,35173,28297,
                127769,56462,121293,67345,10465,117963,19960,8278,27836,39981,30371,99193,10213,127240,89464,50323,8276,15997,90630,71958,
                127684,8366,89312,46033,35539,17200,126290,52756,27721,29760,69731,71660,47171,18597,38746,2545,120910,50352,99761,77494,
                79629,127294,58580,66464,121697,15346,52275,37389,109612,61400,30986,71008,62100,52537,112823,101920,53320,73396,114824,125803,
                126941,125285,123527,126603,81836,90430,114320,93332,97159,36372,114387,109539,128185,128934,128061,128664,1305,394,19627,8647,
                4316,2958,10997,17515,5821,6809,22298,1690,3645,17685,1734,118243,27483,15441,4540,13418,6286,28051,38412,118601,
                37984,7691,8272,33163,72212,14486,63743,42846,85827,46117,117477,45456,28245,64032,20850,108917,23457,28531,59093,57615,
                87039,14772,11451,64927,30135,66068,17836,10464,62002,9807,73411,79760,71429,123508,78405,88992,62990,37614,18308,38181,
                12934,34559,54561,100273,10229,30516,18649,78920,109462,65435,113785,112332,32803,24409,106008,19159,29570,48066,56508,83054,
                57133,50991,19811,71778,70669,126513,45303,48721,74302,89658,16281,88167,75437,72141,120629,45095,93311,14856,80703,15440,
                94844,114991,54778,108814,77923,34441,103714,56401,65652,95890,86496,44234,78679,109455,21332,79203,102440,19281,72915,41650,
                128007,128932,128615,128665,1561,4287,4077,2973,994,7941,6970,18643,17377,20798,18785,15391,8045,71951,15474,16727,
                15070,52925,7188,56119,11699,8496,8028,17689,66772,118654,39111,29947,64565,61028,15619,45434,51761,20085,15074,73808,
                40107,26056,7545,43231,9417,22333,78246,37908,85385,38728,100680,2152,18636,50267,106666,8820,93141,28787,4616,30462,
                39426,26696,49361,96542,52861,103952,15594,77181,57063,55798,17047,82366,69843,16268,22485,3379,27097,11972,33693,25149,
                49485,19118,127395,49851,71213,28653,69020,19566,46809,35830,126979,66256,22085,70703,31000,77863,72143,90413,42976,78572,
                50044,78281,52901,123952,27951,94195,47243,122862,125498,90736,22661,122468,11758,78962,32779,78349,86163,78433,13979,22966,
                77645,50825,18020,44286,86321,73485,71114,62931,128271,128913,128275,128668,3618,2899,46588,3510,16461,15857,101224,595,
                49112,15551,17883,14697,3012,5390,106931,1431,15480,29543,30323,40710,6674,75494,5567,28382,19966,11142,125807,1925,
                5184,19692,20562,77423,47266,10511,12349,29862,57827,21101,14098,53029,33164,53281,14287,41893,39120,14621,93358,104115,
                26301,2746,111051,39897,57609,89017,64448,11238,16358,14469,17451,18985,71787,58425,104136,107445,62156,55713,99542,48943,
                109649,41567,4624,77045,91920,54577,33979,45453,82761,58038,88926,121036,80548,25579,83275,27179,117508,87817,45290,102571,
                30203,64932,54204,98242,47534,73699,87989,5834,18231,60049,124407,11256,98557,66755,85359,70969,76888,75821,29163,45592,
                15271,123017,82149,48459,122456,84821,123681,83669,65769,12450,50278,69267,57982,93175,109628,93440,128409,129139,128094,128670,
                68,4084,2533,3715,10499,43398,4697,38309,5767,9273,9292,3405,24965,26063,9160,18698,16624,5828,4403,14677,
                7525,20017,67667,18061,110139,8739,37998,104851,24235,10525,60336,102662,20867,98912,58369,57742,14193,26817,52080,15874,
                85018,45447,104790,8911,125996,88577,33554,72850,15026,15610,18624,3474,102319,111624,74727,11108,13227,33516,119462,37743,
                87295,92406,65239,108934,72137,26235,95857,110183,62305,52722,15056,6635,105652,63965,70055,31603,19069,26931,127295,69732,
                72001,90349,58328,36152,29923,51681,109203,18510,31347,100846,109434,124724,88224,54623,89503,65551,60442,65100,42242,100873,
                118672,92480,60590,113692,50754,55105,11429,24181,125603,92053,52370,107994,121167,101822,38805,96514,80053,22139,6905,116692,
                43277,125529,49693,27558,128226,129160,128385,128671,2915,2894,4414,6242,64018,500,14485,8398,29099,21632,38744,37238,
                20154,17142,27157,67791,20342,20400,12522,28371,8934,19600,15048,33338,18103,6841,10892,64003,19214,90202,65919,33322,
                64343,55535,16961,25167,23623,8199,38098,23615,92396,92892,62639,62918,60071,86972,9275,18428,36994,118757,28401,93436,
                8698,31237,113012,119900,50931,40938,23929,118935,110433,17399,25550,22252,102778,17978,12655,87883,54277,40207,102941,50949,
                51569,31105,103005,40336,115981,18420,17913,53916,44030,58391,9593,63256,62824,81953,96983,78880,23219,43388,87645,31803,
                54557,60891,103967,42069,38862,110391,78990,68817,21149,88112,32080,101210,64179,46497,29033,117004,89271,55635,19632,66253,
                108122,75367,95446,86731,74524,39369,34773,85707,83229,47371,83819,62611,128126,129006,128346,128674,1142,9198,27438,5261,
                23986,7745,17919,9725,4014,8697,33140,10020,10181,1447,20447,54602,12964,20964,61158,6010,13774,6019,11867,37792,
                53899,37746,6123,38571,3419,7240,78276,22940,36365,45272,6224,47714,72161,60316,56427,111868,118350,15214,35937,53377,
                64481,101886,6698,95095,49134,48068,33252,14799,118338,93047,36975,127987,26863,46782,53693,23184,123869,86882,58753,109748,
                114523,67860,39726,26247,13219,47812,63377,4664,13136,45489,8749,11658,49399,110251,85516,104884,99312,26904,20915,120794,
                63397,26039,35789,75593,95135,108841,90226,30219,43640,15915,84180,105612,112877,36743,74647,34157,90635,75825,25108,21762,
                104892,77637,69636,16822,50922,93376,66888,116900,101823,42772,97609,62364,83108,49435,30034,95776,68512,68514,42345,92545,
                128530,129097,128377,128675,1747,3979,2731,23332,1881,11348,3863,12467,12942,16006,10272,14770,2551,8229,4198,7068,
                3092,16196,16205,21344,22436,36230,59658,8304,5316,37954,25312,42410,79754,69190,108710,19073,93100,76386,62326,25298,
                97457,57935,38218,64048,68853,85907,65521,56519,17322,62971,122383,29062,113684,47779,62004,70820,39831,14952,32111,68411,
                96861,71226,45582,105292,8835,3235,88056,62385,44590,31775,84924,20384,9302,39053,54523,9157,78190,105704,30625,29695,
                60369,88850,12575,27460,85041,9474,98992,27220,39795,85864,48386,32123,44147,28361,24426,68564,125592,75044,65581,47224,
                52318,104003,94623,92862,120020,81571,97546,95223,103740,23860,21574,62001,35696,23144,82942,113695,117139,84736,122069,29196,
                44544,43667,73519,115609,22699,99591,92848,58060,128243,128894,128183,128676,1613,7389,6632,6005,2968,27634,482,15136,
                726,16692,3009,12001,54415,8409,11184,88341,36338,19295,9858,88202,23892,31525,105750,42602,18990,17307,111380,8395,
                65996,91306,108775,48663,25348,14147,82946,25068,42261,19264,18995,44379,15374,16928,121382,68969,111807,28791,84730,32540,
                21928,120366,103791,13639,27958,13543,22007,12296,19786,50139,35838,72766,51194,46827,53020,32657,110594,35451,16912,28707,
                48974,24651,74402,105367,38490,50560,74544,25564,31255,96195,19796,51307,14158,59437,106949,98870,80119,30804,65359,18412,
                31614,117560,112463,56505,108845,68289,118184,13496,24641,87868,51264,70906,122664,57822,55822,40887,34680,58030,89408,61866,
                96305,49487,101030,51583,119880,31387,26409,90429,119873,93754,36625,87161,84657,38624,103687,65114,128802,129202,128306,128679,
                2413,57,12175,1605,2466,12600,381,4271,51624,31383,113625,7586,20771,9451,34634,54615,65633,24891,74752,22218,
                108556,35910,12602,9727,18054,9985,93351,17497,17284,46179,27969,8427,38387,51509,46777,19059,15815,42058,64319,27772,
                15033,105887,49925,51815,42683,28019,33823,34499,27096,40048,3961,1727,123014,16579,10564,43707,63212,43189,45689,85817,
                100683,13505,12276,98478,77850,27699,127311,10234,49233,63929,17430,86965,13144,8233,3770,108447,25341,28114,22643,31134,
                61341,93036,110566,19795,47493,21563,92602,26271,113501,33461,115003,92609,9877,40988,36763,81775,119569,61313,59243,123486,
                48047,34945,55972,103826,25958,72152,57766,59698,28584,54465,79740,114115,84066,64834,31547,48263,64701,53211,108888,109879,
                75711,113015,79321,77084,128192,129151,128402,128683,1351,18586,4620,4394,14444,2634,6690,2991,976,17663,22653,12649,
                12062,1424,7512,66822,38529,19410,25768,17347,34567,11399,15025,8024,35180,103741,22212,31098,92887,84592,43200,32866,
                94859,37454,33875,27421,84630,29703,8131,26571,59549,41587,50402,75788,104408,11992,80748,67783,2203,41040,47465,48747,
                6046,119502,23542,71976,44151,87831,45873,96447,30327,30816,20392,42133,27302,10080,98142,93707,26317,121441,91073,4432,
                69642,16495,66135,42678,64310,31267,32140,86166,98415,79040,13093,89416,109615,126805,55726,18532,74120,32152,119833,111795,
                31747,22355,117029,114832,102266,75603,93747,4175,26535,9796,93168,20032,65523,90933,90529,114469,29221,29173,78727,70206,
                77187,114515,93111,105923,67769,95046,92516,125460,27534,14909,115421,89656,128902,128890,128124,128691,442,5582,4364,1509,
                845,3398,10448,10993,117237,4205,30876,15717,1885,1344,45890,14082,10814,6047,11056,16698,19846,44382,20434,41548,
                15242,9736,35115,22144,9844,1242,72584,101907,64325,56790,16820,15423,18977,20482,33537,41132,54499,42852,18638,64484,
                119691,27481,53735,41368,52144,14094,24248,22820,36858,58606,58997,78542,105266,82475,63883,18788,103262,36370,35466,41108,
                23539,127801,57613,18443,86923,39599,33817,70737,94140,20998,119950,30079,107045,49519,44872,107605,89985,33922,59129,48310,
                92360,29459,32590,106399,41681,113645,94693,28831,75733,71939,64782,6748,126861,64358,90680,74691,59702,91988,10214,79966,
                88967,116033,22667,95227,69970,54421,89043,12749,85303,119330,93842,25974,116968,56512,36603,77866,104398,48064,48856,97220,
                129109,128888,128532,128692,1805,281,4593,3953,7670,14327,6099,4936,602,11737,51235,26326,24807,74098,2357,9265,
                28182,49116,27493,26412,71006,68890,27011,16464,48427,7828,21831,101562,85175,8800,41752,8378,20864,84152,45317,112709,
                40566,64026,47514,17792,2085,27632,14441,32929,17415,8352,49542,43238,125466,91522,2523,34536,31798,19584,119136,99184,
                1070,14702,26525,76625,23114,36127,63114,32269,106881,99681,25438,14991,37766,21877,80319,78900,17244,38257,111377,105528,
                126383,11661,6293,99167,55559,32761,103017,39005,95647,55696,16848,78656,17946,49732,86232,77820,34184,64634,84857,101881,
                81793,15513,34194,33264,46374,121329,116412,81089,84780,49890,78618,87614,82541,25956,63032,35726,49914,98999,68135,49966,
                43752,23082,76181,94631,88875,36196,87439,109823,129155,128901,128458,128694,280,5286,1694,4222,73615,6105,1879,5177,
                15022,8942,639,39085,2293,19124,20466,8657,14899,91812,19855,10397,1135,2720,7195,54088,28657,29616,16168,12801,
                44828,34468,11805,3976,5707,108206,8388,24943,13355,12832,39768,5226,30418,63797,30849,20938,25048,55793,34106,35431,
                14816,17694,78621,60961,37700,5337,35092,112827,111089,48904,22442,15682,100535,8663,78693,3963,24620,10712,41531,121573,
                18609,94361,15301,122922,82324,60034,64969,17512,92786,125497,59390,59774,32584,45816,59346,48783,48248,55591,109471,62771,
                62861,113570,2692,80160,41999,41867,54279,61307,100267,112252,96062,122064,109443,74666,21443,27141,75992,73034,34504,101684,
                85970,105439,127461,53432,115499,95235,112240,33898,59697,50619,57193,40584,72099,33262,80027,104728,129221,129077,128291,128698,
                329,471,5197,9720,19644,11788,3244,14342,18323,2063,29416,11342,25423,8678,109023,31625,6975,3738,23254,13461,
                26349,37626,41883,27277,46307,67672,31774,69433,50546,61841,25632,10259,35765,56406,65258,86110,41901,57250,38507,18613,
                19639,25371,48196,61672,72238,80634,9438,104823,119648,14841,35681,120598,44639,49834,24051,2903,30549,106508,30102,13912,
                85866,89144,41248,22839,21456,62872,15435,80716,64457,30166,22370,102308,40265,74859,85319,29336,112951,44443,82196,121346,
                97045,54157,47147,77943,30228,74032,118411,61994,63626,47776,77806,61327,59726,64792,28545,81338,91690,34426,115821,48823,
                69314,45645,123106,96153,90399,46959,63751,58341,69116,112506,82382,30797,76757,117668,15553,37410,91450,124251,55505,89455,
                104267,109190,95967,17482,128260,128646,128521,128699,274,96,4032,15420,10425,8695,3780,38656,9173,31698,1797,5457,
                10566,6903,47632,17384,10549,18458,25740,52776,13929,16123,76972,2966,19716,28002,5410,19913,63990,4974,74769,101765,
                66635,60122,38828,1973,17600,10698,39345,5849,25168,1392,63135,33122,46094,11139,13342,65638,86586,29507,73314,36869,
                55571,100807,86178,40343,44810,125519,83922,28897,65036,9645,22116,102264,6433,92033,94002,90238,96492,114940,73254,35740,
                104556,19373,93159,64528,68921,44829,74377,33202,64148,51659,27149,48098,40116,122492,52492,34924,38303,14126,68574,101303,
                97458,45221,57045,47408,91955,46157,99464,31907,38890,24063,91546,26898,11029,110921,10578,87402,106382,76178,39548,60604,
                46188,87532,26781,122404,86356,62642,63702,67089,127173,57070,110829,72883,129153,129135,128038,128701,3165,4018,4627,3644,
                657,9403,4987,10071,10741,16057,13018,30104,10956,15726,14817,31794,28843,18618,37255,23844,18414,24557,81866,20817,
                87197,23601,21335,2092,64928,42339,24867,2138,15695,28282,19301,31791,13840,4304,80122,24886,10360,55341,12281,53669,
                84892,21691,39602,51097,36502,49748,11690,107745,18138,17214,35369,86388,71322,4529,62411,81290,23097,63662,59166,84779,
                42989,122647,40429,45252,55656,83906,42762,7921,61388,75234,21027,72865,16404,22550,93044,92683,35379,7127,115349,79103,
                15704,108066,15280,47049,68764,75597,62234,87508,55980,80642,55233,22131,126212,115042,30741,20910,32807,89963,121849,30129,
                99947,33712,99800,68826,51178,107984,83116,109017,42849,53740,5278,47756,69388,94823,70581,4347,113039,66179,49354,94529,
                129079,128983,128421,128702,1669,2206,3295,13893,1157,5241,9353,2735,16979,692,17144,40367,18125,21796,120607,32820,
                14261,24030,37926,125001,13560,9105,25226,9675,48612,10096,14446,105848,20814,20699,67305,22811,65850,31831,25239,39323,
                28414,116719,87269,3280,102394,17728,21440,6003,7372,41396,12446,104566,88902,14751,19578,46634,59538,79110,6178,43564,
                79938,118573,23602,7605,43013,53144,7269,48103,106134,32504,28404,24126,34860,23280,45952,89196,101809,46980,22690,51330,
                18473,62742,98175,45248,76579,56717,66965,41894,24154,28489,111981,95436,114379,53746,80696,25903,113926,123855,83220,40291,
                87646,107877,13593,34683,33335,88157,23187,118173,70934,72594,50121,117910,66402,95779,26421,16285,44609,69147,72946,68547,
                35917,85980,35348,58379,68537,89808,13249,43000,128928,129060,128072,128703,3452,1241,12220,1387,8701,7100,2987,12038,
                13848,23365,14402,17651,8608,4154,22051,15482,26670,26213,52424,25767,10219,3210,16909,23642,53271,27138,9527,52051,
                50802,62231,21903,45578,10480,6261,73819,4057,37020,51349,13846,27213,83957,96070,18330,88649,24805,101057,60333,17828,
                62397,41920,51696,55322,68870,37540,62565,40179,13930,17521,40024,43019,11958,61090,59033,49160,83106,37657,101900,8769,
                84931,10258,72467,67375,20347,38215,117935,67559,42320,31764,83868,77156,3528,88741,45355,65193,71313,44903,98398,81626,
                52872,43396,62247,57595,71032,75466,48907,36520,80923,55740,16365,28712,103127,78468,61823,101801,35715,105863,69029,66489,
                33542,107951,28773,54187,4244,115439,36026,19356,72981,15045,120608,30753,33845,78179,23395,125818,128998,129002,128411,128704,
                7640,4189,5978,23042,9754,6329,6951,19687,14900,13716,3181,15728,9155,37173,40989,51351,2020,4675,53006,67510,
                4986,51606,48486,41366,19383,24972,43698,21711,49145,120230,24727,29762,113347,24704,29655,107940,108984,75039,59024,19136,
                33901,88458,26149,48849,49059,14550,83320,69330,43924,53140,60231,100438,17800,76131,59650,24692,30298,36291,11930,112879,
                40861,28608,88381,33194,65065,68076,40194,118569,69720,27047,10917,118940,12144,87185,13315,114022,23140,47552,110647,46239,
                17624,62712,80309,9437,84281,52078,19850,49273,32786,16572,27386,88350,13412,110143,46569,93184,88600,42386,97824,61258,
                14640,19336,57652,46106,31926,51651,50759,32225,61487,29865,29151,116621,91742,16480,67283,73356,48604,58852,61801,68324,
                43176,57057,95482,20717,128860,129237,128635,128705,47,1737,6915,5374,1577,54975,841,38400,9855,21205,491,7679,
                20304,2461,28889,5360,37779,22309,1617,81155,38938,31339,8277,40157,2678,26111,11988,66268,37199,45789,52430,4176,
                23318,86122,34450,13319,48059,76250,7693,34840,92629,90454,73289,106977,80991,58839,62658,58272,3620,85379,94925,46389,
                88851,10633,47842,92016,19854,54094,88492,75301,41979,80451,28159,66209,126420,54732,68909,31990,18559,19805,55758,37468,
                10400,92741,118206,10933,10150,17478,14457,53609,7488,93828,39321,78347,39572,38338,46312,46331,9510,8333,58036,62823,
                83668,38642,48887,35294,112394,38284,21496,33556,124596,76202,125121,55489,45485,38110,42566,112949,29045,63209,48131,82337,
                55766,44228,61342,30435,96180,120124,24859,56234,53176,82153,96498,52327,128862,128976,128277,128706,3180,7104,287,1951,
                45442,18041,459,6718,1094,6752,536,19580,27873,34474,6580,37650,23714,24251,22234,54018,70732,15738,13652,3023,
                3807,16974,30374,108608,40956,20884,59028,6840,56657,14511,15576,81125,8072,23871,111115,64946,108674,25828,34216,110812,
                75075,26476,120252,69453,126874,40049,76190,52936,42653,3501,104919,34163,63633,24687,14076,28353,51134,36836,36192,32561,
                46998,29007,116637,97165,21230,53157,56432,29861,62334,31893,120311,6867,45617,32496,21343,77575,43378,110617,122192,59284,
                88737,21935,35103,60198,55374,119696,41513,53520,65522,31717,26775,102953,72624,67097,88265,17226,123797,79774,77832,21115,
                111298,69378,61287,46491,55630,82345,90589,63088,25642,95526,95100,17172,44150,109093,116962,60527,26617,25405,81960,103465,
                129241,129110,128333,128707,4892,3078,5046,10203,6048,4200,16550,3241,6374,3335,12767,19577,17332,16170,6483,14096,
                25033,48112,1382,93313,2033,26223,32192,51014,33272,15757,3693,95066,48214,23681,5872,41915,41713,13670,34168,56930,
                16933,13749,59527,68215,31637,50425,37441,103001,42534,13734,3438,12115,95799,87058,100158,83833,16095,49780,25894,116975,
                19071,14999,40736,65608,69866,25726,123009,30912,61795,51832,30098,118617,17992,71548,20390,123077,61277,31014,114646,93855,
                29622,40844,20897,71894,39689,62509,38987,121046,33136,89175,56006,15944,44023,22376,107724,121054,74125,56128,111833,49652,
                39880,47005,20066,88245,121109,82496,43922,81203,92534,117364,81570,102143,89923,45502,39048,109247,26772,117622,124264,72010,
                121784,58081,61721,108278,116326,48474,96607,68979,128636,129136,128627,128714,269,59,13510,5363,675,6884,755,9186,
                6425,21185,4015,15791,47573,27124,23169,10969,63931,2350,33049,32093,9607,78458,35559,28325,34805,40376,28961,28952,
                24499,48804,11710,8380,73365,42150,13757,106555,97958,48363,38182,111102,74027,92827,45594,69026,31202,23126,47824,26069,
                24355,87597,119582,50058,99430,30692,89557,47138,42966,9425,39374,35911,73225,54549,12353,50382,123979,13102,84770,99365,
                92388,29107,99012,88446,71933,117287,24085,63611,40212,29814,15793,69386,53509,89700,98449,43456,60924,61191,107943,86897,
                35083,69211,64258,63520,44086,53902,87534,46100,14675,60209,24462,31916,30179,57341,123625,12305,15248,38239,30531,58583,
                66315,43951,14317,22431,57628,54298,31523,79928,59057,53570,58903,50307,70970,51373,98363,73073,129084,129235,128062,128715,
                3144,15255,5827,1303,9003,28162,5147,4274,41803,32850,15051,1394,53085,2561,77460,1086,26343,3174,16571,63486,
                25885,15588,2358,44280,20302,52554,42095,75677,31983,73088,50953,22094,90261,62238,10240,25153,116348,23372,22015,7089,
                3595,109472,18078,75084,8915,25418,15104,64281,31635,12317,85479,18987,44611,7816,46551,12045,67528,34579,117996,100987,
                85236,114355,13550,111468,78416,2434,20133,49821,103885,115682,121892,7337,17428,84222,74793,104474,88808,18470,41092,22225,
                107598,93203,68473,91201,52277,82568,4177,80233,24504,13667,89087,107663,91159,13303,36594,37579,86787,117222,69733,36645,
                75741,49692,94198,21148,58174,29561,9785,104291,63589,76870,101636,108658,87655,65539,77817,90649,104930,102697,98153,103903,
                84661,75193,42454,55962,129013,128957,128440,128716,278,1004,435,26012,1765,15062,8060,6491,10913,22982,7140,37157,
                9961,62039,2699,9049,18723,23348,9943,18239,39194,73890,7213,22588,14051,10920,124032,28544,3704,21194,32432,63268,
                15770,42380,12485,34391,13417,5731,15510,81746,28363,73099,49894,14400,127002,70260,75558,31238,32383,85525,11386,65700,
                27177,26769,87937,3482,82152,8373,15889,115747,22004,10744,30390,35619,56087,10449,23749,97017,83225,9401,45239,55189,
                106223,121488,12465,9490,76628,26156,44113,36962,82548,30633,40458,13957,7125,27012,93592,115891,10691,66816,73727,71579,
                48900,63430,83146,19299,68652,87100,31702,14314,42590,11986,53838,15811,65625,124219,42485,73319,86037,55946,110882,92120,
                79827,37349,109114,44414,121484,8960,29732,84002,127990,60792,56313,113719,129262,129243,128579,128717,848,3586,2993,29610,
                794,15236,6443,21746,1627,58283,53627,22908,59136,8851,30426,16206,4142,8253,52049,19863,80008,21055,17962,14062,
                21570,14833,31268,7938,24242,56734,39785,48560,8195,41515,16124,51112,67078,49345,26890,60314,22115,35711,121367,9123,
                58130,18756,76940,39661,53588,61404,107250,40866,5559,57297,25417,92474,100571,30558,13101,116508,5777,47134,124477,47578,
                68673,66973,27206,25967,117883,112833,36939,20500,32767,26539,40848,15925,9233,33507,110207,103282,19538,59966,106786,63152,
                25350,95149,25440,54640,43128,70483,71306,54899,33006,84726,106719,63871,94016,98215,124326,24713,75079,38552,115733,108975,
                42640,27232,32112,34628,23805,72444,114464,87367,125849,127052,74419,70584,72410,79399,100934,93454,83998,23391,13500,115874,
                129225,128918,128237,128718,1942,4750,5260,204,3779,9734,14148,21974,805,12750,1582,51232,13629,56725,12321,5965,
                10135,67757,33633,36177,26695,59266,21242,6384,34787,2433,55964,57036,29326,18793,93324,62783,3301,86394,90007,87194,
                26896,23460,10858,6480,3794,47032,37520,65203,53799,58592,107718,50983,36378,43893,127455,43020,69603,10013,28721,95193,
                84416,34587,2652,83205,84490,49461,30300,35277,20103,39997,13309,108014,54427,9129,115766,80917,41754,98833,18828,16556,
                32490,3321,71121,44357,28048,16065,35579,24903,36647,46440,28876,38729,109266,59963,71065,111511,45338,80990,18734,91857,
                14777,103489,12190,37214,106516,95404,75460,104458,89038,43473,28250,50621,16641,82956,86807,25045,56018,47868,125913,62474,
                63438,16657,37917,80471,54394,100132,58613,79059,129068,129190,128218,128720,3758,56,1820,7380,5198,6323,6695,1478,
                21442,7020,13606,1709,32434,3205,9679,37559,25401,21835,21536,45348,20628,11849,4493,27194,8267,49711,39331,4897,
                8375,35958,112183,13106,55214,85120,47452,105654,11179,33648,45021,5290,32768,53928,9415,2864,27633,24783,22300,36872,
                66612,57673,31468,90861,127715,115664,72523,22561,20679,31883,10118,99166,26814,87769,8841,41227,112632,44994,20148,51778,
                52203,72228,47854,89866,125358,86413,118185,76215,51223,11734,103255,49010,35904,98405,46977,53921,14421,22976,60762,94130,
                65145,40402,32276,125185,44885,91696,70574,71799,65903,38069,73620,46943,32938,96807,73251,88093,115176,89283,78821,62801,
                23167,99974,120237,115721,76702,43755,100114,59083,44002,76846,104739,75830,64657,11666,61855,27597,128865,128081,128634,128721,
                2012,5709,2572,4666,7676,7128,37952,11553,1713,12734,13044,9706,3827,22663,49633,2886,3122,23833,7131,45658,
                11428,15171,26420,24451,4704,26548,2725,61108,18550,33168,58065,88616,47031,8882,39046,116899,17118,6475,72436,26277,
                18139,45503,5495,12327,6700,82202,113450,9649,15483,45545,1935,19951,17373,72214,43694,79426,49852,44207,75522,30482,
                31010,61204,75984,56661,12392,17355,70845,13864,26601,44984,42746,81713,125362,74617,12883,54568,23085,54777,103177,68080,
                94792,96877,26107,68449,29247,60356,104371,17093,65472,23026,63308,38173,28308,46320,72197,48183,100085,72715,15718,61141,
                74050,74263,12409,47258,98750,26442,63104,124051,20795,115239,69350,42197,58522,28117,82957,62789,60288,77248,38968,62523,
                108076,116230,48169,81370,128849,129029,128112,128725,72,3375,23180,4870,20873,9955,7550,2818,37913,3026,45526,15637,
                10224,37386,16639,11198,6059,25131,8520,72461,12414,57988,13961,117590,5459,19115,10462,68105,106642,39476,50823,56394,
                32684,12796,65169,72829,10987,84290,31336,12638,8345,36354,10192,8587,50921,15168,49899,59380,35441,62603,81694,21933,
                50476,22876,9104,9124,13965,105981,82384,48195,73910,85899,9760,27794,20617,15180,85339,13128,98919,112437,23442,79453,
                126987,10198,127952,61350,10561,68349,116107,95047,110014,32312,81601,70560,15099,46607,20007,39530,95711,51559,115432,118921,
                58313,113765,17811,70151,24510,99261,38813,28090,41304,42918,51405,108341,32643,22694,77514,53927,125390,41715,5989,109151,
                72551,97685,71687,69399,50289,93798,38712,33446,75288,88201,31860,99916,129250,128931,128208,128726,1748,2869,4975,4739,
                22866,9730,3464,74134,19904,18919,33728,18276,27513,44056,1165,48915,82446,20578,6045,26398,13689,83490,16187,3849,
                3074,21465,77760,110044,10899,95842,67318,110546,28747,16595,6925,42098,86982,11706,12890,115302,27584,72933,29029,55337,
                25825,84025,7880,43283,82673,102262,9673,46866,33139,70943,22656,119920,93551,63346,4917,102374,11698,51352,20095,5507,
                33418,44115,106203,10801,8518,106416,3927,62111,81783,37405,41477,37923,52646,24203,14569,99703,60194,69925,104328,19934,
                98050,202,79890,103416,25435,70743,21987,46888,63922,40165,39876,10886,120586,32381,40234,122953,28883,56624,52367,36798,
                116644,75667,94636,64729,107236,109587,96241,41033,39635,16962,115170,61165,66680,16878,118266,31299,35388,118722,121684,114919,
                129035,128871,128167,128728,291,2924,2616,22301,517,88431,22927,18749,22582,18771,9245,1630,7914,12184,16540,63173,
                10275,10082,43479,9326,42891,21050,8075,3550,2586,53715,46776,91471,31964,94976,50219,54921,60557,44629,25917,107926,
                123817,40966,7621,5779,94260,115707,88766,23862,77835,96571,75112,7250,78143,23171,13116,18563,44734,49762,23101,22018,
                46787,25614,7026,91698,12142,48314,33590,5248,18128,39239,93840,106631,102172,115787,113091,76698,36000,89751,94102,48355,
                20960,27507,104877,33783,46744,42187,115540,69000,20199,5421,116044,22746,122654,22874,76516,100668,59483,71748,63970,32739,
                103945,28681,17254,14395,108025,59263,113142,71450,64041,50877,55373,110019,65160,55394,87516,40151,30317,121228,39313,55653,
                117837,84879,102055,65334,53848,113592,103006,72672,129081,129062,128281,128729,4365,3872,6666,5720,3037,3401,604,13027,
                1526,687,13680,8146,10017,11446,26288,24518,33041,26463,38758,8106,11001,43905,25986,4950,30316,50002,34003,27408,
                41815,31994,45588,10180,44157,48528,6940,32214,14614,52252,14240,116182,54036,32883,54775,25062,22893,23624,22081,40303,
                39683,12159,60707,45295,10223,11626,17960,27474,74536,25624,89059,82984,83564,68720,13428,23434,90092,11589,41375,90621,
                60338,12506,46321,69637,76797,41123,47829,38172,109018,49713,56808,58990,56626,66630,88977,25764,67209,99813,28460,62769,
                78731,122137,62460,68936,7003,83972,35376,95479,34446,117075,45719,49725,34642,55792,48219,67819,77917,55078,107827,73857,
                125187,50681,77463,91935,97699,119594,45006,55294,49012,42873,33986,77418,74834,41079,27578,101180,129145,129177,128562,128730,
                2143,8062,2641,7791,18534,3717,16071,22993,42441,56638,26627,8178,24527,4709,11845,9327,6615,17289,27130,44175,
                81451,57249,42837,25119,19401,62671,87958,46030,13770,108255,42616,65801,11498,3809,11047,41914,5920,24482,42405,9498,
                18340,7481,52887,24359,84532,28677,13474,2374,29872,37037,22961,66764,90067,16062,32107,71950,34025,40809,116852,30004,
                1104,77124,14765,122950,62007,43033,65148,85093,85571,75849,21434,33756,79252,92870,110970,12171,39546,81683,49666,13640,
                31652,29819,46712,73015,60454,64754,53236,58418,21271,10299,59395,46057,109236,29071,100950,30777,15381,84017,40992,51038,
                56703,36754,69899,66632,55841,106117,34882,31292,116359,47687,90571,77479,107366,67537,89755,23544,42285,13751,51596,44913,
                122733,48273,16575,55511,128980,129072,128315,128731,915,2283,9963,321,5037,5320,13298,3447,24964,29219,16035,25455,
                14865,47362,3509,17446,28541,45142,14867,10836,19886,60100,72390,4582,4996,79556,51688,40792,21592,114657,127856,2242,
                2474,43271,63461,4237,36956,4749,38373,26614,52416,11443,16834,90190,11980,116025,11785,47495,18441,91913,65158,36940,
                114091,76241,44462,90580,4440,13011,123886,7399,15602,29951,28224,32725,97536,56041,50416,27055,98721,91856,122817,45827,
                64352,24276,36356,19806,108328,14709,72043,52098,30624,126839,5913,114291,71520,122715,57476,80682,88986,31901,81864,70052,
                101924,107200,19872,23014,5339,59303,86987,71301,24523,24301,22652,68910,68950,74655,75438,51558,114537,125756,57713,81178,
                126810,77568,55804,60637,48924,55553,96613,126314,87231,68775,119692,108377,128492,129163,128753,128733,3811,3543,4219,8031,
                5744,11843,14528,19076,17678,6316,8707,21192,10594,6258,9109,4768,26776,49351,94864,47185,1615,12864,17765,14840,
                30445,13193,54461,10524,60817,43882,28239,11964,43545,80286,53437,62273,41081,36544,97347,25732,62655,15370,125155,46759,
                30580,8893,10072,112995,8405,30126,42983,68576,30473,69639,13267,84014,22948,51644,51359,106079,4587,100413,11073,50701,
                29227,41616,40777,12291,44009,89072,126049,84529,26331,104289,48840,21256,29896,39834,38893,45907,108326,23990,19048,89453,
                59232,113646,126428,97358,93507,6675,27449,57093,120279,28936,46256,122780,79225,81495,58443,116723,101526,100695,77171,33334,
                18342,99908,81777,113019,13573,37404,78883,95986,54856,85998,25559,111391,116498,64878,79379,46816,56554,62899,66381,24045,
                128969,129037,128723,128734,578,15932,3669,646,7274,484,8461,55390,20819,29784,1034,14742,12398,36569,26889,34333,
                1455,6865,121379,15826,7352,20618,14599,40293,7733,4526,77021,7120,102497,17503,97218,16457,61867,71795,19946,6264,
                8699,9916,8083,17337,47323,6084,68578,5787,73852,29569,16545,31194,115438,19262,38422,12932,96591,52782,34872,16378,
                24887,109720,29094,9354,13865,46145,68201,28667,120592,16342,11798,39715,26176,42916,11083,60279,34858,37575,32293,98480,
                91182,8781,94090,52751,112660,116296,50092,89168,66343,54742,40073,81340,73840,21760,28416,80383,75750,28841,76413,35675,
                85376,26153,10830,39749,63996,63926,8223,95492,110706,48471,100211,23281,40201,72138,68721,45690,105518,49091,116838,68781,
                61592,28438,91211,81051,12397,56300,55338,110326,129049,129189,128466,128735,1671,6855,9285,4541,10435,16883,15852,668,
                58987,14373,17661,50441,17494,40188,15146,80812,28725,28026,5900,25746,11211,54590,3894,93537,15546,2762,99370,31442,
                33339,27290,52515,52260,64433,57269,106220,46223,65877,39721,44169,7750,111572,51224,62141,120786,70030,50325,62118,41680,
                30028,3008,79677,2674,41216,14788,106433,48327,25339,20813,6879,13403,84114,3994,38707,123604,65686,59812,100696,12034,
                37481,90426,108780,78474,46631,71011,114533,123678,14086,24600,33808,101632,24477,85848,64276,34066,27765,107572,48899,32664,
                72188,76493,25039,47060,54141,17586,103398,34383,116344,52953,67428,63677,107925,59499,19735,36029,57618,90281,122411,109908,
                23286,107676,59911,84511,102078,42544,76800,28473,106527,68627,124150,48239,124861,125644,49346,90195,128958,128985,128489,128736,
                1722,3609,10865,7561,3019,15536,13615,5865,11621,7405,9603,17132,43911,9006,27188,1867,15426,8951,70216,23264,
                12048,94105,54591,15753,35552,50924,973,71711,30238,63053,38765,53558,31011,100161,44575,3602,24676,14642,12644,33541,
                7887,127721,80815,113436,20971,111211,83311,109846,53016,11951,16699,87462,70758,2750,34720,23591,23942,53914,46768,32130,
                112413,56756,78269,86141,16155,110527,30519,26082,34513,75354,22284,95775,85247,99702,109845,103693,127764,65688,73839,34035,
                84898,45211,40856,13248,24324,62000,38755,8775,23579,31998,112772,32070,115608,109031,90799,50286,26624,64570,90024,107188,
                48810,125901,30634,104897,100720,59956,90260,29879,125845,86715,87691,55386,5274,93727,47461,46053,26249,35293,72104,24434,
                24412,25930,56844,52801,128853,129115,128115,128737,1904,2251,348,4117,28986,6093,11782,17490,18392,29915,13429,40913,
                5935,34957,11382,30745,68190,101882,8432,54866,27554,9242,6916,28443,32135,6797,25699,121769,96167,50012,23837,39298,
                86512,4730,35776,92899,65718,102511,34702,5491,117246,60752,41511,107029,101406,28571,8772,124649,95548,8399,15115,84016,
                81404,41789,24671,22402,111555,86148,52383,18864,99299,20363,47128,77849,70360,15046,52791,23164,49790,8989,83552,35890,
                28605,122233,63013,82769,73753,104335,31533,81118,56515,15152,49943,27796,29883,76331,76367,95288,105017,20167,52074,103671,
                13700,126252,102833,95012,34283,45781,109459,24986,125981,123989,72127,37885,25524,123621,10267,53335,34923,65190,42897,126956,
                123524,111335,126736,60351,42984,31116,45384,43224,122833,119856,107019,116056,129000,129200,128763,128738,1031,1890,8963,7375,
                2745,3646,13473,5806,2728,32400,18377,16509,727,14694,10401,10217,13217,4617,15004,10940,41415,38827,34121,16888,
                4141,26416,33807,1120,105491,3731,14077,77946,76231,51685,62256,34969,11971,23034,9756,50174,26402,15052,122304,54282,
                18699,10918,90947,19092,118004,50341,36282,27457,9464,118528,60654,13329,11325,40360,19010,13178,52954,83635,33128,107425,
                87573,6769,60832,79717,61995,12780,43590,27288,103019,55160,47055,95982,74698,31315,80496,59344,75982,68007,42939,64591,
                16504,78976,124701,42943,69618,104157,108185,21728,99643,24189,82159,21225,101993,56885,44278,102800,98986,100313,99277,40822,
                43356,46881,57422,116055,16108,38979,27957,114427,42775,53101,68345,35519,99343,58639,58849,15524,75782,93248,92080,124577,
                129271,128964,128266,128739,1494,4849,5922,630,6645,4678,36506,11146,5101,24590,12673,1187,83166,39181,41318,50014,
                10103,22233,19160,20763,18998,42938,3861,26060,31171,17380,5868,4659,19342,41720,47996,43442,7079,90376,95418,6866,
                15142,65155,10986,82724,28975,54534,9704,86164,30115,86594,23722,74886,20092,50631,24444,64350,121799,94419,85555,12973,
                121094,39293,26708,106830,22469,58537,29341,34395,84147,62033,2576,21754,30646,31772,35662,26528,50964,67331,77193,29905,
                8349,93762,127870,6478,19471,61674,101755,47540,84323,65392,46769,17553,119167,56408,18907,30650,115924,96770,29124,81616,
                53721,50166,86856,68737,102704,66312,106969,81266,19926,61071,38871,18700,91029,38677,77127,93751,89940,58139,58761,99404,
                93049,103528,112873,91769,45484,75652,108781,105467,129249,128927,128542,128740,3767,2090,3445,9069,1214,25136,7818,23028,
                7992,20035,16967,19060,10722,20339,11780,14917,19097,9522,18921,2653,10191,69943,49119,45184,13740,12475,7967,3094,
                16082,76527,48127,123698,52261,5815,67414,15893,36123,68407,70286,48099,66529,10111,44728,28241,23576,41289,83543,27058,
                22499,21167,36564,43089,74801,127468,20951,97469,15401,16298,36385,31913,50471,61736,52262,124172,4612,7394,41383,102269,
                91227,18450,42304,41829,33002,27032,74888,117278,93488,68421,48821,18093,99226,94332,35022,8933,23235,38715,33600,90237,
                103375,46010,28781,47609,41041,76380,109184,15698,96388,16513,41265,70621,54411,125992,51682,87842,29165,72068,21125,97039,
                121804,53368,97444,18881,112258,105389,67862,90978,98068,23258,119553,76568,47405,67988,87019,89964,129046,129131,128197,128741,
                285,310,428,402,7728,5607,475,14280,43863,37931,36013,13581,64923,43781,758,36247,9778,19455,1420,23458,
                14108,40077,2668,9216,11900,23774,16001,30056,7720,28400,3332,69381,10781,31363,2319,20093,37315,35785,32289,2837,
                34097,28940,50430,9374,90401,24688,104349,85405,46731,21039,13603,20896,40169,68116,119387,113442,89427,30161,9937,118498,
                122729,28565,12572,100999,30139,118358,11333,106816,85510,39444,124647,69400,46350,23993,75280,114003,78512,16334,71420,48167,
                17556,106554,95373,63895,43157,56655,116199,41810,102924,124773,102742,12010,32749,127145,53622,86983,17915,24087,47778,43217,
                98270,195,106586,26240,47077,68516,24237,25709,123310,70193,58736,67765,41379,12119,99764,65103,76476,48431,98558,91989,
                115698,61715,56147,31934,129087,128823,128462,128742,759,7155,11096,25830,3721,49646,6688,10758,15540,15514,8785,12825,
                19617,7931,34939,24814,4991,69874,3971,4280,43406,9764,72335,26734,13718,17008,38674,16067,38038,12141,37057,68050,
                58112,14303,51623,56476,34718,20123,21368,13381,4565,11903,2345,40734,24226,13591,122761,60946,37791,62066,64125,38958,
                120670,32352,47071,113191,19348,12695,68320,12061,116950,25483,22834,42713,65421,68820,61468,20927,73445,69835,107865,40042,
                52489,107600,29146,35549,99314,69078,93350,61726,39584,21830,56063,124636,100947,73195,40089,37610,75179,30089,65084,43337,
                47695,40226,105187,52893,52963,80480,83961,110150,94656,106115,79119,64236,63666,77675,23861,107125,51036,110342,87044,18936,
                102084,28690,106404,106168,94605,115644,70173,68957,80491,122858,53608,97282,129154,128603,128580,128743,5508,2054,8668,307,
                480,1716,30882,449,11100,2313,14013,27052,7537,11167,63171,25798,28494,22545,22214,28866,79188,26754,24800,31469,
                34824,22601,24007,8814,32669,74179,17673,90525,2713,77236,71167,51165,20852,124525,101494,39843,109453,11221,94932,66884,
                28582,4928,45415,17033,24161,4552,49580,75977,22024,103746,68815,40946,25146,93830,76926,53849,63842,120841,75607,90164,
                26713,50851,28736,58864,52667,117680,76755,40995,19905,104005,100727,53503,60695,45333,61676,81900,105248,85805,26691,67092,
                113161,48619,118720,117021,127055,68193,62550,101944,47678,26400,118771,58124,47701,13686,115060,67268,62106,23337,94299,119626,
                32691,27627,60738,127064,127069,81997,72509,94563,18090,102128,19730,59082,110058,51564,13003,74561,25817,94204,98376,32682,
                129118,128917,128131,128744,696,92,4472,4669,2305,25320,10736,35608,9282,1310,15967,14346,12841,75666,19026,5688,
                33707,26289,12855,29330,4106,25591,66910,7963,28782,64285,46629,29523,46794,39631,83943,16759,74385,34671,20478,35169,
                61537,4069,76220,22677,115683,54412,11656,96525,14619,19237,32885,26371,76729,6076,27674,121668,20044,13066,94133,65930,
                23711,105615,83217,32800,99664,12661,80345,42768,18931,56273,102364,80672,82603,104614,51172,111540,29681,61309,88743,79298,
                103031,14045,64288,122711,199,37080,35432,124384,101148,98580,30721,103228,24035,116687,8243,71038,57768,91704,24835,61826,
                62602,47272,48028,22019,24140,21099,122395,76662,111246,34308,72614,81928,33785,103347,98240,29823,127450,61376,97050,105254,
                29825,46425,117261,48241,15258,120787,69667,33474,129044,129034,128509,128745,2181,392,5010,7501,552,4412,19552,4759,
                4379,8331,24985,19842,13723,38504,8622,19027,28355,19078,41494,6294,5897,15724,11473,23799,3583,15561,38947,33166,
                13812,39654,7787,25480,66844,87973,85350,20201,47948,50442,72308,109211,47520,14394,23299,46159,51714,9573,27215,75604,
                40040,14802,46941,17949,125857,45129,50630,102251,76640,61881,42963,3371,71480,70756,114436,62743,118163,37659,47724,58178,
                218,33356,55615,54955,110350,45799,112445,70858,2441,103979,83893,91705,90489,32729,113100,60163,28235,62116,8757,22473,
                71902,53187,54987,65577,107327,21450,29431,44349,24753,18257,94487,24922,72554,115036,104257,58985,15470,25755,43130,50799,
                18984,46529,84901,20923,120371,126225,119501,67640,87773,65888,88478,45849,53043,18029,39626,105687,129003,129176,128612,128746,
                2430,2008,6135,12334,4022,11431,4819,20410,1030,15534,8990,8610,13070,2261,27965,24956,8907,4651,7329,23628,
                10636,12014,24321,46240,96656,22716,91582,38240,5193,50015,46597,112028,42868,99917,11978,22183,43991,34730,56645,31691,
                18495,27042,7473,8507,75975,40640,58844,16920,98823,64514,66908,118944,6142,122839,97031,16278,123227,116584,6112,45855,
                24606,95299,101229,31965,41112,116337,78595,95859,26007,22522,62257,25072,6383,28800,100714,64440,96782,28150,108160,82656,
                18453,81001,36780,12112,32108,51401,36164,118043,119578,63177,31022,67642,22780,92232,16021,107917,83891,14081,34869,127903,
                93229,55549,28513,72690,84043,12691,53210,82932,31546,62859,86303,9650,94383,116606,101600,29171,22538,99153,57814,16424,
                56138,84051,109684,38427,129104,128880,128000,128747,3291,5220,9120,1045,13754,2921,21305,7917,762,14734,10928,7726,
                1819,23683,2399,11773,7184,18986,10243,17433,13448,26848,2016,4064,11158,11095,38272,19705,117081,25593,3116,22765,
                33866,22030,47913,19665,89955,16135,22073,61739,21459,113156,92724,102725,47079,2013,69987,80235,86627,67178,78006,11339,
                85870,52389,123813,121337,7997,10099,50570,21269,36543,84209,7902,55543,104938,15054,64903,51552,39418,75076,29155,29353,
                20287,114222,38467,15077,55392,61025,11740,50643,127063,20150,52011,82441,44212,63584,51394,34133,44186,32471,52171,125525,
                56984,56464,55006,30949,46344,99174,100249,94555,37390,66834,45821,38323,82070,36325,101275,21569,43507,43307,23303,74326,
                51482,35966,127131,49916,87233,113549,93655,105203,48080,59979,24005,120365,129083,128908,128002,128748,2240,2961,8600,1359,
                836,6420,6205,10041,38057,12704,19022,39250,12154,12660,17473,11586,13260,29933,31435,54401,25225,32778,3215,28032,
                20383,26947,2023,7710,6198,68258,65607,8604,63259,25335,31941,24222,14292,36491,33227,18958,54034,2898,84154,86978,
                123706,70028,54676,45525,79011,48189,23840,28611,101988,30515,37296,56012,94242,8969,38483,100270,109993,28395,109457,43901,
                103787,53639,9060,41470,77723,20800,75325,21147,7558,9888,89420,11960,96893,15877,28580,69277,22092,70575,28270,35207,
                41058,18176,120954,44358,29306,41751,33304,80529,27132,98135,66637,7979,114361,62950,59959,122364,35680,34457,46480,32512,
                75842,69197,25788,53538,78862,52876,37521,40467,107157,29118,35463,18457,59196,38903,68319,53318,25143,53438,64698,111390,
                129206,129071,128003,128749,4588,2892,3959,2443,3625,5392,6818,10720,8716,10036,19053,25026,16232,1993,38560,20151,
                41660,1039,59767,49229,39619,31161,35249,90707,41664,3880,17567,48463,30781,99138,50844,191,74602,44989,89081,40519,
                71544,61244,100914,13231,93329,74782,12229,12872,7927,65662,26919,100855,56055,11590,65726,73658,63316,37567,12057,21593,
                118655,44926,22622,52830,13370,57152,97561,22125,36581,20189,75242,40774,59935,31249,58561,123792,35485,106496,12107,5269,
                34126,27029,39513,127905,82721,81210,37268,70238,104200,17334,73090,71842,110724,48788,23284,118287,112554,68388,122470,87316,
                119307,51930,50834,22516,80487,34243,20356,35505,99092,62587,76980,126316,83186,117974,14567,76012,75732,107418,63752,126754,
                15388,62810,57440,32781,28024,72015,42571,105365,128866,128924,128004,128750,82,2225,7043,1289,4362,862,8213,26102,
                8953,15538,28865,21768,1013,6274,31150,12609,20956,17016,90758,77945,5878,98049,12164,108237,41661,24074,13835,4249,
                9324,24262,27057,37680,63859,20568,50370,2356,107139,73912,41421,115374,22344,92073,102375,73045,68186,88383,36092,8690,
                28687,57166,74149,28819,49891,29800,20024,27723,94955,37116,21740,43826,57760,31051,28171,48559,30520,51407,55124,115350,
                111768,38926,95931,26821,27363,9942,122774,93180,28140,117975,57495,124552,105566,35373,15845,38522,10385,194,9024,37084,
                17657,106836,60778,63703,27340,65716,113603,72409,99899,16403,50366,60418,97864,26193,42134,24406,64278,77043,41990,58461,
                89113,37728,118980,104852,60724,39592,75158,67944,50408,28948,107631,84737,42126,94946,53488,111250,129165,128855,128005,128751,
                1926,4990,2826,3913,8599,11300,21429,48032,12406,3696,21432,12840,7960,16031,4206,32812,63304,30427,22054,23555,
                27018,8259,4969,15861,23422,26097,2558,31865,42436,31059,17171,26037,77510,25643,16506,54016,60598,82010,37670,7546,
                8756,33236,7631,92363,29264,72923,34017,24476,78076,55878,77417,4485,12870,42553,78511,38262,39960,101885,11663,84886,
                35746,30125,22711,70155,17262,48797,92354,96824,21651,32770,66678,30240,29589,95148,36216,71050,14054,41882,121915,90463,
                19354,54651,21106,36459,92875,105114,96467,41957,76110,98278,46330,62457,27811,46719,97417,73739,69810,14166,38999,39937,
                50314,88729,118740,26647,94460,127008,97684,68900,69070,101536,80762,58966,94751,30616,100838,98956,26709,73914,104922,69617,
                94343,59201,46400,101586,128933,129130,128008,128752,80,4338,3318,24694,3179,968,14531,12089,5291,20718,8261,22103,
                11464,72864,41551,4392,20165,43116,3032,17632,20021,60145,45149,2274,9681,45193,1800,70265,8317,54983,44322,67369,
                48917,33387,2850,52100,119580,21264,107819,67592,23807,36236,11896,2626,80326,11118,29206,70489,11521,96398,39466,39705,
                77605,11601,68027,18872,49986,51824,68640,36917,56153,66294,39501,27379,31587,44323,35625,25647,8443,126107,103560,40669,
                94746,119212,37583,111640,72255,28049,49306,86482,86536,28397,55246,35033,21997,112007,17876,7869,42462,84010,120450,103309,
                110281,97743,104781,120541,35325,122321,45406,31217,99064,50087,67585,25514,18557,32122,121236,125875,100143,91589,52125,88807,
                86244,66080,104101,61103,33054,104482,39446,30842,19903,127939,72530,66409,129233,129059,128011,128754,1683,1240,6546,16354,
                28988,9794,1642,11125,847,14194,14842,49900,25404,28179,2367,15473,109464,34274,11566,23130,15431,62556,9542,22540,
                41933,20087,13788,12196,19142,11906,12319,15557,27572,19276,95565,21624,37947,97649,103432,48457,32234,47567,15669,25196,
                40741,53110,112276,12528,39824,24025,110196,66232,46962,41710,51547,28575,98737,36837,53328,3670,17749,41258,14951,127245,
                15920,107267,103598,122921,36895,17135,44932,111902,90737,16687,98305,7279,36762,6086,91416,79578,27700,14837,82279,24352,
                92606,127753,40525,104368,33974,113114,100029,80565,39263,71929,6234,33522,26593,115715,43483,32782,45542,33651,59573,127416,
                69793,102805,81111,99506,43477,97445,101100,72832,75407,59275,117847,111664,96193,74797,95495,81881,81754,25478,80395,62585,
                128962,128827,128012,128755,312,6407,2010,2739,1809,25512,9713,27903,21727,3477,2990,1552,50556,22178,4502,11736,
                12813,102553,7296,120927,10409,3739,5891,14844,18141,14489,28691,15427,69336,52376,47286,27818,111580,23790,28501,27757,
                22771,72267,70375,42692,9820,7453,40897,41489,5406,28595,14924,32189,24439,31257,22074,26612,43888,62442,31843,79345,
                63390,38791,101159,56410,67500,4804,63756,98125,13579,89097,24290,28984,125483,111949,38321,21526,89015,83530,64728,24334,
                44453,48202,124385,77185,15468,31988,30347,116197,96958,19631,100434,26481,89247,94667,19072,105097,50081,68743,44709,27748,
                74733,97660,88168,40789,91451,71761,43998,51741,16903,14601,118304,76031,66860,75477,95604,72348,103767,82063,50869,78833,
                102793,55032,86243,118097,62043,45394,40171,126271,128667,129220,128013,128756,2080,265,3175,4367,4940,35015,21529,5768,
                906,3667,9545,17853,19804,23024,42228,8174,4028,12016,17299,1580,59773,8361,65461,20775,1486,16324,44853,24780,
                5773,15476,14970,15130,73764,70753,33717,3101,104487,24981,11821,19149,62835,7985,25860,58976,26261,21797,43497,73654,
                81648,63526,89798,15505,116144,37484,72705,118675,28854,14338,75262,33467,12544,108513,24278,84443,84828,39055,33639,29422,
                15237,102751,27151,74130,32655,11106,33587,95951,42038,32688,103047,65929,9134,118545,59244,89604,43886,76248,5923,53132,
                49415,46235,32987,126447,103633,22687,101556,118812,90154,21294,60280,25669,3544,103376,95195,70236,43908,101863,40577,51740,
                103756,125007,77952,33303,42642,44788,115994,29174,109260,98944,114906,27550,63613,122972,53817,78791,129011,128800,128014,128757,
                91,3536,8322,744,6873,5136,14885,3312,6170,2425,30685,1634,43194,10930,56360,23135,18110,47940,42092,47997,
                13317,24686,116317,7616,16121,36201,11890,11813,84205,2547,29140,114629,55295,48033,67322,74586,40312,12876,27539,31662,
                15630,75140,85955,125847,101050,35122,24186,117113,20748,6527,54383,11318,14281,3991,101643,98492,69685,9815,52969,58855,
                94023,126984,71744,30217,39953,93287,12726,45623,9912,14131,34743,18498,10784,22609,97121,20572,97263,125939,11296,81912,
                28302,76609,39340,21524,21926,66447,99931,88160,93581,61910,97635,23877,40793,89849,40409,49184,73558,54584,109760,91516,
                93891,107249,49200,88962,51220,59654,42701,94004,73480,121085,106239,113548,123758,127643,107410,52220,121954,19726,84534,96404,
                67475,51257,84614,47636,129169,128684,128015,128758,2390,3808,448,6058,8452,981,1246,6835,29751,14479,3275,14433,
                36055,26461,14864,2726,9361,7060,18212,32909,83295,35248,3487,42310,23039,64883,14594,39665,1097,44134,27193,30901,
                14361,56163,27797,13244,3127,112920,32696,28697,63819,18687,8164,111897,32529,38116,21937,56518,26510,20172,38706,71276,
                97127,117982,44465,92933,28509,23836,119677,47629,31648,127747,12521,78535,15963,6760,85584,13664,100990,68972,78604,102190,
                59127,15746,118291,120217,39499,49432,94054,60492,39483,35809,55416,12084,81194,58357,102410,40046,21976,35962,100357,44703,
                62087,124122,95603,27180,62478,52184,25921,110421,39373,85146,72111,31819,95788,61953,76842,108832,36112,10604,69295,108869,
                101914,93288,97007,62179,125327,103499,35400,51269,46508,91751,32265,21461,128109,128925,128016,128759,1482,3047,7294,5532,
                4589,33234,6153,9846,18664,1016,22586,10600,86508,58446,22257,8311,6204,98134,23152,48586,6802,11048,120919,12807,
                32851,2948,14340,60109,29539,25626,57885,77557,11719,33062,7817,8389,29390,22347,51733,49881,15643,74152,73459,54155,
                39549,62049,43869,119923,31013,52773,88739,16825,43393,115184,17660,117906,30175,87694,31792,38274,65889,83662,51217,117377,
                21776,60465,123645,101752,67336,41637,19859,90563,28833,115011,87036,24353,88489,25231,65423,52326,20484,111313,80188,107506,
                58714,27323,72038,51347,71879,121971,125190,76059,36131,109295,121738,54021,4194,26795,96883,16599,35573,125074,117320,13082,
                44060,89536,58032,92291,84135,79844,18347,56530,21924,47761,56862,65455,108138,67776,37013,127439,73259,114383,94886,123542,
                129156,129240,128017,128760,2052,550,7367,2499,3568,5530,11764,7172,5242,28010,1199,7763,17117,2128,75183,56955,
                18899,13376,21821,15375,89864,8641,18882,55382,29324,46584,52169,96175,32460,15020,13229,36085,11918,63817,39410,51648,
                35333,29438,83763,13232,74722,122366,29498,14152,11542,68651,71642,52726,123070,41239,57216,84067,77476,126614,18566,33763,
                53388,107440,9345,74117,50317,19139,21850,94525,76823,87920,113709,18807,17374,23651,68088,60689,45977,51754,123808,11916,
                27790,15880,42652,53234,61471,113838,77225,35679,84293,64344,108886,80849,105209,46305,82510,85916,16944,32795,16254,118773,
                116331,40245,72396,27808,47746,31642,126844,34529,71965,93746,64127,25107,119660,49504,43011,35262,106242,35351,37201,102711,
                61023,58963,86082,98280,62054,38831,67763,65117,129234,129247,128018,128761,54,3006,8295,4501,25759,3281,10923,8733,
                8860,2048,6892,3816,7353,19649,2215,6259,17192,56202,82657,10058,2124,119855,11489,33412,29764,81546,18387,28381,
                67094,85171,34654,47986,113081,43976,10441,112975,11389,48217,42915,26524,30287,2381,11036,9647,24348,9683,21747,20042,
                36128,23881,16755,38995,11712,98210,6669,24385,13781,113148,83644,32555,52402,57384,127326,30739,96741,95814,12693,31242,
                126174,109559,125912,24816,111512,74097,11655,24497,52786,104456,28960,93348,98469,53063,16479,86604,95808,86042,112316,107553,
                35863,83590,10154,120705,16823,21369,120327,88080,21075,90231,93833,60713,71898,91327,3940,124639,79244,90622,36012,104402,
                92936,100548,31125,49063,118985,16701,66014,107540,38021,124302,10333,65473,75382,49988,104045,63378,128948,128845,128019,128762,
                3530,6013,7391,3506,11130,4002,9838,27855,12663,51888,12005,43491,10634,22206,49015,21943,37235,9214,34971,3869,
                11863,2176,17980,115845,67633,31836,102615,77788,71703,19120,2914,2007,16473,69233,62258,63333,36331,97902,11694,18180,
                36757,125499,34859,110728,64009,8430,34051,43032,3879,45060,76720,81135,78069,66681,2834,27571,31405,31892,8611,67606,
                99124,5307,98196,73409,32083,101021,78336,107304,39640,36848,10890,51625,52553,101781,74008,103970,50587,123019,101653,119064,
                58883,104057,82586,26016,117995,37316,46154,59559,78881,118529,107989,42217,49216,29961,37442,64708,77608,92748,95852,18677,
                126728,56167,27752,103580,105360,112672,105008,32164,114460,119782,38388,89401,64150,23525,82787,57177,24132,58122,36487,35846,
                78453,114338,124360,26443,128852,128837,128020,128764,2727,5345,8472,10870,3469,19868,4275,5770,1143,30282,14739,67130,
                8490,29725,5726,13717,22157,2014,13002,5070,7649,51970,4698,14375,17642,21485,39020,90532,31239,38112,78114,75719,
                77983,62339,21353,18712,21484,2842,83889,29713,41447,14499,101729,85808,59524,19529,89277,4300,67948,125333,48926,32872,
                3535,45498,39256,16710,22293,24877,79153,84832,52028,16197,37108,94759,100576,102276,39107,75813,108768,44339,54086,17999,
                17343,80209,104807,25523,40986,21342,111075,80845,29388,35232,107739,33180,33780,73069,120321,75202,15647,70876,51986,52884,
                71431,33102,24549,76442,74656,88110,123381,76427,92239,110898,56114,65478,78501,126148,45618,39955,63510,76857,113427,77458,
                15433,125902,59414,65831,44617,62615,63018,103809,98325,71631,38866,65240,129113,129173,128021,128766,6352,1320,1687,8209,
                8012,10533,19907,6601,42306,17596,51781,7648,8245,9868,19419,15731,84923,1405,18538,41151,22340,27161,13423,72517,
                28534,100505,20633,5244,53079,20714,53206,79859,86851,22501,59219,40560,6401,33063,38204,3860,70104,13235,28061,114400,
                74935,25518,74789,104234,122134,94409,30193,124967,56280,9866,57777,7830,27450,21074,107887,96166,100330,17130,42135,44684,
                23960,71550,33206,62624,86933,65628,127085,30459,43110,69996,84130,28877,40876,40299,27881,113163,72217,61878,68053,113583,
                62928,64977,85831,72746,58460,57294,60258,84195,7935,13772,74486,71264,59631,59433,74992,32623,70042,82014,76037,86229,
                127160,33104,119485,118227,69134,77526,122586,24646,68526,76887,15541,108985,55357,85820,52299,91950,69795,66606,58784,51151,
                128900,129001,128022,128768,3214,4087,5420,467,4447,1278,21759,6556,19427,27815,14843,66384,7335,2472,20848,5523,
                17953,19504,2947,23982,7065,14448,81471,12943,22366,40564,71479,77134,29351,86453,10651,17518,92886,8888,54011,27006,
                22821,42416,48266,84459,39989,30887,87176,127994,25436,16477,99936,30372,53219,75051,105160,10711,60669,94192,51007,56480,
                15256,13688,67382,108019,19167,72722,50544,26010,61868,11511,31458,96176,45157,43311,45680,10688,33945,103504,87463,51813,
                55960,106900,118618,54785,19148,93673,105048,121811,97454,112930,90191,86686,20828,23146,99147,35702,70937,78941,16634,82080,
                47744,68079,55925,9619,32091,23143,120483,115626,62841,82791,80485,84299,67180,50456,124279,82072,69180,19260,70871,16694,
                30665,69706,119428,26119,71932,109372,36350,87777,129043,129138,128023,128772,2116,277,23917,5263,6078,6762,10996,10346,
                24266,533,9700,14749,26913,1649,18358,90946,27484,38835,37629,12275,6541,4053,110236,21445,18857,4369,85954,54169,
                4865,38419,6137,57906,9608,19516,26128,19638,4667,27671,5644,54145,32074,45630,53311,56344,115650,6900,56184,44470,
                29593,11351,40536,51139,51279,2037,107003,81736,97399,84054,52145,21423,32589,53764,59672,46877,36183,66996,73510,31629,
                65176,106357,21482,84722,36467,53629,65403,69743,116650,2481,16129,33871,32716,28776,64529,30487,23533,93723,11363,14268,
                113701,96689,11501,55167,47626,95587,104673,96780,32747,113216,63498,34569,58624,82728,104633,51672,116288,80851,87686,76399,
                35019,45461,107438,126663,101584,23985,77371,28008,56599,79117,124448,120791,25598,42062,16399,77422,129065,128859,128024,128774,
                3107,51,2349,7768,3981,1764,13167,43360,15089,9194,3320,700,35088,14284,19575,42379,81129,11021,23959,2638,
                19393,69307,90423,2327,2754,69813,5851,81899,30110,2718,69344,17181,20552,17835,41174,71866,26388,10624,97770,23561,
                3446,97101,81933,15356,64846,118099,42192,33710,78756,36606,47012,43015,52114,108355,74341,125565,33118,66427,63806,30332,
                47423,71888,10024,120695,12336,110061,27005,64819,109484,74224,88545,26470,22875,104643,92013,109479,87754,103624,41305,30822,
                122227,16325,85330,36256,90498,56496,5127,31199,42744,67205,20349,26414,79456,100512,46009,56876,122450,103676,36631,113385,
                85617,38764,37620,85884,49398,39560,66611,79507,48701,26844,49048,69022,24152,102544,53445,38454,26616,34285,94331,7644,
                25838,65292,96938,127388,129224,128828,128025,128775,272,373,6558,12131,574,27091,8273,730,4904,27722,17078,31527,
                26773,5370,26928,32095,6603,41322,8807,6057,33176,19988,83084,18591,36557,40722,3341,8004,19572,39092,75136,93859,
                68242,14471,50095,72940,86957,67849,17598,32689,28394,63123,26740,30651,26354,43493,20876,118311,33942,85349,87232,106174,
                82519,22597,26993,15740,24490,67663,16183,50782,25328,24873,117154,78768,127386,87789,59547,25180,58975,8759,94824,82747,
                31663,47160,75800,33524,70881,10882,100810,35382,20899,32658,50101,77345,49389,71869,15517,36668,40083,49307,43724,77540,
                48199,57790,125716,44522,54920,36091,112419,43167,70746,68419,111560,26903,111872,82532,126345,13996,57851,21248,55865,48395,
                23051,63423,49453,50082,59458,107732,102784,44960,78138,75858,51262,89938,128144,129168,128026,128776,1949,5655,597,8412,
                2459,8603,37205,11359,22314,2835,11868,31215,18743,23217,34074,19037,10138,77109,1864,31187,4558,8743,56928,9477,
                1934,27607,48453,92107,10694,36991,8085,120812,34478,41796,46932,25327,46556,24166,115638,22104,22173,106374,15867,123823,
                3236,105168,97438,54718,25053,21662,101262,28104,22860,43410,43186,33157,58623,5233,60710,26762,20608,26302,49557,81971,
                96430,2977,29583,88377,20428,77559,15201,22388,48712,85213,70665,44977,51825,10635,38759,34250,76692,121186,107084,76991,
                41254,76513,113071,56973,41745,21845,66342,59396,54048,85186,68803,38370,41835,67083,35273,66444,39575,19493,64891,97156,
                101161,41880,69494,34615,14547,22193,89325,66336,36861,115364,96036,106759,27813,111832,38555,55606,97201,126091,41639,91359,
                128897,129141,128027,128777,2757,3711,11596,6857,6317,2783,8119,11625,7823,5639,1838,19888,14573,30387,19533,25744,
                17419,7451,10285,25819,18335,1003,35798,5142,25901,20586,14608,51767,21925,61915,40767,3966,26636,72102,19508,42378,
                65488,33599,87994,24809,2999,56185,32617,16645,3433,121809,112247,49279,72484,16733,47337,119308,47225,61666,64988,12484,
                45711,31019,31431,78062,61131,114910,104232,31447,43746,102655,32394,50653,9541,53298,76853,64163,31827,26597,10142,13871,
                21972,69093,69129,117541,112969,29903,29213,12257,25397,125626,75918,59324,121920,105563,9880,106718,19070,49656,48762,44938,
                53001,29317,90438,34834,119701,85937,90559,73444,56064,98685,21049,60330,107072,55669,51364,20048,73581,116099,23512,109821,
                67242,21792,40704,96728,121144,79313,32762,94201,129217,129091,128028,128778,1528,4786,1795,11640,5466,16582,17154,6844,
                2940,38937,38103,51099,6247,3018,5162,10965,9396,12099,77915,26081,33096,83696,48861,4061,49538,6265,42894,78139,
                31659,15032,29116,38594,39574,63408,41747,27461,66483,42860,31948,40758,55185,82144,9915,27517,118157,41783,39783,52234,
                62151,101198,46368,12292,64711,32715,69648,25522,54886,24305,21652,50055,99194,85281,52711,119887,32882,72383,73120,26820,
                77796,6994,3912,112360,31448,86528,29275,46849,76423,82327,36303,110817,101285,56527,107179,77296,78391,25304,12455,56793,
                15562,13490,121188,66622,56250,36403,20272,93093,50042,9435,42121,62309,104310,118615,98857,44833,25384,14638,66453,22413,
                112662,48966,71878,63901,20331,105965,115246,35500,26676,53670,100433,51992,82992,127148,42807,92337,129231,129010,128029,128779,
                90,1008,6651,1364,21812,6749,10689,6599,10654,15451,35236,26662,1408,16527,23259,3707,2222,34258,18356,39529,
                110366,22642,81856,40307,44082,15970,40812,10089,24300,10750,15364,40177,108292,95900,21057,5568,36928,19006,85903,31075,
                45636,58459,21611,12679,85529,59075,111038,84906,76093,26282,127205,6288,25114,78473,112770,43859,42317,54792,73709,10703,
                25543,13634,84789,78326,72322,63281,53287,24553,94227,54326,17687,120067,125667,124445,118540,21381,41259,48278,104085,18134,
                62765,99839,39782,9287,89180,93988,62703,23826,25192,110220,126770,94722,42077,103044,86805,46526,76950,114067,64023,74064,
                78845,89783,35954,6325,53035,120293,56900,27565,68464,93135,104495,96975,106737,27170,112044,29428,118716,100345,93137,63740,
                73402,13335,61755,33478,128999,129272,128031,128780,1801,5553,2334,5665,22343,1218,3989,13656,414,15093,14647,29311,
                17664,32610,3752,5460,14381,5214,28005,56538,23008,52521,16678,34195,3992,14997,42016,6495,41550,61688,67915,19686,
                45843,41314,17063,89154,38252,64351,62016,13194,34951,55096,27548,98632,7731,119907,56581,85211,2881,20398,21596,64050,
                62694,65761,108721,76893,30236,87734,35436,113541,71936,21854,21986,71265,61486,55170,44356,15024,97248,43177,68453,73481,
                13251,29818,60771,98832,7487,55108,87719,40154,122477,105856,40175,80171,96545,106254,22922,95472,99673,55513,78643,71571,
                66420,46345,20205,91441,47123,50090,39968,95177,122027,22733,13028,111601,56763,109111,96129,53261,39013,66132,71201,82172,
                125527,102281,85001,105391,114702,21492,44143,54738,122221,76750,113185,25684,129073,128117,128032,128781,264,21017,5140,3425,
                5474,6207,11336,4495,6526,16897,15135,106307,115194,48319,21913,46534,38961,22380,14001,32815,26234,34355,19998,3041,
                33307,60625,28855,11240,14006,41606,4423,51493,68467,39780,20521,70126,29188,92494,10575,4303,75521,7468,53406,67660,
                15899,37973,13175,90714,27622,45414,33534,11099,36626,30377,50777,48608,18674,21547,19887,40630,38868,111890,51119,17475,
                96690,8644,61670,67868,38307,29841,63737,22942,83604,36707,18126,20419,87148,101013,43514,53386,4878,26383,113334,14896,
                119133,35829,14367,24901,109620,75702,75649,79463,90951,32963,124653,65950,37034,65033,36689,78582,78145,105099,84236,82832,
                68939,64284,62406,108003,60561,38052,33592,98661,79331,53446,92719,118269,119033,116124,22410,92542,112062,124631,49300,74537,
                129150,128808,128033,128782,5030,2483,7892,6382,34868,33492,5769,8954,28678,61775,2391,10437,2196,37698,12477,16706,
                6596,18449,27658,4000,12581,15927,24313,37972,32634,42117,73622,19099,55243,54276,55560,70035,78061,2584,28141,25207,
                8762,35307,56819,73820,70298,16835,9974,65567,15642,113799,8094,11045,34689,7170,32201,40833,69099,46433,47404,115838,
                8456,102853,84521,36553,52578,47556,29127,39098,91355,58245,33109,93614,32546,46300,12948,14735,107855,73617,23406,75454,
                95018,59904,32437,17936,10560,62974,125841,65715,32104,32207,37771,33627,94451,6507,14090,51346,9231,117928,85123,77826,
                115155,67057,28900,18352,62761,125809,66557,26406,106044,31193,45734,59477,17292,103223,67762,116953,106112,117442,83946,76452,
                82827,124061,109390,79204,104409,82680,58516,121223,129158,128235,128035,128783,406,18222,3567,4665,15965,11026,29514,6266,
                35157,15031,13555,24703,44753,15191,4559,21634,6424,23005,67213,26095,23587,28711,12238,27472,3578,28434,4059,14095,
                6067,42039,16887,8901,90854,64886,59823,29254,31673,112461,37455,78924,15449,15665,60359,29105,43623,58107,60016,48864,
                13078,45806,50649,33177,70967,106131,49987,40950,92798,38749,86778,36585,73404,85643,9200,24719,86379,56306,11400,56686,
                74984,44131,30944,17914,71927,65384,47705,24940,55107,94760,34825,6435,92554,43835,38411,116181,24306,52069,90105,80989,
                55067,78054,66559,95594,114762,29001,19414,86540,76316,32500,99935,116077,89599,72320,118022,104378,57080,39280,13513,70888,
                51905,107170,116458,34746,42182,88113,64590,103953,79215,66293,20291,70350,22809,112408,73165,36097,128920,128372,128036,128785,
                936,5230,11620,3932,7926,4125,9391,22450,400,39375,10085,19369,12583,37881,21964,17956,9633,45850,6609,14122,
                6160,17298,8541,18491,5899,28445,73056,36321,11797,24556,14990,100587,17023,80872,14808,29383,35381,5018,32752,38403,
                6743,85734,44827,35394,17941,40079,19446,28807,70361,26091,27347,15295,125313,62735,95538,27738,24031,11165,116120,25453,
                93544,122200,75279,101204,96549,102745,123499,59397,73377,12384,105132,39137,79636,94650,46230,12133,14404,51310,87697,109141,
                97141,100655,119943,101331,26487,17325,91287,126396,42299,103734,26964,58803,15063,22412,68111,123170,105515,40824,98495,31501,
                68539,65140,40221,15949,86708,109690,45633,37156,51107,122673,31437,28844,43546,97748,46600,81642,82483,120188,83575,65923,
                26299,50928,111434,81465,129067,128540,128037,128787,3317,8411,15942,6431,29446,23256,38065,12558,3831,6085,3177,83872,
                25351,9508,7553,24332,18013,61803,22826,28295,29565,19836,27279,1497,32975,18208,13132,86064,5930,21097,100477,11290,
                9577,62854,30123,52010,16036,85444,76323,12389,109110,40499,25739,89370,8818,9019,25211,53239,10769,12953,71680,6083,
                31152,2046,39105,34656,106330,57961,6297,105298,31322,107729,94465,39808,122923,76497,42583,110154,52440,89525,23849,118605,
                54242,43346,84660,56095,27123,39327,105386,69181,27719,71407,37870,6825,68187,74947,97170,45030,71606,64442,115124,34498,
                100753,121775,17345,87993,10574,3665,14204,54356,86226,18000,89841,31369,38672,37617,112734,119829,39871,70988,68641,34382,
                61547,41833,93903,12526,76909,86471,61241,27920,39108,13829,63022,108091,129004,128307,128039,128788,2549,3085,2542,6073,
                9085,4843,22156,7288,14705,22794,14021,57505,23743,46988,2917,2854,32560,37428,5451,85692,23420,1446,25965,16997,
                54923,18360,16597,119694,9841,9171,36811,19302,29639,16588,85152,119392,62310,36787,41826,26208,53913,15303,59998,118318,
                5482,27521,9817,22106,8661,76769,28748,21849,5838,22373,47950,43927,100555,52592,18691,110378,17021,90843,21591,71108,
                87687,110609,85984,46730,53658,52559,30537,61037,35638,32708,96086,4248,125917,16581,42824,46351,18107,122909,9221,34593,
                16535,96278,119616,11171,41874,127396,42734,10380,40556,21100,104976,22943,40153,9043,43847,28419,53873,80875,96046,18079,
                61729,69389,26410,100585,32731,111060,5972,115084,81652,89397,74105,66198,119878,87008,65034,30064,97510,73786,55514,86010,
                128988,128836,128040,128789,504,5212,5172,317,15110,4776,9938,12601,5898,10816,12822,49665,23333,29538,38889,2074,
                7684,6737,47918,20811,23723,14299,620,66517,82332,37773,10005,6607,8442,53349,109934,41190,68850,47066,127929,12504,
                25725,10799,31045,22267,52518,21901,24761,16651,55163,103357,21975,27238,70133,54406,16675,28380,97344,20658,34269,34442,
                114498,55809,23432,66181,62019,6157,93894,10310,9569,66136,13405,17686,33790,54714,31066,94117,31088,108495,95592,34251,
                25311,103660,23346,121986,85811,58306,13191,89870,83316,122742,80950,72651,111590,12007,58595,206,71191,84652,21950,53550,
                24648,22655,72667,67781,58659,66551,55693,70786,59319,18199,16069,83765,82367,32962,29707,28546,20561,103009,74368,68625,
                57562,39465,70913,77798,51782,116312,125976,94057,128851,128831,128041,128790,78,541,4204,6340,8173,12031,19482,39354,
                6351,4762,28192,8371,18850,6909,9954,14181,26728,11976,17393,2933,55001,100396,45829,20090,70484,20744,43131,98260,
                11155,27353,48588,26339,26498,30841,105894,2582,108409,30837,57950,53549,10927,5378,34929,56059,56721,54691,15624,91809,
                33160,66213,43542,8415,107633,42350,31765,5449,18362,88719,66248,27501,92334,43706,114095,41054,59840,63293,56334,104667,
                67371,41855,4903,121880,33127,126150,18418,50970,40275,22707,70043,110452,109350,30644,106428,32320,105136,126595,31177,27589,
                27162,27996,26314,122932,23002,86996,46614,49147,45440,52979,43710,82866,79365,41129,112127,60532,30080,24578,14136,72557,
                63373,20709,125999,38480,107704,87384,63002,98203,35758,96884,98854,22392,24507,69245,33123,63183,128861,128230,128042,128792,
                52,1512,4712,11687,3565,7249,9266,5227,20203,6860,11527,21123,8071,10109,6168,21858,42050,25849,78807,44626,
                53937,18429,6919,3887,13833,8070,26577,88287,28583,72376,40623,78886,36999,14588,22348,19451,13523,38376,63242,40963,
                8758,41963,7535,80172,68596,25426,126662,117898,51913,23322,48121,23572,55788,80335,68755,58614,102131,49080,43348,41613,
                57968,112798,55034,17551,24613,28521,74018,53631,12290,26407,116297,59090,68812,87422,16859,19865,36641,32880,116515,78133,
                53254,28200,9110,41862,49555,96862,98069,22520,86301,39613,70437,61338,112670,101817,97113,41270,87976,85471,48151,126363,
                50708,80607,46452,67020,18102,91525,52985,103983,28068,50188,57860,86192,18909,121331,88090,68701,127540,97070,45056,62341,
                44413,66267,85651,43663,129149,128835,128043,128795,345,26495,2507,560,104124,12802,6089,8508,4854,3460,18528,17531,
                37433,10368,21675,8517,13721,26141,71368,28532,38748,7955,82007,2354,16415,5065,62583,14109,40029,20175,6689,52973,
                88964,32239,53299,28335,31484,19370,117822,57237,54627,52311,8166,37467,31164,36643,54961,50417,22575,64320,44646,69090,
                50168,50295,71922,53060,82587,29291,49424,8408,10288,41297,29178,60417,34007,54029,23293,57258,67794,79231,61339,55335,
                22418,48828,40400,12246,17718,101689,109882,38435,33686,35314,43017,97691,28188,86541,85059,62114,92615,65312,58995,72363,
                64483,14269,111027,30091,64612,107716,44578,11812,104656,61611,47755,78792,27300,8651,12474,86258,66765,93161,125786,96823,
                21829,127500,44341,78334,65333,26672,50340,39334,58820,124686,96264,31911,128944,128284,128044,128797,2041,4165,1839,8900,
                4658,16444,33883,16269,7549,4912,38138,10528,59206,17988,11185,23185,16145,21328,21085,1128,36539,13182,50532,32602,
                45390,22517,91925,37891,6984,23585,4942,34853,11950,5369,13493,18501,58196,115076,53359,54033,22950,31166,37989,81923,
                7038,29964,34038,61584,16589,37985,12148,81985,17617,100637,103721,11851,22704,17562,3891,20702,12251,30067,114013,100526,
                55115,83482,20948,55094,19914,124470,68716,23816,125773,63233,64577,87711,75765,32832,26747,119354,5845,110248,30205,102459,
                66036,22430,32226,41283,57684,90568,94503,89966,25445,101994,42040,82422,121088,34350,13422,84230,78777,75980,21919,127108,
                74143,66325,53662,117648,49305,77247,122539,123594,10133,35678,30264,46129,105879,71458,100401,127575,111883,97136,63713,120156,
                128914,128289,128045,128799,11181,6072,5277,1845,9676,1686,4944,37470,12283,23393,1399,21234,10527,4590,46086,27357,
                9914,20892,13872,14540,24194,46605,9378,12586,62358,79419,75717,14946,15777,46541,8246,102309,30799,23753,99789,59292,
                17802,122444,54599,59733,21590,93345,100283,28868,102501,8288,74087,35993,17121,107521,27643,94386,23557,28463,12226,90550,
                47554,92568,68339,27078,80547,78372,1363,7243,9941,69200,29945,46334,30570,20399,5995,58414,86914,55075,41480,31611,
                192,87550,17018,52614,42681,63953,16089,69084,77489,26321,27678,90747,69167,58599,16598,50665,73536,54183,28636,36945,
                90979,72608,32611,44446,38190,108309,31182,27736,116735,108844,65883,115134,88392,53103,61406,118931,104147,44886,53809,40189,
                26113,17803,83138,99737,32196,28994,120833,99081,129185,128834,128046,128804,2491,3859,4836,2845,16838,12888,28102,35655,
                10202,6864,17507,11502,15175,6713,11204,21378,28417,8112,10055,15217,21951,16270,41165,4829,5404,43219,65496,65223,
                18891,16939,9325,48070,104582,64916,27508,90421,62734,91572,31191,11895,49981,32675,25049,28968,82039,97102,91482,18947,
                102626,15013,13626,53358,51114,113379,105604,96080,50702,7088,70519,122323,16900,14517,104881,33504,110420,58645,15758,64796,
                123460,114854,37250,119879,12913,28905,17094,80795,124495,53192,41966,28783,18991,34903,95644,127081,67219,72218,67220,112148,
                51718,52168,62719,31770,20210,106376,53606,99636,22742,34344,41192,42094,91844,23613,28014,54137,20674,94454,112383,116141,
                76504,49440,71363,91736,120754,49836,110602,23210,85377,100497,79166,51478,101487,21316,13936,76962,129152,128262,128048,128813,
                2984,5183,3284,12678,5733,5057,13540,11911,601,8139,15382,15479,30861,52862,6457,16406,16712,24486,4506,63364,
                60329,61553,40317,38192,86639,47523,2351,15882,33975,25261,18198,30719,40294,126010,34894,37189,35042,99822,68408,101615,
                14794,110333,83589,61521,47876,78358,45154,25064,15389,25208,109304,108531,47215,41838,23577,36398,45334,12098,45965,87912,
                43494,48472,85300,51945,20134,9898,5423,117527,39888,120600,115401,113312,71776,67413,107927,16854,123749,127067,24930,105901,
                83507,31499,118600,47088,42609,103943,33927,104963,117385,40821,78420,21078,46840,19561,68859,35456,34495,75143,99573,216,
                72901,39725,115555,123417,63715,31777,122786,119713,111174,66588,8437,91027,122912,122249,32039,76267,43123,111091,67918,68110,
                112109,41124,109391,31485,128909,129263,128049,129267,2605,1129,5604,10931,17229,74185,3495,12325,19798,19466,27782,22938,
                18585,20490,10765,25603,21726,12093,23828,7254,50906,8086,10144,71952,7483,100866,21814,2134,61447,83192,22646,71231,
                75687,59887,56097,12163,106750,55714,5997,32511,18791,40955,74543,42230,2278,19009,26500,16110,8084,104711,9076,87031,
                77615,49272,31799,37595,98073,16938,123214,24369,99709,45626,23497,47238,5751,47150,112736,45410,87606,84401,78345,18969,
                49106,18305,48234,100213,90412,116000,100952,9175,112642,35742,10874,87236,123072,126270,86786,51156,101441,92194,26668,92004,
                46536,72814,92453,26990,29501,16852,103896,125528,36864,96318,48168,33726,101320,123073,86485,44384,80021,107674,40644,53791,
                47719,40370,11700,99905,37603,116179,98741,107954,102543,105676,44570,18760,129279,128511,128050,129268,4491,12123,1666,4824,
                651,8201,15400,3548,14060,8359,10173,34076,12564,1212,22527,8852,4871,19463,31343,57260,12368,28428,11069,55291,
                26145,16896,10504,9506,7600,31723,42034,94577,64178,20404,101977,31498,31928,100418,35588,88214,59121,58114,21191,8292,
                52634,4081,36228,25794,40492,6070,18547,104215,78397,29963,57931,19125,57399,23017,16367,19202,106270,37682,80165,3969,
                3389,84569,24716,48119,21379,113287,55059,58941,8691,17423,35935,39904,36744,74004,11321,10391,47425,64559,55454,26690,
                46656,68143,96846,80074,7290,36224,24094,21682,37149,19595,12906,34475,19594,103110,51356,41982,95975,46084,25163,113577,
                88550,16073,47760,11088,116346,15807,113639,67878,59063,36114,39344,28632,33499,66847,22121,51024,107134,46976,127596,108232,
                129008,128193,128051,129270,259,336,7027,5572,1149,2596,17157,897,3997,12722,15378,16625,22580,21467,24336,7615,
                26523,10872,10641,9288,27090,6707,42739,49967,11880,19350,43989,52636,70091,9027,26304,11352,28122,22424,15890,36065,
                52365,55271,2205,1061,23992,8544,27262,26239,3221,44461,26429,83878,41119,99416,55658,27862,39611,35063,28922,9792,
                47253,90844,37281,118094,23494,29631,93869,79341,120014,27026,9749,4864,112347,11595,96364,76030,108459,107731,48982,100972,
                97361,93630,20122,117917,127538,124392,8186,74737,59973,96271,32056,46748,83117,91688,73053,53657,55437,34480,90601,29699,
                68655,103596,37967,17568,31379,85488,112630,68353,124101,127802,41831,106534,91500,90855,58513,12413,67984,49591,119300,35905,
                25078,53344,110277,89996,114842,123488,37884,43304,129246,128501,128052,14,313,6723,12903,6980,9533,8158,24169,15737,
                99568,12905,20970,83351,70021,34388,14405,7762,2450,19612,17797,3760,8303,37830,21408,11695,77840,35044,32915,88634,
                11786,18497,80190,48034,28455,17930,91860,25074,66397,51157,13690,9698,17621,28055,1907,34875,90265,27807,21660,85737,
                41343,56534,76723,76021,89272,77060,26352,64314,94340,24898,19734,17330,110447,49379,32138,88868,51504,61247,28983,49321,
                44785,41217,37114,59008,21400,29082,42251,52138,74590,35490,50256,86654,107484,24668,107802,2931,52460,119527,8782,66761,
                26705,40461,123581,82772,93498,46993,56860,66405,82734,11582,55838,35302,96599,65753,116591,36912,3782,72711,75442,74317,
                54008,105184,42334,42709,84773,36545,103860,68831,53616,63725,85215,65407,105121,27122,47488,100465,129132,128095,128053,16,
                2170,9319,5516,36954,2662,6731,2866,1267,11602,22070,23478,16919,8369,10900,88251,41471,18951,6759,41663,25695,
                20830,59915,7019,14898,46335,26253,11609,22979,91221,92687,21133,33749,14596,122357,19231,46011,20891,6885,58748,2807,
                23294,40321,24156,54233,15317,27988,75531,29280,92604,56113,25097,19001,63538,24750,65937,23976,11294,110167,6500,71295,
                11475,33523,11808,42784,97164,22492,22138,28500,2778,4840,53716,19104,68243,84052,88128,43447,49782,24756,28218,61462,
                58588,97486,127462,7289,124112,59485,121532,40425,19162,50159,18923,71395,29587,47292,27127,91415,28533,70167,103615,105179,
                61195,81843,113052,125126,21375,15521,37944,116255,3904,68962,22403,90744,40054,31961,117926,96171,111273,31004,86277,59370,
                31818,49537,119348,52851,128987,128595,128054,28,837,2188,9181,13672,6671,6156,2133,5958,12025,16408,16046,21793,
                1470,1138,11264,4746,17636,3239,13023,25361,125091,712,32525,60676,47709,10957,14151,91452,122756,13622,74641,15492,
                5160,104917,27370,33113,25964,28504,14963,26921,51268,14150,36341,45934,30150,5350,76264,24708,21261,99154,26751,100804,
                83144,101707,66449,63314,18388,85985,52582,66295,7922,5156,31869,11037,57373,61346,40329,72900,38850,116776,30548,116755,
                73122,23291,120885,79668,45839,61470,43470,11835,34452,9471,108739,80985,46260,103536,69624,48748,15088,22830,61446,57507,
                89363,47751,37764,93043,29576,76911,93140,67774,35136,95667,82495,66106,13149,29506,45868,115791,42084,39346,27879,24467,
                117498,88696,57137,77490,65988,112348,88974,70179,117409,27014,20449,38105,129219,128344,128055,223,494,11202,648,9220,
                21994,19469,42499,7634,39647,7201,927,17808,14101,18614,992,958,5560,23287,11197,51737,5200,35062,37600,4736,
                9205,13424,125633,33913,5108,125699,2819,58128,58325,7895,24342,23747,8948,41163,56468,23246,54249,17510,44452,41605,
                36057,22012,101095,99628,24543,42367,77302,65788,86431,11975,25654,57464,22964,26637,77197,99113,13971,45165,10879,43142,
                77699,69269,59715,95175,16102,63485,41615,60687,22259,14321,71161,68558,68329,26079,98770,117138,50553,125000,33326,4461,
                116971,66359,26455,98895,30062,67813,26043,84227,60059,38015,24356,115862,53692,98477,43260,113718,43347,39938,87225,67797,
                119998,107695,73818,80492,59971,109133,110997,51638,23088,90219,90948,96252,49428,101072,48820,71349,78989,32364,44912,21583,
                129180,128647,128057,305,4123,6464,8825,4331,10562,5029,63775,1440,1940,13521,9329,69865,1567,44252,13577,10386,
                14075,6400,1159,18278,8202,61010,12685,19330,4687,20255,59132,42254,12589,49084,20922,25284,65332,67391,23138,34871,
                81123,5061,92640,19958,34267,15396,76001,53495,56227,43269,82050,15082,15302,107386,89860,29643,15708,60022,78436,23795,
                33276,53203,8335,15629,37055,91371,87520,23083,51532,14009,18042,96885,18535,22258,66286,72022,125294,93777,64188,66120,
                61438,20336,22833,10556,40482,67815,17187,49976,53732,108223,67212,73955,53635,64401,83203,70411,127392,119185,76375,60212,
                40004,57973,51994,117187,112390,86991,75890,48623,42017,85918,27936,83613,53638,91776,23241,118384,82425,98918,81341,36953,
                103764,81268,19031,32871,115892,33636,38058,124293,129129,128810,128058,270,53,4072,4813,10274,29102,7179,21537,7534,
                12983,21289,823,15060,10262,4807,19991,98742,39245,61899,10553,92086,57469,27835,18395,29607,125034,17869,53521,88301,
                72967,70243,27850,16531,58340,93005,29000,60870,10443,2995,57102,32705,77654,5853,8478,44269,64821,54387,78291,12341,
                68206,28045,104424,44787,24207,17794,101477,20386,79908,105027,15518,53617,25154,100973,27023,27108,127459,70866,41779,120682,
                84848,48792,10955,69034,93059,70263,12892,36602,70070,126714,78720,42543,66357,24818,28713,99680,94517,116599,6557,57175,
                26564,113004,104733,68556,82685,88655,91727,18608,52149,41262,34759,85477,86984,27656,107956,114992,91421,40787,57077,34109,
                51197,124128,97605,88557,105559,13983,102353,123323,57416,119646,99971,85329,86408,40197,59706,49464,128943,128658,128059,4,
                1999,1417,1425,12426,14473,11680,499,15739,9663,38398,16563,23145,41949,9079,6121,32120,23369,3402,22745,20762,
                43610,870,27778,5570,20416,21103,577,37995,22526,101927,7287,50109,25470,25571,44766,107367,55321,28507,26059,12285,
                16972,58620,70809,30262,76652,7426,86576,109368,6504,77758,67099,51376,31729,9777,15707,28168,19800,101621,42790,80316,
                45027,40187,21701,34005,39057,92449,97515,40973,93218,31092,27172,68848,26537,126098,40424,83042,44490,73574,123492,120140,
                52399,46682,32547,108713,120276,105205,59574,123245,44275,61566,95190,36988,81157,45866,45236,71772,34043,97859,42423,14932,
                66937,31015,34912,13478,116639,119235,43986,113056,100664,14918,62204,57710,103682,84249,60438,44467,121452,67256,91635,123001,
                42067,54833,61059,105992,129028,128803,128060,15,75,3016,3504,13104,8428,353,22037,9388,39428,7699,24754,10857,
                17928,12769,97925,13516,26607,60874,3432,19653,50594,4725,12209,8394,49778,14628,50908,10068,14325,10389,37857,56264,
                70418,15648,7283,16447,31593,99443,88338,108639,31439,36220,62098,66376,38527,99584,97928,74919,9224,35060,13368,12473,
                16691,31804,114555,26971,67277,6945,33616,64170,25763,113310,15943,106746,31573,43853,75243,98362,91867,12958,5556,60382,
                45280,110083,21698,70827,25491,50715,15763,78872,54967,117207,120969,9604,27282,116290,85118,78117,76446,72387,23443,113331,
                18770,95535,79455,44211,19258,45424,58213,102894,78384,105458,40309,108348,60926,107696,125832,109009,51367,89379,70899,102796,
                117163,56369,39463,109726,18688,62338,61246,64504,33348,69704,123866,65043,128994,128830,128063,19,387,17168,2822,19657,
                7755,633,1374,20366,19308,16801,10751,47581,7306,57292,30230,32668,19194,2913,30050,22199,48400,73621,7795,14285,
                7445,3742,45559,62621,118992,40344,26527,10921,17814,43505,36617,21200,64287,15037,26974,24819,95694,52103,36686,6312,
                24826,36767,31684,125680,35114,52163,68292,18001,19398,4391,61311,39608,18910,47498,43539,52391,76608,45362,81014,8436,
                57259,42123,56619,20965,29524,100349,35916,71803,26424,5580,46318,11031,67367,51204,115333,29282,22316,88368,84891,112839,
                69950,93173,57203,94476,76588,56628,66620,57280,30687,32314,62164,55292,122197,107908,103962,19560,120774,5690,76828,98722,
                28826,100376,107097,51244,105098,54847,97061,27396,112840,54046,20281,91504,86283,4402,95673,65109,109938,42113,30880,122572,
                129204,128110,128065,29,2372,2355,6740,3916,3431,15012,26490,6262,28801,2737,46868,20091,8519,26909,33938,104978,
                94506,90574,23766,9520,25907,12471,48130,59466,94146,24980,63133,29345,27104,32640,78971,25444,116060,10060,28190,3540,
                96835,35392,75812,9826,55049,60227,113716,9834,26090,70802,61777,123860,3662,4489,100370,20703,43040,18056,17682,87681,
                28761,96586,13524,7896,50320,61093,55284,22529,120757,13363,63529,70592,99622,74591,9892,90605,64722,53777,20804,19478,
                16191,83521,78673,20022,25111,23279,32653,45067,62666,67395,74556,56726,122336,82319,42953,47628,52178,99707,72158,83339,
                45737,37373,113487,14624,62240,69420,56002,115666,110158,47848,31348,78284,89698,50758,47885,93296,54500,103390,101510,55411,
                103139,82275,88472,127366,99553,89194,88560,43340,129213,128205,128066,66,2501,13256,315,18015,3663,2137,1632,5635,
                20742,10937,977,77199,2907,32064,23695,14728,8027,5996,40869,35472,20295,68898,23991,40178,8640,28225,10734,57281,
                41131,91554,48658,74181,41864,20647,63497,34287,7612,43815,4699,40565,54700,32363,77736,34077,56254,119165,5341,27848,
                64826,114513,5921,23194,69784,45698,51241,58373,113025,80398,55121,93490,8847,23832,23947,31225,88092,33570,56891,30942,
                107717,114247,23335,45673,121229,97217,60128,4060,102429,22980,94696,55154,112191,74784,30443,120348,22277,40462,5588,20929,
                35576,17069,13326,8019,30507,67196,44436,126969,66554,19622,118698,94827,84792,17832,59088,35068,18683,15592,17049,81892,
                80214,32310,33791,37915,78131,39912,22889,66719,51124,69989,82814,53307,36909,60974,57839,217,129195,128089,128074,260,
                1897,1894,9549,7739,3314,2201,8224,65466,22306,1514,12765,35956,7584,12577,1619,11693,32053,1065,46081,27452,
                13843,16850,18481,56342,6191,56351,16808,91331,3004,51506,5952,7398,19987,22453,62293,15417,31561,13839,60767,72074,
                44158,60001,111013,32241,74690,12793,36130,5232,21794,29831,27443,19275,118843,58694,11387,18306,32449,30210,40527,8450,
                48062,16627,29199,85358,87107,38389,50322,98929,125026,101491,26755,76227,15502,28627,111574,20030,116388,50157,51198,16416,
                18349,38858,7719,122710,125191,49042,20182,49567,120047,54038,12000,105823,84992,72240,24978,27770,26816,81235,41978,34361,
                100953,30747,108036,112084,127788,57847,55731,52544,75377,98092,55959,103992,44524,36075,26835,52281,55227,116982,21912,86180,
                90321,89006,43730,34652,128954,128116,128076,295,50,1970,3844,4690,645,7231,4437,19858,15361,901,14295,17528,
                19066,4120,114593,8945,17937,48188,12326,26207,38690,45135,11298,27816,17089,26274,23704,64383,64882,25494,5928,20774,
                17371,55013,31757,45653,28753,21896,103609,1594,67400,46492,26912,17569,9202,21209,39030,39869,85246,5166,71013,34520,
                28279,22360,17445,52156,15244,68873,43582,4717,8433,47413,13631,7084,11984,25302,114682,10947,6393,18284,87355,96412,
                72046,54217,116737,64647,87636,56536,106692,74528,56307,23574,118572,121424,22017,64721,81007,67310,83989,126561,49536,66748,
                73318,28209,24273,92230,12469,41738,54911,57316,86755,121989,96985,110137,107219,43836,67738,48546,67329,92350,35100,87114,
                90496,39123,89761,53815,24255,32034,46069,105826,62900,127950,85000,42507,129026,128168,128083,20,881,791,4067,9548,
                5270,7257,13088,12721,21416,7163,28483,33183,2288,27392,9146,24307,8219,17577,110313,18753,11025,13137,41487,47713,
                29882,12179,5705,59238,34812,26714,11657,33438,6279,55831,22461,84628,37666,50360,3521,15157,14646,36830,13138,36244,
                93915,42335,2594,42720,20389,25209,75273,66129,72414,13945,102996,71925,11943,124929,69608,46234,70555,17935,11230,67217,
                116720,27891,28237,40591,33112,31044,26217,121559,112637,32271,69560,4348,23003,6257,40523,71206,125311,59432,121795,29690,
                40914,20637,7532,6910,60763,15067,61845,116539,26908,30689,29465,24180,11667,89687,102523,68250,121010,63420,36161,24933,
                35457,23402,114372,52285,104928,9788,14850,32001,98410,85857,112256,59530,20866,86484,84277,34524,91152,114189,82922,69690,
                128968,128139,128084,11,2408,6781,5351,16803,6683,1875,401,10815,10908,922,66894,10543,52504,83127,38701,3234,
                15676,23785,62842,114887,12419,17491,100540,17072,27728,55003,8723,25628,35426,12027,47814,12633,60027,5519,17009,43658,
                36782,7796,12756,25242,78884,58374,75591,33472,32945,95648,20789,14881,51728,5015,69207,121162,3970,38725,44096,95891,
                7753,56685,118162,40067,25442,76052,34422,48994,60785,79146,75292,26509,95500,120234,40082,64445,40668,26521,33861,49396,
                88196,89378,70246,23004,32159,100088,62077,69102,34019,83688,58886,12887,105102,13369,85712,31518,127551,81469,120480,96578,
                91841,59100,117582,116906,88045,39277,93547,64553,82163,114277,125991,121935,19100,38328,66867,114316,71770,124079,56785,23998,
                112521,76345,102092,30609,89037,121766,40724,40060,129061,128814,128085,344,1718,5004,1225,15090,3756,12625,4047,12808,
                2565,14568,50390,96559,24625,21684,22327,42223,41761,24925,12230,7286,36036,81860,47545,18085,55350,56169,72719,6307,
                18151,16583,16163,51796,17279,66390,36902,22785,59610,2340,29722,53325,18558,38084,67161,29073,119098,82461,27385,55921,
                36791,102491,121353,59626,100185,42458,7905,30195,20553,9280,34757,45693,7197,30528,49813,15352,49009,79000,49684,25166,
                9739,45945,22589,81064,21011,103941,61237,51256,99338,119886,67777,65597,7151,50129,30157,4278,114096,94798,11977,36964,
                109430,67656,39807,43741,44481,86908,23438,19776,26425,51343,11392,86376,17691,66759,43681,59233,118407,73371,110412,94714,
                53733,103011,70000,124704,8967,75914,91538,24195,113369,86497,107240,104229,47983,40393,92717,38118,129215,128598,128086,343,
                40,8804,12122,6744,6069,8806,5957,25324,7697,2307,20966,45473,17153,9559,100959,16299,80106,90562,10558,9971,
                7954,60871,4419,82491,31318,47886,18254,24011,96628,36442,58533,42470,5251,49860,99747,8118,56616,63441,12758,5918,
                36213,7132,40919,8069,41369,40597,31581,35953,16863,44925,31845,5983,9631,17079,82498,100746,86020,74566,63006,25649,
                117268,82864,49224,1416,92127,11973,24739,120454,65987,69212,59905,114808,11902,64044,59995,65725,6794,32604,59615,28406,
                27854,42166,28278,22928,42184,47645,118343,16791,123666,79338,87013,22118,61747,14028,75391,36525,127322,15355,33759,61496,
                20378,19329,30543,50248,117032,36576,30154,66880,25083,127020,33658,30977,115077,95159,68074,69978,120928,45411,58158,30769,
                119899,103681,120756,63202,128953,128174,128088,294,2645,4939,5789,3628,7230,36280,52964,7798,3846,11729,19810,25309,
                16754,44495,46031,21154,42842,28435,37581,15818,43233,3339,16555,5647,25957,44585,45684,40026,25618,73660,61021,16520,
                72361,64042,85111,121719,28886,28326,6030,97598,74182,36031,73631,12165,25688,11173,1498,25152,13955,70379,24086,17251,
                40210,9818,64263,97568,1813,9344,43137,86726,18561,25778,21819,95885,56834,16648,91354,62323,118565,29775,32348,51375,
                11941,15331,110218,26496,123419,30863,66767,14800,114161,56466,57882,33485,41581,22477,64856,22245,15229,118376,58898,98776,
                42687,76959,44492,110872,54666,41022,111248,55670,46592,61029,48491,65108,64723,77688,62153,118970,20264,48664,98344,61806,
                27349,101439,53607,38540,116163,89715,26508,27410,61931,56510,46995,126102,129064,128773,128091,12,2173,434,7706,4011,
                465,2009,9271,23882,12826,3812,14724,16515,33943,21199,34659,15233,16450,12441,6397,13035,45183,60175,6379,100653,
                22246,18976,71499,7667,118237,15488,9705,43084,31352,9034,32128,26405,41144,40562,26357,55381,44138,12274,46494,24863,
                79714,50807,49451,44894,87386,24294,56484,90249,87692,97940,114165,123530,17388,15080,18163,4473,43896,15846,20492,16615,
                60083,58010,12687,20162,52493,69530,14113,44956,39851,102256,13486,37611,51061,56339,8263,2888,81247,39129,54579,5346,
                58270,36610,69695,96082,56099,81038,46630,42143,79980,35611,79267,37799,54056,19816,108382,99384,94942,52570,116828,39836,
                53991,110580,73847,19597,75550,68509,95962,22790,91096,92023,22350,17645,21380,114073,48438,60058,21938,67239,31568,100949,
                128912,128614,128093,362,10087,4911,3524,11550,7472,2397,12573,27883,7727,13732,9616,19233,3471,41732,49360,42468,
                3675,5413,9687,21848,43872,4623,29191,36237,11050,124732,86004,32402,43506,37361,53494,44631,33678,3421,45889,42451,
                31858,16860,7843,27864,68021,96723,68546,108692,61017,15995,31863,54012,90182,32036,99335,16958,89983,47593,12719,26756,
                16537,43416,34460,68029,56509,86952,11748,13939,36371,87846,62159,95624,63988,42314,95738,53221,57809,70750,13000,87183,
                37839,73557,46820,87792,100023,91984,123222,76865,72480,103977,103181,70510,15626,72542,76344,56677,12507,54485,61026,56374,
                9695,20781,111869,99972,88378,39538,19630,24474,86395,112079,41697,50590,109261,94791,29168,32431,92835,92177,76212,59981,
                31694,109258,51265,38614,75761,83408,26882,39537,129222,128182,128099,10,3354,3706,11755,6428,534,11630,22324,6954,
                10656,7815,5039,19662,10485,17608,15575,14354,15832,8755,18520,3865,26765,68779,46732,15411,14676,34334,35854,4202,
                21176,18050,19717,74916,104953,1575,75863,9236,52766,8914,77008,27203,35594,14482,71377,58948,9100,61800,72580,17346,
                51303,16235,58616,16773,14688,10311,34054,123242,85214,41723,54084,110021,110325,92961,41019,16865,96342,92801,72756,36566,
                25187,125101,35791,30023,83844,76827,47890,79092,103199,15247,96626,33309,47951,16880,92822,125973,14812,107860,46728,72755,
                81609,39259,112142,113203,5086,51237,79248,41699,44267,71766,15823,94829,59410,100561,74024,65460,33777,80592,64402,79631,
                102197,46927,20979,63093,98745,52030,95017,80498,114736,31578,98964,92949,95244,14757,80614,25395,128885,128449,128100,33,
                2656,6276,3103,6761,7900,29851,22466,17911,77968,6734,6917,23228,10745,34011,38318,21219,19204,4777,14956,57589,
                32530,2104,13459,101323,16143,28053,47102,18487,33181,70404,24911,61197,30006,3472,63501,50359,11248,16493,91814,56560,
                50125,20575,64992,16869,41839,16592,11665,76269,67084,100125,7943,17198,115837,41429,103056,15618,78781,84238,83188,39442,
                73672,70257,83367,120952,10620,89336,98151,53510,16894,42797,95543,16560,17798,61243,23489,9249,19947,114164,75353,120471,
                22186,74855,120042,62591,2465,46002,78554,90236,11303,19702,61733,110468,31062,30304,53690,115004,27085,122003,59782,41541,
                43101,49438,44365,16677,34094,101763,59550,56659,97901,70618,90330,107128,36153,101471,68930,96551,16329,109473,82833,19922,
                27069,79380,126475,110036,128915,128481,128103,21,282,3022,14360,6271,11309,8571,33591,105080,10919,45372,23012,6422,
                22451,17923,30259,4560,46124,18456,8314,32456,2884,33751,4353,29772,34915,2868,40794,21895,63757,13233,25454,54382,
                61323,84664,30422,50957,43839,38962,53229,124752,29357,14922,36320,77532,14657,8626,7797,84721,89609,19173,82066,17420,
                68118,18798,28367,61705,43740,43180,17026,16175,46875,19563,33564,51607,42264,101145,30488,50000,38045,54064,29024,21604,
                71635,9556,97644,67320,103694,124015,28433,51964,13810,112308,121152,102325,37562,56413,31234,98394,125627,74627,108541,92983,
                71822,44437,38524,126366,29239,29954,68964,104193,38364,92348,50373,83586,40301,10019,108902,29129,36193,49508,23314,101263,
                35887,34855,51725,88288,82783,83933,124629,106665,53319,97338,61828,126505,129175,128769,128104,418,3157,4109,4216,5901,
                89136,16453,6757,5750,15205,7505,24652,9409,1829,8619,6041,16421,20845,20530,16087,75304,3901,26631,5219,119784,
                14430,11610,59768,25769,7886,109544,2373,20818,15143,120158,78298,15407,68782,75153,46811,1271,108729,15607,4315,31788,
                43046,11564,42957,37790,55487,44927,87589,60208,90048,66317,39593,23075,18211,78360,125668,56239,106810,4635,65027,47298,
                120988,26811,110233,54052,124337,15354,58964,85502,48752,125234,49830,19797,108307,8924,27832,37003,33150,29328,124123,107587,
                73965,76534,61962,23389,81744,118781,71433,40730,28262,121694,37894,121262,25546,32775,43618,34577,47462,109478,72598,31930,
                66825,41814,87159,84021,96245,68913,33451,111933,23727,82004,24853,16262,65861,31035,48955,38705,84243,115057,119381,60972,
                129038,128087,128111,22,3955,3967,5148,65304,17162,7551,28402,20268,3653,14239,35480,10097,13874,19248,45075,7915,
                18953,1639,40806,73498,10690,1089,46762,51381,1908,13837,21182,29379,54455,121239,2322,49962,31676,49742,55025,32548,
                54291,20456,20076,46291,91659,113959,22612,50161,7884,15412,83885,29218,86175,29470,73065,60150,94700,51818,52945,17004,
                15076,76737,125772,67394,102591,6777,34247,63076,33072,50226,73824,126000,83715,30423,119565,15409,37887,11372,26822,19736,
                127726,84356,111774,17248,21411,10178,116572,12619,92636,86498,56118,116710,114371,27636,110510,106505,58412,126385,85098,78809,
                50220,36050,113010,92977,114474,62379,43632,59231,94482,17444,39339,43971,46579,81701,117525,55053,68534,109235,18604,112562,
                89467,71428,117931,49179,76096,52026,92131,86595,128929,128160,128114,438,1179,7039,1761,8568,13213,5455,9602,1668,
                18320,21587,58182,3783,4724,15053,5380,25498,45117,7825,3635,14955,30380,36741,13330,23451,31159,88543,18834,9475,
                18952,36558,25038,24529,7321,18748,7190,13768,93294,88944,20073,29392,14595,14551,32206,92059,73934,9111,92113,56347,
                77993,4847,81297,117434,86231,83772,86698,24464,31504,31814,40865,51239,70992,14352,40292,101990,66657,6339,30196,36226,
                30319,87578,30931,114604,40143,105181,104089,68752,24088,51207,19618,43417,37383,32876,24192,78460,35906,87741,74715,122202,
                91909,55764,103873,11376,85601,21446,86653,58177,30655,27904,13215,123010,21374,41675,101780,29258,20334,80612,99434,116480,
                127770,23953,50164,18376,34758,71447,74817,49463,23666,89770,121124,20294,33905,55118,102727,114559,128618,129264,128122,18,
                3189,1047,11396,3278,456,11859,8540,7203,49862,22960,4411,17847,42801,23205,2552,6484,42830,12386,23189,7622,
                4388,38581,30060,32042,72818,4161,3587,84280,8309,12218,98924,16640,34723,19496,4408,8589,33200,57879,7217,74659,
                58105,44117,45631,63857,71330,57991,15795,28860,60729,64177,57121,55518,11568,13637,58691,34997,114759,27191,90527,64532,
                109792,101691,44259,89215,17170,25071,103165,70641,99188,109701,59480,25575,99580,87639,39240,65233,15108,82564,85647,50936,
                86385,104260,19196,90335,28259,58299,9703,36222,117841,70389,57644,69426,65029,58410,61014,61259,45764,31607,88666,22800,
                98928,76211,96535,50698,125742,60948,126217,29089,52162,52648,65489,123548,39961,55264,20713,54136,27352,110864,117654,117683,
                95453,13674,25066,127362,129257,128805,128123,17,2019,6328,16893,21323,4496,5836,16975,1282,12829,12403,12533,17460,
                40051,13879,16494,18014,24868,37527,44307,84976,108068,2368,91608,22637,115534,31112,67493,17535,53743,5743,126540,6570,
                32536,35944,18269,37550,38291,11450,105351,4080,14058,82277,82993,22398,40397,79430,74268,97717,61348,18796,79156,97509,
                16382,48356,104376,65443,6377,14207,67519,43528,82487,109148,14408,113955,40337,84640,33281,12231,73031,25569,127630,28288,
                4708,19166,121577,33988,40831,118587,19780,55751,108558,15342,50059,35548,83249,94209,60077,52819,4808,62210,20635,25805,
                38340,32784,96159,68114,34418,36777,18469,32315,114711,106050,23970,54883,66158,106632,92897,58186,95705,23835,64450,29481,
                95123,22209,104845,40747,69752,115919,49412,77367,32044,94067,115301,67486,128956,128549,128125,369,1884,5095,8049,6321,
                27642,3069,3513,19927,6521,21603,33050,17889,19013,10260,24675,17677,26545,84165,15138,20361,15372,2870,31981,20072,
                4282,90625,23400,81536,67932,43725,38121,4471,69499,11401,72350,61261,18841,5564,86262,72875,50040,40828,18750,71483,
                19762,68966,114117,124879,94420,69094,25308,34647,14748,50606,35771,16079,76483,112355,25076,75826,32245,99525,11567,41926,
                97527,52618,102915,65299,114094,123763,25286,126632,75848,15519,94982,12724,11430,64141,35078,10412,72852,102019,45274,66534,
                111884,67773,43403,102472,13702,46197,43978,25206,91304,44991,102324,119579,82763,29659,60138,28064,93099,104518,51684,30517,
                75874,15910,19257,89544,28592,114865,118128,42493,69683,11117,76453,65880,64751,48174,67210,29109,90106,38596,26311,29255,
                129211,128824,128127,304,10796,3514,2121,8883,13030,2304,12747,3679,49417,2607,25631,5210,14055,16612,17565,28730,
                8939,10222,15976,20859,34725,16090,64006,24832,29894,50839,24196,22441,66930,25629,48542,90730,31970,60475,12992,36427,
                27574,59661,49897,30984,102608,17575,23733,35340,48858,11809,126583,42954,36424,63513,13499,27906,29804,5883,55354,87808,
                63411,49477,29627,52818,40957,88027,37767,18480,15508,49528,28906,17174,74420,36587,42574,62025,103028,14566,25516,33725,
                49682,54986,113267,87579,34678,106919,87689,122794,28917,96565,67576,31329,19464,16875,113073,58646,71779,21497,42101,105171,
                102120,91513,104316,26348,58154,62378,24121,35808,82639,63001,86873,29838,72291,123769,60982,105330,64432,20170,98743,83528,
                77130,101855,5596,90081,97076,121420,34845,76747,129056,128551,128128,23,16781,9217,2167,8068,4144,9949,11394,8104,
                9637,10576,27983,2265,14450,81662,16768,10095,20756,1721,4494,1194,70859,11531,25835,44422,88499,63517,9782,4805,
                25914,87372,13222,63424,57323,34214,9002,56478,27441,79655,8597,24517,7081,37181,53986,9077,12608,66205,45282,21451,
                13141,32736,31353,23236,80893,49815,5663,87413,13316,42554,57389,12054,116551,54515,32194,48057,127353,124317,97041,77064,
                25702,105624,17065,55048,111905,47582,95761,59831,50558,26968,33637,120495,88025,61725,20171,112193,24574,101147,58387,108065,
                80090,16470,81416,21542,119353,30408,63861,50903,50688,27152,19713,65357,117292,49136,44805,6008,118713,41753,62085,41330,
                52499,106962,60812,65502,57634,62747,87294,7204,84946,64369,51290,49204,101043,33752,93573,107209,129128,129269,128130,5,
                2906,18954,297,13583,4050,6543,7769,12954,20107,6834,1586,8981,38111,24550,15894,3251,38563,5837,15075,7223,
                84037,19475,69910,25160,17276,7579,6289,12369,6128,87387,111789,6109,94724,60644,92555,1854,95184,28148,14293,22991,
                13277,43159,58428,45311,20245,83686,21860,14234,66012,99732,5931,73978,17319,83738,43105,71205,42688,39451,62902,10800,
                37324,57508,51806,65629,87908,33809,26155,16286,120679,99202,21513,11575,59365,47486,1421,18385,69656,20244,53343,15892,
                75538,10827,65272,43004,101622,101101,9696,120523,15117,71118,57050,52396,50221,95739,27694,84847,51629,86412,102221,43898,
                75186,40996,109969,45974,94630,61946,103298,107073,17676,121755,103077,12312,84229,60393,69457,84473,61642,99627,19606,31374,
                82976,94072,16120,83549,129012,128839,128132,982,1256,2705,2655,9026,21886,5929,4930,16261,6988,12339,23560,1769,
                29402,13139,22268,35346,7330,71935,9988,25165,70965,50966,77150,43073,33331,36599,115259,17739,10353,6637,55736,18911,
                45469,35610,42743,24288,2639,53294,27037,74331,31626,85232,15663,54689,126071,49036,61464,77317,25332,9203,28341,24787,
                25750,75487,92356,50833,123113,8050,101790,53383,32163,6987,64354,63773,21073,47966,93274,91664,75917,53741,118915,83451,
                12432,50189,13278,10356,19411,58758,48714,6652,34592,94523,102995,96433,93521,55913,91278,59515,19311,99772,37178,27978,
                74860,79711,83385,16007,38943,68765,72738,27785,119268,39609,48860,53517,73488,49234,123175,115511,45539,102923,22998,17879,
                79646,40277,43646,84523,95099,86221,99397,62429,38011,52628,46461,86633,128959,128228,128133,469,2767,437,3420,8771,
                1679,12667,1791,2160,1922,2271,22572,15616,39801,8787,21466,33551,27821,16010,12188,5087,640,9469,61101,4336,
                1474,23537,41072,16311,31898,17037,34409,45099,10402,43419,100238,22497,102570,98343,36915,68694,55056,14747,90477,42710,
                33793,59269,86706,23719,32300,86165,2182,13041,62099,40018,55660,40477,122414,39496,107148,28745,12410,21183,78187,17788,
                127532,107346,21757,64381,14706,40582,78878,95268,41484,42102,104305,118806,92466,71648,34386,29211,57955,109298,110534,55599,
                64304,92448,62531,32563,76176,18082,101772,81779,41237,118673,55148,40888,127430,29770,118425,48539,30177,13627,117767,8670,
                32720,108421,73961,86002,50377,86961,83448,106410,74790,119022,61782,39803,39197,95346,13704,83464,101793,24874,106392,33996,
                129108,128068,128134,361,268,83,7956,7222,1633,9059,5973,13566,14653,19067,5083,20779,5717,7759,26404,2742,
                35498,28620,25303,22435,8367,10808,105509,23885,27618,76931,33730,74532,7042,2072,38479,124154,27631,4802,20599,13975,
                3732,23117,46930,78270,28586,100173,22170,74217,104426,74787,17659,108408,5385,35928,116870,42308,54062,117595,47735,62831,
                55665,96483,19095,37855,18398,64444,73381,31651,50675,25477,21859,102234,18895,30709,22429,51798,20382,24436,25615,116597,
                17040,48313,119528,89856,16352,119777,70075,27511,34031,47902,30226,25714,26933,6004,44085,48844,22585,48761,85928,49061,
                50976,48177,34321,35566,118449,26395,49085,74906,70863,71090,63863,48299,87827,29671,49242,119265,20690,44315,20537,33854,
                24685,89333,67994,24233,60611,96568,123936,112980,128997,128108,128135,396,6520,6470,3372,14233,28172,16115,350,4449,
                31210,30508,14308,83473,10021,1534,20920,9096,934,85735,21121,96407,54946,42955,10570,19941,67263,45464,48766,8637,
                57015,23670,3922,21606,7083,37916,42488,33788,42557,93776,115094,78607,39692,104550,34511,93801,28739,64669,97665,108973,
                19915,57985,5614,6237,27897,116627,28252,30143,66746,30733,45767,29415,19679,55379,102929,77507,17304,55723,88858,19487,
                7052,46119,27432,44204,99569,48616,60112,90609,75520,26632,27809,88505,37123,60154,70363,19945,80117,28510,40044,49378,
                22196,33536,64195,64948,21500,24619,37104,54811,48351,33015,96220,56769,112235,93616,93260,47916,113418,48150,29190,119683,
                46560,113963,57791,47743,62907,75219,118741,57423,107992,114351,90108,70506,82228,39218,66912,92456,128876,128497,128137,24,
                892,6948,6889,13738,11784,1201,25023,10403,6333,9708,11885,9624,60649,1229,17759,27235,80638,21973,14139,15141,
                21127,104914,15800,3167,51663,1430,6886,42558,7419,52066,15979,70886,23984,37844,83310,14266,103611,42537,9553,23736,
                41522,51598,28349,24514,88663,9052,11005,27885,46828,19851,66148,90510,63735,15421,33288,100827,13602,108365,54035,14846,
                9504,37551,53634,12235,26969,75525,112067,101837,70248,86837,28368,108967,104548,54259,94613,25178,11420,51117,109619,85785,
                115154,67822,52731,58822,100226,71527,96114,74112,78503,56071,125353,98667,58957,68277,117410,56702,83107,26568,109742,92666,
                89365,28113,36555,27147,81026,52016,38402,120980,29581,108038,74664,79295,105685,72678,81335,15908,123547,73623,114179,32981,
                89650,80131,72251,77783,128989,128152,128138,377,7855,14114,2455,12560,8826,21818,699,2101,17905,9257,9842,12784,
                5304,24798,38939,1677,60186,29322,13176,33440,18898,18575,9348,15981,16150,22153,115331,3253,36324,57612,95965,59180,
                11932,32129,19840,118967,15886,35815,23283,44832,100620,124515,116473,108918,16026,104715,71007,29808,68234,15489,75155,69170,
                100237,57002,102864,78724,76930,81187,48171,7442,92523,35080,33148,32076,98625,63189,77891,55428,74880,28415,23330,55356,
                7424,76829,65162,73656,122737,86513,79010,126104,115973,82985,71221,117306,68483,88789,119314,123246,10875,41642,28091,67768,
                6908,127981,33920,99863,42220,111498,113999,53912,61118,19021,34174,80958,96521,61398,122708,117783,74881,72775,116810,90494,
                103965,79035,121657,46381,39954,43760,32261,73587,127943,76658,71966,49057,128923,128494,128148,554,4521,45,8007,6434,
                10764,10828,10151,18390,13900,5974,28818,9594,6706,6193,12552,14243,20422,35198,22832,6311,13471,2419,33675,20231,
                12987,975,31627,10554,33987,5736,27245,61914,46681,23249,1665,34290,17845,91910,4839,82096,57983,27054,30642,14393,
                65584,39532,32956,6848,55927,22684,119393,86294,62876,42565,2175,62266,11358,102838,8228,21959,5526,18904,96480,76438,
                47618,65509,57335,47120,57499,21841,58696,125588,35982,71112,37165,104414,68881,92112,74284,11751,67315,113147,107138,38277,
                36432,60207,105975,31762,52631,27041,80597,46615,93451,91019,68956,55676,11801,42122,62272,14575,55508,53891,107565,98532,
                84426,7034,38078,68284,20528,57841,61571,52433,45328,66230,93969,70568,51822,77858,86190,76048,36886,22313,42125,97276,
                129198,128585,128149,538,46,1155,5651,1628,7444,7721,11853,13453,9251,13818,8811,3937,25892,18625,23121,1643,
                15458,40862,20472,94085,8779,61636,42663,13651,24831,11039,3895,95542,2061,33784,4984,21114,83474,17406,66084,18745,
                22629,67665,34385,14570,66674,37879,97106,31699,11704,12961,18277,24020,38506,67940,20405,7529,21699,16664,39305,6499,
                22096,18118,13785,124310,107504,72494,90017,29449,37584,76149,104854,75892,38579,54135,39950,19377,27101,19789,82667,40325,
                47482,33754,64964,30643,54386,52229,55815,23690,60405,74332,91719,75023,35155,126309,78060,51289,91311,17104,23491,86774,
                95809,13012,94208,84055,121280,121338,86505,46568,70661,66796,122121,101576,65209,98656,72857,62465,87895,84890,109714,120281,
                91487,65558,16968,91562,88754,115847,27154,37598,128947,128722,128150,582,283,5165,13200,6704,521,26559,7199,5871,
                5790,50305,5426,1366,48836,20229,20982,12859,46911,11908,65226,46543,15034,51850,44241,16724,15475,17243,23134,56666,
                72895,60343,32032,47862,110478,3365,54339,30578,55009,34814,90547,36534,46319,31580,91090,29525,108486,6122,82302,101150,
                22552,9180,17877,33442,10914,5250,17149,44311,81264,58209,87124,49902,10354,101380,33643,15040,38885,94660,98467,9813,
                33842,28331,46871,40359,26681,37141,36613,123274,93368,75021,56444,56825,66094,102804,54195,27326,122253,100350,104952,88291,
                48315,48699,59690,8795,60543,51571,121788,59735,90404,115594,23336,73692,59883,57445,120166,37999,48458,64979,87191,105369,
                95109,50191,75309,124476,96009,18271,86399,123543,88910,14255,16085,93152,22385,94981,82283,82847,128873,128806,128151,262,
                5512,3287,4230,3575,7449,11315,20600,22897,13318,15350,71578,15383,6626,40109,1964,48973,20020,3119,9887,9882,
                2587,37248,21908,16932,28602,51902,78297,59125,1272,31605,19242,19849,26831,5712,23725,76740,78207,14602,13201,30047,
                21455,29450,48920,46723,75746,47025,30524,122135,35853,3238,64292,15220,30746,76370,26540,23165,68902,24992,55248,38230,
                60219,36132,86868,106501,60260,29635,123557,29849,15912,28103,31579,87428,70463,71622,59634,59783,85216,62976,101773,25270,
                71056,52183,30075,30847,64040,92944,61330,34726,23918,51427,109773,92517,24191,28588,64190,37224,80902,10832,209,112982,
                97964,61773,119852,107060,43906,117309,32171,88887,44076,103995,106026,29405,95189,24396,101424,33476,69869,36034,27635,50169,
                76173,38941,112923,46183,129199,128840,128153,201,3286,2123,9075,4637,4758,9571,520,2761,1591,1743,39493,12880,
                6440,34719,4924,50645,33576,9926,48776,46567,37126,47156,21635,93631,22784,95987,101488,1566,75196,33367,16915,9363,
                8187,7239,28624,62422,12215,25923,31121,36121,108907,14982,24080,88366,10546,4748,60045,110198,19175,87392,89491,29666,
                127014,44849,27659,49627,102988,45728,91107,66733,13306,11641,59780,110717,45556,77385,39192,51772,94074,52498,98983,92470,
                11201,97771,37262,10446,62191,42359,73545,72873,124656,44333,85662,79990,86416,22046,109494,119408,78828,75182,111583,98813,
                67581,8466,82161,30183,39983,110538,119405,117203,127644,73294,105925,67630,98567,67695,39921,127154,58843,34627,24112,40911,
                123048,44963,43857,34135,70918,20660,33255,109132,70274,74480,89902,40751,129051,128672,128154,65,1204,12603,939,399,
                7723,1933,22515,5033,14993,21390,11476,49439,20319,14484,9176,37196,17255,6000,28949,28258,29389,42191,28292,5620,
                31882,60578,22479,70119,5312,29483,60365,32309,10038,44116,50523,32721,10355,119505,37297,109937,8117,71971,80546,36025,
                6024,69391,125017,92706,70536,118711,34203,110078,29403,33382,23669,20396,28280,42505,27114,10723,37010,66334,29334,96856,
                38806,88452,39590,91293,36118,37838,12949,42573,112539,12456,15542,122549,93206,52422,56840,43820,120694,45066,44558,47771,
                30113,77278,77186,27135,63168,124648,88443,45235,19247,11114,50187,13815,99360,117058,97068,29540,49577,72476,63690,51810,
                100037,76203,26611,20657,109096,56711,23128,77770,109204,107923,114136,65269,52994,41210,53574,53395,70875,67074,36218,75503,
                128967,128245,128155,3,610,463,6304,6380,4914,7736,583,9466,7013,17249,54835,18314,1458,14940,23199,12856,
                30928,14827,26096,19457,34688,48978,13272,25540,53293,27257,25762,3363,4893,6369,6936,41671,6132,22984,60739,39014,
                66353,50126,101921,79899,31742,106657,44618,17950,79012,37187,38391,48335,90004,5416,62552,82372,21063,73115,91405,13508,
                83757,73257,29019,37866,127661,122388,113685,10479,70740,90624,100457,72067,73315,15377,64396,63432,53479,16544,36294,101966,
                34916,27429,126723,54991,35707,67760,105590,87830,44423,68450,92272,73361,66050,124124,36770,126829,46918,61783,91435,96709,
                39636,87254,75529,63246,47358,36979,61607,59531,33557,63116,120724,34535,30750,73923,124933,34380,94468,89767,115817,88627,
                77844,89671,30755,113035,84927,28894,52640,47470,129166,128638,128157,9,3362,447,1217,11367,11147,31565,5539,6926,
                2324,15764,13712,24224,35261,41320,17070,20351,51175,54690,44479,14782,45181,18800,28556,42755,106130,31031,10316,11350,
                20933,8370,40391,9521,40475,34564,121000,47880,9072,47517,14686,54202,71432,89108,63964,33745,32545,25428,106859,107168,
                29503,28822,10823,59507,78502,14811,28405,97262,90691,28890,21803,20925,23124,70061,127474,25473,68176,18051,9295,111697,
                70751,52346,82417,92457,34977,24576,50569,47559,117889,122322,35777,9189,75832,92851,31956,82136,109565,42521,33773,48333,
                82900,103836,77311,65818,37336,125442,4516,68584,27932,51724,115913,91966,27072,34249,105045,20221,22437,69445,121568,97028,
                90293,48209,96353,30477,119048,26718,97056,26452,102340,31198,96738,87854,75436,93085,94736,72609,129179,128669,128158,25,
                2953,55,263,20102,14959,948,19360,13694,15986,18657,23040,32520,71505,4628,3428,50098,100916,5167,52937,3871,
                44701,9665,51353,4475,26248,95150,28409,1306,72575,71696,41089,26864,5175,98594,35424,19259,44449,6148,70718,87288,
                30556,53091,59860,86043,65457,69437,39864,65875,20448,76638,29815,123287,46558,94748,103790,82623,104107,36405,13655,8612,
                91795,14318,54243,51689,107265,123889,75259,91998,25553,94936,54854,16484,52102,62723,82722,114025,97857,86339,101453,79198,
                13621,28515,53093,96788,31645,12795,89578,119218,120436,16758,58487,86932,77217,41319,105461,73085,26285,114862,91156,64239,
                110097,113239,54044,80640,20086,87623,122895,73754,55975,22995,41757,99883,81445,26715,28261,34253,107514,41009,64865,52709,
                104440,17547,49774,47574,129021,128224,128161,509,1529,3730,1856,6684,10609,6125,7413,21948,16454,11220,3709,47289,
                31262,35739,22470,17922,44227,22095,24455,25141,27424,86613,47624,10296,17120,24524,6388,32124,17280,19158,16244,21431,
                60373,39561,57498,8681,18400,3228,13192,89680,52508,71828,12805,2633,51189,6023,112226,48187,6309,84729,72948,13852,
                9680,117137,25846,50457,123791,15496,10611,77995,117842,102347,35562,25584,85730,66200,26292,19234,78864,127570,92371,56720,
                68793,105032,101667,37875,113529,22244,111147,13354,109753,16603,60323,57022,126167,69482,120225,40843,16177,59064,94338,99659,
                65564,109822,11611,70276,91026,110582,67061,57001,36760,105155,12314,93935,54351,42706,26585,98218,70480,89411,63252,69395,
                60201,83639,85654,53640,37402,113124,12081,98950,36134,71271,100459,103720,129183,128564,128162,339,1124,4608,12036,12675,
                20669,5686,5756,757,1843,22484,16907,18955,4788,22996,16236,15148,34105,20754,24351,121847,123510,29412,2667,88895,
                8638,70745,41333,31841,77977,38000,42529,16383,39491,65231,14805,88597,58536,48152,32949,37636,5861,92968,2320,31338,
                38645,33365,55184,53487,20012,99677,34686,46989,26980,85410,10863,40302,82099,70429,47179,43774,89634,20868,64564,31219,
                32619,27962,112591,19550,54873,24135,120287,61087,122164,51249,15305,90176,102904,72097,38539,32897,63090,48628,78415,78364,
                101088,112739,39827,56415,78071,96865,107185,28418,44008,105006,64496,121289,82517,51386,69392,6429,125204,97095,107382,51043,
                113757,52915,104757,46647,55957,19828,109655,65237,39769,39422,51277,11659,98109,42000,106222,47684,109062,124586,94516,88871,
                129053,128082,128169,412,273,9335,2154,655,3480,6131,3885,1101,41668,8682,2570,13769,15783,13090,13506,13636,
                13476,44529,17296,12387,16323,8324,120038,1317,26797,9884,79306,52490,7154,6357,56003,19548,24102,14135,3439,27140,
                13065,83177,69613,83224,102651,20184,60885,45740,40191,50193,43868,46359,33308,43487,96355,60617,15558,38222,7063,27993,
                11724,79702,12551,24931,5521,31899,27200,117438,122646,126304,75161,114053,42893,86447,9458,47763,85630,51748,43437,118996,
                23814,18394,70817,21621,25950,80793,14123,49467,44941,69028,76778,10534,34339,38526,45590,16969,116046,106776,83616,67366,
                61203,58701,113591,116235,25147,100504,18542,35240,89438,84656,119795,66693,52254,103210,30843,54360,22022,91889,30244,78330,
                88267,96612,84883,55076,80232,124839,33813,31935,128971,128809,128172,13,4694,7854,2929,356,10944,15673,632,14814,
                23913,31371,19107,7564,58897,16272,13635,11344,20980,11714,12696,6283,23275,36639,28036,40065,10342,32758,11381,67411,
                35803,68031,38035,9978,14807,88836,26266,52792,103572,36033,35635,21674,12881,10680,76106,86883,47972,117708,27417,4073,
                92031,26711,94512,21553,126633,38345,36774,80731,43821,18659,42608,26633,119498,62977,81629,84653,109199,12383,84838,21678,
                7968,94810,88318,121431,31748,2489,111937,38743,20395,47800,66726,36597,64337,109527,74261,19588,9731,31438,29283,106626,
                64556,17787,50333,72723,68758,7227,61265,24617,16306,57215,95487,10551,84254,72328,7246,123885,17338,59464,122626,59731,
                69919,53332,99256,86635,12821,58851,43691,66641,30798,73512,108183,78973,80781,116147,46983,40974,128942,128213,128173,666,
                957,2918,1400,9677,14700,3566,22105,12361,8346,12103,24573,1276,107510,59225,11292,1036,12582,498,18888,10207,
                4816,11742,44183,44628,9452,44000,43386,17237,13312,57570,53346,7278,1508,20646,95392,44972,22151,26924,12345,10904,
                48954,52287,92623,26674,56532,126149,116811,42001,80641,65101,73706,15930,40807,2571,59748,10683,6305,81391,32840,25458,
                13146,111082,17888,85237,40808,26727,124297,40633,45226,96600,15797,106639,81664,105112,90906,10418,105831,57645,87590,65341,
                32919,8982,113525,89259,34053,16341,66183,124965,57587,71708,50243,57451,94872,93366,113651,111361,86151,94061,17440,38083,
                76617,51440,12303,17465,53460,96014,45018,100632,17724,93383,8010,55748,72418,27799,38537,36904,56833,124913,34103,74828,
                49129,42826,28874,75194,128857,128194,128176,26,84,9709,13257,347,12570,6878,21258,12706,413,6824,4207,14661,
                69161,5211,57763,2127,5077,26793,14493,41380,28757,33213,121220,21267,53036,17370,66099,74459,28508,9786,18574,36552,
                102390,43726,29267,22507,41062,109984,9924,25635,56883,10086,37649,8922,66515,1578,56089,90770,126507,53515,18795,88052,
                21213,23045,43999,98063,36521,35567,21661,100869,125517,11887,13386,102861,13154,33039,32230,29509,93662,98746,32347,41758,
                56646,36822,86550,43654,15964,45430,12854,111742,78363,38200,88629,8315,78257,41986,51075,82934,115665,69204,25349,18382,
                31160,104038,57525,103733,110765,123480,13545,99843,107405,41075,71154,36949,102712,53624,101026,82741,75557,122250,118233,23411,
                46376,18060,94761,49923,124194,104448,60586,84568,121642,64326,24505,126682,129147,128503,128177,436,5045,6849,17363,3052,
                2722,38997,2471,4803,14012,5822,35467,41964,34104,8463,27295,30917,55427,35454,15684,9267,4983,9839,4234,21840,
                20346,35888,16160,10961,34975,12139,7058,74433,41091,9996,80964,27623,36943,71059,33265,36551,8828,21364,64561,14787,
                27143,31278,24116,110009,103942,69587,74210,26660,52210,65077,10268,65517,51183,31728,10506,26479,70741,57214,15230,106825,
                28281,27113,40600,34776,30933,46294,41808,27098,13214,77393,14929,16282,75873,67905,110037,26853,30106,64395,83854,35045,
                107009,73143,74288,49096,64071,43394,72799,25016,47533,52702,37101,101020,50475,60104,50766,79230,27066,100897,84732,118743,
                69883,54037,35449,105589,116684,35992,117463,70143,83767,44389,82023,75056,122344,82998,103329,116834,77033,90331,75942,117247,
                129078,128639,128184,94,3465,58,6361,12912,4910,395,13778,3508,6667,7322,5389,1452,10793,25985,21960,41793,
                52972,110439,43166,17341,35518,16985,12836,2497,25003,18409,46253,6591,45120,18661,50929,68083,29186,43383,18386,3106,
                8592,4490,115921,45330,26151,5306,21014,3068,79370,40510,36649,21999,21732,80970,123803,103761,53427,54266,55151,62844,
                51110,58650,96018,15208,39984,46642,45990,68606,102467,40114,17616,52057,35409,73903,71974,87518,64658,74289,15992,112014,
                26856,98848,86060,110213,64584,29363,78797,31685,3263,30490,43106,32426,8313,116793,38256,2637,125125,21707,50666,112594,
                25920,99080,107473,35964,22248,49621,46180,124213,32224,31240,68676,45055,69364,47453,51142,79597,31320,126183,39415,110373,
                64741,104465,112264,75229,78263,46362,45001,127135,128946,128328,128186,3608,1554,4888,3977,767,296,676,15392,55558,
                10175,2760,18786,19883,10988,7639,22863,6460,23417,4837,21412,29870,14347,49427,90203,19536,32453,36455,41338,47784,
                42372,21338,32168,15267,3748,18644,118802,60570,3223,54674,11121,53654,31857,34556,80516,69258,77019,20297,14668,11126,
                64513,31521,76942,55166,80036,33296,18132,83557,27803,66134,23370,38381,32543,54592,24544,34619,45344,94614,72243,61370,
                49697,69986,104751,67802,55007,5536,2938,65886,27275,65893,31746,59164,52141,88268,105796,59897,95684,31350,25189,32264,
                57338,33885,31360,60091,63117,77827,21304,112500,89388,45976,64666,34374,23325,63879,92401,40579,68917,102884,110341,46616,
                106255,61161,93983,97373,96192,42611,82009,21556,96531,29733,91951,30353,44160,51862,123603,108834,129157,128030,128187,513,
                2004,4063,7130,2677,9623,932,65452,1811,10232,7386,58408,14560,2117,47002,16208,43132,7502,47058,24206,17893,
                41486,59595,24037,28226,120352,75959,46954,54644,1751,49495,20193,49828,28364,27826,37341,41267,90998,23021,58018,17972,
                16280,17477,94820,31089,14129,85703,63402,46580,126170,30112,71387,51499,59441,124057,84262,85168,3468,75718,24379,18499,
                44968,53023,85987,7348,69292,75425,70105,94492,43964,113599,20179,68476,76290,118556,55152,79540,89385,76319,102862,7494,
                18070,51520,122466,8805,60995,24715,36642,53801,79618,41917,90380,123189,118039,6568,60355,24368,77431,81714,33789,63625,
                17202,38973,45897,24012,67396,72407,79565,26858,56888,53392,81213,99531,90388,116267,118736,93714,32174,100340,104459,48225,
                80444,3399,120107,57523,129203,128147,128189,734,3001,5854,6107,9651,14414,43359,15844,3825,11466,42169,19704,7530,
                30376,23296,13599,10906,15756,38920,25875,21250,4212,57331,110564,22000,57917,56745,13340,2332,13713,86644,38268,32188,
                112711,68101,31179,100845,87570,22796,58014,19553,6196,9897,33240,47867,98222,30996,55527,19635,23409,19759,84420,51873,
                47295,100217,56662,44648,34557,65432,18823,15335,62938,66113,97623,48882,16004,26832,43297,41354,78482,21599,92182,91519,
                95989,122257,98403,81139,65800,32208,54814,29946,89813,15993,60298,97596,67347,124262,71348,50879,110983,99926,27495,42951,
                115146,119181,116282,16385,81543,41748,108673,88147,42666,82604,81374,44271,96330,82001,51666,18836,34465,28011,84022,80938,
                124359,107982,39503,55618,81134,19091,119699,59950,85304,62862,90967,47356,128951,128469,128190,588,795,5238,1441,2162,
                5732,3749,16623,10643,1336,4374,31640,70994,15525,25827,1696,42803,2407,35133,21314,41223,30523,16003,26938,30471,
                54678,29571,32776,45480,4679,28185,113908,79831,16178,38254,30953,13238,8897,126635,3204,18639,89635,31038,3187,15703,
                19386,120326,35826,72896,37344,114253,6876,67864,8207,94783,105600,42478,94175,20596,74409,63028,26927,76132,12412,19899,
                37265,6943,108680,115525,41908,14391,111069,12772,67704,4906,84784,75027,69650,16023,82916,64939,14775,48977,106912,19919,
                59443,76784,122634,60368,111784,45475,17201,56882,104025,50992,24711,82164,28594,40924,32587,40149,79065,100424,56257,110673,
                106312,37793,16832,69296,44983,77375,39089,111508,51601,15582,82251,44257,44836,103316,34295,111470,54156,106673,14273,38461,
                129182,128165,128191,455,1141,3870,5281,8730,17519,15873,13966,11388,16463,5017,19372,10349,1896,31496,82505,23397,
                23680,7708,6649,5059,8721,24091,102601,16807,24991,26700,48650,114177,40684,27734,25686,23648,7920,20364,64145,25050,
                84425,111153,69015,25877,112883,125736,27002,91581,31082,24299,42924,9863,43092,46727,65184,12641,33232,5666,25222,125500,
                46938,15545,49298,25544,66190,76564,53269,51701,57106,46826,84427,100660,60722,99263,90645,71920,34694,18065,70019,63228,
                84462,54681,102117,115496,35733,60315,57202,63624,54464,44390,63992,100551,62112,45139,69001,57098,36047,68335,29854,9980,
                70088,71587,50583,37493,96050,82851,83511,18344,96522,47288,35960,35647,30391,9728,108622,64128,78733,48878,61692,27399,
                64955,63638,51938,49643,99377,39187,80994,71111,128975,128842,128195,290,3554,7897,2703,5637,7238,14707,34028,12554,
                10300,22551,8830,55038,4301,4600,48040,19669,39828,36541,2238,59360,20907,10941,36149,16570,28863,24459,126899,17667,
                7183,64376,30251,74531,116842,1459,13517,22758,17829,29689,27301,55165,56052,21109,107339,23820,19460,24817,17321,50939,
                48523,26840,11957,43983,52111,113122,124735,108275,55655,23888,60805,65569,125754,84278,119419,107803,80555,74982,90338,36089,
                32066,124086,29621,29619,51227,74844,29932,38298,95588,105703,12445,31026,72323,92264,122730,102670,26567,48944,34921,124955,
                84383,92777,9744,83955,20588,83994,55346,118410,98174,68163,73286,41995,70060,24347,81876,58497,82307,29181,114017,39220,
                72318,46552,42908,91337,79078,51528,126079,51283,111929,55158,120116,121650,72636,108685,35332,20683,128854,128286,128198,565,
                439,963,8837,3917,427,13190,37074,19431,24990,67144,16146,10925,80387,17552,24357,18233,12596,30231,81784,4135,
                35749,5139,14319,85524,10536,8323,75565,53042,1937,58885,10552,79932,33978,48301,111532,41610,19285,62827,7857,70319,
                23730,48519,22381,36892,70733,42577,41055,54808,87066,18815,21777,62812,32489,114867,22701,100612,8076,18733,35616,120643,
                60271,26893,80635,73780,86233,7320,90246,102557,98100,85122,19240,97839,104066,74472,71921,36748,68415,37421,61481,56797,
                70251,31227,17502,79068,21595,36381,57812,80706,33125,41467,56678,49722,24117,41122,57993,54359,91678,85912,14477,116304,
                32854,47319,60935,71511,77219,53276,27948,40120,56935,89999,21853,52472,67152,102379,67780,65297,72391,108406,17224,42689,
                29592,54419,88731,48507,128992,128688,128199,477,4562,3031,5478,6218,6252,10083,9662,4111,28293,7781,49120,14042,
                43138,7267,20934,43134,47509,60114,1022,25837,1502,23106,20544,22276,74455,29143,38096,10347,21984,70989,49654,45635,
                7848,31890,21180,47860,43785,33279,38219,44672,46620,13657,82145,27869,6567,67341,120838,105119,81108,38248,54809,69033,
                99685,49622,72225,16247,30923,75416,62137,44122,37325,90794,90389,52630,33558,39303,88984,48049,35038,25018,59891,48737,
                76716,66947,117485,33415,40384,82683,22002,53301,29874,31423,103115,96235,31817,59604,38896,94459,105347,28573,95580,77651,
                47532,64730,32209,40675,111773,122653,90441,36261,46219,111569,51150,35744,107711,100887,31495,37234,96058,34766,124174,29557,
                73342,92288,93415,63376,123371,116947,123649,87735,110548,104263,75617,124877,129050,128170,128200,940,3820,5718,6677,540,
                9502,11137,23108,14355,9457,13559,12571,9056,16716,3426,17281,4853,23158,10183,24537,24721,13924,66707,76872,31850,
                8425,7961,11079,19650,12430,116966,7799,38499,24799,15167,18982,50635,26702,25994,35482,52002,67851,12481,5576,113753,
                63370,97193,88180,80464,69014,5630,42422,95042,36274,47402,92582,21559,126178,39350,90660,107413,61417,125550,93027,15938,
                8431,14758,34127,61120,56487,91773,28928,56585,101806,120635,98384,102039,12104,19109,25389,52534,82621,56405,77846,3763,
                87707,67732,43279,38028,93010,107793,42051,113917,35633,63800,12219,73114,70713,105892,48719,25300,68132,44261,59332,123538,
                23118,53252,16608,59955,81418,93132,101353,106003,112523,27989,49053,32331,54388,40039,61140,5349,20529,74304,97067,112510,
                129124,128047,128201,411,3072,628,3933,6982,25565,4089,9357,13800,13140,23738,12360,12416,44776,4979,112547,58358,
                2986,28861,2531,44591,46171,12740,25952,20235,5041,2960,8355,30533,49545,8705,8339,27916,5218,23188,35053,3837,
                67389,25451,15194,23649,26028,16443,42506,63436,25713,23934,73870,107804,32620,83347,29138,64106,60560,100021,29611,24749,
                9208,46040,15344,40621,41104,81456,23439,111239,53966,56004,51144,44066,71055,64342,110518,67405,45080,90360,45670,15202,
                86213,46824,74894,32333,13611,19303,21927,99994,29447,33595,68759,43389,18248,104065,75028,23455,91360,80683,58612,38817,
                23072,30542,99507,121425,103182,54795,28165,94228,73555,112051,14908,95433,76604,85317,62390,24757,63204,32995,62263,88380,
                96602,61458,89296,93482,125863,68488,127561,28688,128950,128343,128203,603,1537,473,14712,2411,1161,13475,11457,17525,
                9058,33530,454,4100,12828,27640,16093,14238,36512,21336,3919,60854,6673,2676,51539,28324,22620,2840,22989,4921,
                20385,4874,61623,19731,45310,24657,15878,39001,45656,65007,101958,59047,37362,16139,101717,58786,24138,34399,85911,18288,
                27189,35372,11119,25164,67629,33852,52547,43552,34236,58733,26683,14980,12613,28372,41449,61137,62505,8985,10621,5747,
                42926,95192,10378,25091,73983,62157,19847,30156,55239,127376,95670,116157,12851,11060,12643,51161,112309,119058,96148,11934,
                55636,36618,55929,9529,92583,79021,108449,112248,35150,40509,41063,58242,112469,77321,16131,37280,46096,66117,17863,62960,
                114673,50856,114044,98865,71010,79539,77684,81254,59128,47539,37221,117193,43325,123091,95829,53350,129040,128120,128204,31,
                6319,4500,4599,6174,8092,6513,1429,2028,18908,72912,19862,4515,15759,32213,5055,31382,6465,8737,11154,4378,
                31896,5393,3654,15564,57886,27582,23426,31142,123519,63330,40128,40490,53425,7518,31158,10206,9944,52272,11599,36259,
                63057,111257,12781,8551,7301,19309,44897,98881,111625,40771,121537,70290,22285,34212,66167,63729,36340,5956,59087,91288,
                9290,46391,32382,59635,100769,71749,21917,116946,26547,119384,35131,26070,61422,43793,36116,17458,55236,122122,83113,82920,
                8750,96703,27202,13437,40268,110132,98385,122432,112742,78623,79720,53652,63074,58893,27076,54435,28285,103240,119159,102795,
                111396,98526,89766,54006,26779,113329,42645,86455,35543,51787,112673,67406,70083,105061,42545,38652,45187,69539,65835,71981,
                54009,106396,59193,63024,129172,128649,128207,2310,1778,3137,529,916,7175,6536,12960,15863,20041,14083,10348,10792,
                30417,14737,14906,1650,78994,110269,73281,7587,11288,62119,13847,34477,19976,20935,43516,7218,10692,48129,78858,13542,
                49951,50451,67847,99577,97009,26244,23276,53945,47363,3373,20728,70954,30766,102079,20507,36920,7355,46706,45047,61897,
                113655,16423,106334,47865,66762,59050,83820,75594,105258,106146,104693,96255,66593,14838,6880,8473,62351,81577,108149,42597,
                55171,90311,10376,74490,58263,28647,38009,14658,127025,47335,19802,22136,26497,104479,11141,22511,95881,61932,115900,50265,
                70682,127463,51402,90983,57604,107693,78296,107176,33673,120865,29967,32951,127293,69972,36375,122787,5969,107987,55155,77459,
                102183,76704,61211,61091,50696,60679,105725,54058,118088,41306,97564,120046,128850,128604,128210,1137,1350,12240,41222,5361,
                7837,1404,9347,50249,31489,30610,109029,32735,5022,14639,19106,4124,14935,58049,43757,26692,38894,122694,11027,8840,
                15240,56335,4806,4752,2857,23324,24568,37345,40053,84407,49403,48711,11009,46893,20037,27730,56101,30013,9465,111297,
                30283,42175,8054,108379,26080,32278,37578,14167,100739,47799,17967,41352,69194,22689,4075,41360,18993,97350,41335,13857,
                32242,66683,67964,63525,25915,63467,15493,69249,99554,22969,54075,42227,24979,124894,85923,42786,31172,53871,8784,102660,
                5204,40829,108231,64732,31306,113791,123916,56189,83259,125720,119602,26366,36711,25998,78422,85360,50679,93207,92737,22211,
                74019,47173,21641,3529,45367,92971,15782,106110,92910,99676,82273,86490,66625,22783,51560,91307,122667,124743,103462,66161,
                128981,128791,128211,834,874,1892,774,7519,5863,6579,6492,118362,14368,11189,26338,8491,15366,12329,1239,2317,
                23952,52480,1106,3697,8505,36832,32478,47938,43651,44780,55407,36035,11517,70853,26952,61678,29198,23408,25808,31507,
                96190,59821,12338,120917,5799,46783,1989,39226,38824,85671,11164,10817,23654,11355,2669,117954,84738,94752,59855,15902,
                125855,103010,41533,70920,93928,121802,34230,64695,31783,46489,79595,35837,55431,20700,33588,64924,35445,45195,79874,11012,
                116401,13436,9528,13935,68541,96334,120981,32370,100300,25926,34153,79297,116467,113717,11688,52085,30512,125437,95375,100706,
                99604,88060,56863,31718,70477,18925,120329,69279,76401,44652,70571,101730,66026,93508,91973,55102,87282,40072,17751,27810,
                106207,75757,103932,76071,125711,57636,58011,86430,129082,128405,128212,2136,4387,29617,7484,34396,432,12505,14979,27679,
                93943,25529,20038,25703,32433,35534,20952,75567,34337,18611,13735,4963,54089,66815,10458,1050,3747,15055,23086,99782,
                7700,20739,26403,34169,5313,27297,24532,29645,97205,80240,10470,69739,31069,10973,30569,37427,4333,79378,27280,44179,
                61352,77776,11881,36453,49901,107121,66565,25578,52223,101706,37069,91424,89258,38279,26229,38213,57540,25908,45374,99679,
                55288,43799,57782,54203,46177,44482,100946,44218,123589,18454,38259,35067,63065,77930,53643,88195,38500,62435,5945,35280,
                105896,8177,76146,41247,33781,27268,70076,87290,17641,109398,104380,14830,41266,98778,62797,105022,43637,89018,41530,70466,
                52358,92185,45073,64253,61960,43996,56618,56736,12509,92593,7566,30716,42273,62951,111266,53877,129048,128255,128215,855,
                3525,2883,425,7881,5157,30296,1741,13644,2704,8023,16448,16234,28356,20197,28996,11454,12648,997,4371,27278,
                14466,18757,14277,3388,43409,15151,5171,20438,93634,20025,21179,7470,92378,47958,27553,87116,9613,40898,27308,45642,
                14530,52123,80350,34963,117155,41125,120088,11263,45995,115113,91593,84571,97708,94730,79588,14766,75221,15733,45114,23600,
                76650,85280,69932,28971,121975,119416,118676,62048,93428,53594,30222,90727,74512,118031,82378,16941,117459,23620,27931,76584,
                63338,59272,18447,88088,85296,116295,94425,65377,3759,109758,126494,29786,112318,10427,78395,57178,23271,42071,88144,66379,
                37429,20665,33390,49430,87420,43738,82479,39175,28464,58366,81557,38930,20895,72036,27119,21231,25171,56459,31497,83717,
                25037,113264,104791,62967,128869,128113,128217,27,2701,4844,309,15529,21730,9710,7147,11383,6575,9356,13161,12777,
                21140,14523,79369,30985,8347,46141,88613,22476,62542,6792,80194,2394,55874,85594,25691,67721,107306,23323,94352,40006,
                26159,21471,38959,88827,24918,3935,40892,7656,123517,89198,39862,90800,64727,2615,50328,117689,5111,117763,6088,34829,
                52889,98531,44456,61015,3306,13503,63685,58302,67111,119983,74761,45998,26764,15681,59463,18554,78898,83059,58771,112991,
                81897,30141,23334,3264,5950,10066,50512,120536,106672,120686,111176,32988,58502,23900,103194,123441,93429,9243,110457,96453,
                68478,92926,53015,78691,42921,79190,72734,91609,124651,94642,97989,54684,81166,35923,42456,61727,48726,127491,123483,31452,
                89422,120715,31528,73121,87271,113513,91508,61784,34507,38212,85373,126340,129253,128287,128219,528,1522,18445,359,7713,
                806,27506,13750,4138,785,14904,10454,36242,12176,16312,2504,2119,10452,4241,3798,90286,10334,9622,96843,20603,
                54924,18817,9007,37091,81787,105946,45585,58846,7662,82892,15405,81443,58892,38043,76831,63932,77512,41206,14490,29223,
                88727,81033,26707,7221,47569,122893,37408,51899,63481,34057,116519,64958,115750,111054,81393,108006,103272,58936,37703,90140,
                102688,22055,103557,19481,23375,70383,67170,56526,52988,32223,30734,14306,11425,52247,20729,113771,63087,88370,116681,121598,
                60350,78842,66747,24176,53505,125836,115937,88107,124934,121852,31616,93808,101959,54200,56992,43103,13765,77789,106791,41126,
                48772,26124,79405,87744,28314,116183,88524,18472,88309,53109,84193,78646,24515,119761,100196,13737,75615,102828,62697,50703,
                129260,128529,128220,271,650,2446,5131,13564,11726,14629,3333,8778,7193,20746,7658,2627,57840,3015,13696,5446,
                11627,8391,20183,5937,772,1388,4458,115685,36775,37406,44846,18091,14432,71490,95021,42188,58198,80239,14715,23773,
                25637,57529,90035,41232,94962,19514,13356,4276,81142,5132,70981,43353,61889,49191,44713,65483,25682,52661,112986,9277,
                15169,46837,122259,55147,103360,66007,57189,64742,89789,114054,46773,3708,97810,14752,9385,14494,28671,32275,110194,61510,
                13598,49005,100623,42024,86285,38600,29614,89496,66891,73336,40883,38948,38360,12621,114953,110865,41598,109356,64416,19738,
                109664,10860,30401,109680,110585,42865,82924,80649,40769,85658,70700,89668,95608,69121,125053,80680,111461,98284,26538,34107,
                70554,42437,116628,73635,27319,94787,116396,79895,129125,128719,128225,710,12249,2239,2454,481,2452,12348,1536,82182,
                27638,5379,17895,21802,28499,6798,17227,6890,51432,10363,39413,8163,40007,33182,19706,98947,37400,7214,10782,13300,
                5800,4201,95950,13378,71339,29331,20276,23788,17907,70027,36076,83303,7423,12370,49984,37363,78486,34069,87567,90590,
                20426,100812,70673,121313,12514,122478,19637,114981,77253,105738,110669,64204,80474,89812,77794,52916,113395,81729,41012,33204,
                94534,72639,21517,42802,46333,89980,51521,46152,98707,115717,47294,117851,87061,27913,70249,13868,55602,36415,117382,2764,
                52765,50513,112945,22260,47254,62879,10637,123601,88864,119762,65125,52827,30440,106417,51041,110008,38329,87035,62597,115008,
                45771,80940,33059,40023,44614,53025,72800,45354,97608,36938,19917,68275,48637,89239,46738,118282,129032,128472,128229,85,
                2336,2376,2067,2997,29568,94508,6253,20004,13587,15106,19981,3788,1914,12168,24285,15824,9953,34547,13068,25554,
                23036,8618,47625,50086,4342,58235,88376,50750,30981,4166,65604,107228,3100,38754,54224,57660,13643,43466,7703,50871,
                14984,84499,41939,13263,9169,63200,39425,16161,82698,17774,54909,83527,94775,53411,22389,9346,41021,14370,79134,11046,
                74872,28100,34633,90381,122392,7514,19701,71454,113828,73237,71636,22312,42234,51525,58850,101933,13887,5999,83045,98119,
                29310,25741,51321,53324,73556,116083,125404,29875,61663,92660,26130,91807,114774,50143,94471,57267,86325,61064,89476,25531,
                127027,58504,78773,116890,120317,115624,50577,41809,9375,92008,73389,121469,49486,32359,35405,43048,66911,34604,77457,15556,
                17619,108312,126239,78049,129159,128254,128232,32,3841,4093,9238,576,492,4227,10883,4070,7784,15084,3817,22471,
                25585,24394,44808,21906,9472,27422,11644,60431,19117,34917,11507,2404,9935,53758,3034,107057,35077,25542,58741,45951,
                29469,21327,11243,64064,38237,52473,5287,80267,22815,31732,30995,23596,9046,40086,65600,52024,26970,42047,8832,36624,
                21287,22405,73613,37605,11756,73123,27566,105766,71720,87722,26619,84064,47648,43791,105599,16934,10719,68252,17119,79856,
                71187,47936,121428,19174,31402,68502,56022,69174,105474,86090,119413,99077,25272,52021,84307,124993,119246,92540,27977,109082,
                99445,21992,77088,58953,40720,26807,21312,71753,77664,95194,28733,20716,22884,45506,111714,97873,80770,63369,49111,40985,
                17426,97690,61013,65089,117142,44110,119445,33549,126027,50605,88158,62175,129119,128370,128233,2619,1507,2755,2591,9226,
                8567,3499,10090,29761,18121,38267,1381,14438,22060,3518,12492,36511,16927,33512,28466,32372,14745,5280,12652,117072,
                5906,33912,3659,52137,25717,51308,106806,78122,116263,52971,64788,40542,16305,80746,22766,35458,58669,13289,5180,76296,
                16762,49543,38166,7152,125907,24470,114245,65640,52574,73417,34329,38952,29605,24908,34549,50463,12437,31505,84212,46172,
                55785,30036,115848,49717,20401,59032,65491,115928,101049,99956,38900,99009,72456,72515,9515,80889,96930,80418,85455,91533,
                45496,54878,43036,103516,28576,54188,13703,66722,17320,68905,74523,54703,46808,22987,88611,104275,87469,126679,61377,72994,
                114653,32796,126760,123337,120339,92607,58559,55480,95527,64373,79325,64620,109968,122022,43050,50391,102836,48807,44025,113565,
                129140,128767,128234,61,4006,8666,1074,13058,5047,1789,388,22383,10396,13823,8252,18755,20872,45486,79106,22719,
                26160,30620,27222,50526,45366,25910,3805,67716,31479,16074,3626,100539,32162,65042,16239,2486,53440,81934,17017,98704,
                4511,112915,120779,27092,65439,87141,26599,43750,39034,2517,47688,49205,88624,68597,29794,10974,17647,66000,37166,10811,
                26895,98952,23168,107767,37946,68795,67104,18787,53073,91752,90085,60335,57943,120840,34155,30069,20677,16549,17182,21155,
                86405,32742,124905,28027,71449,98878,107971,21339,30441,64196,10332,126214,48941,45788,110867,54937,80381,111614,111011,10629,
                89638,111552,22271,97997,31542,19449,90287,41177,28634,81110,114706,53918,14435,91695,49510,25655,106653,87042,113952,14231,
                15347,38681,87147,52233,34072,87709,86578,99152,128910,128067,128241,30,4456,2236,638,3225,16134,10501,12434,28289,
                724,1980,33955,81547,17209,19213,3522,21237,4291,30346,77769,70016,15969,27254,18017,8421,29827,126463,17505,49766,
                66723,38767,17064,12063,23536,12512,65512,120133,96550,28004,23874,56284,2965,7266,96122,64005,87780,16257,61813,19114,
                90700,66485,52760,38840,16672,18682,54575,28619,55621,16276,92980,26827,4373,89364,20541,51980,7637,68927,92923,32648,
                12265,51417,87740,11894,95741,96668,6505,53813,84285,92766,27971,104100,108711,127972,23513,44296,64289,54003,26986,87880,
                66116,27905,127018,37342,59850,74058,63621,91153,96947,77411,80750,51933,30762,112639,82375,112414,95789,85433,86928,41975,
                32167,16828,106069,27842,127504,23501,59847,11539,89602,112015,81063,106660,94135,23058,35034,47639,129244,128561,128242,1353,
                10340,3109,8630,13287,7554,9263,10474,28793,5798,7822,8930,43644,20360,8838,23571,826,2282,3840,14939,25666,
                18606,81924,77779,26310,115732,99717,30392,11145,23957,46397,56757,8191,23182,34799,36946,94101,56991,20043,76749,32649,
                57803,34999,67514,70660,61418,44978,65309,13592,118432,21489,30243,35540,48389,32445,44472,73150,73771,118127,11528,57279,
                26738,25321,7101,20793,30579,47310,73055,61963,31324,56323,2347,32302,40994,64323,36265,109933,7801,9513,28177,33336,
                41766,51113,94733,24267,86149,98198,23658,69104,45020,48037,16347,124270,30159,39645,104466,65273,112429,41032,43354,18463,
                27264,92341,87446,33814,119999,57448,122955,18044,96308,75334,104379,44898,83884,24852,113518,125272,126126,33107,22631,68472,
                125560,16766,108776,119637,128996,128609,128246,334,1948,7610,4885,7457,5902,5662,13297,29924,8334,3316,26255,31905,
                38736,14245,62566,68861,16771,39673,44774,31281,15888,65327,2400,15822,11247,16685,37350,14914,21317,77012,97544,65363,
                31080,23732,74036,71288,12460,10420,122940,50624,21144,10308,9234,15223,68827,5483,23865,5297,33464,35818,32508,59675,
                53754,80103,3847,53282,23530,66019,86956,66090,2647,24822,66263,23962,39734,46994,61106,42798,84367,95503,62217,12106,
                106283,101808,19040,126659,40902,75170,51649,98666,79955,74930,68618,118431,35401,46898,71496,16233,21238,17293,84831,104531,
                42619,12177,48716,90669,13020,110410,80099,111900,99391,97137,13125,18140,93484,115470,39535,10205,108088,34190,103114,81229,
                19089,122101,10571,30131,86374,108596,70833,27204,31768,85618,51179,55993,129111,128838,128248,965,2275,3588,10661,16765,
                6569,5310,7919,9286,30433,40164,20408,19150,23123,14315,76753,3674,10932,29859,12222,25705,38080,21810,72983,32025,
                49255,5990,26230,30704,15511,3596,15865,5577,60516,4714,8886,23049,10315,121352,14307,57428,19826,16501,4448,20258,
                60950,77901,49316,52550,103854,31873,87898,50578,91399,33984,95447,22205,44457,5405,19583,67614,25727,20706,52470,13050,
                18603,17896,106694,22615,12500,63858,111936,105636,37898,4453,40889,68366,97625,2335,13498,35843,80728,8087,6463,48692,
                84692,21321,80422,99252,54059,126981,29150,59552,94442,94893,113598,118833,88357,111818,5758,21502,19361,82897,97069,70898,
                92342,113899,16164,27046,35700,100915,62418,43041,65574,93789,25879,62619,113515,82893,123558,77614,65904,125708,68767,68593,
                128896,128451,128249,1660,7133,1893,7655,3259,9565,9538,5497,17051,5044,13649,16165,1898,17599,20108,24683,26606,
                2065,23272,31037,24790,38235,50338,12548,11432,45644,63554,30041,109269,12120,16503,15621,32396,5427,14741,20689,29599,
                56847,82723,67499,40020,7782,33680,111802,14958,26737,70650,69709,31271,102093,8188,5904,23901,105817,126498,52249,32607,
                65936,89705,32386,76128,84292,48354,23255,23376,41061,14913,78703,115373,112491,96229,124152,60037,33414,32932,119434,35071,
                106895,104768,110474,40614,41959,62209,82930,107643,48745,44017,5710,108151,84093,65590,120926,42449,15297,81723,74697,63112,
                14644,115776,46447,59300,81285,22482,14616,98350,31949,82618,77133,25052,24725,37360,86025,104205,93442,40056,74449,121956,
                117705,37247,69318,42425,62169,111351,96047,107550,129255,128570,128250,790,1762,430,2846,9341,6074,8659,1098,18253,
                19075,82567,2096,25244,71830,11871,35975,3814,45152,14403,5088,55234,3995,27602,19684,101232,30007,2805,37286,79567,
                88705,27473,4486,18012,111946,22878,23529,10278,60361,74136,8270,54518,87763,27895,32007,69228,37685,9419,23390,82670,
                28426,80120,27156,34728,67285,40802,10341,22390,50609,86651,23584,14351,48724,103268,102018,36640,118190,24364,37175,37463,
                70720,24695,54344,108413,40196,115461,120491,23061,25694,105822,34606,57784,14018,24099,77433,106837,66218,98884,18252,73913,
                98138,102882,96375,60496,98585,82525,106998,17101,100768,29491,112270,39100,63943,112168,40619,93170,41714,7116,36293,48579,
                120431,29901,70816,36781,108764,76407,120324,33621,21430,68783,99466,86028,15615,76368,11191,51713,128977,128695,128251,1055,
                5231,7835,2107,3108,893,5151,4880,3607,7302,13163,8296,8417,5569,2346,8561,36745,63014,87685,31331,11340,
                4641,21873,2131,42811,62869,18033,1785,8137,26269,17125,45548,39260,38324,38120,33020,20597,18742,62333,74146,42149,
                28512,42517,113252,118505,55482,16207,70324,52312,96275,56573,11313,64555,55471,29244,17036,15871,62284,44258,25743,37904,
                72650,97769,26108,49935,44777,45013,39936,85868,26654,28704,42725,30958,26798,27580,53178,86442,45381,72836,59930,50971,
                4159,90365,57352,98497,65681,72124,14504,19049,27499,16753,75338,61956,77914,64012,69319,101370,83433,73345,19137,118427,
                69939,49743,103189,57471,39724,108490,61685,41465,84531,64168,17053,56112,70470,37832,34801,95978,48505,34239,72108,53272,
                49585,68605,16283,64884,129090,128708,128252,566,279,8777,3611,5524,11779,1692,36897,16186,10215,32411,12092,19334,
                10284,17666,88594,30308,5317,21438,10092,6938,81772,35841,10226,15640,93457,11607,35957,24844,34782,33601,47689,20424,
                11271,13902,28693,11434,31113,47464,80221,16127,84934,54422,26071,90282,3134,64945,123474,53875,61045,77469,8913,59503,
                11455,58023,11444,12520,98472,43392,112037,98184,124467,34775,52448,19559,4505,64133,16739,113738,6510,27715,22614,35420,
                82049,31609,8242,57614,31294,76684,63020,125203,84858,106558,124573,35807,3545,80821,116626,85871,93030,23341,68879,7638,
                82226,53040,65622,99308,68545,87332,71243,72095,89912,76602,23972,93191,106186,88325,58799,80032,32015,89207,114312,94166,
                78556,46679,122533,73693,106726,120799,13993,48383,98663,98718,30832,65962,129144,128092,128259,366,330,5554,79434,4630,
                2362,10981,12555,16886,519,863,17391,14534,24185,11235,12377,2151,17809,25601,17207,8384,28830,16539,79725,31660,
                14302,57257,44145,4139,100364,28600,2630,10999,5754,68100,73216,83548,48902,57307,36679,37103,57452,27526,55111,38134,
                34811,63891,45668,93083,14010,17038,55789,68746,102874,18027,14475,29224,46546,29044,49311,5874,45629,33381,20616,73601,
                83165,49917,25949,31065,24179,41039,32968,55722,62661,25466,40970,87724,34145,94673,17634,39207,49772,60842,8871,73651,
                14377,74635,11354,76518,22135,27581,24284,105278,33196,110483,52404,127219,98426,104114,115162,122806,80714,16746,68937,54040,
                25262,124076,42962,71424,125132,21113,58481,35864,14901,83708,86823,118517,27987,37631,30501,117966,72403,46916,66737,122310,
                128881,128611,128268,832,3061,9609,4332,10699,7716,532,4310,4256,7951,23731,23656,54474,18808,41196,46981,60184,
                43892,42990,17453,35692,28554,7749,3519,47072,9803,100983,20555,1332,76266,13173,18486,7312,81794,59313,119902,91003,
                45487,78318,51853,14710,7099,81497,95578,80616,124383,55270,38569,81078,37308,84691,119906,63351,60199,27817,12741,46785,
                83667,20283,47952,30889,23298,64408,80118,18761,32594,111976,57838,93070,44484,25616,35832,39461,13033,17260,126989,33705,
                13186,15776,57852,111040,46707,59497,56331,14714,58212,64731,107352,59578,59934,19571,30969,126078,93739,82861,52426,25674,
                69688,47445,13870,35058,61188,14146,61620,125593,124432,42112,31073,45959,85628,57798,47374,57544,127096,57771,113137,74172,
                38475,106609,38874,69738,96585,89146,47978,64222,128832,128145,128269,440,6623,2161,4782,670,10896,9196,7486,386,
                48058,47773,891,3507,9362,19014,11239,103944,7134,2769,18217,65427,19615,33447,10844,7166,95581,3559,54126,61509,
                97792,23407,9338,19782,11418,69854,27593,25340,64589,57024,6044,54793,24892,6978,64083,12050,35000,69358,80265,66760,
                114750,27383,37664,18892,16084,116996,72845,10456,112054,95236,72816,93092,15042,38861,32393,125452,32833,97881,69241,75108,
                54982,17114,4778,83425,126806,111995,54092,18506,83242,44722,78158,45174,91190,83171,54728,71272,42342,17402,33758,35629,
                45128,34895,29036,57506,47925,37637,104276,27706,14942,46192,40419,35459,24231,77136,32977,38898,58039,81002,28263,12043,
                19077,109049,71684,87941,83215,63627,48922,116738,87918,111836,23484,35513,107036,43969,35452,89598,129214,128428,128270,1234,
                3011,10526,4767,12529,9572,14316,10165,18435,19291,9692,14356,2389,1456,38477,2937,43577,9219,81143,16086,101074,
                6593,22665,61520,908,6608,15097,11614,40405,1546,30297,32459,81140,18943,9718,44804,43075,127867,50177,29647,22296,
                8096,24213,8616,32921,41390,6829,63068,4464,67856,70803,70731,26838,99215,70848,87809,17303,32801,11390,55613,12778,
                116193,106892,115662,39884,99578,110999,86884,39505,42501,112501,118469,96800,93933,101749,121393,47891,43471,76040,37391,39008,
                99695,26011,61507,62524,14389,51260,30584,30563,30737,83996,8042,79761,92353,117711,103938,16977,35885,102887,124288,126731,
                71268,77101,95449,18533,42316,104043,42352,64261,49618,65015,49155,50620,81747,43160,22238,24720,51691,71900,99325,97005,
                92831,51647,78273,112738,128893,128010,128274,875,1664,267,5434,5453,10889,7001,924,13697,15231,8909,28169,16141,
                16879,28203,10725,11251,62808,38717,22903,5098,13031,23932,55827,49281,27819,22164,19867,4959,77104,52683,15579,107637,
                111180,20911,21916,56141,66067,7789,18768,80341,122217,64270,33596,120368,30603,33459,24218,3410,81027,21160,59073,51692,
                65130,17310,30728,59007,58500,59757,87109,6385,59145,67546,89542,3614,31672,9165,6175,15387,71074,58697,34958,66252,
                16393,39228,49265,40237,36878,99272,22751,57372,29101,109407,99396,42020,7209,73376,85077,46617,22294,73604,33603,97765,
                104544,48381,85909,13628,23831,49869,96064,72114,46807,126285,103015,48839,108360,29352,57402,55918,71628,87568,102698,73825,
                87962,92451,82629,86266,104246,107190,104530,106500,115986,74728,90215,107025,129127,128166,128276,754,3226,5123,3734,5381,
                22861,2255,490,5134,45750,3902,967,22165,7800,18754,17986,5110,19609,10218,24083,35439,1182,38312,70409,46131,
                58456,101866,45386,6622,22672,1493,44310,2979,42532,57275,13557,37962,74633,34347,114721,109772,36433,13558,92740,40355,
                27654,52454,30607,6754,21054,53065,66370,104285,11494,44910,19310,116561,33568,32182,46296,98692,63888,44330,16744,58647,
                67877,122139,48211,53632,32793,9512,6577,6120,121368,123774,26364,47871,8774,105457,15632,41514,18844,29355,13323,25840,
                44939,57924,20545,116959,99199,53855,60435,72273,55671,59148,106997,9904,90771,74482,54182,57978,99315,45460,29628,55117,
                94552,108655,46130,71531,45198,99173,50162,78034,40651,61797,10652,117349,50480,102547,87530,115752,10432,49698,109159,94401,
                128935,128272,128278,1492,374,9854,5538,41154,5124,36900,10496,54361,47468,2248,3931,6018,23441,10681,2159,22569,
                607,45309,20213,14074,27250,26484,14359,33428,14263,21712,41005,31265,64574,73740,1311,26917,77468,5628,16474,11506,
                77932,10236,105043,11265,102630,94816,43150,40240,56358,32572,72778,11378,60704,12798,43656,12156,12021,106682,26786,105346,
                75751,59656,46933,17164,87813,11847,20257,59893,30829,55879,47155,97718,11334,57446,49402,34346,16735,30021,46074,52154,
                72781,81806,91759,107551,123029,91212,37357,100665,90371,80737,96389,22147,94026,124192,125507,27024,118598,97721,86954,37039,
                22432,55250,110601,69140,99599,37133,96343,26049,74010,86220,33671,94557,16738,15633,112934,25580,17424,73290,47934,74824,
                63790,99878,64794,110235,116167,114019,92170,73718,129105,128678,128280,397,2734,6719,28895,15566,43209,14790,4134,76466,
                13746,13171,25358,22045,1998,14388,17965,7740,86112,42617,23635,27471,29675,29532,27328,52036,36916,12827,9418,106575,
                80961,38346,34765,41017,46523,33572,18115,8812,83550,29172,10249,13918,76511,25094,26911,110131,105594,94954,29093,34989,
                56449,58246,51837,53979,125828,32905,26507,68774,52341,11832,16466,76948,19784,101675,118653,18670,35282,16617,71372,86003,
                31444,62858,127787,74103,29824,56872,78917,54620,56075,19434,12622,117987,62308,45065,94422,102686,76210,37001,12483,63952,
                19932,107812,27646,30070,40625,53969,79302,114368,39402,79324,38027,44392,55192,16646,75113,40872,43293,118717,48245,120696,
                80852,82252,94118,43455,87577,119881,8687,72996,94479,47964,36840,85914,124851,36206,107893,40718,129074,128129,128282,1257,
                2852,6501,22891,2680,6195,15884,10434,5264,4556,5594,17020,13882,11212,114908,11547,57009,8471,11231,16649,1480,
                7479,83251,95772,7410,14907,6290,39376,21252,78419,39712,12535,36658,45036,93702,17425,88658,42531,20369,26932,66480,
                67674,63630,68838,68032,29604,37305,59799,52232,92208,5624,25774,124908,58397,39385,42794,82029,49957,115332,73287,45632,
                101815,45190,49676,111225,86117,61965,125537,48029,42769,58295,107941,23593,24630,29085,96085,124472,72710,106001,92676,123307,
                122499,17314,104558,67923,26483,57315,29078,117206,106004,29754,80864,55637,92954,104286,55232,94264,95494,70755,71815,54346,
                38066,58996,40407,85125,29890,47398,57083,120414,45068,120996,89088,122242,47620,73872,43851,48021,29187,106280,36046,117955,
                57532,39571,75774,53004,129210,128221,128293,553,5566,5866,376,4883,7752,6201,33935,12316,9876,20036,16322,35296,
                39102,26300,18166,31378,38026,110052,11933,1962,28881,103814,57640,35603,42374,46618,50284,124725,20797,15982,33424,15918,
                32334,32155,54861,8788,17975,61152,54973,21082,65856,20453,117513,29281,44398,38772,59151,12553,55343,71906,109175,31976,
                95246,19767,44057,117147,33952,26799,43990,52474,61825,111781,4214,49812,117800,15723,23859,19047,34833,41703,33514,123451,
                74067,74921,13433,18880,105555,123689,44674,57248,20564,41412,94009,70145,77291,62982,70157,54940,73418,49237,115603,53566,
                61570,124151,84228,115577,102788,76868,24492,108582,44705,28094,88734,123159,32101,16059,32624,69696,44419,31050,62961,104018,
                35481,64828,43819,79843,44450,96989,91592,42331,93343,108512,26438,34262,128867,128528,128294,35,4815,1072,2597,11727,
                7469,46237,17984,7491,12598,9062,6001,15402,15100,33511,24106,5407,27431,14374,69790,45403,57617,5605,41150,15444,
                15656,2698,47976,34360,29245,119734,35865,41496,21910,13775,22168,61871,6921,72698,61895,59743,71994,47647,79255,115059,
                30295,51715,16198,72730,46590,75853,26684,83006,51640,21527,72731,5807,32404,57305,62927,18190,5471,88285,10008,102444,
                69055,34414,67109,50488,27846,97022,12288,36532,58698,9294,29750,85362,63048,27236,92587,114362,102451,14265,80200,90402,
                120255,39791,30722,47098,124067,70224,29131,12331,28050,58664,127146,70708,71098,25576,32435,2185,55930,50439,48517,29578,
                92336,19203,9741,38150,42399,74624,68990,90012,42674,83495,65181,87848,29358,74329,86170,58725,79649,119084,102382,104498,
                129223,128283,128299,63,6883,969,5486,2875,9038,11635,5196,13739,6638,21137,717,39666,21847,67017,57008,21070,
                25255,28609,47131,46780,19569,22329,17463,5079,18157,3720,26365,23060,28848,45527,9379,90185,22108,24382,34359,36584,
                20802,19876,34428,71740,26106,79246,114158,21218,27665,65661,29387,84157,17639,107488,55583,23366,17452,120693,35946,5905,
                53828,27255,5119,99997,65862,105984,45963,80931,94681,14229,87084,29040,28069,64269,86209,101284,40721,14672,12015,94142,
                19830,122749,9122,53974,87189,71367,115668,103332,23676,65863,27737,11559,38063,104126,123196,89556,40612,55145,96078,104320,
                76166,41269,44302,97704,35213,26389,92345,39083,25274,105668,68354,25070,96746,75401,122295,42978,88939,72798,69495,106790,
                122500,25976,114530,126003,108020,41794,112993,41868,129031,128786,128300,1975,2366,5573,15170,1208,11219,9934,17574,11735,
                30278,619,17493,12759,12914,9140,4228,1816,42639,6301,45705,127717,33273,28283,13678,8039,28030,8642,40471,11404,
                19592,16719,72602,92377,22361,3892,7542,26183,19586,48895,13228,15937,35572,35536,36497,34704,36166,79105,24827,37298,
                22812,83843,38929,32110,16578,12009,33018,91620,84042,21232,55833,72241,29795,126802,37437,124267,74999,28025,14564,14606,
                35072,99985,54332,21991,79498,88675,91632,26659,46112,78892,116261,111374,101373,11991,23977,23891,108033,71595,87841,69332,
                58926,9337,39458,102575,13265,26610,8524,43190,126198,95778,21251,77570,36937,21282,30382,58219,60587,74995,68934,92145,
                82439,80831,85534,80788,72057,88091,25779,113503,43921,68099,65437,87117,26232,34596,70588,46745,129216,128628,128301,769,
                2505,276,568,9543,5724,19823,22604,787,27419,5809,18249,1732,22235,28467,26014,26618,12311,27351,10975,20941,
                8423,1849,53939,32065,59788,2291,21402,2838,18581,38450,6717,81491,32227,12806,84651,127469,84088,33960,70810,8973,
                6874,33930,10398,96499,12499,102054,72561,52838,31272,35407,95430,23586,107708,9073,34217,46077,51393,27853,13974,5529,
                19019,18775,60225,125214,6846,39944,5051,125451,51497,20784,7890,114021,83727,9191,19814,41007,98261,49974,35524,79850,
                94457,69162,108532,110443,44650,79991,51212,76852,36408,27861,25057,19667,23883,102774,93281,115689,103451,30483,103579,106463,
                32798,77998,41962,32693,126293,68005,66319,68034,25537,83911,48445,78048,5153,74390,103566,75737,111880,67164,57012,120360,
                120173,113807,34055,40444,129148,128546,128302,7,4851,7272,46587,11938,16372,5399,749,11860,62917,8474,10032,18160,
                6922,7675,5273,21834,49259,18590,17459,13240,95840,26165,66491,14011,31122,31416,5113,14743,32288,26868,36875,20047,
                17554,13359,11000,15866,50808,33188,11004,21476,29090,12651,9015,104699,14244,110322,36666,21827,92459,20052,44249,33716,
                50246,31460,95702,61301,99073,127358,37819,38163,43875,60507,45438,30910,64646,4931,36501,93921,17873,10732,19718,109712,
                88071,15068,81346,43789,59567,10030,8833,63372,86131,105480,104878,62892,35413,7228,16214,23748,60462,61276,58955,37448,
                7741,57776,110859,66472,106434,16125,24343,67582,40707,108480,21487,124372,105175,50533,46663,98361,26283,46878,114325,71147,
                38804,110838,75883,78925,39162,56776,45532,69567,119548,28472,104895,61787,128990,128105,128303,1407,2595,19626,3327,7485,
                808,3441,15810,8227,1396,1253,10028,7314,20045,6331,6773,25472,23864,42119,41273,9530,89249,23079,10119,14116,
                6693,4894,15825,60774,36825,4525,86891,8487,125164,50735,41523,77577,47434,62130,13731,35919,12866,60937,92278,65448,
                18089,108321,92197,2829,23193,19316,48106,97448,40534,88315,61734,4965,106728,10246,22227,83400,68341,112653,11241,4262,
                38934,32191,113965,16417,115160,18716,31247,46178,40460,19488,118593,26318,43206,104048,37796,62062,99436,29701,59638,75268,
                105195,22174,124011,89478,40184,100794,127866,40296,58229,103417,29792,66700,52488,29640,29344,61696,71083,89616,54709,38518,
                25315,17559,18083,74775,59211,26306,17758,47785,124021,48393,79242,73357,41067,108884,55497,78573,62653,32096,60815,73397,
                128955,128223,128304,716,23914,11569,18505,13796,9832,28076,10777,104804,4426,117025,15165,14882,57738,4614,5826,66795,
                26589,55143,5258,59729,25122,5049,20014,40372,28746,13612,1007,57880,4846,41443,6941,76970,16180,26251,6736,18214,
                25886,37380,57753,2585,61354,53940,79485,47127,27339,63940,26936,20606,85141,7160,20357,18378,119596,38899,91089,7244,
                20163,51295,8538,9724,9240,101582,58007,71928,23371,79688,28953,51750,77550,15270,4607,123007,27321,42041,30726,121174,
                70778,61530,39634,57251,50994,51334,57186,44406,65589,9896,85830,18267,49671,114133,103637,119116,58631,29975,18052,102548,
                55869,67188,111538,125887,93813,92366,122023,74432,84807,89345,84957,63449,54285,34736,116782,88142,44475,79127,82758,28788,
                99784,115699,106959,120415,45003,65802,100152,40672,129033,128181,128305,2562,3712,4105,6726,4127,12101,5654,20071,26073,
                36401,2174,13999,47528,18848,27594,45186,2272,16990,78639,24967,17434,37754,5099,10671,63324,53207,22066,42222,109268,
                5465,105417,29364,44364,15947,75585,55106,33625,98802,64545,9041,7991,96041,50076,9204,55429,3546,54826,53737,26515,
                103677,32313,66104,16193,33173,17884,4918,119575,28160,28219,33517,33116,120388,74878,10042,114495,18560,37225,22119,85888,
                125582,62966,86533,64389,116262,34156,44016,64346,80067,36203,32958,78873,62525,100648,21330,51395,53224,80741,74392,34257,
                90100,53270,56029,82239,22428,71085,63490,52091,118693,12735,17706,74109,44355,87752,118212,57681,55191,25157,12194,35912,
                118344,74466,53204,15674,79409,19034,102487,124486,32094,40217,85582,51865,106645,36302,35399,98368,128610,128553,128309,680,
                6614,11493,8495,802,17707,9694,7299,96354,5076,2790,30656,2592,11508,17979,20118,38224,15744,71140,13120,27945,
                61779,10520,14267,20524,6901,3393,52339,20908,23685,6634,8946,98979,23667,29058,16248,38162,45676,45206,16577,8063,
                23102,34970,59341,18711,58424,19498,58706,11280,14957,117054,82380,115869,21561,20727,36693,63007,87252,57031,13291,127435,
                13977,36327,101550,24410,45457,51984,68688,57664,54020,62759,13339,34889,17990,96091,85423,42968,9303,109873,7232,124741,
                98630,47588,25385,114983,82126,54802,124111,72154,96131,34264,88388,80277,57646,116631,73367,68065,115129,32570,16213,72880,
                61414,80236,45899,104299,125666,117866,117848,47956,124047,20638,111185,34624,61457,112841,80579,95913,59902,29720,113578,81035,
                108989,9246,119166,64542,128883,128171,128311,1119,3392,2333,643,10210,803,2312,49744,6002,88891,28056,23981,3059,
                12775,16613,11193,65236,13580,23516,23388,30214,17910,2795,26312,3702,56451,29009,17247,102047,17479,74675,29065,10929,
                17530,19698,5430,44918,25992,20431,12639,4317,54232,62274,35338,32479,33923,40025,52368,10644,38366,108569,22163,90852,
                62932,118817,29779,41140,24475,115142,107713,81344,5609,117666,34794,4722,108390,65989,101108,37111,6514,52093,49563,50935,
                8448,81284,6318,26465,65941,10047,115203,35239,82844,66775,99906,18427,78153,46652,50204,89696,99301,122454,89377,6796,
                62337,55729,62809,108097,94883,97423,29274,118763,112105,111965,44297,27557,108671,15958,82751,78708,71685,64313,122719,24277,
                93239,69465,53259,82875,46735,84598,127674,31787,95011,31726,50614,89332,128974,128257,128312,1354,3987,26712,5224,41885,
                4010,14983,7076,571,22229,44931,3632,3331,17230,39397,45083,33425,26131,68399,18462,54646,26777,31984,29810,66895,
                49295,71597,23154,71564,13037,33014,90513,54463,38919,14975,41159,33250,61879,71790,39237,21704,10438,89395,47895,8338,
                7819,24059,26944,2436,37909,69817,22925,10790,15329,33001,86396,42465,63818,71495,11577,22440,33405,18845,40216,33867,
                96564,3539,113824,111006,108098,17327,6185,83030,45712,38572,42363,37014,112893,63811,79363,59262,64887,24587,37911,45407,
                46076,107878,34201,43316,57474,63086,42371,76952,57750,116552,42202,103770,49357,98316,64956,29376,100016,61519,22042,28052,
                83852,56780,85905,102041,123939,78407,19834,108197,46454,119135,113146,20785,101830,12488,34961,36304,19558,108506,48060,62123,
                128961,128436,128313,1479,2632,4468,4671,3359,9421,4197,5329,21277,5014,614,2563,2992,18778,34532,21000,9936,
                73724,22326,15315,20375,91731,10670,106013,35210,60544,3029,55708,3664,117258,49973,71462,27570,5946,80681,34034,116885,
                93999,40078,92163,124156,81802,62570,38618,9480,24939,19668,44809,28779,7452,77128,77096,7251,16060,93122,22411,83418,
                126492,87753,80275,101273,67900,16872,38160,103675,24975,85003,49531,105212,42528,33863,26725,127845,18525,48718,54414,69903,
                75344,45218,36721,79930,95631,31991,50337,71101,14886,52140,45404,32659,19394,19975,68237,31823,11246,104979,62277,40242,
                67533,116664,22460,125024,26077,42996,68741,118633,34012,58708,52211,13982,62126,58934,77209,53363,19688,105434,119051,120858,
                42987,81145,71840,120530,86317,79394,109183,120604,129207,128308,128314,1014,73,3256,5795,409,8397,20759,9276,698,
                29262,1231,19596,10972,71573,25902,50167,30955,16485,23216,85263,82614,62896,17964,15598,9910,32867,6611,67129,7167,
                61159,28574,27107,34788,84659,69151,20069,93058,107083,34246,42779,29120,117807,33580,119716,51476,122821,31358,15799,121121,
                27750,8895,103711,17196,39877,13419,30683,24791,24759,48729,105802,76078,85966,26083,104554,41729,24644,87366,116194,34454,
                120328,104876,94462,37541,119958,126002,85222,42672,100503,42492,65387,33948,50313,120112,59920,39158,119313,10453,97318,121056,
                30389,73213,13727,23887,75855,98843,20468,70273,21397,32319,52959,51954,67901,77445,77515,76724,88758,89300,94882,49426,
                44783,66013,104298,38125,38942,26061,23949,116843,79931,107990,53033,45315,74961,59111,54650,96772,129039,128078,128316,989,
                5677,2672,13838,14320,4170,8180,2710,17635,26166,581,7878,11120,10555,42486,1535,16360,25051,25427,17291,42575,
                40174,12979,27273,28118,35804,23546,62965,73781,15294,25929,13271,45649,114788,38174,63113,80729,5395,86941,81588,46111,
                106267,76801,40679,12091,28333,41804,33131,9316,76065,60515,123982,118497,25824,18255,59213,98509,27190,45714,19415,109293,
                70805,55970,19318,112211,114540,60164,20629,15132,72851,53863,95614,37525,20644,14828,74771,88220,10599,102469,36713,60755,
                99885,18488,101766,73537,11826,64807,98351,13934,53372,55998,115208,73994,15503,53462,52975,96096,29649,54706,55572,118180,
                125780,56997,89894,49380,34016,69544,22868,35127,22843,7347,17851,81809,68356,111999,102633,69791,29548,24585,79883,84909,
                65463,85881,54616,96494,129174,128493,128317,2395,1956,3171,3862,32389,7377,5234,6540,5158,6600,6471,38425,10662,
                11065,24391,29700,17622,23983,28067,46139,38697,19459,3621,42402,1685,6238,21405,66494,80470,88427,23631,54887,1912,
                85496,49685,18784,116886,79538,7889,47479,8167,19327,47788,28253,76465,86101,84649,21677,88331,48516,23069,27648,63696,
                10372,53530,44480,33337,83787,101992,66732,124633,27841,66441,108813,37512,98980,85901,100444,39760,50697,54869,116149,66766,
                77563,62569,74778,58605,53582,93764,40770,80017,39157,110803,74206,76015,8410,18896,6832,2830,44986,69300,116851,39637,
                118290,116690,79235,9142,30848,120104,29407,60753,78936,106426,74594,90940,42455,40695,69429,97788,111364,110361,48641,22542,
                29348,99253,66123,101648,50592,22503,69968,28887,42152,121882,72048,37609,128922,128345,128318,3418,1487,4157,4532,4195,
                6273,39224,13956,22912,14160,16797,11536,13480,29796,6415,49960,13645,15578,53466,1744,5094,3062,9919,31259,121183,
                2428,70327,58589,37831,32256,37397,85301,51749,29130,52495,46823,54583,65369,31273,45043,47400,71188,6149,123985,28763,
                13960,42445,59761,45459,29867,83216,53104,21046,44034,123342,31303,101276,126680,23149,31808,58195,10989,41912,49703,87155,
                71021,7942,46991,49433,18209,61179,40137,94116,115883,63968,35406,26626,39122,58203,44826,68728,122408,72180,58782,64437,
                24400,10359,62428,44336,25617,55732,37062,119997,92962,71797,61742,62488,24561,36305,73529,30614,125508,56389,47324,7945,
                57306,16184,83940,99582,28718,88194,56587,59043,113882,44857,120235,36319,89739,87906,58958,57048,72666,63876,39118,121890,
                128945,128514,128320,2329,1375,5225,4798,337,19018,5673,12415,8821,5117,16377,59942,879,849,21345,14445,21891,
                23319,24737,12110,2772,37864,33767,81673,45708,20078,21920,4901,2538,22243,45834,60920,19102,76847,10444,49954,80012,
                11111,54736,82979,28892,106542,9381,112225,44049,38933,106878,103024,7775,38648,77801,51875,49701,22310,65524,24118,15820,
                61732,31391,126889,13353,14088,44216,88896,54531,48441,87540,104354,63165,33696,3972,43877,12090,66425,13828,35781,36835,
                65340,84127,25205,56412,68766,81952,5985,21346,108452,102692,54959,62545,77778,71345,71385,63105,64864,62689,21022,6437,
                121651,95345,39264,80205,59908,53162,33324,127325,96444,92619,70935,91215,74718,69085,74833,58400,88269,96112,47706,55529,
                77939,114560,26174,84540,41965,41351,82753,74114,128843,128261,128322,1082,807,2417,7982,5823,771,14195,22556,12831,
                28257,12075,8959,16256,16042,1461,5438,81615,34315,6728,28538,12013,28798,18032,13313,26979,1115,22509,26315,38368,
                71553,27358,105637,38550,2610,41337,34503,8564,71474,9975,9983,5765,47651,75542,28173,103089,44541,84304,38774,80306,
                101761,61615,7141,91289,86871,59394,33197,25829,103176,2981,32418,55661,18916,40150,127594,15842,9906,10390,41929,32575,
                51549,49614,52390,65947,47161,79959,43379,45182,8189,48411,99249,63221,46142,30874,22404,40032,68272,105543,42313,19210,
                23251,38236,21799,65513,31884,14050,48855,21460,62400,38653,78882,124782,35909,84994,61675,79638,83615,118132,119595,118307,
                74681,44319,38146,88835,99527,5914,16075,39209,67701,75875,57904,125243,99765,65981,91629,8057,128993,128506,128324,1750,
                2689,3080,4132,5347,29288,4835,10767,7407,20407,40230,16053,2686,15645,3928,3262,12362,18668,28539,83986,15952,
                1689,42252,34508,39076,3183,14792,13413,59676,11830,16964,91535,23951,20878,21905,39697,47135,94909,118430,31679,11876,
                79482,22213,39650,35694,94371,16040,96754,51369,101028,31001,99109,15059,11606,47737,89029,24740,78650,89308,27954,104904,
                87200,13553,22448,95826,98844,8729,47716,27789,65031,119481,50004,28993,55360,64095,76102,22011,12157,42854,47312,44181,
                94218,68015,31532,39842,55703,105252,5780,91058,62881,85950,88237,100514,33186,95104,7436,84216,39067,24580,76645,122757,
                109089,116180,124775,33179,31454,55313,34950,41405,43728,111159,78488,34940,86820,70961,101404,119173,108794,117318,124230,103345,
                70806,28962,90509,78047,128898,128476,128325,1017,383,3184,549,53625,6343,4312,11686,11064,6486,17185,41554,8572,
                10573,11556,22192,18369,5619,101358,40433,14866,93906,25191,60216,16420,33646,23297,28412,47322,19910,2164,84632,54452,
                50508,51339,16375,19392,36880,6496,41461,63045,12670,48930,43225,116618,88034,94551,71365,26084,41339,116340,26897,87910,
                15650,98304,76600,7150,75523,13663,68282,102077,16532,74848,68038,94194,53783,16953,39231,80999,82389,33715,80023,26802,
                45569,101678,76758,20233,12764,108249,53699,44409,44952,61977,84478,91443,76225,102592,108202,98155,30466,113644,94808,89066,
                29767,53689,65118,82476,120797,72279,34526,55030,94350,21056,125509,109771,9136,27724,123251,47480,34487,42498,96487,59622,
                122342,83536,28871,59039,25987,53568,96268,76100,105263,73528,83792,121184,129057,128697,128329,8,2359,8550,6531,2178,
                2700,9101,30068,4705,13047,18544,3984,22835,2314,14322,11919,1574,21453,16066,35796,5642,26552,23445,11217,22570,
                13537,66670,19771,63063,91658,11017,7771,95609,15606,47115,6272,7893,35204,77250,74154,84337,70684,45037,117967,88901,
                27933,11208,34645,101803,64781,82191,98371,85520,17681,23845,51086,4462,71957,12417,46741,108675,14831,107110,34781,106634,
                72792,12396,103735,13698,43478,96219,12449,89708,17870,65255,21968,51952,105280,31131,68008,22576,84234,29938,20381,31759,
                88506,88420,119957,120721,8190,74929,97889,108630,102888,72024,44276,97803,111857,118461,35446,123612,36462,71704,82815,84466,
                32475,48013,66702,42224,42356,42343,57553,50151,123248,24945,71481,36262,34204,29830,50674,65675,45347,45915,11214,27666,
                129005,128258,128330,818,9449,1902,15840,4792,5470,2919,18537,17436,10166,37007,33848,39448,10628,26953,59512,70945,
                44213,17795,38189,19357,22068,34390,31856,69066,66839,122146,29401,3309,28119,15116,68096,55799,23309,120995,5432,4404,
                32392,90268,9368,40664,58565,29189,92130,14378,107443,23688,59271,91607,17031,60966,11921,66840,34393,23071,57941,28246,
                7173,40038,2060,27766,101930,32600,118888,39035,14353,51991,74895,82901,5882,25342,67168,65915,13948,54153,59079,108743,
                125044,87943,41763,10460,65185,73957,111090,53468,29809,120479,105619,51514,55058,19714,72377,36573,46006,30464,96692,97735,
                39896,58167,74339,54118,91167,61560,121218,51141,31104,93934,32855,22481,89979,75559,92823,74719,125096,101928,100077,70033,
                68385,69143,86108,113014,117014,62028,61044,124708,129103,128244,128331,682,3737,5062,1924,1788,9364,4586,6036,2195,
                17807,26824,34458,13953,7792,21365,15021,6537,64465,33115,7189,8856,4308,30712,14664,14600,8920,32052,10568,33340,
                25227,104702,88736,30649,69724,30768,18279,66774,53752,30461,21138,1451,27791,44800,41584,57762,27629,89149,52733,71144,
                26024,62527,66321,15073,18430,25099,11397,60170,29685,25279,98904,49077,59185,21371,72165,98508,49246,99745,17439,3151,
                87067,114170,32642,24314,34768,85678,28073,15416,50102,14107,74573,34208,59198,125253,59943,39294,77985,19710,121032,21285,
                96691,19293,8554,115251,71895,98381,109456,35258,64753,123405,66709,126219,124696,99887,118281,13877,58768,85053,104903,119705,
                32710,36326,35384,121647,35104,127007,66455,106166,50736,18493,61970,31290,106691,96210,37461,74575,129117,128102,128334,67,
                5610,302,6461,3999,10610,26190,30626,22799,11228,21417,25722,8834,15246,15485,15573,18570,30010,14615,12501,22491,
                55812,15292,41636,76314,59662,47437,63984,30043,30444,17167,23606,50893,29634,46041,13158,44579,16201,62754,19088,71223,
                51166,44338,44507,48871,21857,75511,45050,114392,16670,22490,29900,20303,77545,72937,21508,12502,36792,42368,115797,20397,
                27160,4821,37415,110020,30724,43630,16173,34751,32694,77396,26582,48891,21158,50751,97425,111520,28194,37701,6398,46627,
                67740,28198,79138,113370,19967,69818,108557,22034,96067,76742,92730,35012,111987,40616,8898,9562,102217,125192,121630,60657,
                109327,125842,102713,63355,102612,90871,93410,61001,54815,70951,42637,86377,54194,85824,104872,116054,66020,107094,55935,99148,
                67001,50613,70615,72331,128905,128690,128335,688,2716,4095,8269,2614,24952,16428,9998,24374,15249,14586,66883,21817,
                57129,17441,44029,42564,1874,781,49122,895,75461,3382,38667,1985,107613,56923,5383,126660,33914,55309,3964,70387,
                45481,21693,111251,28111,48444,23873,9427,37231,37496,43619,47460,13407,41435,33070,42362,81381,65153,9979,10616,53569,
                82030,17362,28526,54532,23475,15454,16622,6199,33484,70620,46224,68868,51730,23312,22449,59907,93736,25692,33330,81896,
                32325,24095,20105,32608,28178,124013,67921,118889,90244,124191,116177,73518,116643,23640,37491,34792,12478,11338,59791,42240,
                42019,39563,124565,124936,32769,51605,61212,26157,58172,117233,103828,100607,32212,25697,46229,27716,104156,102981,45500,60456,
                103196,44244,31308,116604,75885,109361,33134,126013,27944,84835,49740,5959,128872,128812,128336,778,24216,2122,349,5328,
                4008,10559,14364,8476,58832,51441,25783,14703,56728,32299,8857,1622,26309,12616,37586,30916,14159,2932,109465,3856,
                4438,83199,14905,48392,38207,52787,49330,74381,104957,49752,111116,95972,55945,33677,40920,17740,44081,4681,29404,46493,
                110334,79268,12489,125994,28306,46530,44548,72752,13707,53900,39221,121939,67420,34842,56664,116634,21862,23759,35706,81419,
                63091,14542,34134,55469,125266,20806,118028,25622,85143,8732,16921,5704,52557,88747,77434,85347,31812,16436,75877,109163,
                109954,47184,21352,22444,20440,66328,83707,116392,79692,68997,105420,124718,62255,86730,81387,52991,15494,79213,44053,95641,
                33295,76162,62387,92792,65425,61842,31417,108192,67888,50734,24586,32169,63606,70780,81850,55378,74902,26041,55569,113981,
                128963,128581,128337,1167,8715,3342,7208,8850,756,14605,15700,17841,35800,4756,11007,34291,7332,9185,4583,14456,
                12867,6805,33110,78801,4533,99076,12067,48300,1911,29979,36995,19458,1796,5987,53678,54449,32317,11469,42500,68069,
                71565,12904,21962,25509,28805,5011,44387,35967,19940,22904,41127,27476,63636,75380,83758,20147,53956,9885,35491,33778,
                17968,82588,65133,98914,77799,64156,58939,74979,85034,99324,69185,35461,18837,30694,73084,51921,7522,82406,82565,106429,
                60549,48253,97847,64255,35782,29717,85055,50452,89439,71350,29910,78790,97953,16343,116203,45570,16167,64725,6028,26849,
                68248,84768,63571,44819,108626,65119,19227,107635,76851,75856,122775,104230,124693,19770,20569,32887,76711,67728,98205,98766,
                101421,115127,25621,120144,98450,100179,69900,75036,128886,128531,128338,1823,1783,60,11316,4863,998,29406,22273,71087,
                14574,12966,8279,27344,46470,20626,33864,9598,7340,17394,23505,7106,1676,15732,80339,49459,39312,32133,25535,34632,
                23437,14472,36017,26172,88598,25190,66902,108737,59910,35132,5484,93523,91526,82739,1434,19105,11375,94747,20096,51838,
                19884,65482,51195,63389,119323,31617,9070,59041,53776,37029,104496,21223,76879,62796,28828,16844,127728,25800,15455,8958,
                108233,65536,70944,102770,44237,9193,96547,62916,110504,77892,124852,85324,90890,17470,45230,76443,85262,69804,8962,57530,
                101280,104773,121314,106448,127697,26574,118566,51447,89944,101658,109524,31430,94822,65352,84418,34235,69884,33488,103331,65845,
                94498,101426,40495,114718,83173,69452,105047,89246,51233,101524,36431,61236,4809,52632,55202,65371,129167,128297,128339,1059,
                2192,10225,9641,403,16109,3150,15768,46864,14258,3726,4183,19864,1501,3330,47236,26356,1579,73313,4769,34229,
                86305,21089,4702,6306,70655,53198,59870,67544,74682,28276,11014,6345,51048,27595,69697,11408,28497,60999,24119,19144,
                34222,13556,47006,47191,124585,31085,55562,101231,46062,30911,43958,55495,110488,72282,126476,54323,18978,73918,69936,79909,
                47046,87632,58615,52008,64174,127823,96358,31779,121446,65424,11266,40697,32802,8290,88111,41431,44325,33455,40411,40900,
                115252,29559,27585,111404,125306,49866,87226,28383,39868,26377,125297,44166,71163,34519,52423,56015,34843,10185,112122,6442,
                50876,71675,118370,104173,66448,97072,49606,122550,99105,44627,122490,13080,46169,92500,60309,27685,71030,114026,18331,42236,
                65451,16611,98652,113482,129258,128478,128340,3077,2880,4629,949,13026,5674,6302,3624,4605,17966,15721,22598,35418,
                3778,16704,19871,18966,84044,10035,20483,32190,24447,7604,13253,121950,41775,37236,59616,20807,16526,53398,22994,34130,
                30895,35162,37229,30788,70142,80137,4180,122044,32368,10623,98106,53864,3685,45044,125993,22750,7433,50133,39382,70068,
                8988,78560,97083,52160,84076,43909,7327,12306,70931,81709,52329,33269,2403,67393,20917,58539,102946,86630,115196,58779,
                20949,88826,105095,40227,57739,52535,120208,46045,9179,127816,74135,93494,19737,126752,101638,28346,88302,120314,88549,82597,
                74507,73232,108273,108504,67682,90860,27313,116814,89071,21946,34717,85205,59752,80974,24949,45784,89731,75336,4643,90902,
                99889,78979,99205,76333,11989,86473,108742,41797,14300,112505,72623,93536,129015,128841,128348,539,2445,10639,5217,18902,
                2286,472,9551,14057,23532,9359,12939,1647,34331,37978,19545,14541,27407,10048,10505,11966,36020,26650,59700,11718,
                45887,14252,66237,14559,44818,48580,29004,127272,88784,80818,86476,21705,70385,16459,61413,39406,42434,8863,14502,43195,
                9770,39203,69889,122913,6395,38676,24260,14365,14880,18626,57293,20054,53108,112043,38609,62475,52942,62152,61428,58848,
                24592,30990,62235,8646,21360,40063,89998,84498,115220,37098,43674,8284,18959,15140,105125,23880,19520,30560,76954,36841,
                102317,111713,8340,29185,27049,40031,54192,94458,127632,49413,90099,26053,110681,13361,81921,78159,48053,58137,86103,126093,
                60011,105200,78087,17080,68875,70312,41502,99720,62189,85576,112971,102561,5462,81511,48886,97730,48678,63414,85538,107454,
                128319,128231,128350,34,4254,3459,9150,3293,6780,2799,6360,763,753,39755,38742,10303,12040,67278,2797,24386,
                16569,31815,19953,39285,9431,53636,50282,3688,31997,54537,23566,48773,59683,37704,79464,62010,69902,77936,1112,6396,
                39182,16009,28803,27229,24974,6359,56639,61940,100816,73650,93211,90542,123116,76394,72419,15394,16014,32881,13435,48015,
                77541,113400,23344,94856,33105,73068,17890,56428,58783,67810,74572,58560,90942,35591,3580,8439,7570,66784,88035,75403,
                102545,115372,89545,96978,45161,10579,90471,57707,25854,58492,33816,21347,44139,38214,124400,34613,109657,46267,21836,64109,
                86246,72939,93382,71463,69274,33908,22226,54409,102957,17926,95385,79416,41110,17643,73359,46696,47721,30030,58071,60060,
                127898,66382,75485,71543,38842,73956,30943,49088,128936,128400,128351,1060,2184,6354,4923,8817,1888,11499,9152,10273,
                1518,19223,2453,635,3489,35560,24752,52075,1981,7400,117105,3786,70197,62530,49169,72657,82543,3125,19506,11837,
                21995,21918,28260,22688,31920,39913,48255,55550,6368,32099,72490,115680,10417,68130,10484,47100,53547,69961,43960,39657,
                21060,3172,110979,44906,41255,67712,4626,69928,33061,43782,75661,60589,70545,29728,22871,39798,39852,115235,71855,16297,
                29658,126812,79308,106252,7665,83659,50997,32466,60024,6996,22409,41630,50669,70579,40009,8052,92940,13038,92684,23543,
                26191,123445,98910,32116,77234,44645,78965,15353,12986,121445,96025,121113,102106,77298,103751,117597,105015,101566,87988,83606,
                80566,106799,20963,84638,118582,74142,29891,33231,74369,49079,67620,97314,58534,31451,28908,17035,129162,128700,128358,850,
                2365,7722,12189,3039,3776,505,6550,56042,15572,7657,9127,6324,67512,10990,27081,7513,7947,14520,23724,21729,
                25900,20328,35868,106319,27650,39940,13845,42209,85182,57706,8275,79047,31877,72569,45150,95261,102341,26743,35720,50484,
                54319,71253,8595,85355,110090,27265,22775,20664,35421,83927,83729,5786,91070,12374,37815,7117,71084,49817,82011,43334,
                121556,70178,24263,29927,14992,85346,92058,28520,47989,33350,72707,42048,7343,10954,43121,12357,53142,79802,24698,111798,
                92624,17626,23261,79122,37290,61031,33369,30220,22519,124281,36951,94867,74983,39329,22676,107677,63405,125347,101314,87736,
                72612,107781,83208,210,73575,55568,72265,85138,19467,87701,95401,44625,24536,83630,117920,37439,111440,54316,79709,64907,
                51794,92861,19744,109704,128991,128357,128359,1438,3245,5760,3285,10659,27669,30239,3289,9928,70323,10905,32274,14847,
                11810,5597,23427,3088,35087,18799,38902,58343,19660,28635,108754,82317,6482,48584,20141,95845,20598,46695,26576,43705,
                57547,34772,16210,5894,114609,16316,113683,91419,75906,6226,33010,88174,111352,37519,25017,40076,91205,10935,127828,80058,
                26900,75660,117709,47883,28101,8655,80664,109741,123173,48210,78484,19035,85228,27746,38766,74967,77582,11993,9644,59194,
                43532,101961,50339,55873,24004,46099,91457,50919,24728,17302,74434,117436,92982,20023,85466,28429,109232,48048,12567,72830,
                76325,42201,32376,64922,107640,63548,65891,48050,58672,49611,88794,40545,40351,95051,97929,91842,125691,74832,86227,124857,
                109663,104636,43833,100507,24110,33957,51282,125669,122234,47566,47070,85890,129239,128179,128360,1990,6315,8214,2604,1294,
                18648,11337,1126,3757,6952,11260,71668,18136,10158,14487,7142,25633,27773,2420,20945,7937,94076,72125,7916,27918,
                9895,62046,35861,61185,93437,15859,90692,5355,5016,25194,17483,47793,12804,115186,41716,91390,17213,65295,74805,3579,
                56100,11361,96635,48243,72987,18721,63843,12878,29248,38377,95520,59274,15113,37112,60036,20901,64057,40112,42080,70100,
                13126,26742,45196,120286,8629,49350,64524,36616,92314,27966,94917,52453,20489,55104,52000,72499,46367,14729,121695,50946,
                79418,95334,19165,83703,42481,27537,16654,109659,48108,18489,12174,52822,14463,84921,124077,82613,115034,35915,55585,66887,
                80724,95480,96605,103260,54125,16103,29748,119269,110933,87360,114271,82064,29530,84703,51978,120201,122009,93289,103724,84977,
                129088,128541,128362,515,4747,8250,12709,6949,6646,1656,12928,20256,6516,15390,14461,3135,50981,8013,25251,35005,
                10902,27793,19432,7526,4288,5164,28907,24954,20772,3407,8320,11523,15780,77895,41263,53954,30615,9660,14911,18075,
                91611,86414,92685,24774,33238,38723,17308,82185,102070,46280,37006,99877,39751,46093,17136,84894,20820,115053,22077,124938,
                77537,122927,59457,25220,31042,127637,94279,61089,79671,88961,30617,69125,107127,67221,72706,14859,44602,70018,56676,35305,
                72319,115029,105868,125690,17738,49247,25269,14701,30598,43834,108904,115636,56744,27771,117688,79322,60464,58907,61019,105755,
                6896,39286,116011,78035,29742,96956,26905,41111,20219,27469,17204,44793,51451,41784,111620,72475,78338,41176,33495,53645,
                88941,73607,45214,111618,62023,84609,94351,63154,129161,128811,128363,1205,2281,13254,9605,11273,10177,12082,10143,18989,
                63136,17830,4401,16618,14155,691,37760,7509,22602,18460,32857,72498,11293,62984,10436,6548,30032,13794,71389,68144,
                6590,5477,23813,75497,82160,116746,106245,15959,63580,12252,18291,20380,28516,6799,29847,68127,85539,124882,55695,126882,
                12811,20735,37735,92529,107939,33956,68294,65519,41884,32844,32697,29746,40951,28307,75374,16760,75537,116896,83983,80321,
                121887,96968,80730,87414,23186,100206,21546,35575,64990,59455,85404,121101,85148,110073,31471,113279,33022,33855,6859,70962,
                102098,94830,69276,36862,87326,17112,31381,55817,72701,95030,97033,18202,15941,29897,64562,109955,38864,116159,23096,112746,
                38796,86904,27048,52136,58042,74622,60113,111932,67643,70373,105816,55702,63720,6993,50884,8712,129181,128495,128364,851,
                8829,2951,721,25243,7949,4460,6529,23277,33141,15079,1462,13997,10785,12818,858,23944,5429,62034,20650,8492,
                20962,97828,1235,32568,73751,31756,64426,27524,27283,31534,16714,6625,85223,25851,12731,24944,47264,8358,18704,62575,
                12393,7988,120175,40716,23107,106583,34293,68692,81295,27684,13281,82359,121295,65386,122086,115772,42300,87515,29845,22003,
                24465,32794,68423,102895,5318,87344,118242,86182,59059,62637,41113,55672,38457,22488,46207,45323,46104,66618,81102,13988,
                16363,44262,83732,90941,38605,20186,211,38029,17945,105269,122981,60172,45098,107334,20821,96534,54104,23830,32503,25720,
                79182,23912,10343,112871,18569,35652,7751,43114,85126,11811,54235,25983,23802,103933,79160,41780,86785,126413,51480,118385,
                35660,107269,80648,112940,129022,128653,128365,1277,10451,2831,6145,4823,16029,22724,4016,7838,1827,11218,9658,4799,
                10563,2488,19417,105236,21145,4527,12549,25089,34319,1286,38671,60665,84351,33081,57344,30400,60181,12539,6767,3123,
                58080,114610,74638,101853,24604,91750,53047,3406,56933,30802,32054,3358,79408,48875,55944,55610,69881,43146,53884,69786,
                114695,100285,79642,31223,61694,55082,13049,34342,98056,89892,68401,21822,10131,105565,120893,72740,126645,56873,90896,74607,
                38514,38515,23479,27405,72177,125577,59065,49315,47069,72157,123435,32542,35226,93068,69714,30329,89918,60603,76582,18195,
                66661,104161,126292,64455,36148,17516,104392,124679,116764,22521,117618,102528,106850,44601,37211,39740,53930,43093,122892,73502,
                42213,27365,88479,126872,39717,37241,47111,50255,54702,76844,75115,62237,128889,128447,128366,835,5100,12124,3845,22619,
                44360,9489,34650,28794,22633,20368,8302,18615,13822,14455,53380,42090,1538,30817,11723,48769,1024,27775,13401,57211,
                50494,15322,19576,3652,25832,2500,60715,29969,28109,24363,91075,16500,94071,8588,33906,102113,68462,88466,61168,12996,
                59107,120111,10265,38627,21613,51116,57616,127199,45615,9957,22369,110916,44715,49469,18564,79889,13978,75696,115716,16431,
                5627,51881,74043,60873,91959,112354,39253,53278,36382,39069,20270,24953,17102,31738,71202,48744,31887,17982,40687,32185,
                42014,57764,51999,76809,14969,117691,24133,52877,68420,107038,21646,56256,117039,124177,47846,104577,70544,100339,113126,77726,
                99806,108815,74846,85485,43800,71152,67464,111336,96382,88814,123367,98458,55302,50437,125251,51731,41896,75135,120182,76270,
                128939,128796,128367,671,4445,6758,11295,7164,1891,2083,52013,7833,8555,71315,4820,20439,18658,111696,95111,4056,
                23721,25355,15666,36908,4091,18224,23356,31623,13311,17081,49163,97666,33406,17145,20055,28197,3027,100580,9340,29740,
                86219,24183,113011,73652,88915,23151,70346,108047,48562,127733,87979,66250,15345,79617,13687,68906,107610,3813,28978,45775,
                7504,25869,38415,68922,62482,56470,68368,58880,91472,5571,81163,43531,18833,59776,14786,111259,36007,25010,114930,52147,
                74945,62865,105623,44665,23009,59772,105170,71589,64210,34705,99358,101257,40948,75804,15339,82125,14637,3573,16947,109263,
                35814,98880,31894,78653,93379,10605,41225,24555,123459,62094,23638,29995,90935,45188,118217,70256,46702,85975,111845,122836,
                114127,47621,35624,14521,81160,23928,91277,47926,129107,128070,128368,611,4463,2912,5144,10510,26355,6583,5249,6820,
                3188,6779,30795,9643,12646,5831,8601,22962,4696,21932,45287,8102,19468,6783,56178,18543,7339,9022,104499,30192,
                67192,46442,21326,53173,21041,7906,29359,78205,29063,69657,80332,55169,19056,27121,41385,33997,41321,5417,59388,50757,
                43824,14029,41841,17756,101451,120814,68170,16843,28153,63188,26451,24408,90678,19241,106787,85673,57938,3651,67404,27804,
                106751,113912,72653,100661,91469,93852,56027,82535,41509,66219,18805,47278,29488,59252,44730,96814,113642,77782,87220,66841,
                77141,88660,51779,53983,47664,86199,56568,9170,71072,52314,111071,35939,22856,29410,31958,40008,52866,28321,119316,58129,
                39744,57539,45968,68664,30025,110991,46525,113036,126599,85284,32369,54910,95818,98451,113127,82231,129164,128180,128371,1499,
                6240,13040,16153,11482,14188,19521,346,8926,7284,39229,16221,78444,6912,8156,33088,3678,18490,18509,20996,66298,
                11411,23170,20288,54726,14717,43714,98323,8095,20673,47657,22740,41537,76762,5727,35428,65143,30852,37975,61415,126472,
                46085,9082,52522,8299,76813,8124,24055,66961,3336,63698,11772,29682,100731,7772,28618,69076,13969,49924,97521,117111,
                9563,31494,66528,50522,26137,15324,25151,124762,22493,53399,72944,43885,116042,83737,20860,22069,27604,55331,60892,21541,
                114896,88148,47114,12868,109864,9588,56172,42347,89678,14804,124296,77358,34356,105146,23784,45628,78017,92633,34436,112209,
                66002,16251,101144,111039,40144,77650,21036,113866,37191,16984,40377,121525,29096,20749,47226,121476,59523,96573,25927,56855,
                24825,125734,73462,55769,128921,128606,128373,4031,833,2364,5036,8628,11905,10980,31354,3998,9264,966,5115,47349,
                8613,23142,10783,13432,3066,25174,105659,19086,24717,28166,11709,27403,74000,29899,28318,22185,48484,3616,39905,20525,
                107441,65172,39508,8150,115359,74483,69726,43003,56222,58989,29534,90879,14294,36169,24693,75954,9274,29510,42695,105103,
                55380,27552,122518,87020,9804,7078,19562,88544,59351,46886,56497,71284,7847,76343,73608,107785,49919,11587,7434,59372,
                15216,37070,15504,21612,7275,102365,41653,50019,90587,26422,116356,67834,33042,65819,70872,91791,45983,87889,109014,125273,
                197,107298,125216,112361,77028,93897,63044,124958,36508,97352,72026,60730,34112,35360,110516,63383,69909,50306,43482,97395,
                87014,112032,124196,93496,121566,37038,50353,28046,125817,77839,84145,115107,129251,128265,128374,2994,6578,7681,4326,8017,
                7010,11250,11424,4711,1653,7341,4499,10375,7692,63479,65647,11802,70619,32051,26757,64390,18578,12486,19271,29495,
                71777,27205,11623,5862,49660,29976,18040,4150,16858,9642,21187,69944,13438,35965,1419,3727,23796,12669,56316,14390,
                103088,29343,20081,38498,68882,9422,8297,45458,111254,15671,38615,93719,19881,95777,35329,12438,21545,35397,111621,56122,
                60339,11923,65620,39296,52077,60452,47375,90162,58392,16853,87284,47228,92258,70378,24622,108407,34837,82828,92400,16333,
                80363,67163,20194,104816,112483,50565,15838,34791,29813,110263,62557,106009,31135,72471,124675,118101,122301,96766,66142,65469,
                90037,56761,89688,35902,118324,47318,67361,85898,46772,33787,66706,102483,123863,95598,97471,49420,48697,40074,117073,117363,
                129106,128632,128376,1069,2477,9080,8764,1646,706,23902,14725,3615,7111,106241,9297,89946,23550,3248,32765,25268,
                19839,15539,29917,84219,13806,11631,19825,9223,68791,24484,63581,103242,71699,60746,28110,22732,11423,62981,16609,48838,
                23847,76480,28548,27437,18863,45313,2059,31222,22009,56839,36516,97915,42225,51046,17074,40896,5617,22371,6091,647,
                4281,37872,14419,18405,29361,83801,21196,45736,120518,29877,42856,46396,30368,70877,56196,111213,125570,104706,53915,113409,
                14140,40166,40912,120890,67492,18913,8859,54840,75328,55257,118901,15218,87894,10134,115550,63920,67917,19619,18397,13807,
                47775,14730,114418,109359,92732,80177,76235,127181,60367,53763,76520,96680,65259,26491,13392,55399,102423,127683,27304,120268,
                17779,55465,25345,76274,78632,122054,75289,36565,128941,128399,128378,764,4245,7704,6934,3476,9509,11226,1090,14692,
                7075,12852,33959,5745,10854,36921,12047,14839,6104,22297,5096,20534,14930,13314,28071,18540,27247,4791,44153,46210,
                13692,35211,72837,21376,28502,28919,12746,92998,25055,32010,48163,13745,12479,43298,102448,116086,80947,12035,41064,106133,
                18245,58319,45598,121848,108728,77744,37056,42140,28403,18129,15188,98062,62136,21468,115037,55566,3126,123892,101594,67481,
                101497,42627,52338,75900,13913,76142,83454,29370,93950,72947,20217,42788,98045,75185,22514,79891,21425,111894,92705,89238,
                91235,100426,69794,20409,82035,12060,45533,50018,29577,198,88439,66363,79123,112941,102794,43328,67748,58856,40484,29636,
                43736,113483,123570,16190,52997,55224,68380,35595,121309,31664,117756,50386,61332,34591,123935,60160,129055,128807,128379,385,
                3292,3576,4273,1485,5887,71937,1383,4217,16430,1206,6932,10577,6708,6217,79690,23447,11774,15363,3733,23633,
                14514,25240,86845,9965,34873,4789,109900,37287,34509,37460,81530,10585,31077,32979,54410,4171,22191,50296,54149,74750,
                32399,25035,92769,64166,35134,47715,22152,56909,56080,114405,96045,31692,70788,5858,48451,55823,83471,72735,111813,105478,
                19857,63665,8966,37687,116127,120157,45779,24763,31517,18264,80373,120076,121968,21535,84500,81871,50555,56989,80262,57769,
                71574,46985,37868,47762,80461,63865,41924,77369,114250,91757,64131,42318,72207,47137,125157,3102,78337,82042,45600,7307,
                94734,54423,43904,100582,42832,106541,94891,110015,88086,101450,7317,44917,70850,59001,34707,126106,42626,69145,26133,69859,
                73196,82917,105779,123844,128877,128413,128380,288,22349,3661,2600,4474,1719,18290,38577,6497,4577,48432,18736,6584,
                24564,25233,24673,23317,2963,6476,25678,110987,39325,117260,25408,54350,117895,14470,10494,8625,26205,42761,52241,74653,
                4797,18934,25946,16813,24309,6613,63454,29625,8965,17071,77366,46354,24501,39930,13205,4922,64267,6300,109571,21273,
                38730,60553,41128,16462,6585,21259,108037,108239,98140,35492,26679,9141,96222,25382,18077,47245,41895,97259,126501,113775,
                18702,85926,43469,84330,71126,3058,42388,31985,56399,52118,46619,33919,109585,31393,28244,38337,127351,30053,105747,61173,
                37927,57377,96290,38604,122092,104344,119027,66563,26876,44914,51864,43094,61617,75645,22274,73845,39528,104072,88266,71903,
                78086,123179,127438,30918,38299,117162,18035,61371,24303,60638,52388,42207,129100,128263,128381,1347,3252,4114,4368,23295,
                19772,24847,12085,64921,8216,9453,40134,31434,10835,65980,63530,11608,10428,44844,17315,32413,20731,9564,2628,6973,
                41419,18595,23352,56246,63120,30513,35265,61569,86551,8307,122545,83779,123319,69077,40823,3773,50113,41618,113380,17957,
                26661,29249,32285,96783,111128,88661,113040,99146,58780,25897,55662,46834,39196,83642,119504,9253,73435,53605,7594,10995,
                71576,10718,118265,12277,29313,69737,73009,20509,24158,97430,63844,119045,57725,56303,36657,29997,8866,41886,68063,31895,
                112029,103160,121759,41956,73341,107154,115663,53231,49050,22399,36136,37398,69240,27233,68246,40480,93729,63728,58543,52671,
                26008,113861,39524,55267,14310,40977,84525,99481,59278,125612,28941,17931,127268,38308,77975,67408,125436,114899,33614,104300,
                129142,128056,128382,95,42,523,2816,22845,1758,18159,14016,10233,8037,1589,35086,11356,16561,16038,36106,4579,
                16018,28729,42281,1125,41001,9033,46753,36522,25521,41940,40465,13331,61391,85250,62777,83960,4710,22059,5525,51906,
                36348,35183,6101,36396,85342,77845,99378,62837,33346,75533,85351,19346,47973,81534,44485,78697,98302,13949,65887,90981,
                115314,104622,4039,24691,42353,65243,31145,95626,97431,115158,47008,82368,97278,79521,83314,9766,24672,11915,15092,67029,
                63815,33079,60534,89528,113067,103716,51566,93148,83343,90772,127819,112380,88685,82642,38264,106248,116682,72380,49562,25932,
                82720,91071,33413,30093,10182,52239,110958,113675,90834,95140,38122,104592,122488,36591,46283,4052,75350,98009,74792,32596,
                32707,110157,29968,123700,14246,60997,68829,19961,128882,128625,128384,2237,39,3672,4079,5909,8773,6897,7178,41401,
                16882,12020,16181,6367,641,49857,42130,17514,18153,95125,36059,10253,13434,36756,29496,7653,8912,61849,61528,54453,
                6448,86263,29424,26101,46705,14279,83187,59438,44691,5272,18514,30221,112778,40057,23052,79929,106160,73998,17098,6138,
                125950,16441,48398,36646,114403,39328,24921,67896,40817,28824,19322,45867,3282,50144,35014,50481,6839,94485,6630,2306,
                92721,23244,73432,26874,84795,97573,46392,90167,105639,19402,60324,85323,41340,66309,81741,105788,22854,53061,71020,18810,
                59787,102331,81608,38276,46457,36162,101330,37458,80374,38333,7663,28909,20316,87172,82060,5411,112917,56204,8892,112589,
                10269,100609,40371,13536,25245,38117,73511,44606,124821,6518,42541,105419,41130,42307,42010,127518,129098,128770,128386,1009,
                4731,16786,2574,12674,6904,19906,71134,7409,8348,19633,1663,22216,2865,33047,22463,17138,30099,24211,57395,41549,
                24966,26242,45749,51052,122107,67818,12006,56050,61490,10031,27929,36651,13399,23589,33857,1506,77756,103095,121913,13989,
                2057,5656,80143,10365,113382,60497,84465,3736,95642,116284,37504,27395,107370,12834,62173,20149,30122,30529,34316,46691,
                41543,7642,104956,112329,61112,44995,39044,31047,24742,27787,44098,56798,121620,16061,47768,65657,91181,92560,9746,85341,
                20987,92123,114776,109912,100918,26245,78378,61518,67560,74918,26906,30833,61662,86046,90893,29117,102294,122201,29676,18729,
                112403,119752,127961,12503,124846,9570,74843,58544,65459,127666,33505,89780,95232,32170,76669,54903,66463,71919,56964,119810,
                36367,100629,61504,114505,128868,128784,128388,797,1855,8067,333,5763,8719,19338,41589,4524,5840,2599,25193,16604,
                65783,5245,19700,11668,25993,90638,48142,26258,14458,2687,46127,39056,12354,17062,78543,13482,8557,19860,36470,33654,
                72943,30266,59143,49016,38443,9167,24969,127260,43164,68442,67028,77666,10666,93811,37513,84430,76825,51627,25936,4728,
                17933,16209,43183,57198,50400,30867,83975,7987,69911,33404,39517,102431,25104,15300,10145,75962,9989,15715,58607,29833,
                88279,92729,75878,71318,66699,77289,78927,75729,51049,44834,24323,19768,49950,53235,59048,34366,112376,21568,79374,61540,
                117909,49046,20849,49615,46360,93082,88717,47914,97646,95131,85578,43381,114406,75836,60248,52408,30406,117863,35474,47104,
                88592,60786,25868,126565,126774,120412,85786,121120,46310,105429,28742,77971,129126,128353,128391,736,3132,8205,9970,9405,
                10270,877,1219,39248,16273,23418,34985,18731,6564,15263,2464,14518,30835,2034,19568,11249,4121,5613,36186,27703,
                33267,7592,59491,11548,9787,17158,3884,44223,26634,25377,30344,42369,101217,127472,38762,62011,36414,32838,5009,64824,
                23122,123261,6679,30279,18957,67098,125166,61142,109708,8559,22945,108645,70405,41907,104508,59605,32787,100940,115368,70162,
                41913,13181,118454,44539,39136,29846,57462,57876,40436,63795,73060,70488,45278,122169,96776,112702,81313,127387,11101,79026,
                84841,50245,67793,44091,46393,35968,104843,24141,46758,13484,38924,30699,75271,45667,57217,38780,124646,31802,52330,107338,
                25437,61381,27364,119242,32305,5021,61248,71132,101839,40961,62221,65666,116320,110650,126625,88552,107967,112009,116064,12204,
                129184,128696,128393,6,4263,2859,4090,4190,7933,722,9917,7192,3533,43606,8059,11461,15555,9400,16562,15568,
                82529,13293,19083,3090,13487,69858,50300,108437,119326,11648,55531,19045,21805,22374,113555,47302,41334,7994,14423,85461,
                89707,51694,8624,13562,6139,7234,95455,50812,18584,5168,55979,12970,5040,122860,99762,60409,68334,58570,103986,26985,
                110129,48041,16731,24804,44388,24840,11819,20501,73999,75240,25263,21952,62251,41906,27494,75251,14100,25510,93266,32102,
                120692,122115,85087,76138,64296,48587,37132,15658,20856,60849,44411,14953,60187,103123,74836,16836,67000,11414,40910,74696,
                28930,37313,76130,40195,122554,68698,104384,49017,76379,120125,117877,47458,103988,57576,37738,77855,97168,19557,127895,86789,
                17367,61706,69010,115523,103169,114811,96984,39486,129133,128616,128394,1341,4181,1495,2534,5296,6338,1270,5847,5271,
                16152,24375,3505,1184,28487,20967,690,3158,37641,7176,5813,6868,4420,52070,26608,10075,18875,1068,18722,32944,
                10358,16189,28738,22290,60571,39914,34037,8748,111855,67945,39424,15101,66524,32495,99713,125222,41034,14216,100738,48582,
                15200,25496,117586,49832,31513,2861,59688,113352,74874,16782,82805,52186,29547,39275,17654,109399,23699,124157,20880,77318,
                123654,46636,29162,73051,36612,30545,20444,33363,51650,34922,101345,97652,25988,18034,48845,43445,32267,109070,63241,20556,
                30941,83256,25663,102101,15675,33629,89718,51263,69853,16930,71448,35004,100142,61207,87046,26645,60238,126823,83012,69679,
                93251,36111,74813,112366,52240,39269,124998,72032,31084,12087,102146,50501,104834,41065,63433,93947,128864,128383,128395,284,
                811,17603,7054,16440,30934,15011,7028,1636,12472,34555,8848,8419,20208,28249,23041,21422,25065,34306,8536,66811,
                3541,1467,42185,12817,29712,18843,46070,87843,16458,30828,30057,45289,63796,19044,61389,30566,35448,3965,40917,19080,
                12984,103200,61945,3334,78053,55387,7381,69458,24423,18960,12381,38954,54441,41060,107748,94584,9392,40507,57571,73352,
                4409,83914,25790,18105,103833,12125,68039,104203,16401,50809,77449,104325,2732,11889,3271,36548,107262,70289,68273,106142,
                98504,82729,68987,96306,36454,48942,126474,112436,37734,28931,31341,41362,20166,75357,57689,112388,42390,14202,117448,72885,
                32679,102582,47535,32738,83312,120500,29279,64135,105933,29002,74141,106588,96880,77450,82469,99467,63519,28808,27038,89487,
                72697,30335,59710,107079,128879,128798,128398,775,48,3305,8679,15571,74418,12585,1781,17055,16077,67619,5265,1423,
                29718,29382,52633,29710,13899,2824,3908,51140,3873,55175,64825,13582,33215,32385,19995,11543,10459,111478,98279,51100,
                70709,31835,63442,82549,57487,122495,27569,43816,4657,65106,28695,4397,60241,2316,24053,73240,83747,13572,13094,4178,
                62147,65298,112623,23925,11660,13679,2301,115284,49241,111797,48643,11650,10297,96874,11791,2470,28080,55592,27956,30237,
                125486,41506,55923,88564,118078,29197,84384,26640,46089,77671,94876,47879,112568,119394,51130,32222,104960,84520,91313,34064,
                99949,61011,55458,59029,89111,53771,22668,37964,105070,118109,24597,10350,89425,22628,67770,25715,29460,80051,40839,73896,
                95496,49254,84699,59467,93888,8735,107475,17579,45751,51811,102426,83883,129023,128292,128404,1760,2765,3390,9723,8386,
                961,3631,14179,5479,9023,7983,1835,2021,35898,9250,13327,9960,22957,4309,17961,45462,43228,4545,33221,14110,
                54659,14669,50154,3173,12074,53112,6935,1448,32931,105959,71988,11090,17772,8836,19362,90582,13063,127053,96405,43449,
                52116,15029,94365,12068,19677,85208,78752,38302,66153,66906,109946,88771,122230,94771,81984,61757,108788,61387,47987,45495,
                69543,77263,20611,63073,13916,46595,11462,69933,50654,34438,20101,111630,24093,41870,60914,44014,51021,92662,38509,67040,
                12788,71712,41042,85209,16722,6790,42375,42484,71798,62919,124095,108574,29164,102342,39474,59264,44253,108368,110708,63329,
                109081,54661,40080,11259,44661,59308,96379,109939,61976,115062,83123,127858,23941,121823,35677,55771,5782,19084,45219,124168,
                129171,128543,128407,1895,5706,7580,8971,4146,5817,62278,9600,6517,15605,7965,35322,33743,8869,5334,3572,6687,
                15471,46369,25940,10078,45770,2331,3400,3799,16818,14852,30037,11133,14112,38090,33364,5698,37783,66481,71240,40131,
                99502,37949,113356,37874,79216,27482,27028,5876,29026,94537,30872,91851,104369,94986,96557,107833,121686,44298,88733,69862,
                71406,76549,97249,75192,107472,84036,86480,110809,22852,53084,116283,80865,66088,125175,89307,27976,11422,20758,85951,123166,
                82059,41202,51254,100781,80705,53347,25198,58135,41980,25421,110861,14106,107474,116026,70496,53275,37197,53419,79328,12910,
                54622,98490,100075,38990,78173,24367,21930,88810,12206,119836,54393,91345,66021,54230,77268,46693,67625,12136,50426,93806,
                27266,113647,97221,41595,116330,69124,119321,39863,128121,128341,128408,372,4128,7009,9206,15714,6803,3208,16862,19314,
                23556,46324,11545,814,2631,6455,42508,14349,28334,31510,27590,10252,15689,74570,27543,38994,61477,49154,93994,4640,
                41070,23306,57514,10518,37304,4046,14200,98268,72610,29880,11275,85787,32753,10737,79560,38612,120037,113214,63054,116160,
                83990,52303,20790,7158,6438,69405,118316,9688,19385,11982,31743,79872,68025,36710,10713,53457,64229,48680,62762,110968,
                124975,90046,79614,70513,90654,5400,55217,55712,41197,109422,88026,97029,60065,36458,84612,27518,32266,36701,100803,96373,
                85932,95450,2546,51477,64830,121500,29866,59452,80688,60740,56327,63556,47726,99351,22683,18404,36684,60769,33069,21203,
                35584,17826,80364,24768,40682,69825,89428,120619,88016,18455,8271,48111,116314,28284,39300,84533,129254,128389,128410,926,
                64,12270,3828,12971,5106,23315,2566,784,9487,3718,8870,10994,63094,18690,24483,49462,29930,81983,35141,41740,
                18527,24893,3152,60861,20260,13714,18967,24900,50597,20496,24291,11161,45795,126637,56773,51118,34731,41410,63896,17755,
                35926,67855,41078,86086,63917,82057,35529,7660,29444,77692,16288,74667,65969,14563,18364,122011,15741,19645,19197,26731,
                72496,10003,66377,97247,50450,64436,28596,71882,93080,49372,85691,4421,119749,22023,7357,34472,51425,11598,112964,105081,
                64603,83258,20612,115457,78769,79515,82627,45123,52306,31683,14659,50196,15177,83697,105283,61990,108771,43533,14510,98633,
                34231,9810,51929,14943,32046,116219,86749,121290,87510,35254,29286,35065,35994,71603,21609,86230,108633,30362,45745,70974,
                87389,91614,76811,40066,129092,128222,128412,1915,4085,468,1977,2759,11180,1483,2557,9611,2508,15199,19134,14888,
                22778,39315,13169,19819,2646,2068,12440,11738,15983,36982,27546,42346,7643,26460,52860,22560,39882,38348,11332,83029,
                9117,43039,105308,32371,16044,21509,70301,9755,28432,55449,48781,116847,29736,11200,47016,30432,86456,4771,29216,106679,
                29731,33735,26815,57816,75474,19829,77346,43972,23554,15860,16811,78081,26142,19765,36336,26862,63288,115790,52721,19454,
                80227,19539,7863,84412,41226,62668,21325,19753,34423,104252,20879,11149,52310,122651,12680,7674,87812,67477,126707,64209,
                15745,96008,42917,68786,99508,28184,43557,21042,100113,33417,9126,50005,21538,127280,24418,33838,39713,102296,49724,75947,
                119959,122776,71242,61759,73332,12733,35942,81657,41504,31978,74485,83964,128938,128732,128414,1688,433,4941,2709,3053,
                12774,33509,13252,57421,30321,9945,12656,1260,6235,15131,19978,17789,2848,9578,37469,8392,101179,49552,9433,36906,
                58765,77252,33732,22660,11134,8846,13241,11379,45116,89583,17698,87718,36608,65630,16849,33944,30416,31875,109817,31467,
                50573,60395,54610,4648,41658,38666,125462,17672,44468,11904,17903,102634,91945,86669,43339,61597,67087,125490,17775,12556,
                71559,26671,30983,79154,42698,10910,91604,30764,31780,43407,14767,50114,28989,32023,23043,105049,42705,100985,41417,53197,
                65225,49663,28614,46135,49617,77739,46867,99156,117205,15015,115825,12924,58361,107655,34039,82178,102209,58801,11927,37563,
                51267,54611,60519,103957,28902,81481,55463,33224,79625,98922,66460,107122,110397,29292,72553,105633,72162,38886,100652,39080,
                129102,128515,128416,1099,995,4609,2410,4689,6025,15736,8753,7148,22112,11722,5645,27166,8145,13923,82438,9827,
                22510,71854,51866,27210,12982,27500,14372,38727,45298,84162,5955,6891,113187,21656,42757,94125,122303,25383,23729,34067,
                62038,89673,55681,75950,45322,31929,29971,29633,24250,62549,18640,5154,74232,14593,72659,68444,14453,74990,57146,116871,
                37466,22031,36170,28643,48418,108701,61027,18226,12004,112750,74129,43255,21247,30898,62487,43948,73507,41046,63912,73340,
                14366,14396,36376,13928,80580,58482,52253,97147,18411,10907,59406,43841,65373,28706,82563,78813,71196,57518,114529,16709,
                27710,73815,104087,50616,89601,108472,89095,77377,49769,122070,79796,11580,71408,112773,116168,36812,54271,117157,32374,35225,
                60700,108924,35597,67216,124660,88436,121310,48565,129187,128206,128417,6248,2148,2292,8147,9845,20584,23980,14199,108526,
                23643,14891,16106,8961,11497,32244,56197,42199,14115,8426,50973,34193,9163,17431,70630,92893,26703,47471,2492,68011,
                47024,36784,5336,48282,94314,67874,83227,4862,38638,84000,1504,25672,125430,117145,95073,43035,43178,40554,39839,41777,
                49264,102194,6862,11320,72018,37440,52224,22638,115263,69137,119029,113800,32841,26105,28590,74668,30821,91033,27708,100386,
                31987,56473,90541,36924,19321,20836,91099,104921,20388,81618,26358,78841,44037,63493,13172,15691,101425,67150,120492,84086,
                19870,22172,29493,34232,49620,35651,30439,96655,23598,87349,35453,18972,90868,63131,44708,123852,41076,104600,5424,62681,
                51468,33211,85589,95412,39716,64585,39447,108589,91118,52213,18861,89543,67489,49841,50478,16490,128847,128140,128418,1445,
                9000,3949,14177,5592,3191,11585,3217,5793,39558,11670,7853,33655,21002,15567,6532,12268,34488,6016,14666,5825,
                26170,10076,15537,117097,52446,20178,3843,7936,12250,73691,21664,107486,12284,46285,6902,84259,110686,115853,21358,61038,
                26391,18336,95201,2874,35872,35495,76777,49807,18047,56035,34580,39554,27704,58442,79801,46342,27093,59520,96006,119358,
                64321,90526,2114,74856,21837,55140,101828,94635,83379,27025,105486,22438,29043,39646,101177,124438,33146,11162,70085,78787,
                42483,29369,74954,77259,35999,14371,79660,77536,88445,59505,48802,67684,4210,26203,15195,43742,75074,34763,32681,87083,
                117017,75042,78088,49133,96977,27197,100407,50013,94997,74948,94441,93803,107187,104297,41555,21110,59138,38144,36023,42288,
                71681,79488,68392,111513,129228,128347,128419,1469,5463,8819,479,3166,6808,28612,14875,7207,15951,10869,10327,47641,
                9931,1250,6965,27946,5730,23538,24414,16911,52569,106903,99035,46422,11082,3898,28717,45515,17716,44911,21210,44673,
                43301,5371,50030,66047,40575,24232,51507,5703,68945,20457,40763,62964,43408,9314,85897,53614,63849,96707,34056,7645,
                8987,14968,32810,46325,71382,37082,114928,73210,55530,96730,34896,15897,51274,79666,35879,13143,53575,30498,85234,31943,
                28223,22679,8330,92883,121858,16418,48002,19345,18950,30840,92804,105736,14731,77781,96539,46477,119432,76233,25469,121161,
                115585,80475,59641,8526,55182,67355,82331,108246,81682,85415,17902,30395,27310,19931,121639,36030,125698,54380,59555,42400,
                105523,105507,121787,105245,37346,110469,117201,8731,65618,80670,59434,32024,128878,128279,128422,3785,41,5169,9819,9737,
                6776,38251,9757,1331,8281,29650,7602,32341,8396,12742,29780,5942,5481,30181,80820,29437,97749,15990,12736,20944,
                39357,3926,2602,69717,8025,6782,7369,11006,5801,13632,53704,72570,1873,108166,38714,7023,26066,98370,10012,19928,
                64505,9847,18437,26792,16217,61386,21202,72209,54618,107755,4652,13919,115436,67779,32061,2943,30048,34610,44483,121792,
                51597,58869,81214,40087,72825,75921,120258,118595,52695,36197,8643,72176,29887,53167,51190,25095,32355,49870,30583,57232,
                117907,8510,47910,62598,21714,51959,87705,37490,14796,78677,29953,112695,101201,10984,68762,28410,76297,30720,20065,94290,
                73697,26748,122684,53604,123650,61538,82573,94156,47370,79088,51935,82209,27647,28312,77487,44510,38054,110577,75347,119471,
                128903,128352,128423,1539,1928,6405,3673,3584,14024,3416,8556,7070,39322,24821,40511,1040,13925,16027,20236,1560,
                24254,631,17498,55699,7770,15743,15604,25054,51687,57752,42377,28598,2885,55710,5548,73119,3789,29656,4466,10383,
                23464,82349,43734,72604,72489,56353,42075,61162,83873,72006,17271,64636,69521,90021,12418,36245,57479,75570,32690,26536,
                12129,108139,11619,67181,104810,50202,110951,47923,65345,28997,103147,89961,21151,38829,102326,15404,23955,36443,16564,24701,
                78808,104748,114761,86437,97116,8910,30935,33082,117846,12487,82823,36845,39678,54358,48133,20639,102656,81827,63334,19485,
                88677,45743,55832,43759,25326,63050,62190,88448,108820,39525,124377,87492,29273,65195,12248,102902,104776,14874,85512,111214,
                80967,106915,71767,117952,54660,66595,76350,122120,129069,128001,128424,71,2155,12604,7778,4735,1226,1822,12597,13013,
                30784,8377,5873,8761,31957,37638,2318,8041,3302,14803,52659,18399,18086,98971,27212,23698,27824,5323,26486,47359,
                46885,95552,2889,54693,52603,35648,90194,61004,5419,37395,52605,16982,121061,2855,56830,35867,98417,33903,74585,15014,
                47691,12149,17235,49803,50433,46317,16769,26581,48938,31146,29017,101985,16916,19347,53050,222,18087,37503,71067,81955,
                22113,26385,62898,14386,71742,7543,72303,121114,14773,76288,21268,64398,16345,15288,58978,103961,86539,88965,123281,59490,
                33320,65279,30873,110908,97926,117484,62632,52904,84208,23534,65013,41948,23641,60652,27549,126972,23195,30101,123550,43435,
                88189,88822,53686,43042,47041,126939,44099,75789,57877,89412,66187,91433,35194,118848,81891,106727,128863,128499,128425,511,
                6877,8593,476,3557,5494,25293,5499,13469,11967,22898,9389,18171,3356,18628,49911,22729,77785,7572,18862,43420,
                18814,26513,21719,95067,24994,25605,89405,68843,21276,54333,25966,113935,32272,44424,12011,21117,43956,50756,41953,29929,
                19008,33056,24022,7224,53751,50489,5299,88252,42942,32702,13153,48465,73931,94803,38206,59740,10011,119779,120384,37068,
                51809,118994,19970,28616,50160,49734,44381,76957,60233,30789,51301,58138,104437,43148,40421,6733,32357,19439,81180,55594,
                44619,74039,76745,106865,106350,56779,44184,66056,47386,43840,38203,125114,105813,83830,30505,76280,55540,117502,49231,121134,
                122968,70537,82907,91426,56501,51879,54212,86606,89237,111258,82593,51121,62297,89278,5912,120857,44219,106017,113041,43790,
                78868,77893,110301,51530,129143,128354,128426,2231,306,8667,559,1648,63356,2070,9517,15467,28131,117715,9587,18380,
                20341,10595,39384,32665,52928,58792,13528,24594,106926,4564,17558,2568,53163,31989,9625,91872,33771,17887,28547,39553,
                12835,41026,55396,2675,78174,54831,35079,23527,41452,52694,119550,6870,60035,80676,63186,7944,17969,114872,22240,21341,
                19326,33155,8881,32377,122326,49166,47740,18242,110774,23776,37115,16033,13492,57642,34684,70443,36650,84322,122346,34987,
                50724,82342,32998,66229,10026,85145,112725,20667,10091,59304,41436,114884,52417,20057,125543,111585,45238,106620,31632,109310,
                126187,62609,46456,49393,120922,90803,30658,116432,22127,37988,126238,42582,93120,41292,78377,19229,112792,58078,98066,86346,
                47108,64068,15661,105958,33306,97038,91886,127426,68949,33506,108960,92286,129086,128505,128427,856,89,3417,8980,5181,
                20214,2342,11098,26316,10653,13801,3307,15398,5629,21473,17769,1708,36205,44743,19171,25125,9646,46265,14589,42495,
                39317,26117,26025,14182,123497,34150,11307,29575,39173,18355,52529,7555,21816,6115,25161,69355,14994,68647,6697,35414,
                30022,49490,36807,80158,67922,65815,21265,10938,65464,22109,24057,54433,35897,70310,117000,10399,82511,100430,36941,41045,
                22608,55780,91292,36519,23852,74960,50185,16379,42153,90610,47502,42702,98163,11368,17003,25011,101590,38068,80528,119689,
                74559,71033,71507,60047,34125,21142,24032,37367,116647,81811,70801,69671,21694,89781,61985,60293,97593,16655,125635,45909,
                19982,21280,63419,58772,104239,70797,42340,100782,77553,123998,3852,72360,85977,86013,95070,112349,67019,21454,69561,103639,
                129116,128146,128430,1192,1960,3772,11776,9182,9639,19186,22249,20726,16800,289,11677,20289,18357,13441,5428,7709,
                9118,47917,36468,962,46125,15313,23558,7412,2928,45780,7280,3951,67720,30235,8200,57254,61815,31493,30856,29305,
                42250,40152,67953,4615,12459,111479,73390,11535,37955,9351,27406,10286,28506,71304,80720,70268,44916,69196,20181,82862,
                21424,91478,8632,46665,112685,97944,79220,25007,22990,34909,126336,75369,65779,80837,47052,95283,12513,27013,125274,193,
                59383,125686,126207,48615,97520,123822,81973,94469,32477,84053,77804,126070,21515,123098,98250,74116,33368,110956,44946,25375,
                1604,48280,68946,120985,64491,23461,80867,124781,61232,53442,77097,38489,73291,93331,103463,18281,102270,104856,25079,65738,
                66562,36181,24838,87430,30276,12217,36890,111997,128826,128240,128431,1051,5103,1026,2581,56299,6162,21356,80225,4875,
                11187,95498,54527,19900,4323,8360,48857,24842,27733,14428,83469,19853,3714,19512,37827,39895,40968,27681,12615,4981,
                49994,80003,35636,58823,5122,5735,59190,7541,52151,53126,36311,94095,37733,29080,46138,4650,73324,112953,42309,100187,
                38076,76624,30479,17522,122920,32626,28916,114178,14290,108953,48007,91763,76979,95839,66337,63040,21385,14274,113444,97073,
                72372,105001,13382,18503,92527,49387,27361,70878,42934,103561,81564,32082,90104,17880,38455,117533,43213,36394,110975,21581,
                80552,31334,103777,68219,14674,118438,24764,34804,54713,83035,38731,72412,76956,69346,58413,106704,93021,127509,123369,89974,
                34447,68241,103815,34616,125820,19379,68342,47392,113743,38965,125123,13885,52713,25773,61913,30805,129170,128433,128432,990,
                1715,6409,9212,13525,43286,5611,15176,686,14020,7336,3591,10983,14681,98352,38128,17720,48914,26307,7162,24608,
                65086,30404,22425,30824,14894,2129,65768,45127,42722,16717,3404,17776,52562,13389,35143,14744,22365,78698,74710,25870,
                121039,22632,46042,89367,19793,114262,78010,51988,97032,12480,115324,8742,77023,50960,14634,69128,40954,2644,10033,45917,
                34226,21778,11594,52583,100103,6815,83086,47262,20503,18446,36708,59425,57364,25842,21679,87258,71713,81903,14156,64468,
                50021,72402,95328,88641,124840,51894,14897,111731,58638,58622,48888,48544,76265,91106,41171,83886,42052,115136,8696,103112,
                110922,78181,49083,63011,20079,68266,29039,51058,70300,115785,67958,71340,34709,71689,94924,110202,22352,79492,68813,76261,
                96604,30345,22720,99181,129052,128080,128435,660,1957,17397,3146,14449,21602,29892,7888,79043,23794,12993,12262,6924,
                26179,23770,5314,11110,12332,28835,26347,33106,40218,10195,7319,34059,37399,29137,34353,124728,15058,53330,20738,34932,
                70721,46876,24159,61961,16412,10818,90417,3201,23066,47801,82428,21909,49103,10772,11058,57388,32204,95926,80973,33375,
                22397,55383,73867,26427,45216,120555,26857,87672,28656,119305,61633,35027,124793,88722,31253,35434,31117,4266,85685,58318,
                34462,10871,59649,68722,24485,98773,27926,94553,73554,54657,93420,72828,87006,36198,63853,26297,16516,77811,28124,60291,
                94664,31861,14947,66607,27788,30342,48629,103960,76405,73950,90201,94091,50247,92088,56551,196,90662,82643,45831,67344,
                43669,215,65166,106132,116714,126384,97256,102546,84294,64761,113186,78584,128911,128090,128438,1952,2352,2775,9306,2254,
                5980,8337,17745,16126,17455,7370,16245,514,6547,56601,15836,8306,13915,9523,23551,3195,24164,33493,40708,27470,
                24202,15293,42756,26557,19752,18170,31862,28648,37370,71477,4522,83867,28918,32243,35748,30211,101883,9154,45543,35522,
                8327,29018,44943,13077,107656,3921,42884,63491,76810,34397,67596,16662,79386,92876,92491,96543,32908,26995,53455,43787,
                101383,26561,58268,48884,27184,48790,68974,7202,38441,12768,4097,55697,46043,35639,110114,99465,15869,120269,70351,19788,
                71128,25551,40723,57691,15595,37532,37702,94938,38635,75764,120163,61463,26045,105376,55517,15677,25640,41275,33388,26605,
                120599,25863,42999,28617,96316,15940,76782,29612,114933,79687,19555,56707,109801,91706,121334,117329,26789,91746,57629,43731,
                129252,128178,128441,200,3345,2622,3095,11907,16546,13145,4869,5505,50899,11807,25995,31654,15203,23215,13504,19747,
                45627,11702,16600,3713,44206,28393,4203,12496,32723,6446,30773,54994,15357,29209,63203,21003,79886,83712,111127,14818,
                44489,18726,37258,121988,11530,27420,55898,8305,71248,4396,7912,54334,85305,75596,43248,11286,65508,75405,10754,8908,
                39436,92162,7467,55813,67296,28769,44746,4795,66787,113233,52527,63191,78019,67075,68006,34202,66126,34299,85739,108956,
                127995,22356,21279,111812,59444,112965,47261,90769,117658,45084,127687,60262,87815,77057,63736,15262,76332,14691,21911,24124,
                24926,74011,93652,76177,16047,86592,19113,126631,24789,73064,69758,103411,73995,83875,126641,70846,55689,105753,25611,114625,
                25424,55871,116991,100975,99932,26556,84650,102908,128952,128387,128444,1812,5288,9575,9495,39568,664,12873,13239,9905,
                4082,70828,39962,24269,1947,53615,4753,36234,16054,5982,85777,113803,18653,32613,18068,25708,5034,79773,3973,10392,
                16340,13691,81252,29394,14665,17273,35786,43809,45791,55584,17210,20414,28007,81768,63339,54998,38792,125377,9802,16159,
                2493,52596,14920,67933,20029,33921,74745,67557,63480,100466,105018,71286,92930,41207,99780,40666,39547,92715,23632,118375,
                60678,94720,75058,30561,54484,98651,20145,127066,59162,65453,79680,108801,44624,101968,12466,28578,24337,81982,40362,219,
                102327,22375,19225,40581,104109,58967,98513,115509,42804,25836,87419,70653,34403,71656,105327,47351,117650,38915,14362,21786,
                67016,68346,25536,30924,99613,61650,122419,9342,32532,118512,81279,119261,120331,100322,86503,121214,128891,128519,128445,979,
                1527,6029,8343,7531,4476,592,1163,6129,9547,8449,11624,70656,19132,8929,2751,9479,27925,38285,21690,42022,
                11632,20518,78439,8581,6060,79383,10433,8585,47189,78533,3002,6031,45191,46897,6694,102091,79858,64915,48287,72352,
                74398,15830,24257,51579,42266,40013,25919,41792,58930,8531,46113,77095,18179,54859,54794,12999,42120,114188,11078,5766,
                6574,54001,75706,49000,57597,113057,118831,126793,34240,41146,107639,81756,10512,79926,67612,50299,33100,107671,96831,88912,
                15385,35689,77365,24744,38484,69345,54023,43151,22776,49484,115290,96937,66868,109752,27329,40455,18860,58518,35051,110599,
                29789,115704,127703,44806,91223,21795,46687,102892,49702,61353,84842,72284,18697,32085,26813,109301,56712,109636,56418,107975,
                60504,111603,47576,110200,129261,128077,128446,510,1550,3490,3978,6712,3924,57600,6119,1298,10880,5829,714,24064,
                2187,16422,22414,82853,5622,13755,35857,31704,61335,23225,29752,28577,42614,68734,93952,118473,21018,49541,63930,7875,
                61063,35666,46573,13549,22999,80463,72813,16993,9210,48793,27086,17699,20300,9973,2967,12023,81499,75517,105511,10550,
                54547,112411,22910,47947,81621,83935,81047,123350,18426,32498,39109,16621,4625,49408,105834,125161,37937,48993,59813,30982,
                14696,97941,10943,25850,25013,57167,101170,27112,75203,57320,49607,42812,17921,54495,64534,17468,80407,31996,22682,54353,
                108265,32290,29489,78980,74066,31852,25098,50127,19935,93505,28637,68886,27459,10867,28829,114955,40636,103025,36957,49404,
                23265,74214,45033,77243,114298,55109,101894,117627,57819,79863,68925,111994,128887,128429,128448,929,7617,4595,3186,6009,
                5118,18419,55162,15207,29448,17219,35253,10304,16981,9311,40445,14023,49157,39342,11289,3836,52797,13693,9735,5986,
                6211,25257,94619,49090,3909,14429,38946,14283,10324,4013,41170,17821,37435,15702,42452,2694,119283,37353,55947,79748,
                14516,23147,38878,89617,61883,101816,43030,37004,105312,62214,117161,72796,91529,104039,33821,68322,30162,39061,9505,9967,
                31425,95386,47384,66986,87909,70706,55598,90320,71588,121925,19294,110164,116365,26284,103630,18003,68448,53861,74974,59925,
                26958,54974,127024,34808,35621,37193,11326,13462,35049,83389,34771,117315,103789,18645,79366,121908,13910,83415,35734,24281,
                38097,15821,32531,117462,75564,91570,47017,87151,56157,88855,28000,60159,15748,40685,119615,103436,32583,35308,106321,108853,
                129146,128630,128450,1901,3277,5161,11533,4253,3298,17408,7923,30988,6439,8605,16966,22143,22539,1273,6845,16381,
                36824,17561,18717,38647,28911,35721,19794,46449,7326,96859,55103,3547,31422,50003,55698,86265,18650,7258,39935,31868,
                19611,18200,15907,79619,79981,24610,53345,15848,54824,71293,95451,52190,127677,34099,29497,18764,8744,39201,36505,113476,
                123366,41596,27523,43509,59974,124604,19494,13873,19777,81938,12812,93967,21392,84591,33393,80157,33217,31745,100147,31612,
                22789,95781,58239,71292,89633,33212,110476,32660,11970,53573,2696,2429,10829,60498,28597,16620,92323,90071,24513,55521,
                37753,105964,36423,31156,37681,18260,34965,21488,79732,85498,70699,82270,65793,99980,20365,112894,68298,82341,62302,21116,
                119443,39840,37576,54913,119639,77175,116228,46872,129121,128642,128452,2613,2771,7492,4774,9078,5936,13548,7958,22859,
                16317,93136,26432,9566,21607,21170,36903,26956,32890,4290,14821,21842,15163,27561,29490,4580,49392,17970,32040,14746,
                51136,23897,36283,78935,5857,12712,50431,76295,27592,22427,58732,8672,60794,22924,106059,27812,78167,43460,1595,22610,
                29287,32283,107311,20082,65833,115157,86524,39823,19691,41035,95092,127520,65411,92238,18088,46250,13457,47316,40311,8858,
                101111,3751,45847,31710,108455,64345,91914,6136,32160,31661,42361,24929,49202,28033,37591,98446,50093,65368,22712,91488,
                85218,12394,9039,122686,37726,29609,21864,98359,16502,17045,90905,119684,111332,51680,21004,32964,48180,78668,85306,55208,
                102198,44779,91991,81584,98262,83281,43207,18064,10840,105191,96109,47274,110489,115219,33886,70616,129229,128673,128453,1162,
                5080,17942,667,3810,13654,8308,3777,9296,1200,10137,7812,42127,30670,3050,44961,75598,35563,8566,29339,20627,
                23856,29079,23765,36863,36397,17871,702,38470,15590,7017,34964,19993,127842,51433,59983,16339,8310,95372,21169,121459,
                41179,30629,23907,45089,4260,30532,9629,97125,31386,42738,12974,6610,14103,35380,111671,69682,28686,14506,93262,32329,
                45492,57948,28339,85198,109578,3169,27503,69045,67709,22641,32323,60229,101464,56679,75738,91309,96940,86338,75956,90241,
                33076,109002,19678,36438,107246,70651,11480,66040,9423,64025,124761,42403,38428,10708,74173,43232,32161,42073,32638,42435,
                100966,50331,7568,108219,78390,126945,46585,99603,106058,116915,20305,68103,125621,38798,98178,91558,127016,71624,93693,24381,
                96672,125332,108015,98800,128899,128689,128454,944,2573,2753,6391,681,16319,8740,27673,5364,980,7499,33165,12919,
                26042,6473,7427,96380,87790,12423,27004,76256,6875,8046,27680,24456,10977,52332,4345,13736,28566,38313,62514,12727,
                38655,34973,45836,15311,10201,89797,31190,16237,75920,95206,29046,38447,5753,83080,112912,54206,123745,100461,94298,121419,
                17648,107074,43715,49501,30864,88583,38161,34756,43572,29152,33795,21696,4716,85562,12877,71341,52325,26393,86035,74209,
                65559,14507,16488,48634,124087,60352,105847,66656,97027,98251,73406,103079,65545,80035,123947,14063,62815,91653,33535,50790,
                54711,20476,48044,18556,49781,89516,119796,18459,15049,95468,60939,94086,53038,61196,84766,106471,72834,108074,65159,58666,
                52506,70754,115292,64627,54317,60988,118554,63792,40105,74379,119807,95979,128979,128332,128455,943,1836,1032,591,9693,
                8947,10466,14961,8363,4509,13009,36452,15778,28946,10774,5984,27744,13859,12028,9930,16243,19758,60183,65829,10106,
                25485,49276,8686,11255,72333,107766,66750,6366,7096,43168,120299,48406,28951,32904,73668,56044,19491,62576,71026,8089,
                15413,112314,61075,25753,58573,11898,18294,111667,109750,24270,54876,66616,112837,46521,9584,21083,124078,60374,11838,126470,
                82020,36772,69896,2957,126326,41625,73347,71629,15973,47531,220,105162,3304,45040,30415,36593,13861,82036,121874,35475,
                64274,38781,22083,90919,88620,80121,10022,96431,57195,40437,107020,117855,118021,63741,112762,35924,51449,77368,64757,126223,
                65781,48631,114595,53475,30900,118045,106523,25336,64566,51548,44290,25159,103996,16908,42879,98715,53681,66826,33016,78529,
                128875,128486,128456,2280,1699,21021,11592,4442,23490,19212,9113,10212,15187,21872,22050,6467,67365,43655,17417,72093,
                17246,28301,15478,15111,24983,40922,47494,39117,8194,15156,37136,101124,52420,5186,35450,23778,7948,38357,9719,43332,
                39169,56423,28750,86753,38964,36803,12689,46072,50449,21394,63618,50050,106067,17747,107980,7447,61052,103591,100799,77002,
                32268,32535,27103,47011,35936,116654,90845,14513,62421,122960,33792,44702,31878,110431,3436,33548,121737,39700,42173,111916,
                41817,18762,91768,116153,91826,8082,40132,59134,95493,15574,29200,83366,38417,18120,51246,41666,79004,119035,15486,93924,
                61297,104294,79489,84603,121877,117457,23792,109172,72178,28817,114998,88057,125485,95683,45913,83913,79823,114034,76539,85114,
                98803,38830,52361,75566,119937,24589,54737,122951,129209,128680,128457,1328,5880,2105,6816,3947,7194,31903,6414,1285,
                15850,14192,29987,972,20282,28452,107548,22911,16192,18738,23989,34733,1511,32953,44108,23006,13196,74998,18444,124340,
                37561,39821,47828,27837,57032,26745,114803,4848,15000,26319,12056,44040,38072,37327,18689,5948,36018,40005,44935,42923,
                87251,45291,73667,27717,76441,76157,29414,30280,16174,39812,115513,76398,32805,16931,18415,9635,104618,85191,18835,15547,
                84817,88385,16492,23609,125968,122405,37107,13719,98665,68581,123523,28021,13245,80712,18772,25429,21914,29284,86069,93687,
                38856,17944,22692,64000,40030,68384,22913,112580,35176,93144,24227,84047,113026,40487,126746,20001,43303,68929,114727,120899,
                21800,108021,54609,77325,49628,40506,82400,125886,121931,56220,108001,64812,50281,65747,95944,41662,129070,128356,128461,1484,
                1018,14099,6923,7911,6179,3687,21505,14822,7066,1986,33225,37465,4286,67908,9861,65972,34570,17073,35201,3455,
                37153,42212,12576,120566,7794,11380,10468,4062,38739,31465,35320,23595,101070,56144,23616,10016,59589,29512,47736,118945,
                55298,14810,69755,67814,43345,34281,4781,13532,106553,13782,34449,49471,18298,29556,126427,52405,90218,72106,21190,110623,
                93202,33098,32398,102071,21350,26003,26780,6062,51704,16387,9114,18039,5509,108073,122766,79915,31785,59315,111384,37744,
                104955,33254,55318,60068,19712,8354,66416,67436,36882,72595,48535,125067,54284,9261,90738,21007,87051,110328,94789,21111,
                98089,86208,63753,108193,92035,111589,27448,116577,55401,13224,87150,68466,78741,60440,107820,110611,110984,98554,31102,41199,
                63777,101673,68301,58816,128895,128159,128463,1117,4682,1520,12787,20513,9476,17822,1583,522,10701,11477,73438,22673,
                30494,43085,3387,37599,23760,27034,80701,59208,69782,10915,7048,93033,16864,14851,29184,4268,30839,38854,61271,98547,
                30379,23289,16810,20019,66105,3319,4842,58686,108179,103317,83383,43427,125128,13444,126780,51763,62410,12363,15527,11910,
                106633,8906,64105,98930,110229,90409,62042,3564,92332,102139,67461,96347,23763,29141,38753,93261,37847,76258,27555,74923,
                45929,33577,33801,115497,43935,76455,27118,24894,65623,23329,81345,21576,40980,52849,58982,23607,112050,94028,16756,52739,
                54264,3364,18002,27611,47252,51004,70168,51311,108679,16374,108024,92889,38935,82250,17827,102154,33529,79985,120411,55954,
                25381,62513,123418,33091,110306,108435,65028,48303,73592,49140,5032,99723,129095,128209,128465,1606,3605,5335,22377,6672,
                19873,16584,8734,34566,1095,24072,15484,10107,46451,19525,17872,29057,20583,12699,30223,24858,10901,26553,105807,37376,
                21695,20634,29698,50464,45034,92413,6310,41845,96396,14040,78308,83542,4966,6489,15794,54223,15817,30582,31760,20371,
                67907,57322,97313,40219,32387,22972,43747,46049,70436,43418,51187,19274,28022,12482,64391,31811,24572,23933,65376,68197,
                104231,123755,31613,58695,114568,7999,59381,37086,126738,11186,97595,48819,76773,49776,83391,107538,4137,50134,95139,54586,
                88419,95867,87674,118520,64771,84811,58275,110776,56644,80124,13946,46874,75097,102163,36746,54733,92678,79961,123658,22726,
                125334,102377,69036,32419,91540,102972,21649,50175,78904,100896,111491,30554,114608,95525,49739,100792,58131,37478,30770,44848,
                129089,128202,128467,782,6219,489,6830,9544,7366,9552,37899,20823,1151,13747,15761,16553,9350,14726,23911,8513,
                40714,34173,14221,90408,21040,20773,30137,18992,26669,9899,37494,30915,9159,44303,31269,101096,8606,39165,16517,13304,
                10613,19923,27445,67457,43594,41936,37588,21474,37228,40607,37997,50145,39363,103610,14931,8533,121816,45446,55089,11059,
                26629,110558,55277,20519,87285,35667,36955,58924,32635,24746,46688,33703,73760,82437,84139,36276,27244,42721,18963,26294,
                121841,98879,36390,115846,20533,77634,12861,94313,73634,120990,58307,52158,83817,66154,72874,110672,39559,73299,71834,105442,
                66159,93668,79939,114084,89361,40273,25004,89581,64070,11245,113961,125568,79253,106144,68637,113607,14819,82925,69677,25797,
                116564,84644,116768,99050,124276,95172,52294,26078,129230,128439,128468,983,2113,7139,58086,12743,9336,3553,2939,31376,
                40780,20232,27296,17103,28878,32578,83333,65876,10669,3176,2945,15340,11276,21528,82323,15833,27226,78461,124232,3242,
                60347,30738,120525,35052,32057,9259,49013,18922,24861,10672,52913,31060,75679,75795,51960,5145,113913,101973,31915,77178,
                33189,36437,21880,97550,25560,74743,42728,14733,16356,29097,28945,62764,55881,101859,68679,59829,55255,102237,34789,116393,
                15998,116722,102690,110522,50561,48592,10945,6784,78837,57990,29916,98654,108974,55393,46850,29086,25092,22187,3705,113686,
                99111,114881,74526,115106,53428,126172,62417,42329,57658,102925,36006,22786,99832,84574,25959,119621,86074,7328,54292,95897,
                79983,30356,98591,114823,48334,11491,106770,14761,105290,109964,59668,124216,120763,63237,24951,59751,129256,128693,128470,864,
                4366,6026,3065,49756,8183,14297,684,555,113144,15225,9875,5711,21516,31151,9491,21172,10073,7035,45869,29487,
                19222,31744,3527,12137,14832,14379,17610,18616,56674,35617,2047,34691,13292,75064,60105,30052,88387,111357,33019,5443,
                44012,12967,21533,59666,82109,40298,35147,9081,24398,97630,124952,62803,41649,7395,7711,29492,117215,77653,84915,57450,
                25833,49749,120646,103119,38179,67503,99429,39710,44877,81489,98227,40449,114197,88450,46201,80944,100670,86583,75797,62052,
                32935,18117,18652,42795,45957,47900,105911,22016,67380,87364,108172,67579,18183,63434,113776,114287,64697,77493,36337,5340,
                90387,55235,104793,100805,90270,76908,30613,57360,109931,93143,55029,4325,49143,62208,91186,58653,12997,40735,43588,40795,
                73639,69796,88223,51503,129123,128587,128473,1173,9450,7115,10607,15891,24963,1543,13987,26758,12715,5671,62515,2031,
                21750,12187,7053,19950,22703,112803,49022,24111,80397,21855,13515,21491,26887,108288,53603,53072,59377,16523,32937,40021,
                99739,77772,30588,56262,81016,5907,41475,47037,11649,113307,21869,18588,114086,4639,27890,52283,30108,41138,55502,49944,
                43401,96576,12055,49349,34849,92956,18407,44195,122958,26086,23252,66035,106147,30489,68142,84949,55956,79067,9004,114018,
                33540,30975,51453,69557,111796,32927,110225,57863,35268,22395,30249,73223,89654,18789,41099,90501,35836,93290,108146,92046,
                30077,21359,62805,122356,65867,26440,25670,91344,101489,95054,124957,81739,70462,47094,10430,66537,19733,19974,80025,57975,
                44331,85352,101696,12933,127973,65490,89821,109444,95301,112482,68438,124669,128949,128227,128474,6403,2786,7450,8420,6394,
                6152,6989,9581,4465,6534,6515,17725,23007,4179,29285,70412,15129,9824,16368,64871,6756,17155,25366,16330,32260,
                37411,21627,23198,16156,57517,53683,11654,43798,4450,104613,17500,45772,46148,19901,41827,60929,68592,68953,40709,65729,
                41932,19028,12527,37845,21298,24758,63247,106344,25396,34712,108783,13834,39582,15125,7092,95307,55876,106367,31769,22640,
                63660,103306,59525,104844,2849,46659,20109,52009,124567,31800,57874,113962,78280,74765,93225,123923,56208,98286,19628,19445,
                13795,45304,23292,48720,83834,116360,113283,85642,41952,106986,85530,29926,89690,37233,22666,25392,57939,102368,9879,44318,
                82006,28980,54727,123815,35319,54336,26530,95984,27637,43576,46281,46694,37456,56937,122407,37960,68535,73638,20354,42159,
                129085,128118,128475,6946,4167,5864,4980,894,8824,9390,9909,10323,22954,3283,45140,25517,9951,60633,21361,960,
                17378,1592,12150,12599,37351,26154,2719,75266,56224,22741,37015,79451,25441,27747,18383,5259,29048,76188,66505,118470,
                75928,35089,82322,5447,5625,13530,45881,93583,20430,90478,55985,29869,32745,90323,19339,119114,74796,72767,92223,20676,
                119661,85135,3906,87526,120130,57934,101996,8937,66282,44003,76744,22323,19651,126039,58210,93853,98274,63248,27485,63327,
                50291,21720,2049,86247,99042,55020,89324,37303,26048,93964,80348,90436,38802,87626,98386,32446,100225,56318,78078,127953,
                35880,43078,35199,48204,23707,44816,70474,68148,65400,115554,54664,26763,122842,83501,113608,67195,24583,67634,92387,66249,
                90443,112216,67960,54734,30925,84991,58682,93623,129137,128471,128477,905,606,17714,1631,316,4576,54972,5646,7025,
                29294,11041,33352,14128,28231,854,21118,2438,43697,5330,5757,4971,12044,39996,24541,44953,37902,44205,21494,13512,
                5348,83944,3352,27355,13400,31722,42124,27952,41532,99884,101940,94587,61533,23150,99742,94051,102482,30938,14986,47610,
                36656,6605,12443,78096,33911,69411,92234,6826,49942,86500,41717,8143,12911,52804,1569,51406,85106,64466,25757,17658,
                69946,44295,79176,72077,124246,19962,36681,80061,64305,5023,76308,58389,54860,49152,84215,8329,59793,19289,61856,87911,
                100986,104581,17581,40034,7585,76221,66276,55068,115095,58005,92680,51846,100691,111694,84572,5141,115098,77841,42629,116715,
                25009,126035,107714,118017,120356,23930,94983,23937,51790,82045,60827,91718,30888,60107,103415,100734,128982,128156,128479,4184,
                1730,2738,8289,4218,8235,340,2758,12592,2193,15636,1720,48967,810,38322,8855,17540,18553,17934,21458,83652,
                84311,27689,3384,33147,2150,65290,6971,57699,25867,5695,59013,12287,29787,39750,71752,12647,47357,124819,57491,54108,
                91891,101842,31186,95831,50672,72785,70077,24239,25924,32950,32031,116908,31456,64685,78240,31602,92492,32934,115327,17116,
                101654,41629,25133,36976,42907,102063,114684,53856,30350,20202,42809,105616,102970,108345,125468,80903,121924,38853,48115,28646,
                63313,54370,90345,15750,13799,117918,36944,60411,21204,127254,60764,65504,47244,55054,83931,46028,15802,94237,94138,31481,
                79468,56514,47992,110692,75648,90719,49868,12071,101884,34113,113614,118284,100851,65796,40096,45634,35190,99125,94971,116656,
                111877,47329,60275,110932,129066,128238,128480,1309,1132,3920,3710,9372,7552,83692,13098,22650,293,918,17000,24533,
                12066,17831,89652,20543,23095,6961,42904,4131,64054,60377,92852,1521,50641,35129,14132,18605,27587,6256,3858,9774,
                10700,78288,81776,31809,27099,72451,16032,52054,24041,14026,8548,114652,19513,35013,104295,17344,39924,55276,85968,3897,
                81133,13867,59765,123669,29998,89994,77973,51023,7544,31288,77610,31144,55159,109630,12688,75589,36024,73222,95769,82090,
                81925,45604,95661,5977,106356,48543,22606,16277,92477,22747,25101,106851,67207,80809,38650,97896,61268,44996,38132,26517,
                45444,35393,50401,22877,62437,15112,80043,36567,30965,73967,106841,97436,27163,78594,39773,77616,84564,111301,16840,90414,
                40635,28457,64159,103522,35866,73100,46591,28764,46419,63139,39966,115450,129232,128285,128482,890,6362,371,537,9051,
                5669,4601,22698,1625,12843,13771,5775,88908,23931,15789,68434,18270,25880,25431,20191,68532,6721,16770,36489,36572,
                29049,35878,13150,16158,23183,5896,34574,28864,112889,22669,20359,30160,69776,37322,36662,12666,8387,70491,27743,124995,
                76715,65020,58260,97093,36056,47877,10163,37981,94398,80196,40905,99818,40739,42516,34198,26873,122325,12965,35551,16407,
                5626,38643,63232,4005,19298,48134,127815,98327,97618,21152,11856,46862,27418,41498,99602,34471,54984,37906,126017,47275,
                101542,55814,32509,57400,77429,86842,39556,42669,32233,24762,69565,28377,57638,107771,72789,125659,34867,44801,42065,99070,
                89824,66977,106306,27801,44130,37453,96061,27877,32373,30438,73132,65248,116221,127639,72511,27003,54951,59572,37768,68140,
                128892,128079,128483,2606,4086,10411,7717,3098,2482,8176,14348,10228,12379,2383,7425,22648,12803,13408,21605,21878,
                7432,16166,10572,28845,8639,23077,28029,13671,68081,39555,45759,11917,26722,66858,105416,49603,37449,10968,4585,29300,
                19643,29166,14345,6336,6326,72275,26963,11961,84552,53598,34795,5550,21981,60088,8447,107466,66003,31628,51027,34277,
                15975,78759,40422,86138,18552,111339,20809,89593,16943,31653,98538,79788,68885,83478,32718,55218,41825,120361,96351,60306,
                22434,54015,37647,106605,14801,11445,30271,7618,10991,31536,108257,52807,54559,31549,103296,105380,22842,14660,36559,119630,
                57472,46582,108700,18297,102715,42724,26257,57561,32823,126919,17778,57992,90097,119376,47063,89573,54512,84937,83472,125438,
                34828,67513,43878,115865,91133,30811,84131,65030,129196,128711,128484,1752,4772,4619,17316,18571,14532,19305,14452,51388,
                18393,17212,41218,17726,8509,4457,3743,13896,30349,7840,13648,24786,22781,107701,11492,32149,13527,48038,25330,118397,
                29597,8241,23440,76234,59931,114830,29937,30581,36698,3473,109589,55952,9410,17593,22145,12632,35358,101987,31392,22896,
                50272,41592,107529,5415,11479,74413,65731,24460,52497,22658,57914,17573,50008,92580,39185,7705,54318,98265,36357,105780,
                98122,35130,112150,65692,35167,27856,121021,61671,40430,84706,12080,116562,67645,46405,118268,39058,51015,64717,27373,62521,
                110633,13526,75228,24997,20770,52717,51485,42138,31345,21511,57963,116803,12453,100291,95129,24340,22474,34095,127849,121336,
                109222,39336,76461,75107,125465,126798,68527,17056,26360,47990,107669,37919,61122,77942,84579,118458,129259,128713,128485,1002,
                1042,6406,11104,1290,27764,10461,77635,95850,866,14783,120043,24839,35215,14085,7757,16088,21519,8468,55193,19773,
                22805,29723,6681,8002,38848,101377,50814,12705,12985,32492,19152,3269,49161,11084,65351,59926,10588,2548,83600,35437,
                76538,69481,26423,14163,65696,81107,19307,29158,68316,65138,27974,18099,111657,19501,20842,100968,80220,64234,112666,50229,
                22072,26982,121062,81300,78220,10120,55627,27865,87216,13420,30715,23767,124299,62330,45825,59267,93543,121791,8160,48148,
                127796,55937,27167,67876,29670,10922,113623,4994,11697,72854,21904,42088,46650,81156,124794,42336,71170,108669,50864,125380,
                106540,77725,37036,100004,17810,32636,71715,79526,13246,87732,123742,11884,62748,14609,104798,121260,31851,68051,46841,37933,
                12994,81453,74442,89750,129019,128397,128487,798,6042,9132,6177,21418,35260,460,2439,29309,26246,9497,36914,17856,
                27963,29821,35137,18930,40637,27409,40300,18631,35020,14046,63578,6983,20764,53075,39902,8917,13075,43727,31039,19065,
                24500,81357,76085,100943,5331,22367,19610,57574,9947,43432,37691,84899,38444,47904,37317,49561,28775,87710,81633,13763,
                47640,29126,38503,40681,55541,52664,125367,64973,11617,119352,18135,126827,84530,13684,51773,87328,84803,34271,84068,102414,
                117712,56161,33004,11148,34980,69982,37378,17812,56603,107515,96810,117362,32006,45324,38437,115253,27142,69271,100626,25818,
                116453,111150,38895,75546,63264,46703,74139,50722,77522,109384,28161,24955,55651,36088,62403,25608,126664,48065,114172,94509,
                48272,47239,64810,64692,103592,63472,100605,12205,105897,121586,93408,33722,128858,128143,128488,786,4099,1281,44,6616,
                9808,126157,17840,6992,8032,9829,30299,2512,16224,12333,10338,16326,12053,25866,79233,55409,17818,27019,8043,7724,
                10367,13431,17627,25134,16780,26376,10749,5546,15162,41518,103807,14795,63206,59338,11242,102293,3691,42793,33968,104321,
                48575,32825,24389,70220,49727,24038,33135,12404,54365,14253,118170,19474,58858,45639,101033,36254,21637,115505,113371,46974,
                55532,14854,90785,26450,19055,28785,95659,57796,14492,114719,90315,13111,8798,26675,51712,21216,59716,107752,86250,70569,
                40064,104994,109853,49970,19878,29585,42540,91204,44869,56750,49909,80708,69301,51751,65495,46212,29183,37204,67653,24204,
                40800,100515,69832,45672,98311,32126,88356,116607,26104,33917,63015,29077,114221,62999,82488,37243,80001,122823,54548,62192,
                128940,129265,128490,1883,4611,4961,1775,17754,11168,56760,5452,25126,10414,7743,106821,20325,8018,6341,25896,10164,
                20237,4443,7153,13742,20332,12097,20782,48778,23311,8357,12328,64223,28744,43984,24575,4920,72159,21807,50336,50152,
                24043,41191,21523,56682,108778,56574,29420,36823,9585,72648,51943,64311,52878,9750,12823,51022,69506,3850,40374,46710,
                68240,50629,42186,108176,92960,42542,29984,35138,28944,7647,44742,17854,64879,93422,55728,6452,35526,84206,56333,97858,
                24631,36592,91655,120427,37889,25891,46428,42731,49626,19422,43504,100137,36051,12579,49599,57333,124911,31490,31351,89907,
                37028,94491,95481,108378,125848,44976,51702,18545,49018,33117,34669,41819,70557,113355,101543,51556,42327,89181,54297,111080,
                58475,101513,75215,82261,39088,102906,76417,120440,128460,128727,128491,2448,1780,567,9670,10606,9636,24670,19972,4147,
                7135,23668,10862,54926,55908,23717,94916,33429,19532,18238,35900,48985,5253,54580,9805,39021,61876,30591,2589,31204,
                15747,5924,53537,33811,52806,6741,44929,15307,16856,21617,69551,81385,53722,5068,20582,40252,45830,99274,33690,10615,
                22865,63742,23190,66633,88795,25812,32966,9211,67772,18675,66499,20127,45042,17601,18011,111829,125489,2469,118621,116784,
                19495,18832,52304,33638,68520,50520,59686,32726,12427,14671,53474,50083,110238,7977,31200,127248,23166,50302,37382,83980,
                71789,34538,43931,60387,90257,123680,61594,77215,114490,28299,126185,31185,67553,59382,50647,48564,73935,30339,56363,50010,
                74699,13967,70561,65354,48178,123504,46051,65274,31556,95877,35182,41274,92141,46839,32842,64686,128919,128687,128496,907,
                12951,6212,6791,4985,624,16028,23809,20685,11319,14256,17543,8560,19979,12833,24147,70475,43282,37707,23720,20539,
                31952,5333,33578,13305,62873,8088,25884,101166,53426,10483,84553,62706,61907,11328,29940,24542,53591,10237,34248,53559,
                53694,64702,14416,92164,76170,29996,14862,62586,25662,106538,100635,15006,13440,22180,119232,80749,47097,68996,102985,96832,
                16705,68819,70186,64709,109947,46674,54596,122751,27001,83901,13360,30465,66022,96608,18073,75342,50542,36674,22455,14950,
                35364,126460,12468,7964,25972,67004,59651,32527,35930,24103,31931,12752,60020,38692,13109,108356,72541,23570,45038,22870,
                54374,76983,123177,24315,12127,124030,69477,41442,77069,17849,14680,57967,54852,66442,49886,124931,100208,101478,21331,37040,
                72540,14173,59391,62232,129041,128310,128498,579,792,3351,4508,6118,10317,21965,38593,2902,21870,12745,16051,26926,
                51372,2258,1432,27609,6851,18854,13387,13079,30189,17228,58310,3552,37974,14890,60530,70064,18161,74241,125019,23203,
                36998,12376,46448,101922,72810,13605,31914,112424,49887,74258,56237,15299,23387,10014,42297,9689,85604,123996,111861,80636,
                29803,72888,65573,22063,27792,1802,17066,20207,68347,48540,72737,39082,60921,19729,24765,16633,102292,55664,20605,25001,
                53688,31180,38784,127077,8590,126224,64189,98275,93530,55306,58003,115090,70796,89639,47216,57054,97460,10812,36528,100115,
                69841,2895,42696,23200,53540,12824,25061,120214,37364,90519,100534,104941,97899,14227,37622,115726,26511,112203,73130,120533,
                58739,43611,66391,51093,58674,90633,23178,205,33829,40850,90847,127803,129025,128295,128500,1754,3939,2402,5657,3315,
                17173,564,11675,36332,1193,14162,12272,11892,16020,28454,25181,30394,8497,24679,3699,19663,4298,15490,29103,58423,
                2871,16559,27426,14835,15215,68321,119521,34724,27912,16392,105293,59982,122532,102654,52734,107312,31535,11291,98493,40225,
                40333,71484,13931,5636,10266,80109,44998,89691,118509,69063,70597,52052,121937,69493,113272,116061,27705,43526,33077,91897,
                16643,82130,2146,86985,24971,62473,26723,8845,52546,14217,31820,77464,30927,81457,21939,89914,12461,32760,72936,58810,
                29734,42383,51845,59056,102099,97825,80176,56465,29950,59534,44933,25306,77524,99366,34722,31195,119905,32824,76003,73525,
                34786,41689,123481,85702,75496,127891,110278,108684,37256,61718,48673,12207,63727,22468,55893,86852,106246,61439,35752,105399,
                129007,128096,128504,261,11747,8808,17300,928,904,20711,7233,25997,17489,9762,6530,125208,17290,21625,4319,16390,
                75577,58794,20890,27374,28272,103060,32417,11864,60413,47931,25845,40332,20765,77443,27984,6488,46445,65175,78130,60673,
                42387,25945,49113,37222,91249,95234,38271,92473,47748,64996,37339,122745,12684,23737,32896,14509,35683,79237,75448,31256,
                19723,15968,84875,23192,58670,36589,65766,70735,53125,25856,112042,97078,44586,123344,10208,115150,105945,49497,107661,13699,
                107152,27588,63494,89626,74694,9284,22808,32079,51535,70353,47707,94391,99048,99746,49358,69459,17306,13876,34265,92025,
                7252,18311,55311,111553,114921,26150,66664,23234,52258,95846,80740,15742,30993,108521,38226,88744,75216,92382,57805,59316,
                34275,50071,91428,72330,97331,115319,37882,69365,129186,128406,128507,1450,7379,15919,8470,47311,10530,12286,363,5084,
                3851,10064,21881,24052,10739,14626,41161,5992,13055,20411,17527,12637,15805,47197,35166,88256,6553,86593,35002,11510,
                36406,25809,38474,20441,34138,110437,39772,3250,24779,54694,40274,33286,48126,14740,49239,59972,22616,27389,5102,20595,
                11754,2343,42235,22675,30575,52747,25951,13940,87266,95488,41802,24440,13019,90232,8746,11646,70972,6183,22393,11374,
                37742,88512,45838,79566,62506,29526,75760,11873,33460,32354,105116,63008,57000,59609,23232,109264,11994,61549,93805,34586,
                35222,17705,51898,37337,127356,6260,14154,45257,104830,97716,107801,57144,63981,81835,63560,111505,120213,91770,101264,106616,
                16400,84129,82456,30076,81405,66585,52088,65746,16529,16866,96811,54372,48469,90778,118285,22705,128844,128288,128508,1302,
                8390,3194,11485,7408,22567,8126,21825,7547,5908,22241,4174,6117,29663,10853,8438,7032,10382,107953,3911,1465,
                1544,23979,23384,34030,81750,37557,14161,44707,127562,33980,96693,29092,122060,49993,7619,9063,115112,13250,10771,52106,
                14687,127998,25701,31208,80542,44376,63902,94679,90465,8135,68669,98202,3340,13729,28044,64552,31108,83974,105721,94034,
                10044,30652,36571,53453,114717,85572,98298,30269,48216,19879,119756,87296,20694,103148,102271,111704,53071,103469,2259,110130,
                20780,119816,46409,91831,116694,124110,16842,122948,24882,40068,18055,117902,35686,42752,34862,65420,68687,87324,87270,49188,
                121159,76247,76714,27628,75869,38564,79159,32438,36530,55296,88906,74714,30312,127337,33831,98234,42935,39225,59775,115245,
                43633,30073,46845,35690,128884,128164,128510,1662,12494,2658,4858,4606,5485,6813,25471,7593,27599,7898,25287,28035,
                1782,12920,31099,869,28039,67002,3206,6172,24468,54758,31594,23605,26730,24836,37218,24526,47675,11878,7198,107874,
                21428,28645,44883,48911,44352,65120,24258,28387,26949,107358,25676,90557,35990,45700,43434,48646,42630,28146,56295,21447,
                8523,39534,40615,44401,114319,22223,77648,98927,105553,8770,68373,59118,38349,17123,55506,70103,85030,26280,28639,24609,
                15436,11741,29843,26739,90068,24793,33003,94205,65634,35142,118312,25020,43380,27753,96376,118910,33473,103184,35618,126249,
                76328,57350,51711,111236,86160,14025,65986,13415,14716,98254,55997,32472,108291,57622,64797,122199,36083,73920,120759,56823,
                88876,44445,46364,47237,47249,64951,22130,88844,32360,23202,35363,63509,128607,128369,128513,2503,4800,3946,328,5252,
                5444,8074,5493,7677,75608,14972,83612,11353,3272,13394,2287,10677,5283,45076,30330,85474,11003,77922,20607,22457,
                11862,7129,17360,127519,55219,31795,77442,27531,30361,6729,116010,58362,19219,65346,68611,60171,59216,31516,49784,11800,
                17283,110291,20609,36877,115868,87427,86814,39198,59851,83245,30793,91755,45477,76718,20135,119026,11013,49260,85754,68508,
                77395,56336,17517,59096,46306,55226,28743,32045,101042,93689,42980,94319,60285,41024,80301,117602,55253,115200,85701,50534,
                111097,43257,79763,8231,29834,57105,99798,67429,50611,58940,79710,85810,73552,15144,40084,59584,30756,60337,104857,62948,
                56521,121611,23112,123671,57363,100490,67689,121057,121557,38795,118993,35323,29320,67809,122629,87564,81328,26062,74180,41426,
                128833,128464,128517,1127,3394,11330,3555,331,7515,8718,813,6167,4962,11127,89627,39711,10888,12995,70925,15603,
                10410,25282,21239,18822,24896,62773,36884,7059,13379,5575,19620,7008,40513,30065,23247,23808,66097,32424,19616,38620,
                107876,29052,5590,15779,95924,22864,125660,35974,56593,13223,15528,28034,6629,45029,66644,46907,31844,10500,55564,34774,
                72027,47081,50070,34075,101216,47388,43133,46248,7688,47491,11170,40928,16752,6236,82645,96936,70698,79952,41084,76120,
                12195,55492,74922,96603,42427,68429,127401,24127,24272,15520,20788,13976,54554,72258,22264,122628,98916,52560,76421,25373,
                10789,64611,41911,57541,36691,6703,100625,72351,55280,78115,20869,102009,66643,54226,55412,124155,88068,122807,118280,89098,
                106681,94928,111645,55654,58654,23999,112071,87934,129076,128660,128520,2873,4054,8321,12606,7186,5832,10059,26374,9612,
                20870,7872,18174,22265,43524,20769,4925,19157,30870,13811,12297,123667,86450,34183,2463,25118,61022,13541,2245,62289,
                77308,15901,23104,50132,53814,48482,55850,119055,70643,57746,25201,102214,33480,49558,62113,31519,121294,8100,8453,24056,
                7940,35330,38892,6308,45964,92047,68278,18935,20943,116600,54673,22536,103421,95509,65102,104309,89393,126446,84647,48548,
                12497,125004,78700,69541,67621,104177,124412,67319,116053,73081,50772,24411,72091,114492,57408,15785,85195,17286,89076,96446,
                107942,105169,84677,124716,104253,118730,53470,93960,14860,45902,56407,115541,77542,11673,92447,115553,59652,111043,121664,31053,
                117796,68300,18932,115655,66042,121106,108039,53240,51554,30341,86292,112541,101017,55816,20838,99892,129218,128298,128523,93,
                4346,1988,360,3600,4757,13010,3227,2077,3353,10488,15688,21767,24709,13032,1674,23103,27428,25568,19355,1105,
                21228,16728,20881,9886,12138,21977,20550,5019,102752,5682,17912,38319,64443,69327,9397,3642,39204,5811,27741,76664,
                7364,35324,126756,104323,3990,104827,30246,20990,31597,46266,21107,60237,14480,39597,19573,55039,68689,11775,68291,89235,
                70241,7122,87580,77797,67990,26929,83962,14667,75451,11825,84645,31992,47140,113584,125920,121084,114274,31024,98064,33819,
                91379,98021,70048,87153,29385,61423,35455,26809,42817,30846,66429,124452,72004,58853,35564,117110,81668,9901,66710,117544,
                93066,115570,102378,29730,21297,31101,6503,19280,16885,67659,81188,53339,82346,101337,25296,99286,105682,56575,39233,87951,
                53511,35708,117470,43400,129009,128098,128524,1457,3551,4866,25627,8469,4721,7591,9648,6490,42958,48837,36818,13791,
                17242,41044,2005,24962,79914,37369,21789,26164,1156,20427,10617,45053,39671,33679,45727,47668,44391,49737,33169,45875,
                21557,15337,24000,9473,90718,47777,6589,97529,78651,103632,11447,19365,18374,15898,35040,23924,27169,21243,28175,43773,
                46760,72034,17186,123683,45773,115591,22188,18471,81449,107061,116523,76121,57808,91901,87375,40295,48948,61503,23562,112989,
                99657,47969,62162,112144,94104,93364,109618,25874,20723,2207,84015,118578,74370,9355,71156,119400,33709,34009,3229,36297,
                85073,72321,12925,88782,24230,43322,66264,76075,33631,86747,76329,60642,77303,36479,103859,111571,96751,27814,92945,51002,
                26937,110658,41534,51319,67599,58652,24006,19582,102260,59218,21130,118907,128970,128355,128525,17721,426,4314,6793,10803,
                23093,10339,4306,13981,9595,18005,21736,17257,7891,5749,22062,26939,22203,26192,36978,25021,22354,11534,46144,24899,
                17024,24387,13409,5513,27435,19425,22941,9851,86172,12018,35069,16328,1587,55194,59328,97540,80957,10423,45826,24286,
                106848,11232,64930,43197,86340,91542,38353,46275,75332,51667,22415,9732,89586,100711,32967,53713,11765,100716,48691,40448,
                114299,107181,23392,11749,123549,28599,60427,85551,47953,44587,75986,11398,85847,16636,31550,39886,86953,90613,71709,114688,
                83411,60751,9558,49972,49069,25878,95811,75705,93236,5456,36066,48767,85021,101848,104441,90346,42497,52763,114032,122566,
                6012,214,107913,102330,13447,19147,100005,123365,36347,68302,80890,86019,106455,119340,93183,63055,42685,75147,110027,80525,
                129063,128522,128526,1531,1345,7212,3344,12791,4647,909,4737,8434,3594,2406,4951,16275,3153,13922,10081,9107,
                1411,12322,24724,30884,23644,35050,16659,9780,49263,114454,2380,1871,7793,15855,24402,22286,27367,39360,69144,58787,
                48665,13890,17511,75989,69012,49651,58619,85946,88215,108315,60690,97861,126656,13773,42311,80279,14806,58321,24199,51669,
                26641,5748,98934,13821,48536,29037,49523,87487,88154,56219,39612,51710,24732,69662,115843,93478,43373,20648,93273,90248,
                77509,13860,100673,36310,71661,16025,116292,107813,59402,43372,87631,108402,41427,8444,21998,119360,20062,121928,69609,47380,
                14921,42415,110907,63030,42641,106936,34823,22649,71136,90050,112057,102027,34905,117279,79141,91259,92236,50072,19603,92997,
                31283,25557,124528,13218,29992,63456,65434,78082,129099,128119,128527,322,1585,5418,3045,4779,5926,24175,17390,19685,
                30522,42952,8365,4557,15939,12976,7373,20212,56710,6192,62053,59946,18496,39304,13445,20006,39042,29626,26960,61302,
                7216,19000,66668,119735,54506,39758,22554,15314,9638,3273,18779,12897,6358,11674,6705,13334,87500,54270,17231,65632,
                16536,72268,67154,93086,49044,25660,83070,39856,95165,44370,39578,123926,71124,56654,41853,19522,78740,88352,90125,46160,
                32262,15286,30540,76555,30478,62225,97400,15667,59948,29672,13878,55587,54445,55940,111148,115128,26382,80838,77085,109080,
                19319,120913,105174,87907,56566,77916,46527,28425,69352,111925,50709,91700,125295,21894,61123,62183,89969,55961,102663,56801,
                105999,102786,34685,83653,35250,117676,87237,69788,101340,112045,43399,70547,103643,83567,45861,84708,129205,128662,128533,779,
                8435,5221,2642,7527,3063,11369,6833,12955,33670,677,1355,8902,8896,9966,10676,19453,1695,21189,21724,23811,
                30290,9424,25786,10290,16607,8350,31714,83119,4745,12153,48568,48557,93084,56382,6498,39381,21779,16573,5867,7975,
                86429,92493,25573,63303,39552,64734,58293,14030,13337,44860,23468,16100,38800,44568,61609,36115,48738,126627,47007,33437,
                112391,19023,74946,16376,104442,15272,74321,50898,76125,59282,70311,36126,17860,42105,8502,73434,37505,23906,18669,97816,
                76158,103016,62229,19746,118692,81432,57697,90131,67346,120921,122471,83499,18371,88363,39135,125260,94129,80721,121710,38109,
                34363,91241,46810,79305,82773,88530,30267,125831,42298,90684,79510,24602,102605,75819,35218,114366,48627,70518,116429,103512,
                106135,78588,96665,91963,128926,128141,128535,1691,318,5949,4514,5013,23997,593,10663,8061,24766,7747,37679,1618,
                2590,96039,10650,45373,44477,30525,3297,34542,25881,10608,21525,17150,10964,29304,3381,7333,50651,15813,78056,13901,
                22195,7690,40563,112566,94572,61002,20241,67119,70423,73895,95124,17951,64648,12541,56983,27784,2530,59587,48097,59992,
                29777,34010,44044,73211,32375,68991,56143,19640,95725,76795,120075,37459,126059,79457,119329,79063,53646,12700,56088,8671,
                36685,127028,72513,33111,41455,99059,71005,56109,100296,53630,120336,24403,35354,89910,51676,114839,89589,71336,57639,104545,
                34933,33575,118619,36931,106021,82325,90094,117501,126381,81041,42785,100528,50770,13748,26324,40308,52898,48834,66435,117750,
                21427,113702,33647,54290,59500,41708,63215,37279,91550,37574,69540,104639,128965,128403,128537,4654,2526,729,7907,8816,
                19041,12797,5796,6097,17462,14426,19727,52687,17111,13920,6203,28644,38980,24430,10502,30174,39648,43946,4713,22583,
                47671,24478,11299,25815,37953,61036,16668,47219,106929,8441,7548,44366,46218,28474,6746,89137,3038,114119,90370,17175,
                20893,27064,14988,30521,36993,80359,58337,15535,27196,116112,102810,69122,57554,2535,76587,86091,35102,84980,30370,89410,
                100417,65085,20050,31509,24539,114424,111000,101176,44171,71352,20883,120236,93909,97230,39278,41527,123295,27033,27221,112952,
                116450,6150,37797,20794,14186,17838,27928,11956,96706,86134,56524,108527,20157,46832,68856,112340,79173,47557,104664,37502,
                71208,27346,42561,13574,28193,66604,76695,104249,72064,119678,34367,45744,36959,17710,76419,18379,74588,78795,82842,55887,
                129075,128323,128538,43,2910,341,12429,7226,10140,7809,6628,6006,60919,10313,661,82078,26584,22627,36675,14934,
                11708,8995,61768,28484,41386,11618,4811,31982,1015,14097,33370,7465,22197,63250,2955,12378,46937,92821,64251,75030,
                21798,16635,120419,24029,25228,16653,54863,38497,10307,52621,7300,32018,125386,126269,81762,88528,20228,11062,113840,22793,
                33697,110972,42792,24010,14053,12623,68667,2132,90500,121097,38044,87376,121567,67830,53099,64498,12241,58690,8066,62388,
                25787,65541,45232,39199,106811,83022,109672,59886,41454,85074,33907,53920,66260,20955,75321,96949,94831,65431,67451,58681,
                207,16542,28015,54963,61375,90139,111136,27105,45508,29817,57413,77066,37816,107102,115692,90086,117663,77427,59293,54314,
                68290,28398,64775,77722,31012,61115,37725,95313,128856,128712,128539,1178,3982,2006,13607,3929,1337,16130,64508,2853,
                17301,21333,26396,14033,5794,23964,964,14439,33963,126201,8077,44554,9656,20475,12921,44577,4794,54514,48675,11792,
                64831,16304,18282,23511,14343,13909,81720,51489,22873,92596,51101,69265,78998,119426,26085,27621,62184,96093,77086,63649,
                94902,32551,98241,11308,111410,11362,4827,22076,77603,31682,91900,3719,36062,101343,49635,62107,111092,96601,103323,68113,
                14125,9806,16092,29202,83287,55611,38928,97304,67459,31424,111863,22934,44230,50260,60573,82203,112910,29391,51707,20436,
                109725,53450,91840,16661,71754,43007,127580,83624,120148,127964,76292,121516,120666,114489,17773,13563,83646,56565,110877,114586,
                98075,66695,49226,59310,12470,21023,117405,53641,81516,93004,57076,113512,38775,13117,43274,9009,128142,128071,128544,679,
                2511,14241,2811,32917,8197,34670,9035,18310,14071,15326,42440,6299,32574,44444,5056,26834,22283,22230,41678,102074,
                39889,8368,8418,13397,17474,61181,60215,31601,66757,45360,44378,89561,40732,18988,104948,8416,24508,24871,84213,3498,
                93901,15772,40550,62440,123932,87411,54102,11395,23100,50347,19046,37699,21048,85579,73869,71990,76881,89092,74560,25942,
                118835,34679,38048,25841,64613,48934,66251,119975,111146,123071,59186,27923,11999,46657,120400,16629,43510,40726,58142,52466,
                74810,83209,68710,15988,79992,75578,23510,69471,15814,74986,50394,55137,30331,12620,57143,75455,89815,13630,23474,32358,
                101557,109958,67240,56386,121836,73205,25232,63121,75184,66137,55856,97177,73876,96512,117447,120816,92712,32569,91332,34651,
                38721,57357,52910,70725,129093,128443,128547,1623,2863,6269,77319,4575,21038,6644,47795,18885,3168,12628,13613,6545,
                46677,12343,12121,20532,54262,3367,31040,44584,2814,7503,9857,7765,19205,3470,101153,4247,29027,42237,14776,81138,
                57321,55130,44200,54912,8020,104942,58054,103766,2423,99650,74094,40420,42265,65615,11460,12988,20326,32388,85249,56614,
                5440,64967,69027,53563,65149,29161,127189,80005,14247,78201,41503,19030,27802,46092,11684,17994,115249,125861,105463,64786,
                86826,27117,221,72576,21668,116339,16847,44238,26435,13894,104412,60890,80442,77989,117027,10952,25080,70120,28537,72295,
                59120,73458,33068,46740,20641,57342,43627,104820,100230,25780,50275,66846,78735,2145,39919,50198,99179,26270,64169,37942,
                46662,94832,118588,30657,126921,125747,87062,38119,35161,92214,114578,30919,129114,128390,128548,3395,7316,4484,4868,8058,
                9116,21102,11314,4909,4233,17239,2325,10537,14235,3797,48992,7877,37030,36474,15395,36860,11070,5927,36306,47320,
                13322,48283,43368,30808,11002,13792,6774,118003,34282,109914,35093,21692,26630,24596,6456,15683,17100,39865,6239,107174,
                13715,55784,116130,46163,19131,97935,5544,118764,12875,63049,88773,11844,42151,71763,20160,30809,62155,21181,44306,5963,
                109670,23610,24881,53823,90373,31690,59562,10161,7338,86053,53305,77448,92551,60179,53027,43926,33195,32229,27293,123395,
                101414,69120,55225,24016,124131,87164,31282,127912,82040,86375,39565,35943,108159,105950,23339,33598,39179,26212,76514,55149,
                114563,90909,75690,71856,13733,92641,33926,36240,78846,83621,41561,102002,91120,32423,115430,73479,114980,55875,41023,124258,
                129120,128175,128550,1066,420,4890,2887,3988,6660,23718,13588,31939,3617,10276,39818,3346,952,12908,22721,21391,
                8179,75007,71823,1614,49788,22804,38042,53051,11730,21766,24914,46209,34584,53934,16315,13396,82676,30823,12158,18440,
                1243,75043,5207,28084,58465,7181,82737,14124,46370,94857,67249,28330,82268,11855,31674,31789,53232,79460,9408,80901,
                113112,36440,13341,46395,54505,65314,3035,10074,21077,87112,57830,39462,42547,91820,65639,77734,121049,66146,89801,115312,
                52115,77362,108696,19282,82453,13683,59207,42002,23115,5615,114292,48076,88883,90556,24128,117971,108478,15173,112180,42326,
                119286,50940,41576,99479,55177,86310,102737,81165,26075,37457,36907,95256,57956,66214,30447,66827,75213,113640,52461,126884,
                98657,44666,44821,114822,80458,100881,115215,63153,129042,128073,128552,79,81,3729,12909,3396,11544,13004,899,7006,
                20563,32219,19601,33210,17555,3076,1319,41638,17588,16697,34890,19565,3503,3537,29868,42971,25871,63225,14474,30686,
                83378,4834,17448,9036,10292,32969,16826,36299,59053,42282,54701,51874,81963,62518,39478,9095,98853,78951,15274,76124,
                126715,41014,4537,118026,84203,24775,94926,44769,36343,69473,46046,43144,21462,3944,103171,21211,57053,57192,69675,49791,
                25267,72262,37628,83223,76933,11207,56652,44523,90193,43732,64202,69600,14927,33084,20656,104075,121125,85535,26878,24885,
                120617,90411,71303,76814,32050,36105,118946,20776,9455,105218,25955,65342,75452,53795,92614,85600,81459,106083,45240,118289,
                43676,100862,84276,54130,36475,58336,108208,64456,60400,59653,46640,117496,82876,66979,105982,100488,128916,128459,128554,9045,
                2337,319,3815,11343,10513,14500,10159,29074,33644,22524,87955,19268,23074,32279,8780,22500,5692,76606,28305,9097,
                29316,42391,8203,38974,30702,85708,57176,14174,17943,5069,24649,84753,43560,43115,32330,57418,25264,31712,25641,10124,
                55036,22535,89851,3055,93387,36537,80637,29303,13904,48503,78328,2506,42216,126101,101596,41323,6648,87196,13168,60064,
                34018,13685,105454,88536,32142,5305,66756,8293,120153,31390,121869,100627,56176,21498,9055,57003,106574,43930,121211,45283,
                63645,68598,98534,40784,103080,108747,74489,45220,54031,69268,224,43140,47962,79512,108147,14288,59674,52905,87119,67705,
                45550,60055,46417,124802,116589,52494,49758,77200,43450,85023,84445,111005,94092,42384,37158,63557,54682,36246,100601,118175,
                76113,34484,30968,20445,129018,128064,128555,1477,2058,11409,3986,9927,5844,1672,5638,10037,9773,1593,26458,20323,
                8078,14170,12770,38839,5321,50251,23486,10478,3694,35029,25781,49926,3162,89659,21560,12956,19441,66548,17504,62433,
                95981,112114,24547,54283,9984,55017,4297,50345,9822,5679,13209,49456,38740,68465,52591,115971,12269,76939,41051,22382,
                12611,25297,43034,72952,55626,98822,60802,76281,24480,84409,96277,29020,78443,111554,46495,102685,62675,45911,26162,71294,
                89778,79275,62260,75728,25587,127138,108535,98157,70045,83008,44106,74863,63963,70297,110398,23230,48893,50023,120378,113480,
                64098,46504,101831,40346,99266,68492,71289,61790,7852,15687,82046,122370,84535,15522,107208,91574,81868,61024,45766,106290,
                102396,56385,95645,27941,73311,26169,59747,72041,79506,14137,63179,87859,129096,128239,128556,2900,1840,2578,26359,11055,
                10325,25680,617,8130,50112,18169,8582,7490,20088,32901,14723,47836,28273,40593,4649,3957,35729,9661,73765,37897,
                52155,16884,107831,62954,86336,6277,78272,11442,68491,13056,97449,24362,94852,34023,26622,40915,56718,34154,70687,28990,
                116857,25493,11781,36410,40281,33755,68475,5401,36517,70774,42530,14857,74803,46797,83002,72797,66100,69694,74949,8653,
                91380,17133,125013,11518,30017,62947,24001,70769,95470,48000,49705,43979,66621,20594,58348,82583,78932,94239,111032,5285,
                95945,52511,88968,110621,58946,19869,125670,55430,30268,69419,52597,84693,74900,6427,32899,60804,64094,35799,45292,75530,
                63934,21879,107389,48337,114731,101581,54613,79441,79299,46880,84775,85049,41591,61730,91226,90255,40899,80621,113500,56366,
                128984,128273,128557,6787,49,446,1736,8674,5606,920,13519,9272,18948,38300,31806,9843,25256,7159,11852,49885,
                23559,9235,18236,45009,22792,26544,19177,38904,23308,35229,20234,47831,20094,44559,71393,40186,37174,37471,13005,38783,
                46373,68874,27073,12819,32422,23594,95115,73020,29032,5268,107331,7040,6981,24614,38921,6538,8702,20402,123814,32853,
                25175,5155,32936,46220,54115,18186,59817,89373,35614,22175,82179,96813,26736,99011,26604,80792,96183,46255,90258,105869,
                33239,102369,22044,49478,97607,29860,62840,22949,18149,75619,48003,37732,5215,59506,34413,69673,25285,116509,22702,79109,
                42791,70842,81116,47165,49848,39857,87675,82544,23965,119739,70337,39674,66386,55857,46917,93885,78491,101163,64653,36747,
                82873,80095,52478,89819,27062,34309,59311,64245,128978,128069,128558,1635,4213,5126,4691,11128,5448,8500,22467,24781,
                14738,3261,21735,20928,18307,19843,14387,20977,26035,37940,74366,31713,5152,16926,59964,55828,9162,20947,15591,4830,
                99795,5808,40148,31771,52516,55400,77503,11628,84398,64975,11739,39682,118656,38945,73135,33214,30082,17983,30172,45144,
                25200,13926,26426,21681,3199,52735,127252,69562,32092,90325,66545,36660,25970,126862,37306,45109,109048,58088,20312,7780,
                32875,17407,11421,34605,42659,98772,104507,55405,50923,51574,93014,27745,91087,10415,46200,16689,62820,83857,76287,80224,
                127930,21490,44593,40288,68043,116218,75141,27387,91276,93664,56111,89529,113763,12569,7870,41251,66320,57922,33544,36252,
                120912,84261,35517,82321,52811,119634,17557,24810,61758,120637,76877,123467,54881,109528,118377,100384,129024,128545,128559,1312,
                8786,7050,16425,4787,4042,12587,16078,22287,35877,1325,47280,18767,82630,18009,44182,37850,46948,26121,124218,52832,
                88346,1012,19181,53907,59724,14753,12848,25370,35950,23492,35508,69214,6806,35422,100854,22722,45820,26657,14203,72629,
                40094,20224,22254,29265,60066,29842,6462,22160,14780,24265,13481,59546,27000,43350,74897,47257,43603,58244,2580,23109,
                30158,42459,99444,36960,31211,15612,94600,61712,107742,25766,50868,98020,10715,117774,86100,86853,26534,98982,59522,75506,
                28752,10675,20248,58416,101546,78967,79269,77701,84570,43764,76008,76597,125649,44067,76512,29801,66941,39310,108161,48684,
                37968,89409,125027,77227,18829,12382,66949,118030,66438,74376,59732,48089,125562,34881,69215,64464,36223,110274,105366,119670,
                23084,125830,27251,76134,129030,128793,128563,1473,88,5603,9225,16337,4571,37805,4149,3899,4661,32210,19323,23771,
                2382,22559,15210,23221,33702,125415,25353,24073,72729,55775,15497,59693,1110,13421,66609,3569,10196,46951,5063,40786,
                1624,20211,7595,22420,20989,16302,7989,46020,40520,43775,8336,5722,19944,19313,56133,24743,16707,122723,92957,89657,
                28780,57454,35727,42255,6146,19554,18080,6918,68639,103328,84785,69018,1858,54110,57337,44560,86846,38241,10926,44920,
                31749,31847,31333,32280,36463,20672,117358,111770,67153,72903,83524,41097,123540,64516,10344,42675,100766,110393,125345,24125,
                31140,6699,73491,79371,87834,102969,10824,60744,23876,19269,81704,47813,53808,81342,68205,60371,56611,98144,41160,96027,
                88917,27608,123754,53885,69611,112395,109557,56589,112563,109330,67187,102363,129014,128560,128565,3881,678,2624,9684,5618,
                1779,27586,1209,19367,7331,11234,20692,8175,25507,58715,16496,41892,14965,15531,88815,9920,11968,82410,31754,34185,
                3681,30033,18155,29474,76524,21221,94304,44191,4026,74732,73136,50959,80013,29788,9399,68493,31923,54366,54107,43212,
                87227,54710,36816,16702,121541,59754,31962,79902,65389,72215,44843,2617,51009,73463,118819,56569,80513,127655,22817,25844,
                84075,31701,31356,10841,82644,126112,32629,77822,34245,82794,92471,15766,31181,77401,77762,121483,97133,59055,47206,58166,
                26962,51775,27182,84380,98321,66277,68397,98080,92290,39777,57354,21971,71768,70843,33933,125774,37282,83969,42605,107616,
                23355,45466,47268,81803,15722,88321,29217,49522,62839,97796,84837,50947,93160,111808,84620,62589,31671,28519,32258,97267,
                128930,128236,128566,1449,380,5715,3054,14073,26194,5833,723,11152,12565,13633,19116,23404,14591,30293,24330,14966,
                45730,71551,24049,40997,91636,11304,14845,12952,34102,21479,32049,45449,56218,120785,69361,83118,107092,48295,57534,16225,
                47021,45217,18516,43961,16041,74374,28431,13841,28152,4221,4946,58264,10646,13547,11713,116294,23659,49452,44802,41284,
                60816,71123,50918,27234,44824,88411,86136,69064,125757,58551,36550,50690,6106,33853,7829,35755,64451,53160,41047,41281,
                63956,39266,67852,95672,65224,47270,62357,49066,16117,24767,16777,49879,21092,14893,49320,53835,50642,116943,127161,79664,
                78811,74831,113798,63386,53821,101695,76374,24136,72233,50222,26653,94871,124881,50885,37063,3512,113636,111688,65470,103198,
                97071,99176,60836,35701,61552,91837,81538,120198,128986,128613,128567,2038,11490,2893,5090,6416,15320,32118,4765,13187,
                7646,49211,30412,13744,7021,7248,6287,37871,26134,13511,12245,50944,60307,30363,11254,92703,23156,53972,16789,1706,
                4517,19489,30476,8986,4285,65721,59139,3423,20940,86735,59021,72680,42576,48402,110111,25278,104279,127779,67198,96784,
                108892,10312,94973,73040,8754,34818,29261,81593,84516,106365,65535,98188,15526,30155,97294,88759,49794,25777,8260,23531,
                85879,32125,19531,9900,14460,28127,62625,60081,77014,32933,102535,40271,56245,115718,75206,34675,19821,82679,43520,82086,
                32022,64430,104243,88806,127087,36094,84469,57533,71915,5066,125538,125854,71360,28070,63911,49164,38799,29816,51867,61373,
                82931,27082,17692,105318,31727,85481,103201,44641,78954,52382,57496,84185,41730,112186,87829,47456,129027,128622,128568,3676,
                5772,4935,5146,14468,4454,12545,16830,27036,1406,6229,535,24538,125028,1435,14038,2071,25109,9908,70765,5643,
                22838,43947,1826,13336,45534,12452,9793,16043,33840,24245,7814,17878,8264,12782,23245,81542,10939,17450,89166,115187,
                108746,76359,76201,9333,24219,10364,28734,88540,29719,26214,93461,17834,31321,5552,2460,47994,74580,27981,107787,16642,
                16534,11124,12069,53230,79254,21722,126042,6188,69052,116571,52802,80500,68412,56613,16819,39653,28108,21636,14409,16357,
                66469,29335,18858,19110,83076,88272,13816,37085,49518,18215,53892,20070,93878,98380,64800,104532,16637,125948,34676,56311,
                44867,39039,50541,96616,123324,61691,60140,92146,94017,70795,29757,70770,50692,24424,39735,112811,36785,43517,37314,80843,
                18811,55063,116007,100059,129017,128420,128569,1313,3197,4707,1766,10046,14607,9380,20926,7376,7342,55917,1377,3590,
                12578,616,81931,3700,10788,20429,14369,5737,54239,36755,29642,3337,15876,6659,15443,65670,5089,55840,27961,37172,
                67591,113170,52601,61343,104334,3690,8903,56949,6587,120962,58878,24197,12941,113029,59003,91356,40585,60634,15005,53973,
                19895,45782,7628,77626,30608,90109,85424,57374,66899,5054,76927,61095,119592,26272,14722,37877,41570,11789,23791,18424,
                51137,101243,57980,103865,26428,29756,41702,123637,98335,53039,124695,73234,47022,76420,52161,38188,46328,50783,63223,118782,
                67183,23618,52651,53676,88229,106530,120223,104567,58702,64469,47718,106649,126411,63036,47467,91701,36235,119728,98409,49144,
                119930,49336,120083,116477,117718,30227,68660,37749,110998,97848,41147,111024,129226,128296,128571,1698,5081,15360,2518,3725,
                15924,12588,20671,17874,13809,13404,6241,16259,22525,5053,1269,27314,23553,30164,27641,24947,3582,19984,38104,2279,
                21650,79751,16456,51567,7589,6459,96629,56164,36638,78055,29418,42438,1841,28709,35770,29753,63075,76422,78025,31270,
                115109,117605,39746,22334,87706,57546,31940,34463,103556,73092,29702,95438,18401,111363,48846,48739,122843,101699,44538,71244,
                122621,34879,30042,80024,29744,63967,42559,80899,110071,82470,41347,39545,64913,88651,118479,73027,45961,22489,101824,30894,
                68883,59084,10489,125735,13927,68575,109315,68889,107749,78370,47096,47248,102393,45908,118054,102807,81554,22387,120907,98711,
                102285,119383,17194,79128,98903,26694,77162,109764,52888,15418,104497,29435,66781,125475,50025,13695,52767,116021,106741,62199,
                129047,128101,128572,1393,8932,2253,12444,11869,9922,10329,6650,13364,7918,10302,11057,29182,12258,4335,17998,1638,
                24234,23975,20046,5916,18539,98389,32737,125402,49704,35317,58093,28471,8479,16296,61202,91169,91251,10548,32541,44959,
                7478,40671,77544,109656,70106,39064,6176,19052,105910,57266,32115,114904,29602,74837,11651,27415,15380,25913,85416,36805,
                28849,41634,101390,53738,57560,5535,105889,42711,70336,18113,71605,119525,54379,3692,45989,92764,67226,69612,25360,93778,
                74147,102910,5128,75833,50914,54275,104777,21709,93844,65674,6539,66742,28449,16543,76693,47212,26267,120904,85409,21386,
                33130,91679,22814,101588,54842,77523,85079,43737,17010,122036,98429,52276,98397,99529,28386,91813,101115,49565,97055,49097,
                22777,42821,123946,48640,74941,92404,116916,100265,128995,128006,128573,1114,443,5598,4995,29034,20465,7874,19435,707,
                16922,26453,50374,2198,21772,2263,29769,16686,95946,21143,18774,16482,31656,76996,19740,13705,11116,3876,1109,35963,
                59012,32763,35821,14004,9836,10006,39126,48450,16056,80215,31167,114996,43475,22189,59837,9103,49172,11278,11269,50346,
                104469,73185,21743,29876,123858,82192,15923,121385,43818,62987,77773,23044,59004,86943,27168,22855,8809,67594,79749,70258,
                104082,58541,38137,68108,61774,32043,122426,126997,62414,104054,65348,117272,42366,60463,77213,29646,53528,113343,45748,67920,
                122154,38616,37138,74259,8876,119139,61298,104403,70267,80829,16332,57219,41546,46036,52096,65699,54895,74551,48146,106381,
                101892,97024,118118,85203,70747,80417,91675,81909,113992,41931,111112,92578,127636,45088,94257,102263,129020,128009,128574,1936,
                7047,6245,10318,4307,1464,18707,311,685,27676,17897,38821,11483,65540,31813,15796,81685,60033,34089,14191,14270,
                18728,51961,26877,18421,103542,12754,5943,18346,30589,7632,104180,23463,36868,32457,26719,40213,1899,69217,64770,1842,
                41437,58888,47674,14620,111209,117018,13569,37266,19801,69722,25905,32728,64435,27686,32703,54908,25960,14582,59664,15209,
                73079,109042,94464,23797,45697,75571,22883,125904,19396,7689,75296,44789,86323,64334,15035,47466,80497,44675,20936,125242,
                119555,96994,126265,75467,37021,91948,82037,17105,81182,44455,98208,18162,22142,71714,77306,69393,44144,93594,73348,32621,
                98245,68297,79855,71721,20374,113490,51786,34979,48403,106788,41249,83993,107357,24864,62574,87733,37788,116270,56961,90188,
                65518,107397,40569,88429,129201,128075,128575,2496,2777,615,1373,1357,9682,21734,4997,34797,21168,17274,4523,27022,
                24875,30357,17241,25481,35375,5188,33949,98861,2110,14543,43693,32744,26578,5701,12421,39372,6386,3581,43825,3562,
                8286,48826,38561,102602,33762,42054,65864,3114,51765,50495,97541,9426,19556,54186,35116,8713,203,53951,115030,14093,
                18562,36087,67737,62131,59571,10498,103934,96295,65679,108916,15036,102006,54267,40493,54510,71034,86486,49804,95483,114324,
                23675,29308,21382,23209,51897,78637,120750,44177,22923,56271,70486,32448,29441,102986,71267,42360,34502,42284,20861,54649,
                69945,60069,72803,106492,56450,25526,36393,111283,100826,15261,111725,86703,49054,111612,83319,25596,73733,37146,88586,119412,
                83228,30899,107615,82093,80042,109525,120956,65167,49882,78984,35828,32408,
                };
                static_assert(sizeof(auxiliary_ids)==49152u*sizeof(int32_t));
                std::vector<uint8_t> seen(129280u,0);
                for(int32_t id:auxiliary_ids){
                    if(uint32_t(id)>=129280u || !in_shortlist[id] || seen[id])return false;
                    seen[id]=1;
                }
                for(int32_t id:sids)if(id>=128000 && (id>=129280 || !seen[id]))return false;
                sids.assign(std::begin(auxiliary_ids),std::end(auxiliary_ids));
                order235.resize(sids.size());
                const unsigned blocks=unsigned(sids.size()/128u);
                for(unsigned j=0;j<sids.size();++j)order235[j]=sids[(j%blocks)*128u+j/blocks];
            }
            while (sids.size() % 128u != 0u) sids.push_back(0);
            shortlist_size = (uint32_t)sids.size();
            @autoreleasepool {
                id<MTLBuffer> stg = mtl.alloc_staging(size_t(shortlist_size) * 4u);
                std::memcpy([stg contents], sids.data(), size_t(shortlist_size) * 4u);
                b_short_map = mtl.upload_private_ro(stg, size_t(shortlist_size) * 4u);
            }
            head_w_short          = mtl.alloc_private_ro(size_t(shortlist_size) * 5120ULL * 2ULL);
            mtp_markov_head_short = mtl.alloc_private_ro(size_t(shortlist_size) * 256ULL * 2ULL);
            id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            mtl.set_pso(enc, PSO_gather_bf16_rows);
            GatherParams GP1{shortlist_size, 5120};
            mtl.set_buf(enc, head_w, 0, 0); mtl.set_buf(enc, b_short_map, 0, 1);
            mtl.set_buf(enc, head_w_short, 0, 2); mtl.set_bytes(enc, &GP1, sizeof(GP1), 3);
            mtl.disp_th(enc, MTLSizeMake(5120 / 4, shortlist_size, 1), MTLSizeMake(256, 1, 1));
            GatherParams GP2{shortlist_size, 256};
            mtl.set_buf(enc, mtp_markov_head, 0, 0); mtl.set_buf(enc, b_short_map, 0, 1);
            mtl.set_buf(enc, mtp_markov_head_short, 0, 2); mtl.set_bytes(enc, &GP2, sizeof(GP2), 3);
            mtl.disp_th(enc, MTLSizeMake(256 / 4, shortlist_size, 1), MTLSizeMake(64, 1, 1));
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            std::printf("Built zero-quantization BF16 draft shortlist: %u / 129280 rows (%.0f MB)\n",
                        shortlist_size, double(shortlist_size) * 5376.0 * 2.0 / (1024.0 * 1024.0));
        }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("Loaded 3 DSpark MTP draft layers (total %.1fs)\n", s);
        std::fflush(stdout);
    }

    // Retain the original BF16 output matrix. The additional tables
    // contain intervals used only to rule out rows that cannot contribute.
    if(head_w){
        constexpr size_t elements=129280ull*5120;
        const auto temp=MTLResourceStorageModePrivate;
        id<MTLBuffer> a=[mtl.device newBufferWithLength:elements/2 options:temp];
        if(!a)return false;
        hi113=mtl.alloc_private_ro(elements/2);
        side113=mtl.alloc_private_ro(elements/8);
        rho113=mtl.alloc_private_ro(129280*12);
        if(!hi113 || !side113 || !rho113)return false;
        bound113=mtl.alloc_private_rw(12*8);
        tr113=mtl.alloc_private_rw(16*5120*2);
        z113=mtl.alloc_private_rw(12*129280*4);
        work113=mtl.alloc_private_rw(4);
        scoreIndex=mtl.alloc_shared(12*sizeof(ScoreIndex));
        if(!scoreIndex)return false;
        ids113=mtl.alloc_private_rw(12*129280*4);
        auto cb=[mtl.queue commandBuffer];
        auto en=[cb computeCommandEncoder];
        // Both bounds use the original W. Neither is a logit source.
        mtl.set_pso(en,PSO_layout283);
        mtl.set_buf(en,head_w,0,0);mtl.set_buf(en,a,0,1);
        mtl.set_buf(en,rho113,0,3);
        mtl.disp_tg(en,MTLSizeMake(129280/4,1,1),MTLSizeMake(128,1,1));
        mtl.barrier(en);
        mtl.set_pso(en,PSO_prepare280);
        mtl.set_buf(en,head_w,0,0);mtl.set_buf(en,a,0,1);
        mtl.set_buf(en,side113,0,2);mtl.set_buf(en,rho113,0,3);
        mtl.disp_tg(en,MTLSizeMake(129280/4,1,1),MTLSizeMake(128,1,1));
        mtl.barrier(en);
        mtl.set_pso(en,PSO_order283);
        mtl.set_buf(en,a,0,0);mtl.set_buf(en,hi113,0,2);
        mtl.disp_tg(en,MTLSizeMake(elements/8/256,1,1),MTLSizeMake(256,1,1));
        [en endEncoding];[cb commit];[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted)return false;
    }
    // Two bit-exact views of the dense BF16 head. Retain the original
    // for outliers and for the fused greedy kernel's reduction order.
    if (head_w) {
        auto cb=[mtl.queue commandBuffer];
        auto enc=[cb computeCommandEncoder];
        mtl.set_pso(enc,PSO_pack_head12);
        for(int idx=0;idx<2;++idx) {
            auto raw=idx?head_w_short:head_w;
            if(!raw)continue;
            size_t count=size_t(idx?shortlist_size:129280u)*5120u;
            head_main[idx]=mtl.alloc_private_ro(count);
            head_side[idx]=mtl.alloc_private_ro(count/2);
            mtl.set_buf(enc,raw,0,0);
            mtl.set_buf(enc,head_main[idx],0,1);
            mtl.set_buf(enc,head_side[idx],0,2);
            mtl.disp_th(enc,MTLSizeMake(count/8,1,1),MTLSizeMake(256,1,1));
        }
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted) return false;
    }

    uint32_t MC = cfg.max_chunk;
    b_tok_ids       = mtl.alloc_shared(size_t(MC) * 4);
    b_h             = mtl.alloc_private_rw(size_t(MC) * 4 * 5120 * 2);
    b_h_tmp         = mtl.alloc_private_rw(size_t(MC) * 4 * 5120 * 2);
    b_pre           = mtl.alloc_private_rw(size_t(MC) * 4 * 4);
    b_pre_next      = mtl.alloc_private_rw(size_t(MC) * 4 * 4);
    b_post          = mtl.alloc_private_rw(size_t(MC) * 4 * 4);
    b_comb          = mtl.alloc_private_rw(size_t(MC) * 16 * 4);
    b_inv_rms       = mtl.alloc_private_rw(size_t(MC) * 4);
    b_hc_mixes      = mtl.alloc_private_rw(size_t(MC) * 24 * 4);
    mtl.rows318=mtl.alloc_private_rw(12u*512u*1024u);
    b_x             = mtl.alloc_private_rw(size_t(MC) * 5120 * 2);
    b_qr            = mtl.alloc_private_rw(size_t(MC) * 1280 * 2);
    b_qr_norm       = mtl.alloc_private_rw(size_t(MC) * 1280 * 2);
    b_q             = mtl.alloc_private_rw(size_t(MC) * 64 * 512 * 2);
    b_attn_o        = mtl.alloc_private_rw(size_t(MC) * 64 * 512 * 2);
    b_kv            = mtl.alloc_private_rw(size_t(MC) * 512 * 2);
    b_kv_norm       = mtl.alloc_private_rw(size_t(MC) * 512 * 2);
    b_win_concat    = mtl.alloc_private_rw(size_t(MC + 256u) * 512 * 2);
    b_wo_a          = mtl.alloc_private_rw(size_t(MC) * 8192 * 2);
    b_sub_out       = mtl.alloc_private_rw(size_t(MC) * 5120 * 2);
    b_comp_kv_raw   = mtl.alloc_private_rw(size_t(MC) * 512 * 4);
    b_comp_gate_raw = mtl.alloc_private_rw(size_t(MC) * 512 * 4);
    b_latent        = mtl.alloc_private_rw(size_t(MC) * 512 * 2);
    b_idx_q         = mtl.alloc_private_rw(size_t(MC) * 32 * 128 * 2);
    b_idx_w         = mtl.alloc_private_rw(size_t(MC) * 32 * 2);
    b_idx_scores    = mtl.alloc_private_rw(size_t(MC) * cfg.max_seq_len * 4);
    b_idx_topk      = mtl.alloc_private_rw(size_t(MC) * 512 * 4);

    b_tree_comp_kv  = mtl.alloc_private_rw(4ULL * 2ULL * 512ULL * 2ULL);
    b_tree_idx_k    = mtl.alloc_private_rw(4ULL * 2ULL * 128ULL * 2ULL);
    b_tree_tmp_idx  = mtl.alloc_private_rw(4ULL * 128ULL * 2ULL);
    b_eng_in[0]     = mtl.alloc_shared(size_t(MC) * 6144 * 2);
    b_eng_in[1]     = mtl.alloc_shared(size_t(MC) * 6144 * 2);
    b_eng_next[0]   = mtl.alloc_shared(size_t(MC) * 6144 * 2);
    b_eng_next[1]   = mtl.alloc_shared(size_t(MC) * 6144 * 2);
    b_eng_kv        = mtl.alloc_private_rw(size_t(MC) * 25600 * 2);
    b_gate_scores   = mtl.alloc_private_rw(size_t(MC) * 384 * 4);
    b_pair_tok      = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
    b_pair_exp      = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
    b_pair_w        = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
    b_moe_mid       = mtl.alloc_private_rw(size_t(MC) * 6 * 2304 * 2);
    b_moe_sorted_tok = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
    b_moe_sorted_w   = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
    b_moe_pair_to_s  = mtl.alloc_private_rw(size_t(MC) * 6 * 4);
    b_moe_tiles      = mtl.alloc_private_rw((size_t(MC) * 6 / 16 + 512) * 16);
    b_moe_tiles32    = mtl.alloc_private_rw((size_t(MC) * 6 / 32 + 512) * 16);
    b_moe_ind_w13    = mtl.alloc_private_rw(48);
    b_moe_ind_w2     = mtl.alloc_private_rw(64);
    b_moe_sorted_out = mtl.alloc_private_rw(size_t(MC) * 6 * 5120 * 2);
    b_moe_dedup      = mtl.alloc_private_rw(32768);
    for (int r = 0; r < 3; ++r) { b_r2_snap_kv[r] = mtl.alloc_shared(12ULL * 512 * 4); b_r2_snap_gt[r] = mtl.alloc_shared(12ULL * 512 * 4); }
    b_sh_mid        = mtl.alloc_private_rw(size_t(MC) * 2304 * 2);
    b_sh_out        = mtl.alloc_private_rw(size_t(MC) * 5120 * 2);
    b_main_hidden   = mtl.alloc_private_rw(size_t(MC) * 15360 * 2);
    input66=mtl.alloc_private_rw(3u*10240u);
    sim107=mtl.alloc_private_rw(4u*sizeof(float));
    offset107=mtl.alloc_private_rw(6336u*sizeof(float));
    raw66=mtl.alloc_private_rw(3u*1024u);
    kv66=mtl.alloc_private_rw(3u*1024u);
    map66=mtl.alloc_shared(17984u*4u);
    // Fixed auxiliary proposal weights fitted on synthetic prompts.
    // SHA-256 of the little-endian binary representation is c63f5a21add71061b6b9cf5e040f54d8f3b1b5d048d23f10b0b7548a3088e828.
    static constexpr uint32_t weights66[17984]={
        0xbc4b68c2u,0x3bc8114fu,0xbc84df57u,0x3c8efd1du,0xbb931583u,0x3c75983du,0xbc0b55b7u,0xbcda3a20u,0x3aa4dddbu,0x3bf263bdu,0x3d16c48bu,0x3d0b8720u,
        0x3c7b0b8eu,0x3d0b88ffu,0x3cea5917u,0xb81dc42eu,0xbb42ee16u,0xbc8aeb21u,0xbc24f4e8u,0x3c0f9525u,0x3bbe1dd5u,0x3b7131d8u,0xbbf9d6c6u,0xbc81c0f2u,
        0xbae0eb69u,0xbce84a5bu,0xb9eee946u,0xbaf6e146u,0xbb866ef5u,0x3cf87796u,0xbcba3e92u,0x3c3f6e48u,0x3c80fe44u,0xbc85721cu,0x3c5d6798u,0x3c53cd77u,
        0xbccf67afu,0x3d078343u,0x3cc03267u,0xbc95044fu,0xbc8c594bu,0xbc12d8a5u,0xbb2afeb5u,0x3c8f5903u,0xbaa27169u,0x3bc57c1cu,0xbc817a44u,0x3c0e44bau,
        0xbbf8ab87u,0xbc6934beu,0x3abe21dau,0xbcbbfa12u,0x3bff4d65u,0xbb929529u,0xbc9da845u,0x3c934c97u,0xbd2bb7c8u,0xbc860bf0u,0xbaafbf8du,0xbc1371cdu,
        0x3d4922fdu,0xbc9cae9du,0x3ba21f53u,0x3c841cb6u,0xbb3e36e8u,0x3c99174du,0x3c1b7466u,0x3cb9865bu,0x3cad5346u,0xbc94dbb5u,0x3cb77f31u,0x3ccb5b61u,
        0x3b987121u,0xbc41669du,0xbcaa6b74u,0xbcc055e6u,0x3ca0be7au,0xbaceaa06u,0xbc83b73bu,0xbc52564fu,0x3a8ea034u,0x3c8b2da8u,0xbce1fe64u,0xbbc6ca4du,
        0x3bfeb807u,0x3bdea949u,0x3cbd72beu,0x3d0aff51u,0x3c4270d8u,0xbd442c74u,0x3c86f82fu,0x3c3258dfu,0xb90d58f6u,0x3cdf874au,0xbbbb3eeeu,0xbc162976u,
        0xbd00cf6cu,0xbd070527u,0xbca1a22cu,0xbcb1ef1fu,0x3c036be8u,0xbbee405bu,0x39b4647du,0x3c4c30d9u,0xbcd0f029u,0xbcc44a43u,0x3d166507u,0xbc4f53adu,
        0xbb54a4e1u,0x3ce62d32u,0xbbdc1e07u,0x3be01e96u,0xbc2a63fcu,0x3c999cddu,0xbc7182c6u,0xbb9afcb4u,0xbc0c9f47u,0xbb43d84fu,0x3c74926au,0x3d15d9feu,
        0x3bd2b998u,0xbac1fc07u,0xbc2f39f7u,0x3c3e36cbu,0xbd14372cu,0xbc368d17u,0xbc209be9u,0x3c215b1au,0x3b6445c3u,0x3d086500u,0xbb87a78au,0x3b4f659du,
        0x3ca29c3cu,0xbcb11191u,0xbc8f02b9u,0xbbf4b524u,0xbcb0d33du,0x3c947c25u,0x3cc70956u,0x3cb3ad06u,0x3c4d2d05u,0x3c8e7560u,0x3be79ff1u,0x3cc7f748u,
        0xbc81b7bfu,0xbc650af5u,0xbc1a2558u,0xb9f532d0u,0xbaa5f897u,0xbc7c2fa3u,0x3b99fb65u,0xbae86ea9u,0xbcd5cebdu,0xbab84831u,0x3c39a8eau,0x398f1ed9u,
        0xbcb64b3fu,0xbc88eccfu,0xbd1b7447u,0x3cd25f9eu,0xbd0da241u,0xbd0eef00u,0x3b90cd04u,0xbca3b278u,0x3d0b2843u,0x3ca327acu,0x3b6e9a4cu,0xbc4e4813u,
        0x3b98083du,0x3c2aa9f5u,0x3d202c76u,0xbd27fa79u,0xbcc2ee4eu,0x3c3ab863u,0x3c9f6bc6u,0x3bf2a43cu,0x3c5f26a2u,0xbc5548fbu,0x3c1013e0u,0x3b8749b3u,
        0x3c9058c2u,0x3c1924d9u,0xbb71c011u,0xbcf6cf06u,0xbb183811u,0xbc6cd11du,0xbc04f1efu,0xbc47afe9u,0x39ff58f3u,0xbc3dd963u,0x3c39d237u,0x3ac89435u,
        0x3bcfe6bfu,0xbb011013u,0xbca0c1e0u,0xbbbe4c48u,0xbba81e6bu,0xbd064531u,0x3d019f65u,0xbc62a94eu,0xbc0d044au,0x3c909df1u,0xbb6475e2u,0xbc2ef785u,
        0x3bc0eafdu,0x3a5dd891u,0xbb8f6094u,0x3b1287eau,0x3c1dbf53u,0x3a8fbcb7u,0xbac6df1cu,0x3c106f0du,0xbbc332d7u,0x3c128468u,0xbba69620u,0xbb66b688u,
        0x3d4cb2cfu,0xbbf62315u,0x3c954915u,0xbb2487cfu,0xbb8d0920u,0xbc692d58u,0x3cf81febu,0x3cb198a8u,0x3be2f028u,0xbc2bcac6u,0xbcc09d20u,0x3d10020cu,
        0xbbadbbc8u,0x3baaf87bu,0x3b2caf30u,0xbca958c5u,0x3bfda083u,0x3c0633d8u,0x3c06bb43u,0x3b2cbce6u,0x3c23b768u,0xbb59ee96u,0xbbf196bdu,0x3ce720a7u,
        0xbc4265a8u,0xbc5725e4u,0x3c875720u,0x3d2248efu,0x3aeee2f4u,0xbb674b53u,0x3bc59a4eu,0xba03f298u,0x3c0c059fu,0x3c5449e0u,0xbc621c72u,0x3ba03dddu,
        0xbc06b8cdu,0xbd21e21bu,0x3910b6ebu,0xbcc5e582u,0xbc095fb7u,0xbc1cf4d5u,0xbaa7115eu,0x3cbf6985u,0x3c087da8u,0x3cc31711u,0x3bb68877u,0xbbca00ecu,
        0x3cd725e7u,0x3c1b7c42u,0xbccabdfdu,0x3bf1533au,0x3c47b0d5u,0x3cc445cbu,0x3c47db99u,0xbd3497bdu,0x3c5da947u,0x3cc30179u,0x3bece023u,0x3c31b591u,
        0xbaf927f5u,0xbc960ec9u,0xba7efb02u,0xbbace9c1u,0xbbd28e83u,0xbcbeecb8u,0xbb02346cu,0xbbb9551cu,0xbc84fc7fu,0x3c88b73du,0x3c1f5161u,0xbcd4aaa7u,
        0xbcd5756bu,0x3c44cf95u,0x3a2e705cu,0xbb25bf75u,0x3a4b3e1au,0xbc453cf2u,0x3c34f9d2u,0x3b7b0c78u,0xbce23a4fu,0xbc06bf8du,0x3ce01aafu,0xbc0f563du,
        0x3c032604u,0x3c1cb186u,0xbc8e61cfu,0x3c8bc171u,0x3ae7f25cu,0xbcd2207eu,0xbc5b4d91u,0xbc0e4f12u,0xbc604987u,0xbc2e08dau,0xbaca166au,0xbc479431u,
        0x3c9a760du,0xbc5627efu,0xbc730873u,0x3cd20debu,0x3c6317f1u,0x3c5fccaau,0x3a978527u,0x3c32a6bbu,0x3b115f22u,0x3bc5fe03u,0xbc766f48u,0xbcbc18c2u,
        0xbc3b07beu,0xbc46a846u,0x3c0bc196u,0x3be93fc0u,0x3bc15f1cu,0xbceb244au,0x3c12e4eau,0xbd2683a8u,0x3d07eca5u,0x3ce36614u,0x3cb6ffcbu,0xbb751703u,
        0xbcb1d1f1u,0x3b62d2f5u,0x3c43e61fu,0x3cc33800u,0xbc922692u,0xbcaadc3cu,0x3c664028u,0x3d01d486u,0xbc0aa3b1u,0x3c1508fcu,0x3cf7f183u,0xbced3adbu,
        0xbc4de022u,0x3d052082u,0x3c1ecc4eu,0xbc2a15e2u,0xbd4c5a80u,0x3c265435u,0x3c569e91u,0x3cc614d5u,0x3c513f5du,0x3c94b302u,0x3c0ddaefu,0x3cbe81fau,
        0x3c3da0f7u,0xbbd1f49du,0xbbb7818eu,0x3c9eab94u,0x3ca4477fu,0xbba6f5b1u,0xbc81781eu,0xbc0727c0u,0x3d328591u,0xbcd0b02bu,0x3c50539bu,0x3c62b5b1u,
        0xbc18c6dcu,0xbcb574beu,0xbcbd4a97u,0xbbb4038cu,0x3d050f86u,0x3c9cf0cdu,0xbc8d14e9u,0x3cf4e952u,0xbc96f8fbu,0x3c337d7eu,0x3ccb2578u,0xba55e0f9u,
        0xbc5199a1u,0x3ba52773u,0x3b2e60dau,0xbd245e69u,0x3d0f5298u,0x3cd4dd8du,0x3ce14dedu,0xbc2a4352u,0xbc89ca65u,0xbcc719a2u,0x3cba7458u,0xbce22ff3u,
        0x3cc79449u,0xbc3a402bu,0xbd31d366u,0xbcaa583du,0xbc6830ecu,0xbad025a3u,0xbc17356eu,0xbbe4efb0u,0xbc1475fdu,0x3cdd12e0u,0xbcb1d0e6u,0x3c057b56u,
        0x3c51bfb6u,0x3cd7c6fau,0x3bd9bbbbu,0x3cb200c1u,0x3c5bdefau,0xbb9242b9u,0x3ba65699u,0x3c74b507u,0xbd3e583eu,0x3b66fd33u,0xbd4d271cu,0xba4ba252u,
        0xbc55256au,0x3b9d0f74u,0x3a7d851bu,0x3c3ca728u,0xbce697f2u,0xbc0d05f7u,0x3c12d899u,0x3a9ff2b7u,0xbc660e63u,0xbc6e632au,0x3bfe286au,0xbca73f82u,
        0x3bed0db2u,0x3bebda41u,0xbc206018u,0x3caa219cu,0xbd1a7dc1u,0x3ae9dc44u,0xbcc9a3fbu,0x3958434du,0x3c8f6033u,0xbc8c3beau,0x3aac8c46u,0xbacdf736u,
        0x3c18861fu,0xbce1c09eu,0x3cafda1eu,0xbc343403u,0xbd1b6ab6u,0x3c65b78bu,0xbc8bdfd7u,0xbbc9f9d7u,0x3bb6788au,0x3bf5007bu,0x3c7d6912u,0x3bdf9b79u,
        0xbc691d79u,0x3c448237u,0xbc8bc157u,0x3c75c1b4u,0x3ba34a4fu,0xbc6af5d5u,0xbbdc3fe4u,0x3c934478u,0xbc12bf59u,0xbc10a41au,0xbc3f524du,0x3c49c4e2u,
        0xbc92e20eu,0xbc8688d4u,0x3ca18c70u,0xbc99e459u,0x3a3d0e06u,0x3a90d04eu,0xbc9afed7u,0xbc8a4ea2u,0xbc877cbau,0xbd107c88u,0x3cb1050eu,0x3cc57f7au,
        0x3c0bfd8eu,0x3a1bea5cu,0x3ccdca24u,0xbbdba470u,0x3ad79c81u,0xbc870ad1u,0x3c6c178au,0xbbfeac14u,0x3c17162du,0x3d054563u,0xbcdaf231u,0x3b854a27u,
        0xbcc0bcf2u,0xbcdd50f4u,0xbcdc0586u,0xbbe6bf78u,0x3b6c9301u,0x3bdbadaau,0xbc985410u,0x3c1b1a36u,0x3c6a9221u,0xbabefbfau,0xbc78157fu,0x3c37dcd1u,
        0x3bad61e0u,0xbc5e21efu,0xbc3442abu,0x3c686becu,0xbcab74bdu,0xbb01e992u,0xbbca5606u,0xbca6c099u,0x3c193932u,0xbbaeaac3u,0x3b9e7cccu,0xbcf6ae3cu,
        0xbce85bd5u,0x3c9a8860u,0x3d090b09u,0x3c1f8647u,0xbc64993bu,0xbcb8547fu,0x3ca33b06u,0xbd0749ffu,0xbc180551u,0xbcdc8c41u,0xbb496aa6u,0x3c0c0287u,
        0x3bebf543u,0x3c977b88u,0x3cab15f8u,0x3c795b66u,0xbcbf1b7cu,0x3c735cfau,0x3ccba631u,0x3c3ae609u,0xbd033ea7u,0xbb34347du,0x3bbaac61u,0xbcd2175bu,
        0x3d21905cu,0xbcb92c94u,0x3c1d7ed2u,0xbcfaaafau,0xbce0b2e9u,0x3c6b8086u,0x3cc44b58u,0xbc99db4cu,0xbbde4219u,0xbcf2273du,0x3b8d79cdu,0x3ca3447cu,
        0xbc6401d3u,0x3c851064u,0x3d1c2bc5u,0x3c5afcdcu,0x3c82c195u,0x3c8ff001u,0xbd0cd446u,0x3c49a626u,0x3a3aa1a8u,0x3cdcadbdu,0xbb0e7c7bu,0xbd268e5fu,
        0xbc99d2d6u,0xbbee3c0bu,0x3ca8bb10u,0xbc6dd81fu,0x3c51a89au,0x3c02cb94u,0xb8b20848u,0x39f667ccu,0xbbfacf29u,0x3cd83f6au,0x3b58f89eu,0x3c01ea75u,
        0xbc866bdeu,0x3cf21458u,0xbbcb563bu,0xb92be745u,0xbc9df5ccu,0x3cba43e0u,0x3ca23ec4u,0xbb90dd6bu,0x3c402d3eu,0xbca2fc3au,0xbc9c0905u,0xbce0e724u,
        0xbc613195u,0xbc2ad95fu,0xba7848aau,0x3d012d52u,0x3cb5dbe6u,0x3ab207fbu,0x3cb43675u,0x395a3b8au,0x3d222939u,0x3b6b92eeu,0x3c6f0a52u,0xbc71cf77u,
        0x3cb4a5cbu,0x3c7f210au,0xbb9e52c7u,0x3b43e8edu,0xbd09c904u,0x3c115429u,0x3cf7b08cu,0xbc85fe2du,0x3cc9d677u,0x3c78fef1u,0xbc4f9877u,0x3d5629ffu,
        0x3d11180eu,0x3ae8153cu,0xbacd635cu,0xbc95e4c2u,0xbcbab166u,0xbce23dc9u,0xbd07d186u,0x3bdf71e0u,0x3ca707fau,0xbc7379e1u,0xbc84526fu,0x3cb5a03bu,
        0xbc8c67ffu,0xbb4cb499u,0xbbacf8afu,0x3d05e139u,0x3ab43bb6u,0x3d099766u,0x3cac45a1u,0xbc43eb1fu,0x3c6f4249u,0xbc8daae6u,0xbc89122eu,0xbcbd00c7u,
        0x3a4d1919u,0xbc2e42cdu,0xbc7b7712u,0x3cd0aadbu,0x3c368824u,0xbc338866u,0xbc6191a1u,0x3b2d75c3u,0xbca3bf64u,0xbc83282bu,0xbd01de6eu,0x3bd76916u,
        0xbcf673b4u,0xbc11558au,0xbc2a98b5u,0xbb7e7de3u,0xbcd463f1u,0x3c877bd7u,0xbca328edu,0xbc0a9636u,0x3b4c158du,0xbc9f2e4bu,0x3c9fadb4u,0xbc0f2a8du,
        0x3c848aabu,0xbbcfe78fu,0x3ad042dfu,0x3c42ddb2u,0xbd047914u,0xbbfcb916u,0xbc621121u,0xbc48bdf5u,0xbb80f125u,0xbca79374u,0x3bcb05e7u,0xbc8d3fabu,
        0x3c89e633u,0xbb283a68u,0xbbef48dbu,0xbbdc5199u,0x3b9c0554u,0xbc049609u,0xbc8b94efu,0x3cb7d393u,0xbaaf4253u,0x3ccb9c45u,0xbba02141u,0x3c743445u,
        0xbd5dc1eeu,0x3c7c86fbu,0x3b9dd276u,0xbc8120a2u,0x3b7b9c1eu,0xbc1aa9ebu,0x3c4fb559u,0x3ce92fc4u,0xbc28d48cu,0xbc7cf790u,0xbc437725u,0xbae356b1u,
        0x3b7db71bu,0xbc99cfd9u,0xb9f74387u,0xbc8ae53eu,0xbc8ee3adu,0x3cceb65du,0x3cf8a9b3u,0x3ccda55fu,0xbbac7e1bu,0x3c8bdef5u,0x3ba02f25u,0x3b10bd61u,
        0x3c58a6f2u,0x3d07eefdu,0x3cc261e8u,0xbbebfb18u,0xbaf20b46u,0xbd1baffcu,0x3d15d04eu,0xbb3db2a5u,0x3c9d52deu,0x3b94b0dcu,0xbc900927u,0x3c8e251bu,
        0xbc828c83u,0xbbd5364eu,0xbc168806u,0x3b83393au,0xbd0b853eu,0x3cd1f389u,0xbc0ccad5u,0x3b71bbf2u,0xbcb2197cu,0x3b66c264u,0xbcdf34eeu,0x3c11232au,
        0x3b3eba93u,0x3c20db5fu,0xbc804fbdu,0xbc8102a2u,0x3c908ea5u,0x3c2eb0d5u,0xbcd343ecu,0x3c721862u,0xbbb81198u,0x3b231779u,0x3bad7395u,0x3b749df5u,
        0x3ce1d7f7u,0xbd0600cau,0xbc5b5cb3u,0x3b4ab70du,0x3c5df2d9u,0x3d1f2568u,0xbca7ee44u,0xbccbcbecu,0xbcdac8feu,0x3c12ca30u,0x3c7383fcu,0xbd20aa22u,
        0xbc3c6cebu,0xbbecf625u,0xbd06cbc4u,0xbc104f86u,0xbbc0a1cbu,0xbbc5c90du,0xbc84e57cu,0x3d2a25c2u,0x3c95f861u,0x3d16e26cu,0xbcd62770u,0xbceb7b70u,
        0xbcb3f0b4u,0x3c8ebf62u,0x3a3d8f39u,0xbcc52a47u,0x395197c0u,0xbc7af55eu,0x3ba50731u,0x3d242324u,0x3c6421b0u,0x3c86d0b8u,0xbcea0f48u,0x3bd9ca85u,
        0xbbd8b125u,0xbcd35853u,0xba0e825cu,0xbb96ec0fu,0x3c11de58u,0xbcf0c737u,0x3c14a8d9u,0xbc469a97u,0x3c8a20aeu,0x3b2066e7u,0xbbce91dfu,0xbc415e1au,
        0x3b9c0a61u,0x3b43ed54u,0x3c20f1a6u,0xb9226f38u,0x3c4b6038u,0x3c374f22u,0xbc8e9b2eu,0xbb12d7cfu,0xbd068cb1u,0x3b962933u,0xbc10294cu,0xbc74b5e6u,
        0x3c1a3ec5u,0xbc789f81u,0xbbdfba01u,0x3a6b40c6u,0x3c8ab708u,0xba44ea34u,0x3ce5906du,0x3c85b26eu,0x3c8960d7u,0xbc3b4ee5u,0xbc8db9ceu,0x3babeb1fu,
        0x3a168c8bu,0x3d3811c0u,0xbc72b92fu,0xbc17ed59u,0xbca4fce0u,0x3ca5558du,0x3c8138d7u,0xbb8bec96u,0xbc9e16cau,0x3b5c3679u,0x3c8da8d2u,0xbc418980u,
        0xbc7ebceau,0x3c950a4eu,0xbb400bf4u,0x3cba8ea0u,0xbc475960u,0xbd29a9f4u,0x3b2ff898u,0x3aef42e2u,0x3cfc12fcu,0xbbac6b21u,0xbb90f64fu,0xbca7d0d5u,
        0x3d43b46cu,0x3cb487d3u,0xbc21cf97u,0xbc44963du,0xbcf5a116u,0x3ce9bf29u,0x3c340348u,0xbc71cdb4u,0xbc606ea7u,0xbce6f58au,0x3cbe06d5u,0xbcc12330u,
        0xbc9d790cu,0x3b3a664bu,0xbbb7447du,0x3b7ba59cu,0xbb750b73u,0xbc723978u,0x3c139bc1u,0xbbfb20efu,0x3c5b4eaau,0x3c44f730u,0xbc36860fu,0xbb0c8857u,
        0x3a918543u,0x3a50835cu,0x3bbbf74du,0x3c9fa216u,0xbb07179bu,0x3a4ae8fbu,0xbcbe1ba7u,0x3b32e25cu,0x3cbdb472u,0xbcff48c7u,0x3c09956au,0x3c1b6270u,
        0xbce4998eu,0xbc3b0bc9u,0x3cd1c0e2u,0x3d1d39deu,0x3c8bd789u,0xbc290a06u,0x3c185552u,0xbc9af7ebu,0xbcfb0e9cu,0x3c99d11au,0x3ce5bb26u,0x3c2f27a2u,
        0x3b23dec6u,0x3c540986u,0xbb5cbaccu,0x3c0e659du,0xbb900524u,0xbc9c59bdu,0xbc111055u,0xbbbf903fu,0xbbed2483u,0xbc5c4253u,0xbc910f85u,0x3c26f958u,
        0xbcf1a29au,0x3cfa986cu,0x3bd4ffadu,0x3c92b17fu,0xbbb4f08bu,0x3cba1becu,0x3b1103a5u,0xbbbb298eu,0xbbc86bd7u,0x3c439649u,0xbcf9cd1au,0x3cf9985cu,
        0x3c6851bcu,0xbc1c7af6u,0xbc793443u,0x3cad0cb6u,0x3ab1c2dbu,0x3c78f584u,0x3ad8ec3bu,0xbccbacedu,0x3c4199f9u,0x3b956513u,0xbb866ea4u,0xbc503ca5u,
        0x3c1498e2u,0xbb878cecu,0x3bf8c43eu,0xbc1313cau,0xbc1ec2b2u,0x3d001370u,0x3cb68921u,0x3c0db809u,0xbcf4166eu,0x3b408a9fu,0xbd0f1bbfu,0x3bd8e0a1u,
        0x3c944dc9u,0x3c6d61e0u,0x3c99c313u,0x3bb9f576u,0x3c8ffa74u,0x3c271d73u,0x3a952e22u,0x3cacc6d9u,0xbbda8e25u,0x3ce78ac0u,0xbbfc338cu,0xba33e4f9u,
        0x3c9d9bc7u,0x3cb0fd4cu,0x3cae6722u,0x3c31229bu,0x3cb82940u,0xba557f9au,0xbc37e81cu,0xbd1fd9feu,0xbc246822u,0x3cf21a18u,0x3c111967u,0xbc92edf5u,
        0xbcb32111u,0x3cd64ef1u,0x3c93994bu,0xbb55fa7eu,0xbb2c70e5u,0xbce1dfb8u,0x3d0a0f27u,0x3c88197bu,0x3cc6480du,0x3c8f1949u,0xbc7853c7u,0xbc7fb90cu,
        0x3b028b48u,0xbd03d77bu,0xbc2978afu,0xbb04ad77u,0xbcf80a24u,0x3ae5a726u,0x3bbcb6c4u,0xbb70a33eu,0x3c307409u,0xbba60d3eu,0xbbc0974eu,0xbd029c36u,
        0xbb2270f4u,0x3cd6e538u,0xbc091ac7u,0x3c7693b2u,0x3c6c98fdu,0xbc4c4df2u,0xbbb012aeu,0xbb789434u,0x3c01e2d8u,0xbc9a413au,0x3bf9cfaeu,0x3bd2bfccu,
        0x3cced7a8u,0x3c1277bbu,0x3c955a1fu,0x3c7db890u,0xbd7869d7u,0xbb30fd8eu,0x3d16cf61u,0xbd1d94fdu,0xbbde3763u,0xbbe5891bu,0xbcdb1b4du,0x3bf2b78au,
        0xbc313d6eu,0xbcb35d95u,0xbc87d25bu,0xbc8932f5u,0x3d02db41u,0xbc37f009u,0xbc15f951u,0x3af2d6a2u,0x3c0d8c54u,0xbcdfa3ddu,0x3b98878du,0x3b822a94u,
        0xbc9382dcu,0xbc419b38u,0x3c9d9f2eu,0xbc5de3a0u,0xbc309e4cu,0xbaad4ba0u,0xbc26d49bu,0xbc22d52fu,0xbcd259c4u,0x3bd2feceu,0x3ca24d99u,0x3c32db99u,
        0xbbcea162u,0x3b73fbceu,0x3cc59d9bu,0xbb0bab5bu,0xbc465609u,0xbc53f99au,0xbaa10fbfu,0x3d0b27bcu,0x3c80e842u,0xbcb30308u,0x3cda418eu,0xbc66aa06u,
        0x3ce19c9cu,0xbcfded88u,0x3d0367ceu,0x3a66053fu,0x3b961fccu,0x3c78163fu,0x3c88b83au,0x3cc50fcau,0x3c1b5d5fu,0xb8d6b2b1u,0xbca8fe17u,0xbb624546u,
        0xbae0729du,0x3bccb3dau,0xbc791d47u,0x3a19d2bfu,0xbcb8407cu,0x3c8f08b2u,0xbba88810u,0x3b8c95beu,0x3cf92362u,0xbc6676e0u,0x3c9c15f7u,0x3ba28aebu,
        0x3d2c00b4u,0xbd1f7e72u,0x3b0a20f3u,0x3c7451e8u,0x3bc99614u,0xbc155152u,0xbc88083cu,0xbc816f27u,0x3c44bff9u,0x3c47a0d3u,0xbca69731u,0x3cb8252fu,
        0xbc318b75u,0x3b0a0172u,0x3b04d788u,0x3d151ab8u,0x3cc92247u,0xbd05e35au,0x3c521fadu,0x3b6c1eb0u,0x3c8ed596u,0xbcbfb1dcu,0x3c65ebaau,0x3bfa624au,
        0xbbb365cbu,0x3c8e11c0u,0x3bdfa5bcu,0x3b0a0957u,0x3ad08948u,0xbc2098afu,0xbbd395a8u,0xbc918f26u,0x3d2cda2du,0x3ba2e2eau,0x3c432bdcu,0xbc1a3e19u,
        0xbc3e2014u,0xbbcf9d81u,0xbbc83535u,0x3c252ea9u,0xbd03fdc9u,0x3baed0c2u,0xbca07b2du,0xbca0a1abu,0x3ac06e6au,0x3d10a247u,0x3ce50d95u,0x3ba26099u,
        0xbbfed722u,0x3cfb990du,0x3a2537ecu,0xbb151840u,0xbb3f18e1u,0xbac9ba0fu,0xba226e7du,0xbd27eda7u,0x3cf888c9u,0xbc843588u,0x3d30c5d6u,0xbba8ebeeu,
        0x3acc5c48u,0xba76c1f8u,0xbc86378au,0x3cf2b440u,0x3bcb99d2u,0x3b9f1f0bu,0x3cc0dfc3u,0xbd0cd621u,0xbc220bccu,0x3c9ade2fu,0x3bd2b062u,0xbd2ca811u,
        0x3b468f8du,0x3c87e8f4u,0xbcd7d3b6u,0x3c5afa86u,0x3c829367u,0xbcbffd6du,0x3c7b04ecu,0x3beeea1cu,0xbbbaca9bu,0xbc2583f8u,0xbbd29993u,0xbcb1e702u,
        0xbd187fb1u,0xbc84a88cu,0xbc231cf0u,0xbbcab73cu,0x3cf2aa09u,0x3b75b4d2u,0xbc24deecu,0x3bedb346u,0x3d107b9du,0x3cae9485u,0x3c95e29du,0xbc388bb0u,
        0xbbb4d0ebu,0x3c9dd0c1u,0x3b9c7317u,0xbc40e7e1u,0x3c0c8246u,0xbbe051b3u,0x3b469ff3u,0x3bb93c52u,0xbbd6611bu,0xbcb50545u,0xb8e84443u,0x3c5ecf42u,
        0x3c803120u,0xbb9b24e8u,0x3c559269u,0xbc7aef72u,0xbba4324fu,0x3c9cdbc5u,0x3ba910d1u,0xbc28e321u,0x3c548fb0u,0xbc1a63a3u,0xbd0922dbu,0x3c911285u,
        0x3a2d1ef8u,0x3c3c0c77u,0x3b7d26cbu,0xbcb18459u,0xbb5458dfu,0xbc7854bbu,0x3bb95adcu,0xbabbfc35u,0x3cd5744eu,0xbc336872u,0x3ccc3be2u,0xbbe40e68u,
        0xbcb6d6fcu,0xbc56967bu,0x38d76b02u,0x3c158d4eu,0x3b02e3c4u,0x3c8a23e7u,0xbc90c583u,0x3d33da45u,0xbc856d96u,0xbb99665fu,0x3cb5c250u,0xbc7a09d2u,
        0xbcf9e9d6u,0xbbd2d5e0u,0x3b355ce4u,0x3d27396fu,0xbcaa857eu,0x3c06b8d9u,0xbc97d749u,0x3cc520c0u,0x3c91f6f5u,0xbcf2175cu,0xbc6e32a3u,0xbcb0152du,
        0x3c947decu,0x3cc2273du,0xbc7c2a21u,0x3c598da1u,0x3c07baebu,0xba1ff203u,0xbb81f882u,0x3cdf1a52u,0xbc93c9c3u,0x3bc66a8bu,0x3c2918c0u,0xbafa3db6u,
        0xbc56d304u,0xbc91a07fu,0xb82e6ca3u,0x3bbe79c2u,0xbd3a0321u,0x3c1632a9u,0xbc415486u,0xba6a997eu,0xbc0696cdu,0x3ccdf4b5u,0x3c22e47bu,0x3bcbd74bu,
        0x3cc4d8eeu,0xba6a316bu,0x3bd22c56u,0xbc759e46u,0xbb350ee4u,0x3cbb539au,0xbc5963adu,0xbcb83802u,0x3cfe3d74u,0xbc616c25u,0x3ca5490fu,0xbba9f5a5u,
        0x3cd8f3ceu,0x3bbc8c01u,0x3cd58e31u,0x3d23bc45u,0xbbf1ec5du,0xbcb3d0c7u,0x3abbf39du,0xbb844214u,0xbc2304ddu,0xbc5d81c1u,0xbb9441c4u,0x3d1e0178u,
        0x3d00027bu,0xbcecc436u,0x3aed2e1cu,0x3c8c9a6du,0x3d16f20du,0x3cb31febu,0x3b7b9114u,0xbcb70530u,0xbbf2d8dbu,0x3c995df9u,0xbb7f6b49u,0x3ce73991u,
        0x3d3fea1fu,0xbc370eddu,0x3b7a7997u,0xbc16ebc2u,0xbc51ffdeu,0xbb664436u,0x3c752bf1u,0xbcb7fca8u,0x3ceb0455u,0x3cc82ed9u,0x3cd7947bu,0xbcc70accu,
        0x3d037795u,0x3c80912bu,0x3b1d5071u,0xbc03ddf8u,0xba8ea6cbu,0xbc1e45edu,0x3c9b1379u,0xbc4e5dccu,0x3b8bb1f7u,0x3cdbf7d5u,0xbbca77acu,0xbc303a41u,
        0x3c31b659u,0xbb50548cu,0xbb43b440u,0x3ba62c90u,0x3bf4e36bu,0x395f90d2u,0x3c297372u,0xbc1ca751u,0xb8835279u,0x3a4da8fdu,0xbd177071u,0x3cceacd9u,
        0x3caae08au,0xbc31f39du,0xbc875dfcu,0x3cb24b78u,0x3a3551deu,0xbb183cbbu,0xbbde91aeu,0x3c9050f9u,0x3c796394u,0xbc67db0cu,0x3ccc2049u,0xbc09e2e2u,
        0x3c705a40u,0xbbed4be1u,0x3c228aeeu,0x3c75cc68u,0x3cd14c1au,0x3c96c611u,0xbc21e728u,0x3c07b3c2u,0xbd24e98cu,0xbcca7ae5u,0xbc440336u,0xbbf10adfu,
        0x3c3b9a2fu,0x3c01085fu,0xbcac04feu,0x3cf213b6u,0x3cb9c321u,0xbb973e59u,0xbc3f2e11u,0x3bae4c2cu,0xbcefad49u,0x3b64af36u,0x3c99d1bbu,0x3d0facafu,
        0xbb2c2828u,0xbbf9d782u,0xbcf1858eu,0xbc664f71u,0x3c0b7c1au,0xbb2f955du,0xba802abcu,0xbc17b098u,0xb983397au,0xb98abe8au,0xbd1f569du,0x3d4442a3u,
        0x3b3ca501u,0xba49e479u,0xbc343490u,0xbc4e5789u,0xbc1af1f9u,0x3c430af1u,0xbccd8637u,0xbc0c42d1u,0x3cf9aa3eu,0x3cb0a3c6u,0x3b2d0e68u,0xbb5e13beu,
        0x38b0cfa3u,0x3c8d4ee2u,0x3bf80dd1u,0x3c0a0ab6u,0xbaeb927fu,0xbc1e3abeu,0xb853ff60u,0x3a57f165u,0x3bc63d1eu,0x3bdc6b3bu,0xbbab8072u,0x3c83cdaeu,
        0xbd0ab5a7u,0xbc090e5bu,0x3c27424fu,0x3b8af011u,0x3bc6301du,0xbcc5194cu,0xbb14fd61u,0x3894170fu,0x3b2f3e56u,0xbc81b952u,0x3c0b1b2du,0xbc9624d7u,
        0x3b989e17u,0x399a4746u,0xbc8654f3u,0xbc828a0fu,0x3c979ddeu,0xbb3eb111u,0x3ca730e2u,0xbcb743cdu,0xbca0d990u,0x3cefad0au,0xbd00966cu,0x3c326497u,
        0x3caa04a8u,0xbb6c9c6eu,0xbbe16c1eu,0xbaf795e5u,0xbc2471cau,0x3c17c208u,0x3c921534u,0xbc8fa7beu,0x3b408cbcu,0x3c169867u,0x3c919a0eu,0x3bf31cd9u,
        0xbb3c5789u,0x3bb7c4a4u,0xbd0f1db8u,0xb962094fu,0x3b8df906u,0xbb1dc541u,0x3ce73edbu,0xbc803dc6u,0xbcebab48u,0xbc955f56u,0xb7b0fe47u,0x3c5c79cfu,
        0xbab40a5fu,0x3c36b2b0u,0xbcb9082au,0xbbe8aefau,0xbbc0073au,0xbc7344f2u,0x3ca3f536u,0x3d07d1fau,0x3c31aa38u,0x3bc3d727u,0xbc3d2b4fu,0xbd100896u,
        0x3cc099eau,0x3c773da2u,0x3bc45495u,0xbb7095ceu,0x3bf2e896u,0xbc861e41u,0xbb198353u,0x3c803076u,0x3ce2787bu,0xbca4008bu,0x3c35e36au,0xbb6d81ceu,
        0xba30bfc1u,0x3ca0e368u,0xbcf713cfu,0x3b8ff9c2u,0x3d2364e7u,0x3d2cd85fu,0xbb12a0a2u,0xbcd9fbdeu,0xbc4d4eb6u,0x3d1802b0u,0xbc92844eu,0xbbddac23u,
        0xbbcbb213u,0xbc853e0bu,0xbc2f37a0u,0xbc341017u,0x3babd6f9u,0xbb95d787u,0x3c7c1fa4u,0xbc5bbaf9u,0xbc329a50u,0xbba8ac62u,0x3ccc496fu,0xbc8a70cdu,
        0x3b4db354u,0x3c3ca2beu,0xbc84e596u,0x3c97d439u,0x3c8683f5u,0x3bdc4c34u,0x3c295978u,0xbc2e680du,0x3c6f3065u,0xbc6637e1u,0xbc48df65u,0xbc01db50u,
        0x3c038ad2u,0x3c1d6b56u,0x3c586e64u,0xbbf11399u,0x3c8d67b9u,0x3c08bed1u,0xbcaf01bfu,0x3b27619au,0xbcbf9576u,0xbcf43c5bu,0x3ca0dc2au,0x3cfc57b1u,
        0x3d38364fu,0xbb934cfau,0x3d295547u,0x3cd21e64u,0xbc79e64du,0x3cc20b8du,0x3ca4763bu,0x3c80a36bu,0x3c6bdcb9u,0xbb1fdd00u,0xbc33c90fu,0xbc479d91u,
        0xbc0005c1u,0xbd0100c1u,0x3cef0203u,0xbb456163u,0x3b37e1e1u,0xbc94e5f9u,0x3cb49f56u,0xbbb52bc4u,0x3c97d732u,0x3cc6f27du,0xbcfa5962u,0x3b96ecf7u,
        0xbce0c67eu,0x3c969518u,0xbca7dad9u,0x3c8abd32u,0xbc986b35u,0x3c773686u,0x3cd20613u,0xbb965f17u,0x3bc4cd7bu,0xbc6a0d40u,0xbbe0d05bu,0x3d1b7342u,
        0xbc8c2f5au,0x3cc7e2b4u,0x3c944f4cu,0x3b4165eeu,0xbb2db9cbu,0x3c5d63c9u,0xbb88bd61u,0x3c646ef4u,0xbc5213f9u,0xbc92eac2u,0x3d17b14cu,0x3bba1744u,
        0x3cc279feu,0xbbcc66c3u,0x3caab891u,0xbbd51139u,0x3c4e7aaeu,0x3bfe06bcu,0xbc3a930du,0x3c498e01u,0x3cfa99ebu,0x3d045afau,0xbafb6843u,0x3cf457beu,
        0x3c44ac87u,0xbb5d68e4u,0xbd0c7706u,0x3c958e2bu,0xbb312b85u,0xbcd1acf4u,0xb94e22f1u,0xbca70300u,0xbb4b1e15u,0x3cdaeb32u,0x3ca51487u,0x3d24f91bu,
        0xbc2a223fu,0xbcaada38u,0x3c2b2748u,0xbc9159ecu,0x3b8a2c66u,0x3baacd12u,0x38825f0au,0xbd135a73u,0xbc99a743u,0x39cbbf99u,0xbcced425u,0xbc47e69au,
        0xbc492e2au,0x3c20c504u,0x3bc531f9u,0x3c86f7c3u,0xbbb9f659u,0xbab41bf1u,0x3b3e1197u,0x3b98be40u,0x3ba1c8edu,0xbc861687u,0x3c0d6f03u,0xbb4a5d69u,
        0x3b7d35edu,0x3c871a00u,0x3ca8993bu,0x3c8067afu,0xbcd74dd1u,0xbc1f746fu,0xbc9c062eu,0xbca91b8fu,0xbbbb85ffu,0x3be0f6e7u,0x3b840159u,0x3c529246u,
        0x3d1806f3u,0xbc3adf7du,0x3cccb807u,0x3c4d5921u,0xbbee7365u,0x3d12beb1u,0xbca29cf7u,0xbd14c006u,0xbc1f3437u,0x3be1f553u,0xbc11df41u,0x3aadac3du,
        0x3bae67f2u,0xbc667b1fu,0x3d051304u,0xbc0a1464u,0xbce03fa4u,0xbd11c669u,0x3d03c020u,0xbbc08836u,0xbd16b2d8u,0xbc3677a5u,0x3c8b25efu,0xbc37d6ecu,
        0x3c3d7b72u,0xbbe5713au,0xbc95f037u,0x3c903b75u,0xbbbbd5fbu,0x3d003d1fu,0xbce42b16u,0xbcf14d09u,0x3c4e2da9u,0xbcdd597fu,0xbbe02cdfu,0x3c558888u,
        0xbbc9c78cu,0xbc87459cu,0x3caa0e57u,0xbbd2e31du,0xba012153u,0xbd13c3abu,0x3ca2e35au,0x3be657adu,0xbb486ee1u,0xbadc9014u,0xbacc4d20u,0xbc7ca369u,
        0xbc7543d0u,0x3bf08051u,0x3c0e024bu,0x3ce7033bu,0xbc9b32c9u,0xba4df5d4u,0x3b9d2536u,0x3cc14e6bu,0xbcd9cd66u,0xbc0383cdu,0xbbb0884du,0x3b9aaa73u,
        0xbd40b91du,0x3c291764u,0x3b835637u,0xbbb1133bu,0xbccec4f7u,0xbc1473a0u,0x3b19f37eu,0xbbab997fu,0xbc911216u,0xbba71971u,0x3c4afb42u,0x3b2b744eu,
        0x3b0d564du,0x3c41b5adu,0xbc0ab22fu,0x3ca3b94au,0xbc8489f6u,0xbc976b61u,0x3c6ca2e8u,0xbd1a0b75u,0x3b81ba5du,0xbc019ad8u,0x3cd8c14cu,0xbbd9cfdcu,
        0x3d06b0a9u,0x3c85532eu,0xbaf5199eu,0x3d1bb277u,0xbcad3161u,0xbc3dee3fu,0xbc43a253u,0xbc40a839u,0xbc48cbf5u,0xbc6c3c24u,0x3cc94e25u,0xbc81dbbfu,
        0xbcef18beu,0xbbf04918u,0x3d06f5ebu,0x3cd34ab1u,0x3c2206c9u,0xbc990279u,0x3c240221u,0x3c989119u,0x3c43be8du,0x3c896689u,0x3b8aeb96u,0x3bb47fb1u,
        0xbcebebf5u,0x3c335903u,0xbb8edd50u,0xbb283d82u,0xbcbcbe78u,0x3cbbc81au,0xbcded9f6u,0xbbff50a3u,0x3c8b1e5au,0x3c3c0d01u,0xbb6d687du,0x3c4e29b3u,
        0x3cbae031u,0x3ce1330au,0xbb4e1e3du,0x3c22b8b4u,0x3cfb5555u,0x3ce63392u,0x3cb7f59eu,0xbcc73238u,0xb948d2b3u,0xbc17ccc1u,0xbccf2b94u,0x3b793d50u,
        0xbacc16fau,0xbbc5fcf3u,0x3ce15ac1u,0xbc3218bau,0xbca01cf9u,0xbd12648bu,0x3c2e34beu,0x3b23b5e2u,0x3c8e906cu,0x3d04a38cu,0x3b622efcu,0xbc732018u,
        0x3c7535d1u,0x3b40d329u,0x3afa8426u,0x3ca44748u,0x3cd69d02u,0xbcf7dc42u,0xbc1123b5u,0x3d105be2u,0x3c6feb06u,0x3cecb881u,0x3ba64e34u,0x3c8ff9fcu,
        0xbb61a22cu,0x3bff78bdu,0x3b8cc3a1u,0xbbfe10f8u,0x3c32f48eu,0x3cd0a4e5u,0xbd046edbu,0xbcde6971u,0xbba43f6eu,0x3c8e7eb8u,0xbc19fcc9u,0x3c810328u,
        0x3d005cffu,0x3c25f3ffu,0xbcf7f0dau,0xbb6c97b7u,0xbb0d802cu,0x3caaa6f1u,0x3ba126afu,0xbc63aec7u,0x3cbb7f12u,0xbcec89a8u,0xbc9030acu,0xbc3f1319u,
        0x3cc4678cu,0x3cda2f2eu,0x3c8522feu,0x3cc0c912u,0xba2d28c4u,0xbcb0045fu,0x3c7d5c8au,0x3cd5ef8du,0xbc19911fu,0x3bc1ee89u,0xbae6e47bu,0x3c80e3bbu,
        0xbd28abb2u,0xbbfe3c80u,0xbcc821ffu,0x3a8a4833u,0xbbd946f1u,0xbd0fbcd5u,0x3a182657u,0xbbc76e98u,0xbd3df6afu,0x3d2231ddu,0x3c860011u,0xbb6a78feu,
        0x3c7e0cf2u,0x3c793122u,0x3a4e2ec3u,0x3c83f960u,0x3d3f544cu,0xbbf17a99u,0xbc946b50u,0x3b911e49u,0xbc15b0e7u,0x3c1ae0f6u,0x3cbfe70eu,0x3d09bcf5u,
        0x3ca32e58u,0xbc1218deu,0x3c92c999u,0xbb8ed802u,0x3c7d24adu,0xbbbaf79du,0xbd003db8u,0x3bcd9d61u,0xbd17e3adu,0x3d2f8230u,0xbbfcb9cbu,0xbd217b43u,
        0x3cf1377eu,0xbd224ffdu,0xbb7007f0u,0xbcbc05bfu,0x3c42c2e4u,0xbc7c91d3u,0x3c86153cu,0x3c1523c6u,0xbb2feb94u,0x3c50c480u,0xbb6e7710u,0xbc0070d5u,
        0xb9891a8fu,0x3ca7d677u,0xbbab059au,0xbbc1e3aeu,0x3bd0b8aau,0x3c809eaeu,0xbc8ab94bu,0x3ccb65a7u,0x3cad4ef1u,0x3b6c1b88u,0xbc478c9bu,0x3b7bbb36u,
        0xbd1cc903u,0x3bfaf80bu,0x3c247b1au,0x3c5a831du,0xbc1deb11u,0xbaf48c57u,0xbc4cba0cu,0x3c93a86cu,0x3d054341u,0x3ca30025u,0x3be0c241u,0xbc2fdf8fu,
        0x3c5a16f9u,0x3b962f10u,0x3b05d50cu,0xbc8b6271u,0xbcb39132u,0xbd1a7054u,0x3b689373u,0xbb7f7535u,0xbcf60b77u,0x3c640fe6u,0xbb8a69c0u,0xbb5bc9cfu,
        0xbc095bdfu,0xbba157e9u,0xbc6edec6u,0x3c81d2f7u,0xbc89e08eu,0xbb621531u,0xbb09e56fu,0xbcdf1ef0u,0xbd353812u,0xbcb1d889u,0xbbca672au,0xbc6bc72au,
        0xbbbe1eadu,0x3c99a064u,0xbceca061u,0x3b1cefbbu,0xbc980a1au,0x3d1848aeu,0xbc0e3697u,0xbcc322deu,0x3d1c65d5u,0x3cba4850u,0xbcfb97fau,0x3c816536u,
        0x3ce645ebu,0xbc2cb54cu,0x3b69bc91u,0xbc0fd139u,0xbc61a43fu,0xbd53431fu,0xbd0ec19bu,0x3c9c4a51u,0xbb982aacu,0xbd020a74u,0x3ba733dcu,0xbbd00a54u,
        0x3c154f29u,0x3c8729e3u,0xbd15f59au,0x3c175603u,0xbafaf3e8u,0xbc1e03bcu,0x3c8fa7d6u,0xbcfecefbu,0x3cded69du,0xbd100153u,0xbc503bf0u,0xbb3b45adu,
        0xbc98b913u,0xbc647972u,0xbc8a9eceu,0xbc88b58fu,0xbc48b023u,0x3c318b06u,0x3bd40fb3u,0xbc994184u,0x3bb56df8u,0xbc154a0eu,0x3c9e6785u,0x3c7c2b42u,
        0xbd10f4d1u,0x3ae193fbu,0x3cdbdcbcu,0x3b966892u,0xbcf96e86u,0x3ba2ac53u,0xbc180ebbu,0x3cf5eae3u,0xbc07445au,0xbc6ecf6eu,0x3c92dcffu,0xb931f092u,
        0x3c8e3f24u,0x3bc48313u,0x3c1cd38bu,0x3c058591u,0xbce34a35u,0xbc958fdcu,0x3cb84f40u,0xbc9a134du,0x3cbbf144u,0x3bdd6577u,0x3c50ae91u,0xbc57f774u,
        0xbc76b28fu,0xbd4a4131u,0x3c8b0db0u,0xbc8723f8u,0xbb216881u,0xbcf66e0du,0xbd2882e3u,0x3d2649c6u,0x3b2fe58du,0x3c124a61u,0xbcad5fc2u,0x3bdf3e87u,
        0xbbf0c398u,0xbc4bc5bdu,0x3c61d2d5u,0x3d0b435cu,0x3c9e1b17u,0xbc18a20du,0x3c9cbaa1u,0xbcca7662u,0x3b073c0fu,0xbc853e31u,0x3bc08390u,0x3c2d8437u,
        0xbbc5e4b0u,0xbcb3ef82u,0x3c9027b5u,0x3ceb09ebu,0xbd020bb1u,0x3cec83e5u,0xbc7b3e69u,0xbc26383fu,0xbd1cb2d5u,0x3b7485ceu,0x3cec9281u,0xbc954f4du,
        0x3d508d71u,0x3cf62287u,0x3c963022u,0x3a0a5661u,0xbcfd29c1u,0xbc3ccc99u,0xbc58e29au,0xbcba1721u,0x3d0e568fu,0x3bab2f6eu,0x3c5aeeb3u,0xbca59d9cu,
        0xbcac3c97u,0xbba26f29u,0x3bc338e8u,0xbb287bc3u,0xbb2e5998u,0x3c12722au,0xb913a8a6u,0xbca48095u,0xbc557f25u,0x3d01181cu,0x3c85f89bu,0xbc866f5cu,
        0x3bcb1c1bu,0xbb35a793u,0xbc92db01u,0x3bede84au,0x3cb1ed21u,0x3cf33c93u,0xbb425ad4u,0x3bbabd3du,0x3b40a1eau,0x3b4b2039u,0xbbf8588eu,0x3a7f80fcu,
        0x3d13b0fdu,0x3d06d5d9u,0x3cf0d7e4u,0xbcbd29f1u,0xbc1e8d71u,0xbca50064u,0xbd2fac32u,0xbc13d184u,0xbbef7daeu,0xbc6f9e33u,0x3c96a1d7u,0xbc062b9au,
        0x3c9fee8au,0x3c73e337u,0x3c11812au,0xbc8151f7u,0x3c2a27a5u,0x3cb64f9au,0x3ced6dbau,0x3c7a10f8u,0x3c7e74ebu,0xbbfdd5dcu,0x3c93ea25u,0xbc81c824u,
        0xbbfb71dau,0xbd2b9602u,0x3ccb7049u,0xbc5974d6u,0xbc5112cbu,0x3c4b8e43u,0xbc7e9d30u,0xbd9869e5u,0xbbf46826u,0xbcd0ed47u,0xbccb5b26u,0x3be849b9u,
        0x3c13ea07u,0x3c90d2b8u,0x3d21e511u,0xbcb24a9du,0x3b894bf4u,0x39d08966u,0x3cb9d6ebu,0xbb2881a1u,0x3c7fbf4eu,0xbaf68106u,0x3b0f6e2au,0xbcd9ff02u,
        0xbc857ec7u,0x3b4a2054u,0xbd4fb1c1u,0x3c090b1du,0xbc11d71cu,0x3c98075du,0xbbd9c1f3u,0xbd1f4d93u,0x3ca53022u,0xbbffbd7du,0xbc5ed2a5u,0x3bfdbf3du,
        0xbc7301e8u,0x3b7fc153u,0x3c57a93bu,0x3c7a9a2bu,0xbbab4c74u,0xbc6570b3u,0x3c7fe332u,0xbc3815f1u,0x3aaac484u,0xbd24d3c7u,0xbc5ccff5u,0x3c1eb089u,
        0xbc875b7du,0xbc919689u,0xba1e5126u,0xbb63a069u,0x3cae2cbdu,0xbc96f110u,0xbced9afcu,0xbcf0a50bu,0x3c56ad3du,0xbc66c25eu,0xbb139f67u,0x3ce3d803u,
        0x3cc80579u,0x3b670a90u,0xbc288167u,0x3c8f8e94u,0x3d017ac0u,0xba382fa1u,0x3c45e969u,0xbb20a82eu,0xbc9803c9u,0x3c2e5f0fu,0x3d219073u,0xbb6f219cu,
        0xbb5ce250u,0xbbda9f3au,0x3c77d9bdu,0xbc508012u,0x3d116a4cu,0x3c31bab7u,0x3cd76c2fu,0xbc9d85bbu,0xbcb45ee2u,0xbd0992f1u,0x3c8e4d5au,0x3bb3aad6u,
        0x3d1801d7u,0x3bd44639u,0xbabc09d9u,0x3be23d0fu,0xbc5010e5u,0xbc6b9214u,0xbc84e9aeu,0xb97d23ebu,0x3c143621u,0xbc9c225bu,0x3bb14bb8u,0xbc5e58c0u,
        0x3baec079u,0xbc02f468u,0x3d170058u,0xbcc14e28u,0x3bf60bdfu,0x3c4808ceu,0x3c9b840au,0x3b8c94b4u,0x39f97959u,0x3c352940u,0x3c45c1aau,0xbbdd6822u,
        0xbb1dffd9u,0x3c8744b6u,0x3c789faau,0xbc784188u,0xbcf10d1au,0xbc26f560u,0x3be52c92u,0xbb756f47u,0x3bb3e660u,0xba90e0d8u,0xbcd77963u,0x3bcd837eu,
        0x3bf56b23u,0x3d28c0a7u,0x3acab2c0u,0xbcb357c0u,0xbc726584u,0x3d404774u,0x3d067255u,0x3bfe3742u,0xbd385804u,0xbc5d8419u,0x3c3c2ce2u,0xbcd5a75au,
        0x3cba0768u,0x3b63d8dau,0xbcb4b718u,0x3cbb5338u,0xbb81bfb5u,0x3a5478abu,0xbca1654fu,0xbb7194d6u,0xbc51ac1fu,0xbc9912f2u,0x3bb614b7u,0xbc411a78u,
        0x3bf39b37u,0x3ca02eb4u,0xbc8efa20u,0x3d3862b0u,0xb9873788u,0xbcb94030u,0x3c00f5aau,0xbc7ed197u,0xbd0d41b6u,0x3c6f38a8u,0xbcc9c296u,0xbaf8f102u,
        0xbc9e2f1du,0x3cc8eba5u,0x3c26bc35u,0x3c07b48eu,0x3b02a358u,0xbbb1ea28u,0x3c8bc2beu,0xbca10793u,0xbb9e4747u,0xbca4ee17u,0x3d016c7bu,0xbb36cbaau,
        0x3c737206u,0xbbb67d1au,0x3ab4004eu,0x3c2c7fc1u,0x3ca97d8au,0x3967a904u,0x3c33e011u,0x3c9a09e3u,0x3c3c39e8u,0x3ce2a233u,0x3c89b76cu,0xbc605275u,
        0xbb3dfa84u,0xbca6d372u,0xbcac57d2u,0x3c3eca55u,0xbc2bfbebu,0xbcd9ef12u,0x3cab0512u,0x3c7e2551u,0x3a076fcfu,0x3b38160cu,0x3b36548cu,0xbca66b6bu,
        0x3b5f28bdu,0x39c26a93u,0x3c84a9ceu,0xb9efbba9u,0x3c80f339u,0x3d22f554u,0xbd07485du,0xbcd11e0bu,0xbc73bb3cu,0xbb5972ccu,0x3bfeaf18u,0x3c4d84f1u,
        0x3c4a37a7u,0x3bf885b5u,0x3a1aff9bu,0xbb6c1399u,0xbbccacd0u,0x3c366758u,0xbb9dd113u,0xbc42bdabu,0x3c6475e2u,0xbb80b5b9u,0x3cb4d569u,0x3c1fce6bu,
        0x3b1e6124u,0x3c932e09u,0x3c384f28u,0x3b16c6c0u,0x3c9ecc5eu,0x3bfdcbc5u,0x3cc9b21du,0xbb0231dcu,0x3cb7c9d5u,0xbb93671au,0xbc60261au,0x3cc2d1fdu,
        0xbc56611eu,0xbc93ec3cu,0xbb8fff9bu,0xbb6e01e1u,0xbb7c4133u,0xbc482b8du,0xbcd079ddu,0xbcd483deu,0x3c9b9eddu,0x3cce584eu,0xba12aa5eu,0xbc62c58fu,
        0x3cc6ac8du,0xba95373bu,0x3bb6fc30u,0x3c493ed5u,0x3c6a8829u,0xbad5e32bu,0xbc54d081u,0x3c920ea9u,0xbce01e78u,0xbd1bbfc4u,0xbcd1a126u,0xbcdab6edu,
        0xbb884dd1u,0xbba65a9du,0x3cac4aa9u,0x3cf8ac69u,0xbac8f44au,0xba9edea2u,0xbc8fe314u,0x3c1c2d13u,0x3c776432u,0x3c99f2f5u,0xbca321a1u,0x3c80ae1fu,
        0x3cf70a2bu,0xbce0d9ebu,0xbc8f1272u,0x3d01e6f5u,0xbb8407eau,0x3d2d86f5u,0xbcb9d882u,0x3cfa3c3du,0x3a8dd640u,0x3b80d6c5u,0x3ca74958u,0x3c830f15u,
        0x3b017b32u,0xbc984a4bu,0xbcb52385u,0x3cfd45d2u,0xbce0e753u,0xbc44cc5cu,0x3cb2f77du,0xbca285c3u,0xbc252124u,0x3c8edbb2u,0x3cb4d00bu,0xbc9edc15u,
        0x3ce71262u,0x3c0f058fu,0xbce7bd84u,0xbacd5cc8u,0x3b379872u,0xbccfeca2u,0x3aa48cc4u,0x3c4d4a18u,0xbc9186c3u,0xbb348ea5u,0x3cdcd04eu,0x3c7c1ebfu,
        0xbc1b13d1u,0xbca6fe34u,0xbcbc4854u,0xbc8f8a74u,0xbcee0e8au,0x3c5b4f58u,0x3cb4fcdbu,0x3d000620u,0x3cfbd69eu,0xbb78c92fu,0xbb93125fu,0x39c13dffu,
        0xbd108f77u,0x3bdf271fu,0x3c2536e1u,0x3c517127u,0x3b98f647u,0xbcf9631cu,0x3c62043du,0x3d3d963cu,0x3cc73284u,0xbc4e0dfdu,0xbc870f6bu,0x3b3df8dcu,
        0x3c07052fu,0x3cb1dc88u,0x3c654e32u,0x3d3f979cu,0x3b0153a8u,0x3cdaf638u,0xbc706fb8u,0x3cdd0b72u,0x3ca2f987u,0xbc64bb22u,0xbca15ee1u,0x3d10c458u,
        0x3ca3c61bu,0x3c1a2aa6u,0xbb6e0857u,0x3cb7691du,0xbc99c779u,0xbc260c58u,0xbcbae8beu,0xbc8fd048u,0x3b32852cu,0xbc49186du,0xbcb612bfu,0x3a21b1ebu,
        0xbba5fda1u,0x3bf27a40u,0x3c6e6d41u,0x3cc5a2d1u,0xbcee428fu,0xbb8d8357u,0x3cbf5dc1u,0xbba29eb8u,0xbc88428du,0x3a394172u,0xbd79e445u,0x3d0cd61cu,
        0x3d333a4fu,0x3c8f14ecu,0x3b78b036u,0xbad1cce6u,0x3d127205u,0xbc38ee07u,0xbc78a889u,0xbb88e071u,0x3d044ff1u,0xba2c3b2bu,0xbcb19fbfu,0xbbb8736du,
        0xbbe5ff01u,0x3c72c0b1u,0x3bb8a563u,0xbc40664fu,0x3cbcdebeu,0xbc6e7242u,0xbc8c00eeu,0x3a254648u,0xbc0b4b22u,0x3b32d850u,0x3ce0b1c2u,0x3c81e9eau,
        0xbb6b301au,0x3c832dd0u,0x3c7ef6e7u,0xbcbc2679u,0x3c66ff3cu,0xbb42a5e4u,0xbc95eb84u,0x3bfc1c40u,0xbd0bc62eu,0x3bc08acau,0xbc562b4au,0x3d0d0bf6u,
        0x3ac25243u,0xbc223a1eu,0x3c5a24f7u,0xbc144d97u,0xbb0ac943u,0x3caece07u,0xbb487932u,0xbb0505c1u,0x3ced5228u,0xbcad20ffu,0x3bc18318u,0xbc83f1bfu,
        0x3cf95c3cu,0x3d06b5e1u,0x3cbe1cc8u,0x3caf75c0u,0x3be45563u,0x3aaf76c8u,0x3c9930dbu,0x3a9cad16u,0x3cfdecb9u,0xba5bb4c1u,0x3d17af15u,0xbb8d7a5bu,
        0x3caf8d97u,0x3c288dbcu,0x3cd431c9u,0x3ccebd74u,0xbd04ab7cu,0xbcc8992eu,0x3ca2f4eeu,0xbc6cba8cu,0x3bede73fu,0x3cb32d29u,0xbc9c6d93u,0xbcf65a0eu,
        0xbd0bc663u,0xbd12a37bu,0xbc8b699cu,0xbccafabcu,0xbcc0b993u,0xbbaad634u,0x3ba5e1c4u,0x3c4bdb77u,0x3d601359u,0xbb140a29u,0x3c6abbc6u,0x3ad3ec44u,
        0xbb3c4423u,0x3c99020eu,0xbbedb9edu,0xbad20b6bu,0xbc23192cu,0x3a144f43u,0xbd0f4a15u,0xbcd21488u,0xbcb9c8d8u,0xbb796b7eu,0xbc8d7b15u,0x3c2b593fu,
        0x3c517eeau,0xbb9db3f1u,0x3c86e36au,0x3b2f7130u,0x3ce83b28u,0x3cb65b4du,0x3ce08fcdu,0x3b19cb6cu,0x3d2ab498u,0x3c224c10u,0x3c8d3a86u,0xbc21d862u,
        0x3d183835u,0xba2a3972u,0x3995d50cu,0xbc349ebfu,0x394927cdu,0xbc8d50f1u,0x3b6fe384u,0xbd1adc7du,0xbb6af4c3u,0x3c211bafu,0xbb92e153u,0x3c6125a2u,
        0x3bf9d538u,0xbc0b126au,0x3c30535au,0x3ca05357u,0xb9c6d4c2u,0x3b4251a4u,0xbc6e1df1u,0xbcc3bbacu,0x3bce6052u,0xbd1af42bu,0x3c87304bu,0xbbdaefbau,
        0x3cc1331eu,0x3bee6ebbu,0x3c6f10ebu,0xbc2bc60au,0x3bda3b47u,0xbb81fc19u,0xbc43dd60u,0xbd026b3bu,0x3c824743u,0xbc275386u,0x3d106390u,0x3cd0bf88u,
        0xbc97bdf9u,0xbbcedeabu,0xbd04b069u,0x3b1aa6a9u,0x3cd30d6fu,0x3ac34486u,0x3ace8dffu,0xbcd2dea1u,0xba242ce3u,0xbc628081u,0xbcb30e97u,0x3bea3481u,
        0xbc580b64u,0x3c7ad683u,0x3bf0d813u,0x3cad1b55u,0xbc371cd3u,0x3c8f9afeu,0xbc6167afu,0x3be34b0du,0xbc51c687u,0xbd1e31a3u,0xbc15a72eu,0xbafdb5d2u,
        0x3c9bd988u,0xbc877174u,0xbcd81842u,0xbcae8b6fu,0xbcc9eec8u,0x3bdcfe7au,0x3cc1cebbu,0xbb8272beu,0xbcdc3df7u,0xbcca2431u,0x3af6638bu,0xbcbb66a9u,
        0x3cada038u,0x3b60d382u,0x3d2d32d6u,0xbcf49592u,0x3827187cu,0x3c3b035du,0xbd018788u,0xbc46d53bu,0x3cbb2ebdu,0x3b8e8ed5u,0x3aa3b9c9u,0xbd07a18eu,
        0x3c010b17u,0x3b3d7a00u,0x3cb4f0a3u,0x3cab836cu,0x3bd332dbu,0x3c4f6e88u,0xbc05c5c2u,0x3d03f608u,0xbbf5b128u,0xbc752b6cu,0x3ca48924u,0xbc724e93u,
        0x3cac15fdu,0xbbc1805au,0x3ca04e0bu,0x3c244a23u,0x3b9fac1cu,0xbad981a4u,0x3c71278au,0x3c3612a7u,0xbc875aecu,0x3d045087u,0x3c9387bbu,0xbcb8c923u,
        0x3b60775bu,0xbcbdc99au,0xbc96f56du,0xbb6b75dau,0xbbc4df9bu,0xbc1dba8du,0x3caf8963u,0xbc8adc11u,0x3aab2c94u,0x3c51f1cbu,0xbc1459a5u,0xbbcd0ea3u,
        0x3c4ea170u,0x3b5e3bc7u,0xbc583f66u,0xb7437d8au,0x3c325cd1u,0x3bae523cu,0x3c709ba9u,0x3d8061c3u,0xbcbe999cu,0xbcf0f45cu,0xbd0fe500u,0x3c1ff6b2u,
        0xbc9fa5c5u,0xbce14fcau,0x3bb8f483u,0xbc8a74a0u,0xbc813207u,0xbb47d646u,0x3c6d883du,0x3c1b7757u,0xbb866046u,0xbccb29acu,0x3cf9033cu,0xbcff2afeu,
        0xbcce7b2fu,0x3ca76fdeu,0xbcf33362u,0x3b9ffb1bu,0xbb2ec453u,0x3cb7fa0cu,0xbc570608u,0x3c38a6cdu,0x381fc9e0u,0xba5c4682u,0xbc5444d4u,0x39464c78u,
        0xbc13b556u,0x3c818c7au,0x3bafc77fu,0x3c1e11d6u,0x3b851fd7u,0xbd072c2fu,0x3c4a2c0au,0x3cba54dbu,0x3a20e999u,0x3be0da6fu,0x3c063d23u,0xbc8c4f52u,
        0xbc4d143du,0xbcd727beu,0xbc8a6518u,0xbcb0b304u,0xbce78f0au,0xbd2edaffu,0xbd3d5abbu,0xbca30cdau,0xbcc5dc0cu,0xbbcce098u,0xbcc13264u,0xbca5e179u,
        0xbc8f3c93u,0xbc773537u,0xbbdc6f2eu,0xbc96ab1au,0x3b0845cfu,0xbccbf793u,0x3c125f8cu,0x3b2d7581u,0xbc78f26bu,0x3d11fdfbu,0x3ab20dccu,0xbc5713edu,
        0x3cc09d6eu,0x3c01bdefu,0xbd3151d1u,0xbc01a12bu,0xbb8616ecu,0x3cd0bc1cu,0x3ccd4d4eu,0xbc6fc57au,0xbc9eaf56u,0x3aa453c5u,0x3cef1458u,0xbb320256u,
        0x3af2b639u,0xbc714ad4u,0xbc9ead3fu,0x3c264dcbu,0x3cf452abu,0xbc133087u,0xbc31ac00u,0x3c4fada9u,0x3ce986dfu,0x3c67d50au,0x3c4795c3u,0xbc0601a3u,
        0x3cea8f12u,0x3b9987a6u,0x3cd28c48u,0x3c8c65edu,0xbcc320c2u,0xbbe5d0a3u,0x3c8449a5u,0x3d0756deu,0x3c01837cu,0x3bd29572u,0xbb49b5d1u,0x3bcaaa0bu,
        0x3d1346dfu,0x3cdeac58u,0x3b953913u,0xbc29f44au,0xbcfeced1u,0xbc925707u,0xbb94a693u,0xbc9147aeu,0x3cf59299u,0x3cb34db3u,0x3c177e96u,0xbcf3de4eu,
        0x3d132a1cu,0xbd2c988au,0xbd251519u,0xbb871982u,0xbc1d43eeu,0xbc0967bfu,0x3c2487f9u,0x3d17d411u,0x3b6c4b2bu,0x3c57f918u,0x3cc0a98cu,0x3ca8f2cdu,
        0xbc69d72bu,0x3ba020e0u,0x3c1a8d06u,0x3c8e247cu,0xbc9108feu,0x3cbcc2a2u,0xbc8b9e93u,0x3c4f06fau,0xba5bbaf7u,0xbc81aa93u,0x3c563928u,0xbc6258fdu,
        0x3c85fdb5u,0x3c85b163u,0xbc273d25u,0x3c73a364u,0xbc215870u,0xbd0e7bc2u,0xbb7e26fau,0x3b8fa57du,0x3c8119eeu,0x3a69588au,0x3c9f0642u,0xbbad0562u,
        0xbd229451u,0xbcbd2c6fu,0x3bb51158u,0x3c14feb9u,0x3c1d1ea4u,0x3bb911f0u,0xbb92d35fu,0xbc80c5f3u,0xbcb447a5u,0x3cf1dd95u,0xbbffd179u,0x3cfddd08u,
        0x3b3b4719u,0x3cab5224u,0xbd384434u,0xbd019e66u,0x3c54d257u,0x3bcdb63fu,0x3cf71947u,0x3c2c7c1cu,0xba429716u,0x3cc7f4b6u,0x3c3af0f3u,0xbcae9ac4u,
        0xbb164b7eu,0xbcaacb65u,0xbaca6446u,0xbd05f5ffu,0xbcf6e7f5u,0x3b94a994u,0xbc3e5d7cu,0xbc2e1aaeu,0xbb3ffee3u,0x3bbfc125u,0x3d2a59bfu,0xbd12b758u,
        0x3cc6037du,0x3cb69e30u,0xbc6318c2u,0xbcaa2925u,0xbce21192u,0x3ca6c013u,0x3c83773bu,0xb9fe7074u,0xbcffbc0fu,0xbd0aa417u,0x3c375b82u,0x3c8855e1u,
        0x3ca4c26fu,0xbcb137ecu,0xbccc852du,0x3c880421u,0xbb8ad9f0u,0x3ad09ff4u,0x3bfcefb3u,0x3cc1572du,0x3bc73612u,0x3be62a5du,0x3bb97289u,0x3c7c273bu,
        0x3cde2b2eu,0xbbd68c49u,0x3be95168u,0xbd1acdfdu,0xbc8f22e3u,0x3af0d88fu,0x3c99f711u,0xbcbc77e5u,0xbd25c12cu,0x3c9b28fau,0xbc0b0bcfu,0x3c02a23au,
        0x3c9f7ef9u,0xbc7736bfu,0xbc0b1b3fu,0xbc866341u,0x3cef747fu,0xbcc0426eu,0x3bdd2b06u,0xbcac5c31u,0xbccef9a1u,0x3cac05e5u,0x3c10db91u,0x3bbce447u,
        0x3b7fb81eu,0x3c398111u,0xbcbcbe55u,0x3c44e406u,0x3cb49d29u,0xbc633db1u,0xbb7953e6u,0xbb84e830u,0x3c4eeb5eu,0x3b69b77au,0xbd68f4adu,0xbc47d106u,
        0xbc26b39bu,0x3bb448a3u,0x3c6f65f8u,0x3bfe1cfau,0xbc7c56bfu,0xbc8b3552u,0x3cd46898u,0x3caaaf71u,0xbc8ee245u,0xbb27879du,0x3c31ad6eu,0x3c1c6132u,
        0x3cb8221au,0x3d36b63du,0x3bebfc6fu,0xbcf35633u,0x3bdf04c6u,0x3ac771a3u,0xbd0821a9u,0xbc964780u,0x3c4d0a84u,0xbb18886du,0xbc52dbf7u,0xbca4c50eu,
        0x3c1078f6u,0xbbc06039u,0xbc197b8cu,0xbd0f99d3u,0x3bd3af63u,0xbc9bf991u,0x3b688bd6u,0x3ca4eae3u,0x3cda67e2u,0x3c92c20cu,0x3c184a1cu,0x3cd63625u,
        0x3cb224d1u,0x3c46b288u,0xbc7fbc34u,0xbb377c04u,0xbca07fdcu,0xbcc2dfd5u,0xbc0c4cd4u,0x3d14019eu,0x3ca82a44u,0x3cd3d93bu,0x3c3b7f1fu,0xbbe493afu,
        0x3c70fbfcu,0x3ce5018fu,0x3c79718bu,0xbb40bdb3u,0xbc08a249u,0x3c33243fu,0xbcd1b667u,0x3c0c1047u,0xbc4b3369u,0xbd0d26fcu,0x3cce3f19u,0xbcf8aac9u,
        0x3bd48577u,0x3ba535d5u,0x3c91e889u,0x3cc12062u,0x39b03175u,0xbd05cd17u,0x3b96d3d1u,0xbc973112u,0x3b4f0d50u,0x3a4a4652u,0x3befc889u,0xbba3a645u,
        0xbbaba990u,0xbcd3452bu,0x3cf9c4deu,0x3d20c581u,0xbc686966u,0x3be570d3u,0xbd1172e1u,0xbbadc3deu,0x3b5fcf24u,0xbca7089du,0xbbe2b8efu,0xba75887eu,
        0xbaa8e956u,0xbd04d5b7u,0xbbe916deu,0xbad9a1e2u,0xbcb66169u,0xbc83702du,0xbcc86152u,0x3889745cu,0xbc39f4b4u,0xbc05095du,0xbc007a22u,0xba1540feu,
        0x3c7449acu,0x3c822ca7u,0xbadcd2b6u,0xbc1a164au,0xba565004u,0xbbfda82fu,0x3c317878u,0x3c5bc32cu,0x3c107bbdu,0xbb25500au,0xbc9e2f19u,0x3bf74856u,
        0x3a9fff3cu,0xbc0d1648u,0x3cbbeddfu,0x3c8d1e28u,0x3cf791bcu,0xbc0726e7u,0xbb18ae25u,0x3cbb4120u,0xbcec5c0bu,0x3d1f4e42u,0xba676627u,0xb9b360c6u,
        0x3d073a15u,0x3a180264u,0xb96ec28du,0x3bba977bu,0x3c3d8446u,0x3c60f100u,0xbc4f9b46u,0x3c6fbaf2u,0xbca9f38eu,0xbc1a515au,0xbbf29a8bu,0xbc59293du,
        0x3c8f3bbdu,0xbbae36aeu,0xbbf8a750u,0xbc60ba39u,0x3c91dad0u,0xbc576d5du,0x3be2cd57u,0x396fa680u,0x3c512e84u,0xbc421885u,0xbc0becfeu,0xbc50cf8fu,
        0x3b64663eu,0x3cc0030eu,0x3a648d24u,0xbcf53554u,0xbc89147cu,0x3b9e0aafu,0x3a1495a9u,0x3d05c847u,0xbcf340ccu,0xbc571bf9u,0xbaa2c254u,0x3c1d4b55u,
        0xbcf6d314u,0x3c090c73u,0x3c4d26fdu,0x3ac99ebbu,0xbb92f544u,0x3c4b7347u,0x3ca61261u,0xbc2d3de2u,0xbb2ef121u,0xbc12201au,0xbc2dd271u,0x3d2559bbu,
        0x3cd109a0u,0x3c7def82u,0xbcb22a25u,0xbab8b825u,0x3c5cdd33u,0x3c833e5du,0x3c0b8a14u,0xbb8d8c2cu,0x3b02f323u,0x3cc31ea6u,0x3c03edadu,0xbc2f51f5u,
        0x3d3ed0e3u,0xbcc989ffu,0x3b819af1u,0xbbb0bb77u,0xbc8cb4e0u,0xbc95d749u,0xbcd630e2u,0xbc3f8d7au,0x3ce32118u,0xbcb6fb63u,0xbcef0ff9u,0x3ca80adcu,
        0x3a2f8e8du,0x3c7ed694u,0xbc25b92cu,0x3c64f9bfu,0x3d3dcbefu,0x3c6d7890u,0x385a77adu,0xbc064036u,0xb96df6bcu,0x3c3d1330u,0x3c1d2fb9u,0xbce607d3u,
        0x3ca4d8f9u,0xbcbfa29au,0x3ccb32dau,0x3b903775u,0xbc9be70cu,0x3bc73689u,0x3c4f7fe5u,0x3ba6d407u,0x3c48c443u,0x3c956234u,0xbbfbba78u,0xba02e22du,
        0x3c3d0991u,0xbc25801bu,0x3bb7bf04u,0xbc482c74u,0xbc32e738u,0x3b401bbbu,0x3c9d4192u,0xbd0118b8u,0xbc5d0b8au,0x3c9fbff9u,0xbcad318eu,0xb9d438cdu,
        0x3c8c453eu,0xbced3108u,0xbcb40caeu,0xbc18be52u,0x3be103bau,0x3c18b39eu,0x3cf30103u,0xbd135b85u,0x3cd13c72u,0xba9b4d00u,0xbd1c1358u,0x3bba6aa5u,
        0x3a6983bbu,0x3c7ed60fu,0xbd0a3e76u,0x3b896079u,0x3c9d5c98u,0x3ccdc11bu,0x3b0b6cbdu,0x3bd95668u,0x3c393a94u,0x3d43eda8u,0x3cb1cebbu,0x3c9c64d5u,
        0xbb2e26deu,0x3c6e3634u,0xbae4a03bu,0x3c1c5743u,0xbce97356u,0xbcf2b786u,0x3ca393b8u,0xbb2111c9u,0xbb9ecdd2u,0x3af77983u,0x3c882d0bu,0x3d1c2d5fu,
        0x3a9c382du,0x3d45ddccu,0xba526c1cu,0xbb98d0cdu,0xbbcae7a6u,0x3c500e4du,0xbb1ec493u,0x3c4dd5dfu,0xbcfd3983u,0xbcc135f4u,0x3c89d2c9u,0xbca39489u,
        0x3b5cc2b6u,0x3cd6a7d5u,0xbbfb573bu,0xbab15458u,0xbc45260fu,0x3c2a89a9u,0x3ca90d2cu,0xbc588136u,0xbb31a5c5u,0xbc0eba8bu,0x3c6da666u,0xbc8eee1au,
        0x3a1b5c13u,0xbc0276d0u,0xbc6c74a4u,0xbcb0dc14u,0x3cd5e5f0u,0xbc3f00d2u,0x3babf991u,0x3b3675cfu,0xbcfa9fc0u,0xb8a59479u,0x3cb0f3e1u,0xbd1e28f5u,
        0x3ad95c18u,0xbca1f338u,0x392758ccu,0x3c0d3197u,0x3d1df9ebu,0xbc506164u,0x3c0b636du,0xbcc41b2fu,0x3c607494u,0xbc5630a1u,0x3c9bcea1u,0xbb4c92e1u,
        0xbd2db05eu,0xba394ac4u,0xbc15c2e6u,0xbc266386u,0x3c351d79u,0x3bd6edfau,0x39c1aafbu,0xbc82ab31u,0x3a886066u,0xbc9dcbadu,0xbc182aacu,0x3c17f156u,
        0x3c3b3ff1u,0xbbaffc18u,0xbc601f33u,0xbab1d4f5u,0xbc876409u,0x3cbd53e3u,0xbbf48d7du,0x3c57a7a7u,0x3c1cab11u,0x3c909ce5u,0x3a03d7f9u,0x3b5d26ebu,
        0x3d0e4192u,0xbc152172u,0xbcce9e29u,0xbc1939eeu,0x3c3396a6u,0xba55d98cu,0x3bcb529du,0xbb9105ffu,0x3be30839u,0x3bef8b0eu,0x3ce12876u,0xbc9ac761u,
        0x3c51f01bu,0xbcab127au,0x3c782477u,0x3cb5c506u,0x3bdc1ee2u,0xbc9d41b5u,0x3a408128u,0x3c44645bu,0x3cb1e3bcu,0x3cdbffc6u,0x3cc802b5u,0xbc21ddd2u,
        0xbc27c578u,0x3c939f06u,0xba78fdfdu,0x3acd47acu,0x3c2d34e8u,0x3bb942f6u,0x3bad235au,0x3c206313u,0xbc31d127u,0xbd0df956u,0xbaef1290u,0x3d0b86b9u,
        0x3ca65173u,0x3cd8338bu,0xbd163ae8u,0x3bac9b3eu,0x3b60951cu,0x3b3efe9du,0x3d2263c3u,0xbbe9a4e0u,0xbce025d1u,0xbc628489u,0xbd0c2b0fu,0x3c23664fu,
        0x3c9be81au,0xbbd7668eu,0x395c7a47u,0xbc517ed0u,0xbbd8cee6u,0x3ac71146u,0x3c8fd1d9u,0xbc89db71u,0x3ab5c72cu,0x3a709dd0u,0xbcff5496u,0x3b82a0a6u,
        0x3cb4f920u,0xbc5abfa2u,0x3bae7b72u,0xbb89e956u,0xbccff5cdu,0xbd025c10u,0xbc09ab7eu,0x3c9cf065u,0xbd30a716u,0xbb099315u,0xbc8f98bdu,0x3b68964bu,
        0xbcf652eau,0x3d1b5d28u,0x3cbbf46eu,0xbc756331u,0x3c0c7397u,0xbc65845eu,0xbc67319au,0x3bf5acfau,0x3c737485u,0x3b897102u,0x3ba1050au,0x3d2880d9u,
        0xbcdfb153u,0xbb4f4913u,0xbb7a39cbu,0x3bc2a902u,0xbbb9e425u,0x3b9e19b8u,0x3b9fa179u,0x3cc09960u,0xbcad6714u,0x3ca9cd29u,0x3cd7ca86u,0xbbc763acu,
        0x3cbec6cau,0xbd3e3ee5u,0xbc33cb11u,0x3b9fc781u,0xbce6a678u,0x3cb7716bu,0xbc4852f6u,0x3c12433au,0xbc7f60ccu,0x3ca7934au,0xbc2206d9u,0xbc0f8f06u,
        0xbb7cd34eu,0x3c148312u,0xbc123abfu,0x3c463ac9u,0xbc08d11bu,0x3c7d5fa0u,0xbcb385e5u,0xbca16a12u,0x3c6a90f3u,0x3a91849eu,0xbb1bc473u,0xbba1807bu,
        0x3c760a2bu,0x3d46b84au,0xbc94e617u,0x3c969cc2u,0x3b56123fu,0x3d115daau,0xbc7536d8u,0x3c0c5726u,0x3d0b16fcu,0xbc73b780u,0xbb44aedau,0xbba82d07u,
        0xbd06ff10u,0xbbb72debu,0x3cd9ac4du,0xbb2edd8cu,0x3c909848u,0x3cb51f77u,0x3c0752f0u,0x3c3953b6u,0x3bc5af28u,0xbd54353eu,0xbbdedabdu,0xbc126d8du,
        0xbcbb4cfcu,0xbcb1cc0cu,0x3b82bcb3u,0x3d0043c4u,0xbc3f1f5eu,0xbb919477u,0xbc4c4c3du,0xbb93d2a8u,0x3bde77a9u,0x3cb07228u,0xbd105554u,0xbbefaf99u,
        0x3c80f94fu,0xbc9d5306u,0xbb7375b3u,0x3c91e38au,0xbb67aea3u,0xbc6ebdf3u,0x3d2e098au,0xbc38a07fu,0xbd089c64u,0xbb5c6efeu,0xbc1ce8b1u,0x3cbff8c7u,
        0xbc44326du,0xbb485582u,0x3bd6d8d8u,0x3b44fff7u,0xbc41a953u,0x3cf74e48u,0xbc9bcbc4u,0xbd2f54ddu,0x3aa69a5au,0x3b711eefu,0x3c692c21u,0xbc94983fu,
        0xbc682b36u,0xbc306ae5u,0xbcdce364u,0x3cb9d3feu,0xbc29d5b3u,0x3cea495au,0x3d059758u,0xbb2bd0a8u,0xbcb71f9bu,0xbd011878u,0xbcb8e808u,0x3cd7b2eeu,
        0x3b9ff050u,0xbba074b2u,0x3c69b124u,0xbca8e46cu,0x3c3acb08u,0x3ab152a8u,0x3cc2c64eu,0x3bb4b018u,0x3c53d2beu,0x39a7d084u,0xbc7821e3u,0x3d04e851u,
        0xbca9233du,0xbc690e29u,0xbbde341fu,0xbd528f52u,0xbc013bd2u,0xbc3d3822u,0x3d0ed86fu,0xba528403u,0xbcded94fu,0xbc6cf22fu,0x3c015b5bu,0xbb80f8fcu,
        0x3c826edau,0xbb990841u,0xbc75dcc7u,0xbc8b2ad3u,0xbc9cc110u,0xbc6a2681u,0x3b4301bau,0xbc980672u,0x3d163639u,0x3be21934u,0x3ce07c66u,0x3c10d2abu,
        0x3c349ed3u,0xbbe0d979u,0x3c8a5c3eu,0xbbe2992eu,0xbc744b17u,0x3bd6d44bu,0x3b89ca66u,0x3d25e98fu,0x3bd70a86u,0x3c096315u,0xbb58796cu,0x3c279aa7u,
        0xbcb5d86au,0x3c9d917au,0xbc59333bu,0xbc6b6d4fu,0x3c48cf5au,0x3cab8945u,0x3c410d39u,0xbc268af3u,0x3b755cf9u,0xbcc4dabcu,0x3c84d3f2u,0x3c571207u,
        0xbd05720du,0xbcad9f98u,0x3d109db2u,0x3c199d69u,0x3cc68530u,0x3bb50f05u,0xbc11e96eu,0x3ac2997au,0x3c1a7b1eu,0xbb0521e2u,0xbb71d339u,0x3bab2443u,
        0xbbaa7748u,0x3bcf8c56u,0xbcc6b448u,0x3bbb7b46u,0x3c4f68b9u,0xbc071b69u,0x3caac700u,0xbc9b6906u,0x3bce81ecu,0x3cc0f391u,0xbcb886bdu,0xbc67c6eau,
        0xbd07c17du,0xba9b1d7du,0x3c8e2dbcu,0x3b7f226cu,0xbce6baa5u,0x3c3c7c68u,0xbbf8dae4u,0xbc951dcbu,0xbce40071u,0xbcde0293u,0xbbdcef14u,0x3b6ad795u,
        0xbc8ef3c5u,0x3c5c3305u,0x3c70c84eu,0xbab38595u,0xbceb212eu,0x3cf051e2u,0x3be14c9fu,0x3c93769bu,0x3c1c8b88u,0xbc45a0d5u,0xbb82c106u,0xbaee4905u,
        0x3be5a1c2u,0x3c36be11u,0xbbfbbbefu,0xbbc9c9b9u,0xbc9e8f5eu,0xbc4f7c3eu,0x39af7f5cu,0x3c6229e8u,0x3c310140u,0x3be55b34u,0x3bad2869u,0x3cc35c9fu,
        0xbcdb8648u,0xbcd8acbbu,0x3b105c1du,0xbd07ca21u,0xbb178462u,0x3c2506edu,0xbca33d2cu,0xbb8406ccu,0x3c0cd317u,0x3c339697u,0xbc3e3841u,0x38c6a8e2u,
        0xbafcca0du,0xbc8ffe55u,0xba7275aeu,0xbb55691au,0xbceeee24u,0xbb642327u,0xba3d7283u,0xbd0ef0eeu,0x3ccbee42u,0x3bff2991u,0x3c1d9f50u,0xbbba7e68u,
        0xbd0047deu,0x3b683680u,0xbc63bd6au,0x3c20412eu,0x3c34b6a0u,0x3ce0d429u,0x3c030108u,0xbbd90909u,0xbcb070e9u,0x3c1c403au,0x3906db56u,0x3b6fca33u,
        0x39a478a0u,0x3bfa1eaau,0x3bc44bc6u,0xbae0c352u,0x3b538f8fu,0xbc3d649du,0xbc786d23u,0x3c1bb6b7u,0xbc997718u,0x3d2c2416u,0x3c93ee95u,0xbc5e3566u,
        0x3bd57f59u,0x3c8ad2e8u,0x397c22c5u,0xb904a250u,0xbc08cd1du,0xbb65cb91u,0x3cb1fca5u,0xbc975d25u,0x3cbaa7e6u,0xbc30ec72u,0x3bc78aa7u,0xbbf3bb68u,
        0x3cc72a31u,0x3d22d92fu,0xbb939cb3u,0x3c3e6720u,0xbd0486f9u,0x3c181347u,0x3b933571u,0x3c80410fu,0x3cdb041bu,0xbbab37f4u,0xba8ea6edu,0x3bef8afeu,
        0x3cb16b5au,0x3c50c6c7u,0x3cafc988u,0x3c99a4c8u,0x3c62980eu,0xbc84998fu,0xbc81e23au,0x3c8313aeu,0x3b431a9cu,0x3c84936fu,0x3c89cf67u,0x3cfcbeb5u,
        0x3cd58cebu,0xbd028acau,0x3ce41affu,0x3c11e8e2u,0xbb649676u,0xbc6a31c1u,0xbc690f46u,0xbca5d7aau,0xbc292c0au,0xbd01255au,0x3b90813fu,0x3a8dcf64u,
        0x3ad5403au,0xbc6a7a75u,0xbd1b4a7fu,0x3c43b220u,0xbcc98051u,0xbd0f6914u,0xbce05808u,0x3ced5f63u,0xbd06f3aau,0x3cc7f819u,0xbd148d02u,0x3ba68b22u,
        0xbc8edd13u,0x3c086071u,0xbca57da0u,0xbceb12e2u,0x3c92db46u,0x399907dbu,0xbc8cf732u,0x3c2032bfu,0xbc872c57u,0x3cd96f2bu,0xbc9a01a6u,0x3ccd588du,
        0xbacc4473u,0x3cf402e8u,0xbd051d92u,0xbc48a6b0u,0xbb938ee7u,0x3c229e31u,0xbc953360u,0x3be4f2a3u,0xbcb145adu,0x3c3c4eb2u,0xbcffae4fu,0xbc0195d8u,
        0x3c9e4a76u,0xbcd3b001u,0x3d106bd3u,0x3cccfcb3u,0xbc176836u,0xbb8b15b4u,0xbcd2a705u,0xbca98df1u,0xbb005ed5u,0xbc51a0a7u,0x3c3ece0bu,0x3cd2c0d7u,
        0x3b7f600eu,0x3c1300e5u,0xbcbee5f0u,0x3cdfadc1u,0x3c049e0fu,0xbb23738eu,0x3c887e16u,0x3ba01299u,0x3cb86cddu,0xbc6b963du,0x3b4d4c44u,0x3c476cb9u,
        0x3c9fa03du,0xbca405d3u,0x3cced806u,0x3c189eb4u,0xbc40a96cu,0xbc0ac76fu,0x3a894e57u,0x3c55f340u,0x3cd7cc9fu,0x3d191b02u,0x3c2e8e74u,0xbc30e94du,
        0xbc34d315u,0x3c198548u,0xbce29a9bu,0x3b80ed00u,0xbca817c3u,0xbb8d3999u,0x3bc4beabu,0xbc97123eu,0xbcb13e08u,0x3cb5f5b8u,0x3c13204fu,0x3cf904fau,
        0x3cd18017u,0x3d29d40fu,0x3cdda3bau,0xbba38040u,0x3cca7de3u,0x3af8278cu,0xbba3caa8u,0xbcc357fau,0xbca0d51du,0x3d1c96fcu,0xbd0799e6u,0xbc9fbdc1u,
        0x3d20b29fu,0xbcd36292u,0xba82656fu,0x3bd4535fu,0x3c98ecc9u,0xbd0182cfu,0xbb2cc759u,0x3b3482d5u,0x39be941cu,0x3c6e82bdu,0xbc915346u,0x3cd39ab2u,
        0x3c3dd5f9u,0xbc99a91du,0xbcf57911u,0x3d023daeu,0x3bccc169u,0x3b3f90c3u,0xba5314c1u,0x3c76a137u,0x3b875deau,0xbc402b92u,0xbbec6631u,0xbc53760fu,
        0xbc57ad15u,0x3b5102c8u,0x3bbfe97du,0xbce4d12au,0xba048834u,0x3cd2f25du,0x3c99c17bu,0x3c21ae63u,0xbb75be85u,0x3caee29fu,0x3d305a80u,0x3c03f01eu,
        0x3ccec65cu,0x3c24d16au,0x3c515765u,0xbaf82c7cu,0x3cb44e6du,0x3bc6ee14u,0xbc806c98u,0x3bd2622fu,0x3c4da24eu,0x3c830d04u,0x3b234a17u,0xbba9520cu,
        0xbc9bea13u,0xbb9a809cu,0xbd11d4bcu,0x3cd6c969u,0x3cff66a6u,0x3d16cb12u,0xbc047743u,0xbb82dab6u,0x3ba5496cu,0x3c40e6ddu,0x3c74c9eau,0x3c21a844u,
        0x3d105777u,0xbc8a2118u,0xba4e4071u,0xba7c6db7u,0xbcd6892bu,0xbcd57031u,0xbae657adu,0x3cda8ea1u,0xbb8c87adu,0x3b572a86u,0xbcd0b6a9u,0xbcb10559u,
        0x3d09d004u,0xbb04c76eu,0x3d0c6399u,0x3ba6f073u,0xbb471b7fu,0xbcc60e8du,0xbb708847u,0x3cefff39u,0x3c52dfc0u,0xbc9a4d6du,0x3b39e27bu,0x3ab0610fu,
        0xbca04031u,0x3b0a209bu,0x3c7ab749u,0x3ccb4f00u,0xbaaab095u,0x3d3ea08au,0xbcca8ab9u,0xbd02f04cu,0x3a67a68eu,0xbca4fbc4u,0xbcd57969u,0xbcc9d127u,
        0xbc0405a0u,0x3b36ab51u,0xbd14a2bfu,0x3c8a5f99u,0x3cb085f6u,0x3cdfe18fu,0x3c94f7bbu,0x3bc2482du,0xbcc82ebcu,0x3d31ea24u,0xbbe7aa95u,0x3b806a1cu,
        0x3c6668d1u,0x3c6cb31fu,0x3cc4315fu,0xbc9a0848u,0x3c694defu,0x3cbf2382u,0xbc31a825u,0x3c4d46a3u,0x3cbb3ea5u,0x3c96b299u,0xbc41ff9bu,0xbb6e3d86u,
        0x3c28081au,0xbc857ac3u,0xbcc5d1dau,0xbcb1738eu,0x3c7f9892u,0x3c07f950u,0xbd0dcd69u,0x3c5f783cu,0xbc78b5c7u,0xbd26db28u,0x3c87dd5du,0xb9f85563u,
        0xbae2a8b4u,0x3c8c0e81u,0xbcf0a882u,0xbd47c21au,0xbc9afc30u,0x3b9a5baau,0xbab7dc38u,0xbc200d7eu,0xbca6ea62u,0x3c834496u,0x3cf7ae50u,0xbb19dcd8u,
        0xbc6e3a80u,0x3bdfcafdu,0xbd3e3d46u,0x399feaacu,0xbc54ab83u,0xbc95bd69u,0x3ce45ba9u,0x3b47717bu,0x3c7f1c99u,0xbaa73c7au,0xbbaed527u,0xbc63a850u,
        0xbc57a63au,0xb7a00f87u,0xbba882ddu,0x3c80d1b3u,0x3c8aef63u,0x3b0ed2e7u,0xbc131681u,0xbb8cc2e1u,0x3bfe3722u,0xbccd3775u,0x3ccac6c0u,0x3ca0443au,
        0xbc87ecadu,0x3cb64ed3u,0xbc90eceau,0xbc90af7au,0x3c9401b6u,0x3c878133u,0xbbd63c87u,0x3d054054u,0xbbad1b72u,0x3c7b66bcu,0x3cd1d67du,0xbb7b4dc7u,
        0x3ba376a1u,0x3ac8bc07u,0xb83fb582u,0x3bc96633u,0xbcbc78f7u,0xb993105eu,0x3c860403u,0xbbeb81f7u,0xbc0993fau,0xbca8ee07u,0xbbb7661bu,0xbc8cd2cau,
        0x3b3535c0u,0xbb5ee60bu,0xbc0579f4u,0xbbadcb2bu,0x3c4f5d89u,0xbbd66a77u,0x3ccee9a2u,0xbc151cf7u,0x3c18dc67u,0x3d02262cu,0x3b049cdau,0x3cf1182au,
        0x3ae528dfu,0x3c9a09f9u,0x3cf50a36u,0x3c97e9ebu,0x3b6b9616u,0x3c4ef563u,0x3ccacdfdu,0xbcdb0b80u,0xbbff9f56u,0xbd0e08e9u,0xbb9636b9u,0xbd181267u,
        0xbcf13c70u,0xbc44d8b1u,0x3b1d1c43u,0x3cc57de1u,0x3d043171u,0xbc3fef41u,0x3c6a6718u,0xbb272fe1u,0xbc93ef3au,0x3c160559u,0xbd42a2afu,0xbcdeedcbu,
        0xbd067810u,0x3c33d71bu,0x3d07930cu,0xbce2b14eu,0xbbb2a548u,0xbc67afa8u,0xbd05cefau,0xbc2c10ddu,0x3cc4e9a0u,0xbc7c1ef2u,0xbc952f8fu,0xbbd11077u,
        0x3ccd7a51u,0xbcfd69dau,0xbcf5488au,0xbc5d4f74u,0x3cc75bd2u,0xbc08ed4fu,0xbc5ddb06u,0xbba1d643u,0xbcb56bcfu,0xbc90ef0du,0x3c21b64bu,0xbc9b94e1u,
        0xbca09d05u,0x3c46e093u,0xba15dfb9u,0x3ba1ed72u,0xbbc5af88u,0x3cdcce71u,0xbc070e87u,0xbbaf1ee1u,0xbbd1a9b7u,0xbc722f1cu,0x3c72cda3u,0x3b724b57u,
        0xbca41519u,0xbb988949u,0xbc72fcafu,0xbd015936u,0x3ba3d6aeu,0x3be24723u,0x3ba4fe1eu,0xbcebba8eu,0x3c2c0be1u,0x3d276e84u,0xbcd66b2au,0xbcac690cu,
        0x3c208fe1u,0xbc0489b8u,0x3c84cc4fu,0xbc558245u,0xbce91576u,0x3cc114dfu,0xbd0ff4f3u,0xbb9330c6u,0xb9911993u,0x3c8f8e45u,0xbc8c6e7du,0x3c1cfe7cu,
        0x3b60def4u,0xbbf84099u,0xbbbc30dfu,0x3cc814e6u,0x3ba6b74bu,0x3bd48b7bu,0xbd1cb8c9u,0x3c89a4ccu,0xbc05566au,0x3cfe213cu,0xbc578b59u,0xbc7c811eu,
        0xbc5e4e34u,0xba82f6e4u,0xbcf70e72u,0xbb2905dau,0xbd1d25b5u,0xbcc198bbu,0x3c0558d7u,0x3c31f74fu,0xbca60599u,0xbd5d1e14u,0xbbcb82e8u,0x3c0aafcfu,
        0x3ce1c68fu,0xbd1baa7au,0xbcf75cd1u,0xbccdf334u,0x3ca911cau,0xbbb260adu,0xbc2646dau,0x3ba82179u,0xbc7cc822u,0x3c5300a0u,0x3d125836u,0x3d206bcfu,
        0x399f7ffau,0xbcb7911eu,0xbca6362bu,0xba30bf5eu,0xbd6a5c28u,0xbb9a4a65u,0xbce2deafu,0x3cf92e55u,0xbb2091f0u,0xbc8bee36u,0xbbd3433du,0x3c30011cu,
        0x3c5adc2bu,0xbbebb047u,0x3b4eef0fu,0xbc902478u,0x3b8a0abfu,0xbc3666f5u,0xbba7a693u,0xbccb6b1du,0x3bd294c6u,0x3cabf281u,0x3c54bd85u,0x3cf7f849u,
        0x3c7e33d6u,0x3c396a6cu,0xbc83e408u,0x3c49c92au,0x3c72c53cu,0x3cd9ada6u,0xbd1b32ccu,0x3bf538aau,0x3c1ee981u,0x3ca56a67u,0xbc4a95d4u,0xbbce9224u,
        0x3cd6fcc2u,0x3c9680e9u,0xbca8e802u,0x3b860891u,0xbc715d49u,0x3c9db04eu,0x3c3edfbfu,0x3bc4cccdu,0xbc0a0350u,0x3c152ae3u,0xbc801407u,0x3b011083u,
        0xbc586ab3u,0x3cad6c35u,0x3c1fd916u,0xbc2dc358u,0xbc7bbd6fu,0x3ca2051cu,0xbbec720fu,0x3c2f90c9u,0x3b73871fu,0xbb8ce2aau,0x3c439d54u,0xbc6ed13cu,
        0x3be675deu,0xbc896f1eu,0x3cc0780eu,0xbb527833u,0x3c87636fu,0xb7abd9f3u,0xbbf1f11eu,0x3c5e4b2bu,0xbbc65612u,0xbd000c81u,0xbd412553u,0xbcb77fb9u,
        0xbd12d629u,0xbcd0ca4au,0x3ca5e6d2u,0x3c6790bcu,0xbce622dbu,0xbbdd4443u,0xbc0409f2u,0xbc2df36bu,0xbb9bfd9du,0x3c877d64u,0x3cb7dfc8u,0x3b2fe12au,
        0x3c7dd1b5u,0xbb4861c2u,0x3cca21cau,0xbc7724fbu,0x3cb5bf4au,0x3bfc3249u,0x3c6bb02fu,0xbb8c36ddu,0xbcef8908u,0x3c6e3326u,0x3b2fcb36u,0x3c691abcu,
        0x3b0056cbu,0xbc950664u,0x3b836d34u,0xbb07c3b6u,0xbc048aefu,0x3cc70cffu,0xbd03b59fu,0xba757c82u,0x3d0e45d9u,0x3bf225c8u,0x3b2b1e4au,0xbc04e7fau,
        0x3cb19687u,0x3cc0f7f8u,0x3be432c6u,0x3b024b1cu,0x3ccb2d33u,0xbb335223u,0xbbb22480u,0xbcad770bu,0xbb95941cu,0x3a1f6a7bu,0x3c3c88cau,0x3a46f412u,
        0xbc27cc15u,0x3c364e10u,0x3c578c4bu,0xbc8e0b35u,0x3b961e40u,0xbc9872e7u,0xbbfbcdb9u,0xbc8704b6u,0x3c9019aeu,0xbc9bc3b8u,0xbc70f153u,0xbc588df8u,
        0xbad1bbb3u,0x3770f779u,0xbb8185fau,0xbbc98a0cu,0x3ca3b539u,0xbd11e2d9u,0x3c7136bbu,0xbd063099u,0x3aea67aau,0xbcb0930cu,0xb9690703u,0xbd05542fu,
        0xbc6e7833u,0xba6b602fu,0xbc89c79au,0x3c109403u,0xbc9e0cb2u,0xbc9a3c1fu,0x3c0357e3u,0x3c102771u,0xbc589b33u,0x3c973ed1u,0x3c181cc9u,0xbd127ba9u,
        0x3a6b3667u,0x3bb8e34du,0xbcbc9a99u,0x3bdd403au,0xbc62f20fu,0x3bb31e44u,0x3c3ca351u,0xbc919d4au,0xbb96d1adu,0xba891c07u,0xbc78c998u,0xbc412bd2u,
        0x3c1461e1u,0x3d161676u,0x3bf28e24u,0x3c1f0428u,0x3b3862dbu,0x3b53447eu,0x3c996404u,0x3b969ebdu,0xbcba8f66u,0x3caf2bd5u,0x3b1550bbu,0x3c5858a8u,
        0xbb340a9fu,0xbc695676u,0xbd259383u,0x3c8f23eeu,0x3ca00c91u,0x3c92eb71u,0xba28c336u,0x3c121c6au,0xbc9e10e8u,0xbcfe5991u,0xbb0ed071u,0xbb450271u,
        0x3bdf1d42u,0x3c3f85d8u,0xbc172cdfu,0x3ae71e61u,0xbc7bde0du,0xbc5635a0u,0x3be1c22du,0x3d090ee8u,0xbcf88a4fu,0xbc525c46u,0x3affee07u,0xbb621140u,
        0x3c165335u,0x3b941050u,0xbce0442au,0x3cdc827bu,0x3c8131a9u,0x3c96cf52u,0xbc4f3de6u,0x3cefa4f8u,0xbce3cb12u,0xbd1bc180u,0xbccb04fdu,0xb918fab4u,
        0x3c855b53u,0x3d3fe4f9u,0x3cbf3208u,0x3c1c67a5u,0x3c4e9de8u,0x3c36287du,0x3c74b57du,0xbc165da7u,0xbcb7acadu,0x3d39486cu,0x3c90fe01u,0x3cb02539u,
        0x3b0b1faeu,0xbcb655ddu,0x3c90d2c5u,0xbc49980au,0xbcc00dcdu,0x3c44d7f3u,0xbb78dd2au,0x3d084de3u,0x3c26aeaeu,0x3ca63686u,0xbc43a278u,0x3c73bcdfu,
        0xbc4ae6c6u,0x3a0abacfu,0x3c16b903u,0xbcc1c2d4u,0xbd118689u,0xbbfc07e3u,0x3c259e72u,0x3cb207c2u,0xbd57ae8cu,0xbc8c8f1au,0xbc3c2935u,0xbd261852u,
        0x3aa088c1u,0x3c13f8dcu,0x3bb5722fu,0x3ca7a6a9u,0x3d019906u,0xbc10b657u,0xbcfb39aau,0x3cc692d1u,0x3bd589c9u,0xbc8650b1u,0xbc77f1e5u,0xbceee52eu,
        0x3c463ca6u,0xbc2d4ebbu,0x3c82c624u,0xbc70bddcu,0x3c8fe949u,0xb90f2e79u,0x3beb9d3fu,0x3cb566bcu,0xbc64747bu,0x3d35d37bu,0xbaadaa09u,0xbcc44d7du,
        0x3c0cd355u,0xbc34a30fu,0xbbf82433u,0xbc6bad6du,0xbd056df6u,0x3b955f24u,0x3c093b54u,0x3c10d6cfu,0x3cf958feu,0xbbfad34au,0x3be4f4feu,0xbcfd292fu,
        0xbc76bf19u,0x3c4d1df9u,0x3c46eb34u,0x3b1ffa4eu,0x3d0609fcu,0xbc844681u,0x3c66caabu,0xbb9824cfu,0x3c79c114u,0x3c99d5e9u,0xbbb1d995u,0x3b3dcc24u,
        0x3c22227eu,0xbc154fe0u,0xbc32db77u,0x3c681287u,0xbb5ae9d4u,0xbcb91802u,0x3b9b4ba0u,0xbc81173fu,0xbcf61f0fu,0x3bc3d414u,0x3bd9a26cu,0xbadd4705u,
        0x3c9df454u,0xbcd37bb3u,0xbc8250b5u,0xbc8be6a2u,0x3cb57954u,0xbc7e93c0u,0xbc76b2b8u,0x3c4b0affu,0x3bbc8481u,0xbc02b104u,0xb992a25du,0xbc89f317u,
        0xbc8af67cu,0xbca37fb3u,0x3c9743f9u,0x3c91e27eu,0x3b1e4fceu,0xbbb7b012u,0xbcc539f8u,0xbcde2805u,0x3b27f6b5u,0xbba81916u,0x3d073ec7u,0x3a04a640u,
        0xbc36597du,0x3c8658eau,0xbcf61bdeu,0x3c9ad7d3u,0x3c8038ffu,0xbb4ca416u,0xbd190246u,0x3d40b7c9u,0xbcc6cdd7u,0x3c856bc2u,0xbbe4252bu,0xbd84fe4du,
        0xbc1e13a0u,0xbd1c067fu,0x3ce2f82fu,0xbbdf0265u,0xbd155190u,0x3b54a33fu,0xbc35f8cfu,0xbcba50e4u,0xb97c33b1u,0x3c597686u,0x3bebade6u,0xbc9f42dbu,
        0x3c929442u,0x3a00b7acu,0xbcaa48c1u,0xbcf85442u,0x3cbdab53u,0xbc173b80u,0xbbcf2662u,0xbc1a610cu,0xbbaa50d5u,0xbce7892au,0xbc7a6fd8u,0xbbdd8f48u,
        0xbc523fb5u,0xbbda4a2cu,0x3bf09841u,0x3c504de9u,0xbcd37014u,0xbcac15fdu,0xbc770aeeu,0xbc82e97bu,0x3d41d02eu,0xbc6ee5e8u,0xbc2a9a89u,0x3c704ba6u,
        0x3ce96498u,0xbca80beeu,0xbb27bba1u,0x3ca774bbu,0xbcc37254u,0xbc33a41eu,0xbcc2473eu,0xbb9273f7u,0xbc49f64au,0xbd0c54d9u,0xbc8d7b45u,0xbd2612f8u,
        0xbb952494u,0x3bf5aebfu,0x3bf3e52du,0xbcf30c53u,0x3cdf1310u,0xbca82916u,0x3d30b902u,0x3bda1096u,0xbb0e381eu,0xbb2deecdu,0x3c6bcebeu,0xbd434e86u,
        0x3c031624u,0x3bd16ce7u,0x3a9673deu,0x3d0d83b1u,0x3cdff4b5u,0x3c1250e0u,0xbbec945fu,0xbba0b4d2u,0x3cbd8194u,0x3c5b6f39u,0xbbae09bcu,0x3c1ff9f0u,
        0x3c68fbceu,0xbcc0227bu,0xbc347cd0u,0xbcb78492u,0xbc108466u,0xbd0ee694u,0xbb1ed549u,0xbcacbec7u,0x3a09b196u,0x3a2819ccu,0xbc1efd1cu,0x3cf3719cu,
        0x3bcc2cdau,0x3c86e5ceu,0xbcca1110u,0xbc8dfbdcu,0x3cb4db9du,0xbc457226u,0xbcb6a6a1u,0x3bbbd676u,0xba451c59u,0x3cbe3f6fu,0x3d2e7974u,0x3c336e99u,
        0xbc924032u,0x3d0f1ec0u,0xbcc97e7au,0xbae71576u,0xbcbc7e80u,0x3cbaf511u,0x3c6f36b0u,0xbc4f410au,0xbc95050au,0x3c7dc6a6u,0xbc4b1ae0u,0x3c17a619u,
        0x3c066a63u,0x3c732510u,0xbc16f86fu,0xba02f4a1u,0xbd12af93u,0xbc43f9d4u,0xbca9c3efu,0x3bd471b4u,0xbcedb85du,0x3c86cf9bu,0xbb408c4fu,0x3c4fdb30u,
        0xbadc83bfu,0x39e928e2u,0xbcacd7d4u,0x3c7d4071u,0x3c6f8e21u,0xbbe43156u,0x3c812cecu,0xbc3290e0u,0xbbf9425fu,0x3bfbae19u,0xbc2b028fu,0xbc0afaadu,
        0x3b225215u,0x3d0fc0c0u,0x3b78d606u,0xbb02c224u,0x3c5fee50u,0xbb293ffdu,0xbc9b3165u,0x3b8dd2f5u,0xbae9571au,0xbcbeef2bu,0x3c0e3c81u,0x3c701a9eu,
        0x3ccebaa5u,0x3c2a47fdu,0x3ce96ec9u,0xbc877d52u,0x3a69e77du,0x3ccdb1d2u,0xbcb060fbu,0x3d0e9a9au,0x3c82cc6du,0x3c2da429u,0xbb0a4cbcu,0x3cc2156au,
        0xbc869db7u,0x3b9ac721u,0x3b1360dbu,0xbd265a9fu,0x3bb93841u,0xbcd87c82u,0x3c4e3815u,0x3c36f725u,0xbc847a90u,0xbc88623eu,0x3b9d6e3bu,0x3b62f9c0u,
        0x3a91c38cu,0x3c881912u,0x3c1b8b44u,0x3bdc087au,0xbbdb59e2u,0xbc9af80du,0x3c4ec2e4u,0x3c6500d4u,0xbb25a406u,0xbc95bb8cu,0xb9fc3ca1u,0xbccb8f8du,
        0xbb0f659cu,0xbc4a247cu,0xbd2546e1u,0x3bb0a703u,0xbcb06725u,0x3b6caf2fu,0xbc754d32u,0x3ae6b517u,0xbc9b5c68u,0x3ce74931u,0xbd12378du,0x3cd3841au,
        0xbc39a0c6u,0xbca75438u,0x3d0bc1e3u,0x3ab40279u,0xbabe0369u,0x3b8394cbu,0xbb16080cu,0xbc9149a2u,0x3bb96149u,0x3c539a6bu,0x3cf2a07cu,0x3d046030u,
        0xbb5c0272u,0xbc509b35u,0x3b97cf04u,0xbbff2ed7u,0x3c849b44u,0x3b85bc1fu,0x3cfb77cdu,0xbc96e333u,0x3c9ba577u,0x3d10a79au,0xbca81605u,0xbca46f50u,
        0xbc070ff3u,0xbc79faadu,0xbd03f561u,0xbc993164u,0x3c06b553u,0x3c53a02eu,0xbb989292u,0x3c909a3cu,0x3cbe9b09u,0x3c534144u,0x3c1800eau,0x3cb2421eu,
        0x3bc33e17u,0x3b7d1bc9u,0xbc0bb952u,0x3c049afau,0xbcc1632fu,0xbc282326u,0x3c2bdbfbu,0xbc954b07u,0xbc8ba3f3u,0x3c9a4f77u,0xbb8a302bu,0x3c8cb238u,
        0xbc1aafcdu,0xbcabecfbu,0x3bf1b3ebu,0x3b69a822u,0xbb831812u,0xbb9f5765u,0xbc003757u,0xbcf13fc1u,0xbc781cf6u,0xbbdaaf2eu,0x3c777057u,0x3b3d755au,
        0xbcab18afu,0xbbd9f46eu,0x3c84cc4au,0xbaef6041u,0xb99ef85bu,0x3c6d4006u,0x3b84bed5u,0xbc11fc68u,0x3af1416eu,0x3caf1ff9u,0xbba88754u,0x3c338f92u,
        0x3d1d4f5bu,0x3a4a15b5u,0xbd0af482u,0x3b69c19du,0x3c707743u,0x3b7fa5ceu,0xbcd996c3u,0x3ca38db0u,0x3bb9573au,0xbcaea9b5u,0x3b97e74fu,0x39c31cd0u,
        0xbc1e4004u,0x3c02816bu,0xbccc00a2u,0xbc8f3886u,0x3caffcb3u,0x3b9753fdu,0x3c669b05u,0xbc9bcc95u,0x3c03c36bu,0xbc76f921u,0x3bd1b79au,0x3c973bf7u,
        0xba82f190u,0x3cf3e7ffu,0xbd0b7615u,0xbb84ebd8u,0x3c613ec9u,0xbc897b6eu,0x3cb9bd42u,0xbac7072fu,0x3a83992cu,0xbce2ac30u,0xbc8d3b36u,0x3a4fc8f9u,
        0x3a919e09u,0x3d07bea9u,0xbbb4430cu,0xbbfa3daau,0x3cf47946u,0xbc437a87u,0xbd14d165u,0xbc4963e2u,0x3c009be3u,0xbca54585u,0xbb0ef2efu,0xbcb90947u,
        0xbb5af019u,0x3d15e92au,0x3c25fad5u,0xbc1a975fu,0x3b52f650u,0xbc0ccc58u,0xbc16f831u,0x3aac3ae5u,0xbca8bf7cu,0x3cad00c9u,0x3d2e9bb3u,0x3cd65a03u,
        0x3b801e21u,0x3a1a7d8du,0xbd069d9au,0x3ca7297cu,0xb9e731a0u,0xbabb5dffu,0xbbaa4117u,0xb9f78be6u,0xbbc110dau,0xbbfd6a1bu,0x3ca6aeefu,0x3c835488u,
        0x3ca49513u,0xbcaab1a3u,0xbb8345cdu,0xbb4d5829u,0xbc611a7bu,0x3b6b43c0u,0x3bfa7185u,0x3c711f3eu,0xbcc74f27u,0x3cf5a06eu,0xbc883868u,0x3d39a3d1u,
        0xbb582266u,0xbbe38313u,0xbc310265u,0x3b5dd198u,0x3c8ae5c4u,0x3bf96e1du,0xbb12f490u,0x3cb1e58eu,0x3cabd2d5u,0x3b446ef0u,0xbc592090u,0x3ac6052fu,
        0xbc27122cu,0x3acf66b4u,0xbc3ec9a5u,0x3cb0721eu,0x3b355de2u,0x3c141bccu,0xbcb98a33u,0xbbae1a20u,0x3cb16cf9u,0x3ca04206u,0xbbc9b5feu,0xbc1ae393u,
        0xbc25e3a1u,0x3ce9081cu,0x3be5c86au,0xbd101461u,0x3a2fb929u,0xbc13f581u,0x3bb3c380u,0xbcd1c25du,0x3c79e9ceu,0x3cb3b995u,0x3bcbe5a8u,0x3c2f2faeu,
        0xbb4829eeu,0xbc73170cu,0xbae7bc9fu,0xbc99ced2u,0x3bbe8a01u,0xbce296ccu,0xbd88d122u,0x3c35f19bu,0xbc522c2fu,0xbc1af89cu,0xbd1d1497u,0x3ca01ee4u,
        0x3bcac0afu,0x3c23e2adu,0xbc017542u,0x3c8f8b35u,0x3c85e342u,0xbcc8a2b9u,0x3c67440au,0xbc872525u,0x3cfcd943u,0x3cdc8b3du,0xbcad2712u,0xbcd41b0cu,
        0xbb6353acu,0xbbb4fdceu,0xbc0d2a1fu,0x3c61e1c8u,0xbcd29b57u,0x3a263b51u,0xbc12b480u,0xbc424adcu,0xbba21211u,0x3c219a1fu,0x3d131526u,0xbcac17d5u,
        0x3b8c06a0u,0xbc421077u,0xbd0671c9u,0xbbff5343u,0xbc164845u,0x3caae0c3u,0x3b0c0742u,0xbca87c07u,0xbca745a0u,0x3ac1deafu,0x3ca38eccu,0xbcaa49a0u,
        0x3d0e02dcu,0x3c178c15u,0xbc001c02u,0x3cc93054u,0x3b977dfdu,0xbccc8205u,0x3c56dfadu,0xbcf7863fu,0xbccbf8d3u,0xbcae05d6u,0xbbed7fdfu,0x3cce9badu,
        0x3ceea0a4u,0xbca5227cu,0x3942a040u,0x3b14d901u,0xbc5011e1u,0xbcdfc23eu,0x3cbe57b9u,0x3b729c08u,0x3cc3d865u,0x3b4f5aa7u,0xbc3e19f2u,0xbc0e53c9u,
        0x3887bc35u,0x3c784fddu,0x3c682be2u,0xbba4749eu,0xbcb6b15cu,0xbd1bfabau,0xbc6446d9u,0xbc8f33edu,0xbc7254eau,0xbb9e42c1u,0x3c741df3u,0x3c482780u,
        0xbcb9e711u,0xbcbffbeau,0x3d0929f3u,0x3ccb78cdu,0xbbc47c5du,0x3c5a6377u,0xbd00563cu,0x3d04eeedu,0x3c4fbcc7u,0x3d06b94bu,0x3b0714abu,0xbc630326u,
        0x3bfd3b34u,0x3d0343b1u,0xbc55777bu,0xbca0a325u,0x3c89b162u,0xbbf3b17cu,0x3adf2579u,0x3c69bf1cu,0xbbbee19fu,0x3c603c91u,0x3a2ba0e1u,0x3c12d61cu,
        0xbd052577u,0x3ceb93e4u,0xbb8a9e53u,0xbcaa3f20u,0xbbd57298u,0xbc9b2714u,0x3c477621u,0xbcbdb96bu,0xbb00dfd8u,0xbc5c3da6u,0x3c43ef04u,0x3d019874u,
        0x3be3df8du,0xbc5f5d36u,0x3c8342dfu,0x3c91b409u,0xbc7681d2u,0xbc04f3b2u,0x3b5314e1u,0xbcede9cbu,0x3b8472cfu,0xbc70ef73u,0x3d19fbfbu,0x3bb75fb7u,
        0x3c2a03bdu,0xbc2317c4u,0x3c318805u,0x3c99cf55u,0x3ce848a4u,0x3c4b01c3u,0x3c446f2fu,0xbc52808du,0x3bc4739eu,0xbb012e67u,0x3c564c92u,0xbc39d208u,
        0xbcc95496u,0xbd168266u,0xbc2bfcf7u,0x3b98755fu,0xbc51ff85u,0xbbb66b66u,0xbb948d14u,0x3d061148u,0xbbe888e3u,0x3cf69b5fu,0x3caa7992u,0xbc11e8fcu,
        0xbca6d28du,0x3beb0928u,0x3c8aac41u,0x3b5f6e66u,0xbbc1668au,0x3c641a3fu,0xbc5cfe8au,0x3cdb0fc8u,0x3c92326au,0xbd1944e9u,0xbc87c468u,0x3a31d34du,
        0x3cfb7e74u,0x3d3027f7u,0xbcac7393u,0xbaac2de5u,0x3cfeabc9u,0xbbba5790u,0x3d1fedceu,0x3c20c1e3u,0xbaa985d5u,0xb788a6d5u,0x3cfcdba5u,0xba02fd29u,
        0xbd2ca3c0u,0x3d10bde4u,0xbc5f5184u,0xbc97520bu,0xbcf7cf8cu,0x3b40db64u,0xbc99ad2bu,0x3c71cb22u,0x3c4d499bu,0xbc152309u,0x3999f452u,0x3b2e4ea2u,
        0x3c6dd99fu,0x3c126279u,0xbc5edeceu,0x3d44d41au,0x3cdfb1e2u,0x3aa7511au,0xbcdc6e08u,0x3c960c73u,0xba9f0918u,0x3cbe66dau,0xbc22066fu,0x3aced078u,
        0x3d017ac1u,0x3be35a9bu,0xbbc06a93u,0x3d156299u,0x3b83639bu,0xbc46704fu,0xbcea1ae6u,0x3cd35fefu,0xbcdbb7c7u,0xbc200e13u,0xbc93e31cu,0x3c33b575u,
        0xbcd12121u,0xbc42965du,0xbca28494u,0xba1a3406u,0x3ceb7158u,0x3d2080eeu,0xbb9047efu,0x3bd56860u,0xbc9879b9u,0xba9e3aaeu,0xbc0f9099u,0xbcc53b76u,
        0xbceab485u,0xbac97b3fu,0xbcec6325u,0xbd42d6b4u,0x3cfa78eeu,0xbc6bd4aau,0x3c6fdfb0u,0xbb747023u,0x3cd2e124u,0xbceb5a47u,0xbb2531e5u,0x3ab5e66au,
        0x3b8c5517u,0x3c65ec9du,0x3d01b2d9u,0xbac00117u,0xbc59ee19u,0xbd3514aau,0xbcb53698u,0xbc72f8dau,0x3b756c09u,0x3c98b3f5u,0x3d48f403u,0x3d281df1u,
        0xba0941bau,0xbc3e36adu,0xbcc293b3u,0x3ae9260bu,0x3bbba33au,0x3ca47790u,0x3b77e788u,0xbcb246a7u,0xbc0a26a4u,0xbbbc0406u,0xbb89710fu,0x3cab2a93u,
        0x3cbd193au,0xbc2eed27u,0x3d39b4d2u,0x3cd36c4du,0x3cb25068u,0xbd03eda7u,0x3d0ee495u,0xbc2f8e90u,0xbcac087du,0xbbb1ca93u,0x3b12fc6cu,0xbcbb8f8fu,
        0xbc1f8e3eu,0xbbf88414u,0xbbe66bd1u,0x3a1c6babu,0x3ca59473u,0xbc78ac1au,0x3a43ce22u,0x3bfff81bu,0xbcfa5186u,0x3ab37e21u,0x3cdda728u,0x3c42e9f2u,
        0xb9d7cc82u,0xbb55f411u,0x3cb537b8u,0x3ce51f5bu,0xbc7d533eu,0x3d611daau,0x3c638985u,0xbb51e734u,0x3ab8f994u,0x3c4b2883u,0xbcb2be71u,0x3cc29984u,
        0xbc8a5a84u,0x3d07584eu,0xba692a6cu,0x3c1b825au,0xbbf7830fu,0xbc5acd61u,0xbc134b66u,0xbc38b07cu,0x3f8e636cu,0x3f9fc186u,0x3f58ae78u,0x3f7d1aebu,
        0x3f86a04au,0x3f6be9d1u,0x3f0d4791u,0x3f67b427u,0x3f9096f4u,0x3f861929u,0x3f88fabdu,0x3f56e2b2u,0x3f721ab8u,0x3f7b6b21u,0x3f9756b4u,0x3f63310cu,
        0x3f412d0du,0x3f8abda3u,0x3f50c043u,0x3f95b20du,0x3f1a7060u,0x3f8b4616u,0x3f964533u,0x3f6e553fu,0x3f8d75ecu,0x3f8a020fu,0x3faa75dfu,0x3f2b8d59u,
        0x3f632309u,0x3f94f6b6u,0x3f833e37u,0x3f2214e6u,0x3fb30481u,0x3f56566cu,0x3f85d2acu,0x3f4b5652u,0x3f661860u,0x3f7bfbf8u,0x3f6087b9u,0x3f54d0fdu,
        0x3f2774ecu,0x3f80ce76u,0x3f79c65au,0x3f80ed77u,0x3f8d3e0cu,0x3f7c4a53u,0x3f51c534u,0x3f66d692u,0x3f810bc6u,0x3f49277cu,0x3f516020u,0x3f42eaa6u,
        0x3f30fc82u,0x3f59872bu,0x3f5916aeu,0x3f8253f9u,0x3fa7b794u,0x3f3615e8u,0x3f7624b2u,0x3f372379u,0x3f75925fu,0x3fa61a0au,0x3f68fe7au,0x3f95da8du,
        0x3f4be5d0u,0x3f815ba1u,0x3f69a9b5u,0x3f9c3fceu,0x3f910fdeu,0x3f98f82cu,0x3f693e68u,0x3f62feb2u,0x3f979a18u,0x3f80e181u,0x3f562c7eu,0x3f810a3cu,
        0x3f91ac1cu,0x3f3867d6u,0x3f7c7605u,0x3fb3164bu,0x3f78b3adu,0x3f9cdee1u,0x3f85db7fu,0x3f8836c0u,0x3f631562u,0x3f408198u,0x3f8e57d8u,0x3f84eac3u,
        0x3f8d30acu,0x3f5f5af5u,0x3f65cbb1u,0x3f6497b1u,0x3f8f44fau,0x3f6fd166u,0x3fa14620u,0x3f54bf7eu,0x3f59dd5au,0x3f86432cu,0x3f73073eu,0x3f56b1e9u,
        0x3f891ba8u,0x3f7f5edbu,0x3f6f2602u,0x3f932264u,0x3f4b475du,0x3f8b69ccu,0x3fb1f68bu,0x3f8b6d20u,0x3f5e9260u,0x3f8546e1u,0x3f95d516u,0x3f7a20cbu,
        0x3f96e465u,0x3f8a8e39u,0x3f8d8bdeu,0x3fa373e2u,0x3f51768au,0x3f56e465u,0x3f7cf608u,0x3f24cba8u,0x3f94fdebu,0x3fa300d9u,0x3f8a1347u,0x3f31885cu,
        0x3f8b2f6eu,0x3f868f43u,0x3f8ce7ddu,0x3f80d36fu,0x3f362826u,0x3f89f6a6u,0x3f78c857u,0x3f79ee02u,0x3f5ce385u,0x3f8dea6bu,0x3f79144eu,0x3f8587acu,
        0x3f3f59adu,0x3f4360b0u,0x3f6f59cfu,0x3f6e233au,0x3f83daa1u,0x3f67c2f4u,0x3f83bfcdu,0x3f8ca8fcu,0x3f93c208u,0x3f774834u,0x3f87cdb3u,0x3fa0a682u,
        0x3f4fd3aau,0x3f99b4e8u,0x3f8e7105u,0x3fabe35au,0x3f82775du,0x3f85b552u,0x3f523b4du,0x3f8df866u,0x3f8b5ea2u,0x3f90cab1u,0x3f8d74e3u,0x3f77f9adu,
        0x3f691f6du,0x3f9956cfu,0x3f946727u,0x3f5dd836u,0x3f8e59aau,0x3f563de4u,0x3f525a6au,0x3f8455c2u,0x3f5cc4c9u,0x3f82b5e7u,0x3f7990beu,0x3f73f384u,
        0x3f8c19a7u,0x3f6cedf9u,0x3f6e36f0u,0x3f972d4du,0x3f5e28f5u,0x3f895940u,0x3f677f50u,0x3f855644u,0x3f94dd56u,0x3f5eb685u,0x3f596585u,0x3f9002f8u,
        0x3f833407u,0x3f3af4deu,0x3f7f16e0u,0x3f3c4a24u,0x3f8ef576u,0x3f167058u,0x3f710580u,0x3f761f3fu,0x3f7624ffu,0x3f3d5ceau,0x3f846594u,0x3f51ba19u,
        0x3f536cf3u,0x3fad42d9u,0x3f6844b8u,0x3f6a2632u,0x3f888c4fu,0x3f98ea6cu,0x3f9f7964u,0x3f842cc7u,0x3f6f644cu,0x3f6afb2au,0x3f769ebbu,0x3f51b327u,
        0x3f886baau,0x3fa67fcfu,0x3f8fb2a7u,0x3f816afbu,0x3f7f88b4u,0x3f81bd92u,0x3f8b0b58u,0x3f44d771u,0x3f8ba9deu,0x3f91039au,0x3f85974du,0x3f615d12u,
        0x3f4c1728u,0x3f8af288u,0x3f4ea680u,0x3f8f5ea0u,0x3f8f6ceeu,0x3f85c482u,0x3f783183u,0x3f73f255u,0x3f8bba3fu,0x3f9ba6a8u,0x3fa0a291u,0x3f84a5ceu,
        0x3f7543ceu,0x3f67dc08u,0x3f4ea560u,0x3f8e7955u,0x3f958162u,0x3f8fa5b5u,0x3f93505au,0x3f8d7e46u,0x3f6990e5u,0x3f883beau,0x3f86891eu,0x3f83d25au,
        0x3fa2ec5au,0x3f7507e7u,0x3f9f488du,0x3f845b84u,0x3fa97157u,0x3f7121cau,0x3f847b20u,0x3f7445ddu,0x3f81447bu,0x3f6c868fu,0x3fb3af76u,0x3f518f6fu,
        0x3f68ed30u,0x3f573608u,0x3f9701bbu,0x3fb0476au,0x3f6ed98du,0x3f9f6dbfu,0x3f82b674u,0x3f6bf12au,0x3f8efb0bu,0x3f6694b0u,0x3fa97e2cu,0x3f51b338u,
        0x3f84a777u,0x3f6121a7u,0x3faf23d1u,0x3f6a8678u,0x3f7c4680u,0x3f66faa5u,0x3f604660u,0x3f42ffeau,0x3f508b2au,0x3f6bf6c6u,0x3f88a09du,0x3f9450eau,
        0x3fa2c690u,0x3f73dfd1u,0x3f883ab7u,0x3f74d75eu,0x3f7557eau,0x3f750cdau,0x3f8fe270u,0x3f85e82eu,0x3f7ca4c4u,0x3f81f76du,0x3f9e493du,0x3f8a40c0u,
        0x3f6e0ff4u,0x3f795ca1u,0x3f7150a0u,0x3f877344u,0x3f9877fau,0x3f937302u,0x3f82d861u,0x3f643e26u,0x3f6926a2u,0x3f7613dbu,0x3f905509u,0x3f7aaaa2u,
        0x3f84248fu,0x3f5ad05fu,0x3fa66159u,0x3f7932dbu,0x3f82162au,0x3f74578au,0x3f8b9287u,0x3f878a95u,0x3f860526u,0x3f85cfe7u,0x3f9d55e9u,0x3f82a99du,
        0x3f559c0au,0x3f9d259du,0x3f8543c5u,0x3f9078c9u,0x3f76b0b8u,0x3f957597u,0x3f80e0aeu,0x3f533a18u,0x3f8e6280u,0x3f805757u,0x3f894a98u,0x3f9f6588u,
        0x3f78fddbu,0x3f4a111cu,0x3fa0451cu,0x3f62ce56u,0x3f9e97f3u,0x3f81c74fu,0x3f815ba0u,0x3f6585d7u,0x3f6c99c0u,0x3fa1b068u,0x3f0c8a23u,0x3f761815u,
        0x3f8f7ae3u,0x3f85552au,0x3f78647fu,0x3f3ff54fu,0x3f6c776cu,0x3f2bed87u,0x3f4dabd5u,0x3f709623u,0x3f4e79fau,0x3f96d301u,0x3f885d1bu,0x3f7f75c7u,
        0x3f968553u,0x3f6ca104u,0x3fa0768fu,0x3fa8af86u,0x3f7d4b9du,0x3f54ffb0u,0x3f9e187cu,0x3f4b8ba2u,0x3f52e240u,0x3f5deda9u,0x3f974ec7u,0x3f8b71edu,
        0x3f8d7e5du,0x3f692f75u,0x3f976441u,0x3fa64f5bu,0x3f93c05au,0x3f68e4bbu,0x3f9d640bu,0x3f52c420u,0x3f6a7457u,0x3f80b86au,0x3fa20c69u,0x3f681221u,
        0x3f824f98u,0x3f9d1ba2u,0x3f7df2f1u,0x3f913af9u,0x3f583a9cu,0x3f79e86au,0x3f76e372u,0x3f72b54eu,0x3f3260e4u,0x3f8c9099u,0x3f5984f8u,0x3f7d1545u,
        0x3f76c709u,0x3f68345eu,0x3f856763u,0x3f8d310fu,0x3f7dd8d6u,0x3f54dc67u,0x3f72cd1cu,0x3f83c044u,0x3f814710u,0x3f68f954u,0x3faad28cu,0x3f8dad78u,
        0x3f6665c9u,0x3f7f8082u,0x3fa9a664u,0x3f4de65fu,0x3f63d869u,0x3f0a1fe8u,0x3f969719u,0x3f8466a1u,0x3fb417fbu,0x3f8be87bu,0x3f819166u,0x3f6c848du,
        0x3f99016cu,0x3f92d471u,0x3f80fda3u,0x3f708642u,0x3f5dc01bu,0x3f84bde8u,0x3fa47ccau,0x3f86f3c3u,0x3f7c9f8bu,0x3f98a562u,0x3f2c44adu,0x3f410848u,
        0x3f8f8120u,0x3f987a37u,0x3f8b7a79u,0x3f7a829eu,0x3f792180u,0x3f8c0163u,0x3f9b45a1u,0x3f786079u,0x3f540ad3u,0x3f87d7f6u,0x3f6d7ac7u,0x3f2f7e46u,
        0x3f5a87a4u,0x3f830ed0u,0x3f5733cfu,0x3fa0513au,0x3f85d814u,0x3f558cfcu,0x3f833cc1u,0x3f958f03u,0x3f5673afu,0x3f897d82u,0x3f9a004fu,0x3f503830u,
        0x3f707cd2u,0x3f525ea9u,0x3f5f5630u,0x3f8e948bu,0x3f555e76u,0x3f641c8fu,0x3f72499du,0x3f4a5619u,0x3f892a52u,0x3f783c58u,0x3f5d8b82u,0x3f548e5eu,
        0x3f8ee8e0u,0x3f82289eu,0x3f642bc0u,0x3f836308u,0x3fb311acu,0x3f64bb1au,0x3f6839e3u,0x3f8fc6beu,0x3f36e716u,0x3f86b4f3u,0x3f25550au,0x3fb3d1d7u,
        0x3f62a022u,0x3f80701eu,0x3f725afcu,0x3f744a08u,0x3f81da8du,0x3f960dfbu,0x3f5ea02bu,0x3f82bc09u,0x3f895849u,0x3f68ccccu,0x3f8df0e5u,0x3f907c20u,
        0x3f84c816u,0x3f35c546u,0x3f546249u,0x3f8ea0efu,0x3f80c59du,0x3f8d8297u,0x3f8193acu,0x3fafee4cu,0x3f7f7f56u,0x3f85e7f5u,0x3f24106au,0x3f85d53bu,
        0x3f8c08b9u,0x3f99169eu,0x3f9ba8d0u,0x3f522e52u,0x3f576b5du,0x3f60f0bau,0x3f6cbf42u,0x3f80847du,0x3f66c289u,0x3f2d195du,0x3f8ebae6u,0x3f8d198eu,
        0x3f81cfcbu,0x3fa79ef7u,0x3f6ddbdau,0x3f60e219u,0x3e57ccafu,0x3dac0e89u,0x3d81bfd4u,0x3dc0f575u,0xbccab0a2u,0xbe09cc7eu,0xbe1b7fa5u,0xbcaafdeau,
        0xbe174814u,0xbdf6ef2cu,0x3d7f5ed6u,0x3d8dea32u,0xbdd80d00u,0x3ce8f81du,0xbe0b8003u,0x3cbeb5e0u,0x3dcfc410u,0x3d59efcbu,0x3e176d3cu,0xbe006813u,
        0x3dd71c5fu,0x3deeb9e6u,0x3c31be56u,0x3d959156u,0x3d9fae0fu,0x3cc9aa88u,0x3e06f91du,0x3d02d513u,0xbd47920cu,0x3d9d8a95u,0x3bc1fda8u,0x3da4fc2bu,
        0x3e8e64d0u,0x3dce552au,0x3da8083fu,0x3e0fba46u,0x3e17ff5bu,0x3dba298bu,0xbdcbc11au,0x3d0acba1u,0x3d91af38u,0xbcb97191u,0x3d4ef934u,0x3e5ed369u,
        0x3d902fc2u,0xbd94f0dbu,0x3de9f6d8u,0x3dd5c846u,0xbae1851bu,0xbcf65fe3u,0x3d6807b9u,0x3d9a424du,0xbe150e23u,0x3e657a69u,0x3dd09cffu,0x3e0dd7a5u,
        0x3cddd4f7u,0xbd14dd94u,0xb933565au,0x3de50c64u,0x3c11dc4du,0x3d82ba60u,0xbe28422fu,0x3dc0cbe8u,0x3cfbfc1cu,0x3c0dc1ffu,0x3d50ff50u,0x3bfafefcu,
        0x3cc4f83fu,0x3ce326a0u,0xbdd77a56u,0xbde97f17u,0xbd975933u,0x3d941fc7u,0x3cfcde89u,0x3d1072d3u,0xbd601a7du,0x3cb2640au,0xbcbc0cd9u,0x3e033a8cu,
        0xbd1f7b69u,0x3e2a9632u,0xbcb180f4u,0xbc5f0941u,0xbd73014du,0x3e1477a3u,0xbe16c465u,0x3dd1785du,0xbd82b7b7u,0x3e0370ffu,0xbbd0bf8cu,0xbc1e95f9u,
        0xbd813161u,0xbe2b475fu,0x3e340a80u,0x3d146779u,0xbe4d2b41u,0xbc504a18u,0xbd702b19u,0x3daebc66u,0xbccefeeau,0xbdf4f513u,0x3d89aaf8u,0x3d9592c3u,
        0xbe945636u,0x3e08f180u,0x3d6c8675u,0xbe25389bu,0x3d42d098u,0xbc81adc2u,0x3de79792u,0xbcede054u,0x3dbda211u,0xbb352cd3u,0xbe617b04u,0xbdc1dd38u,
        0xbcf77b87u,0xbdb25fd7u,0xbdd6a70au,0x3c359ff9u,0x3c48b0a0u,0xbe2ef6e8u,0xbd870dd1u,0xbdceba46u,0xbd143d36u,0xbe50348bu,0xbdbc3725u,0xbdba6540u,
        0x3e41db22u,0xbd781d9eu,0x3d64c6b5u,0xbd500b77u,0x3dd04403u,0x3c264f44u,0x3d831420u,0xbbbcd1f0u,0x3e3b4829u,0x3e0d957cu,0x3d8723e0u,0x3d201f56u,
        0xbd3e2090u,0xbe35dbc1u,0x3dd30fd0u,0xbd80feaeu,0xbc083529u,0xbcd75458u,0x3d794f1au,0x3e021e08u,0x3e281293u,0xbe175ea4u,0xbe0adaa4u,0xbe05147cu,
        0xbe2a8fd1u,0x3c8f3837u,0xbd3165b4u,0x3c027930u,0x3df5ebe6u,0xbdbf581au,0x3d5257b1u,0x3d0012b3u,0x3e55a3a9u,0x3dcac8b0u,0x3ded02c9u,0xbe06b07au,
        0x3d866057u,0xbd5843a2u,0xbe51eebcu,0xbc5f0787u,0x3deb413bu,0x3c605abdu,0xbe0c7732u,0x3dfc13bau,0x3c6ad72du,0x3d9916c6u,0x3d8bf7a7u,0x3d60cabbu,
        0xbdbce426u,0xbe5114cdu,0x3d808fb2u,0xbd1af47eu,0x3e4e201fu,0x3d7a71bdu,0x3d1b5e78u,0x3e178e6du,0xbd7e688au,0x3dabec5cu,0x3dd93479u,0x3d633810u,
        0xbe1c2ac1u,0xb91d4c96u,0xbde87cc7u,0x3e650462u,0xbd93dd39u,0x3cbd5f88u,0x3c2df31du,0x3de4944fu,0xbdd6c9c0u,0xbd25a2b4u,0x3b5a804au,0x3cff1c3au,
        0xbe1e633bu,0xbde9f0e9u,0xbd9503ceu,0x3db123fau,0x3dbaf611u,0x3e016263u,0xbdc7f774u,0x3d977766u,0x3d944e8eu,0x3bf3cfbbu,0xbd957a1eu,0x3e3ee8c8u,
        0xbaf5966fu,0xbd77fb0bu,0xbcc8303fu,0x3dff4103u,0x3d0c8b90u,0xbdb290eeu,0x3e0feb54u,0x3e089deeu,0xbd49ae8au,0xbcde29edu,0x3dfe084fu,0x3e238a28u,
        0x3a70b822u,0x3e1660abu,0xbce35ee8u,0xbdddf767u,0xbe6788a1u,0x3cb0472au,0xbcaa8d69u,0x3cfa2cd2u,0x3e1c983fu,0xbdea8ab6u,0x3c99b084u,0xbe0dbdbbu,
        0x3b7284bau,0xbdab7fa1u,0xbde4a70eu,0xbdafcacbu,0xbe314512u,0xbbc69cb4u,0x3d19ce17u,0xbda9cc0bu,0x3db4a3f8u,0x3d2bd3a4u,0xbd1a50a6u,0x3d7ef836u,
        0xbe142693u,0xbe04fa43u,0x3e70285fu,0xbd1fa43fu,0xbe1f15eau,0x3d8d9e1bu,0x3df7be58u,0xbb8dc3c0u,0xbd9c856cu,0xbe3062edu,0xbda1bde5u,0xbdc49a1cu,
        0xbc367c4bu,0x3d615fd9u,0x3d393c61u,0x3d3cddc9u,0xbd96ae39u,0x3da0d100u,0xbd883ea2u,0x3e16e573u,0xbd65eb98u,0x3c3233cdu,0xbe131b4bu,0x3e23b384u,
        0xbcba17d3u,0x3e094bb1u,0xbda29eb0u,0xbde57d47u,0xbe5b726eu,0x3e46f96fu,0xbd980b29u,0xbd1645acu,0xbe193d5bu,0x3cc50f36u,0x3ce67c03u,0x3e053079u,
        0xbdfdc441u,0xbd799609u,0xbe431b45u,0xbb5d8446u,0x3d71a812u,0xbdcc2967u,0x3e10e132u,0x3bd67afbu,0x3d7b88a6u,0x3cad0f4au,0x3d14f224u,0xbdebe460u,
        0xbc53fddbu,0x3da87f4fu,0x3db54fb1u,0x3d7dbc1cu,0xbdc29df5u,0xbd61dbf2u,0x3dcd0c9au,0xbd6d65b6u,0xbc8883e8u,0x3b89af23u,0x3c14fbf3u,0xbda8df0au,
        0x3dcb183du,0x3e8542d8u,0x3e0fdf71u,0xbdbcd7dau,0xbe80bd7du,0x3d2134dau,0xbd97a53cu,0xbd20d548u,0x3d77beb6u,0x3e2fac30u,0xbd1d9b29u,0xbd851550u,
        0x3dd41921u,0xbd331549u,0x3bf33797u,0x3dffaac1u,0xbd41d2e3u,0x3d7116dbu,0x3b9b7173u,0x3e0111aeu,0xbdd9cc84u,0x3e418d3bu,0xbdd30773u,0x3d2b3f86u,
        0xbc0a9492u,0x3d1e1807u,0xbd369a7fu,0x3d97d218u,0xbdc6a663u,0xbe046b1fu,0x3dd7925fu,0xbdd2a322u,0x3d42b429u,0xbd92c1e6u,0x3e133daau,0x3e176747u,
        0x3d4eedd7u,0x3c2cd767u,0x3d3ad4edu,0x3ce0e7c0u,0xbdada44au,0x3b900c16u,0x3d380448u,0x3aa80ac1u,0x3caa80d5u,0xbd590bf4u,0xbd3c8c6cu,0x3e1e7a09u,
        0x3e24055au,0xbd93ba19u,0x3e38e949u,0xbdec7f7bu,0x3d67564au,0x3d72d5d7u,0x3af31082u,0xbce35215u,0x3e0b9975u,0xbbbe2259u,0x3e0707bbu,0x3cd573ddu,
        0x3de3c0afu,0x3d888629u,0x3e2bcc87u,0x3d09137cu,0xbdb84011u,0xbd58b90bu,0x3db33e19u,0xbd572e8bu,0xbc295a6bu,0x3dc0b75fu,0x3dd3fa99u,0x3d3a1b89u,
        0x3e1f54c8u,0x3cb81822u,0xbe2dc891u,0x3de28435u,0x3e6f63dau,0xbc15a617u,0x3e0fce7au,0xbb09322fu,0xbe723f38u,0x3de2a4a0u,0xbe033044u,0xbcff01bdu,
        0xbc4fe128u,0x3e29101au,0x3d93bd49u,0xbe6468f6u,0xbdc45f26u,0x3d8d5fcau,0xbd670820u,0xbda432cdu,0xbd65bf99u,0x3d83aef9u,0xbe078f33u,0xbb876b34u,
        0x3dfc291au,0xbd3732e9u,0x3e307cfbu,0x3d2edca8u,0x3e767120u,0xbc56cbebu,0x3e481971u,0x3e2c42cdu,0x3d0c6c4bu,0x3e31968au,0xbdb79a22u,0x3d3b7691u,
        0x3e1da938u,0x3d855ad2u,0x3dfcec86u,0xbdc909a7u,0xba3dcf02u,0xbde6c80cu,0xbc15faf1u,0xb832b442u,0xbd68005eu,0x3da5e7c8u,0x3e194151u,0xbda16a17u,
        0xbd8df030u,0xbe95e30fu,0xbe0736d9u,0x3e31373du,0x3d193dc5u,0x3d6e4ccdu,0x3dfba0e9u,0x3dd54276u,0xbde7a119u,0x3e86e119u,0x3e0967c7u,0x3e0ab2f1u,
        0x3d0f4b4cu,0x3d01e9b2u,0x3dd6efa6u,0x3c7216bdu,0x3cc8ac64u,0xbdab6176u,0x3cb6a56bu,0x3bfcc891u,0xbd57d135u,0x3e02f3e1u,0x3d7964a9u,0xbde0459fu,
        0x3da99b95u,0x3d972bdcu,0xbddb6c57u,0xbdea7d7cu,0xbd1f7a48u,0x3dc58265u,0xbbad78e2u,0xbe67109eu,0xbc650bd9u,0x3d876decu,0x3c53fbc6u,0xbd8a3cf2u,
        0xbd69535eu,0xbce371c5u,0xbd40d416u,0xbcc3766fu,0x3dd7b38cu,0x3cf248fau,0xbe71eecfu,0xbd7b2970u,0x3d20455fu,0x3d35d000u,0x3c2c3defu,0x3d34d457u,
        0x3c27dacau,0x3e42c5ccu,0xbd1732ebu,0x3e0b145eu,0xbcffe53au,0x3bf3dfc6u,0x3d1197d0u,0xbd03141bu,0x3c4bac75u,0x3e1062f7u,0x3dc3ff21u,0x3ca51e06u,
        0x3e570e78u,0x3e2888cau,0xbcc8699au,0xbb4bdd33u,0x3d9dcaecu,0xbbe5fe96u,0x3d128bc1u,0x3d59c141u,0xbd76bcd4u,0x3da7b7dcu,0xbd2e5802u,0xbc86e2b6u,
        0x3d24b214u,0x3e16e644u,0xbd848094u,0x3df4b982u,0x3d89a098u,0xbd0150a3u,0x3d259f22u,0xbe0771e8u,0xbc4500ccu,0x3bfe9cfcu,0x3cd0fe7fu,0xbdc87bd9u,
        0x3fa0a56bu,0x3fa7a3cau,0x3f9cb021u,0x3f812846u,0x3f5c421eu,0x3f996c2cu,0x3f80b2bfu,0x3f370130u,0x3f8cde79u,0x3f9677b7u,0x3fa749efu,0x3f79b29eu,
        0x3f8e7109u,0x3f91062du,0x3f3cac30u,0x3f727fceu,0x3face756u,0x3f8ecd11u,0x3f926209u,0x3f65b62au,0x3f58646eu,0x3f890378u,0x3f8e2b21u,0x3f862b9eu,
        0x3f20fff6u,0x3f8baaf9u,0x3f824b8du,0x3f8c1fdau,0x3f9216acu,0x3f7ad0f5u,0x3f6ea366u,0x3f8ffb15u,0x3f96a29fu,0x3f8614bbu,0x3f5eee85u,0x3f5dec5cu,
        0x3f8954d2u,0x3f865c26u,0x3f9aea7du,0x3f9a2713u,0x3f93d601u,0x3fa40351u,0x3f9d94a0u,0x3f8bfd54u,0x3f824a92u,0x3f94ec6cu,0x3f87fd17u,0x3f91b366u,
        0x3f253200u,0x3f8a4395u,0x3f8dc586u,0x3fc582a6u,0x3f9f4c58u,0x3f94e021u,0x3f9d6e6fu,0x3f6c2855u,0x3f9b3cd6u,0x3f8ec149u,0x3f83b5fau,0x3f819f57u,
        0x3f7d1241u,0x3f7e4e15u,0x3f8791a9u,0x3f5fdd90u,0x3f7d174au,0x3f8f0251u,0x3f65d43bu,0x3fa32290u,0x3fa9a340u,0x3f9ef8a9u,0x3f46c98eu,0x3f70404du,
        0x3f7023ccu,0x3fa2e474u,0x3f86af9eu,0x3f73d17bu,0x3fa9dac7u,0x3f88c100u,0x3f983c9cu,0x3f3b2438u,0x3f6ff563u,0x3f3f25cbu,0x3f488185u,0x3f659277u,
        0x3f98dae0u,0x3f70f15bu,0x3f5ebb52u,0x3fb08ab5u,0x3f91fba3u,0x3fb32ed5u,0x3fa75dccu,0x3f875b55u,0x3f302968u,0x3f78af36u,0x3f8cf0a0u,0x3fa307adu,
        0x3f690e8au,0x3faaecd4u,0x3f94e053u,0x3f8fc950u,0x3f9010ebu,0x3f988664u,0x3f8b1a01u,0x3f87817bu,0x3f76680fu,0x3f92dfddu,0x3fab81d8u,0x3f63f5bcu,
        0x3f4fc896u,0x3f58c2efu,0x3f937e68u,0x3f9f54b9u,0x3f8c5868u,0x3fa0c1d8u,0x3f65a080u,0x3f76783au,0x3f99b2e0u,0x3f749f68u,0x3f97330au,0x3f5b3722u,
        0x3f7b44bdu,0x3f497bf8u,0x3faef57bu,0x3fa032bfu,0x3f3ba4b4u,0x3f85ce65u,0x3faae4aau,0x3f954a63u,0x3f32d9fcu,0x3f86e086u,0x3f86d9d2u,0x3f8ca74au,
        0x3f47789cu,0x3fa0e83au,0x3f90f3fcu,0x3fa5ffafu,0x3f871a85u,0x3f933f8eu,0x3f817a66u,0x3f6c49f5u,0x3f75a127u,0x3f88baacu,0x3fba3b93u,0x3f8ee700u,
        0x3f9f2fa8u,0x3f991862u,0x3f8054e5u,0x3f5df625u,0x3f995cc4u,0x3f97f709u,0x3f93cffdu,0x3f8f0da5u,0x3f591791u,0x3f5f00f3u,0x3f651c87u,0x3f9990fcu,
        0x3f5b24edu,0x3f2ef8dcu,0x3f356006u,0x3f31731cu,0x3f6c4a34u,0x3f912ea7u,0x3f9e1e52u,0x3f8f1506u,0x3f885d7fu,0x3f957e7eu,0x3faad860u,0x3f8b95eeu,
        0x3fa4ce31u,0x3f67bbc3u,0x3f5c37f5u,0x3fa61976u,0x3f3554aau,0x3f1a4fb9u,0x3f804882u,0x3f63994du,0x3f968dbau,0x3f28793eu,0x3fa902fbu,0x3f6933f0u,
        0x3f6f4025u,0x3f512c38u,0x3f380ae5u,0x3f3f2343u,0x3f945417u,0x3f6cf1cfu,0x3fa066a0u,0x3f5a61deu,0x3fa8238eu,0x3f3c3b53u,0x3f817542u,0x3f3c3a30u,
        0x3fa7bfb2u,0x3f5e4f10u,0x3f96f3bfu,0x3f7442e4u,0x3f935327u,0x3f4b3aa2u,0x3f3e04e0u,0x3f9a83d5u,0x3f759396u,0x3f6f2673u,0x3fbc6764u,0x3fa2a3bbu,
        0x3f87d833u,0x3f8f2f69u,0x3fa64b31u,0x3f82b67fu,0x3f876536u,0x3f823175u,0x3f971f42u,0x3f2cd10du,0x3f65078eu,0x3f98fb81u,0x3f8c1ff6u,0x3f96e9f5u,
        0x3f63e264u,0x3f5c06dfu,0x3f707f9eu,0x3f7f88a5u,0x3f4df2e5u,0x3f9cf18cu,0x3f76a69cu,0x3f9b3180u,0x3f92d40eu,0x3f86a1c6u,0x3f90c3d9u,0x3f15585bu,
        0x3f8b83a0u,0x3f9305c6u,0x3f801a26u,0x3faa19b8u,0x3f8290d5u,0x3f69a7a4u,0x3f873992u,0x3f911fb5u,0x3f43e4efu,0x3f56dbfeu,0x3fa00c7bu,0x3f62be86u,
        0x3fa05b5eu,0x3f7bab34u,0x3f96e7c6u,0x3f933a5au,0x3f5a1e88u,0x3f74e5b8u,0x3f4e193du,0x3f913e8au,0x3fa09d07u,0x3f973bfdu,0x3f89bd26u,0x3fa463a5u,
        0x3f9a061du,0x3f391349u,0x3f820c26u,0x3f6fdb1eu,0x3fa18af7u,0x3f6413f5u,0x3fbb2be4u,0x3f79e3aeu,0x3f7861fbu,0x3f6e1f99u,0x3f766799u,0x3f84753au,
        0x3ee77862u,0x3f383aecu,0x3f6f6fddu,0x3f672c70u,0x3f4912a3u,0x3f919b71u,0x3f4ab982u,0x3f3f37a6u,0x3fa8a844u,0x3f3ba218u,0x3f08953cu,0x3f8ffb4du,
        0x3fb4c40du,0x3f50268au,0x3f571462u,0x3f75f422u,0x3fa40f36u,0x3f95f1e8u,0x3f997ef6u,0x3f3e7fb4u,0x3f9e5795u,0x3fb2a02bu,0x3f95fd31u,0x3f94a81au,
        0x3f7dfa4eu,0x3fad27feu,0x3f96f40au,0x3f750dc5u,0x3f891baeu,0x3f8982a7u,0x3f8b1f0du,0x3f951542u,0x3f975f10u,0x3f619fdbu,0x3f5125d8u,0x3fa5185eu,
        0x3f69b072u,0x3f529904u,0x3f8cd21bu,0x3f93b9fdu,0x3f865fa9u,0x3fa02e71u,0x3f8d3f1du,0x3f54d733u,0x3f8ccfe1u,0x3f6ff619u,0x3f9a1ee7u,0x3f61e3acu,
        0x3f5a4936u,0x3f92e6cdu,0x3f91179eu,0x3f6029a4u,0x3fa471feu,0x3f7f417au,0x3f89dba7u,0x3f59a377u,0x3f356514u,0x3f81eb40u,0x3f9f078cu,0x3f5ed9aau,
        0x3f9892c4u,0x3f86deecu,0x3f55e7bdu,0x3f5d6eceu,0x3f757e6du,0x3f81171cu,0x3f8f9e30u,0x3f4992dbu,0x3f686c2bu,0x3f95c20fu,0x3f5a3262u,0x3f67416fu,
        0x3fa91632u,0x3f826cc0u,0x3f989e86u,0x3f5be1b3u,0x3f88e356u,0x3f5fa59au,0x3f87fe76u,0x3f752d08u,0x3f4e7898u,0x3f52fdcau,0x3fa59a9bu,0x3f75fed1u,
        0x3f8028ceu,0x3f93617au,0x3f71daf6u,0x3f4e9938u,0x3f3bb862u,0x3fa21b56u,0x3fab956bu,0x3f9351feu,0x3f899e62u,0x3f8f4bc2u,0x3f6922a4u,0x3f5f743du,
        0x3f9c38c6u,0x3f8ebbd6u,0x3fa09c30u,0x3f5c4544u,0x3f9b851fu,0x3f8340d8u,0x3f880258u,0x3fa3ed3au,0x3f323941u,0x3f7796d5u,0x3f36c71fu,0x3fadaf2du,
        0x3f65ea96u,0x3f6c7987u,0x3f811002u,0x3f651cdcu,0x3f8b8c10u,0x3f1c9701u,0x3f905e1bu,0x3fac0774u,0x3f9bcb80u,0x3f874265u,0x3f9b2224u,0x3f962d07u,
        0x3f90f266u,0x3f9910a2u,0x3f55d3fau,0x3f5d28c4u,0x3f99e272u,0x3f4c9a42u,0x3f6894f4u,0x3f4ea471u,0x3f523a0cu,0x3f6fe5a2u,0x3f9a17f7u,0x3fa9aef3u,
        0x3f3605acu,0x3f8d83bfu,0x3f76ec54u,0x3fbb15b4u,0x3f9c11f2u,0x3f915b20u,0x3f5269fbu,0x3f729349u,0x3fa2207cu,0x3f67ab5au,0x3f892721u,0x3f955765u,
        0x3f6c6711u,0x3faf409cu,0x3f6b300cu,0x3f7a5db7u,0x3f9dc3c0u,0x3f88562au,0x3f874926u,0x3f71d5f8u,0x3fa4d9d0u,0x3f80bcf4u,0x3f92b0a9u,0x3f78e6ddu,
        0x3f4d62bcu,0x3f892ffeu,0x3f7dd4ffu,0x3faed1b3u,0x3f58468eu,0x3f763285u,0x3f9d5f13u,0x3fb35d64u,0x3fa38437u,0x3f86be54u,0x3f62fd70u,0x3f7f286bu,
        0x3f99df97u,0x3fa07be6u,0x3fa8b0fau,0x3f74137du,0x3efa3edeu,0x3f8a6c7fu,0x3f89f718u,0x3f86d729u,0x3f8d4131u,0x3f887c42u,0x3f9af4a7u,0x3f37af21u,
        0x3f90dbbau,0x3f55a11bu,0x3f77fdf6u,0x3f908366u,0x3f8a61e1u,0x3f853ee8u,0x3f8c0ecfu,0x3f9fb609u,0x3f8567a2u,0x3f7ee2d4u,0x3f5626f4u,0x3f972699u,
        0x3f69c7cbu,0x3f6ab3aau,0x3f7c273du,0x3f75af71u,0x3f8d5a13u,0x3f8310c0u,0x3f856836u,0x3f711a1eu,0x3f3f3088u,0x3f95aaa6u,0x3f801997u,0x3f670f40u,
        0x3f86a28du,0x3f3ce82bu,0x3f87bce0u,0x3f8713e9u,0x3f839cd1u,0x3f899abdu,0x3f8d0539u,0x3f5dfa71u,0x3f7a6da2u,0x3f8e9dfau,0x3f85d21bu,0x3f95000bu,
        0x3f9f5b1fu,0x3f0c9c09u,0x3f6968c9u,0x3f8ead27u,0x3f799740u,0x3f5fd6aeu,0x3fa8aad8u,0x3f87c57eu,0x3f7acaa9u,0x3f7c876du,0x3f9f69c3u,0x3fa6f517u,
        0x3f90612fu,0x3f646c3bu,0x3f4d3408u,0x3f80c315u,0x3fa8a181u,0x3f8b4078u,0x3f83a95bu,0x3f8a97d0u,0x3f8889adu,0x3fa6ed64u,0x3f40515fu,0x3f858fc3u,
        0x3f982b6eu,0x3fa54554u,0x3f874df2u,0x3f708f72u,0x3f78ff99u,0x3f4d828au,0x3f9e38bau,0x3f89a3f0u,0x3dd7d383u,0x3ddbafe3u,0x3cb37136u,0x3dd9a812u,
        0xbe19ed5cu,0x3de4ce58u,0xbe1aab1fu,0x3bffda7bu,0x3e6ccf34u,0xbcce9eb5u,0x3dc9690bu,0xbe1d4e8au,0x3b860250u,0xbd6a33c1u,0xbe043687u,0x3bc6d5b2u,
        0xbd3005c8u,0xbd93c15du,0xbdeeab18u,0x3dd99477u,0xbd8ef54bu,0xbd90891au,0xbda70fffu,0xbcf0c246u,0xbd19187eu,0x3e2c41e3u,0xbe320b0cu,0xbe19ccffu,
        0xbcf9ed19u,0xbcf0de4eu,0x3e072e5fu,0xbdbd923du,0xbe1600b4u,0x3d69f50eu,0xbc2940bau,0x3c970d76u,0x3d3a7030u,0x3de5caf3u,0xbdcc4bf7u,0x3c7056a0u,
        0xbdbff79au,0x3e2b10d9u,0x3e3e1c8eu,0xbdf41b6fu,0xbe053c58u,0xbc607052u,0xbe51bf59u,0x3d42ca24u,0x3d145360u,0x3cb65992u,0x3d512d0bu,0x3e0fad9fu,
        0xba4105a1u,0x3e1050b4u,0x3dabf958u,0x3d077ddfu,0x3e5e7f8du,0x3d346f98u,0x3d8d2c8du,0x3de20011u,0x3dc31b76u,0xbd966024u,0x3d9de109u,0x3d75b93au,
        0xbd3d803eu,0xbe14beedu,0xbcb20db8u,0x3d9af5d3u,0xbcf04d0eu,0x3cd53deeu,0xbd252b98u,0xbccec303u,0x3d41e77du,0x3dcaa714u,0x3de5fa41u,0xbcd302bdu,
        0x3da15c47u,0x3df3cd3fu,0x3ddb4528u,0x3e441b69u,0x3dabe213u,0x3d98fb52u,0xbd9782f0u,0xbda86ed0u,0xbbaef037u,0xbd5070a1u,0xbd4bb88cu,0x3dad898bu,
        0x3e297b04u,0xbe46afd2u,0xbcc9af3fu,0x3e282570u,0x3e839101u,0x3d8a2545u,0x3e2a9ef3u,0xbe1d71bcu,0x3c3bed47u,0xbe8580b3u,0xbb92ac47u,0xbda8862bu,
        0x3d046952u,0xbd1f9c46u,0xbd35cc34u,0x3dd60e29u,0x3e5513b8u,0xbd97d9f1u,0xbe674929u,0x3e590660u,0xbd3d46fau,0xbdecad50u,0xbd67b7e6u,0xbd874586u,
        0xbdc2b5efu,0xbe4ebe67u,0xbe4c43eeu,0x3e5769b3u,0x3dc02201u,0x3d8cc2a8u,0x3dd8c330u,0x3e54163eu,0xbe3d56bdu,0xbe0fec3du,0x3c440a1au,0x3c422bcbu,
        0x3d3e4710u,0xbd1229ffu,0xbd74bf67u,0xbe20e06cu,0xbe40dbceu,0x3e6a83d7u,0x3d924d53u,0xbe1e1ce4u,0x3da45c35u,0x3e37324eu,0x3caa9898u,0x3e3cec94u,
        0x3ad3107fu,0x3d55e823u,0x3d0eeb34u,0x3e6c1445u,0x3d7d41b4u,0xbd0d5a7eu,0xbb93f2c1u,0xbdd25fffu,0x3e175ee7u,0xbd17d3bbu,0x3d58ceddu,0x3e125785u,
        0x3d5bbe50u,0x3d631fefu,0x3e31d370u,0xbd4369c9u,0xbe0d59bdu,0x3d34a7c9u,0xbb464e5bu,0x3c92fe08u,0xbe867ccfu,0x3e59158du,0x3e24bd77u,0x3d8a926fu,
        0x3b0de431u,0xbde749b4u,0xbdafde1bu,0x3e64bf9du,0xbe3d28e6u,0x3da6b469u,0xbe4e4c1du,0x3d3ce883u,0xbdaec39du,0x3df5780eu,0x3c48a56bu,0xbd9fa447u,
        0x3c9d8843u,0x3d28706eu,0x3e2abbb3u,0xbd4e4ab5u,0x3e1b2432u,0xbdb84bbbu,0xbca07e73u,0xbce936bdu,0xbe14fc4fu,0xbd85ad40u,0xbd3fb85du,0xbe2dbbeau,
        0xbdab7b57u,0xbd70e3f3u,0xbce12f35u,0x3cf52510u,0xbd2f491au,0x3cc36872u,0x3e7151e7u,0x3e00b3e1u,0x3d69ee84u,0x3e2e6f7du,0xbd92e0d6u,0xbe03aa50u,
        0x3e3721f1u,0x3d5e21feu,0xbda9d32cu,0x3d4bb6bdu,0x3dd1bcaeu,0x3d63be93u,0x3e007349u,0xbcebaec1u,0xbe0cd39bu,0xbd8c6143u,0x3e237932u,0x3daa40bdu,
        0x3e6047e0u,0x3e87f118u,0x3d02f765u,0x3cb16e68u,0x3e3e6818u,0xbd8e3cd8u,0x3bb8c323u,0xbd377442u,0xbc2b22b7u,0xbe42e509u,0x3d7f4e0bu,0xbc766688u,
        0xbdf8919au,0xbcc1144cu,0x3dd7d371u,0xbe3e8a41u,0x3d9be64bu,0x3e378926u,0x3d69d820u,0xbc2a06aeu,0xbe81f7b4u,0xbdfa3056u,0x3e4a4c02u,0x3e238959u,
        0xbd71d267u,0x3d313a03u,0x3ce50062u,0xbcd20835u,0xbe052deeu,0x3d9bfa23u,0xbda77326u,0x3e0b6763u,0x3b8a6788u,0x3b004100u,0x3e005b6au,0xbb39d45bu,
        0x3d6a9cd6u,0xbc4d7bd0u,0x3db43a31u,0x3c5cf918u,0x3e0e8243u,0xbe87914au,0xbdb0aac0u,0xbd94df51u,0x3d9f729bu,0xbcb7e18bu,0x3df4c9e3u,0xbdb38bdfu,
        0xbe0b70d9u,0xbd9ae819u,0xbe221f7au,0xbe710cabu,0xbdac79cau,0xbd042625u,0x3c6e0deeu,0x3e2e7292u,0xbd57d791u,0xbe42c00au,0x3de0e45eu,0x3c21066eu,
        0x3e1cda2du,0xbe078220u,0xbc9bb017u,0x3d119a3du,0x3ca9802au,0x3e00d84bu,0xbd4305c3u,0x3de728dfu,0xbe0d5d97u,0xbd85fd4au,0xbd3ecfd2u,0xbcff62dau,
        0x3bddb998u,0x3d2c646eu,0xbdb5daf8u,0x3dd65cdbu,0x3d7e3392u,0x3e2213dbu,0xbe40f3f4u,0x3e2d2fcbu,0x3d2203f1u,0xbc967eb9u,0x3e43b248u,0xbdb5f323u,
        0x3c1c44f1u,0xbde7fb27u,0x3c86cd4fu,0x3e02b12cu,0xbd23e9c2u,0xbd840451u,0xbe55598eu,0xbe120c16u,0xbdcb0827u,0xbd15fa8bu,0x3d80e119u,0xbd858724u,
        0x3d9b475fu,0xbc2d5d55u,0xbe0d9ba5u,0x3e0ecbd5u,0xbe5a7548u,0xbd756cd5u,0x3dac76e3u,0xbd4a2f22u,0x3dbea53fu,0xbe26a169u,0x3cb41c20u,0x3cab2a3cu,
        0x3d8a5b0fu,0x3e551929u,0x3d017891u,0x3e4969e0u,0xbdf93ab2u,0x3dc7cecau,0x3da0c5feu,0x3d8da91du,0x3d1a7464u,0xbda95bfau,0xbdcae6a4u,0xbe16fe7fu,
        0xbdda9fcau,0x3d88e2e8u,0x3e4c7895u,0x3d5a5fa9u,0xbe28dab5u,0xbbe3f9bdu,0xbda5be21u,0xbdd68c4cu,0xbe0238eau,0xbd8a43eau,0x3d1735fau,0x3d956951u,
        0x3e18055du,0x3ccdcbe4u,0x3e74f3a2u,0xbda095fbu,0x3d64fe6cu,0x3d1cce0du,0x3e65ae86u,0xbddc1decu,0xbdcc2718u,0xbe112c77u,0xbc87a30du,0x3da292d0u,
        0xbbc57986u,0x3e0930f8u,0xbb473a9du,0x3e0d827fu,0x3d422578u,0xbd5b9c3du,0x3dce01e1u,0x3ddde26eu,0xbe016ffcu,0xbe48cb4cu,0xbb1e5472u,0xbd648c51u,
        0x3d39597du,0x3de2b247u,0xbd84fae1u,0x3e2a91f6u,0xbdcda0b9u,0xbdd87432u,0x3d041682u,0x3d8f99cau,0xbd966112u,0x3c230246u,0x3ca3c3e7u,0xbd4b3cc0u,
        0x3da724d1u,0xbde0f2efu,0x3cda94e5u,0xbe0d8fdau,0x3e5b468fu,0x3c0c246fu,0xbda6fa2cu,0x3d2ea7d9u,0x3c240a62u,0x3e0fb3c9u,0xbbff60ceu,0xbd2123d1u,
        0xbc180241u,0x3dbcc0d0u,0x3de4a1feu,0xbdefea1fu,0x3c8731b8u,0x3d03c776u,0x3cd9e678u,0xbd5359eeu,0xbc58d1e4u,0x3dcd71d9u,0x3dc9d215u,0xbb927038u,
        0x3d95ac6au,0x3d03ee37u,0xbd5d9380u,0x3ba73139u,0x3d7ca2dcu,0xbe3981e6u,0xbd9b1d74u,0x3cb3f1c1u,0xbd92ddebu,0x3e810f07u,0xbd9a26ccu,0xbd91f842u,
        0x3d63800fu,0x3deb2a15u,0x3cd442e1u,0xbd0b7670u,0x3db12f02u,0x3db5e59eu,0x3d65223au,0x3bec6d3bu,0x3d998758u,0xbb522a94u,0xbe1c2b62u,0x3dfa21e8u,
        0x3e37a945u,0x3dabcb46u,0xbc51f91au,0x3d800c04u,0x3e13ee11u,0x3b726e44u,0x3c98e550u,0xbdb6c1b4u,0x3d6e0a91u,0xbcd84c11u,0xbd456555u,0xbe08a8ddu,
        0xbe28b36au,0x3e1a2447u,0xbd51c68eu,0x3e2c24f4u,0xbc7c2c50u,0xbe090733u,0xbd481e3eu,0x3d112ac4u,0x3cec1e57u,0x3d565be7u,0x3dcf763fu,0xbdbad6a9u,
        0x3c3af37au,0x3dcab4bcu,0x3d199899u,0x3e360bc9u,0xbd93fc50u,0x3d7eb772u,0xbb36d8cfu,0xbbaee1b9u,0xbe15f849u,0x3dc75d0bu,0xbdc48073u,0x3cf7e3d1u,
        0xbe01e802u,0xbd0e454eu,0xbdb57ab4u,0x3d2e294fu,0xbe443502u,0x3a5fe8c6u,0xbe147670u,0x3c3ec8f1u,0xbd3177b5u,0xbe042ff8u,0x3e017d2fu,0xbcbda912u,
        0x3cc533d6u,0x3b362f24u,0xbe015ec7u,0x3cd2fafbu,0x3dcf0e9cu,0xbc52f50cu,0x3bc0f58bu,0x3cd2f749u,0x3e2cd3c0u,0x3e076a1cu,0xbc1bf65cu,0x3e457cf9u,
        0x3e6cf5f9u,0xbd11551au,0xbdb5541cu,0x3d1ae015u,0x3d08bb42u,0xbd57d1d8u,0xbe02f769u,0xbdfd703du,0x3e3ad0d2u,0x3d7a32b7u,0x3dd3f8abu,0x3d9594b4u,
        0xbca9b7d8u,0xbd30113cu,0x3df04209u,0x3d66fd6bu,0xbdefb9c2u,0x3d26f836u,0x3df35cd9u,0xbe629e66u,0xbda481ffu,0xbd2ee6d4u,0xbd63f323u,0x3dcafe79u,
        0x3c0d6c88u,0xbd57e14au,0x3c127101u,0xbde2b451u,0x3f9074ebu,0x3f7bd70cu,0x3f380fddu,0x3f872639u,0x3f9acab9u,0x3f6aea90u,0x3f3bc2f2u,0x3f84d344u,
        0x3f5f8f10u,0x3fa9ca64u,0x3f91b035u,0x3f593f42u,0x3fc6eb0au,0x3fa16a74u,0x3fa516b6u,0x3f77758cu,0x3f83f0ceu,0x3f909adcu,0x3f866dbeu,0x3f4a100bu,
        0x3f7637b8u,0x3f8c1ce4u,0x3fb4850cu,0x3f65c45eu,0x3f85a73cu,0x3f7e9e19u,0x3f08fcb8u,0x3f879ceau,0x3f81cc97u,0x3f472c90u,0x3f7fd4c8u,0x3f8fd5dcu,
        0x3f5f9a71u,0x3f4c40c4u,0x3f9fac48u,0x3f5b99fdu,0x3f96a7e5u,0x3f9b1391u,0x3f880e10u,0x3f57ba8bu,0x3f6bc6d2u,0x3f6cf496u,0x3f84664eu,0x3f844f07u,
        0x3f89a1fcu,0x3f7b5973u,0x3f83b870u,0x3f2fd727u,0x3f2a8d56u,0x3f78a760u,0x3fa65579u,0x3f7ec0c6u,0x3f906c15u,0x3f9c91dau,0x3fa44ce3u,0x3f6d4d8bu,
        0x3f4b3ef6u,0x3f8e9b3cu,0x3f5853c9u,0x3f6213c5u,0x3f885b4au,0x3f99c929u,0x3f7c9400u,0x3f505b74u,0x3f5639bcu,0x3f8f71a2u,0x3faf4a47u,0x3fa0f5efu,
        0x3f970e4eu,0x3f39a112u,0x3f75ccb7u,0x3f8e9f53u,0x3f594767u,0x3f80d346u,0x3f93b4b9u,0x3f824dbbu,0x3f36887cu,0x3f76684bu,0x3f9bae5du,0x3fa5d2d9u,
        0x3f7e3af8u,0x3f986be2u,0x3f861a43u,0x3f95ad03u,0x3fa78eb1u,0x3fac7f83u,0x3fbcccc6u,0x3fb465c3u,0x3f515784u,0x3f6e9ae8u,0x3f8f5cf9u,0x3f7baf4eu,
        0x3f2e69f8u,0x3f69424eu,0x3f75ee77u,0x3f90067cu,0x3f949c22u,0x3f8b8995u,0x3f8c3857u,0x3f9f8c09u,0x3fac496bu,0x3f5d5220u,0x3f5b5512u,0x3f929260u,
        0x3f8f1ba9u,0x3f7ec1fbu,0x3fa0d7a6u,0x3fb5f8a4u,0x3f591fd0u,0x3f82e013u,0x3f714550u,0x3f78c522u,0x3f8319a3u,0x3f766e4bu,0x3f54deb6u,0x3f53dae6u,
        0x3fad2bb3u,0x3fb081d6u,0x3f8860a6u,0x3f986a06u,0x3f525fbcu,0x3f7f0fccu,0x3f4de4beu,0x3f91d03bu,0x3f6f0c08u,0x3f90be68u,0x3f709e55u,0x3f2eddc8u,
        0x3f8ed3d1u,0x3f8921c9u,0x3f1addfau,0x3f71a2a6u,0x3f52028bu,0x3f818aa8u,0x3f7bebc9u,0x3f86aa89u,0x3f871775u,0x3f787b9cu,0x3f5d7039u,0x3f9b1e8fu,
        0x3f9b90cdu,0x3f5e705cu,0x3f62d09au,0x3f56e873u,0x3f88d550u,0x3f5f23ceu,0x3f515f84u,0x3f988ebeu,0x3f599404u,0x3f86575au,0x3f7a9b1au,0x3f7a456eu,
        0x3f874da0u,0x3f6e91b8u,0x3f59013cu,0x3fab69f8u,0x3f7a10f2u,0x3f2bca6fu,0x3f910176u,0x3f4ebeb8u,0x3f4378c0u,0x3f5e48fcu,0x3f496effu,0x3f84357bu,
        0x3fb3c21bu,0x3f7cc7d2u,0x3fb028c8u,0x3f5659e5u,0x3f8dffdeu,0x3f94ed8au,0x3f90eff4u,0x3f87b311u,0x3f896ee1u,0x3f48438au,0x3f440911u,0x3f82ab78u,
        0x3f3de718u,0x3f60e98eu,0x3f9ea7a7u,0x3f8a870bu,0x3f6c31bcu,0x3f5d85a8u,0x3fa50329u,0x3f68aedcu,0x3f850ffcu,0x3f8a43b6u,0x3fa63adfu,0x3f6cd73bu,
        0x3f93c4adu,0x3f6dd10eu,0x3fbe94cdu,0x3f710dadu,0x3f9ec040u,0x3f7e95b9u,0x3f4b23f8u,0x3f8acd04u,0x3f896fcfu,0x3f463d93u,0x3f939a03u,0x3f79e4b3u,
        0x3f6814d4u,0x3f4d8d68u,0x3f5d7ac7u,0x3f78e122u,0x3f70f5d9u,0x3f5768ceu,0x3f54eeaau,0x3f8e514cu,0x3f68df3du,0x3f93ae94u,0x3f5f3067u,0x3f8d0f3cu,
        0x3fa30d12u,0x3f6bc614u,0x3f93f2e6u,0x3f6c25d7u,0x3f833938u,0x3f8e6c75u,0x3f8739cbu,0x3f130b43u,0x3fa75812u,0x3f92c35eu,0x3f696144u,0x3f62341cu,
        0x3f1abaa2u,0x3f515392u,0x3f85c8ccu,0x3f6d9d6bu,0x3f8af344u,0x3f400ccau,0x3fb5e52du,0x3f50305du,0x3f5fcc34u,0x3f6410bdu,0x3f8a31d7u,0x3f507104u,
        0x3f9e4922u,0x3f75d733u,0x3f8229bau,0x3faa91d5u,0x3f39e434u,0x3f8e3f8au,0x3f6eb8b1u,0x3f6b9023u,0x3f95bb0eu,0x3f861c49u,0x3f93c4a6u,0x3f8f7638u,
        0x3fafc329u,0x3f903ba7u,0x3f9dd898u,0x3f78d887u,0x3f9f9a49u,0x3f85f235u,0x3f8cb5b9u,0x3f55e905u,0x3f776fa2u,0x3f768231u,0x3f3c1012u,0x3f8fdb2du,
        0x3f64542eu,0x3f824ed3u,0x3f96e214u,0x3fa77dcau,0x3f4d8193u,0x3f967a99u,0x3f95a9e2u,0x3f71e42bu,0x3f9670a0u,0x3f80b47eu,0x3f6e24c1u,0x3f383f18u,
        0x3f7b7955u,0x3f9e575eu,0x3f84f68au,0x3fa39bb6u,0x3f532306u,0x3f3278dcu,0x3f88a313u,0x3f8d83b7u,0x3f7875cau,0x3f6f4df3u,0x3f667b0au,0x3fa17453u,
        0x3f8367ecu,0x3f50c45au,0x3f8b19acu,0x3fa4f158u,0x3f5bb8b4u,0x3f6ec1a2u,0x3f8fe670u,0x3f86c98cu,0x3f7fd817u,0x3f30965cu,0x3f9226cdu,0x3f95a509u,
        0x3f93d406u,0x3f8c0824u,0x3f5add32u,0x3f9569e8u,0x3f3929e4u,0x3f83d4bdu,0x3f3c61f2u,0x3f93a7cbu,0x3f62bfe6u,0x3f7bd31cu,0x3f991c3cu,0x3f7cd74eu,
        0x3f987aabu,0x3f704becu,0x3f57af38u,0x3f665794u,0x3f90df00u,0x3f7fe3f1u,0x3f4271e2u,0x3f8fa96du,0x3f903834u,0x3f8ddb76u,0x3f308d5au,0x3f7ddba8u,
        0x3f7746cfu,0x3f94dec4u,0x3f50b350u,0x3f3eaf10u,0x3f7167feu,0x3f8312ecu,0x3f8967bcu,0x3f8f9154u,0x3f91fd87u,0x3f451be8u,0x3f4567ecu,0x3f20b459u,
        0x3f4c7a07u,0x3f8e33d1u,0x3f75c8bdu,0x3ebb006au,0x3fa18a08u,0x3f70726fu,0x3f4cf2bcu,0x3f2568eeu,0x3f8b953fu,0x3f98bb7eu,0x3f0ffb40u,0x3f9c1dcbu,
        0x3f1f8b06u,0x3f94bc3cu,0x3f2fd9b4u,0x3f8995f4u,0x3f79320du,0x3f6d79ecu,0x3f9a82edu,0x3faf5d4au,0x3f476f26u,0x3f8f7c4au,0x3f93df3du,0x3f479fccu,
        0x3f7d1805u,0x3f5bc5a4u,0x3f75af88u,0x3f8a9616u,0x3f76b6a5u,0x3f867a71u,0x3f6cbbaeu,0x3f85d9f9u,0x3f93213au,0x3f831534u,0x3f62f95bu,0x3f820961u,
        0x3f85e24fu,0x3f72619du,0x3f8aa410u,0x3f83a8afu,0x3f6b74eau,0x3f9175ecu,0x3f86e08cu,0x3f8c6cbeu,0x3f8c3f69u,0x3facb6f0u,0x3f907547u,0x3f987a61u,
        0x3f42cc99u,0x3f8ebbf6u,0x3f879f33u,0x3f87043bu,0x3f85f75bu,0x3f6d9d40u,0x3fc3b92eu,0x3f82bf39u,0x3f6dbe1fu,0x3f5aab84u,0x3f57462cu,0x3fa28795u,
        0x3f4c1f30u,0x3f98a816u,0x3f74376fu,0x3f705051u,0x3fa9f15fu,0x3f56b3c2u,0x3f7b704fu,0x3f4c11d9u,0x3f83661cu,0x3f438739u,0x3faaefc8u,0x3f921bcfu,
        0x3fa5f3c8u,0x3f889ed6u,0x3fad3ec6u,0x3f6a8a5du,0x3f808098u,0x3f91a4c8u,0x3f70e567u,0x3f959287u,0x3f60e4e6u,0x3f8d91abu,0x3f380caeu,0x3f488069u,
        0x3f8e4fd5u,0x3f40d0e2u,0x3f667381u,0x3f55693bu,0x3f792f62u,0x3f7fbc86u,0x3f9d0ec5u,0x3f8dd2dau,0x3f87ddb9u,0x3fafe4e0u,0x3f863bfau,0x3f8a6a40u,
        0x3f9c1b23u,0x3f899745u,0x3f5f6a12u,0x3fa29fc2u,0x3f90f314u,0x3f71246eu,0x3f8c220bu,0x3f594b8du,0x3f745f8fu,0x3f5e7058u,0x3f835c96u,0x3f26057bu,
        0x3f93a3e8u,0x3f4c7b24u,0x3f490d72u,0x3f99740cu,0x3f91fe0bu,0x3f6c5c6eu,0x3f63aaaau,0x3f7cff44u,0x3fa07314u,0x3f8f023cu,0x3f5f0c9eu,0x3f601b68u,
        0x3f8396a3u,0x3f81a9bdu,0x3f89fea8u,0x3f8b659au,0x3f877ac4u,0x3f623053u,0x3f73edb5u,0x3f6ac7c7u,0x3f8b77d2u,0x3f80cfb5u,0x3f7ef07au,0x3f77947bu,
        0x3f5d012eu,0x3f6f1f07u,0x3f858809u,0x3f54e9f0u,0x3f72ea44u,0x3f5e34d5u,0x3fa686c6u,0x3f89dfc2u,0x3f737f45u,0x3f77e1bbu,0x3f4dfee2u,0x3f78e06fu,
        0x3f80ade6u,0x3f6bb9d7u,0x3f6bd463u,0x3f8123a3u,0x3f9d83a7u,0x3f48ffddu,0x3ef4b0c8u,0x3f9b3ed3u,0x3f7665b8u,0x3f9a17d0u,0x3faa4394u,0x3f5eb351u,
        0x3f896b55u,0x3f7acf94u,0x3f81f6bdu,0x3f6275e7u,0x3faa90ccu,0x3f65e60au,0x3f65d37bu,0x3f8483b5u,0x3f5ef6c9u,0x3f6c107bu,0x3f866025u,0x3f90f960u,
        0x3f728e6au,0x3f3e3ae0u,0x3fb4e132u,0x3f590522u,0x3fb18482u,0x3f8f0555u,0x3f56b3edu,0x3f864affu,0x3fb42958u,0x3f988736u,0x3f6ec577u,0x3f87eb3bu,
        0xbd196402u,0xbd80b933u,0xbd94485eu,0x3da824fdu,0xbe3234e1u,0xbd67f4c9u,0x3dbd8cefu,0xbd85a8e2u,0x3d96a0e9u,0xbde66f09u,0xbcf634b4u,0x3c8cfd0bu,
        0xbd8ab49eu,0xbe14035eu,0xbd5f273du,0x3d93370bu,0x3dea8c2eu,0x3bc78e04u,0xbda02155u,0xbd80144cu,0x3c293d11u,0x3da84611u,0x3d42a1d3u,0x3cdf9b57u,
        0x3e23dc94u,0x3df454d0u,0x3db9c7d9u,0x3e17d688u,0x3d8f92deu,0xbcd52f18u,0xbd4628b8u,0x3e229da4u,0x3d5ae210u,0x3dd7e2cfu,0x3d33adf5u,0x3a3a7433u,
        0x3d9024c4u,0x3d65243du,0xbd6c5781u,0x3d8f71e5u,0xbd467567u,0x3d9cdb15u,0xbe2ab8bfu,0xbd71404bu,0x3d810856u,0xbdeef8fau,0x3da1c4f2u,0x3cd6111au,
        0x3e5c5bfeu,0xbe264664u,0xbd60dd2du,0xbdf509feu,0x3daddf77u,0xbd3d3319u,0xbd89cbafu,0x3dd3c171u,0xbe0592ddu,0x3c8e5190u,0xbd2873f5u,0xbe18129au,
        0x3c221a2au,0xbdcab74bu,0x3e51bbc5u,0x3d6010c1u,0x3e06811au,0xbdd967d1u,0xbe4fbae7u,0x3d0b0ae0u,0x3da12e96u,0xbdf249e4u,0xbd176e8du,0x3d1f0911u,
        0x3bac9e37u,0x3d8cc127u,0xbe2e50d4u,0xbd47c2c3u,0x3e1a9c88u,0x3dbf7117u,0xbe0f6099u,0xbe2f1a6du,0xbc344e0fu,0xbda0ccfdu,0x3d85d757u,0xbcd8b570u,
        0x3c5ad40bu,0xbd5371c2u,0xbdef799au,0x3d67eeadu,0x3e45327cu,0x3cdf750fu,0xbe4f7dc5u,0x3d8e44d4u,0x3d9d6a56u,0xbdacef5bu,0xbd80c733u,0x3cd77c0cu,
        0xbbd4e806u,0x3e39697bu,0x3cb75398u,0x3e11f4bau,0xbced533fu,0xbda5e1b4u,0x3cd4cfaeu,0xba5447b2u,0x3dda4343u,0xbdc914a0u,0x3d90ffdeu,0xbc1dd70du,
        0xbdcd8935u,0xbda16c75u,0x3acbb5fau,0x3c06abe1u,0xbd5e90d5u,0x3e08f346u,0x3d90366fu,0x3da0debau,0xbd2906a0u,0x3db8d5eau,0xbe3a3347u,0xbca280cbu,
        0x3e03b520u,0xbdbc4423u,0x3dd12e75u,0xbd543315u,0x3cb411cdu,0x3dfd0ce9u,0x3de04200u,0x3e05683au,0x3dc37161u,0xbd1984f7u,0xbdb16183u,0xbe1cdd0bu,
        0xbdb740bfu,0xbe2ea259u,0xbe1588abu,0x3da416e6u,0x3cccd0c6u,0x3db9a1d6u,0xbcf8c2e9u,0x3db3ae32u,0xbe37f591u,0xbd108f26u,0xbc82b5a0u,0xbc14b605u,
        0xbd81d1d7u,0xbda21f7du,0x3d5e9d9du,0x3d843fd1u,0xbddbfb86u,0xbdcbbf02u,0xbd7e2ea7u,0xbcc2d8dfu,0xbc66ea54u,0xbc438df0u,0xb9683edbu,0xbe14f4abu,
        0xbe12bbc5u,0xbd0d9366u,0x3d7483e6u,0x3da3d17du,0xbe5302b3u,0xbd5c6c4au,0x3c2f045bu,0x3e329b91u,0x3a8cfd9eu,0xbe034301u,0xbe302b14u,0xbda2d0bfu,
        0xbd461939u,0xbe16e451u,0xbc60fb5fu,0x3d279ce2u,0xbbdc1d4fu,0xbdbb815fu,0x3ddbcc82u,0xbdcf63f8u,0x3d3dac37u,0x3dc8d73du,0x3d747847u,0x3c96bd5eu,
        0xbcc3d7aeu,0xbd9fa683u,0xbdad7578u,0xbdc3dcaau,0x3d8b724du,0xbe074628u,0x3d9af86fu,0xbb1baf6cu,0xbe0c9b5cu,0x3d3d9dd8u,0x3e04c11au,0xbc68f62eu,
        0x3d86571fu,0x3ddb6437u,0xbd30f3acu,0x3d915138u,0xbd6891bcu,0x3dc01dd6u,0x3d113c98u,0xbd97a724u,0xbd82fd0du,0xbc099b23u,0xbd68a563u,0xbcdf9dc8u,
        0x3ca17432u,0x3d8eb9c7u,0x3db06f3au,0xbe357ce6u,0xbd054b61u,0xbdc3ba83u,0x3c94807bu,0x3dcddf7fu,0xbd35e26eu,0x3b881683u,0xbd1b32e9u,0xbd0d7355u,
        0xbd01508fu,0x3e15389fu,0xbe323301u,0x3e521f6fu,0xba8e41f8u,0x3c42c106u,0xbdb48f7eu,0xbe3e85e3u,0xbdcaa3ccu,0xbce3eb1bu,0x3d1a1ce5u,0xbe5b64eau,
        0xbc4af6b4u,0x3dad2548u,0x3d411ec9u,0x3e19f876u,0x3d2aa79au,0x3bee429cu,0xbe05135au,0x3d70ce92u,0x3d79d3c2u,0xbe14632eu,0x3d8adffbu,0xbdd00222u,
        0x3d7c4ea5u,0x3cc0f8c4u,0xbdd229afu,0xbc3bae92u,0x3dd270c8u,0x3cdb0dd5u,0xbd2ef2b8u,0xbbab88a2u,0xbe03830bu,0x3d54e76fu,0x3dac5919u,0x3dcc9065u,
        0x3d021125u,0x3d7cfc2eu,0x3d1b1fbdu,0xbbecbd6eu,0xbd5ffef6u,0x3c99d3ffu,0x3dbb0d3cu,0xbcb259c7u,0xbd86efd3u,0x3ce4e15eu,0xbd456befu,0xbc015975u,
        0x3db77cffu,0x3d2b34e5u,0x3e3c0646u,0x3dc485ffu,0x3db3ec20u,0x3c64771eu,0x3da227d1u,0xbd91e7afu,0xbd977781u,0x3ca7a18fu,0x3dc87fe6u,0x3e0e423bu,
        0x3e0de7ffu,0x3dc43ed6u,0x3d0127d9u,0x3e39805bu,0x3d897da7u,0x3d28c79au,0xbd443eafu,0x3dc42b58u,0xbd7deb9du,0xbdfe20b8u,0x3c54746au,0xbd5ede73u,
        0x3d54debdu,0x3db4dc09u,0x3b6b4e69u,0x3d83d1b1u,0x3b0dfae4u,0xbc9aaed9u,0x3c492badu,0x3d126c49u,0xbd4a452cu,0x3c32d527u,0xbc6e1699u,0xbcac4c37u,
        0xbcc54300u,0xbde76403u,0x3c135953u,0xbbb9685au,0x3d75b906u,0x3d04a53bu,0x3d9a8079u,0xbdc96c33u,0x3e1cf12du,0x3dbaf5a1u,0x3d418951u,0x3b1e958fu,
        0xbe06d281u,0xbd2bc611u,0x3e0bfc93u,0x3dfd063du,0xbd460270u,0x3ba28f0cu,0xbd14ffaeu,0xbe5fbde9u,0x3d2ca4c7u,0xbde34063u,0x3d832ab9u,0x3d87b4d4u,
        0x3ca7f5e4u,0x3c983994u,0xbdcb8e82u,0xbd452004u,0x3e105b9au,0xbd1eef61u,0x3d5b58cau,0x3de91a90u,0x3dee7e88u,0xbd58bc9cu,0x3df3f8f0u,0xbdb936f1u,
        0x3db2e569u,0xbd8313adu,0xbdd6b2a6u,0x3da11a0bu,0xbceaf884u,0xbe29002du,0x3dad5357u,0xbd3f0202u,0x3e0ff96bu,0x3d5bcf6fu,0x3c585d99u,0x3e086c19u,
        0xbc0192beu,0x3d668841u,0xbd44ee90u,0x3d6c688bu,0xbda003ecu,0x3e549d92u,0xbded5074u,0xbcec3102u,0x3b998c48u,0xbe050ddbu,0x3d082758u,0x3dff2491u,
        0xbd3883a6u,0xbdaf52a0u,0xbcb9d1c7u,0x3d393c57u,0x3e151148u,0xbcee18d5u,0xbdb7470cu,0x3e33896au,0x3ce83535u,0x3d7565a4u,0xbc8ec427u,0x3d523d08u,
        0x3d98be31u,0xbd5c57b6u,0xbd4e637eu,0xbdf898b2u,0xbda0516fu,0xbe0f8b6au,0xbd2aa15cu,0xbdd47347u,0xbd72661du,0xbcb24834u,0xbceb2eebu,0x3dc9d420u,
        0xbd2f9d2cu,0x3bce096eu,0xba0e3fbeu,0x3c8b3354u,0x3dd9dd56u,0xbd092eadu,0x3c80aa5du,0xbd29b78bu,0xbe8222f0u,0xbb97aac5u,0xbd74360eu,0x3db95b1du,
        0xbe7ec217u,0xbda6d5a1u,0x3d80c491u,0xbd5bb552u,0x3d900237u,0xb9442f6du,0xbd8d1d11u,0x3e0a3273u,0xbd6c5332u,0x3d23f77bu,0xbafcb8e6u,0x3de8955cu,
        0x3b70bfdfu,0xbe0b074bu,0xbde2fcc7u,0x3de49dfbu,0x3dcb45bdu,0x3d81d057u,0xbdd9da37u,0xbe2be768u,0x3c3ee98au,0x3d8f2c3fu,0x3dc2d94au,0xbde0278eu,
        0x3cd6046au,0x3e464b9au,0x3caa96f4u,0x3d4f029fu,0x3d8d156au,0x3c98fd25u,0xbc32bdb6u,0x3dbaa2e0u,0xbdc580a1u,0xbe0bc7c5u,0xbd7115c1u,0xbcdc625cu,
        0xbe6e47fbu,0x3d9d5062u,0x3d25667fu,0x3dc61561u,0xbdd7ef7cu,0x3d02c789u,0xbd28559cu,0x3d86329du,0x3c0f373eu,0x3dc04eb7u,0xbc505423u,0x3d7b5a73u,
        0x3c77a72bu,0xbe4b43b8u,0x3d4a669au,0xbe18257cu,0xbe9be256u,0x3d7e9686u,0x3d8e0ed0u,0xbce8e9cdu,0x3de8554au,0x3d7b2df6u,0xbd0a8cadu,0x3c9a84fau,
        0x3d2efd12u,0xbdeaa065u,0xb8d20a9fu,0x3d157d42u,0xbd5eb59bu,0x3d0f7c81u,0x3a5a9569u,0xbd4a88cfu,0xbe05365fu,0xbd637426u,0x3c2d7950u,0xbe109a72u,
        0x3c76dee7u,0xb840832cu,0x3d8446cau,0x3cb227ffu,0xbd02edbau,0x3e07966bu,0x3e3c9b3au,0x3d6a8365u,0x3cb84134u,0xbdc9c3d6u,0x3dba7971u,0xbe23493bu,
        0xbdb0fb04u,0xbd7c2bceu,0xbd71ec02u,0x3cb193dfu,0xbc1d76cfu,0xbd26f4f9u,0xbd6a0b2au,0x3c1d17c6u,0x3deb8bceu,0x3de51b2fu,0x3d50fa37u,0xbc4fce9eu,
        0xbd6d4bd9u,0xbca6cf20u,0xbcdcb5cau,0x3d158f00u,0x3e494e83u,0xbd446022u,0xbd359194u,0xbe1521b4u,0xbe289feau,0xbda82d7fu,0x3cdc5587u,0x3da2b3ffu,
        0xbd0e8e49u,0x3d82c4a9u,0xbce54954u,0xbb3ba6d3u,0xbdae79b2u,0x3b8d1c94u,0xbe2bfdb3u,0x3d9bb901u,0xc076f56cu,0xc0895398u,0xc091a676u,0xc07957cfu,
        0xc08a84c9u,0xc092d7a7u,0xc07358dau,0xc087854eu,0xc08fd82cu,0xc08b7305u,0xc0994be6u,0xc0a19ec4u,0xc0775dd1u,0xc08987c9u,0xc091daa7u,0xc08da23bu,
        0xc09b7b1cu,0xc0a3cdfau,0xc08354efu,0xc0912dd0u,0xc09980aeu,0xc0854088u,0xc0931969u,0xc09b6c47u,0xc054f390u,0xc070a552u,0xc080a587u,0xc07027f2u,
        0xc085ecdau,0xc08e3fb8u,0xc0805973u,0xc08e3254u,0xc0968532u,0xc075142fu,0xc08862f9u,0xc090b5d7u,0xc06f9d2cu,0xc085a777u,0xc08dfa55u,0xc07233e5u,
        0xc086f2d4u,0xc08f45b2u,0xc083d645u,0xc091af26u,0xc09a0204u,0xc0818352u,0xc08f5c33u,0xc097af11u,0xc074b816u,0xc08834ecu,0xc09087cau,0xc06cbed7u,
        0xc084384du,0xc08c8b2bu,0xc0852e14u,0xc09306f5u,0xc09b59d3u,0xc082fc0du,0xc090d4eeu,0xc09927ccu,0xc0448cf4u,0xc0603eb8u,0xc070e474u,0xc0784a74u,
        0xc089fe1bu,0xc09250f9u,0xc085c4f5u,0xc0939dd6u,0xc09bf0b4u,0xc06bf06eu,0xc083d117u,0xc08c23f5u,0xc06f27c3u,0xc0856cc2u,0xc08dbfa0u,0xc068bdd7u,
        0xc08237ccu,0xc08a8aaau,0xc0867ea9u,0xc094578au,0xc09caa68u,0xc0769115u,0xc089216cu,0xc091744au,0xc08b1fa7u,0xc098f888u,0xc0a14b66u,0xc07661f1u,
        0xc08909dau,0xc0915cb8u,0xc07c2626u,0xc08bebf4u,0xc0943ed2u,0xc0856f08u,0xc09347e9u,0xc09b9ac7u,0xc08b4e28u,0xc0992709u,0xc0a179e7u,0xc0793863u,
        0xc08a7512u,0xc092c7f0u,0xc06fe5acu,0xc085cbb7u,0xc08e1e95u,0xc081b7b0u,0xc08f9091u,0xc097e36fu,0xc0876dc6u,0xc09546a7u,0xc09d9985u,0xc08f0737u,
        0xc09ce018u,0xc0a532f6u,0xc08671edu,0xc0944aceu,0xc09c9dacu,0xc085e8aeu,0xc093c18fu,0xc09c146du,0xc082bcbbu,0xc090959cu,0xc098e87au,0xc0629e28u,
        0xc07e4feau,0xc0877ad3u,0xc08e72fdu,0xc09c4bdeu,0xc0a49ebcu,0xc084b1f5u,0xc0928ad6u,0xc09addb4u,0xc0737880u,0xc0879521u,0xc08fe7ffu,0xc070d0aeu,
        0xc0864138u,0xc08e9416u,0xc04ee260u,0xc06a9422u,0xc07b39deu,0xc023231cu,0xc03ed4deu,0xc04f7a9au,0xc0850a68u,0xc092e349u,0xc09b3627u,0xc08a52fau,
        0xc0982bdbu,0xc0a07eb9u,0xc080c0efu,0xc08e99d0u,0xc096ecaeu,0xc074eea6u,0xc0885034u,0xc090a312u,0xc08f06e3u,0xc09cdfc4u,0xc0a532a2u,0xc07ece7au,
        0xc08d401eu,0xc09592fcu,0xc083fe02u,0xc091d6e3u,0xc09a29c1u,0xc052c455u,0xc06e7617u,0xc07f1bd4u,0xc07ae824u,0xc08b4cf3u,0xc0939fd1u,0xc0868b70u,
        0xc0946451u,0xc09cb72fu,0xc0718057u,0xc086990du,0xc08eebebu,0xc0872ab8u,0xc0950399u,0xc09d5677u,0xc07a80e1u,0xc08b1951u,0xc0936c2fu,0xc071ed23u,
        0xc086cf73u,0xc08f2251u,0xc0692191u,0xc08269aau,0xc08abc88u,0xc06d824au,0xc0849a06u,0xc08cece4u,0xc079b779u,0xc08ab49eu,0xc093077cu,0xc08756e0u,
        0xc0952fc1u,0xc09d829fu,0xc06362ddu,0xc07f14a0u,0xc087dd2eu,0xc08b438cu,0xc0991c6du,0xc0a16f4bu,0xc077ecc5u,0xc089cf43u,0xc0922221u,0xc08d14d2u,
        0xc09aedb3u,0xc0a34091u,0xc081380cu,0xc08f10edu,0xc09763cbu,0xc083b729u,0xc091900au,0xc099e2e8u,0xc085a5b8u,0xc0937e99u,0xc09bd177u,0xc0654f14u,
        0xc080806cu,0xc088d34au,0xc081f3dcu,0xc08fccbdu,0xc0981f9bu,0xc05d883eu,0xc0793a01u,0xc084efdeu,0xc0799949u,0xc08aa586u,0xc092f864u,0xc080982cu,
        0xc08e710du,0xc096c3ebu,0xc06ee3d6u,0xc0854accu,0xc08d9daau,0xc0736717u,0xc0878c6cu,0xc08fdf4au,0xc06beb7du,0xc083cea0u,0xc08c217eu,0xc05e3b37u,
        0xc079ecf9u,0xc085495au,0xc06a88bcu,0xc0831d3fu,0xc08b701du,0xc0782fbfu,0xc089f0c0u,0xc092439eu,0xc0579c87u,0xc0734e4au,0xc081fa03u,0xc0679289u,
        0xc081a225u,0xc089f503u,0xc08161a8u,0xc08f3a89u,0xc0978d67u,0xc04c1f6eu,0xc067d12fu,0xc07876ebu,0xc05dbdbdu,0xc0796f7fu,0xc0850a9eu,0xc08214edu,
        0xc08fedceu,0xc09840acu,0xc08736c9u,0xc0950faau,0xc09d6288u,0xc0511f31u,0xc06cd0f3u,0xc07d76afu,0xc08cfc50u,0xc09ad531u,0xc0a3280fu,0xc0499411u,
        0xc06545d3u,0xc075eb8fu,0xc06b19bcu,0xc08365bfu,0xc08bb89du,0xc0860c0eu,0xc093e4efu,0xc09c37cdu,0xc08d1d9bu,0xc09af67cu,0xc0a3495au,0xc084670au,
        0xc0923febu,0xc09a92c9u,0xc0643627u,0xc07fe7e9u,0xc08846d3u,0xc07dd645u,0xc08cc403u,0xc09516e1u,0xc0870a0eu,0xc094e2efu,0xc09d35cdu,0xc08945b9u,
        0xc0971e9au,0xc09f7178u,0xc08777f0u,0xc09550d2u,0xc09da3b0u,0xc082bb76u,0xc0909457u,0xc098e735u,0xc0747867u,0xc0881514u,0xc09067f2u,0xc03c984du,
        0xc0584a0fu,0xc068efcbu,0xc0885075u,0xc0962956u,0xc09e7c34u,0xc0866b97u,0xc0944478u,0xc09c9756u,0xc081d5c5u,0xc08faea6u,0xc0980184u,0xc081db59u,
        0xc08fb439u,0xc0980717u,0xc0173092u,0xc032e254u,0xc0438810u,0xbffd121eu,0xc01a3ad1u,0xc02ae08du,0xc0891c7du,0xc096f55eu,0xc09f483cu,0xc08a989bu,
        0xc098717cu,0xc0a0c45au,0xc06d0165u,0xc0845994u,0xc08cac72u,0xc057e0e4u,0xc07392a6u,0xc0821c31u,0xc08d3d9fu,0xc09b1680u,0xc0a3695eu,0xc07f1df5u,
        0xc08d67dbu,0xc095bab9u,0xc07c9c8eu,0xc08c2728u,0xc0947a06u,0xc0222594u,0xc03dd756u,0xc04e7d13u,0xc0756883u,0xc0888d22u,0xc090e000u,0xc08c28f7u,
        0xc09a01d8u,0xc0a254b6u,0xc048e458u,0xc064961au,0xc0753bd6u,0xc08b9e70u,0xc0997751u,0xc0a1ca2fu,0xc0740069u,0xc087d916u,0xc0902bf4u,0xc0889621u,
        0xc0966f02u,0xc09ec1e0u,0xc07b5260u,0xc08b8211u,0xc093d4efu,0xc0803b86u,0xc08e1467u,0xc0966745u,0xc07bb7abu,0xc08bb4b7u,0xc0940795u,0xc08856f9u,
        0xc0962fdau,0xc09e82b8u,0xc065630fu,0xc0808a69u,0xc088dd47u,0xc08c43a5u,0xc09a1c86u,0xc0a26f64u,0xc079ecf7u,0xc08acf5cu,0xc093223au,0xc08e14ebu,
        0xc09bedccu,0xc0a440aau,0xc0823825u,0xc0901106u,0xc09863e4u,0xc084b742u,0xc0929023u,0xc09ae301u,0xc086a5d1u,0xc0947eb2u,0xc09cd190u,0xc0674f46u,
        0xc0818085u,0xc089d363u,0xc082f3f5u,0xc090ccd6u,0xc0991fb4u,0xc05f8870u,0xc07b3a33u,0xc085eff7u,0xc07b997bu,0xc08ba59eu,0xc093f87cu,0xc0819845u,
        0xc08f7126u,0xc097c404u,0xc070e408u,0xc0864ae5u,0xc08e9dc3u,0xc0756749u,0xc0888c85u,0xc090df63u,0xc06debafu,0xc084ceb9u,0xc08d2197u,0xc0603b69u,
        0xc07bed2bu,0xc0864973u,0xc06c88eeu,0xc0841d58u,0xc08c7036u,0xc07a2ff1u,0xc08af0d9u,0xc09343b7u,0xc0599cb9u,0xc0754e7cu,0xc082fa1cu,0xc06992bbu,
        0xc082a23eu,0xc08af51cu,0xc08261c1u,0xc0903aa2u,0xc0988d80u,0xc04e1fa0u,0xc069d161u,0xc07a771du,0xc05fbdefu,0xc07b6fb1u,0xc0860ab7u,0xc0831506u,
        0xc090ede7u,0xc09940c5u,0xc08836e2u,0xc0960fc3u,0xc09e62a1u,0xc0531f63u,0xc06ed125u,0xc07f76e1u,0xc08dfc69u,0xc09bd54au,0xc0a42828u,0xc04b9443u,
        0xc0674605u,0xc077ebc1u,0xc06d19eeu,0xc08465d8u,0xc08cb8b6u,0xc0870c27u,0xc094e508u,0xc09d37e6u,0xc08e1db4u,0xc09bf695u,0xc0a44973u,0xc0856723u,
        0xc0934004u,0xc09b92e2u,0xc0663659u,0xc080f40eu,0xc08946ecu,0xc07fd676u,0xc08dc41cu,0xc09616fau,0xc0880a27u,0xc095e308u,0xc09e35e6u,0xc08a45d2u,
        0xc0981eb3u,0xc0a07191u,0xc088780au,0xc09650eau,0xc09ea3c8u,0xc083bb8fu,0xc0919470u,0xc099e74eu,0xc0767899u,0xc089152du,0xc091680bu,0xc03e987fu,
        0xc05a4a41u,0xc06aeffdu,0xc089508eu,0xc097296fu,0xc09f7c4du,0xc0876bb0u,0xc0954491u,0xc09d976fu,0xc082d5deu,0xc090aebfu,0xc099019du,0xc082db71u,
        0xc090b452u,0xc0990730u,0xc01930c4u,0xc034e286u,0xc0458842u,0xc0008941u,0xc01c3b03u,0xc02ce0bfu,0xc08a1c96u,0xc097f577u,0xc0a04855u,0xc08b98b4u,
        0xc0997195u,0xc0a1c473u,0xc06f0197u,0xc08559adu,0xc08dac8bu,0xc059e116u,0xc07592d8u,0xc0831c4au,0xc08e3db8u,0xc09c1699u,0xc0a46977u,0xc0808f13u,
        0xc08e67f4u,0xc096bad2u,0xc07e9cc0u,0xc08d2741u,0xc0957a1fu,0xc02425c6u,0xc03fd788u,0xc0507d45u,0xc07768b5u,0xc0898d3bu,0xc091e019u,0xc08d2910u,
        0xc09b01f1u,0xc0a354cfu,0xc04ae48au,0xc066964cu,0xc0773c08u,0xc08c9e89u,0xc09a776au,0xc0a2ca48u,0xc076009bu,0xc088d92fu,0xc0912c0du,0xc089963au,
        0xc0976f1bu,0xc09fc1f9u,0xc07d5292u,0xc08c822au,0xc094d508u,0xc0813b9fu,0xc08f1480u,0xc097675eu,0xc06f7819u,0xc08594eeu,0xc08de7ccu,0xc0823730u,
        0xc0901011u,0xc09862efu,0xc059237du,0xc074d540u,0xc082bd7eu,0xc08623dcu,0xc093fcbdu,0xc09c4f9bu,0xc06dad65u,0xc084af93u,0xc08d0271u,0xc087f522u,
        0xc095ce03u,0xc09e20e1u,0xc07830b8u,0xc089f13du,0xc092441bu,0xc07d2ef2u,0xc08c705au,0xc094c338u,0xc0808608u,0xc08e5ee9u,0xc096b1c7u,0xc05b0fb4u,
        0xc076c178u,0xc083b39au,0xc079a858u,0xc08aad0du,0xc092ffebu,0xc05348deu,0xc06efaa1u,0xc07fa05du,0xc06f59e9u,0xc08585d6u,0xc08dd8b4u,0xc076f0f8u,
        0xc089515du,0xc091a43bu,0xc064a476u,0xc0802b1cu,0xc0887dfau,0xc06927b7u,0xc0826cbcu,0xc08abf9au,0xc061ac1du,0xc07d5ddfu,0xc08701ceu,0xc053fbd7u,
        0xc06fad99u,0xc08029aau,0xc060495cu,0xc07bfb1eu,0xc086506du,0xc06df05fu,0xc084d110u,0xc08d23eeu,0xc04d5d27u,0xc0690ee9u,0xc079b4a6u,0xc05d5329u,
        0xc07904ebu,0xc084d553u,0xc07883efu,0xc08a1ad9u,0xc0926db7u,0xc041e00eu,0xc05d91d0u,0xc06e378bu,0xc0537e5du,0xc06f301fu,0xc07fd5dbu,0xc079ea7au,
        0xc08ace1eu,0xc09320fcu,0xc082171au,0xc08feffau,0xc09842d8u,0xc046dfd1u,0xc0629193u,0xc073374fu,0xc087dca0u,0xc095b581u,0xc09e085fu,0xc03f54b1u,
        0xc05b0673u,0xc06bac2fu,0xc060da5cu,0xc07c8c1eu,0xc08698edu,0xc080ec5eu,0xc08ec53fu,0xc097181du,0xc087fdebu,0xc095d6ccu,0xc09e29aau,0xc07e8eb4u,
        0xc08d203bu,0xc0957319u,0xc059f6c7u,0xc075a889u,0xc0832723u,0xc07396e5u,0xc087a453u,0xc08ff731u,0xc081ea5eu,0xc08fc33fu,0xc098161du,0xc0842609u,
        0xc091feeau,0xc09a51c8u,0xc0825840u,0xc0903122u,0xc0988400u,0xc07b378au,0xc08b74a7u,0xc093c785u,0xc06a3907u,0xc082f564u,0xc08b4842u,0xc03258edu,
        0xc04e0aafu,0xc05eb06bu,0xc08330c5u,0xc09109a6u,0xc0995c84u,0xc0814be7u,0xc08f24c8u,0xc09777a6u,0xc0796c29u,0xc08a8ef6u,0xc092e1d4u,0xc0797752u,
        0xc08a9489u,0xc092e767u,0xc00cf132u,0xc028a2f4u,0xc03948b0u,0xbfe8935eu,0xc00ffb71u,0xc020a12du,0xc083fccdu,0xc091d5aeu,0xc09a288cu,0xc08578ebu,
        0xc09351ccu,0xc09ba4aau,0xc062c205u,0xc07e73c8u,0xc0878cc2u,0xc04da184u,0xc0695346u,0xc079f902u,0xc0881defu,0xc095f6d0u,0xc09e49aeu,0xc074de95u,
        0xc088482bu,0xc0909b09u,0xc0725d2du,0xc0870778u,0xc08f5a56u,0xc017e634u,0xc03397f6u,0xc0443db2u,0xc06b2923u,0xc0836d72u,0xc08bc050u,0xc0870947u,
        0xc094e228u,0xc09d3506u,0xc03ea4f8u,0xc05a56bau,0xc06afc76u,0xc0867ec0u,0xc09457a1u,0xc09caa7fu,0xc069c109u,0xc082b966u,0xc08b0c44u,0xc0837671u,
        0xc0914f52u,0xc099a230u,0xc0711300u,0xc0866261u,0xc08eb53fu,0xc07637acu,0xc088f4b7u,0xc0914795u,0xc081a35fu,0xc08f7c40u,0xc097cf1eu,0xc08c1e82u,
        0xc099f763u,0xc0a24a41u,0xc06cf221u,0xc08451f2u,0xc08ca4d0u,0xc0900b2eu,0xc09de40fu,0xc0a636edu,0xc080be04u,0xc08e96e5u,0xc096e9c3u,0xc091dc74u,
        0xc09fb555u,0xc0a80833u,0xc085ffaeu,0xc093d88fu,0xc09c2b6du,0xc0887ecbu,0xc09657acu,0xc09eaa8au,0xc08a6d5au,0xc098463bu,0xc0a09919u,0xc06ede58u,
        0xc085480eu,0xc08d9aecu,0xc086bb7eu,0xc094945fu,0xc09ce73du,0xc0671782u,0xc08164a2u,0xc089b780u,0xc0819446u,0xc08f6d28u,0xc097c006u,0xc0855fceu,
        0xc09338afu,0xc09b8b8du,0xc078731au,0xc08a126eu,0xc092654cu,0xc07cf65bu,0xc08c540eu,0xc094a6ecu,0xc0757ac1u,0xc0889642u,0xc090e920u,0xc067ca7bu,
        0xc081be1eu,0xc08a10fcu,0xc0741800u,0xc087e4e1u,0xc09037bfu,0xc080df81u,0xc08eb862u,0xc0970b40u,0xc0612bcbu,0xc07cdd8eu,0xc086c1a5u,0xc07121cdu,
        0xc08669c7u,0xc08ebca5u,0xc086294au,0xc094022bu,0xc09c5509u,0xc055aeb2u,0xc0716073u,0xc0810318u,0xc0674d01u,0xc0817f62u,0xc089d240u,0xc086dc8fu,
        0xc094b570u,0xc09d084eu,0xc08bfe6bu,0xc099d74cu,0xc0a22a2au,0xc05aae75u,0xc0766037u,0xc08382f9u,0xc091c3f2u,0xc09f9cd3u,0xc0a7efb1u,0xc0532355u,
        0xc06ed517u,0xc07f7ad3u,0xc074a900u,0xc0882d61u,0xc090803fu,0xc08ad3b0u,0xc098ac91u,0xc0a0ff6fu,0xc091e53du,0xc09fbe1eu,0xc0a810fcu,0xc0892eacu,
        0xc097078du,0xc09f5a6bu,0xc06dc56bu,0xc084bb97u,0xc08d0e75u,0xc083b2c4u,0xc0918ba5u,0xc099de83u,0xc08bd1b0u,0xc099aa91u,0xc0a1fd6fu,0xc08e0d5bu,
        0xc09be63cu,0xc0a4391au,0xc08c3f92u,0xc09a1874u,0xc0a26b52u,0xc0878318u,0xc0955bf9u,0xc09daed7u,0xc07e07abu,0xc08cdcb6u,0xc0952f94u,0xc0462791u,
        0xc061d953u,0xc0727f0fu,0xc08d1817u,0xc09af0f8u,0xc0a343d6u,0xc08b3339u,0xc0990c1au,0xc0a15ef8u,0xc0869d67u,0xc0947648u,0xc09cc926u,0xc086a2fau,
        0xc0947bdbu,0xc09cceb9u,0xc020bfd6u,0xc03c7198u,0xc04d1754u,0xc0081853u,0xc023ca15u,0xc0346fd1u,0xc08de41fu,0xc09bbd00u,0xc0a40fdeu,0xc08f603du,
        0xc09d391eu,0xc0a58bfcu,0xc07690aau,0xc0892136u,0xc0917414u,0xc0617028u,0xc07d21eau,0xc086e3d3u,0xc0920541u,0xc09fde22u,0xc0a83100u,0xc084569cu,
        0xc0922f7du,0xc09a825bu,0xc08315e9u,0xc090eecau,0xc09941a8u,0xc02bb4d8u,0xc047669au,0xc0580c57u,0xc07ef7c7u,0xc08d54c4u,0xc095a7a2u,0xc090f099u,
        0xc09ec97au,0xc0a71c58u,0xc052739cu,0xc06e255eu,0xc07ecb1au,0xc0906612u,0xc09e3ef3u,0xc0a691d1u,0xc07d8fadu,0xc08ca0b8u,0xc094f396u,0xc08d5dc3u,
        0xc09b36a4u,0xc0a38982u,0xc08270d2u,0xc09049b3u,0xc0989c91u,0xc0850328u,0xc092dc09u,0xc09b2ee7u,0xc07f0c7fu,0xc08d5f21u,0xc095b1ffu,0xc08a0163u,
        0xc097da44u,0xc0a02d22u,0xc068b7e3u,0xc08234d3u,0xc08a87b1u,0xc08dee0fu,0xc09bc6f0u,0xc0a419ceu,0xc07d41cbu,0xc08c79c6u,0xc094cca4u,0xc08fbf55u,
        0xc09d9836u,0xc0a5eb14u,0xc083e28fu,0xc091bb70u,0xc09a0e4eu,0xc08661acu,0xc0943a8du,0xc09c8d6bu,0xc088503bu,0xc096291cu,0xc09e7bfau,0xc06aa41au,
        0xc0832aefu,0xc08b7dcdu,0xc0849e5fu,0xc0927740u,0xc09aca1eu,0xc062dd44u,0xc07e8f07u,0xc0879a61u,0xc07eee4fu,0xc08d5008u,0xc095a2e6u,0xc08342afu,
        0xc0911b90u,0xc0996e6eu,0xc07438dcu,0xc087f54fu,0xc090482du,0xc078bc1du,0xc08a36efu,0xc09289cdu,0xc0714083u,0xc0867923u,0xc08ecc01u,0xc063903du,
        0xc07f41ffu,0xc087f3ddu,0xc06fddc2u,0xc085c7c2u,0xc08e1aa0u,0xc07d84c5u,0xc08c9b43u,0xc094ee21u,0xc05cf18du,0xc078a350u,0xc084a486u,0xc06ce78fu,
        0xc0844ca8u,0xc08c9f86u,0xc0840c2bu,0xc091e50cu,0xc09a37eau,0xc0517474u,0xc06d2635u,0xc07dcbf1u,0xc06312c3u,0xc07ec485u,0xc087b521u,0xc084bf70u,
        0xc0929851u,0xc09aeb2fu,0xc089e14cu,0xc097ba2du,0xc0a00d0bu,0xc0567437u,0xc07225f9u,0xc08165dau,0xc08fa6d3u,0xc09d7fb4u,0xc0a5d292u,0xc04ee917u,
        0xc06a9ad9u,0xc07b4095u,0xc0706ec2u,0xc0861042u,0xc08e6320u,0xc088b691u,0xc0968f72u,0xc09ee250u,0xc08fc81eu,0xc09da0ffu,0xc0a5f3ddu,0xc087118du,
        0xc094ea6eu,0xc09d3d4cu,0xc0698b2du,0xc0829e78u,0xc08af156u,0xc08195a5u,0xc08f6e86u,0xc097c164u,0xc089b491u,0xc0978d72u,0xc09fe050u,0xc08bf03cu,
        0xc099c91du,0xc0a21bfbu,0xc08a2274u,0xc097fb54u,0xc0a04e32u,0xc08565f9u,0xc0933edau,0xc09b91b8u,0xc079cd6du,0xc08abf97u,0xc0931275u,0xc041ed53u,
        0xc05d9f15u,0xc06e44d1u,0xc08afaf8u,0xc098d3d9u,0xc0a126b7u,0xc089161au,0xc096eefbu,0xc09f41d9u,0xc0848048u,0xc0925929u,0xc09aac07u,0xc08485dbu,
        0xc0925ebcu,0xc09ab19au,0xc01c8598u,0xc038375au,0xc048dd16u,0xc003de15u,0xc01f8fd7u,0xc0303593u,0xc08bc700u,0xc0999fe1u,0xc0a1f2bfu,0xc08d431eu,
        0xc09b1bffu,0xc0a36eddu,0xc072566bu,0xc0870417u,0xc08f56f5u,0xc05d35eau,0xc078e7acu,0xc084c6b4u,0xc08fe822u,0xc09dc103u,0xc0a613e1u,0xc082397du,
        0xc090125eu,0xc098653cu,0xc080f8cau,0xc08ed1abu,0xc0972489u,0xc0277a9au,0xc0432c5cu,0xc053d219u,0xc07abd89u,0xc08b37a5u,0xc0938a83u,0xc08ed37au,
        0xc09cac5bu,0xc0a4ff39u,0xc04e395eu,0xc069eb20u,0xc07a90dcu,0xc08e48f3u,0xc09c21d4u,0xc0a474b2u,0xc079556fu,0xc08a8399u,0xc092d677u,0xc08b40a4u,
        0xc0991985u,0xc0a16c63u,0xc08053b3u,0xc08e2c94u,0xc0967f72u,0xc082e609u,0xc090beeau,0xc09911c8u,0xc07f0c7fu,0xc08d5f21u,0xc095b1ffu,0xc08a0163u,
        0xc097da44u,0xc0a02d22u,0xc068b7e3u,0xc08234d3u,0xc08a87b1u,0xc08dee0fu,0xc09bc6f0u,0xc0a419ceu,0xc07d41cbu,0xc08c79c6u,0xc094cca4u,0xc08fbf55u,
        0xc09d9836u,0xc0a5eb14u,0xc083e28fu,0xc091bb70u,0xc09a0e4eu,0xc08661acu,0xc0943a8du,0xc09c8d6bu,0xc088503bu,0xc096291cu,0xc09e7bfau,0xc06aa41au,
        0xc0832aefu,0xc08b7dcdu,0xc0849e5fu,0xc0927740u,0xc09aca1eu,0xc062dd44u,0xc07e8f07u,0xc0879a61u,0xc07eee4fu,0xc08d5008u,0xc095a2e6u,0xc08342afu,
        0xc0911b90u,0xc0996e6eu,0xc07438dcu,0xc087f54fu,0xc090482du,0xc078bc1du,0xc08a36efu,0xc09289cdu,0xc0714083u,0xc0867923u,0xc08ecc01u,0xc063903du,
        0xc07f41ffu,0xc087f3ddu,0xc06fddc2u,0xc085c7c2u,0xc08e1aa0u,0xc07d84c5u,0xc08c9b43u,0xc094ee21u,0xc05cf18du,0xc078a350u,0xc084a486u,0xc06ce78fu,
        0xc0844ca8u,0xc08c9f86u,0xc0840c2bu,0xc091e50cu,0xc09a37eau,0xc0517474u,0xc06d2635u,0xc07dcbf1u,0xc06312c3u,0xc07ec485u,0xc087b521u,0xc084bf70u,
        0xc0929851u,0xc09aeb2fu,0xc089e14cu,0xc097ba2du,0xc0a00d0bu,0xc0567437u,0xc07225f9u,0xc08165dau,0xc08fa6d3u,0xc09d7fb4u,0xc0a5d292u,0xc04ee917u,
        0xc06a9ad9u,0xc07b4095u,0xc0706ec2u,0xc0861042u,0xc08e6320u,0xc088b691u,0xc0968f72u,0xc09ee250u,0xc08fc81eu,0xc09da0ffu,0xc0a5f3ddu,0xc087118du,
        0xc094ea6eu,0xc09d3d4cu,0xc0698b2du,0xc0829e78u,0xc08af156u,0xc08195a5u,0xc08f6e86u,0xc097c164u,0xc089b491u,0xc0978d72u,0xc09fe050u,0xc08bf03cu,
        0xc099c91du,0xc0a21bfbu,0xc08a2274u,0xc097fb54u,0xc0a04e32u,0xc08565f9u,0xc0933edau,0xc09b91b8u,0xc079cd6du,0xc08abf97u,0xc0931275u,0xc041ed53u,
        0xc05d9f15u,0xc06e44d1u,0xc08afaf8u,0xc098d3d9u,0xc0a126b7u,0xc089161au,0xc096eefbu,0xc09f41d9u,0xc0848048u,0xc0925929u,0xc09aac07u,0xc08485dbu,
        0xc0925ebcu,0xc09ab19au,0xc01c8598u,0xc038375au,0xc048dd16u,0xc003de15u,0xc01f8fd7u,0xc0303593u,0xc08bc700u,0xc0999fe1u,0xc0a1f2bfu,0xc08d431eu,
        0xc09b1bffu,0xc0a36eddu,0xc072566bu,0xc0870417u,0xc08f56f5u,0xc05d35eau,0xc078e7acu,0xc084c6b4u,0xc08fe822u,0xc09dc103u,0xc0a613e1u,0xc082397du,
        0xc090125eu,0xc098653cu,0xc080f8cau,0xc08ed1abu,0xc0972489u,0xc0277a9au,0xc0432c5cu,0xc053d219u,0xc07abd89u,0xc08b37a5u,0xc0938a83u,0xc08ed37au,
        0xc09cac5bu,0xc0a4ff39u,0xc04e395eu,0xc069eb20u,0xc07a90dcu,0xc08e48f3u,0xc09c21d4u,0xc0a474b2u,0xc079556fu,0xc08a8399u,0xc092d677u,0xc08b40a4u,
        0xc0991985u,0xc0a16c63u,0xc08053b3u,0xc08e2c94u,0xc0967f72u,0xc082e609u,0xc090beeau,0xc09911c8u,0xc07f0c7fu,0xc08d5f21u,0xc095b1ffu,0xc08a0163u,
        0xc097da44u,0xc0a02d22u,0xc068b7e3u,0xc08234d3u,0xc08a87b1u,0xc08dee0fu,0xc09bc6f0u,0xc0a419ceu,0xc07d41cbu,0xc08c79c6u,0xc094cca4u,0xc08fbf55u,
        0xc09d9836u,0xc0a5eb14u,0xc083e28fu,0xc091bb70u,0xc09a0e4eu,0xc08661acu,0xc0943a8du,0xc09c8d6bu,0xc088503bu,0xc096291cu,0xc09e7bfau,0xc06aa41au,
        0xc0832aefu,0xc08b7dcdu,0xc0849e5fu,0xc0927740u,0xc09aca1eu,0xc062dd44u,0xc07e8f07u,0xc0879a61u,0xc07eee4fu,0xc08d5008u,0xc095a2e6u,0xc08342afu,
        0xc0911b90u,0xc0996e6eu,0xc07438dcu,0xc087f54fu,0xc090482du,0xc078bc1du,0xc08a36efu,0xc09289cdu,0xc0714083u,0xc0867923u,0xc08ecc01u,0xc063903du,
        0xc07f41ffu,0xc087f3ddu,0xc06fddc2u,0xc085c7c2u,0xc08e1aa0u,0xc07d84c5u,0xc08c9b43u,0xc094ee21u,0xc05cf18du,0xc078a350u,0xc084a486u,0xc06ce78fu,
        0xc0844ca8u,0xc08c9f86u,0xc0840c2bu,0xc091e50cu,0xc09a37eau,0xc0517474u,0xc06d2635u,0xc07dcbf1u,0xc06312c3u,0xc07ec485u,0xc087b521u,0xc084bf70u,
        0xc0929851u,0xc09aeb2fu,0xc089e14cu,0xc097ba2du,0xc0a00d0bu,0xc0567437u,0xc07225f9u,0xc08165dau,0xc08fa6d3u,0xc09d7fb4u,0xc0a5d292u,0xc04ee917u,
        0xc06a9ad9u,0xc07b4095u,0xc0706ec2u,0xc0861042u,0xc08e6320u,0xc088b691u,0xc0968f72u,0xc09ee250u,0xc08fc81eu,0xc09da0ffu,0xc0a5f3ddu,0xc087118du,
        0xc094ea6eu,0xc09d3d4cu,0xc0698b2du,0xc0829e78u,0xc08af156u,0xc08195a5u,0xc08f6e86u,0xc097c164u,0xc089b491u,0xc0978d72u,0xc09fe050u,0xc08bf03cu,
        0xc099c91du,0xc0a21bfbu,0xc08a2274u,0xc097fb54u,0xc0a04e32u,0xc08565f9u,0xc0933edau,0xc09b91b8u,0xc079cd6du,0xc08abf97u,0xc0931275u,0xc041ed53u,
        0xc05d9f15u,0xc06e44d1u,0xc08afaf8u,0xc098d3d9u,0xc0a126b7u,0xc089161au,0xc096eefbu,0xc09f41d9u,0xc0848048u,0xc0925929u,0xc09aac07u,0xc08485dbu,
        0xc0925ebcu,0xc09ab19au,0xc01c8598u,0xc038375au,0xc048dd16u,0xc003de15u,0xc01f8fd7u,0xc0303593u,0xc08bc700u,0xc0999fe1u,0xc0a1f2bfu,0xc08d431eu,
        0xc09b1bffu,0xc0a36eddu,0xc072566bu,0xc0870417u,0xc08f56f5u,0xc05d35eau,0xc078e7acu,0xc084c6b4u,0xc08fe822u,0xc09dc103u,0xc0a613e1u,0xc082397du,
        0xc090125eu,0xc098653cu,0xc080f8cau,0xc08ed1abu,0xc0972489u,0xc0277a9au,0xc0432c5cu,0xc053d219u,0xc07abd89u,0xc08b37a5u,0xc0938a83u,0xc08ed37au,
        0xc09cac5bu,0xc0a4ff39u,0xc04e395eu,0xc069eb20u,0xc07a90dcu,0xc08e48f3u,0xc09c21d4u,0xc0a474b2u,0xc079556fu,0xc08a8399u,0xc092d677u,0xc08b40a4u,
        0xc0991985u,0xc0a16c63u,0xc08053b3u,0xc08e2c94u,0xc0967f72u,0xc082e609u,0xc090beeau,0xc09911c8u,0xc07f0c7fu,0xc08d5f21u,0xc095b1ffu,0xc08a0163u,
        0xc097da44u,0xc0a02d22u,0xc068b7e3u,0xc08234d3u,0xc08a87b1u,0xc08dee0fu,0xc09bc6f0u,0xc0a419ceu,0xc07d41cbu,0xc08c79c6u,0xc094cca4u,0xc08fbf55u,
        0xc09d9836u,0xc0a5eb14u,0xc083e28fu,0xc091bb70u,0xc09a0e4eu,0xc08661acu,0xc0943a8du,0xc09c8d6bu,0xc088503bu,0xc096291cu,0xc09e7bfau,0xc06aa41au,
        0xc0832aefu,0xc08b7dcdu,0xc0849e5fu,0xc0927740u,0xc09aca1eu,0xc062dd44u,0xc07e8f07u,0xc0879a61u,0xc07eee4fu,0xc08d5008u,0xc095a2e6u,0xc08342afu,
        0xc0911b90u,0xc0996e6eu,0xc07438dcu,0xc087f54fu,0xc090482du,0xc078bc1du,0xc08a36efu,0xc09289cdu,0xc0714083u,0xc0867923u,0xc08ecc01u,0xc063903du,
        0xc07f41ffu,0xc087f3ddu,0xc06fddc2u,0xc085c7c2u,0xc08e1aa0u,0xc07d84c5u,0xc08c9b43u,0xc094ee21u,0xc05cf18du,0xc078a350u,0xc084a486u,0xc06ce78fu,
        0xc0844ca8u,0xc08c9f86u,0xc0840c2bu,0xc091e50cu,0xc09a37eau,0xc0517474u,0xc06d2635u,0xc07dcbf1u,0xc06312c3u,0xc07ec485u,0xc087b521u,0xc084bf70u,
        0xc0929851u,0xc09aeb2fu,0xc089e14cu,0xc097ba2du,0xc0a00d0bu,0xc0567437u,0xc07225f9u,0xc08165dau,0xc08fa6d3u,0xc09d7fb4u,0xc0a5d292u,0xc04ee917u,
        0xc06a9ad9u,0xc07b4095u,0xc0706ec2u,0xc0861042u,0xc08e6320u,0xc088b691u,0xc0968f72u,0xc09ee250u,0xc08fc81eu,0xc09da0ffu,0xc0a5f3ddu,0xc087118du,
        0xc094ea6eu,0xc09d3d4cu,0xc0698b2du,0xc0829e78u,0xc08af156u,0xc08195a5u,0xc08f6e86u,0xc097c164u,0xc089b491u,0xc0978d72u,0xc09fe050u,0xc08bf03cu,
        0xc099c91du,0xc0a21bfbu,0xc08a2274u,0xc097fb54u,0xc0a04e32u,0xc08565f9u,0xc0933edau,0xc09b91b8u,0xc079cd6du,0xc08abf97u,0xc0931275u,0xc041ed53u,
        0xc05d9f15u,0xc06e44d1u,0xc08afaf8u,0xc098d3d9u,0xc0a126b7u,0xc089161au,0xc096eefbu,0xc09f41d9u,0xc0848048u,0xc0925929u,0xc09aac07u,0xc08485dbu,
        0xc0925ebcu,0xc09ab19au,0xc01c8598u,0xc038375au,0xc048dd16u,0xc003de15u,0xc01f8fd7u,0xc0303593u,0xc08bc700u,0xc0999fe1u,0xc0a1f2bfu,0xc08d431eu,
        0xc09b1bffu,0xc0a36eddu,0xc072566bu,0xc0870417u,0xc08f56f5u,0xc05d35eau,0xc078e7acu,0xc084c6b4u,0xc08fe822u,0xc09dc103u,0xc0a613e1u,0xc082397du,
        0xc090125eu,0xc098653cu,0xc080f8cau,0xc08ed1abu,0xc0972489u,0xc0277a9au,0xc0432c5cu,0xc053d219u,0xc07abd89u,0xc08b37a5u,0xc0938a83u,0xc08ed37au,
        0xc09cac5bu,0xc0a4ff39u,0xc04e395eu,0xc069eb20u,0xc07a90dcu,0xc08e48f3u,0xc09c21d4u,0xc0a474b2u,0xc079556fu,0xc08a8399u,0xc092d677u,0xc08b40a4u,
        0xc0991985u,0xc0a16c63u,0xc08053b3u,0xc08e2c94u,0xc0967f72u,0xc082e609u,0xc090beeau,0xc09911c8u,0xc07f0c7fu,0xc08d5f21u,0xc095b1ffu,0xc08a0163u,
        0xc097da44u,0xc0a02d22u,0xc068b7e3u,0xc08234d3u,0xc08a87b1u,0xc08dee0fu,0xc09bc6f0u,0xc0a419ceu,0xc07d41cbu,0xc08c79c6u,0xc094cca4u,0xc08fbf55u,
        0xc09d9836u,0xc0a5eb14u,0xc083e28fu,0xc091bb70u,0xc09a0e4eu,0xc08661acu,0xc0943a8du,0xc09c8d6bu,0xc088503bu,0xc096291cu,0xc09e7bfau,0xc06aa41au,
        0xc0832aefu,0xc08b7dcdu,0xc0849e5fu,0xc0927740u,0xc09aca1eu,0xc062dd44u,0xc07e8f07u,0xc0879a61u,0xc07eee4fu,0xc08d5008u,0xc095a2e6u,0xc08342afu,
        0xc0911b90u,0xc0996e6eu,0xc07438dcu,0xc087f54fu,0xc090482du,0xc078bc1du,0xc08a36efu,0xc09289cdu,0xc0714083u,0xc0867923u,0xc08ecc01u,0xc063903du,
        0xc07f41ffu,0xc087f3ddu,0xc06fddc2u,0xc085c7c2u,0xc08e1aa0u,0xc07d84c5u,0xc08c9b43u,0xc094ee21u,0xc05cf18du,0xc078a350u,0xc084a486u,0xc06ce78fu,
        0xc0844ca8u,0xc08c9f86u,0xc0840c2bu,0xc091e50cu,0xc09a37eau,0xc0517474u,0xc06d2635u,0xc07dcbf1u,0xc06312c3u,0xc07ec485u,0xc087b521u,0xc084bf70u,
        0xc0929851u,0xc09aeb2fu,0xc089e14cu,0xc097ba2du,0xc0a00d0bu,0xc0567437u,0xc07225f9u,0xc08165dau,0xc08fa6d3u,0xc09d7fb4u,0xc0a5d292u,0xc04ee917u,
        0xc06a9ad9u,0xc07b4095u,0xc0706ec2u,0xc0861042u,0xc08e6320u,0xc088b691u,0xc0968f72u,0xc09ee250u,0xc08fc81eu,0xc09da0ffu,0xc0a5f3ddu,0xc087118du,
        0xc094ea6eu,0xc09d3d4cu,0xc0698b2du,0xc0829e78u,0xc08af156u,0xc08195a5u,0xc08f6e86u,0xc097c164u,0xc089b491u,0xc0978d72u,0xc09fe050u,0xc08bf03cu,
        0xc099c91du,0xc0a21bfbu,0xc08a2274u,0xc097fb54u,0xc0a04e32u,0xc08565f9u,0xc0933edau,0xc09b91b8u,0xc079cd6du,0xc08abf97u,0xc0931275u,0xc041ed53u,
        0xc05d9f15u,0xc06e44d1u,0xc08afaf8u,0xc098d3d9u,0xc0a126b7u,0xc089161au,0xc096eefbu,0xc09f41d9u,0xc0848048u,0xc0925929u,0xc09aac07u,0xc08485dbu,
        0xc0925ebcu,0xc09ab19au,0xc01c8598u,0xc038375au,0xc048dd16u,0xc003de15u,0xc01f8fd7u,0xc0303593u,0xc08bc700u,0xc0999fe1u,0xc0a1f2bfu,0xc08d431eu,
        0xc09b1bffu,0xc0a36eddu,0xc072566bu,0xc0870417u,0xc08f56f5u,0xc05d35eau,0xc078e7acu,0xc084c6b4u,0xc08fe822u,0xc09dc103u,0xc0a613e1u,0xc082397du,
        0xc090125eu,0xc098653cu,0xc080f8cau,0xc08ed1abu,0xc0972489u,0xc0277a9au,0xc0432c5cu,0xc053d219u,0xc07abd89u,0xc08b37a5u,0xc0938a83u,0xc08ed37au,
        0xc09cac5bu,0xc0a4ff39u,0xc04e395eu,0xc069eb20u,0xc07a90dcu,0xc08e48f3u,0xc09c21d4u,0xc0a474b2u,0xc079556fu,0xc08a8399u,0xc092d677u,0xc08b40a4u,
        0xc0991985u,0xc0a16c63u,0xc08053b3u,0xc08e2c94u,0xc0967f72u,0xc082e609u,0xc090beeau,0xc09911c8u,0xc07f0c7fu,0xc08d5f21u,0xc095b1ffu,0xc08a0163u,
        0xc097da44u,0xc0a02d22u,0xc068b7e3u,0xc08234d3u,0xc08a87b1u,0xc08dee0fu,0xc09bc6f0u,0xc0a419ceu,0xc07d41cbu,0xc08c79c6u,0xc094cca4u,0xc08fbf55u,
        0xc09d9836u,0xc0a5eb14u,0xc083e28fu,0xc091bb70u,0xc09a0e4eu,0xc08661acu,0xc0943a8du,0xc09c8d6bu,0xc088503bu,0xc096291cu,0xc09e7bfau,0xc06aa41au,
        0xc0832aefu,0xc08b7dcdu,0xc0849e5fu,0xc0927740u,0xc09aca1eu,0xc062dd44u,0xc07e8f07u,0xc0879a61u,0xc07eee4fu,0xc08d5008u,0xc095a2e6u,0xc08342afu,
        0xc0911b90u,0xc0996e6eu,0xc07438dcu,0xc087f54fu,0xc090482du,0xc078bc1du,0xc08a36efu,0xc09289cdu,0xc0714083u,0xc0867923u,0xc08ecc01u,0xc063903du,
        0xc07f41ffu,0xc087f3ddu,0xc06fddc2u,0xc085c7c2u,0xc08e1aa0u,0xc07d84c5u,0xc08c9b43u,0xc094ee21u,0xc05cf18du,0xc078a350u,0xc084a486u,0xc06ce78fu,
        0xc0844ca8u,0xc08c9f86u,0xc0840c2bu,0xc091e50cu,0xc09a37eau,0xc0517474u,0xc06d2635u,0xc07dcbf1u,0xc06312c3u,0xc07ec485u,0xc087b521u,0xc084bf70u,
        0xc0929851u,0xc09aeb2fu,0xc089e14cu,0xc097ba2du,0xc0a00d0bu,0xc0567437u,0xc07225f9u,0xc08165dau,0xc08fa6d3u,0xc09d7fb4u,0xc0a5d292u,0xc04ee917u,
        0xc06a9ad9u,0xc07b4095u,0xc0706ec2u,0xc0861042u,0xc08e6320u,0xc088b691u,0xc0968f72u,0xc09ee250u,0xc08fc81eu,0xc09da0ffu,0xc0a5f3ddu,0xc087118du,
        0xc094ea6eu,0xc09d3d4cu,0xc0698b2du,0xc0829e78u,0xc08af156u,0xc08195a5u,0xc08f6e86u,0xc097c164u,0xc089b491u,0xc0978d72u,0xc09fe050u,0xc08bf03cu,
        0xc099c91du,0xc0a21bfbu,0xc08a2274u,0xc097fb54u,0xc0a04e32u,0xc08565f9u,0xc0933edau,0xc09b91b8u,0xc079cd6du,0xc08abf97u,0xc0931275u,0xc041ed53u,
        0xc05d9f15u,0xc06e44d1u,0xc08afaf8u,0xc098d3d9u,0xc0a126b7u,0xc089161au,0xc096eefbu,0xc09f41d9u,0xc0848048u,0xc0925929u,0xc09aac07u,0xc08485dbu,
        0xc0925ebcu,0xc09ab19au,0xc01c8598u,0xc038375au,0xc048dd16u,0xc003de15u,0xc01f8fd7u,0xc0303593u,0xc08bc700u,0xc0999fe1u,0xc0a1f2bfu,0xc08d431eu,
        0xc09b1bffu,0xc0a36eddu,0xc072566bu,0xc0870417u,0xc08f56f5u,0xc05d35eau,0xc078e7acu,0xc084c6b4u,0xc08fe822u,0xc09dc103u,0xc0a613e1u,0xc082397du,
        0xc090125eu,0xc098653cu,0xc080f8cau,0xc08ed1abu,0xc0972489u,0xc0277a9au,0xc0432c5cu,0xc053d219u,0xc07abd89u,0xc08b37a5u,0xc0938a83u,0xc08ed37au,
        0xc09cac5bu,0xc0a4ff39u,0xc04e395eu,0xc069eb20u,0xc07a90dcu,0xc08e48f3u,0xc09c21d4u,0xc0a474b2u,0xc079556fu,0xc08a8399u,0xc092d677u,0xc08b40a4u,
        0xc0991985u,0xc0a16c63u,0xc08053b3u,0xc08e2c94u,0xc0967f72u,0xc082e609u,0xc090beeau,0xc09911c8u,0xbfe310f0u,0xbffdeb12u,0xbff1fb22u,0xbfcd8e98u,
        0xbfe868b9u,0xbfdc78cau,0xbf6dbeaau,0xbf91b976u,0xbf85c987u,0xbfcc1faau,0xbfe6f9cbu,0xbfdb09dcu,0xbfd1ab63u,0xbfec8584u,0xbfe09595u,0xbfc82c5au,
        0xbfe3067bu,0xbfd7168cu,0xbfa2abb2u,0xbfbd85d3u,0xbfb195e4u,0xbf96939eu,0xbfb16dbfu,0xbfa57dd0u,0xbf2e0eccu,0xbf63c30eu,0xbf4be330u,0xbfd6bab5u,
        0xbff194d6u,0xbfe5a4e7u,0xbfb84278u,0xbfd31c99u,0xbfc72caau,0xbf9d6227u,0xbfb83c48u,0xbfac4c59u,0xbfb1f68fu,0xbfccd0b0u,0xbfc0e0c1u,0xbfaa91f5u,
        0xbfc56c16u,0xbfb97c27u,0xbfb51f0cu,0xbfcff92du,0xbfc4093eu,0xc01984a9u,0xc026f1b9u,0xc020f9c2u,0xbfe5d503u,0xc0005792u,0xbff4bf35u,0xbf25ca94u,
        0xbf5b7ed4u,0xbf439ef8u,0xbf6b09efu,0xbf905f18u,0xbf846f2au,0xbfa69346u,0xbfc16d66u,0xbfb57d78u,0xbf2495f8u,0xbf5a4a3cu,0xbf426a5cu,0xc0131036u,
        0xc0207d47u,0xc01a854fu,0xbfaf37adu,0xbfca11ceu,0xbfbe21dfu,0xbfde8de9u,0xbff9680au,0xbfed781bu,0xbf9c40e5u,0xbfb71b06u,0xbfab2b17u,0xbfd2b79bu,
        0xbfed91bcu,0xbfe1a1cdu,0xbfa90024u,0xbfc3da44u,0xbfb7ea56u,0xbf85740au,0xbfa04e2bu,0xbf945e3cu,0xbf587c31u,0xbf87183au,0xbf765095u,0xbfd3db3au,
        0xbfeeb55bu,0xbfe2c56cu,0xbfd6f4d9u,0xbff1cefau,0xbfe5df0bu,0xbfa093a6u,0xbfbb6dc7u,0xbfaf7dd8u,0xbfd4719au,0xbfef4bbbu,0xbfe35bccu,0xc019c615u,
        0xc0273326u,0xc0213b2eu,0xbfd036b1u,0xbfeb10d2u,0xbfdf20e3u,0xbf93f564u,0xbfaecf85u,0xbfa2df96u,0xbf9892efu,0xbfb36d10u,0xbfa77d21u,0xc00043c3u,
        0xc00db0d4u,0xc007b8dcu,0xbfd91622u,0xbff3f042u,0xbfe80054u,0xbf8b115fu,0xbfa5eb80u,0xbf99fb91u,0xc00f8102u,0xc01cee12u,0xc016f61bu,0xbf8c81f5u,
        0xbfa75c16u,0xbf9b6c27u,0xbfa5cb4fu,0xbfc0a570u,0xbfb4b581u,0xbfc977fdu,0xbfe4521eu,0xbfd8622fu,0xbfbc496bu,0xbfd7238cu,0xbfcb339du,0xbfa67afeu,
        0xbfc1551eu,0xbfb56530u,0xbf873564u,0xbfa20f86u,0xbf961f96u,0xbfa09602u,0xbfbb7022u,0xbfaf8034u,0xbfc53b65u,0xbfe01586u,0xbfd42597u,0xbfe62bcdu,
        0xc00082f7u,0xbff515ffu,0xbfeabd5eu,0xc002cbc0u,0xbff9a790u,0xbfdc75b3u,0xbff74fd4u,0xbfeb5fe5u,0xbfe78e39u,0xc001342du,0xbff6786bu,0xbfbe7376u,
        0xbfd94d97u,0xbfcd5da8u,0xbf93620au,0xbfae3c2bu,0xbfa24c3cu,0xbf92aef0u,0xbfad8911u,0xbfa19922u,0xbf8ed454u,0xbfa9ae75u,0xbf9dbe86u,0xbff42e86u,
        0xc0078454u,0xc0018c5cu,0xbff8d625u,0xc009d823u,0xc003e02bu,0xbf573a00u,0xbf867721u,0xbf750e64u,0xbf7b907fu,0xbf98a260u,0xbf8cb272u,0xbf867749u,
        0xbfa15169u,0xbf95617bu,0xbf9bfd91u,0xbfb6d7b3u,0xbfaae7c3u,0xbfc68972u,0xbfe16394u,0xbfd573a4u,0xbfecb50au,0xc003c796u,0xbffb9f3cu,0xbf8fa8fdu,
        0xbfaa831eu,0xbf9e932fu,0xbf860ba7u,0xbfa0e5c8u,0xbf94f5d9u,0xbfc4f7f2u,0xbfdfd213u,0xbfd3e224u,0xc014ae7eu,0xc0221b8fu,0xc01c2398u,0xbfaf7929u,
        0xbfca534au,0xbfbe635bu,0xbfacc8e3u,0xbfc7a304u,0xbfbbb315u,0xbf83abb2u,0xbf9e85d4u,0xbf9295e4u,0xbf872ed2u,0xbfa208f3u,0xbf961904u,0xbff8957eu,
        0xc009b7cfu,0xc003bfd8u,0xbfe39405u,0xbffe6e26u,0xbff27e37u,0xbfadf1d9u,0xbfc8cbfau,0xbfbcdc0bu,0xbfd7fe12u,0xbff2d833u,0xbfe6e844u,0xc0065c0eu,
        0xc013c91eu,0xc00dd126u,0xbfc561b9u,0xbfe03bdau,0xbfd44bebu,0xc0139798u,0xc02104a8u,0xc01b0cb1u,0xbfe4b9ecu,0xbfff940du,0xbff3a41eu,0xbec4f0b4u,
        0xbf182c9au,0xbf004cbeu,0xbfbc9ca2u,0xbfd776c3u,0xbfcb86d4u,0xbf8068e1u,0xbf9b4301u,0xbf8f5313u,0xbf74409eu,0xbf94fa71u,0xbf890a81u,0xc01ceee1u,
        0xc02a5bf2u,0xc02463fau,0xbfa60106u,0xbfc0db27u,0xbfb4eb38u,0xc008231au,0xc015902au,0xc00f9833u,0xbf9c1d5au,0xbfb6f77bu,0xbfab078cu,0xbfc4075fu,
        0xbfdee180u,0xbfd2f191u,0xbf5ffa98u,0xbf8ad76du,0xbf7dcefcu,0xbf9869f9u,0xbfb3441au,0xbfa7542bu,0xbfdd870eu,0xbff8612fu,0xbfec7140u,0xbfeb8e0du,
        0xc0033417u,0xbffa783fu,0xbfea1b9cu,0xc0027adfu,0xbff905ceu,0xbfa9d4c6u,0xbfc4aee7u,0xbfb8bef8u,0xbfd30175u,0xbfeddb96u,0xbfe1eba7u,0xc02ffc22u,
        0xc03d6933u,0xc037713bu,0xbff95268u,0xc00a1644u,0xc0041e4du,0xbfaa456au,0xbfc51f8bu,0xbfb92f9cu,0xbf460763u,0xbf7bbba5u,0xbf63dbc7u,0xc00251f4u,
        0xc00fbf04u,0xc009c70du,0xbfd52ca9u,0xbff006cau,0xbfe416dbu,0xbf8dfcc9u,0xbfa8d6eau,0xbf9ce6fbu,0xc00e51abu,0xc01bbebbu,0xc015c6c4u,0xbf9263d6u,
        0xbfad3df8u,0xbfa14e08u,0xbfd017bdu,0xbfeaf1deu,0xbfdf01efu,0xbfd20e54u,0xbfece875u,0xbfe0f886u,0xbfa2c3e3u,0xbfbd9e04u,0xbfb1ae15u,0xbfc2a942u,
        0xbfdd8363u,0xbfd19374u,0xbfa6c524u,0xbfc19f45u,0xbfb5af56u,0xc0019ebcu,0xc00f0bccu,0xc00913d5u,0xc0064d61u,0xc013ba71u,0xc00dc27au,0xbffb59a5u,
        0xc00b19e2u,0xc00521ebu,0xc0003f7fu,0xc00dac8fu,0xc007b498u,0xbfa3d096u,0xbfbeaab7u,0xbfb2bac8u,0xbfdcee72u,0xbff7c893u,0xbfebd8a4u,0xbfd2b5c2u,
        0xbfed8fe3u,0xbfe19ff4u,0xbfbe5b32u,0xbfd93553u,0xbfcd4564u,0xbf8ae5cfu,0xbfa5bff0u,0xbf99d001u,0xbfa4824fu,0xbfbf5c70u,0xbfb36c81u,0xbfe13593u,
        0xbffc0fb4u,0xbff01fc5u,0xbff0afbeu,0xc005c4f0u,0xbfff99f0u,0xbf84e29eu,0xbf9fbcc0u,0xbf93ccd0u,0xbfb664c5u,0xbfd13ee6u,0xbfc54ef7u,0xbf922dffu,
        0xbfad081fu,0xbfa11831u,0xbfa8b243u,0xbfc38c65u,0xbfb79c75u,0xbffe65c0u,0xc00c9ff1u,0xc006a7f9u,0xbfec9302u,0xc003b691u,0xbffb7d34u,0xbf8f86f5u,
        0xbfaa6115u,0xbf9e7127u,0xbf85e99fu,0xbfa0c3bfu,0xbf94d3d1u,0xbfc4d5eau,0xbfdfb00au,0xbfd3c01cu,0xc0149d7au,0xc0220a8bu,0xc01c1294u,0xbfaf5721u,
        0xbfca3141u,0xbfbe4153u,0xbfaca6dbu,0xbfc780fbu,0xbfbb910du,0xbf8389aau,0xbf9e63cau,0xbf9273dcu,0xbf870ccau,0xbfa1e6eau,0xbf95f6fcu,0xbff87376u,
        0xc009a6cbu,0xc003aed4u,0xbfe371fdu,0xbffe4c1du,0xbff25c2fu,0xbfadcfd1u,0xbfc8a9f1u,0xbfbcba03u,0xbfd7dc0au,0xbff2b62au,0xbfe6c63cu,0xc0064b0au,
        0xc013b81au,0xc00dc022u,0xbfc53fb1u,0xbfe019d1u,0xbfd429e3u,0xc0138694u,0xc020f3a4u,0xc01afbadu,0xbfe497e4u,0xbfff7204u,0xbff38216u,0xbec46894u,
        0xbf17e88au,0xbf0008aeu,0xbfbc7a9au,0xbfd754bau,0xbfcb64ccu,0xbf8046d9u,0xbf9b20f9u,0xbf8f310bu,0xbf73fc8eu,0xbf94d867u,0xbf88e879u,0xc01cddddu,
        0xc02a4aedu,0xc02452f6u,0xbfa5defeu,0xbfc0b91eu,0xbfb4c930u,0xc0081216u,0xc0157f25u,0xc00f872fu,0xbf9bfb52u,0xbfb6d572u,0xbfaae584u,0xbfc3e557u,
        0xbfdebf77u,0xbfd2cf89u,0xbf5fb688u,0xbf8ab564u,0xbf7d8aecu,0xbf9847f1u,0xbfb32211u,0xbfa73223u,0xbfdd6506u,0xbff83f26u,0xbfec4f38u,0xbfeb6c05u,
        0xc0032313u,0xbffa5637u,0xbfe9f994u,0xc00269dau,0xbff8e3c6u,0xbfa9b2beu,0xbfc48cdeu,0xbfb89cf0u,0xbfd2df6du,0xbfedb98du,0xbfe1c99fu,0xc02feb1eu,
        0xc03d582eu,0xc0376037u,0xbff93060u,0xc00a0540u,0xc0040d49u,0xbfaa2362u,0xbfc4fd82u,0xbfb90d94u,0xbf45c353u,0xbf7b7793u,0xbf6397b7u,0xc00240f0u,
        0xc00fae00u,0xc009b609u,0xbfd50aa1u,0xbfefe4c1u,0xbfe3f4d3u,0xbf8ddac1u,0xbfa8b4e1u,0xbf9cc4f3u,0xc00e40a7u,0xc01badb7u,0xc015b5c0u,0xbf9241ceu,
        0xbfad1beeu,0xbfa12c00u,0xbfcff5b5u,0xbfeacfd5u,0xbfdedfe7u,0xbfd1ec4cu,0xbfecc66cu,0xbfe0d67eu,0xbfa2a1dbu,0xbfbd7bfbu,0xbfb18c0du,0xbfc2873au,
        0xbfdd615au,0xbfd1716cu,0xbfa6a31cu,0xbfc17d3cu,0xbfb58d4eu,0xc0018db8u,0xc00efac8u,0xc00902d1u,0xc0063c5du,0xc013a96du,0xc00db176u,0xbffb379du,
        0xc00b08deu,0xc00510e7u,0xc0002e7bu,0xc00d9b8bu,0xc007a394u,0xbfa3ae8eu,0xbfbe88aeu,0xbfb298c0u,0xbfdccc6au,0xbff7a68au,0xbfebb69cu,0xbfd293bau,
        0xbfed6ddau,0xbfe17decu,0xbfbe392au,0xbfd9134au,0xbfcd235cu,0xbf8ac3c7u,0xbfa59de7u,0xbf99adf9u,0xbfa46047u,0xbfbf3a67u,0xbfb34a79u,0xbfe1138bu,
        0xbffbedabu,0xbfeffdbdu,0xbff08db6u,0xc005b3ebu,0xbfff77e8u,0xbf84c096u,0xbf9f9ab6u,0xbf93aac8u,0xbfb642bdu,0xbfd11cddu,0xbfc52cefu,0xbf920bf7u,
        0xbface617u,0xbfa0f629u,0xbfa8903bu,0xbfc36a5bu,0xbfb77a6du,0xbffe43b8u,0xc00c8eecu,0xc00696f5u,0xbfe2f3ceu,0xbffdcdf0u,0xbff1de00u,0xbf85e7c1u,
        0xbfa0c1e3u,0xbf94d1f3u,0xbf7894d6u,0xbf97248du,0xbf8b349du,0xbfbb36b6u,0xbfd610d8u,0xbfca20e8u,0xc00fcde0u,0xc01d3af2u,0xc01742f9u,0xbfa5b7edu,
        0xbfc0920fu,0xbfb4a21fu,0xbfa307a7u,0xbfbde1c9u,0xbfb1f1d9u,0xbf73d4edu,0xbf94c498u,0xbf88d4a8u,0xbf7adb2bu,0xbf9847b8u,0xbf8c57c8u,0xbfeed442u,
        0xc004d732u,0xbffdbe74u,0xbfd9d2c9u,0xbff4acebu,0xbfe8bcfbu,0xbfa4309du,0xbfbf0abfu,0xbfb31acfu,0xbfce3cd6u,0xbfe916f8u,0xbfdd2708u,0xc0017b70u,
        0xc00ee880u,0xc008f088u,0xbfbba07du,0xbfd67a9fu,0xbfca8aafu,0xc00eb6fau,0xc01c240bu,0xc0162c13u,0xbfdaf8b0u,0xbff5d2d2u,0xbfe9e2e2u,0xbe9debc2u,
        0xbf04aa26u,0xbed9948cu,0xbfb2db66u,0xbfcdb588u,0xbfc1c598u,0xbf6d4f4au,0xbf9181c7u,0xbf8591d7u,0xbf60be26u,0xbf8b3935u,0xbf7e928au,0xc0180e43u,
        0xc0257b54u,0xc01f835cu,0xbf9c3fcau,0xbfb719ecu,0xbfab29fcu,0xc003427cu,0xc010af8du,0xc00ab795u,0xbf925c1eu,0xbfad3640u,0xbfa14650u,0xbfba4623u,
        0xbfd52045u,0xbfc93055u,0xbf4c7820u,0xbf811632u,0xbf6a4c84u,0xbf8ea8bdu,0xbfa982dfu,0xbf9d92efu,0xbfd3c5d2u,0xbfee9ff4u,0xbfe2b004u,0xbfe1ccd1u,
        0xbffca6f3u,0xbff0b703u,0xbfe05a60u,0xbffb3482u,0xbfef4492u,0xbfa0138au,0xbfbaedacu,0xbfaefdbcu,0xbfc94039u,0xbfe41a5bu,0xbfd82a6bu,0xc02b1b84u,
        0xc0388895u,0xc032909du,0xbfef912cu,0xc00535a7u,0xbffe7b5eu,0xbfa0842eu,0xbfbb5e50u,0xbfaf6e60u,0xbf3284ebu,0xbf68392fu,0xbf50594fu,0xbffae2acu,
        0xc00ade67u,0xc004e66fu,0xbfcb6b6du,0xbfe6458fu,0xbfda559fu,0xbf843b8du,0xbf9f15afu,0xbf9325bfu,0xc009710du,0xc016de1eu,0xc010e626u,0xbf88a29au,
        0xbfa37cbcu,0xbf978cccu,0xbfc65681u,0xbfe130a3u,0xbfd540b3u,0xbfc84d18u,0xbfe3273au,0xbfd7374au,0xbf9902a7u,0xbfb3dcc9u,0xbfa7ecd9u,0xbfb8e806u,
        0xbfd3c228u,0xbfc7d238u,0xbf9d03e8u,0xbfb7de0au,0xbfabee1au,0xbff97c3cu,0xc00a2b2fu,0xc0043337u,0xc0016cc3u,0xc00ed9d4u,0xc008e1dcu,0xbff19869u,
        0xc0063945u,0xc000414du,0xbff6bdc2u,0xc008cbf2u,0xc002d3fau,0xbf9a0f5au,0xbfb4e97cu,0xbfa8f98cu,0xbfd32d36u,0xbfee0758u,0xbfe21768u,0xbfc8f486u,
        0xbfe3cea8u,0xbfd7deb8u,0xbfb499f6u,0xbfcf7418u,0xbfc38428u,0xbf812493u,0xbf9bfeb5u,0xbf900ec5u,0xbf9ac113u,0xbfb59b35u,0xbfa9ab45u,0xbfd77457u,
        0xbff24e79u,0xbfe65e89u,0xbfe6ee82u,0xc000e452u,0xbff5d8b4u,0xbf7642c5u,0xbf95fb84u,0xbf8a0b94u,0xbfaca389u,0xbfc77dabu,0xbfbb8dbbu,0xbf886cc3u,
        0xbfa346e5u,0xbf9756f5u,0xbf9ef107u,0xbfb9cb29u,0xbfaddb39u,0xbff4a484u,0xc007bf53u,0xc001c75bu,0xbff749aeu,0xc00911e7u,0xc00319f0u,0xbf9a3da0u,
        0xbfb517c1u,0xbfa927d2u,0xbf90a04au,0xbfab7a6bu,0xbf9f8a7cu,0xbfcf8c95u,0xbfea66b6u,0xbfde76c7u,0xc019f8d0u,0xc02765e1u,0xc0216de9u,0xbfba0dccu,
        0xbfd4e7edu,0xbfc8f7feu,0xbfb75d86u,0xbfd237a7u,0xbfc647b8u,0xbf8e4056u,0xbfa91a76u,0xbf9d2a88u,0xbf91c375u,0xbfac9d96u,0xbfa0ada7u,0xc0019510u,
        0xc00f0221u,0xc0090a29u,0xbfee28a8u,0xc0048165u,0xbffd12dau,0xbfb8867cu,0xbfd3609du,0xbfc770aeu,0xbfe292b5u,0xbffd6cd6u,0xbff17ce7u,0xc00ba65fu,
        0xc0191370u,0xc0131b78u,0xbfcff65cu,0xbfead07du,0xbfdee08eu,0xc018e1e9u,0xc0264efau,0xc0205702u,0xbfef4e8fu,0xc0051458u,0xbffe38c1u,0xbeef433cu,
        0xbf2d55e2u,0xbf157602u,0xbfc73145u,0xbfe20b66u,0xbfd61b77u,0xbf8afd83u,0xbfa5d7a5u,0xbf99e7b5u,0xbf84b4f3u,0xbf9f8f13u,0xbf939f25u,0xc0223933u,
        0xc02fa643u,0xc029ae4cu,0xbfb095a9u,0xbfcb6fcau,0xbfbf7fdbu,0xc00d6d6bu,0xc01ada7bu,0xc014e284u,0xbfa6b1fdu,0xbfc18c1eu,0xbfb59c2fu,0xbfce9c02u,
        0xbfe97623u,0xbfdd8634u,0xbf7523deu,0xbf956c10u,0xbf897c21u,0xbfa2fe9cu,0xbfbdd8bdu,0xbfb1e8ceu,0xbfe81bb1u,0xc0017ae9u,0xbff705e3u,0xbff622b0u,
        0xc0087e69u,0xc0028671u,0xbff4b03fu,0xc007c531u,0xc001cd39u,0xbfb46969u,0xbfcf438au,0xbfc3539bu,0xbfdd9618u,0xbff87039u,0xbfec804au,0xc0354674u,
        0xc042b384u,0xc03cbb8du,0xc001f385u,0xc00f6095u,0xc009689eu,0xbfb4da0du,0xbfcfb42eu,0xbfc3c43fu,0xbf5b30a9u,0xbf887276u,0xbf79050du,0xc0079c45u,
        0xc0150956u,0xc00f115eu,0xbfdfc14cu,0xbffa9b6du,0xbfeeab7eu,0xbf98916cu,0xbfb36b8du,0xbfa77b9eu,0xc0139bfdu,0xc021090du,0xc01b1115u,0xbf9cf87au,
        0xbfb7d29au,0xbfabe2acu,0xbfdaac60u,0xbff58681u,0xbfe99692u,0xbfdca2f7u,0xbff77d18u,0xbfeb8d29u,0xbfad5886u,0xbfc832a7u,0xbfbc42b8u,0xbfcd3de5u,
        0xbfe81806u,0xbfdc2817u,0xbfb159c7u,0xbfcc33e8u,0xbfc043f9u,0xc006e90du,0xc014561eu,0xc00e5e26u,0xc00b97b2u,0xc01904c3u,0xc0130ccbu,0xc002f724u,
        0xc0106434u,0xc00a6c3cu,0xc00589d0u,0xc012f6e1u,0xc00cfee9u,0xbfae6539u,0xbfc93f5au,0xbfbd4f6bu,0xbfe78315u,0xc0012e9bu,0xbff66d47u,0xbfdd4a65u,
        0xbff82486u,0xbfec3497u,0xbfc8efd5u,0xbfe3c9f6u,0xbfd7da07u,0xbf957a72u,0xbfb05493u,0xbfa464a4u,0xbfaf16f2u,0xbfc9f113u,0xbfbe0124u,0xbfebca36u,
        0xc003522bu,0xbffab468u,0xbffb4461u,0xc00b0f41u,0xc005174au,0xbf8f7742u,0xbfaa5162u,0xbf9e6174u,0xbfc0f968u,0xbfdbd389u,0xbfcfe39au,0xbf9cc2a1u,
        0xbfb79cc3u,0xbfabacd3u,0xbfb346e7u,0xbfce2107u,0xbfc23119u,0xc0047d32u,0xc011ea42u,0xc00bf24bu,0xbffddf2au,0xc00c5ca6u,0xc00664aeu,0xbfa0d31du,
        0xbfbbad3eu,0xbfafbd4fu,0xbf9735c7u,0xbfb20fe8u,0xbfa61ff9u,0xbfd62212u,0xbff0fc33u,0xbfe50c44u,0xc01d438fu,0xc02ab09fu,0xc024b8a8u,0xbfc0a349u,
        0xbfdb7d6au,0xbfcf8d7bu,0xbfbdf303u,0xbfd8cd24u,0xbfccdd35u,0xbf94d5d2u,0xbfafaff4u,0xbfa3c004u,0xbf9858f2u,0xbfb33313u,0xbfa74324u,0xc004dfcfu,
        0xc0124ce0u,0xc00c54e8u,0xbff4be25u,0xc007cc23u,0xc001d42cu,0xbfbf1bf9u,0xbfd9f61au,0xbfce062bu,0xbfe92832u,0xc002012au,0xbff81264u,0xc00ef11eu,
        0xc01c5e2eu,0xc0166636u,0xbfd68bd9u,0xbff165fau,0xbfe5760bu,0xc01c2ca8u,0xc02999b8u,0xc023a1c1u,0xbff5e40cu,0xc0085f16u,0xc002671fu,0xbf04cc9au,
        0xbf3a80dau,0xbf22a0feu,0xbfcdc6c2u,0xbfe8a0e3u,0xbfdcb0f4u,0xbf919301u,0xbfac6d21u,0xbfa07d33u,0xbf8b4a6fu,0xbfa62491u,0xbf9a34a1u,0xc02583f1u,
        0xc032f102u,0xc02cf90au,0xbfb72b26u,0xbfd20547u,0xbfc61558u,0xc010b82au,0xc01e253au,0xc0182d42u,0xbfad477au,0xbfc8219bu,0xbfbc31acu,0xbfd5317fu,
        0xbff00ba0u,0xbfe41bb1u,0xbf81276cu,0xbf9c018du,0xbf90119eu,0xbfa99419u,0xbfc46e3au,0xbfb87e4bu,0xbfeeb12eu,0xc004c5a7u,0xbffd9b60u,0xbffcb82du,
        0xc00bc927u,0xc005d130u,0xbffb45bcu,0xc00b0fefu,0xc00517f7u,0xbfbafee6u,0xbfd5d907u,0xbfc9e918u,0xbfe42b95u,0xbfff05b6u,0xbff315c7u,0xc0389132u,
        0xc045fe43u,0xc040064bu,0xc0053e44u,0xc012ab54u,0xc00cb35cu,0xbfbb6f8au,0xbfd649abu,0xbfca59bcu,0xbf685ba3u,0xbf8f07f2u,0xbf831804u,0xc00ae704u,
        0xc0185414u,0xc0125c1du,0xbfe656c9u,0xc0009875u,0xbff540fbu,0xbf9f26e9u,0xbfba010au,0xbfae111bu,0xc016e6bbu,0xc02453cbu,0xc01e5bd4u,0xbfa38df6u,
        0xbfbe6818u,0xbfb27828u,0xbfe141ddu,0xbffc1bfeu,0xbff02c0fu,0xbfe33874u,0xbffe1294u,0xbff222a6u,0xbfb3ee03u,0xbfcec824u,0xbfc2d835u,0xbfd3d362u,
        0xbfeead83u,0xbfe2bd94u,0xbfb7ef44u,0xbfd2c965u,0xbfc6d976u,0xc00a33ccu,0xc017a0dcu,0xc011a8e5u,0xc00ee271u,0xc01c4f81u,0xc016578au,0xc00641e2u,
        0xc013aef2u,0xc00db6fbu,0xc008d48fu,0xc016419fu,0xc01049a8u,0xbfb4fab6u,0xbfcfd4d7u,0xbfc3e4e8u,0xbfee1892u,0xc004795au,0xbffd02c4u,0xbfe3dfe2u,
        0xbffeba03u,0xbff2ca14u,0xbfcf8552u,0xbfea5f73u,0xbfde6f84u,0xbf9c0fefu,0xbfb6ea10u,0xbfaafa21u,0xbfb5ac6fu,0xbfd08690u,0xbfc496a1u,0xbff25fb3u,
        0xc0069ceau,0xc000a4f2u,0xc000ecefu,0xc00e5a00u,0xc0086208u,0xbf960cbeu,0xbfb0e6e0u,0xbfa4f6f0u,0xbfc78ee5u,0xbfe26906u,0xbfd67917u,0xbfa3581fu,
        0xbfbe323fu,0xbfb24251u,0xbfb9dc63u,0xbfd4b685u,0xbfc8c695u,0xc007c7f0u,0xc0153500u,0xc00f3d09u,0xbffddf2au,0xc00c5ca6u,0xc00664aeu,0xbfa0d31du,
        0xbfbbad3eu,0xbfafbd4fu,0xbf9735c7u,0xbfb20fe8u,0xbfa61ff9u,0xbfd62212u,0xbff0fc33u,0xbfe50c44u,0xc01d438fu,0xc02ab09fu,0xc024b8a8u,0xbfc0a349u,
        0xbfdb7d6au,0xbfcf8d7bu,0xbfbdf303u,0xbfd8cd24u,0xbfccdd35u,0xbf94d5d2u,0xbfafaff4u,0xbfa3c004u,0xbf9858f2u,0xbfb33313u,0xbfa74324u,0xc004dfcfu,
        0xc0124ce0u,0xc00c54e8u,0xbff4be25u,0xc007cc23u,0xc001d42cu,0xbfbf1bf9u,0xbfd9f61au,0xbfce062bu,0xbfe92832u,0xc002012au,0xbff81264u,0xc00ef11eu,
        0xc01c5e2eu,0xc0166636u,0xbfd68bd9u,0xbff165fau,0xbfe5760bu,0xc01c2ca8u,0xc02999b8u,0xc023a1c1u,0xbff5e40cu,0xc0085f16u,0xc002671fu,0xbf04cc9au,
        0xbf3a80dau,0xbf22a0feu,0xbfcdc6c2u,0xbfe8a0e3u,0xbfdcb0f4u,0xbf919301u,0xbfac6d21u,0xbfa07d33u,0xbf8b4a6fu,0xbfa62491u,0xbf9a34a1u,0xc02583f1u,
        0xc032f102u,0xc02cf90au,0xbfb72b26u,0xbfd20547u,0xbfc61558u,0xc010b82au,0xc01e253au,0xc0182d42u,0xbfad477au,0xbfc8219bu,0xbfbc31acu,0xbfd5317fu,
        0xbff00ba0u,0xbfe41bb1u,0xbf81276cu,0xbf9c018du,0xbf90119eu,0xbfa99419u,0xbfc46e3au,0xbfb87e4bu,0xbfeeb12eu,0xc004c5a7u,0xbffd9b60u,0xbffcb82du,
        0xc00bc927u,0xc005d130u,0xbffb45bcu,0xc00b0fefu,0xc00517f7u,0xbfbafee6u,0xbfd5d907u,0xbfc9e918u,0xbfe42b95u,0xbfff05b6u,0xbff315c7u,0xc0389132u,
        0xc045fe43u,0xc040064bu,0xc0053e44u,0xc012ab54u,0xc00cb35cu,0xbfbb6f8au,0xbfd649abu,0xbfca59bcu,0xbf685ba3u,0xbf8f07f2u,0xbf831804u,0xc00ae704u,
        0xc0185414u,0xc0125c1du,0xbfe656c9u,0xc0009875u,0xbff540fbu,0xbf9f26e9u,0xbfba010au,0xbfae111bu,0xc016e6bbu,0xc02453cbu,0xc01e5bd4u,0xbfa38df6u,
        0xbfbe6818u,0xbfb27828u,0xbfe141ddu,0xbffc1bfeu,0xbff02c0fu,0xbfe33874u,0xbffe1294u,0xbff222a6u,0xbfb3ee03u,0xbfcec824u,0xbfc2d835u,0xbfd3d362u,
        0xbfeead83u,0xbfe2bd94u,0xbfb7ef44u,0xbfd2c965u,0xbfc6d976u,0xc00a33ccu,0xc017a0dcu,0xc011a8e5u,0xc00ee271u,0xc01c4f81u,0xc016578au,0xc00641e2u,
        0xc013aef2u,0xc00db6fbu,0xc008d48fu,0xc016419fu,0xc01049a8u,0xbfb4fab6u,0xbfcfd4d7u,0xbfc3e4e8u,0xbfee1892u,0xc004795au,0xbffd02c4u,0xbfe3dfe2u,
        0xbffeba03u,0xbff2ca14u,0xbfcf8552u,0xbfea5f73u,0xbfde6f84u,0xbf9c0fefu,0xbfb6ea10u,0xbfaafa21u,0xbfb5ac6fu,0xbfd08690u,0xbfc496a1u,0xbff25fb3u,
        0xc0069ceau,0xc000a4f2u,0xc000ecefu,0xc00e5a00u,0xc0086208u,0xbf960cbeu,0xbfb0e6e0u,0xbfa4f6f0u,0xbfc78ee5u,0xbfe26906u,0xbfd67917u,0xbfa3581fu,
        0xbfbe323fu,0xbfb24251u,0xbfb9dc63u,0xbfd4b685u,0xbfc8c695u,0xc007c7f0u,0xc0153500u,0xc00f3d09u,0xbffddf2au,0xc00c5ca6u,0xc00664aeu,0xbfa0d31du,
        0xbfbbad3eu,0xbfafbd4fu,0xbf9735c7u,0xbfb20fe8u,0xbfa61ff9u,0xbfd62212u,0xbff0fc33u,0xbfe50c44u,0xc01d438fu,0xc02ab09fu,0xc024b8a8u,0xbfc0a349u,
        0xbfdb7d6au,0xbfcf8d7bu,0xbfbdf303u,0xbfd8cd24u,0xbfccdd35u,0xbf94d5d2u,0xbfafaff4u,0xbfa3c004u,0xbf9858f2u,0xbfb33313u,0xbfa74324u,0xc004dfcfu,
        0xc0124ce0u,0xc00c54e8u,0xbff4be25u,0xc007cc23u,0xc001d42cu,0xbfbf1bf9u,0xbfd9f61au,0xbfce062bu,0xbfe92832u,0xc002012au,0xbff81264u,0xc00ef11eu,
        0xc01c5e2eu,0xc0166636u,0xbfd68bd9u,0xbff165fau,0xbfe5760bu,0xc01c2ca8u,0xc02999b8u,0xc023a1c1u,0xbff5e40cu,0xc0085f16u,0xc002671fu,0xbf04cc9au,
        0xbf3a80dau,0xbf22a0feu,0xbfcdc6c2u,0xbfe8a0e3u,0xbfdcb0f4u,0xbf919301u,0xbfac6d21u,0xbfa07d33u,0xbf8b4a6fu,0xbfa62491u,0xbf9a34a1u,0xc02583f1u,
        0xc032f102u,0xc02cf90au,0xbfb72b26u,0xbfd20547u,0xbfc61558u,0xc010b82au,0xc01e253au,0xc0182d42u,0xbfad477au,0xbfc8219bu,0xbfbc31acu,0xbfd5317fu,
        0xbff00ba0u,0xbfe41bb1u,0xbf81276cu,0xbf9c018du,0xbf90119eu,0xbfa99419u,0xbfc46e3au,0xbfb87e4bu,0xbfeeb12eu,0xc004c5a7u,0xbffd9b60u,0xbffcb82du,
        0xc00bc927u,0xc005d130u,0xbffb45bcu,0xc00b0fefu,0xc00517f7u,0xbfbafee6u,0xbfd5d907u,0xbfc9e918u,0xbfe42b95u,0xbfff05b6u,0xbff315c7u,0xc0389132u,
        0xc045fe43u,0xc040064bu,0xc0053e44u,0xc012ab54u,0xc00cb35cu,0xbfbb6f8au,0xbfd649abu,0xbfca59bcu,0xbf685ba3u,0xbf8f07f2u,0xbf831804u,0xc00ae704u,
        0xc0185414u,0xc0125c1du,0xbfe656c9u,0xc0009875u,0xbff540fbu,0xbf9f26e9u,0xbfba010au,0xbfae111bu,0xc016e6bbu,0xc02453cbu,0xc01e5bd4u,0xbfa38df6u,
        0xbfbe6818u,0xbfb27828u,0xbfe141ddu,0xbffc1bfeu,0xbff02c0fu,0xbfe33874u,0xbffe1294u,0xbff222a6u,0xbfb3ee03u,0xbfcec824u,0xbfc2d835u,0xbfd3d362u,
        0xbfeead83u,0xbfe2bd94u,0xbfb7ef44u,0xbfd2c965u,0xbfc6d976u,0xc00a33ccu,0xc017a0dcu,0xc011a8e5u,0xc00ee271u,0xc01c4f81u,0xc016578au,0xc00641e2u,
        0xc013aef2u,0xc00db6fbu,0xc008d48fu,0xc016419fu,0xc01049a8u,0xbfb4fab6u,0xbfcfd4d7u,0xbfc3e4e8u,0xbfee1892u,0xc004795au,0xbffd02c4u,0xbfe3dfe2u,
        0xbffeba03u,0xbff2ca14u,0xbfcf8552u,0xbfea5f73u,0xbfde6f84u,0xbf9c0fefu,0xbfb6ea10u,0xbfaafa21u,0xbfb5ac6fu,0xbfd08690u,0xbfc496a1u,0xbff25fb3u,
        0xc0069ceau,0xc000a4f2u,0xc000ecefu,0xc00e5a00u,0xc0086208u,0xbf960cbeu,0xbfb0e6e0u,0xbfa4f6f0u,0xbfc78ee5u,0xbfe26906u,0xbfd67917u,0xbfa3581fu,
        0xbfbe323fu,0xbfb24251u,0xbfb9dc63u,0xbfd4b685u,0xbfc8c695u,0xc007c7f0u,0xc0153500u,0xc00f3d09u,0xbffddf2au,0xc00c5ca6u,0xc00664aeu,0xbfa0d31du,
        0xbfbbad3eu,0xbfafbd4fu,0xbf9735c7u,0xbfb20fe8u,0xbfa61ff9u,0xbfd62212u,0xbff0fc33u,0xbfe50c44u,0xc01d438fu,0xc02ab09fu,0xc024b8a8u,0xbfc0a349u,
        0xbfdb7d6au,0xbfcf8d7bu,0xbfbdf303u,0xbfd8cd24u,0xbfccdd35u,0xbf94d5d2u,0xbfafaff4u,0xbfa3c004u,0xbf9858f2u,0xbfb33313u,0xbfa74324u,0xc004dfcfu,
        0xc0124ce0u,0xc00c54e8u,0xbff4be25u,0xc007cc23u,0xc001d42cu,0xbfbf1bf9u,0xbfd9f61au,0xbfce062bu,0xbfe92832u,0xc002012au,0xbff81264u,0xc00ef11eu,
        0xc01c5e2eu,0xc0166636u,0xbfd68bd9u,0xbff165fau,0xbfe5760bu,0xc01c2ca8u,0xc02999b8u,0xc023a1c1u,0xbff5e40cu,0xc0085f16u,0xc002671fu,0xbf04cc9au,
        0xbf3a80dau,0xbf22a0feu,0xbfcdc6c2u,0xbfe8a0e3u,0xbfdcb0f4u,0xbf919301u,0xbfac6d21u,0xbfa07d33u,0xbf8b4a6fu,0xbfa62491u,0xbf9a34a1u,0xc02583f1u,
        0xc032f102u,0xc02cf90au,0xbfb72b26u,0xbfd20547u,0xbfc61558u,0xc010b82au,0xc01e253au,0xc0182d42u,0xbfad477au,0xbfc8219bu,0xbfbc31acu,0xbfd5317fu,
        0xbff00ba0u,0xbfe41bb1u,0xbf81276cu,0xbf9c018du,0xbf90119eu,0xbfa99419u,0xbfc46e3au,0xbfb87e4bu,0xbfeeb12eu,0xc004c5a7u,0xbffd9b60u,0xbffcb82du,
        0xc00bc927u,0xc005d130u,0xbffb45bcu,0xc00b0fefu,0xc00517f7u,0xbfbafee6u,0xbfd5d907u,0xbfc9e918u,0xbfe42b95u,0xbfff05b6u,0xbff315c7u,0xc0389132u,
        0xc045fe43u,0xc040064bu,0xc0053e44u,0xc012ab54u,0xc00cb35cu,0xbfbb6f8au,0xbfd649abu,0xbfca59bcu,0xbf685ba3u,0xbf8f07f2u,0xbf831804u,0xc00ae704u,
        0xc0185414u,0xc0125c1du,0xbfe656c9u,0xc0009875u,0xbff540fbu,0xbf9f26e9u,0xbfba010au,0xbfae111bu,0xc016e6bbu,0xc02453cbu,0xc01e5bd4u,0xbfa38df6u,
        0xbfbe6818u,0xbfb27828u,0xbfe141ddu,0xbffc1bfeu,0xbff02c0fu,0xbfe33874u,0xbffe1294u,0xbff222a6u,0xbfb3ee03u,0xbfcec824u,0xbfc2d835u,0xbfd3d362u,
        0xbfeead83u,0xbfe2bd94u,0xbfb7ef44u,0xbfd2c965u,0xbfc6d976u,0xc00a33ccu,0xc017a0dcu,0xc011a8e5u,0xc00ee271u,0xc01c4f81u,0xc016578au,0xc00641e2u,
        0xc013aef2u,0xc00db6fbu,0xc008d48fu,0xc016419fu,0xc01049a8u,0xbfb4fab6u,0xbfcfd4d7u,0xbfc3e4e8u,0xbfee1892u,0xc004795au,0xbffd02c4u,0xbfe3dfe2u,
        0xbffeba03u,0xbff2ca14u,0xbfcf8552u,0xbfea5f73u,0xbfde6f84u,0xbf9c0fefu,0xbfb6ea10u,0xbfaafa21u,0xbfb5ac6fu,0xbfd08690u,0xbfc496a1u,0xbff25fb3u,
        0xc0069ceau,0xc000a4f2u,0xc000ecefu,0xc00e5a00u,0xc0086208u,0xbf960cbeu,0xbfb0e6e0u,0xbfa4f6f0u,0xbfc78ee5u,0xbfe26906u,0xbfd67917u,0xbfa3581fu,
        0xbfbe323fu,0xbfb24251u,0xbfb9dc63u,0xbfd4b685u,0xbfc8c695u,0xc007c7f0u,0xc0153500u,0xc00f3d09u,0xbffddf2au,0xc00c5ca6u,0xc00664aeu,0xbfa0d31du,
        0xbfbbad3eu,0xbfafbd4fu,0xbf9735c7u,0xbfb20fe8u,0xbfa61ff9u,0xbfd62212u,0xbff0fc33u,0xbfe50c44u,0xc01d438fu,0xc02ab09fu,0xc024b8a8u,0xbfc0a349u,
        0xbfdb7d6au,0xbfcf8d7bu,0xbfbdf303u,0xbfd8cd24u,0xbfccdd35u,0xbf94d5d2u,0xbfafaff4u,0xbfa3c004u,0xbf9858f2u,0xbfb33313u,0xbfa74324u,0xc004dfcfu,
        0xc0124ce0u,0xc00c54e8u,0xbff4be25u,0xc007cc23u,0xc001d42cu,0xbfbf1bf9u,0xbfd9f61au,0xbfce062bu,0xbfe92832u,0xc002012au,0xbff81264u,0xc00ef11eu,
        0xc01c5e2eu,0xc0166636u,0xbfd68bd9u,0xbff165fau,0xbfe5760bu,0xc01c2ca8u,0xc02999b8u,0xc023a1c1u,0xbff5e40cu,0xc0085f16u,0xc002671fu,0xbf04cc9au,
        0xbf3a80dau,0xbf22a0feu,0xbfcdc6c2u,0xbfe8a0e3u,0xbfdcb0f4u,0xbf919301u,0xbfac6d21u,0xbfa07d33u,0xbf8b4a6fu,0xbfa62491u,0xbf9a34a1u,0xc02583f1u,
        0xc032f102u,0xc02cf90au,0xbfb72b26u,0xbfd20547u,0xbfc61558u,0xc010b82au,0xc01e253au,0xc0182d42u,0xbfad477au,0xbfc8219bu,0xbfbc31acu,0xbfd5317fu,
        0xbff00ba0u,0xbfe41bb1u,0xbf81276cu,0xbf9c018du,0xbf90119eu,0xbfa99419u,0xbfc46e3au,0xbfb87e4bu,0xbfeeb12eu,0xc004c5a7u,0xbffd9b60u,0xbffcb82du,
        0xc00bc927u,0xc005d130u,0xbffb45bcu,0xc00b0fefu,0xc00517f7u,0xbfbafee6u,0xbfd5d907u,0xbfc9e918u,0xbfe42b95u,0xbfff05b6u,0xbff315c7u,0xc0389132u,
        0xc045fe43u,0xc040064bu,0xc0053e44u,0xc012ab54u,0xc00cb35cu,0xbfbb6f8au,0xbfd649abu,0xbfca59bcu,0xbf685ba3u,0xbf8f07f2u,0xbf831804u,0xc00ae704u,
        0xc0185414u,0xc0125c1du,0xbfe656c9u,0xc0009875u,0xbff540fbu,0xbf9f26e9u,0xbfba010au,0xbfae111bu,0xc016e6bbu,0xc02453cbu,0xc01e5bd4u,0xbfa38df6u,
        0xbfbe6818u,0xbfb27828u,0xbfe141ddu,0xbffc1bfeu,0xbff02c0fu,0xbfe33874u,0xbffe1294u,0xbff222a6u,0xbfb3ee03u,0xbfcec824u,0xbfc2d835u,0xbfd3d362u,
        0xbfeead83u,0xbfe2bd94u,0xbfb7ef44u,0xbfd2c965u,0xbfc6d976u,0xc00a33ccu,0xc017a0dcu,0xc011a8e5u,0xc00ee271u,0xc01c4f81u,0xc016578au,0xc00641e2u,
        0xc013aef2u,0xc00db6fbu,0xc008d48fu,0xc016419fu,0xc01049a8u,0xbfb4fab6u,0xbfcfd4d7u,0xbfc3e4e8u,0xbfee1892u,0xc004795au,0xbffd02c4u,0xbfe3dfe2u,
        0xbffeba03u,0xbff2ca14u,0xbfcf8552u,0xbfea5f73u,0xbfde6f84u,0xbf9c0fefu,0xbfb6ea10u,0xbfaafa21u,0xbfb5ac6fu,0xbfd08690u,0xbfc496a1u,0xbff25fb3u,
        0xc0069ceau,0xc000a4f2u,0xc000ecefu,0xc00e5a00u,0xc0086208u,0xbf960cbeu,0xbfb0e6e0u,0xbfa4f6f0u,0xbfc78ee5u,0xbfe26906u,0xbfd67917u,0xbfa3581fu,
        0xbfbe323fu,0xbfb24251u,0xbfb9dc63u,0xbfd4b685u,0xbfc8c695u,0xc007c7f0u,0xc0153500u,0xc00f3d09u,0xbffddf2au,0xc00c5ca6u,0xc00664aeu,0xbfa0d31du,
        0xbfbbad3eu,0xbfafbd4fu,0xbf9735c7u,0xbfb20fe8u,0xbfa61ff9u,0xbfd62212u,0xbff0fc33u,0xbfe50c44u,0xc01d438fu,0xc02ab09fu,0xc024b8a8u,0xbfc0a349u,
        0xbfdb7d6au,0xbfcf8d7bu,0xbfbdf303u,0xbfd8cd24u,0xbfccdd35u,0xbf94d5d2u,0xbfafaff4u,0xbfa3c004u,0xbf9858f2u,0xbfb33313u,0xbfa74324u,0xc004dfcfu,
        0xc0124ce0u,0xc00c54e8u,0xbff4be25u,0xc007cc23u,0xc001d42cu,0xbfbf1bf9u,0xbfd9f61au,0xbfce062bu,0xbfe92832u,0xc002012au,0xbff81264u,0xc00ef11eu,
        0xc01c5e2eu,0xc0166636u,0xbfd68bd9u,0xbff165fau,0xbfe5760bu,0xc01c2ca8u,0xc02999b8u,0xc023a1c1u,0xbff5e40cu,0xc0085f16u,0xc002671fu,0xbf04cc9au,
        0xbf3a80dau,0xbf22a0feu,0xbfcdc6c2u,0xbfe8a0e3u,0xbfdcb0f4u,0xbf919301u,0xbfac6d21u,0xbfa07d33u,0xbf8b4a6fu,0xbfa62491u,0xbf9a34a1u,0xc02583f1u,
        0xc032f102u,0xc02cf90au,0xbfb72b26u,0xbfd20547u,0xbfc61558u,0xc010b82au,0xc01e253au,0xc0182d42u,0xbfad477au,0xbfc8219bu,0xbfbc31acu,0xbfd5317fu,
        0xbff00ba0u,0xbfe41bb1u,0xbf81276cu,0xbf9c018du,0xbf90119eu,0xbfa99419u,0xbfc46e3au,0xbfb87e4bu,0xbfeeb12eu,0xc004c5a7u,0xbffd9b60u,0xbffcb82du,
        0xc00bc927u,0xc005d130u,0xbffb45bcu,0xc00b0fefu,0xc00517f7u,0xbfbafee6u,0xbfd5d907u,0xbfc9e918u,0xbfe42b95u,0xbfff05b6u,0xbff315c7u,0xc0389132u,
        0xc045fe43u,0xc040064bu,0xc0053e44u,0xc012ab54u,0xc00cb35cu,0xbfbb6f8au,0xbfd649abu,0xbfca59bcu,0xbf685ba3u,0xbf8f07f2u,0xbf831804u,0xc00ae704u,
        0xc0185414u,0xc0125c1du,0xbfe656c9u,0xc0009875u,0xbff540fbu,0xbf9f26e9u,0xbfba010au,0xbfae111bu,0xc016e6bbu,0xc02453cbu,0xc01e5bd4u,0xbfa38df6u,
        0xbfbe6818u,0xbfb27828u,0xbfe141ddu,0xbffc1bfeu,0xbff02c0fu,0xbfe33874u,0xbffe1294u,0xbff222a6u,0xbfb3ee03u,0xbfcec824u,0xbfc2d835u,0xbfd3d362u,
        0xbfeead83u,0xbfe2bd94u,0xbfb7ef44u,0xbfd2c965u,0xbfc6d976u,0xc00a33ccu,0xc017a0dcu,0xc011a8e5u,0xc00ee271u,0xc01c4f81u,0xc016578au,0xc00641e2u,
        0xc013aef2u,0xc00db6fbu,0xc008d48fu,0xc016419fu,0xc01049a8u,0xbfb4fab6u,0xbfcfd4d7u,0xbfc3e4e8u,0xbfee1892u,0xc004795au,0xbffd02c4u,0xbfe3dfe2u,
        0xbffeba03u,0xbff2ca14u,0xbfcf8552u,0xbfea5f73u,0xbfde6f84u,0xbf9c0fefu,0xbfb6ea10u,0xbfaafa21u,0xbfb5ac6fu,0xbfd08690u,0xbfc496a1u,0xbff25fb3u,
        0xc0069ceau,0xc000a4f2u,0xc000ecefu,0xc00e5a00u,0xc0086208u,0xbf960cbeu,0xbfb0e6e0u,0xbfa4f6f0u,0xbfc78ee5u,0xbfe26906u,0xbfd67917u,0xbfa3581fu,
        0xbfbe323fu,0xbfb24251u,0xbfb9dc63u,0xbfd4b685u,0xbfc8c695u,0xc007c7f0u,0xc0153500u,0xc00f3d09u,0xbfadb0cfu,0xbfae71b5u,0xbfb7bc03u,0xc0021c3cu,
        0xc0027caeu,0xc00721d6u,0xc0142075u,0xc01480e8u,0xc019260fu,0xc003f751u,0xc00457c4u,0xc008fcebu,0xbfd823dbu,0xbfd8e4c1u,0xbfe22f10u,0xc0132457u,
        0xc01384cau,0xc01829f1u,0xbfd2e210u,0xbfd3a2f6u,0xbfdced44u,0xc02724f8u,0xc027856au,0xc02c2a92u,0xc002ba78u,0xc0031aebu,0xc007c012u,0xbfd3d212u,
        0xbfd492f8u,0xbfdddd46u,0xc01b1f49u,0xc01b7fbcu,0xc02024e3u,0xbf97ec2cu,0xbf98ad12u,0xbfa1f760u,0xc0096d16u,0xc009cd89u,0xc00e72b0u,0xc031aa51u,
        0xc0320ac4u,0xc036afebu,0xbfc92ecdu,0xbfc9efb3u,0xbfd33a01u,0xbfb139f2u,0xbfb1fad8u,0xbfbb4526u,0xc033ceb9u,0xc0342f2du,0xc038d453u,0xbfd5bcfdu,
        0xbfd67de3u,0xbfdfc831u,0xc00cef71u,0xc00d4fe4u,0xc011f50bu,0xbfeee3e0u,0xbfefa4c6u,0xbff8ef14u,0xc0133b0cu,0xc0139b7fu,0xc01840a6u,0xbff857f7u,
        0xbff918ddu,0xc0013195u,0xbfbf9961u,0xbfc05a47u,0xbfc9a495u,0xbffda6c9u,0xbffe67afu,0xc003d8feu,0xbfe88787u,0xbfe9486du,0xbff292bbu,0xc0102f00u,
        0xc0108f74u,0xc015349bu,0xbf832d03u,0xbf83ede9u,0xbf8d3837u,0xc004f29au,0xc005530du,0xc009f834u,0xbf90deecu,0xbf919fd2u,0xbf9aea20u,0xbfe29fdcu,
        0xbfe360c2u,0xbfecab10u,0xbfd7ca05u,0xbfd88aebu,0xbfe1d539u,0xc03310a0u,0xc0337112u,0xc038163au,0xc01c9324u,0xc01cf397u,0xc02198beu,0xbfa80d34u,
        0xbfa8ce1au,0xbfb21868u,0xc016b529u,0xc017159cu,0xc01bbac3u,0xbfd5e0fdu,0xbfd6a1e3u,0xbfdfec31u,0xbfd458f2u,0xbfd519d8u,0xbfde6426u,0xbfdd1b48u,
        0xbfdddc2eu,0xbfe7267cu,0xc0189df1u,0xc018fe64u,0xc01da38bu,0xbfcd079eu,0xbfcdc884u,0xbfd712d2u,0xc037d9a3u,0xc0383a16u,0xc03cdf3du,0xbfdea85cu,
        0xbfdf6942u,0xbfe8b390u,0xbfad3ad7u,0xbfadfbbdu,0xbfb7460bu,0xbf6ce136u,0xbf6e6302u,0xbf807bcfu,0xbfe21a4bu,0xbfe2db31u,0xbfec257fu,0xbf56098bu,
        0xbf578b57u,0xbf6a1ff3u,0xbfd07128u,0xbfd1320eu,0xbfda7c5cu,0xc02a707cu,0xc02ad0efu,0xc02f7616u,0xbff0d29fu,0xbff19385u,0xbffaddd3u,0xbfce30f4u,
        0xbfcef1dau,0xbfd83c28u,0xc012dbcdu,0xc0133c3fu,0xc017e167u,0xc01a1a6eu,0xc01a7ae1u,0xc01f2008u,0xbffbc46eu,0xbffc8554u,0xc002e7d1u,0xc004063bu,
        0xc00466aeu,0xc0090bd5u,0xbff20f4du,0xbff2d033u,0xbffc1a81u,0xbfc3b9fcu,0xbfc47ae2u,0xbfcdc530u,0xbfdd3e46u,0xbfddff2cu,0xbfe7497au,0xc007262eu,
        0xc00786a1u,0xc00c2bc8u,0xbfc43718u,0xbfc4f7feu,0xbfce424cu,0xc01b6870u,0xc01bc8e3u,0xc0206e0au,0xbf54ab7du,0xbf562d49u,0xbf68c1e5u,0xc0158fa6u,
        0xc015f019u,0xc01a9540u,0xbfe1a1d6u,0xbfe262bcu,0xbfebad0au,0xbffb0013u,0xbffbc0f9u,0xc00285a4u,0xbf8f6d9eu,0xbf902e84u,0xbf9978d2u,0xbfd00aa6u,
        0xbfd0cb8cu,0xbfda15dau,0xc02c2a10u,0xc02c8a83u,0xc0312faau,0xbf8e8ddfu,0xbf8f4ec5u,0xbf989913u,0xbff6d8d0u,0xbff799b6u,0xc0007202u,0xc017c018u,
        0xc018208bu,0xc01cc5b2u,0xbf9829edu,0xbf98ead3u,0xbfa23521u,0xc0249f1cu,0xc024ff8eu,0xc029a4b6u,0xbfd67879u,0xbfd7395fu,0xbfe083adu,0xbff7cb56u,
        0xbff88c3cu,0xc000eb45u,0xc0176b13u,0xc017cb86u,0xc01c70adu,0xbf9d1ac3u,0xbf9ddba9u,0xbfa725f7u,0xbffedcbdu,0xbfff9da3u,0xc00473f8u,0xbfed2523u,
        0xbfede609u,0xbff73058u,0xbf8844c6u,0xbf8905acu,0xbf924ffau,0xbfd2f1fdu,0xbfd3b2e3u,0xbfdcfd31u,0xc019e273u,0xc01a42e6u,0xc01ee80du,0xbfda715au,
        0xbfdb3240u,0xbfe47c8eu,0xc00b89aeu,0xc00bea21u,0xc0108f48u,0xbfcbcd15u,0xbfcc8dfbu,0xbfd5d849u,0xbfb95e7du,0xbfba1f63u,0xbfc369b1u,0xbfcd71b2u,
        0xbfce3298u,0xbfd77ce6u,0xc00635cfu,0xc0069642u,0xc00b3b69u,0xbfd10d77u,0xbfd1ce5du,0xbfdb18abu,0xc00c01b9u,0xc00c622cu,0xc0110753u,0xbfd1448au,
        0xbfd20570u,0xbfdb4fbeu,0xbf672e8au,0xbf68b056u,0xbf7b44f2u,0xbff91bf8u,0xbff9dcdeu,0xc0019396u,0xbf80c76du,0xbf818853u,0xbf8ad2a1u,0xbfbeb0bbu,
        0xbfbf71a1u,0xbfc8bbefu,0xbfd48c45u,0xbfd54d2bu,0xbfde9779u,0xc040865au,0xc040e6cdu,0xc0458bf4u,0xc019263eu,0xc01986b1u,0xc01e2bd8u,0xbf1d4780u,
        0xbf1ec94cu,0xbf315de8u,0xbfe56de9u,0xbfe62ecfu,0xbfef791du,0xbf546ef3u,0xbf55f0bfu,0xbf68855bu,0xbfc5fc66u,0xbfc6bd4cu,0xbfd0079au,0xbfd7de38u,
        0xbfd89f1eu,0xbfe1e96cu,0xc00ec930u,0xc00f29a3u,0xc013cecau,0xbf3e0dd6u,0xbf3f8fa2u,0xbf52243eu,0xc00b302au,0xc00b909cu,0xc01035c4u,0xbf8dceecu,
        0xbf8e8fd2u,0xbf97da20u,0xbfdf8c06u,0xbfe04cecu,0xbfe9973au,0xbf6ed690u,0xbf70585cu,0xbf81767cu,0xbfc60d4au,0xbfc6ce30u,0xbfd0187eu,0xbf91dc73u,
        0xbf929d59u,0xbf9be7a7u,0xbf9f6fc6u,0xbfa030acu,0xbfa97afau,0xc026289eu,0xc0268911u,0xc02b2e38u,0xbfcec572u,0xbfcf8658u,0xbfd8d0a6u,0xbfb84770u,
        0xbfb90856u,0xbfc252a4u,0xc00c582cu,0xc00cb89fu,0xc0115dc6u,0xbfe78b90u,0xbfe84c76u,0xbff196c4u,0xbff288d9u,0xbff349bfu,0xbffc940du,0xc0175a27u,
        0xc017ba9au,0xc01c5fc1u,0xbfc612aeu,0xbfc6d394u,0xbfd01de2u,0xbfb9e1feu,0xbfbaa2e4u,0xbfc3ed32u,0xbf3a7cfeu,0xbf3bfecau,0xbf4e9366u,0xbffedcacu,
        0xbfff9d92u,0xc00473f0u,0xbfe90082u,0xbfe9c168u,0xbff30bb6u,0xbff1b9e4u,0xbff27acau,0xbffbc519u,0xbf58d6eau,0xbf5a58b6u,0xbf6ced52u,0xc00c9599u,
        0xc00cf60cu,0xc0119b33u,0xbfe47468u,0xbfe5354eu,0xbfee7f9cu,0xbf94d20cu,0xbf9592f2u,0xbf9edd40u,0xbfa65598u,0xbfa7167eu,0xbfb060cdu,0xbfe6f2a0u,
        0xbfe7b386u,0xbff0fdd4u,0xc0379e0du,0xc037fe80u,0xc03ca3a7u,0xbfa575d9u,0xbfa636bfu,0xbfaf810du,0xc006e065u,0xc00740d8u,0xc00be600u,0xc0233415u,
        0xc0239488u,0xc02839b0u,0xbfaf11e7u,0xbfafd2cdu,0xbfb91d1cu,0xc0301318u,0xc030738cu,0xc03518b4u,0xbfed6073u,0xbfee2159u,0xbff76ba8u,0xc00759a8u,
        0xc007ba1bu,0xc00c5f42u,0xc022df10u,0xc0233f83u,0xc027e4abu,0xbfb402bdu,0xbfb4c3a3u,0xbfbe0df1u,0xc00ae25bu,0xc00b42ceu,0xc00fe7f6u,0xc002068eu,
        0xc0026702u,0xc0070c29u,0xbf9f2cc0u,0xbf9feda6u,0xbfa937f5u,0xbfe9d9f7u,0xbfea9addu,0xbff3e52cu,0xc0255670u,0xc025b6e3u,0xc02a5c0au,0xbff15954u,
        0xbff21a3au,0xbffb6489u,0xc016fdabu,0xc0175e1eu,0xc01c0346u,0xbfe2b50fu,0xbfe375f5u,0xbfecc044u,0xbfd04677u,0xbfd1075du,0xbfda51abu,0xbfe459acu,
        0xbfe51a92u,0xbfee64e1u,0xc011a9ccu,0xc0120a3fu,0xc016af66u,0xbfe7f571u,0xbfe8b657u,0xbff200a6u,0xc01775b7u,0xc017d62au,0xc01c7b51u,0xbfe82c84u,
        0xbfe8ed6au,0xbff237bau,0xbf8a7f3fu,0xbf8b4025u,0xbf948a75u,0xc00801f9u,0xc008626cu,0xc00d0793u,0xbf97af67u,0xbf98704du,0xbfa1ba9bu,0xbfd598b5u,
        0xbfd6599bu,0xbfdfa3eau,0xbfeb743fu,0xbfec3525u,0xbff57f74u,0xc04bfa57u,0xc04c5acau,0xc050fff2u,0xc0249a3bu,0xc024faaeu,0xc0299fd6u,0xbf4b1774u,
        0xbf4c9940u,0xbf5f2de0u,0xbffc55e3u,0xbffd16c9u,0xc003308cu,0xbf811f74u,0xbf81e05au,0xbf8b2aa8u,0xbfdce460u,0xbfdda546u,0xbfe6ef94u,0xbfeec632u,
        0xbfef8718u,0xbff8d167u,0xc01a3d2du,0xc01a9da0u,0xc01f42c8u,0xbf6bddcau,0xbf6d5f96u,0xbf7ff434u,0xc016a426u,0xc017049au,0xc01ba9c1u,0xbfa4b6e6u,
        0xbfa577ccu,0xbfaec21bu,0xbff67400u,0xbff734e6u,0xc0003f9au,0xbf8e5342u,0xbf8f1428u,0xbf985e77u,0xbfdcf544u,0xbfddb62au,0xbfe70078u,0xbfa8c46du,
        0xbfa98553u,0xbfb2cfa2u,0xbfb657c0u,0xbfb718a6u,0xbfc062f5u,0xc0319c9bu,0xc031fd0eu,0xc036a235u,0xbfe5ad6cu,0xbfe66e52u,0xbfefb8a1u,0xbfcf2f6au,
        0xbfcff050u,0xbfd93a9eu,0xc017cc29u,0xc0182c9cu,0xc01cd1c4u,0xbffe738cu,0xbfff3472u,0xc0043f60u,0xc004b869u,0xc00518dcu,0xc009be03u,0xc022ce24u,
        0xc0232e97u,0xc027d3beu,0xbfdcfaa8u,0xbfddbb8eu,0xbfe705deu,0xbfd0c9f8u,0xbfd18adeu,0xbfdad52cu,0xbf684cf2u,0xbf69cebeu,0xbf7c635cu,0xc00ae253u,
        0xc00b42c6u,0xc00fe7eeu,0xbfffe87cu,0xc00054b1u,0xc004f9d9u,0xc00450f0u,0xc004b163u,0xc009568au,0xbf83536fu,0xbf841455u,0xbf8d5ea3u,0xc0180996u,
        0xc0186a09u,0xc01d0f31u,0xbffb5c62u,0xbffc1d48u,0xc002b3ccu,0xbfabba06u,0xbfac7aecu,0xbfb5c53cu,0xbfad1905u,0xbfadd9ebu,0xbfb72439u,0xbfedb60cu,
        0xbfee76f2u,0xbff7c140u,0xc03affc3u,0xc03b6036u,0xc040055du,0xbfac3945u,0xbfacfa2bu,0xbfb64479u,0xc00a421cu,0xc00aa28fu,0xc00f47b6u,0xc02695ccu,
        0xc026f63fu,0xc02b9b66u,0xbfb5d554u,0xbfb6963au,0xbfbfe088u,0xc03374d0u,0xc033d542u,0xc0387a6au,0xbff423e0u,0xbff4e4c6u,0xbffe2f14u,0xc00abb5eu,
        0xc00b1bd1u,0xc00fc0f8u,0xc02640c7u,0xc026a13au,0xc02b4661u,0xbfbac629u,0xbfbb870fu,0xbfc4d15du,0xc00e4412u,0xc00ea485u,0xc01349acu,0xc0056845u,
        0xc005c8b8u,0xc00a6ddfu,0xbfa5f02du,0xbfa6b113u,0xbfaffb61u,0xbff09d64u,0xbff15e4au,0xbffaa898u,0xc028b826u,0xc029189au,0xc02dbdc0u,0xbff81cc1u,
        0xbff8dda7u,0xc00113fau,0xc01a5f62u,0xc01abfd5u,0xc01f64fcu,0xbfe9787cu,0xbfea3962u,0xbff383afu,0xbfd709e3u,0xbfd7cac9u,0xbfe11517u,0xbfeb1d19u,
        0xbfebddffu,0xbff5284cu,0xc0150b82u,0xc0156bf5u,0xc01a111cu,0xbfeeb8deu,0xbfef79c4u,0xbff8c412u,0xc01ad76du,0xc01b37e0u,0xc01fdd07u,0xbfeeeff2u,
        0xbfefb0d8u,0xbff8fb26u,0xbf9142adu,0xbf920393u,0xbf9b4de1u,0xc00b63afu,0xc00bc422u,0xc0106949u,0xbf9e72d3u,0xbf9f33b9u,0xbfa87e07u,0xbfdc5c22u,
        0xbfdd1d08u,0xbfe66756u,0xbff237acu,0xbff2f892u,0xbffc42e1u,0xc04f5c0eu,0xc04fbc80u,0xc05461a8u,0xc027fbf2u,0xc0285c65u,0xc02d018cu,0xbf589e50u,
        0xbf5a201cu,0xbf6cb4b8u,0xc0018ca8u,0xc001ed1au,0xc0069242u,0xbf87e2e0u,0xbf88a3c6u,0xbf91ee14u,0xbfe3a7ccu,0xbfe468b2u,0xbfedb300u,0xbff5899fu,
        0xbff64a85u,0xbfff94d2u,0xc01d9ee4u,0xc01dff57u,0xc022a47eu,0xbf7964a4u,0xbf7ae670u,0xbf86bd86u,0xc01a05ddu,0xc01a6650u,0xc01f0b77u,0xbfab7a53u,
        0xbfac3b39u,0xbfb58587u,0xbffd376cu,0xbffdf852u,0xc003a150u,0xbf9516afu,0xbf95d795u,0xbf9f21e3u,0xbfe3b8b0u,0xbfe47996u,0xbfedc3e4u,0xbfaf87dau,
        0xbfb048c0u,0xbfb9930eu,0xbfbd1b2du,0xbfbddc13u,0xbfc72661u,0xc034fe51u,0xc0355ec4u,0xc03a03ebu,0xbfec70d9u,0xbfed31bfu,0xbff67c0eu,0xbfd5f2d6u,
        0xbfd6b3bcu,0xbfdffe0au,0xc01b2de0u,0xc01b8e52u,0xc020337au,0xc0029b7cu,0xc002fbefu,0xc007a116u,0xc0081a1fu,0xc0087a92u,0xc00d1fb9u,0xc0262fdau,
        0xc026904du,0xc02b3574u,0xbfe3be16u,0xbfe47efcu,0xbfedc94au,0xbfd78d64u,0xbfd84e4au,0xbfe19898u,0xbf75d3ccu,0xbf775598u,0xbf84f51au,0xc00e440au,
        0xc00ea47du,0xc01349a4u,0xc00355f5u,0xc003b668u,0xc0085b8fu,0xc007b2a6u,0xc0081319u,0xc00cb840u,0xbf8a16dbu,0xbf8ad7c1u,0xbf94220fu,0xc01b6b4du,
        0xc01bcbc0u,0xc02070e7u,0xc0010fe7u,0xc001705au,0xc0061582u,0xbfb27d74u,0xbfb33e5au,0xbfbc88a8u,0xbf98acafu,0xbf996d95u,0xbfa2b7e3u,0xbfd949b6u,
        0xbfda0a9cu,0xbfe354eau,0xc030c998u,0xc0312a0bu,0xc035cf32u,0xbf97ccefu,0xbf988dd5u,0xbfa1d823u,0xc0000bf0u,0xc0006c63u,0xc005118au,0xc01c5fa1u,
        0xc01cc014u,0xc021653bu,0xbfa168feu,0xbfa229e4u,0xbfab7432u,0xc0293ea4u,0xc0299f18u,0xc02e443eu,0xbfdfb78au,0xbfe07870u,0xbfe9c2beu,0xc0008533u,
        0xc000e5a6u,0xc0058acdu,0xc01c0a9cu,0xc01c6b0fu,0xc0211036u,0xbfa659d3u,0xbfa71ab9u,0xbfb06507u,0xc0040de7u,0xc0046e5au,0xc0091381u,0xbff66434u,
        0xbff7251au,0xc00037b4u,0xbf9183d7u,0xbf9244bdu,0xbf9b8f0bu,0xbfdc310eu,0xbfdcf1f4u,0xbfe63c42u,0xc01e81fcu,0xc01ee26eu,0xc0238796u,0xbfe3b06bu,
        0xbfe47151u,0xbfedbb9fu,0xc0102937u,0xc01089aau,0xc0152ed1u,0xbfd50c26u,0xbfd5cd0cu,0xbfdf175au,0xbfc29d8du,0xbfc35e73u,0xbfcca8c1u,0xbfd6b0c3u,
        0xbfd771a9u,0xbfe0bbf7u,0xc00ad558u,0xc00b35cbu,0xc00fdaf2u,0xbfda4c88u,0xbfdb0d6eu,0xbfe457bcu,0xc010a142u,0xc01101b5u,0xc015a6dcu,0xbfda839bu,
        0xbfdb4481u,0xbfe48ecfu,0xbf79acaeu,0xbf7b2e7au,0xbf86e18bu,0xc0012d84u,0xc0018df7u,0xc006331eu,0xbf8a067du,0xbf8ac763u,0xbf9411b1u,0xbfc7efccu,
        0xbfc8b0b2u,0xbfd1fb00u,0xbfddcb56u,0xbfde8c3cu,0xbfe7d68au,0xc04525e2u,0xc0458656u,0xc04a2b7cu,0xc01dc5c7u,0xc01e263au,0xc022cb61u,0xbf2fc5a4u,
        0xbf314770u,0xbf43dc0cu,0xbfeeacfau,0xbfef6de0u,0xbff8b82du,0xbf66ed15u,0xbf686ee1u,0xbf7b037du,0xbfcf3b76u,0xbfcffc5cu,0xbfd946aau,0xbfe11d49u,
        0xbfe1de2fu,0xbfeb287du,0xc01368b9u,0xc013c92cu,0xc0186e53u,0xbf508bf8u,0xbf520dc4u,0xbf64a260u,0xc00fcfb2u,0xc0103025u,0xc014d54cu,0xbf970dfdu,
        0xbf97cee3u,0xbfa11931u,0xbfe8cb16u,0xbfe98bfcu,0xbff2d64au,0xbf80aa59u,0xbf816b3fu,0xbf8ab58du,0xbfcf4c5au,0xbfd00d40u,0xbfd9578eu,0xbf9b1b84u,
        0xbf9bdc6au,0xbfa526b8u,0xbfa8aed7u,0xbfa96fbdu,0xbfb2ba0bu,0xc02ac826u,0xc02b2899u,0xc02fcdc0u,0xbfd80483u,0xbfd8c569u,0xbfe20fb7u,0xbfc18680u,
        0xbfc24766u,0xbfcb91b4u,0xc010f7b4u,0xc0115828u,0xc015fd4eu,0xbff0caa2u,0xbff18b88u,0xbffad5d6u,0xbffbc7eau,0xbffc88d0u,0xc002e98fu,0xc01bf9afu,
        0xc01c5a22u,0xc020ff49u,0xbfcf51c0u,0xbfd012a6u,0xbfd95cf4u,0xbfc3210eu,0xbfc3e1f4u,0xbfcd2c42u,0xbf4cfb20u,0xbf4e7cecu,0xbf611188u,0xc0040ddfu,
        0xc0046e52u,0xc0091379u,0xbff23f93u,0xbff30079u,0xbffc4ac7u,0xbffaf8f5u,0xbffbb9dbu,0xc0028215u,0xbf6b550au,0xbf6cd6d6u,0xbf7f6b72u,0xc0113522u,
        0xc0119595u,0xc0163abcu,0xbfedb379u,0xbfee745fu,0xbff7beadu,0xbf9e111eu,0xbf9ed204u,0xbfa81c52u,0xbfa9d05fu,0xbfaa9145u,0xbfb3db93u,0xbfea6d66u,
        0xbfeb2e4cu,0xbff4789au,0xc0395b70u,0xc039bbe3u,0xc03e610au,0xbfa8f09fu,0xbfa9b185u,0xbfb2fbd3u,0xc0089dc8u,0xc008fe3cu,0xc00da363u,0xc024f179u,
        0xc02551ecu,0xc029f713u,0xbfb28caeu,0xbfb34d94u,0xbfbc97e2u,0xc031d07cu,0xc03230f0u,0xc036d616u,0xbff0db3au,0xbff19c20u,0xbffae66eu,0xc009170bu,
        0xc009777eu,0xc00e1ca5u,0xc0249c74u,0xc024fce7u,0xc029a20eu,0xbfb77d83u,0xbfb83e69u,0xbfc188b7u,0xc00c9fbfu,0xc00d0032u,0xc011a559u,0xc003c3f2u,
        0xc0042465u,0xc008c98cu,0xbfa2a787u,0xbfa3686du,0xbfacb2bbu,0xbfed54beu,0xbfee15a4u,0xbff75ff2u,0xc02713d4u,0xc0277446u,0xc02c196eu,0xbff4d41bu,
        0xbff59501u,0xbffedf4fu,0xc018bb0fu,0xc0191b82u,0xc01dc0a9u,0xbfe62fd6u,0xbfe6f0bcu,0xbff03b0au,0xbfd3c13du,0xbfd48223u,0xbfddcc71u,0xbfe7d473u,
        0xbfe89559u,0xbff1dfa6u,0xc0136730u,0xc013c7a3u,0xc0186cc9u,0xbfeb7038u,0xbfec311eu,0xbff57b6cu,0xc019331au,0xc019938du,0xc01e38b4u,0xbfeba74cu,
        0xbfec6832u,0xbff5b280u,0xbf8dfa07u,0xbf8ebaedu,0xbf98053bu,0xc009bf5cu,0xc00a1fcfu,0xc00ec4f6u,0xbf9b2a2du,0xbf9beb13u,0xbfa53561u,0xbfd9137cu,
        0xbfd9d462u,0xbfe31eb0u,0xbfeeef06u,0xbfefafecu,0xbff8fa3au,0xc04db7bau,0xc04e182eu,0xc052bd54u,0xc026579fu,0xc026b812u,0xc02b5d39u,0xbf520d04u,
        0xbf538ed0u,0xbf66236cu,0xbfffd0a9u,0xc00048c8u,0xc004edeeu,0xbf849a3au,0xbf855b20u,0xbf8ea56eu,0xbfe05f26u,0xbfe1200cu,0xbfea6a5au,0xbff240f9u,
        0xbff301dfu,0xbffc4c2du,0xc01bfa91u,0xc01c5b04u,0xc021002bu,0xbf72d358u,0xbf745524u,0xbf8374e0u,0xc018618au,0xc018c1fdu,0xc01d6724u,0xbfa831adu,
        0xbfa8f293u,0xbfb23ce1u,0xbff9eec6u,0xbffaafacu,0xc001fcfdu,0xbf91ce09u,0xbf928eefu,0xbf9bd93du,0xbfe0700au,0xbfe130f0u,0xbfea7b3eu,0xbfac3f34u,
        0xbfad001au,0xbfb64a68u,0xbfb9d287u,0xbfba936du,0xbfc3ddbbu,0xc03359feu,0xc033ba71u,0xc0385f98u,0xbfe92833u,0xbfe9e919u,0xbff33368u,0xbfd2aa30u,
        0xbfd36b16u,0xbfdcb564u,0xc019898cu,0xc019ea00u,0xc01e8f26u,0xc000f729u,0xc001579cu,0xc005fcc3u,0xc00675ccu,0xc006d63fu,0xc00b7b66u,0xc0248b87u,
        0xc024ebfau,0xc0299121u,0xbfe07570u,0xbfe13656u,0xbfea80a4u,0xbfd444beu,0xbfd505a4u,0xbfde4ff2u,0xbf6f4280u,0xbf70c44cu,0xbf81ac74u,0xc00c9fb7u,
        0xc00d002au,0xc011a551u,0xc001b1a2u,0xc0021215u,0xc006b73cu,0xc0060e53u,0xc0066ec6u,0xc00b13edu,0xbf86ce35u,0xbf878f1bu,0xbf90d969u,0xc019c6fau,
        0xc01a276du,0xc01ecc94u,0xbffed729u,0xbfff980fu,0xc004712fu,0xbfaf34ceu,0xbfaff5b4u,0xbfb94002u,0xbfa9d05fu,0xbfaa9145u,0xbfb3db93u,0xbfea6d66u,
        0xbfeb2e4cu,0xbff4789au,0xc0395b70u,0xc039bbe3u,0xc03e610au,0xbfa8f09fu,0xbfa9b185u,0xbfb2fbd3u,0xc0089dc8u,0xc008fe3cu,0xc00da363u,0xc024f179u,
        0xc02551ecu,0xc029f713u,0xbfb28caeu,0xbfb34d94u,0xbfbc97e2u,0xc031d07cu,0xc03230f0u,0xc036d616u,0xbff0db3au,0xbff19c20u,0xbffae66eu,0xc009170bu,
        0xc009777eu,0xc00e1ca5u,0xc0249c74u,0xc024fce7u,0xc029a20eu,0xbfb77d83u,0xbfb83e69u,0xbfc188b7u,0xc00c9fbfu,0xc00d0032u,0xc011a559u,0xc003c3f2u,
        0xc0042465u,0xc008c98cu,0xbfa2a787u,0xbfa3686du,0xbfacb2bbu,0xbfed54beu,0xbfee15a4u,0xbff75ff2u,0xc02713d4u,0xc0277446u,0xc02c196eu,0xbff4d41bu,
        0xbff59501u,0xbffedf4fu,0xc018bb0fu,0xc0191b82u,0xc01dc0a9u,0xbfe62fd6u,0xbfe6f0bcu,0xbff03b0au,0xbfd3c13du,0xbfd48223u,0xbfddcc71u,0xbfe7d473u,
        0xbfe89559u,0xbff1dfa6u,0xc0136730u,0xc013c7a3u,0xc0186cc9u,0xbfeb7038u,0xbfec311eu,0xbff57b6cu,0xc019331au,0xc019938du,0xc01e38b4u,0xbfeba74cu,
        0xbfec6832u,0xbff5b280u,0xbf8dfa07u,0xbf8ebaedu,0xbf98053bu,0xc009bf5cu,0xc00a1fcfu,0xc00ec4f6u,0xbf9b2a2du,0xbf9beb13u,0xbfa53561u,0xbfd9137cu,
        0xbfd9d462u,0xbfe31eb0u,0xbfeeef06u,0xbfefafecu,0xbff8fa3au,0xc04db7bau,0xc04e182eu,0xc052bd54u,0xc026579fu,0xc026b812u,0xc02b5d39u,0xbf520d04u,
        0xbf538ed0u,0xbf66236cu,0xbfffd0a9u,0xc00048c8u,0xc004edeeu,0xbf849a3au,0xbf855b20u,0xbf8ea56eu,0xbfe05f26u,0xbfe1200cu,0xbfea6a5au,0xbff240f9u,
        0xbff301dfu,0xbffc4c2du,0xc01bfa91u,0xc01c5b04u,0xc021002bu,0xbf72d358u,0xbf745524u,0xbf8374e0u,0xc018618au,0xc018c1fdu,0xc01d6724u,0xbfa831adu,
        0xbfa8f293u,0xbfb23ce1u,0xbff9eec6u,0xbffaafacu,0xc001fcfdu,0xbf91ce09u,0xbf928eefu,0xbf9bd93du,0xbfe0700au,0xbfe130f0u,0xbfea7b3eu,0xbfac3f34u,
        0xbfad001au,0xbfb64a68u,0xbfb9d287u,0xbfba936du,0xbfc3ddbbu,0xc03359feu,0xc033ba71u,0xc0385f98u,0xbfe92833u,0xbfe9e919u,0xbff33368u,0xbfd2aa30u,
        0xbfd36b16u,0xbfdcb564u,0xc019898cu,0xc019ea00u,0xc01e8f26u,0xc000f729u,0xc001579cu,0xc005fcc3u,0xc00675ccu,0xc006d63fu,0xc00b7b66u,0xc0248b87u,
        0xc024ebfau,0xc0299121u,0xbfe07570u,0xbfe13656u,0xbfea80a4u,0xbfd444beu,0xbfd505a4u,0xbfde4ff2u,0xbf6f4280u,0xbf70c44cu,0xbf81ac74u,0xc00c9fb7u,
        0xc00d002au,0xc011a551u,0xc001b1a2u,0xc0021215u,0xc006b73cu,0xc0060e53u,0xc0066ec6u,0xc00b13edu,0xbf86ce35u,0xbf878f1bu,0xbf90d969u,0xc019c6fau,
        0xc01a276du,0xc01ecc94u,0xbffed729u,0xbfff980fu,0xc004712fu,0xbfaf34ceu,0xbfaff5b4u,0xbfb94002u,0xbfa9d05fu,0xbfaa9145u,0xbfb3db93u,0xbfea6d66u,
        0xbfeb2e4cu,0xbff4789au,0xc0395b70u,0xc039bbe3u,0xc03e610au,0xbfa8f09fu,0xbfa9b185u,0xbfb2fbd3u,0xc0089dc8u,0xc008fe3cu,0xc00da363u,0xc024f179u,
        0xc02551ecu,0xc029f713u,0xbfb28caeu,0xbfb34d94u,0xbfbc97e2u,0xc031d07cu,0xc03230f0u,0xc036d616u,0xbff0db3au,0xbff19c20u,0xbffae66eu,0xc009170bu,
        0xc009777eu,0xc00e1ca5u,0xc0249c74u,0xc024fce7u,0xc029a20eu,0xbfb77d83u,0xbfb83e69u,0xbfc188b7u,0xc00c9fbfu,0xc00d0032u,0xc011a559u,0xc003c3f2u,
        0xc0042465u,0xc008c98cu,0xbfa2a787u,0xbfa3686du,0xbfacb2bbu,0xbfed54beu,0xbfee15a4u,0xbff75ff2u,0xc02713d4u,0xc0277446u,0xc02c196eu,0xbff4d41bu,
        0xbff59501u,0xbffedf4fu,0xc018bb0fu,0xc0191b82u,0xc01dc0a9u,0xbfe62fd6u,0xbfe6f0bcu,0xbff03b0au,0xbfd3c13du,0xbfd48223u,0xbfddcc71u,0xbfe7d473u,
        0xbfe89559u,0xbff1dfa6u,0xc0136730u,0xc013c7a3u,0xc0186cc9u,0xbfeb7038u,0xbfec311eu,0xbff57b6cu,0xc019331au,0xc019938du,0xc01e38b4u,0xbfeba74cu,
        0xbfec6832u,0xbff5b280u,0xbf8dfa07u,0xbf8ebaedu,0xbf98053bu,0xc009bf5cu,0xc00a1fcfu,0xc00ec4f6u,0xbf9b2a2du,0xbf9beb13u,0xbfa53561u,0xbfd9137cu,
        0xbfd9d462u,0xbfe31eb0u,0xbfeeef06u,0xbfefafecu,0xbff8fa3au,0xc04db7bau,0xc04e182eu,0xc052bd54u,0xc026579fu,0xc026b812u,0xc02b5d39u,0xbf520d04u,
        0xbf538ed0u,0xbf66236cu,0xbfffd0a9u,0xc00048c8u,0xc004edeeu,0xbf849a3au,0xbf855b20u,0xbf8ea56eu,0xbfe05f26u,0xbfe1200cu,0xbfea6a5au,0xbff240f9u,
        0xbff301dfu,0xbffc4c2du,0xc01bfa91u,0xc01c5b04u,0xc021002bu,0xbf72d358u,0xbf745524u,0xbf8374e0u,0xc018618au,0xc018c1fdu,0xc01d6724u,0xbfa831adu,
        0xbfa8f293u,0xbfb23ce1u,0xbff9eec6u,0xbffaafacu,0xc001fcfdu,0xbf91ce09u,0xbf928eefu,0xbf9bd93du,0xbfe0700au,0xbfe130f0u,0xbfea7b3eu,0xbfac3f34u,
        0xbfad001au,0xbfb64a68u,0xbfb9d287u,0xbfba936du,0xbfc3ddbbu,0xc03359feu,0xc033ba71u,0xc0385f98u,0xbfe92833u,0xbfe9e919u,0xbff33368u,0xbfd2aa30u,
        0xbfd36b16u,0xbfdcb564u,0xc019898cu,0xc019ea00u,0xc01e8f26u,0xc000f729u,0xc001579cu,0xc005fcc3u,0xc00675ccu,0xc006d63fu,0xc00b7b66u,0xc0248b87u,
        0xc024ebfau,0xc0299121u,0xbfe07570u,0xbfe13656u,0xbfea80a4u,0xbfd444beu,0xbfd505a4u,0xbfde4ff2u,0xbf6f4280u,0xbf70c44cu,0xbf81ac74u,0xc00c9fb7u,
        0xc00d002au,0xc011a551u,0xc001b1a2u,0xc0021215u,0xc006b73cu,0xc0060e53u,0xc0066ec6u,0xc00b13edu,0xbf86ce35u,0xbf878f1bu,0xbf90d969u,0xc019c6fau,
        0xc01a276du,0xc01ecc94u,0xbffed729u,0xbfff980fu,0xc004712fu,0xbfaf34ceu,0xbfaff5b4u,0xbfb94002u,0xbfa9d05fu,0xbfaa9145u,0xbfb3db93u,0xbfea6d66u,
        0xbfeb2e4cu,0xbff4789au,0xc0395b70u,0xc039bbe3u,0xc03e610au,0xbfa8f09fu,0xbfa9b185u,0xbfb2fbd3u,0xc0089dc8u,0xc008fe3cu,0xc00da363u,0xc024f179u,
        0xc02551ecu,0xc029f713u,0xbfb28caeu,0xbfb34d94u,0xbfbc97e2u,0xc031d07cu,0xc03230f0u,0xc036d616u,0xbff0db3au,0xbff19c20u,0xbffae66eu,0xc009170bu,
        0xc009777eu,0xc00e1ca5u,0xc0249c74u,0xc024fce7u,0xc029a20eu,0xbfb77d83u,0xbfb83e69u,0xbfc188b7u,0xc00c9fbfu,0xc00d0032u,0xc011a559u,0xc003c3f2u,
        0xc0042465u,0xc008c98cu,0xbfa2a787u,0xbfa3686du,0xbfacb2bbu,0xbfed54beu,0xbfee15a4u,0xbff75ff2u,0xc02713d4u,0xc0277446u,0xc02c196eu,0xbff4d41bu,
        0xbff59501u,0xbffedf4fu,0xc018bb0fu,0xc0191b82u,0xc01dc0a9u,0xbfe62fd6u,0xbfe6f0bcu,0xbff03b0au,0xbfd3c13du,0xbfd48223u,0xbfddcc71u,0xbfe7d473u,
        0xbfe89559u,0xbff1dfa6u,0xc0136730u,0xc013c7a3u,0xc0186cc9u,0xbfeb7038u,0xbfec311eu,0xbff57b6cu,0xc019331au,0xc019938du,0xc01e38b4u,0xbfeba74cu,
        0xbfec6832u,0xbff5b280u,0xbf8dfa07u,0xbf8ebaedu,0xbf98053bu,0xc009bf5cu,0xc00a1fcfu,0xc00ec4f6u,0xbf9b2a2du,0xbf9beb13u,0xbfa53561u,0xbfd9137cu,
        0xbfd9d462u,0xbfe31eb0u,0xbfeeef06u,0xbfefafecu,0xbff8fa3au,0xc04db7bau,0xc04e182eu,0xc052bd54u,0xc026579fu,0xc026b812u,0xc02b5d39u,0xbf520d04u,
        0xbf538ed0u,0xbf66236cu,0xbfffd0a9u,0xc00048c8u,0xc004edeeu,0xbf849a3au,0xbf855b20u,0xbf8ea56eu,0xbfe05f26u,0xbfe1200cu,0xbfea6a5au,0xbff240f9u,
        0xbff301dfu,0xbffc4c2du,0xc01bfa91u,0xc01c5b04u,0xc021002bu,0xbf72d358u,0xbf745524u,0xbf8374e0u,0xc018618au,0xc018c1fdu,0xc01d6724u,0xbfa831adu,
        0xbfa8f293u,0xbfb23ce1u,0xbff9eec6u,0xbffaafacu,0xc001fcfdu,0xbf91ce09u,0xbf928eefu,0xbf9bd93du,0xbfe0700au,0xbfe130f0u,0xbfea7b3eu,0xbfac3f34u,
        0xbfad001au,0xbfb64a68u,0xbfb9d287u,0xbfba936du,0xbfc3ddbbu,0xc03359feu,0xc033ba71u,0xc0385f98u,0xbfe92833u,0xbfe9e919u,0xbff33368u,0xbfd2aa30u,
        0xbfd36b16u,0xbfdcb564u,0xc019898cu,0xc019ea00u,0xc01e8f26u,0xc000f729u,0xc001579cu,0xc005fcc3u,0xc00675ccu,0xc006d63fu,0xc00b7b66u,0xc0248b87u,
        0xc024ebfau,0xc0299121u,0xbfe07570u,0xbfe13656u,0xbfea80a4u,0xbfd444beu,0xbfd505a4u,0xbfde4ff2u,0xbf6f4280u,0xbf70c44cu,0xbf81ac74u,0xc00c9fb7u,
        0xc00d002au,0xc011a551u,0xc001b1a2u,0xc0021215u,0xc006b73cu,0xc0060e53u,0xc0066ec6u,0xc00b13edu,0xbf86ce35u,0xbf878f1bu,0xbf90d969u,0xc019c6fau,
        0xc01a276du,0xc01ecc94u,0xbffed729u,0xbfff980fu,0xc004712fu,0xbfaf34ceu,0xbfaff5b4u,0xbfb94002u,0xbfa9d05fu,0xbfaa9145u,0xbfb3db93u,0xbfea6d66u,
        0xbfeb2e4cu,0xbff4789au,0xc0395b70u,0xc039bbe3u,0xc03e610au,0xbfa8f09fu,0xbfa9b185u,0xbfb2fbd3u,0xc0089dc8u,0xc008fe3cu,0xc00da363u,0xc024f179u,
        0xc02551ecu,0xc029f713u,0xbfb28caeu,0xbfb34d94u,0xbfbc97e2u,0xc031d07cu,0xc03230f0u,0xc036d616u,0xbff0db3au,0xbff19c20u,0xbffae66eu,0xc009170bu,
        0xc009777eu,0xc00e1ca5u,0xc0249c74u,0xc024fce7u,0xc029a20eu,0xbfb77d83u,0xbfb83e69u,0xbfc188b7u,0xc00c9fbfu,0xc00d0032u,0xc011a559u,0xc003c3f2u,
        0xc0042465u,0xc008c98cu,0xbfa2a787u,0xbfa3686du,0xbfacb2bbu,0xbfed54beu,0xbfee15a4u,0xbff75ff2u,0xc02713d4u,0xc0277446u,0xc02c196eu,0xbff4d41bu,
        0xbff59501u,0xbffedf4fu,0xc018bb0fu,0xc0191b82u,0xc01dc0a9u,0xbfe62fd6u,0xbfe6f0bcu,0xbff03b0au,0xbfd3c13du,0xbfd48223u,0xbfddcc71u,0xbfe7d473u,
        0xbfe89559u,0xbff1dfa6u,0xc0136730u,0xc013c7a3u,0xc0186cc9u,0xbfeb7038u,0xbfec311eu,0xbff57b6cu,0xc019331au,0xc019938du,0xc01e38b4u,0xbfeba74cu,
        0xbfec6832u,0xbff5b280u,0xbf8dfa07u,0xbf8ebaedu,0xbf98053bu,0xc009bf5cu,0xc00a1fcfu,0xc00ec4f6u,0xbf9b2a2du,0xbf9beb13u,0xbfa53561u,0xbfd9137cu,
        0xbfd9d462u,0xbfe31eb0u,0xbfeeef06u,0xbfefafecu,0xbff8fa3au,0xc04db7bau,0xc04e182eu,0xc052bd54u,0xc026579fu,0xc026b812u,0xc02b5d39u,0xbf520d04u,
        0xbf538ed0u,0xbf66236cu,0xbfffd0a9u,0xc00048c8u,0xc004edeeu,0xbf849a3au,0xbf855b20u,0xbf8ea56eu,0xbfe05f26u,0xbfe1200cu,0xbfea6a5au,0xbff240f9u,
        0xbff301dfu,0xbffc4c2du,0xc01bfa91u,0xc01c5b04u,0xc021002bu,0xbf72d358u,0xbf745524u,0xbf8374e0u,0xc018618au,0xc018c1fdu,0xc01d6724u,0xbfa831adu,
        0xbfa8f293u,0xbfb23ce1u,0xbff9eec6u,0xbffaafacu,0xc001fcfdu,0xbf91ce09u,0xbf928eefu,0xbf9bd93du,0xbfe0700au,0xbfe130f0u,0xbfea7b3eu,0xbfac3f34u,
        0xbfad001au,0xbfb64a68u,0xbfb9d287u,0xbfba936du,0xbfc3ddbbu,0xc03359feu,0xc033ba71u,0xc0385f98u,0xbfe92833u,0xbfe9e919u,0xbff33368u,0xbfd2aa30u,
        0xbfd36b16u,0xbfdcb564u,0xc019898cu,0xc019ea00u,0xc01e8f26u,0xc000f729u,0xc001579cu,0xc005fcc3u,0xc00675ccu,0xc006d63fu,0xc00b7b66u,0xc0248b87u,
        0xc024ebfau,0xc0299121u,0xbfe07570u,0xbfe13656u,0xbfea80a4u,0xbfd444beu,0xbfd505a4u,0xbfde4ff2u,0xbf6f4280u,0xbf70c44cu,0xbf81ac74u,0xc00c9fb7u,
        0xc00d002au,0xc011a551u,0xc001b1a2u,0xc0021215u,0xc006b73cu,0xc0060e53u,0xc0066ec6u,0xc00b13edu,0xbf86ce35u,0xbf878f1bu,0xbf90d969u,0xc019c6fau,
        0xc01a276du,0xc01ecc94u,0xbffed729u,0xbfff980fu,0xc004712fu,0xbfaf34ceu,0xbfaff5b4u,0xbfb94002u,0xbfa9d05fu,0xbfaa9145u,0xbfb3db93u,0xbfea6d66u,
        0xbfeb2e4cu,0xbff4789au,0xc0395b70u,0xc039bbe3u,0xc03e610au,0xbfa8f09fu,0xbfa9b185u,0xbfb2fbd3u,0xc0089dc8u,0xc008fe3cu,0xc00da363u,0xc024f179u,
        0xc02551ecu,0xc029f713u,0xbfb28caeu,0xbfb34d94u,0xbfbc97e2u,0xc031d07cu,0xc03230f0u,0xc036d616u,0xbff0db3au,0xbff19c20u,0xbffae66eu,0xc009170bu,
        0xc009777eu,0xc00e1ca5u,0xc0249c74u,0xc024fce7u,0xc029a20eu,0xbfb77d83u,0xbfb83e69u,0xbfc188b7u,0xc00c9fbfu,0xc00d0032u,0xc011a559u,0xc003c3f2u,
        0xc0042465u,0xc008c98cu,0xbfa2a787u,0xbfa3686du,0xbfacb2bbu,0xbfed54beu,0xbfee15a4u,0xbff75ff2u,0xc02713d4u,0xc0277446u,0xc02c196eu,0xbff4d41bu,
        0xbff59501u,0xbffedf4fu,0xc018bb0fu,0xc0191b82u,0xc01dc0a9u,0xbfe62fd6u,0xbfe6f0bcu,0xbff03b0au,0xbfd3c13du,0xbfd48223u,0xbfddcc71u,0xbfe7d473u,
        0xbfe89559u,0xbff1dfa6u,0xc0136730u,0xc013c7a3u,0xc0186cc9u,0xbfeb7038u,0xbfec311eu,0xbff57b6cu,0xc019331au,0xc019938du,0xc01e38b4u,0xbfeba74cu,
        0xbfec6832u,0xbff5b280u,0xbf8dfa07u,0xbf8ebaedu,0xbf98053bu,0xc009bf5cu,0xc00a1fcfu,0xc00ec4f6u,0xbf9b2a2du,0xbf9beb13u,0xbfa53561u,0xbfd9137cu,
        0xbfd9d462u,0xbfe31eb0u,0xbfeeef06u,0xbfefafecu,0xbff8fa3au,0xc04db7bau,0xc04e182eu,0xc052bd54u,0xc026579fu,0xc026b812u,0xc02b5d39u,0xbf520d04u,
        0xbf538ed0u,0xbf66236cu,0xbfffd0a9u,0xc00048c8u,0xc004edeeu,0xbf849a3au,0xbf855b20u,0xbf8ea56eu,0xbfe05f26u,0xbfe1200cu,0xbfea6a5au,0xbff240f9u,
        0xbff301dfu,0xbffc4c2du,0xc01bfa91u,0xc01c5b04u,0xc021002bu,0xbf72d358u,0xbf745524u,0xbf8374e0u,0xc018618au,0xc018c1fdu,0xc01d6724u,0xbfa831adu,
        0xbfa8f293u,0xbfb23ce1u,0xbff9eec6u,0xbffaafacu,0xc001fcfdu,0xbf91ce09u,0xbf928eefu,0xbf9bd93du,0xbfe0700au,0xbfe130f0u,0xbfea7b3eu,0xbfac3f34u,
        0xbfad001au,0xbfb64a68u,0xbfb9d287u,0xbfba936du,0xbfc3ddbbu,0xc03359feu,0xc033ba71u,0xc0385f98u,0xbfe92833u,0xbfe9e919u,0xbff33368u,0xbfd2aa30u,
        0xbfd36b16u,0xbfdcb564u,0xc019898cu,0xc019ea00u,0xc01e8f26u,0xc000f729u,0xc001579cu,0xc005fcc3u,0xc00675ccu,0xc006d63fu,0xc00b7b66u,0xc0248b87u,
        0xc024ebfau,0xc0299121u,0xbfe07570u,0xbfe13656u,0xbfea80a4u,0xbfd444beu,0xbfd505a4u,0xbfde4ff2u,0xbf6f4280u,0xbf70c44cu,0xbf81ac74u,0xc00c9fb7u,
        0xc00d002au,0xc011a551u,0xc001b1a2u,0xc0021215u,0xc006b73cu,0xc0060e53u,0xc0066ec6u,0xc00b13edu,0xbf86ce35u,0xbf878f1bu,0xbf90d969u,0xc019c6fau,
        0xc01a276du,0xc01ecc94u,0xbffed729u,0xbfff980fu,0xc004712fu,0xbfaf34ceu,0xbfaff5b4u,0xbfb94002u,0x3e1ca9e4u,0x3d5b2940u,0x3d045787u,0xbd125511u,
        0x3d75264eu,0x3d91879cu,0x3da19b8au,0x3db12e2eu,0xbd84bde1u,0xbe0353d8u,0x3d0dcc2au,0x3bbbf622u,0xbc064bc2u,0xba1b6a60u,0xbd823860u,0xbd4cb459u,
        0xbbf8db00u,0x3a40d380u,0x3dd48793u,0x3c5d6433u,0x3da893c6u,0x3c8fd8e6u,0x3d7d6c1eu,0x3d31307eu,0x3cf33d52u,0x3d3e8c29u,0xbc72aef7u,0xbd9986edu,
        0x3d1611fau,0xbcb4bfebu,0xbd6b2b5cu,0xbd263ddcu,0xbc5e82ebu,0x3b58d2b0u,0xbbb6ac80u,0xbcddb6d8u,0x3e827cc6u,0x3dc4c480u,0x3e2c7b06u,0x3dcda368u,
        0x3e011cfeu,0x3e044b66u,0x3e391d6du,0x3e042f07u,0x3d920c67u,0x3c013210u,0x3dce8ceau,0x3d82ce93u,0x3dbfd5d8u,0x3d2bf216u,0x3d9491e9u,0x3db073c4u,
        0x3d70324au,0x3d7121afu,0x3df4a40du,0xbbf61de0u,0x3d536aaau,0x3c9bb07du,0x3e213319u,0x3dc6feaau,0x3d39d79du,0x3cd0dec0u,0xbd3a68a0u,0xbd969107u,
        0x3e075c90u,0x3d026ce0u,0xbd2af268u,0xbd7c5aa5u,0xbd355d9du,0x3b9bc7b4u,0x3db8455bu,0x3cdbe2d2u,0x3df7ae54u,0x3d81db44u,0x3db9b303u,0x3d209000u,
        0x3cd973e8u,0x3dd3090bu,0x3d3fec2cu,0x3dc574d2u,0xbbd36a20u,0xbd5a6a4du,0x3aabfa00u,0x3d1a81a2u,0xbd24dddau,0x3c187e7cu,0xbbab1208u,0x3ccc6171u,
        0xbd2787bau,0x3d06062cu,0xbd141dbcu,0xbdd9e1dcu,0xbd59ec52u,0xbdb2c0beu,0x3c6a7e88u,0x3a920a40u,0xbde1c71cu,0xbd96484eu,0xbe19efe7u,0xbe381ef2u,
        0xbc32ea08u,0xbd838011u,0xbe4a1610u,0xbe2456a8u,0xbe18ad26u,0xbdcff062u,0xbd59a20cu,0xbd8dbdccu,0x3df1bdebu,0x3b505370u,0x3d56f4fau,0x3c69e152u,
        0x3df02a78u,0x3da01892u,0x3d340b5au,0x3d143853u,0xbd36de50u,0xbda040fcu,0x3dbc7d66u,0x3c5282c5u,0xbd30beacu,0xbd5091b2u,0xbd31d34cu,0x37c86400u,
        0x3d4c1343u,0x3c0094ecu,0x3e1b1f9cu,0x3cde573du,0x3dbc5e36u,0x3d63448fu,0x3e3b2d08u,0x3e0c2a26u,0x3d9e86fau,0x3d765ebau,0xbba8b6ecu,0xbd17b5beu,
        0x3e21567eu,0x3d928c13u,0xbc1ef048u,0xbcdcd695u,0xbb805ed4u,0x3d28e547u,0x3dec3938u,0x3d884e58u,0x3da48dd4u,0xbce4e99cu,0xbc072148u,0xbd39e36du,
        0x3de9dbbcu,0x3c8e95bau,0x3bcd5958u,0x3ba5f270u,0xbdd7cdceu,0xbe0d376eu,0x3db62eaau,0xbd444596u,0xbda58f6du,0xbda805dcu,0xbdd5484cu,0xbd7442b5u,
        0x3d3f75cbu,0xbd58c10du,0x3e343bddu,0x3d9f645eu,0x3dafd574u,0x3cee18a6u,0x3da48038u,0x3d7d1bf6u,0x3dd0bf7cu,0x3de2fdecu,0xbc38a186u,0xbd81f6fdu,
        0x3d61a64cu,0xbb6747d8u,0x3c72d3ccu,0x3cc263a8u,0xbc24757au,0x3c72b42cu,0x3c52fb08u,0xbc0bbfcfu,0x3ddbc467u,0x3d468bc7u,0x3d872bd4u,0x3c492dfeu,
        0x3da62b18u,0x3d8434d1u,0x3d081850u,0x3da6df72u,0xbcfef741u,0xbda45767u,0x3d64fc0du,0xba49b470u,0xbd5cb1b4u,0xbbb85910u,0xbcf4e13bu,0xbb013c88u,
        0x3c60520cu,0xbbbd1240u,0x3e52d624u,0x3de6b54eu,0x3df7b7b2u,0x3d728df8u,0x3e3e4adbu,0x3ddc71acu,0x3e06fa04u,0x3e15276eu,0x3cc33833u,0xbd086c56u,
        0x3e247452u,0x3d2d52e6u,0x3d371e0cu,0x3d6fd3b4u,0x3ccd4e39u,0x3d382eb0u,0x3df274dfu,0x3d18d76fu,0x3e4f89c8u,0x3dbd6ba8u,0x3dcccbe7u,0x3d305a0du,
        0x3e3643ffu,0x3e0996feu,0x3e03ada9u,0x3e00829bu,0x3b3c4848u,0xbd4aa040u,0x3e1c6d76u,0x3d8d65c3u,0x3d29ec9eu,0x3d1d4066u,0x3b867c3cu,0x3cebf58bu,
        0x3de26727u,0x3d832808u,0x3e027decu,0x3caa233fu,0x3da6f24fu,0x3d646217u,0x3e1a1c99u,0x3de73623u,0x3d5a8733u,0x3d5c44bbu,0xbc7fbaadu,0xbd169836u,
        0x3e004610u,0x3d42dbd2u,0xbd0a42d2u,0xbd08854au,0xbc6b8ea1u,0x3d2a02cfu,0x3daa185bu,0x3d2e605cu,0x3e1f9e56u,0x3d9e587eu,0x3e0ef06au,0x3d9bdc89u,
        0x3e4ba582u,0x3e4331b6u,0x3da7846eu,0x3de1f20cu,0x3d2dee5cu,0xbc868276u,0x3e31cefau,0x3e004d99u,0xbbae0944u,0x3cbe3424u,0x3d32f960u,0x3d7d59cau,
        0x3e069517u,0x3df65d77u,0x3e688564u,0x3df5f8e6u,0x3e34e8d0u,0x3e2a832du,0x3e1cf2abu,0x3e4861a2u,0x3e1ca945u,0x3e1cc93au,0x3da2e7fbu,0x3d978933u,
        0x3e031c22u,0x3e057d85u,0x3d86ed87u,0x3d872d72u,0x3da56d7du,0x3e1beb5bu,0x3dafc47eu,0x3e005ea7u,0x3e76fe66u,0x3e08fa7bu,0x3e6ea19eu,0x3e823883u,
        0x3e64694cu,0x3e6f5fffu,0x3e2b2247u,0x3e2ac742u,0x3e0b2cccu,0x3e25b272u,0x3e4a92c3u,0x3e2c7be2u,0x3da3df8cu,0x3da32981u,0x3e0c6f8du,0x3e75d934u,
        0x3e1f58e0u,0x3e275d05u,0x3e84e388u,0x3e2f97a2u,0x3e5b1ad4u,0x3e24321du,0x3e1a101au,0x3e4527e2u,0x3e3deaf2u,0x3e516469u,0x3def4c04u,0x3d8ae713u,
        0x3e003991u,0x3e0243c5u,0x3dc970e1u,0x3df063cfu,0x3df1d186u,0x3e159a4bu,0x3da9ff5du,0x3dfa49cfu,0x3e367023u,0x3d9711fdu,0x3dea0b12u,0x3d9ab399u,
        0x3e008952u,0x3e34b04au,0x3dd52808u,0x3ddaab8bu,0x3c8c85b7u,0xbc8b2636u,0x3dcd6592u,0x3de3985bu,0x3c8b0c14u,0x3ca11a22u,0x3c969bbdu,0x3d7b07eau,
        0x3d6de399u,0x3dd95aa0u,0x3daea61eu,0x3d2c536cu,0x3d23af9eu,0xbd473a4fu,0x3d6d289bu,0x3da910f5u,0x3c376f00u,0x3d99c344u,0xbd6a23acu,0xbe108d27u,
        0x3d05ce77u,0x3c8d22edu,0xbd9b7722u,0xbc450df4u,0xbd6518a8u,0xbd80ccccu,0xbc1c644cu,0x3c485800u,0x3e1e4f14u,0x3c9e2734u,0x3d118d7eu,0x3c546424u,
        0x3d696f55u,0x3d2e961au,0x3da4e5eau,0x3d5646b6u,0xbd7c45ccu,0xbda2f0a2u,0x3d021531u,0xbcb9f4b3u,0xbbd7f190u,0xbd0e834fu,0xbd773ac8u,0xbaa8c7e0u,
        0xbc2b4964u,0xbce2eba0u,0x3e2e208fu,0x3e3d9782u,0x3e3c9f32u,0x3de92766u,0x3e657a04u,0x3e391592u,0x3dc488dfu,0x3e5f6449u,0x3db254beu,0x3caea900u,
        0x3e4ba37bu,0x3dec62ebu,0x3c111ee4u,0x3e0631c8u,0x3db4da40u,0x3dcbf7c2u,0x3e206998u,0x3de22530u,0x3e1533bdu,0x3c65290bu,0x3d2dde3eu,0xbbcb1050u,
        0x3e06a98eu,0x3d90a939u,0x3d92af3cu,0x3d407d5fu,0xbd5ff50cu,0xbdca2e2cu,0x3dd9a60au,0x3bae0fefu,0xbc7dae36u,0xbd244ca6u,0xbd5aea08u,0xbca782a4u,
        0x3d833244u,0x39a343d0u,0x3e35719cu,0x3da08462u,0x3ddcb315u,0x3d2fcf2au,0x3ca60338u,0x3c4443c8u,0x3dd32af8u,0x3de41df0u,0x3c2e4b82u,0xbd4b2b23u,
        0xbba2c440u,0xbd5a7f82u,0x3c8317d8u,0x3cc6e3b6u,0x3c42778eu,0x3ceadfc4u,0xbd414012u,0xbd6efaf8u,0x3e885dccu,0x3e0b2cf1u,0x3e2d2585u,0x3dc2f06cu,
        0x3e0c953cu,0x3dcc0528u,0x3e44df79u,0x3e2cf9b8u,0x3d936165u,0x3b2e68c0u,0x3de57d66u,0x3d0c79ddu,0x3dd759efu,0x3da78e6du,0x3d95e6e7u,0x3da5c0c8u,
        0x3d8f09a2u,0x3ceffcceu,0x3e4ea61au,0x3e1bb3edu,0x3e45f1deu,0x3e164b24u,0x3e36ba34u,0x3e3aef40u,0x3e02c9fbu,0x3e3d80b4u,0x3dc4fa16u,0x3d5e3242u,
        0x3e1ce3abu,0x3df01646u,0x3d265de6u,0x3dc89c65u,0x3dc77f98u,0x3e07b352u,0x3de35391u,0x3de5d88bu,0x3dbc75edu,0xbcf4920cu,0x3ddabbd8u,0x3de4b11cu,
        0x3e29b8dau,0x3dc53ed9u,0x3c92f6bau,0x3b4ea160u,0x3c1e9196u,0x3c9ccfd8u,0x3e0fe251u,0x3cfdda7cu,0xbd8da754u,0xbdabeff8u,0x3c32bda2u,0x3dc78178u,
        0x3dc950ddu,0x3cd4e390u,0x3e063580u,0x3cc39f8au,0x3d6a6df9u,0x3cc57047u,0x3e176ef0u,0x3dd19c01u,0x3d696583u,0x3d6902e1u,0xbd236551u,0xbd8c2115u,
        0x3dfb30ceu,0x3d17a78fu,0xbcf6c903u,0xbcf78e48u,0xbd1e5a4eu,0x3c21636eu,0x3da4bd08u,0x3d032c19u,0x3cf76dd8u,0xbdad092eu,0xbd2e44a0u,0xbd673481u,
        0xbb0eab20u,0xbd36deacu,0xbd33b991u,0xbd52df3fu,0xbe0f05fau,0xbe188bb4u,0xbce089acu,0xbde13790u,0xbe0620e6u,0xbe0dea51u,0xbe0dc33au,0xbd90c9e4u,
        0xbd8e9630u,0xbdeb754bu,0x3e57cfb6u,0xbcc23484u,0x3d1b96f3u,0x3c57f96eu,0x3e0edd06u,0x3d555544u,0x3e0bf396u,0x3c186368u,0xbd723c56u,0xbda27df9u,
        0x3dea0cfbu,0xbc58ecbcu,0x3d4b0454u,0xbd9f5896u,0xbd6d3154u,0xba8c1d90u,0x3d939936u,0xbc956d4au,0x3e6a25f4u,0x3dcd5faau,0x3dbceb5fu,0xbbfef458u,
        0x3da31021u,0x3d138ae9u,0x3e1e49d5u,0x3e087c9cu,0xbb9fe458u,0xbdcd6c6cu,0x3d5ec61eu,0xbcf00b15u,0x3d8a2ea7u,0x3d3d286au,0xbb6f1880u,0xbcb47ba6u,
        0x3c477a4eu,0xbd0c8101u,0x3d2909ecu,0xbc8f9730u,0x3d8f5802u,0x3d1cefb1u,0x3e25ea9au,0x3df9cfe2u,0xbd066691u,0x3c7d9e10u,0xbcde468bu,0xbd5e0a9cu,
        0x3e0c1412u,0x3d680f50u,0xbdf5984bu,0xbd92b140u,0xbcd43085u,0x3cc520d3u,0x3dc1b45eu,0x3d5393d9u,0x3dbf59c2u,0xbc84dbfeu,0x3cade612u,0xbc1f16a0u,
        0x3dabce82u,0x3d85d76fu,0x3c9e860cu,0x3c898a3au,0xbd9b7020u,0xbdd15ffau,0x3d7042e1u,0x37f34e00u,0xbd8ac380u,0xbd900274u,0xbd98ea9fu,0xbcc449e0u,
        0x3c86b6aeu,0xbba2e864u,0x3de62228u,0x3d6d3975u,0x3d9ed419u,0x3d0fa978u,0x3e387816u,0x3dfed780u,0x3d1cd3d4u,0x3dba3648u,0xbca0562fu,0xbd6b50d5u,
        0x3e1ea18du,0x3d721e8cu,0xbd47f631u,0x3b7a28c0u,0xbc964029u,0x3caa945fu,0x3de6cf55u,0x3d5da316u,0x3e62dae6u,0x3d81bea4u,0x3e1702bcu,0x3e019dd2u,
        0x3e0a98d0u,0x3df89766u,0x3e16fec6u,0x3dc55832u,0x3d4e37a4u,0x3d0b7cfau,0x3de1848eu,0x3d659e58u,0x3d773114u,0x3c179980u,0x3d5342a8u,0x3de60c00u,
        0x3d8b10c8u,0x3d5122e1u,0x3e123bcau,0x3d7a3fdeu,0x3e0b0c50u,0x3dc849a8u,0x3de19399u,0x3e125394u,0x3d8cbf55u,0x3dc0b97du,0x3d1e5df8u,0x3bacc818u,
        0x3dade687u,0x3d9edeedu,0xbc9696b7u,0x3be547a8u,0x3d2368fcu,0x3dab1a04u,0x3d2ee584u,0x3d94a132u,0x3dd98deeu,0xba5d70a0u,0x3c62655cu,0xbc359370u,
        0x3db8bbadu,0x3d7ad130u,0x3d03ab5eu,0x3d03bd5au,0xbdaa9cf9u,0xbdd42f94u,0x3d850e9bu,0xbb85fa20u,0xbd611ea6u,0xbd610cacu,0xbda81778u,0xbccf8848u,
        0x3cba6b5au,0xbc14eae9u,0x3ba5e460u,0xbdbefc18u,0xbdab6a03u,0xbdce7214u,0x3c18d428u,0xbb5ed0e0u,0xbd8d59f8u,0xbd76c515u,0xbe3929d4u,0xbe45f79eu,
        0xbc824a34u,0xbd8cbec1u,0xbe1fdf7eu,0xbe16e3c6u,0xbe37e713u,0xbdeba1b8u,0xbd6e0ca4u,0xbd96fc7cu,0x3da76936u,0xbd2c33a1u,0xbc021548u,0xbd082b11u,
        0x3d793553u,0x3cc79cc0u,0x3bfb0f80u,0xbc140214u,0xbdd72c4eu,0xbe00c958u,0x3d11db2fu,0xbd27c214u,0xbda2b40au,0xbdc4e545u,0xbdd4a6ccu,0xbd428a59u,
        0xbbd862d8u,0xbd3c3d8au,0x3e29dfecu,0x3d08fc56u,0x3d745bc4u,0xbbf3d118u,0x3c009408u,0x3d1d8c08u,0x3dbc079au,0x3d8817b9u,0xbd197786u,0xbdccba38u,
        0xbc8e6a44u,0xbcdc08d7u,0x3b9a2970u,0xbca93526u,0xbd146c83u,0xbcb1b2d6u,0xbd741cacu,0xbd027fe2u,0x3e0c26edu,0x3ddc57b0u,0x3e0b3a51u,0x3dc67969u,
        0x3e48f878u,0x3e358446u,0x3d80959bu,0x3e0ff89fu,0x3d1f15fau,0x3b8fc428u,0x3e2f21f0u,0x3de54052u,0xbcc73d9du,0x3d5b1878u,0x3d2420feu,0x3da949c5u,
        0x3e03e80du,0x3ddb0297u,0x3e3cd941u,0x3c92e6c4u,0x3da90922u,0x3d47ea2fu,0x3e331b6cu,0x3ddb2ce7u,0x3de1fa44u,0x3d50a67eu,0xbc6f0413u,0xbd33101eu,
        0x3e1944e3u,0x3d2ac95au,0x3cbe5506u,0xbd142387u,0xbc5ad807u,0x3d0d8ae7u,0x3ddc1601u,0x3d164de4u,0x3d24e2c2u,0xbd64ca5du,0x3ccc8434u,0x3b102660u,
        0x3d8909f4u,0x3d32135au,0xbd0a8dbbu,0xbcbb2e82u,0xbd93c898u,0xbdb8fbf4u,0x3d2ab9c4u,0xbcb2fa33u,0xbdf7abe0u,0xbde130a3u,0xbd914316u,0xbc457388u,
        0xba0b7180u,0xbcdbf120u,0x3e0d05bcu,0x3c2c0d96u,0x3d7a77f1u,0x3bfbf158u,0x3defa485u,0x3db71cb5u,0x3d82533au,0x3d323682u,0xbd135b58u,0xbdadbe11u,
        0x3dbbf773u,0x3cc551ecu,0xbcc04720u,0xbd329384u,0xbd0e5056u,0xbbd708e8u,0x3d4b075cu,0x3c9c5b00u,0x3e263957u,0x3dd72654u,0x3e2be172u,0x3e0911d3u,
        0x3e484713u,0x3e2aee90u,0x3db4ba70u,0x3e0d5ff1u,0x3d90d93fu,0x3d294cfeu,0x3e2e708au,0x3dd014e7u,0x3a955b70u,0x3d50b5c0u,0x3d935ec1u,0x3df4f402u,
        0x3e0336a8u,0x3dc5d72cu,0x3dcafbe0u,0xbcbf135au,0x3d6b543fu,0x3966cb00u,0x3d73ca27u,0x3bd3c1f0u,0x3ccd0e88u,0x3c1ea5bcu,0xbd227f0au,0xbdbd09c1u,
        0x3d0c7003u,0xbd711836u,0xbd7e42c1u,0xbd9e904bu,0xbd1d7407u,0xbc65e1f4u,0xbc01de1cu,0xbd82c9d6u,0x3e9e2f20u,0x3e78ead0u,0x3e5e3070u,0x3ddcd4d0u,
        0x3e960460u,0x3e8a45ccu,0x3e708221u,0x3e8d5bcbu,0x3df5773au,0x3c7abd48u,0x3e89191cu,0x3e51a77bu,0x3e174fa0u,0x3e418516u,0x3df7fcbcu,0x3dbfa52cu,
        0x3e66f856u,0x3e4c889eu,0x3e394a0bu,0x3cda4690u,0x3e01a958u,0x3dc767dfu,0x3e30fb50u,0x3e02481fu,0x3ddadbd8u,0x3d745664u,0x3cf1a42bu,0x3b9eab88u,
        0x3e1724c8u,0x3d7d9008u,0x3ca1db54u,0xbce0e742u,0x3cfbba31u,0x3daa383bu,0x3dd7d5cau,0x3d691492u,0x3dc71864u,0x3b9e2580u,0xbbeb0000u,0xbd6661bfu,
        0x3d74b56eu,0x3c01fd18u,0x3cbd8096u,0x3d1af7ccu,0xbdd599a5u,0xbe185703u,0x3d0d5b4au,0xbd6b112eu,0xbd8304ddu,0xbd49d239u,0xbdd31423u,0xbd906084u,
        0xbbfc6200u,0xbd7f8ca4u,0x3d581686u,0xbc1ed614u,0x3bcec960u,0xbd10058bu,0x3d903368u,0x3d54a1a2u,0xbcaeb3eeu,0x3cbefb2eu,0xbdb9fd0fu,0xbe02bff6u,
        0x3d390cadu,0xbc5bbb48u,0xbdde11feu,0xbd82a637u,0xbdb7778du,0xbd4a64d3u,0x3b425230u,0xbc96d490u,0x3e6fa853u,0x3e238033u,0x3e5e13ceu,0x3e2a48c9u,
        0x3e42ffaeu,0x3e09a7a4u,0x3e23cc34u,0x3e454cfau,0x3df53df8u,0x3d97146bu,0x3e292926u,0x3d8d870eu,0x3d953365u,0x3dd834f1u,0x3df7c37au,0x3e1bb0f7u,
        0x3dfbde86u,0x3d834953u,0x3e28a74au,0x3a0f5d80u,0x3d4ec30au,0x3b934aa8u,0x3daffda1u,0x3d7ef4e9u,0x3db99656u,0x3d097092u,0xbd3f1040u,0xbdb4487cu,
        0x3d78a11eu,0xbb49b8a8u,0x3b662a70u,0xbd5b5973u,0xbd3a053du,0xbc1fd7ccu,0x3c977328u,0xbc045c03u,0x3df84eb4u,0x3cc229d5u,0x3d9e79a3u,0x3d0b83e2u,
        0x3dcd18e6u,0x3dc8c848u,0x3d412cecu,0x3d684806u,0xbca1c006u,0xbd6f766bu,0x3d996bd4u,0x3d06001eu,0xbd239d19u,0xbcf903fdu,0xbc97aa00u,0x3ca24934u,
        0x3d05f01eu,0x3ce3094eu,0x3e21064au,0x3d166e71u,0x3dc6dbadu,0x3d4722bcu,0x3dee574fu,0x3d84577du,0x3daa5454u,0x3d8ed0c6u,0xb7df7800u,0xbd33d790u,
        0x3dbaaa3du,0xba385e50u,0xbb810ae0u,0xbc8e50f0u,0x3a9de280u,0x3d0cc374u,0x3d486cf0u,0xbbbae77cu,0x3dbba1a2u,0xbc557480u,0x3d3bcaa0u,0xbc85cde4u,
        0x3d8d995au,0x3d2d6233u,0x3c8fa58eu,0x3ca3abf8u,0xbd5208aau,0xbddef0a0u,0x3d33d88fu,0xbcbc5c81u,0xbd8e7b9fu,0xbd897a04u,0xbd4cfda6u,0xbcfa8c74u,
        0x3ade20a0u,0xbce5536eu,0x3e2ae3c0u,0x3e1b9f2du,0x3e39c660u,0x3e0f76c6u,0x3e4b81deu,0x3e4783eau,0x3dbe0f42u,0x3e3d6bf4u,0x3daca31au,0x3d42e0ccu,
        0x3e31ab56u,0x3e049fcdu,0x3bbaa3f0u,0x3dc872e5u,0x3daf289cu,0x3e00def4u,0x3e067173u,0x3dff01dfu,0x3e70b657u,0x3e227474u,0x3e4aa8deu,0x3db6d220u,
        0x3e3dc9b0u,0x3e4a48e9u,0x3e24da38u,0x3e44413bu,0x3dce6816u,0xbb5560c0u,0x3e23f328u,0x3e0764ccu,0x3d974f6du,0x3dd61d73u,0x3dd0ed98u,0x3d99a27cu,
        0x3df1728au,0x3e0245efu,0x3dc8f9f6u,0x3ce32594u,0x3d3a8b0au,0x3c1f36bcu,0x3dd707b1u,0x3da7ae2du,0x3cc506e0u,0x3d78c5e6u,0xbd534840u,0xbda9964fu,
        0x3da35a9fu,0x3c8797ccu,0xbd81234au,0xbcd8083eu,0xbd4e3d3du,0xbb948cc8u,0x3d19cdb4u,0x3c3d41bfu,0x3e21d351u,0x3dde8f2cu,0x3e2d1154u,0x3dbb1820u,
        0x3e0883b0u,0x3e10131au,0x3dabee63u,0x3e11145du,0x3d933903u,0xba9941c0u,0x3ddd5a4eu,0x3d9a5df9u,0xbb4ed3f8u,0x3d5f8770u,0x3d95be85u,0x3d9de87cu,
        0x3d86e68au,0x3d90203eu,0x3de71430u,0xbb884118u,0x3c0d54b0u,0xbd26b121u,0x3d823b64u,0xbd3c57b4u,0x3d1eb7e4u,0x3cec55f2u,0xbdb53f0fu,0xbe086adcu,
        0x3d1d1ca4u,0xbde3f414u,0xbd461222u,0xbd6e9f0cu,0xbdb2b98du,0xbd611069u,0xbb7cae60u,0xbdee31cfu,0x3e2d686au,0x3dc678e8u,0x3e232d24u,0x3e08c3d8u,
        0x3e6c9002u,0x3e3ea70fu,0x3dc31896u,0x3e05093bu,0x3d7ee148u,0x3d281514u,0x3e52b979u,0x3df785e4u,0x3c059c98u,0x3d2f5ae8u,0x3d81f626u,0x3df4580cu,
        0x3e277f96u,0x3ded4829u,0x3d49e6aeu,0x3c117180u,0x3cb0085cu,0xbc9c9e96u,0x3d567104u,0x3d9c4982u,0xbccb139eu,0x3d2b8f7cu,0xbd9ae78eu,0xbde4a4ccu,
        0x3cde2dc0u,0x3c340a44u,0xbde529eau,0xbd393a89u,0xbd98620cu,0xbd08ae93u,0xbc7742a8u,0x3bc438d7u,0x3e1d504cu,0x3d10815bu,0x3da1547bu,0x3b484830u,
        0x3da6f917u,0x3d780542u,0x3da2e859u,0x3d8bda3cu,0xbc9654a8u,0xbdb73ae5u,0x3d66980au,0xbb9c598cu,0xbbf7ca98u,0xbc9a2b1cu,0xbc8c3ea2u,0xbc376b14u,
        0x3c66c1feu,0xbc201a9fu,0x3e89cac2u,0x3ddcf5d2u,0x3e62f57au,0x3e1060b0u,0x3e2bb26au,0x3ddf9e86u,0x3e47b965u,0x3e1047b0u,0x3dff014eu,0x3d468874u,
        0x3e11dbe1u,0x3d33ac98u,0x3ddd0dc7u,0x3d5c54bcu,0x3e00c368u,0x3e01c8deu,0x3dcd43fdu,0x3d1f3122u,0x3d65962du,0xbcd42523u,0xbd4af361u,0xbccccdebu,
        0xbd8729f4u,0xbd0cd103u,0xbb05aab8u,0xbcaba4ccu,0xbd666927u,0xbbb69464u,0xbd341d7au,0xbd3696a1u,0x3c2e5cddu,0xbc07820eu,0xbd855628u,0xbcbe3fbcu,
        0xbd05f4adu,0xbd5f6fc8u,0x3dbe75d6u,0xbd099cbcu,0x3afb14a8u,0xbc405101u,0xbc0ab8f0u,0xbb4032d8u,0x3d0efad4u,0xbceab921u,0xbb9ce903u,0x3bfc0146u,
        0x3c5e20c4u,0xbc57232fu,0x3d42ecb7u,0xbc82d55cu,0xbc5f8123u,0xbc2334a2u,0x3ccb61fdu,0xbcbd43e5u,0x3d59c886u,0x3db2ab11u,0x3d86d712u,0x3d4be6adu,
        0x3ca061cau,0x3e0add62u,0xbba14297u,0x3dbccb26u,0x3d72385fu,0x3d8dbd8bu,0x3d2a6752u,0x3e006bfbu,0x3bfe4c7fu,0x3dd6c418u,0x3d4df537u,0x3d532dc5u,
        0x3d589020u,0x3dec6b62u,0x3cfbcea0u,0x3be383f9u,0x3c897602u,0x3bbbdae6u,0xbda57eb8u,0x3c79d6f0u,0xbce01311u,0x3c42c2a9u,0x3c2514eeu,0x3cce1f8cu,
        0xbd70c702u,0x3ba580eeu,0xbc705e98u,0x3cc9451au,0x3aa04260u,0x3bf613a4u,0xbd429e34u,0xbba1484au,0x3d8cc67eu,0x3b7b1c80u,0x3d650148u,0x3d8d27e4u,
        0xbce2c96eu,0x3cf28488u,0x3c2e708bu,0x3c0fc7cdu,0x3d498b82u,0x3db4f218u,0xbbb97252u,0x3c9ef94cu,0x3cbf1c0bu,0x3cafc7acu,0x3d25485au,0x3d90cb70u,
        0x3bb7d41au,0x3c1a8dfbu,0x3ddd7dd3u,0xbd897ac8u,0x3c9a40b6u,0x3d162969u,0xbd09fd21u,0x3c523706u,0x3d4d0acdu,0xbd7eb566u,0x3c46aa56u,0x3d65bdd2u,
        0xbc3f1acfu,0x3b2c8236u,0x3d807e58u,0xbd4ac383u,0x3b5676d4u,0x3d1d7081u,0xb9cef320u,0xbbf0881du,0x3df05edcu,0x3cbdc248u,0x3d901f4bu,0x3db986dfu,
        0xbb70a260u,0x3da9f6e2u,0x3d72ccdeu,0x3ce6429fu,0x3d826469u,0x3de15113u,0x3c96588eu,0x3d951413u,0x3d935f60u,0x3d271332u,0x3d6085a9u,0x3dbd2a6bu,
        0x3cf2aa29u,0x3d80a77fu,0x3df862a8u,0xbca04177u,0x3d7bb081u,0x3d668923u,0xbd06837fu,0x3c288a3cu,0x3d816a3bu,0xbc6f8241u,0x3d603abbu,0x3d9b0ec6u,
        0xbc313447u,0x38b9e180u,0x3d9b632cu,0xbafdd5b0u,0x3d3bf793u,0x3d6dd03bu,0x39eddde0u,0xbc21f0d9u,0x3d44efe2u,0xbc9af8e6u,0xbcbaf420u,0xbd09415cu,
        0xbd08df86u,0x3ba29288u,0xbc2403d9u,0xbc64f120u,0xbcf1dfabu,0xbc66b3ccu,0xbc3aa466u,0xbbab9a6au,0x3b2f0ec8u,0xbaa94ca8u,0xbd1d32feu,0xbd01fa44u,
        0xb9004c00u,0xbc7931d1u,0x3c15c450u,0x3ce69346u,0xbcc954f6u,0xbd7024bau,0xbdb2c714u,0x3d4cf5c4u,0xbd487fc5u,0x3d0789ceu,0xbd002041u,0xbd209050u,
        0xbd85abddu,0x3d233026u,0xbd148de2u,0x3d3b7bb1u,0xbd246369u,0xbd68dda2u,0xbd5d2eecu,0x3cf4adffu,0x3c03d34cu,0x3c2de6d6u,0xbd1bef87u,0xbd72777fu,
        0xbd4c336bu,0x3d069b68u,0xbd4cfc06u,0x3c7ee782u,0xbd37654du,0xbd22e316u,0xbce3f9fbu,0x3cb9ab94u,0xbd190a23u,0x3ce75786u,0xbd5ba875u,0xbd6b3067u,
        0xbc87a860u,0x3c4ff28cu,0x3dabba41u,0x3bc435f7u,0x3dbea158u,0x3db4d65au,0xbcc62c3cu,0x3d4c6196u,0x3cd30753u,0x3c331ba8u,0x3db0e676u,0x3ddca08eu,
        0xbb0dfb10u,0x3d229bf8u,0x3d1d758cu,0x3cc1719au,0x3d9ec4e1u,0x3db879e6u,0x3c152472u,0x3cf385a3u,0x3d669429u,0x39bf4860u,0x3bd36143u,0xbcc1ae5cu,
        0xbd332d00u,0xbba3d8ccu,0xbaeb95ebu,0x3badf5dfu,0xb984cea0u,0xbb8a1628u,0xbcb1ed26u,0xbc7902dfu,0x3c3254ceu,0x3c93613du,0xbc153316u,0xbcb3202du,
        0xbc2b3717u,0xbcce33bdu,0x3d67f4d1u,0xbda4125au,0xbd83e2f2u,0xbda1c578u,0xbd42b121u,0xbc6c4d78u,0xbabf80f3u,0xbd99f245u,0xbd919dd4u,0xbd73f688u,
        0xbcd0f569u,0xbcc9b1f8u,0x3c37d76cu,0xbd7ff2a7u,0xbda3bf69u,0xbd9e21ecu,0xbc69479cu,0xbd0db223u,0x3d62b409u,0x3cde02a3u,0x3cee4b66u,0x3c05e153u,
        0xbdb13970u,0x3c47b69au,0xbb33cd00u,0x3d03417du,0x3cb75fdbu,0x3ce2197cu,0xbd841e39u,0x3b028082u,0x3c22d44bu,0x3d373360u,0x3c5db315u,0x3c22fdb2u,
        0xbd5a13a4u,0xbc02c47bu,0x3d39a0a3u,0xbcfe5d53u,0xbd097175u,0xbcb5cce6u,0xbd58b2b6u,0xbcd9d210u,0xbc5140d7u,0xbcd5dcfcu,0xbd24e73bu,0xbb3520a0u,
        0xbcfcf892u,0xbd16aea6u,0xb8bca600u,0xbc5bf26eu,0xbd492a63u,0xbca73eb7u,0xbca0a6f7u,0xbd3f87cdu,0x3d41b4fdu,0xbce3697cu,0xbb8e010au,0xbc2840afu,
        0xbd4fa41au,0xbc01f1fcu,0xbc30ef6fu,0xbcbae925u,0xbc34d79cu,0x3c1610f6u,0xbceadb5bu,0xbc94843au,0x3af6c0e0u,0xbc260ac0u,0xbca2f21eu,0xbc0b2450u,
        0xbc8e89c0u,0xbce63688u,0x3e3817a0u,0x3d6cbd9du,0x3d3b0604u,0x3ca94315u,0x3c8ac984u,0x3d82f952u,0x3df936d4u,0x3d807ee4u,0x3d1f903eu,0x3d2435f4u,
        0x3d1f9b2fu,0x3d5c2d07u,0x3e0997e3u,0x3d9a77d6u,0x3cf69a2cu,0x3cb7d144u,0x3d4dc3fcu,0x3d3353e0u,0x3dbe9cf1u,0x3c66e7e4u,0x3cb0719au,0xba166480u,
        0x3c8779c4u,0x3d7e6e84u,0x3d0f4909u,0x3c9bf449u,0x3c730c1eu,0x3c9a75aeu,0x3d1df34fu,0x3d54a8e6u,0x3d433aecu,0x3d01ec07u,0x3bc3fef8u,0x3a9db0b9u,
        0x3d4c1c1cu,0x3d2bcfbfu,0x3e0d2861u,0x3e07d9c1u,0x3df2f375u,0x3d5a3c6du,0x3ccd1c7eu,0x3da0938cu,0x3da35856u,0x3e0ce9ccu,0x3de53893u,0x3d94e86bu,
        0x3d40c4acu,0x3d8bb0bdu,0x3dbd5148u,0x3e19e645u,0x3dd316feu,0x3d618385u,0x3d6eed7au,0x3d6e8853u,0x3dae4f3au,0xbc255abfu,0xbd6def37u,0xbdb8189cu,
        0xbd47591cu,0x3cc8309au,0x3cdd5b36u,0xbba8b425u,0xbd84b27eu,0xbd904e68u,0xbcda455eu,0x3c694abbu,0x3d229f7eu,0x3bf6daf1u,0xbd96d413u,0xbdb47510u,
        0xbc7be786u,0x3b8bcc3eu,0xbc2d3684u,0xbe08409du,0xbd8cf221u,0xbd566f88u,0xbdba284cu,0xbd6599eau,0xbd8c9f3du,0xbe033092u,0xbd9aad03u,0xbd06db1eu,
        0xbd8d0d15u,0xbd87afc4u,0xbd654c97u,0xbdec6832u,0xbdacce98u,0xbd4f2870u,0xbd6bf15cu,0xbd9c1c58u,0x3d49f66eu,0x3d275e5au,0x3d848fc1u,0x3d87acc4u,
        0xbc86e2cdu,0x3d8dd260u,0xbc0fe9adu,0x3d3b9e85u,0x3d6da9bdu,0x3daf76f8u,0x3bb62834u,0x3d71df22u,0x3b7f7778u,0x3d6f9068u,0x3d496695u,0x3d8b5050u,
        0x3c89dba8u,0x3d4905fbu,0x3d8de273u,0xbd0a6425u,0xbceae8b2u,0xbd0675c7u,0xbd902e18u,0xbd0ebffeu,0x3c375036u,0xbcec47f3u,0xbd10ea1fu,0xbc5b8576u,
        0xbd4625c3u,0xbd38859cu,0x3cc38be0u,0xbc84642eu,0xbd352d47u,0xbcfe5d5eu,0xbd17fcf6u,0xbd615ec3u,0x3e0ddf86u,0xbbee83cau,0x3d29d3e1u,0x3d136117u,
        0xbd4abdafu,0x3ccc1d72u,0x3da4c6a0u,0xbb1904e2u,0x3d0e5e1bu,0x3d62f580u,0xbce10e83u,0x3c71246cu,0x3dbebf92u,0x3c298652u,0x3cd435e6u,0x3d1aa82fu,
        0xbc84bce8u,0x3b9b7f9fu,0x3e26d40eu,0xbc8cca23u,0x3c07007bu,0x3c7ae860u,0xbda478acu,0x3c9e7ee6u,0x3dd6afb0u,0xbc489399u,0x3ac94b28u,0x3d0e4e81u,
        0xbd6ebaeau,0x3c15e754u,0x3df0a8a2u,0x39e67e40u,0xbbefc679u,0x3c8c025fu,0xbd40921cu,0xba57d47fu,0x3e135643u,0xbcb55925u,0x3c1dcc6au,0x3cc537c0u,
        0xbd0e3201u,0x3d0adc32u,0x3dafb41au,0xbc8cd8ceu,0x3b3fd550u,0x3d323049u,0xbc4fee4fu,0x3cc22d26u,0x3dc9ad0cu,0xbb93d424u,0xbbc22e9bu,0x3cd3c5efu,
        0xbaba58c8u,0x3c60f5b1u,0x3df4d342u,0x3d39914fu,0x3d3beda1u,0x3b04da9bu,0xbd02005du,0x3d0c83ebu,0x3d7bb5aau,0x3d4dd17au,0x3d2077dbu,0x3cafc426u,
        0xbc1f27c0u,0x3cc57c9au,0x3d97d3c6u,0x3d80e1aeu,0x3cf86966u,0x3b794c18u,0x3acbdbb0u,0x3c679498u,0x3da7d219u,0xbcd16776u,0xbcb83cfcu,0xbd32978bu,
        0xbd83c550u,0xbc180e22u,0x3cc366b2u,0xbca8e71fu,0xbcef2888u,0xbcc60643u,0xbd2d5433u,0xbc9f924eu,0x3d15a53cu,0xbc0206b4u,0xbd1bd76cu,0xbd2b5073u,
        0xbcfe56cbu,0xbcf1449bu,0xbcda84fau,0x3cd32933u,0xbbcb8dacu,0xbcd84cdbu,0xbd3be6adu,0xbb49e168u,0xbdad99abu,0x3cfba98au,0xbc539decu,0xbbe49024u,
        0xbcc3607fu,0xbc598ed3u,0xbd93a0bau,0x3d31c6a8u,0xbcb25547u,0xbcc9beacu,0xbc4e1dc9u,0xbcbe79b7u,0x3d9776f2u,0x3d5db687u,0x3d8fe3aau,0x3d14b37eu,
        0x3c539c78u,0x3d8884d6u,0x3c81fa15u,0x3d71f6b2u,0x3d8228c8u,0x3d6447e8u,0x3d0f1d8bu,0x3d67440fu,0x3ce9dddau,0x3d92f44au,0x3d600e67u,0x3d1bfa96u,
        0x3d3d4658u,0x3d3e6ae8u,0x3de91921u,0xbd650759u,0xbce048beu,0xbd3a2717u,0xbe07e398u,0xbd262f5bu,0x3d644169u,0xbd50c72eu,0xbd0b9a25u,0xbcd5255bu,
        0xbde2abf9u,0xbd4ff4f9u,0x3d8c19a6u,0xbd1cd54bu,0xbd2fdd4du,0xbd32dfffu,0xbdcb9792u,0xbd78ce20u,0x3cd09446u,0x3ae2a284u,0xbd25019eu,0xbdf6cf53u,
        0xbd51b477u,0x3d5ad945u,0xbd05a6b6u,0x3bdaa9fau,0xbd407764u,0xbdcf051fu,0xbceefc14u,0x3d3113a7u,0xbca369a6u,0x3c9e8e44u,0xbd64ba8cu,0xbdf32bc7u,
        0xbc92aa78u,0x3d083a80u,0xbd3488c9u,0xbe18f0edu,0xbe0d76fcu,0xbdd5fcb6u,0xbe6073d7u,0xbdf23098u,0xbdd13cd1u,0xbe13e0e2u,0xbe14546du,0xbdae3282u,
        0xbe49e63cu,0xbe0389b4u,0xbdb743e0u,0xbe06e469u,0xbe1d6537u,0xbdd2592au,0xbe3e5c08u,0xbe0dbffdu,0x3d01a81cu,0x3d78fc43u,0x3cc26310u,0xbc777662u,
        0xbd71007cu,0x3d7a3596u,0xbcd89179u,0x3d869e37u,0x3c8b7785u,0x3b8db684u,0xbd16ca0eu,0x3d506ff8u,0xbc615b68u,0x3da09728u,0x3c05e269u,0xbc5a5a03u,
        0xbcd14282u,0x3d2796d1u,0x3dc0c802u,0x3d11f261u,0x3db71671u,0x3e071e8du,0x3d2eadd7u,0x3cce94c7u,0x3d139f2au,0x3d26328cu,0x3da95b8fu,0x3e1b03a7u,
        0x3d847222u,0x3c761316u,0x3d47910du,0x3d5a246fu,0x3d9739fau,0x3e08f053u,0x3d9b8689u,0x3ba55cf3u,0x3e0a0814u,0x3c851e8au,0x3c9d54e5u,0x3c78e0bcu,
        0xbcbd853au,0x3d128006u,0x3d9d17bbu,0x3cad9ee1u,0x3c4cd2b4u,0x3d0dcc98u,0xba918600u,0x3cd174ceu,0x3db710acu,0x3d0ac153u,0x3b6f1848u,0x3c8afe8du,
        0x3c267276u,0x3c7f8501u,0x3ba9e678u,0xbc9b012eu,0xbc0e29b1u,0xbd295b67u,0xbd78d0fau,0x3aaffa70u,0xbd58b40au,0xbc6501b0u,0xbc7c00c8u,0xbcb38dfbu,
        0xbd1e9a8cu,0xbc11172bu,0xbd24c227u,0xbaa9d128u,0xbcc686b4u,0xbd22144fu,0xbce0e37eu,0xbc9a3de3u,0x3da8dc1fu,0x3d842467u,0x3d7db4c7u,0x3cb60b9bu,
        0xbbb9f5b0u,0x3d44cbeeu,0x3cc78ecbu,0x3d8e447cu,0x3d623f01u,0x3d2a9a36u,0x3c85ef6eu,0x3d1b0650u,0x3d17b948u,0x3da83d6eu,0x3d3dfbd9u,0x3cc499cau,
        0x3ce24109u,0x3ce45a52u,0x3dc096cau,0xbc83564fu,0x3c6b79a2u,0x3c2b1fa5u,0xbd705404u,0x3d163174u,0x3d133cbbu,0xbc35abf1u,0x3bfb4518u,0x3cf4b8a4u,
        0xbd161d96u,0x3cd8d7aau,0x3d472e9eu,0x3ad0dcd0u,0xba9b50acu,0x3c483c04u,0xbccfe992u,0x3c87255du,0x3d1fca25u,0xbd26e37eu,0xbd45a5b2u,0xbd09a808u,
        0xbdbdbb34u,0x3a0529e0u,0xbc9c4d67u,0xbd12a353u,0xbd611b78u,0xbc684e7au,0xbd909ffeu,0xbc1ec3dbu,0xbbd1a688u,0xbcbd62e0u,0xbd82af50u,0xbd0260f0u,
        0xbd73172eu,0xbca1143bu,0x3e259e3du,0xbc3eecb4u,0x3d9b2608u,0x3db1b015u,0xbb6dbf40u,0x3d478296u,0x3dd4440du,0xbbdbd810u,0x3d8d6b26u,0x3dd97a49u,
        0x3c96b4f2u,0x3d1dbcf8u,0x3dee3cfeu,0x3bc3b706u,0x3d769323u,0x3db553a1u,0x3cf3068du,0x3ce9c7a3u,0x3df7348fu,0xbbb95a16u,0x3d9c4b64u,0x3daa385du,
        0xbc371988u,0x3d2bc426u,0x3d803c23u,0xba3ac5e2u,0x3d8e9082u,0x3dd20291u,0x3c31c02cu,0x3d01fe87u,0x3d9a3514u,0x3c441b2du,0x3d78dddbu,0x3daddbe9u,
        0x3cb531b1u,0x3cb24ac1u,0xbcd472a2u,0xbc0e6cb6u,0xbd127fb2u,0xbd712c5cu,0xbdc44796u,0xbc7e1858u,0xbdac1515u,0xbb75b026u,0xbd2df578u,0xbd2197f2u,
        0xbd972c60u,0xbcd29768u,0xbd921c24u,0x3c125b82u,0xbd5238a0u,0xbd69e544u,0xbd8017f9u,0xbd1224dbu,0x3d6ebacdu,0xbae992aeu,0x3d502f90u,0x3d4db9bdu,
        0x3c6ba058u,0x3d605e33u,0x3949f408u,0x3b4f395cu,0x3d34b9cau,0x3d8ea713u,0x3d151e83u,0x3d369895u,0x3c52ef5bu,0x3c81caf1u,0x3d1076a2u,0x3d5500d5u,
        0x3d434750u,0x3d0dbf6eu,0x3e130c67u,0x3d3f07b3u,0xbac262d0u,0xbc401891u,0xbdd8a03au,0x3cfe6206u,0x3daf2062u,0x3d5347deu,0xbc062370u,0x3bfc7226u,
        0xbdab8504u,0x3caad6c9u,0x3dc91954u,0x3d839ce0u,0xbc8b9809u,0xbc22fc32u,0xbd94709du,0x3c3248f6u,0x3ce85be9u,0x3db0c2f5u,0x3d097c90u,0xbce3e237u,
        0xbb343800u,0x3dac9df0u,0xbcf385c8u,0x3dbae30au,0x3cdc0d95u,0xbc0972cau,0x3c9de5dau,0x3d97bb21u,0xbc8ba203u,0x3dd4dbfcu,0x3c938744u,0xbcd55408u,
        0x3cfa3775u,0x3d834e8du,0x3d42c98eu,0xbbd51fc2u,0x3c91b3a8u,0xbbf9bda6u,0xbd809c89u,0xbc7ac468u,0xbc2c9d2cu,0xbacc79a1u,0x3c359038u,0x3c4172d1u,
        0xbd2702a5u,0xbcd0ed70u,0x3b0ca97cu,0x3c363857u,0x3b120e5cu,0xbbbf84e8u,0xbcf1b3afu,0xbd114fdfu,0xbb761d30u,0xbd84eda6u,0xbd708921u,0xbd8a7520u,
        0xbd46bab9u,0x3d74448au,0xbd7d52acu,0xbd759b22u,0xbd85ff73u,0xbd4555d8u,0xbcd90898u,0x3d4a7eecu,0xbd4960c9u,0xbd41a93fu,0xbd982108u,0xbd86d194u,
        0xbc796dfau,0x3d21a5c5u,0x3d1f5b5au,0x3d238934u,0x3c7be491u,0xbc6a24b6u,0xbd16c383u,0x3ccfe6ebu,0xbc9d2afdu,0x3d37c95fu,0x3c0e0d7au,0x3ba859dcu,
        0xbc72345au,0x3c78b75eu,0xbbd51ce0u,0x3d6bbb42u,0xb93fc9c0u,0xbc4d0857u,0xbb66448eu,0x3baaa583u,0x3d0356b2u,0xbd827c40u,0xbce93f30u,0xbb9edcd8u,
        0xbd5d0fd4u,0xbd5202f0u,0xbcd5344du,0xbd70b856u,0xbd10155eu,0x3c6ee338u,0xbd02d968u,0xbd7bc88eu,0xbc5aa110u,0xbd3cc673u,0xbd345886u,0xbb494834u,
        0xbca96134u,0xbd9250dbu,0x3d88c09du,0x3ce5009eu,0x3d53d7e3u,0x3d4e51b0u,0xbcc54b6eu,0x3d22689fu,0x3c0e4184u,0x3d06c07au,0x3d38621du,0x3d8ef30du,
        0xbb06f4a0u,0x3cf14602u,0x3caf0488u,0x3d3ab25du,0x3d141ef5u,0x3d5598c8u,0x3c16e60eu,0x3c9f93b4u,0xbd0833e3u,0xbcb3bb2au,0xbb4dcbdcu,0xbcda3fb1u,
        0xbd2cbc18u,0x3c1572c2u,0xbdbb125eu,0xbc8b3ad3u,0xbc214a0eu,0xbbec5b7cu,0xbca50b56u,0xba8d1db8u,0xbda1196cu,0xbb8d5c38u,0xbc992b58u,0xbccbb182u,
        0xbc117375u,0xbc350853u,0x3d76f4d0u,0x3cfe85b8u,0x3d6cadf3u,0x3d28ed57u,0xbd9a3c76u,0x3d1ad23au,0x3b103f72u,0x3d138307u,0x3d51382du,0x3d7881c0u,
        0xbd5a427eu,0x3ce21938u,0x3c73d767u,0x3d4774eau,0x3d2cf505u,0x3d30346fu,0xbd2c19b0u,0x3c9066eau,0x3dd3ff30u,0xbd986b05u,0xbcc4df28u,0xbbec1b00u,
        0xbd8a691cu,0xbbb7905cu,0x3d3a0d86u,0xbd8e4af0u,0xbcfbcab4u,0x3c484424u,0xbd3a9bcau,0xbc816f54u,0x3d6dff69u,0xbd68a3fdu,0xbd222882u,0xbbb1e241u,
        0xbd0c72fcu,0xbcd321a1u,0x3dc482d2u,0xbca84f85u,0xbd6ea6c7u,0xbdca6fc0u,0xbe143b47u,0x3c1f71cau,0x3d1b14cau,0xbc7f9e5du,0xbd850e46u,0xbda2a58cu,
        0xbdfb5b58u,0xb9f495e0u,0x3d4f06adu,0xbb3f5b48u,0xbd972fdbu,0xbdc6cc34u,0xbde446f1u,0xbc2b094bu,0x3ddd7205u,0xbc286f3cu,0x3c9e0602u,0x3c9e544bu,
        0xbdc9f00bu,0x3ce400f6u,0x3d4cf331u,0xbbaedd1fu,0x3c4e34eeu,0x3d1ebe8eu,0xbd9cd4d4u,0x3c9075bau,0x3d80728au,0x3bf0b1f7u,0x3b74a130u,0x3cace27au,
        0xbd85c06eu,0x3bfb0db0u,0x3ca5f8b2u,0xbd891b72u,0xbd67d24bu,0xbd8561c4u,0xbdfed890u,0xbdac4dacu,0xbd1af480u,0xbd7df6bau,0xbd81a408u,0xbd3b2f20u,
        0xbdd1bd5au,0xbdc1307bu,0xbcce053au,0xbd4a04d7u,0xbd93c59du,0xbd81be38u,0xbdbaa8f3u,0xbdd59d0fu,0x3d4fde56u,0x3c2bf722u,0xbbdc4e1eu,0xbd3c9717u,
        0xbd3a1e96u,0xbc31e2c2u,0xbbf0941au,0x3c7cf7ceu,0xbc5bfe26u,0xbcda055bu,0xbcbfd052u,0xbcac7c9eu,0x3baefafcu,0x3ce65facu,0xbcb68564u,0xbd354fffu,
        0xbc46fd6fu,0xbcfe2eebu,0x3d930eacu,0xbcf0c1b5u,0xbcd881f8u,0xbb2d5832u,0xbdfe52d2u,0xbbdd4a04u,0x3c60b1fau,0xbcc8415eu,0xbd07b6c2u,0x3c897dccu,
        0xbdd1379bu,0xbc8addbeu,0x3cd83cc2u,0xbc40bb32u,0xbd2bf9eau,0xba639ad8u,0xbdba2334u,0xbcdc900bu,0x3da67a25u,0xbd0d706fu,0xbc76f5dbu,0xbcfbb416u,
        0xbd567d8au,0x3b0b9668u,0x3cbe06e4u,0xbcf26087u,0xbcb26679u,0xbc391688u,0xbcf88e3au,0xbc0430dfu,0x3d12f554u,0xbc8a7cc2u,0xbcfaeccau,0xbced25e7u,
        0xbc9c3c9eu,0xbc93cabdu,0x3d83af25u,0xbc0e3f57u,0x3d41171fu,0x3d096812u,0xbc3dbdd0u,0x3d9487b3u,0x3bcb6b83u,0xbb74faaau,0x3d25a159u,0x3d58fc7cu,
        0x3c2b1be4u,0x3d7f49c8u,0x3c9abea6u,0x3c1288e0u,0x3d015e31u,0x3d10af2au,0x3cb1df8du,0x3d5670a1u,0x3da7be7eu,0xbc8c6d6eu,0xbd01854cu,0xbc1361a2u,
        0xbdcaeb0cu,0xbc0eaa3eu,0x3cc31846u,0xbc47da30u,0xbd1cfb12u,0x3c2af002u,0xbd9dcfd6u,0xbc9ae05cu,0x3d157e06u,0x39fdab60u,0xbd413e3au,0xbbec8a85u,
        0xbd86bb6fu,0xbcec92a9u,0x3d28578cu,0xbdfad152u,0xbdcadeebu,0xbdb7df13u,0xbdf583e8u,0xbd34b26cu,0xbc8b329au,0xbdf0b13du,0xbdd899cdu,0xbd9014dfu,
        0xbdc868b1u,0xbd5e780au,0xbb8d3b54u,0xbdd6b84cu,0xbdeabb62u,0xbdb43b87u,0xbdb1544au,0xbd83a899u,0x3d4461f3u,0xbcbc5f4cu,0x3c72a3f0u,0x3d014e9au,
        0x3c020892u,0x3c7f19c6u,0x3d4764d6u,0x3d173408u,0x3d24eabbu,0x3c38adacu,0xbbca2fccu,0x3d96fa96u,0x3d5f2446u,0x3d2ef379u,0x3cabca46u,0x3c1c1702u,
        0xbc2ce632u,0x3b7bb470u,0x3d4d90fau,0xbc8baaf1u,0xbc980d05u,0x3abeedc0u,0xbcdb77ddu,0x3cc1811cu,0x3d5093dcu,0x3d2f8e36u,0x3be1d9e0u,0xbc9a5783u,
        0xbd27840cu,0x3da777a4u,0x3d68534cu,0x3d474da6u,0xbc4b2970u,0xbca8a2d8u,0xbd3977a0u,0x3c42d58eu,0x3c2abd20u,0xbcac7b18u,0xbd1bc1f0u,0xbd9c50e8u,
        0xbdb418f9u,0xbc6dccd6u,0x3c36c8aau,0x3d1f2623u,0xbc4e00c7u,0xbdc5e280u,0xbdd0fd08u,0x3d32bb85u,0x3c8ae336u,0x3d36e593u,0xbd0285cau,0xbdc97555u,
        0xbdd9f6d2u,0xbcd6fcc0u,0x3cf91f04u,0xbcddab63u,0xbdaa0661u,0xbdffdf4cu,0x3c89468au,0xbd03198cu,0x3cff24c9u,0x3d068dfdu,0xbd6bcb03u,0xbe14b872u,
        0x3b2db270u,0x3cd62a5eu,0x3d1751d5u,0x3d1e4d6eu,0xbd9d684du,0xbe1681dcu,0xbae30d80u,0xbd3324b6u,0xbd65b748u,0xbd94ce4cu,0xbd629640u,0xbc8d3582u,
        0xbd5c9e91u,0xbdaaf69bu,0xbd62b466u,0xbc50e3aau,0xbcf4a902u,0xbd19bdf1u,0xbd8b3358u,0xbccf7cf6u,0xbd4af4f5u,0xbbe3cbd0u,0xbd495a19u,0xbd20e39bu,
        0xbd942d21u,0xbdc2fc30u,0x3d2c6b16u,0xbdc07fefu,0xbd68055cu,0xbd0e3380u,0xbdce4b88u,0xbd76aa43u,0x3d2f6df9u,0xbd0b9c30u,0xbcff873au,0xbd6156b0u,
        0xbdeb2f97u,0xbb07b880u,0x3d472d69u,0xbce7b97eu,0xbd4ec935u,0xbd687c5au,0xbdf42960u,0xbd935ab7u,0xbac66a90u,0xbd95ba60u,0xbd62ee94u,0xbcede72bu,
        0xbd14f450u,0xbd8780f6u,0xba4c1c80u,0xbc58444au,0xbcf559aau,0xbd4a16c5u,0xbd4ebc6eu,0xbc034cc4u,0x3ba477f4u,0xbbf28d10u,0xbd49b26du,0xbd513c70u,
        0xbd60b001u,0xbd9f868bu,0xbd48262au,0xbe085d1eu,0xbd82fc45u,0xbcffb1fcu,0xbceb7d38u,0xbcfd1494u,0xbd452348u,0xbd960866u,0xbd1db6ccu,0xbd52fc2eu,
        0xbd2f86bau,0x3cdf48e2u,0xbd2d63d7u,0xbd8a28aeu,0xbd6cbc64u,0xbd5a21d8u,0xbd417a4du,0xbd2e9574u,0x3cfc2841u,0xbce9af1au,0x3b51f0b8u,0x3d281950u,
        0xbb533d90u,0xbc9560e8u,0x3d011703u,0x3d008c22u,0x3ceac194u,0x3ca9ec42u,0xbc8df7eeu,0x3d237e47u,0x3d18d673u,0x3d184b92u,0x3c196cc9u,0x3c9ba0edu,
        0xbcb1df14u,0xbcf5773du,0x3dab95edu,0xbd3bfb48u,0xbd041c81u,0xbcd05902u,0xbcff9fa8u,0xbd15ecbcu,0x3dad175eu,0x3c65a19au,0xbbded612u,0xbd3b4fb0u,
        0xbd3997f2u,0x3cb083feu,0x3db8f716u,0x3ca24faeu,0xbcd5c0b4u,0xbd42755bu,0xbd4b8b85u,0xbd45f7e6u,0xbd17632cu,0xbdbcb7deu,0xbd126633u,0xb9c6e600u,
        0xbdb48504u,0xbd0ef51eu,0xbd14604au,0xbd040c0eu,0xbc2891d1u,0xbca961f7u,0xbdd16913u,0x3cbe733au,0xbcf941b2u,0xbcd8993cu,0xbcf25418u,0xbcb7ad4cu,
        0xbdda62dcu,0xbd3f0048u,0x3dd6a6a7u,0x3d74d004u,0x3d3f4392u,0x3cf81485u,0x3cef1470u,0x3d2ab9dfu,0x3dd82818u,0x3df519d9u,0x3d93c2a9u,0x3c239c4cu,
        0x3c770868u,0x3dcc744du,0x3de407d0u,0x3e007cc9u,0x3d587fb9u,0x3c0705a2u,0x3c2f3a1cu,0x3cf55d69u,0xbcdc9d34u,0xbd1b4688u,0xbca666ceu,0xbce8af6du,
        0xbd3178f2u,0xbc2e0775u,0xbcd6976fu,0x3cb43a4cu,0x3ba872bcu,0xbd477ae6u,0xbd6b4110u,0x3d42acdeu,0xbca7188eu,0x3ce3b92eu,0xbc67dd02u,0xbd4ea090u,
        0xbd7d34a2u,0xbcb71a10u,0x3c59c361u,0xbde1894eu,0xbdae971fu,0xbd1a21deu,0x3ae6cff0u,0xbd68ffb3u,0x3c65ceebu,0xbd4daeeeu,0xbd74ec7fu,0xbd6d450eu,
        0xbc4a467au,0x3aa5e100u,0x3ca26656u,0xbd35ef7du,0xbda1f90bu,0xbd746ab8u,0xbc890a63u,0xbd8c856fu,0x3d83a884u,0xbc490e10u,0x3be7e504u,0xbbdada32u,
        0x3b46d020u,0x3d10ebb8u,0x3d8529f5u,0x3d43202au,0x3d053e5fu,0xbcdcfcebu,0xbc356c70u,0x3dbf8d3au,0x3d9109adu,0x3d5adf9bu,0x3c58e31du,0xbceb4840u,
        0xbc7d3abcu,0x3cc1c11bu,0x3de2fb56u,0xbd8a2b16u,0xbd4a35a0u,0xbd2c088eu,0xbdbfaa54u,0xbcd9c2bfu,0x3de47cc7u,0xbbf793f4u,0xbcc3e7c4u,0xbd7f2bbeu,
        0xbddc8e63u,0x3d014d5cu,0x3df05c80u,0xbae661c0u,0xbd30f97au,0xbd8328b4u,0xbde5882cu,0xbd1cec8au,0x3b2c1718u,0xbc9ed514u,0xbd6c274cu,0xbd548072u,
        0x3d6cb62eu,0x3d1ecbd6u,0x3b5c4540u,0x3d25f924u,0xbd03e58eu,0xbd93d1d0u,0x3d32ee10u,0x3dc67d48u,0x3c160f12u,0x3d3db895u,0xbd52eb26u,0xbd9764a6u,
        0x3d20fa7du,0x3cdd8157u,0x3bf3943cu,0xbcc8fe7au,0xbc8f6bcbu,0xbc3c0ae1u,0x3cecdedau,0x3cce13d1u,0x3c05d5a8u,0x3d10e471u,0x3c022f66u,0xbd0225e8u,
        0x3c729d3cu,0x3daa9c52u,0x3c64d36au,0x3d28a3e2u,0xbc39e6fau,0xbd094b92u,0x3c2acef0u,0x3c5bfaf8u,0x3d654a15u,0x3c7d4560u,0xbd32db54u,0xbd160df5u,
        0xbdcb8bc7u,0x3b029610u,0x3d684cf8u,0x3d9a5a83u,0xbc95332cu,0xbd693124u,0xbde86fd6u,0x3d76581cu,0x3d800634u,0x3da63a3cu,0xbd199f2eu,0xbd7056cfu,
        0xbdf169a0u,0xbc1f8726u,0x3cf6a7ebu,0xbdb2bf79u,0xbc67d8f5u,0xbaede788u,0xbdb41e59u,0xbcf802f4u,0x3cfcadb0u,0xbce03687u,0x3c392e06u,0xbcb524d8u,
        0xbdd10268u,0x3ce45a82u,0x3d161648u,0xbcb0b7a6u,0xbc02e85au,0xbcc3702cu,0xbdd9fc32u,0xbd2c0ca4u,0x3dcf4e4bu,0x3cac07f4u,0x3b6ff6a0u,0xbcc375e0u,
        0xbd128928u,0x3cdf5d5au,0x3dd0cfbcu,0x3da5b3d4u,0x3cee8252u,0xbd34de20u,0xbd4c5146u,0x3daeeeb4u,0x3ddcaf74u,0x3db1938cu,0x3c20ee43u,0xbd3c03cau,
        0xbd5e44dau,0x3c7e8e0au,0xbca2b6deu,0xbd5fbbe1u,0xbc90ea1cu,0x3c86227au,0xba8d4610u,0xbbb55d60u,0xbc9cb119u,0x3bad3e6cu,0x3bfe6587u,0xbb808f94u,
        0xbc78c93au,0x3d57830fu,0xbc5a6470u,0x3c359cf8u,0xbc3ce39du,0xbbb9bce8u,0xbca04bc3u,0xbc8d6dadu,0xbb7b91f8u,0xbd8580c7u,0xbd7acb52u,0xbd501f30u,
        0xbde89b95u,0xbcde423bu,0xbb4b63d0u,0xbbaceefcu,0xbd128994u,0xbd91a130u,0xbe02bfd2u,0x3cfe1b3bu,0x3b309338u,0x3a086440u,0xbd618f2cu,0xbd953405u,
        0xbe073cb7u,0xbd1f2c48u,0xbcabfc48u,0xbdb6cc05u,0xbd95b2d0u,0xbd815f12u,0xbdc0bf04u,0xbd9585eeu,0xbca5f683u,0xbcf068b7u,0xbd4323e1u,0xbdaaf0aau,
        0xbddda313u,0xbc737484u,0xbc6cef44u,0xbcc0e9d6u,0xbd8914bcu,0xbdae837fu,0xbde69cdcu,0xbdad8b83u,0x3c57fb47u,0xbd48eff6u,0xbd2fa5cau,0xbd468fe6u,
        0xbd0ef502u,0xbc521c5cu,0x3c6406d1u,0x3c31cee0u,0xbc8ec816u,0xbd8cd98au,0xbd48bd20u,0x3d39a7a4u,0x3ca1824au,0x3c886651u,0xbd1669a3u,0xbd906c60u,
        0xbd5ab0b3u,0xbcc92483u,0xbd70e692u,0x3d467106u,0x3cfa258fu,0x3da71f65u,0xbc7fd134u,0x3db142a6u,0xbd6de3b0u,0x3dddea5au,0x3d655486u,0x3d7b1b9bu,
        0xbcf378d6u,0x3e142d02u,0xbd56243fu,0x3de9ca12u,0x3d164eeeu,0x3d73f5f0u,0xbd0baffeu,0x3d993d11u,0x3de6eb86u,0x3ccfe812u,0x3d110c06u,0xbc0e851au,
        0x3d750f9cu,0x3d46bcecu,0x3de86cf7u,0x3daeabdcu,0x3d794dc4u,0xbced88ecu,0x3d3b477eu,0x3dda75d4u,0x3df44cb0u,0x3dba8b94u,0x3d2a482cu,0xbcfbd441u,
        0x3d2953ebu,0x3d16b1c2u,0x3d597181u,0x3b6ad5d0u,0xbcef1839u,0xbd84a09du,0xbdbc5680u,0xbd1d9816u,0x3d5c7464u,0x3d820886u,0xbb74a5dcu,0xbdae3234u,
        0xbdd93a8fu,0x3ca12d4au,0x3d7433d4u,0x3d8de83eu,0xbcbc9fecu,0xbdb1c50au,0xbde23458u,0xbd4da340u,0x3ddb4847u,0x3d0cd012u,0x3d931fb6u,0x3d5acb5cu,
        0x3db3011du,0x3d548d0du,0x3ddcc9b8u,0x3dc119e0u,0x3dc74096u,0x3d07a82cu,0x3d961d0eu,0x3de15de4u,0x3de8a970u,0x3dccf998u,0x3d9fbdcau,0x3d008282u,
        0x3d8d2344u,0x3d2481e2u,0x3cb27c62u,0x3cffa0d8u,0xbca2c5aeu,0xbd7c018au,0x3d013188u,0x3de0a1e7u,0x3cb88227u,0x3dba9a0du,0x3bb6f73fu,0xbda7925du,
        0x3c8ed2d4u,0x3e2bdca2u,0x3ce80108u,0x3dc679c6u,0xbc609ac0u,0xbdab2532u,0x3c55d75cu,0x3dc89c52u,0xbc1f883cu,0xbd0bdbc7u,0xbca48b0au,0xbcfa9a43u,
        0xbdb9a880u,0xbd9639d1u,0xbc137cb2u,0x3cd30fcfu,0x3bafe1cdu,0xbd507051u,0xbdd68c8fu,0xbc79139cu,0xbb51fbc0u,0x3d014758u,0xbc64257au,0xbd5795fcu,
        0xbddf8658u,0xbdae3f66u,0xbdcd4fb6u,0xbde1383fu,0xbdfbf506u,0xbe0730b5u,0xbdcc7055u,0xbdbde8ffu,0xbdcbce45u,0xbd4d0cd0u,0xbdc7d426u,0xbe1bf981u,
        0xbde95464u,0xbd0da343u,0xbdbfee8cu,0xbd354d5fu,0xbdef56f2u,0xbe1dc2ebu,0xbdf24e2eu,0xbdd5ee94u,0xbd67978au,0xbd9052d8u,0xbdbe8104u,0xbdaca4beu,
        0xbdbcf026u,0xbd9a0dcfu,0xbd6494a8u,0xbc2d0806u,0xbd8a6024u,0xbdd63656u,0xbdd9d435u,0xbc8bd9c6u,0xbd4cd537u,0xbb9c1488u,0xbdb1e2f0u,0xbdd9c92bu,
        0xbde2cdfeu,0xbdb21364u,0x3dcee0d5u,0xbcae9c80u,0xbcb58537u,0xbd6bda42u,0xbb357708u,0x39b10240u,0x3dd06246u,0x3d1e156fu,0x3b57f232u,0xbd9f7eb8u,
        0xbc8a3f1du,0x3d6f90bfu,0x3ddc41feu,0x3d35d4dfu,0xbc830ceau,0xbda3118eu,0xbcae2643u,0xbc3aa498u,0x3d220ac7u,0xbdc6b938u,0xbd5ab6f0u,0xbcd02cbcu,
        0xbc23ad63u,0xbd657cfau,0x3d250da9u,0xbd180ec2u,0xbce4ea64u,0xbd3b398eu,0xbcc566eeu,0x3b0b1c10u,0x3d3ccd1au,0xbd004f51u,0xbd417acau,0xbd425f38u,
        0xbce94e14u,0xbd8ac412u,0x3d629a55u,0xbd1766dbu,0xbd39ee36u,0xbd262410u,0xbb3a8e80u,0x3c22405au,0x3d659d38u,0x3cbbf9a7u,0xbca358eeu,0xbd79473fu,
        0xbc8ae20cu,0x3d8b5f69u,0x3d7d5ca8u,0x3ceb7888u,0xbd20b20fu,0xbd803675u,0xbcaec932u,0xbaef6280u,0x3bc83db8u,0xbd2caf5du,0xbcb264d0u,0xbad8990cu,
        0xbd951ef6u,0xbd1f01bdu,0x3be054ccu,0x3c9168a4u,0x3b70f56cu,0xbcb3cff0u,0xbdb20304u,0x3c9e59fcu,0x3c4f2828u,0x3cc0e784u,0xbc7fd905u,0xbcc21b45u,
        0xbdbafcceu,0xbd4f0ce8u,0x3d9aa4beu,0x3d64c23cu,0x3e0d65f3u,0x3df1c296u,0x3d21f791u,0x3d84e270u,0x3d9c2630u,0x3ded12f5u,0x3e277663u,0x3dc830feu,
        0x3cd05ee6u,0x3dfbf9ceu,0x3da805e8u,0x3df8f2aeu,0x3e13b4fdu,0x3dc49e29u,0x3cac77c0u,0x3d59b9b6u,0x3cf033dcu,0xbdc0acd8u,0xbccb8180u,0x3d0b0ae0u,
        0xbcf02a42u,0x3c51c766u,0x3cf639a1u,0xbd0bf602u,0x3a203fa0u,0x3c5f9ec4u,0xbd31dd3fu,0x3d91504au,0x3d12dc41u,0xbce86d22u,0xbc990933u,0x3c43081au,
        0xbd43d0d2u,0x3a8cd5e0u,0x3e48d1ceu,0x3e19f7d5u,0x3e0e2b31u,0x3daadc79u,0x3dcb34bfu,0x3df944e1u,0x3e499287u,0x3e5750c1u,0x3e283ba1u,0x3d814ae2u,
        0x3dae50b0u,0x3e382e1fu,0x3e4f8263u,0x3e5d409du,0x3e147a3bu,0x3d7b7018u,0x3da556e6u,0x3de13f4cu,0xbd808bbau,0xbdba0c05u,0xbd8d57e4u,0xbd1d2624u,
        0xbcd94dd0u,0xbc3cd316u,0xbd7e1492u,0xbcfd68b7u,0xbd326e09u,0xbd704954u,0xbd266f06u,0x3d3ef9f5u,0xbd665521u,0xbccde9d6u,0xbd80b9d0u,0xbd776efeu,
        0xbd386299u,0xbcbe7fe0u,0x3d5ccf84u,0xbc8f2fe6u,0xbd8169cau,0xbd86cf5bu,0xbda2295eu,0xbca88e99u,0x3d5fd266u,0x3d2dcbbbu,0xbd1a91d6u,0xbdb060f2u,
        0xbdbf0d6cu,0x3d19e76eu,0x3d7791d7u,0x3d458b2cu,0xbd69976eu,0xbdb3f3c8u,0xbdc80736u,0xbd045277u,0x3dd52e41u,0xbd05ce79u,0xbc871f6eu,0xbcf7ef98u,
        0xbdc8248bu,0xbbd29c0fu,0x3dd6afb2u,0x3cdf2a6au,0x3c12c81fu,0xbd4f1afcu,0xbde5089au,0x3d53db39u,0x3de28f6au,0x3d0754a6u,0xbc294e41u,0xbd5640a6u,
        0xbdee0264u,0xbc94bd59u,0x3e33b7bdu,0x3d30ef80u,0x3d57f42eu,0x3d69ed18u,0xbc306bf0u,0x3d47c06bu,0x3e347876u,0x3dd32997u,0x3da01af7u,0x3d16c9e9u,
        0xbccbc634u,0x3ddaf793u,0x3e3a6852u,0x3ddf0950u,0x3d713055u,0x3d0fa43eu,0xbcefad5au,0x3d17b540u,0x3d9681b8u,0xbc809f94u,0xbc7db774u,0xbaeb034cu,
        0xbc918ed4u,0xbd16a226u,0x3d980329u,0x3d3513e4u,0x3c234f87u,0xbcb4f694u,0xbd028f88u,0x3caf192au,0x3da3e2e1u,0x3d4cd355u,0xbc18c6d9u,0xbcc341e9u,
        0xbd14831bu,0xbd46ad50u,0x3d7d8030u,0xbcf72f97u,0xbcc41174u,0xbca84144u,0xbd356848u,0xbb32d0fau,0x3d804189u,0x3cf397c6u,0x3ac720a0u,0xbd2743d2u,
        0xbd6f3066u,0x3d6301abu,0x3d8c2142u,0x3d118b54u,0xbc919926u,0xbd2e697cu,0xbd8091fcu,0xbc6ce0e9u,0x3d9f2dd1u,0xbca803f2u,0x3b6f5af8u,0x3ab487b0u,
        0xbb9d3dfau,0x3d168373u,0x3da0af42u,0x3d2161b6u,0x3cee6edcu,0xbc9afde4u,0xbc9adfbau,0x3dc25917u,0x3dac8efau,0x3d392126u,0x3c20c759u,0xbca94939u,
        0xbcbec6e0u,0x3cccf091u,0xbd56150eu,0xbdefd878u,0xbd824108u,0xbd1c8928u,0xbcfddc08u,0xbd94ab4au,0xbd53122cu,0xbd6a4d42u,0xbd1c4052u,0xbd6fac58u,
        0xbd38b622u,0xbc6c9f64u,0xbd3b52bbu,0xbd528dd1u,0xbd6b45eau,0xbd76d202u,0xbd4aa9b5u,0xbdacb0dfu,0x3d467b9cu,0x3c43ce00u,0x3d03ec4au,0x3d13bf46u,
        0x39db2f80u,0x3c25d312u,0x3d497e7eu,0x3d932b97u,0x3d6c2e09u,0x3c81382cu,0xbc6046fcu,0x3d8bd1c0u,0x3d613deeu,0x3d9f0b50u,0x3d1d2871u,0x3c65d9aeu,
        0xbc940aa4u,0xbad2ccc8u,0x3c7bcf07u,0xbd878ffeu,0xbd2e9e18u,0xbc77bd3eu,0xbd4c9cbau,0xbd2fc0f1u,0x3c83ed48u,0xbbcde26cu,0xbc8cb8b4u,0xbd11127fu,
        0xbd83326cu,0x3c79b728u,0x3cb36c2au,0xb9fe6e80u,0xbd1561f2u,0xbd18382au,0xbd8c2c36u,0xbd5fcc1cu,0xbcd47ec6u,0xbdfa7152u,0xbde1f3b6u,0xbd4eb280u,
        0xbe259bf0u,0xbdcfeaf3u,0xbcce7901u,0xbd7f7ef6u,0xbdadd2d6u,0xbd90ead8u,0xbe340df8u,0xbd31a72bu,0xbc9efa20u,0xbd67bf85u,0xbdd555a2u,0xbd947dadu,
        0xbe388adcu,0xbde7f088u,0x3d08c2efu,0xbbe1e668u,0x3cee2cddu,0x3d371bacu,0xbc270ccdu,0x3bdd12a3u,0x3d0bc5d2u,0x3d5926e2u,0x3d5f582du,0x3cc7f0fau,
        0xbcc716a2u,0x3d84e888u,0x3d238542u,0x3d70e652u,0x3d105295u,0x3cb9a5a5u,0xbceafdc8u,0xbba346b2u,0x3cad2f8fu,0xbd1d17c0u,0xbd56d506u,0xbce8dfe6u,
        0xbc5bb673u,0xbd5dcd70u,0x3cb33554u,0x3cb097dcu,0xbcdd2690u,0xbd479322u,0xbce16b76u,0x3b830a58u,0x3ce2b435u,0x3ce016beu,0xbd3d98e0u,0xbd4eb8cdu,
        0xbd02a94eu,0xbd86ec4du,0xbbdc3610u,0xbd887e82u,0xbd5c9d56u,0xbd2efa58u,0xbb54a06cu,0xbd06686cu,0xbbc41efcu,0xbbdccaa4u,0xbce8b730u,0xbd810ec4u,
        0xbc8e244au,0x3ccf8c9du,0xb9446f00u,0xba767900u,0xbd436130u,0xbd84a199u,0xbcb20b70u,0xbd367397u,0x3d2e9a86u,0x3d20953au,0x3d19a0dcu,0x3d220192u,
        0x3d1a7b85u,0x3d5c7fd5u,0x3d319d68u,0x3dcafc74u,0x3d80f14eu,0x3c9dbcc4u,0x3cc166ceu,0x3de55748u,0x3d495cd9u,0x3dd6dc2cu,0x3d32dd03u,0x3c8f716fu,
        0x3c9d7fa8u,0x3d2c74aau,0x3dc533a5u,0xbc62a13eu,0xbc72ce84u,0xbc9a16fcu,0x3c39a7aeu,0x3d143f1bu,0x3dc6b516u,0x3d3cbb5fu,0x3c2e3877u,0xbd202eaeu,
        0xbb35e328u,0x3dc136ebu,0x3dd294ceu,0x3d547ad0u,0xbc0ddde9u,0xbd275458u,0xbbea8e2cu,0x3cc867e1u,0x3c8e3222u,0xbcd1895cu,0xbc2b6602u,0x3c254b50u,
        0x3c2d6b7au,0x3cfe991eu,0x3c9437e8u,0x3d0c9f01u,0x3c75a0f8u,0xbc27416eu,0xbb66d3f8u,0x3db6bda5u,0x3cc3b6c8u,0x3d245e71u,0xbb8ceacfu,0xbc43d818u,
        0xbc01834au,0x3c9e82c9u,0xbc246554u,0xbd0e0eebu,0xbd82d203u,0xbdbe61fcu,0xbd0f365cu,0xbb19be9au,0xbc1859cau,0x3ccea988u,0xbd1d6247u,0xbde7f394u,
        0xbd48fe7au,0x3d6492d1u,0xbb657020u,0x3cfe2869u,0xbd6c67dfu,0xbdeb8669u,0xbd5af20eu,0xbc669c51u,0x3daa7c44u,0x3d9f8713u,0x3d8a1129u,0x3b34b1ecu,
        0xbd59097bu,0xbb8cc4dfu,0x3dabfdb6u,0x3e0d1c75u,0x3dbe3209u,0xbc8fb022u,0xbd8968ccu,0x3d5c961fu,0x3db7dd6eu,0x3e130c51u,0x3d96af3du,0xbc9dfb76u,
        0xbd926296u,0xbc83478du,0x3ccdb87cu,0xbdce07a9u,0xbdc4b35cu,0xbdf6f9ebu,0xbdfe7c12u,0xbdd9ede3u,0x3cd3be42u,0xbd26aba4u,0xbd90927cu,0xbe1045c1u,
        0xbe0db010u,0xbd45ad0bu,0x3d019e91u,0xbd0eec33u,0xbdb81548u,0xbe120f2cu,0xbe122cf5u,0xbdf1f378u,0x3dbdf5ddu,0xbd68781bu,0xbd0037ccu,0x3ba5bf28u,
        0x3d559ffeu,0x3bf5fb1du,0x3dbf774eu,0x3b4eb938u,0xbbbfb06cu,0xbc79ad2au,0x3d1bd7e0u,0x3d86770fu,0x3dcb5706u,0x3c12ac10u,0xbccdf74bu,0xbc8b21eau,
        0x3d09e44du,0xbb8a5e38u,0x3ba88920u,0xbd727df8u,0xbd99a4d0u,0xbd836204u,0xbdf470a6u,0xbd804614u,0x3bc0a034u,0x3a396d80u,0xbd4b07e1u,0xbdacf39cu,
        0xbe08aa5au,0xbb92eb70u,0x3c3f4ddcu,0x3bd52934u,0xbd8d06bcu,0xbdb08671u,0xbe0d273fu,0xbd984baau,0x3d004191u,0xbd047c42u,0xbc5d031bu,0x3b8bd898u,
        0xbd1c931cu,0xbd0ea6ebu,0x3d034473u,0x3ce1cedau,0x3c4403e0u,0xbc835039u,0xbd565b3au,0x3cbf0f9fu,0x3d1b03e4u,0x3d08a6ddu,0xbbf02500u,0xbc919b8eu,
        0xbd684ecdu,0xbd3eb216u,0x3d8cb5a4u,0xbd49a78cu,0xbd6e31c0u,0xbd372e3eu,0xbd94b1b6u,0xbca04a7cu,0x3d8e3716u,0x3c2ef08au,0xbd05f001u,0xbd8528b7u,
        0xbdb195c6u,0x3d1e097du,0x3d9a16ceu,0x3c86f726u,0xbd54f599u,0xbd88bb8cu,0xbdba8f8fu,0xbd003068u,
    };
    std::memcpy(map66.contents,weights66,sizeof(weights66));
    b_mtp_main_x    = mtl.alloc_private_rw(size_t(MC) * 5120 * 2);
    b_logits        = mtl.alloc_shared(12ULL * 129280ULL * 4);
    b_logits_mtp    = mtl.alloc_private_rw(11ULL * 129280ULL * 4);
    b_markov_bias   = mtl.alloc_private_rw(129280ULL * 4);
    b_argmax        = mtl.alloc_shared(256);
    b_tg_vals       = mtl.alloc_private_rw(12ULL * 32768ULL * 4);
    b_tg_idxs       = mtl.alloc_private_rw(12ULL * 32768ULL * 4);
    b_conf          = mtl.alloc_shared(256);
    b_active_map    = mtl.alloc_shared(129280ull*4);
    b_img_mask      = mtl.alloc_shared(size_t(MC));
    b_dummy         = mtl.alloc_private_rw(256);
    if (cfg.dual_decode || cfg.lane_mode()) {
        // These buffers hold the second lane's index-topk and packed residual
        // rows. Use optional Metal allocations here so a preparation flag can
        // fall back to the serial scheduler instead of aborting init().
        auto optional_private = [&](NSUInteger length) -> id<MTLBuffer> {
            return length ? [mtl.device newBufferWithLength:length
                                                     options:MTLResourceStorageModePrivate] : nil;
        };
        second_topk = optional_private(std::min<size_t>(b_idx_topk.length, size_t(12) * 512u * 4u));
        second_rows = optional_private(mtl.rows318.length);
        if (!second_topk || !second_rows) {
            second_topk = nil;
            second_rows = nil;
            std::fprintf(stderr, "[dual] second-lane workspace unavailable; serial target path only\n");
        }
    }
    if (cfg.load_vision) vision.init(mtl, repo);
    eng_event[0]    = [mtl.device newSharedEvent];
    eng_event[1]    = [mtl.device newSharedEvent];
    eng_event_val[0] = 0; eng_event_val[1] = 0;
    eng_next_ev[0]  = [mtl.device newSharedEvent];
    eng_next_ev[1]  = [mtl.device newSharedEvent];
    eng_next_val[0] = 0; eng_next_val[1] = 0;

    reset_kv();
    // Tables use only individual checkpoint vocabulary rows. Construct
    // before accepting requests, with no sequence or KV history.
    if(has_mtp && cfg.num_layers==40 && !order235.empty() && layers[0].wq_b.data78 &&
       mtp_layers[0].wq_b.data78){
        constexpr unsigned count=16380;
        auto tokens=mtl.alloc_shared(size_t(count)*4u);
        if(!tokens)return false;
        int32_t* ids=(int32_t*)tokens.contents;
        ids[0]=128799;slots234[128799]=0;
        unsigned n=1;
        for(int32_t word:order235){
            if(n==count)break;
            if(word>=128000)continue;
            if(word<0 || slots234[word]>=0)return false;
            ids[n]=word;slots234[word]=int32_t(n++);
        }
        if(n!=count)return false;
        const size_t big=size_t(count)*32768u*4u,small=size_t(count)*1120u;
        q234=mtl.alloc_private_rw(big);mix234=mtl.alloc_private_rw(small);
        draftQ235=mtl.alloc_private_rw(big);draftMix235=mtl.alloc_private_rw(small);
        bool ordered=mtl.ordered;
        mtl.ordered=true;
        bool ok=prime234(layers[0],tokens,count,q234,mix234);
        mtl.ordered=false;
        ok=ok && prime234(mtp_layers[0],tokens,count,draftQ235,draftMix235);
        mtl.ordered=ordered;
        if(!ok)return false;
        std::printf("First-layer embedding projections built, %u rows for each network, %.1f MiB\n",
                    count,double((big+small)*2u)/(1024.*1024.));
    }
    order235.clear();
    mtl.commit_residency();
    return true;
}

void DS41Engine::engram_fetch_signal(uint32_t layer_slot, uint32_t start_pos, uint32_t M,
                                     uint16_t* dst, id<MTLSharedEvent> ev, uint64_t ev_val,
                                     bool is_tree, uint32_t trunk_len, int32_t lt0, int32_t lt1,
                                     uint32_t n_alt, uint32_t leaf_depth,
                                     std::chrono::steady_clock::time_point dispatched) {
    uint64_t unique_rows = 0;
    if (is_tree) {
        int32_t lts[2] = {lt0, lt1};
        engram.fetch_engram_tree_bf16(layer_slot, start_pos, trunk_len, lts, n_alt, dst, leaf_depth, &unique_rows);
    } else {
        engram.fetch_engram_bf16(layer_slot, start_pos, M, dst, &unique_rows);
    }
    ev.signaledValue = ev_val;
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - dispatched).count();
    std::fprintf(stderr, "[engram] layer=%u M=%u start_pos=%u unique=%llu us=%lld ev=%llu\n",
                 layer_slot == 0u ? 1u : 14u, M, start_pos,
                 (unsigned long long)unique_rows, (long long)us, (unsigned long long)ev_val);
}

void DS41Engine::engram_fetch_pair_signal(uint32_t layer_slot, const PrefillPairRun& pair,
                                          uint16_t* dst, id<MTLSharedEvent> ev, uint64_t ev_val,
                                          std::chrono::steady_clock::time_point dispatched) {
    uint64_t u0 = 0, u1 = 0;
    const uint32_t m0 = pair.lane_rows[0], m1 = pair.lane_rows[1];
    // Primary lane's compressed-token history lives in engram.seq_cache; the
    // spare lane's lives in spare.seq. Update and fetch each lane's rows in
    // its own history, then restore the primary cache.
    engram.update_tokens(pair.lane_tokens[0], m0, pair.lane_start[0]);
    engram.fetch_engram_bf16(layer_slot, pair.lane_start[0], m0, dst, &u0);
    std::swap(engram.seq_cache, spare.seq);
    engram.update_tokens(pair.lane_tokens[1], m1, pair.lane_start[1]);
    engram.fetch_engram_bf16(layer_slot, pair.lane_start[1], m1, dst + size_t(m0) * 6144u, &u1);
    std::swap(engram.seq_cache, spare.seq);
    ev.signaledValue = ev_val;
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - dispatched).count();
    std::fprintf(stderr, "[engram] pair layer=%u M=%u+%u start=%u+%u unique=%llu us=%lld ev=%llu\n",
                 layer_slot == 0u ? 1u : 14u, m0, m1, pair.lane_start[0], pair.lane_start[1],
                 (unsigned long long)(u0 + u1), (long long)us, (unsigned long long)ev_val);
}

bool DS41Engine::check_cb_done(id<MTLCommandBuffer> cb, const char* what) {
    if (!cb || cb.status == MTLCommandBufferStatusCompleted) return true;
    const char* desc = cb.error ? cb.error.localizedDescription.UTF8String : nullptr;
    std::fprintf(stderr, "[metal] %s failed (status %ld): %s\n",
                 what, (long)cb.status, desc ? desc : "unknown error");
    gpu_context_failed = true;
    failed113 = true;
    mtl.ordered = false;
    return false;
}

void DS41Engine::wait_engram_prefetch() {
    if (eng_prefetch_grp) {
        dispatch_group_wait(eng_prefetch_grp, DISPATCH_TIME_FOREVER);
        eng_prefetch_grp = nullptr;
    }
    eng_prefetch_M = 0;
    eng_prefetch_start = UINT32_MAX;
}

void DS41Engine::prepare_prompt_engram(const int32_t* token_ids, uint32_t count, uint32_t start_pos) {
    wait_engram_prefetch();
    if (count > 0) engram.update_tokens(token_ids, count, start_pos);
}

bool DS41Engine::reserve_encoder_checkpoint() {
    // Reserve just the data consumed beyond the cut. Allocations remain
    // optional even when the ordinary second sequence already exists.
    if (spare.disabled || spare.encoder_disabled) return false;
    if (spare.residual) return true;
    auto like = [&](id<MTLBuffer> src) -> id<MTLBuffer> {
        if (!src) return nil;
        auto opts = src.storageMode == MTLStorageModeShared
            ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
        return [mtl.device newBufferWithLength:src.length options:opts];
    };
    auto h=like(b_h), pre=like(b_pre), x=like(b_x), inv=like(b_inv_rms), eng=like(b_eng_in[1]);
    if (!h || !pre || !x || !inv || !eng) {
        spare.encoder_disabled=true;
        std::fprintf(stderr,"[queue] no encoder workspace, yielding between chunks only\n");
        return false;
    }
    spare.residual=h;
    spare.mixing=pre;
    spare.norm=x;
    spare.inverse=inv;
    spare.engram14=eng;
    return true;
}

bool DS41Engine::exchange_prefill_sequence() {
    if (spare.disabled) return false;
    if (spare.kv.empty()) {
        // Mirrors the KV layout in init(), including optional MTP and r2
        // tails. A failed allocation declines the offer before any swap.
        auto allocate = [&](const std::vector<LayerKVCache>& source, std::vector<LayerKVCache>& dest) {
            dest.resize(source.size());
            for (size_t i=0; i<source.size(); ++i) {
                for (auto member : {&LayerKVCache::win_kv, &LayerKVCache::comp_kv,
                                    &LayerKVCache::comp_kv_st, &LayerKVCache::comp_sc_st, &LayerKVCache::idx_k}) {
                    id<MTLBuffer> b = source[i].*member;
                    if (!b) continue;
                    MTLResourceOptions opts = b.storageMode == MTLStorageModeShared
                        ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
                    dest[i].*member = [mtl.device newBufferWithLength:b.length options:opts];
                    if (!(dest[i].*member)) return false;
                }
            }
            return true;
        };
        auto like = [&](id<MTLBuffer> b, __strong id<MTLBuffer>& dest) {
            if (!b) return true;
            const auto opts = b.storageMode == MTLStorageModeShared
                ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
            dest = [mtl.device newBufferWithLength:b.length options:opts];
            return dest != nil;
        };
        if (!allocate(kv_caches, spare.kv) || !allocate(mtp_kv_caches, spare.mtp) ||
            !like(b_main_hidden, spare.hidden) || !like(b_mtp_main_x, spare.mtp_x) ||
            !like(b_active_map, spare.active_map)) {
            spare.kv.clear();
            spare.mtp.clear();
            spare.hidden = spare.mtp_x = spare.active_map = nil;
            spare.disabled = true;
            std::fprintf(stderr, "[queue] no spare sequence memory, continuing serially\n");
            return false;
        }
    }
    // Never swap seq_cache while a CPU hasher is using it. The next forward
    // regenerates the prefetched chunk from its own retained sequence.
    wait_engram_prefetch();
    kv_caches.swap(spare.kv);
    mtp_kv_caches.swap(spare.mtp);
    live_tokens.swap(spare.live);
    engram.seq_cache.swap(spare.seq);
    std::swap(kv_disk_last, spare.disk_tokens);
    // Pending accepted and rejected rows feed the *next* MTP projection.
    // Swapping pointers preserves them without a recomputation or copy.
    std::swap(b_main_hidden, spare.hidden);
    std::swap(b_mtp_main_x, spare.mtp_x);
    std::swap(b_active_map, spare.active_map);
    if (spare.residual) {
        std::swap(b_h, spare.residual);
        std::swap(b_pre, spare.mixing);
        std::swap(b_x, spare.norm);
        std::swap(b_inv_rms, spare.inverse);
        std::swap(b_eng_in[1], spare.engram14);
    }
    std::swap(active_count, spare.active_count);
    std::swap(mtp_main_x_ready, spare.projected);
    std::swap(discarded66, spare.discarded);
    std::swap(wrong107, spare.wrong);
    radius113 = 0;
    short113 = 0;
    scoresIndexed = failed113 = false;
    current_lane_id ^= 1u;
    return true;
}

uint32_t DS41Engine::lane_disk_last(uint32_t lane_id) const {
    if (lane_id == current_lane_id) return kv_disk_last;
    if (lane_id == (current_lane_id ^ 1u)) return spare.disk_tokens;
    return 0;
}

void DS41Engine::set_lane_disk_last(uint32_t lane_id, uint32_t value) {
    if (lane_id == current_lane_id) kv_disk_last = value;
    else if (lane_id == (current_lane_id ^ 1u)) spare.disk_tokens = value;
}

bool DS41Engine::select_lane(uint32_t lane_id) {
    if (lane_id >= 2u) return false;
    if (lane_id == current_lane_id) return true;
    return exchange_prefill_sequence();
}

bool DS41Engine::reset_lane(uint32_t lane_id) {
    if (lane_id >= 2u || gpu_inflight_lanes.load(std::memory_order_acquire)) return false;
    if (lane_id == current_lane_id) {
        reset_kv();
        radius113 = 0;
        short113 = 0;
        scoresIndexed = failed113 = false;
        active_count = 0;
        discarded66 = 0;
        wrong107 = -1;
        kv_disk_last = 0;
        return true;
    }
    // Parked spare lane: clear its sequence state in place without swapping
    // the working buffers or touching the currently selected lane.
    if (spare.disabled) return false;
    spare.live.clear();
    spare.seq.clear();
    for (auto& c : spare.kv) {
        if (c.win_kv) std::memset([c.win_kv contents], 0, [c.win_kv length]);
        if (c.comp_kv_st) std::memset([c.comp_kv_st contents], 0, [c.comp_kv_st length]);
        if (c.comp_sc_st) {
            float* p = (float*)[c.comp_sc_st contents];
            for (int j = 0; j < 512; ++j) p[j] = -1e30f;
        }
    }
    for (auto& c : spare.mtp)
        if (c.win_kv) std::memset([c.win_kv contents], 0, [c.win_kv length]);
    spare.active_count = 0;
    spare.discarded = 0;
    spare.wrong = -1;
    spare.projected = false;
    spare.disk_tokens = 0;
    return true;
}

void DS41Engine::reset_kv() {
    wait_engram_prefetch();
    mtp_main_x_ready = false;
    engram.reset();
    live_tokens.clear();
    for (auto& c : kv_caches) {
        std::memset([c.win_kv contents], 0, [c.win_kv length]);
        if (c.comp_kv_st) std::memset([c.comp_kv_st contents], 0, [c.comp_kv_st length]);
        if (c.comp_sc_st) {
            float* p = (float*)[c.comp_sc_st contents];
            for (int j = 0; j < 512; ++j) p[j] = -1e30f;
        }
    }
    for (auto& c : mtp_kv_caches) {
        std::memset([c.win_kv contents], 0, [c.win_kv length]);
    }
}

inline void membar(const MetalCtx& mtl, __unsafe_unretained id<MTLComputeCommandEncoder> enc) {
    mtl.barrier(enc);
}

static void encode_packed(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                          const FP8Weight& w, id<MTLBuffer> y, uint32_t m, uint32_t op,
                          id<MTLBuffer> freqs=nil, uint32_t start=0) {
    const bool wide=m>8u;
    const PsoId keys[3][2]={{PSO_packed_linear_1,PSO_packed_linear_2},
                            {PSO_packed_group_1,PSO_packed_group_2},
                            {PSO_packed_query_1,PSO_packed_query_2}};
    const int groups=(!wide||op==1)?8:(op==0?16:4);
    const int tiles=(!wide||op==1)?2:4;
    uint32_t params[4]={m,w.N,w.K,start};
    mtl.set_pso(enc,keys[op][wide]);
    mtl.set_buf(enc,x,0,0);mtl.set_buf(enc,w.packed,0,1);mtl.set_buf(enc,w.s,0,2);
    mtl.set_buf(enc,y,0,3);mtl.set_bytes(enc,params,sizeof(params),4);
    mtl.set_buf(enc,freqs?freqs:w.s,0,5);
    mtl.disp_tg(enc,MTLSizeMake(w.N/(8*tiles),1,1),MTLSizeMake(32*groups,1,1));
}


static bool dense_apply(MetalCtx& mtl,id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> x,const FP8Weight& w,id<MTLBuffer> y,
                        uint32_t M,uint32_t family,id<MTLBuffer> freqs=nil,
                        uint32_t pos=0,uint32_t trunk=0,uint32_t depth=1) {
    if(!M || M>12u || (M>7u && !mtl.ordered) || (family!=3u && !(mtl.dense&(1u<<family))))return false;
    struct Shape {PsoId pso; uint32_t grid,threads;};
    Shape v{};
    if(w.data78 && M<=7u){
        switch(16*family+M){
            case 1: v={PSO_dense78_query_1_2_1_1_9,4096,128};break;
            case 2: v={PSO_dense78_query_2_2_1_1_9,4096,128};break;
            case 3: v={PSO_dense78_query_3_2_1_1_9,4096,128};break;
            case 4: v={PSO_dense78_query_4_2_1_1_9,4096,128};break;
            case 5: v={PSO_dense78_query_5_4_1_1_9,4096,64};break;
            case 6: v={PSO_dense78_query_6_4_1_1_9,4096,64};break;
            case 7: v={PSO_dense78_query_7_4_1_1_9,4096,64};break;
            case 17: v={PSO_dense78_group_1_2_1_1_9,1024,128};break;
            case 18: v={PSO_dense78_group_2_2_1_1_9,1024,128};break;
            case 19: v={PSO_dense78_group_3_2_1_1_9,1024,128};break;
            case 20: v={PSO_dense78_group_4_2_1_1_9,1024,128};break;
            case 21: v={PSO_dense78_group_5_4_1_1_9,1024,64};break;
            case 22: v={PSO_dense78_group_6_4_1_1_9,1024,64};break;
            case 23: v={PSO_dense78_group_7_4_1_1_9,1024,64};break;
            case 49: v={PSO_dense78_project_1_2_1_1_9,640,128};break;
            case 50: v={PSO_dense78_project_2_2_1_1_9,640,128};break;
            case 51: v={PSO_dense78_project_3_2_1_1_9,640,128};break;
            case 52: v={PSO_dense78_project_4_2_1_1_9,640,128};break;
            case 53: v={PSO_dense78_project_5_4_1_1_9,640,64};break;
            case 54: v={PSO_dense78_project_6_4_1_1_9,640,64};break;
            case 55: v={PSO_dense78_project_7_4_1_1_9,640,64};break;
        }
    }
    if(family==2u && w.data78 && mtl.ordered && (M==1u || M==2u)){
        v={M==1u?PSO_dense78_share_1_2_1_1_9:PSO_dense78_share_2_2_1_1_9,1280u,64u};
    }
    const bool narrow345=mtl.ordered && M<=3u && v.threads && w.meta345 && family!=2u;
    if(narrow345){
        switch(16*family+M){
            case 1: v={PSO_small345_2_query_1_2_1_1_9,4096,128};break;
            case 2: v={PSO_small345_2_query_2_2_1_1_9,4096,128};break;
            case 3: v={PSO_small345_2_query_3_2_1_1_9,4096,128};break;
            case 17: v={PSO_small345_2_group_1_2_1_1_9,1024,128};break;
            case 18: v={PSO_small345_2_group_2_2_1_1_9,1024,128};break;
            case 19: v={PSO_small345_2_group_3_2_1_1_9,1024,128};break;
            case 49: v={PSO_small345_2_project_1_2_1_1_9,640,128};break;
            case 50: v={PSO_small345_2_project_2_2_1_1_9,640,128};break;
            case 51: v={PSO_small345_2_project_3_2_1_1_9,640,128};break;
            default:std::abort();
        }
    }
    const bool z78=v.threads!=0;
    if(!z78)switch(16*family+M) {
        case 11:v={PSO_strips33b_query_11_2_1_0_2_1,8192,128};break;
        case 12:v={PSO_strips33b_query_12_2_1_0_2_1,8192,128};break;
        case 26:v={PSO_strips33b_group_10_2_1_1_2_1,2048,128};break;
        case 27:v={PSO_strips33b_group_11_2_1_1_2_1,2048,128};break;
        case 28:v={PSO_strips33b_group_12_2_1_1_2_1,2048,128};break;
        case 59:v={PSO_strips33b_project_11_2_1_1_2_1,1280,128};break;
        case 60:v={PSO_strips33b_project_12_2_1_1_2_1,1280,128};break;
        case 43:v={PSO_strips33b_share_11_2_1_0_2_1,1280,128};break;
        case 44:v={PSO_strips33b_share_12_2_1_0_2_1,1280,128};break;

        case 8:v={PSO_vec30a_query_8_2_1_1,4096,128};break;
        case 9:v={PSO_vec30b_query_9_2_1_0,4096,128};break;
        case 10:v={PSO_vec30a_query_10_2_1_1,4096,128};break;
        case 24:v={PSO_vec30b_group_8_2_1_1,2048,64};break;
        case 25:v={PSO_vec30b_group_9_2_1_0,2048,64};break;
        case 56:v={PSO_vec30b_project_8_2_1_1,640,128};break;
        case 57:v={PSO_vec30b_project_9_2_1_0,640,128};break;
        case 58:v={PSO_vec30a_project_10_2_1_1,1280,64};break;
        case 40:v={PSO_vec30b_share_8_2_1_0,640,128};break;
        case 41:v={PSO_vec30b_share_9_2_1_0,640,128};break;
        case 42:v={PSO_vec30b_share_10_2_1_1,1280,64};break;


        case 2:v={PSO_dense19_query_2_4_1_0,4096,64};break;
        case 3:v={PSO_dense19_query_3_4_2_1,4096,64};break;
        case 4:v={PSO_dense19_query_4_2_1_1,8192,64};break;
        case 5:v={PSO_dense19_query_5_2_1_0,8192,64};break;
        case 7:v={PSO_dense19_query_7_2_1_0,8192,64};break;
        case 18:v={PSO_dense19_group_2_4_1_1,2048,32};break;
        case 19:v={PSO_dense19_group_3_4_2_1,1024,64};break;
        case 20:v={PSO_dense19_group_4_2_1_1,2048,64};break;
        case 21:v={PSO_dense19_group_5_2_1_1,4096,32};break;
        case 23:v={PSO_dense19_group_7_2_1_0,2048,64};break;
        case 35:v={PSO_dense19_share_3_4_2_1,1280,32};break;
        case 36:v={PSO_dense19_share_4_4_1_1,1280,32};break;
        case 37:v={PSO_dense19_share_5_2_1_0,1280,64};break;

        default:return false;
    }
    mtl.set_pso(enc,v.pso);
    mtl.set_buf(enc,x,0,0);
    mtl.set_buf(enc,z78?w.data78:w.w,0,1);
    if(z78)mtl.set_buf(enc,narrow345?w.meta345:w.meta78,0,6);
    mtl.set_buf(enc,w.s,0,2);
    if(family==0){
        WqbRopeParams p{M,w.N,w.K,pos,trunk,depth};
        mtl.set_buf(enc,freqs,0,3);mtl.set_buf(enc,y,0,4);mtl.set_bytes(enc,&p,sizeof(p),5);
    }else{
        GemmParams p{M,w.N,w.K};
        mtl.set_buf(enc,y,0,3);mtl.set_bytes(enc,&p,sizeof(p),4);
    }
    mtl.disp_tg(enc,MTLSizeMake(v.grid,1,1),MTLSizeMake(v.threads,1,1));
    return true;
}

static void encode_fp8_linear(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> X, const FP8Weight& W, id<MTLBuffer> Y, uint32_t M, size_t x_off = 0) {
    if(!mtl.ordered && M>=mtl.mma_from && M<=12u && W.packed && !x_off) {
        encode_packed(mtl,enc,X,W,Y,M,0);return;
    }
    if(W.N==5120u && W.K==2304u && !x_off && dense_apply(mtl,enc,X,W,Y,M,2u))return;
    if(W.N==5120u && W.K==8192u && !x_off && dense_apply(mtl,enc,X,W,Y,M,3u))return;
    GemmParams P{M, W.N, W.K};
    if (M >= 1 && M <= 7) {
        static const PsoId kv4[8] = {PSO_COUNT, PSO_fp8_gemv_v4_m1, PSO_fp8_gemv_v4_m2, PSO_fp8_gemv_v4_m3, PSO_fp8_gemv_v4_m4,
                                     PSO_fp8_gemv_v4_m5, PSO_fp8_gemv_v4_m6, PSO_fp8_gemv_v4_m7};
        mtl.set_pso(enc, kv4[M]);
        mtl.set_buf(enc, X, x_off, 0);
        mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2);
        mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &P, sizeof(P), 4);
        mtl.disp_tg(enc, MTLSizeMake((W.N + 3u) / 4u, 1, 1), MTLSizeMake(32, 1, 1));
    } else if (M >= 8 && M <= 12) {
        static const PsoId kv12[5] = {PSO_fp8_gemv_v10_m8, PSO_fp8_gemv_v12_m9, PSO_fp8_gemv_v12_m10, PSO_fp8_gemv_v12_m11, PSO_fp8_gemv_v12_m12};
        mtl.set_pso(enc,mtl.ordered && M==8 ? PSO_fp8_gemv_v12_m8 : kv12[M - 8]);
        mtl.set_buf(enc, X, x_off, 0);
        mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2);
        mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &P, sizeof(P), 4);
        mtl.disp_tg(enc, MTLSizeMake((W.N + 1u) / 2u, 1, 1), MTLSizeMake(32, 1, 1));
    } else {
        mtl.set_pso(enc, PSO_fp8_gemm_prefill_mpp_v13_64x64);
        mtl.set_buf(enc, X, x_off, 0);
        mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2);
        mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &P, sizeof(P), 4);
        mtl.disp_tg(enc, MTLSizeMake((W.N + 63u) / 64u, (M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
    }
}

static void encode_wo_a(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> O, const FP8Weight& W, id<MTLBuffer> Y, uint32_t M) {
    if(!mtl.ordered && M>=mtl.mma_from && M<=12u && W.packed) {
        encode_packed(mtl,enc,O,W,Y,M,1);return;
    }
    if(W.N==8192u && W.K==4096u && dense_apply(mtl,enc,O,W,Y,M,1u))return;
    GroupParams GP{M, 8, 1024, 4096};
    if (M >= 1 && M <= 7) {
        static const PsoId kn[8] = {PSO_COUNT, PSO_wo_a_fp8_v4_m1, PSO_wo_a_fp8_v4_m2, PSO_wo_a_fp8_v4_m3, PSO_wo_a_fp8_v4_m4,
                                    PSO_wo_a_fp8_v4_m5, PSO_wo_a_fp8_v4_m6, PSO_wo_a_fp8_v4_m7};
        mtl.set_pso(enc, kn[M]);
        mtl.set_buf(enc, O, 0, 0); mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2); mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &GP, sizeof(GP), 4);
        mtl.disp_tg(enc, MTLSizeMake(1024 / 4, 8, 1), MTLSizeMake(32, 1, 1));
    } else if (M >= 8 && M <= 12) {
        static const PsoId kn12[5] = {PSO_wo_a_fp8_v12_m8, PSO_wo_a_fp8_v12_m9, PSO_wo_a_fp8_v12_m10, PSO_wo_a_fp8_v12_m11, PSO_wo_a_fp8_v12_m12};
        mtl.set_pso(enc, kn12[M - 8]);
        mtl.set_buf(enc, O, 0, 0); mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2); mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &GP, sizeof(GP), 4);
        mtl.disp_tg(enc, MTLSizeMake(1024 / 2, 8, 1), MTLSizeMake(32, 1, 1));
    } else if (M >= 16) {
        mtl.set_pso(enc, PSO_wo_a_fp8_prefill_mpp_v13);
        mtl.set_buf(enc, O, 0, 0); mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2); mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &GP, sizeof(GP), 4);
        mtl.disp_tg(enc, MTLSizeMake((1024 + 63) / 64, (M + 63) / 64, 8), MTLSizeMake(128, 1, 1));
    } else if (false) {
        mtl.set_pso(enc, PSO_wo_a_fp8_prefill_mpp_v8);
        mtl.set_buf(enc, O, 0, 0); mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2); mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &GP, sizeof(GP), 4);
        mtl.disp_tg(enc, MTLSizeMake((1024 + 63) / 64, (M + 63) / 64, 8), MTLSizeMake(128, 1, 1));
    } else {
        mtl.set_pso(enc, PSO_wo_a_fp8_general);
        mtl.set_buf(enc, O, 0, 0); mtl.set_buf(enc, W.w, 0, 1);
        mtl.set_buf(enc, W.s, 0, 2); mtl.set_buf(enc, Y, 0, 3);
        mtl.set_bytes(enc, &GP, sizeof(GP), 4);
        mtl.disp_tg(enc, MTLSizeMake(1024 / 8, 8, M), MTLSizeMake(128, 1, 1));
    }
}

// Query and KV input projections share X. The two output row
// ranges keep the original reduction order and original FP8 weights.
static void encode_qkv(MetalCtx& mtl,id<MTLComputeCommandEncoder> enc,id<MTLBuffer> X,
                       const LayerWeights& L,id<MTLBuffer> Q,id<MTLBuffer> KV,uint32_t M) {
    if(!mtl.qkv || !M || M>12 || L.wq_a.N!=1280 || L.wkv.N!=512 || L.wq_a.K!=5120 || L.wkv.K!=5120) {
        encode_fp8_linear(mtl,enc,X,L.wq_a,Q,M);
        encode_fp8_linear(mtl,enc,X,L.wkv,KV,M);
        return;
    }
    static constexpr PsoId kernels[]={PSO_qk_1_1_1,PSO_qk_2_1_1,PSO_qk_3_2_0,PSO_qk_4_2_1,PSO_qk_5_2_1,PSO_qk_6_2_1,PSO_qk_7_2_1,PSO_qk_8_2_1,PSO_qk_9_2_0,PSO_qk_10_1_0,PSO_qk_11_1_1,PSO_qk_12_1_0};
    static constexpr uint32_t rows[]={1,1,2,2,2,2,2,2,2,1,1,1};
    struct RowGrid {PsoId pso;uint32_t grid,threads;};
    RowGrid v{};
    if(mtl.ordered)switch(M) {
        case 2:v={PSO_stripe_fuse_2_1_1_2_0,896,64};break;
        case 3:v={PSO_stripe_fuse_3_1_1_2_0,896,64};break;
        case 4:v={PSO_stripe_fuse_4_1_1_2_0,896,64};break;
        case 5:v={PSO_stripe_fuse_5_1_1_2_0,896,64};break;
        case 10:v={PSO_stripe_fuse_10_2_2_3_1,896,64};break;
        case 11:v={PSO_stripe_fuse_11_2_2_3_1,896,64};break;
        case 12:v={PSO_stripe_fuse_12_2_2_3_1,896,64};break;
    }
    mtl.set_pso(enc,v.threads?v.pso:kernels[M-1]);
    mtl.set_buf(enc,X,0,0);
    mtl.set_buf(enc,L.wq_a.w,0,1);mtl.set_buf(enc,L.wq_a.s,0,2);
    mtl.set_buf(enc,L.wkv.w,0,3);mtl.set_buf(enc,L.wkv.s,0,4);
    mtl.set_buf(enc,Q,0,5);mtl.set_buf(enc,KV,0,6);
    mtl.disp_tg(enc,MTLSizeMake(v.threads?v.grid:1792u/rows[M-1],1,1),MTLSizeMake(v.threads?v.threads:32,1,1));
}

static void encode_shared_w13(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> X, const LayerWeights& L, id<MTLBuffer> Out, id<MTLBuffer> TempU, uint32_t M) {
    (void)TempU;
    MoeParams MP{M, 2304, 5120, 1, M, 10.0f};
    if(mtl.ordered && (M==1u || M==2u) && L.shared_w1.data78 && L.shared_w3.data78){
        mtl.set_pso(enc,M==1u?PSO_common97_1_1_9:PSO_common97_2_1_9);
        mtl.set_buf(enc,X,0,0);
        mtl.set_buf(enc,L.shared_w1.data78,0,1);mtl.set_buf(enc,L.shared_w1.s,0,2);
        mtl.set_buf(enc,L.shared_w3.data78,0,3);mtl.set_buf(enc,L.shared_w3.s,0,4);
        mtl.set_buf(enc,Out,0,5);mtl.set_bytes(enc,&MP,sizeof(MP),6);
        mtl.set_buf(enc,L.shared_w1.meta78,0,7);mtl.set_buf(enc,L.shared_w3.meta78,0,8);
        mtl.disp_tg(enc,MTLSizeMake(576,1,1),MTLSizeMake(64,1,1));
        return;
    }
    if(M>=mtl.shmma && M<=12 && L.shared_w1.packed && L.shared_w3.packed){
        const bool one=M==10||M==11;
        mtl.set_pso(enc,M<=8?PSO_sh_mma_1_16_2:(one?PSO_sh_mma_2_8_1:PSO_sh_mma_2_16_2));
        mtl.set_buf(enc,X,0,0);
        mtl.set_buf(enc,L.shared_w1.packed,0,1);mtl.set_buf(enc,L.shared_w1.s,0,2);
        mtl.set_buf(enc,L.shared_w3.packed,0,3);mtl.set_buf(enc,L.shared_w3.s,0,4);
        mtl.set_buf(enc,Out,0,5);mtl.set_bytes(enc,&MP,sizeof(MP),6);
        mtl.disp_tg(enc,MTLSizeMake(one?288:144,1,1),MTLSizeMake(one?256:512,1,1));
        return;
    }
    struct RowGrid {PsoId pso;uint32_t grid,threads;};
    RowGrid v{};
    if(mtl.ordered)switch(M) {
        case 7:v={PSO_stripe_shared_7_2_1_1_0,576,64};break;
        case 8:v={PSO_stripe_shared_8_1_1_1_0,1152,64};break;
        case 9:v={PSO_stripe_shared_9_1_2_1_1,2304,64};break;
        case 10:v={PSO_stripe_shared_10_1_2_1_1,2304,64};break;
        case 11:v={PSO_stripe_shared_11_2_2_1_0,1152,64};break;
        case 12:v={PSO_stripe_shared_12_2_2_1_0,1152,64};break;
    }
    if(v.threads){
        mtl.set_pso(enc,v.pso);
        mtl.set_buf(enc,X,0,0);
        mtl.set_buf(enc,L.shared_w1.w,0,1);mtl.set_buf(enc,L.shared_w1.s,0,2);
        mtl.set_buf(enc,L.shared_w3.w,0,3);mtl.set_buf(enc,L.shared_w3.s,0,4);
        mtl.set_buf(enc,Out,0,5);mtl.set_bytes(enc,&MP,sizeof(MP),6);
        mtl.disp_tg(enc,MTLSizeMake(v.grid,1,1),MTLSizeMake(v.threads,1,1));
        return;
    }
    if (M == 1) {
        mtl.set_pso(enc,mtl.ordered?PSO_shared_w13_v4_m1:PSO_shared_w13_v2_m1);
        mtl.set_buf(enc, X, 0, 0);
        mtl.set_buf(enc, L.shared_w1.w, 0, 1); mtl.set_buf(enc, L.shared_w1.s, 0, 2);
        mtl.set_buf(enc, L.shared_w3.w, 0, 3); mtl.set_buf(enc, L.shared_w3.s, 0, 4);
        mtl.set_buf(enc, Out, 0, 5); mtl.set_bytes(enc, &MP, sizeof(MP), 6);
        if(mtl.ordered)mtl.disp_tg(enc,MTLSizeMake(1152,1,1),MTLSizeMake(32,1,1));
        else mtl.disp_tg(enc, MTLSizeMake((2304 + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
    } else if (M >= 2 && M <= 7) {
        static const PsoId kn[8] = {PSO_COUNT, PSO_COUNT, PSO_shared_w13_v4_m2, PSO_shared_w13_v4_m3, PSO_shared_w13_v4_m4,
                                    PSO_shared_w13_v4_m5, PSO_shared_w13_v4_m6, PSO_shared_w13_v4_m7};
        mtl.set_pso(enc, kn[M]);
        mtl.set_buf(enc, X, 0, 0);
        mtl.set_buf(enc, L.shared_w1.w, 0, 1); mtl.set_buf(enc, L.shared_w1.s, 0, 2);
        mtl.set_buf(enc, L.shared_w3.w, 0, 3); mtl.set_buf(enc, L.shared_w3.s, 0, 4);
        mtl.set_buf(enc, Out, 0, 5); mtl.set_bytes(enc, &MP, sizeof(MP), 6);
        mtl.disp_tg(enc, MTLSizeMake((2304 + 1) / 2, 1, 1), MTLSizeMake(32, 1, 1));
    } else if (M >= 8 && M <= 12) {
        static const PsoId kn12[5] = {PSO_shared_w13_v12_m8, PSO_shared_w13_v12_m9, PSO_shared_w13_v12_m10, PSO_shared_w13_v12_m11, PSO_shared_w13_v12_m12};
        mtl.set_pso(enc, kn12[M - 8]);
        mtl.set_buf(enc, X, 0, 0);
        mtl.set_buf(enc, L.shared_w1.w, 0, 1); mtl.set_buf(enc, L.shared_w1.s, 0, 2);
        mtl.set_buf(enc, L.shared_w3.w, 0, 3); mtl.set_buf(enc, L.shared_w3.s, 0, 4);
        mtl.set_buf(enc, Out, 0, 5); mtl.set_bytes(enc, &MP, sizeof(MP), 6);
        mtl.disp_tg(enc, MTLSizeMake(2304, 1, 1), MTLSizeMake(32, 1, 1));
    } else if (M >= 16) {
        mtl.set_pso(enc, PSO_shared_w13_swiglu_prefill_mpp_v13);
        mtl.set_buf(enc, X, 0, 0);
        mtl.set_buf(enc, L.shared_w1.w, 0, 1); mtl.set_buf(enc, L.shared_w1.s, 0, 2);
        mtl.set_buf(enc, L.shared_w3.w, 0, 3); mtl.set_buf(enc, L.shared_w3.s, 0, 4);
        mtl.set_buf(enc, Out, 0, 5); mtl.set_bytes(enc, &MP, sizeof(MP), 6);
        mtl.disp_tg(enc, MTLSizeMake((2304 + 31) / 32, (M + 63) / 64, 1), MTLSizeMake(128, 1, 1));
    } else if (false) {
        mtl.set_pso(enc, PSO_shared_w13_swiglu_prefill_mpp_v8);
        mtl.set_buf(enc, X, 0, 0);
        mtl.set_buf(enc, L.shared_w1.w, 0, 1); mtl.set_buf(enc, L.shared_w1.s, 0, 2);
        mtl.set_buf(enc, L.shared_w3.w, 0, 3); mtl.set_buf(enc, L.shared_w3.s, 0, 4);
        mtl.set_buf(enc, Out, 0, 5); mtl.set_bytes(enc, &MP, sizeof(MP), 6);
        mtl.disp_tg(enc, MTLSizeMake((2304 + 31) / 32, (M + 63) / 64, 1), MTLSizeMake(128, 1, 1));
    } else {
        mtl.set_pso(enc, PSO_shared_fp8_w13_swiglu);
        mtl.set_buf(enc, X, 0, 0);
        mtl.set_buf(enc, L.shared_w1.w, 0, 1); mtl.set_buf(enc, L.shared_w1.s, 0, 2);
        mtl.set_buf(enc, L.shared_w3.w, 0, 3); mtl.set_buf(enc, L.shared_w3.s, 0, 4);
        mtl.set_buf(enc, Out, 0, 5); mtl.set_bytes(enc, &MP, sizeof(MP), 6);
        mtl.disp_tg(enc, MTLSizeMake((2304 + 7) / 8, M, 1), MTLSizeMake(128, 1, 1));
    }
}

static void encode_hc_rms(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> cur_h, id<MTLBuffer> b_inv_rms, uint32_t M) {
    HcParams HP{M, 5120, 4, 20, 1e-20f, 1e-6f};
    mtl.set_pso(enc, PSO_hc_rms_only);
    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, b_inv_rms, 0, 1);
    mtl.set_bytes(enc, &HP, sizeof(HP), 2);
    mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
}

static void encode_hc_dots(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> cur_h, id<MTLBuffer> hc_fn,
                           id<MTLBuffer> b_inv_rms, id<MTLBuffer> b_hc_mixes, uint32_t M) {
    HcParams HP{M, 5120, 4, 20, 1e-20f, 1e-6f};
    if (M >= 16) {
        mtl.set_pso(enc, PSO_hc_mixes_dots_prefill);
        mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, hc_fn, 0, 1);
        mtl.set_buf(enc, b_inv_rms, 0, 2); mtl.set_buf(enc, b_hc_mixes, 0, 3);
        mtl.set_bytes(enc, &HP, sizeof(HP), 4);
        mtl.disp_tg(enc, MTLSizeMake(1, (M + 63) / 64, 1), MTLSizeMake(256, 1, 1));
    } else {
        const bool multi=(mtl.multi&1) && M>=2 && M<=8;
        mtl.set_pso(enc,multi?PSO_hc_mixes_dots_multi:PSO_hc_mixes_dots_parallel);
        mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, hc_fn, 0, 1);
        mtl.set_buf(enc, b_inv_rms, 0, 2); mtl.set_buf(enc, b_hc_mixes, 0, 3);
        mtl.set_bytes(enc, &HP, sizeof(HP), 4);
        mtl.disp_tg(enc, MTLSizeMake(24, multi?1:M, 1), MTLSizeMake(256, 1, 1));
    }
}

static void encode_hc_sinkhorn(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> b_hc_mixes, id<MTLBuffer> hc_scale, id<MTLBuffer> hc_base,
                               id<MTLBuffer> out_pre, id<MTLBuffer> out_post, id<MTLBuffer> out_comb, uint32_t M) {
    HcParams HP{M, 5120, 4, 20, 1e-20f, 1e-6f};
    mtl.set_pso(enc, PSO_hc_sinkhorn_finish);
    mtl.set_buf(enc, b_hc_mixes, 0, 0); mtl.set_buf(enc, hc_scale, 0, 1);
    mtl.set_buf(enc, hc_base, 0, 2); mtl.set_buf(enc, out_pre, 0, 3);
    mtl.set_buf(enc, out_post, 0, 4); mtl.set_buf(enc, out_comb, 0, 5);
    mtl.set_bytes(enc, &HP, sizeof(HP), 6);
    mtl.disp_tg(enc, MTLSizeMake((M+31u)/32u, 1, 1), MTLSizeMake(32, 1, 1));
}

static void encode_bf16_linear(MetalCtx& mtl, id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> X, id<MTLBuffer> W, id<MTLBuffer> Y,
                               uint32_t M, uint32_t N, uint32_t K, bool to_f32, size_t x_off = 0) {
    GemmParams P{M, N, K};
    if (M >= 16) {
        mtl.set_pso(enc, to_f32 ? PSO_bf16_gemm_prefill_mpp_to_f32 : PSO_bf16_gemm_prefill_mpp_to_bf16);
        mtl.set_buf(enc, X, x_off, 0); mtl.set_buf(enc, W, 0, 1);
        mtl.set_buf(enc, Y, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
        mtl.disp_tg(enc, MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
    } else {
        const bool multi=(mtl.multi&4) && M>=2 && M<=8;
        mtl.set_pso(enc, multi ? (to_f32?PSO_bf16_gemv_multi_f32:PSO_bf16_gemv_multi_bf16)
                               : (to_f32?PSO_bf16_gemv_to_f32:PSO_bf16_gemv_to_bf16));
        mtl.set_buf(enc, X, x_off, 0); mtl.set_buf(enc, W, 0, 1);
        mtl.set_buf(enc, Y, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
        mtl.disp_tg(enc, MTLSizeMake((N + 3) / 4, multi?1:M, 1), MTLSizeMake(128, 1, 1));
    }
}

// One vector strip per SIMD group. Use the same eight partial sums as
// the original single threadgroup kernel, then combine in the same order.
static void encode_residual_strips(MetalCtx& mtl,id<MTLComputeCommandEncoder> enc,
       id<MTLBuffer> residual,id<MTLBuffer> post,id<MTLBuffer> comb,id<MTLBuffer> pre,
       id<MTLBuffer> norm,id<MTLBuffer> out,id<MTLBuffer> rms,id<MTLBuffer> x,id<MTLBuffer> tmp,
       uint32_t m,id<MTLBuffer> src,id<MTLBuffer> pairs=nil,uint32_t topk=0) {
    uint32_t i=0;
    const bool moe=pairs!=nil;
    const bool split158=topk!=3;
    if(split158)mtl.set_pso(enc,moe?PSO_sum155_13_rs_m_8_k6:PSO_sum155_13_rs_a_8);
    else mtl.set_pso(enc,PSO_rs_m_8_k3);
    if(moe)mtl.set_buf(enc,pairs,0,i++);
    mtl.set_buf(enc,src,0,i++);
    mtl.set_buf(enc,residual,0,i++);mtl.set_buf(enc,post,0,i++);
    mtl.set_buf(enc,comb,0,i++);mtl.set_buf(enc,pre,0,i++);
    mtl.set_buf(enc,norm,0,i++);mtl.set_buf(enc,out,0,i++);
    mtl.set_buf(enc,rms,0,i++);mtl.set_buf(enc,x,0,i++);
    if(moe){
        MoeHcFusedParams fp{m,5120,topk,1e-20f};
        mtl.set_bytes(enc,&fp,sizeof(fp),i++);
    }else{
        NormParams np{m,5120,1e-20f};
        mtl.set_bytes(enc,&np,sizeof(np),i++);
    }
    mtl.set_buf(enc,tmp,0,i);
    mtl.disp_tg(enc,MTLSizeMake(8,m,1),MTLSizeMake(split158?160u:32u,1,1));
    membar(mtl,enc);
    mtl.set_pso(enc,PSO_rs_finish_8);
    mtl.set_buf(enc,tmp,0,0);mtl.set_buf(enc,norm,0,1);
    mtl.set_buf(enc,x,0,2);mtl.set_buf(enc,rms,0,3);
    constexpr uint32_t sg=8u;
    mtl.disp_tg(enc,MTLSizeMake(40/sg,m,1),MTLSizeMake(32*sg,1,1));
}

static void encode_moe_ffn_concurrent(DS41Engine& eng, id<MTLComputeCommandEncoder> __strong& enc, const LayerWeights& L,
                                      id<MTLBuffer> cur_h, id<MTLBuffer> nxt_pre, id<MTLBuffer> b_post, id<MTLBuffer> b_comb,
                                      id<MTLBuffer> b_x, id<MTLBuffer> b_sub_out, uint32_t M, bool with_hc, bool defer_reduce = false,
                                      bool has_img = false) {
    auto& mtl = eng.mtl;
    auto b_gate_scores = eng.b_gate_scores;
    auto b_pair_tok = eng.b_pair_tok, b_pair_exp = eng.b_pair_exp, b_pair_w = eng.b_pair_w;
    auto b_sh_mid = eng.b_sh_mid, b_sh_out = eng.b_sh_out, b_moe_mid = eng.b_moe_mid;
    MoeGateParams MGP{M, L.n_routed_experts, 5120, L.topk_experts, 1.5f};
    if(mtl.fastgate && (mtl.optimized_experts&2u) && (M>=2 || mtl.ordered) && M<=12) MGP.wide_w2=1;

    // WAVE A (CONCURRENT): hc_ffn_dots + moe_gate_scores + shared_w13!
    if (with_hc) encode_hc_dots(mtl, enc, cur_h, L.hc_ffn_fn, eng.b_inv_rms, eng.b_hc_mixes, M);
    if (M >= 16) {
        GemmParams GP{M, L.n_routed_experts, 5120};
        mtl.set_pso(enc, PSO_bf16_gemm_prefill_mpp_moe_gate);
        mtl.set_buf(enc, b_x, 0, 0); mtl.set_buf(enc, L.gate_w, 0, 1);
        mtl.set_buf(enc, b_gate_scores, 0, 2); mtl.set_bytes(enc, &GP, sizeof(GP), 3);
        mtl.disp_tg(enc, MTLSizeMake((L.n_routed_experts + 63u) / 64u, (M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
    } else {
        const bool wide=mtl.ordered && (M==1 || M>8) && M<=12;
        const bool multi=wide || ((mtl.multi&2) && M>=2 && M<=8);
        const bool group45=multi && L.topk_experts==6 && (M==3||M==5||M==6);
        if(group45)mtl.set_pso(enc,PSO_gate39_2_4_0);
        else mtl.set_pso(enc,wide?PSO_moe_gate_scores_ordered:(multi?PSO_moe_gate_scores_multi:PSO_moe_gate_scores_parallel));
        mtl.set_buf(enc, b_x, 0, 0); mtl.set_buf(enc, L.gate_w, 0, 1);
        mtl.set_buf(enc, b_gate_scores, 0, 2); mtl.set_bytes(enc, &MGP, sizeof(MGP), 3);
        mtl.disp_tg(enc, MTLSizeMake((L.n_routed_experts+3)/4,group45?(M+1)/2:(multi?1:M),1), MTLSizeMake(128, 1, 1));
    }
    encode_shared_w13(mtl, enc, b_x, L, b_sh_mid, b_moe_mid, M);
    if (with_hc) membar(mtl, enc);

    uint32_t npairs = M * L.topk_experts;
    if ((M >= 2 || mtl.ordered) && M <= 12) {
        // WAVE B (CONCURRENT): hc_ffn_sinkhorn + MEGA-FUSED moe_gate_select_and_dedup + shared_w2!
        if (with_hc) encode_hc_sinkhorn(mtl, enc, eng.b_hc_mixes, L.hc_ffn_scale, L.hc_ffn_base, nxt_pre, b_post, b_comb, M);
        mtl.set_pso(enc, mtl.fastgate?PSO_route_compact:PSO_moe_gate_select_and_dedup);
        mtl.set_buf(enc, b_gate_scores, 0, 0); mtl.set_buf(enc, L.gate_bias, 0, 1);
        mtl.set_buf(enc, eng.b_moe_dedup, 0, 2);
        mtl.set_buf(enc, eng.b_moe_ind_w13, 0, 3); mtl.set_buf(enc, eng.b_moe_ind_w2, 0, 4);
        mtl.set_bytes(enc, &MGP, sizeof(MGP), 5);
        mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(M * 32u, 1, 1));
        encode_fp8_linear(mtl, enc, b_sh_mid, L.shared_w2, b_sh_out, M);
        if (with_hc) membar(mtl, enc);

        MoeParams MP13{M, 2304, 5120, L.topk_experts, npairs, 10.0f};
        const bool do69_13=L.gates_paired || (L.view1 && MGP.wide_w2);
        // An expert can receive at most one assignment per input row.
        const bool narrow426=mtl.ordered && L.topk_experts==6 &&
            L.gates_paired && MGP.wide_w2 && M>=1u && M<=4u;
        if(do69_13)mtl.set_bytes(enc,L.idx13,sizeof(L.idx13),8);
        mtl.set_pso(enc, narrow426?PsoId(PSO_g400_2_1_1+M-1u):L.gates_paired?PSO_apply_gates272:do69_13?PSO_band125_w13_9:((mtl.optimized_experts&1u)?PSO_m16_w13_2_2_6_1:PSO_mxfp4_moe_w13_dedup_v13));
        mtl.set_buf(enc, b_x, 0, 0);
        mtl.set_buf(enc, L.exp_w1, 0, 1); mtl.set_buf(enc, do69_13?L.view1:L.exp_s1, 0, 2);
        mtl.set_buf(enc, L.exp_w3, 0, 3); mtl.set_buf(enc, do69_13?L.view3:L.exp_s3, 0, 4);
        mtl.set_buf(enc, eng.b_moe_dedup, 0, 5); mtl.set_buf(enc, b_moe_mid, 0, 6);
        mtl.set_bytes(enc, &MP13, sizeof(MP13), 7);
        mtl.disp_ind(enc, eng.b_moe_ind_w13, 0, MTLSizeMake(32, 1, 1));
        if (with_hc) membar(mtl, enc);

        MoeParams MP2{M, 5120, 2304, L.topk_experts, npairs, 10.0f};
        const bool do69_2=L.view2 && MGP.wide_w2;
        if(do69_2)mtl.set_bytes(enc,L.idx2,sizeof(L.idx2),6);
        mtl.set_pso(enc, (narrow426 && do69_2)?PsoId(PSO_d400_4_1_1+M-1u):do69_2?PSO_s69_w2_4_1_4_1:(MGP.wide_w2?PSO_m16_w2_4_1_4_1:PSO_mxfp4_moe_w2_dedup_v13));
        mtl.set_buf(enc, b_moe_mid, 0, 0);
        mtl.set_buf(enc, L.exp_w2, 0, 1); mtl.set_buf(enc, do69_2?L.view2:L.exp_s2, 0, 2);
        mtl.set_buf(enc, eng.b_moe_dedup, 0, 3); mtl.set_buf(enc, eng.b_moe_sorted_out, 0, 4);
        mtl.set_bytes(enc, &MP2, sizeof(MP2), 5);
        mtl.disp_ind(enc, eng.b_moe_ind_w2, 0, MTLSizeMake(32, 1, 1));
        if (!defer_reduce) {
            if (with_hc) membar(mtl, enc);
            mtl.set_pso(enc, PSO_moe_reduce_pairs_add_shared);
            mtl.set_buf(enc, eng.b_moe_sorted_out, 0, 0); mtl.set_buf(enc, b_sh_out, 0, 1);
            mtl.set_buf(enc, b_sub_out, 0, 2); mtl.set_bytes(enc, &MP2, sizeof(MP2), 3);
            mtl.disp_th(enc, MTLSizeMake(5120, M, 1), MTLSizeMake(256, 1, 1));
        }
    } else if (M >= 16) {
        if (with_hc) encode_hc_sinkhorn(mtl, enc, eng.b_hc_mixes, L.hc_ffn_scale, L.hc_ffn_base, nxt_pre, b_post, b_comb, M);
        if (has_img && L.gate_bias_vl != nil) {
            mtl.set_pso(enc, PSO_moe_gate_select_topk_vl);
            mtl.set_buf(enc, b_gate_scores, 0, 0); mtl.set_buf(enc, L.gate_bias, 0, 1);
            mtl.set_buf(enc, L.gate_bias_vl, 0, 2); mtl.set_buf(enc, eng.b_img_mask, 0, 3);
            mtl.set_buf(enc, b_pair_tok, 0, 4); mtl.set_buf(enc, b_pair_exp, 0, 5);
            mtl.set_buf(enc, b_pair_w, 0, 6); mtl.set_bytes(enc, &MGP, sizeof(MGP), 7);
        } else {
            mtl.set_pso(enc, PSO_moe_gate_select_topk);
            mtl.set_buf(enc, b_gate_scores, 0, 0); mtl.set_buf(enc, L.gate_bias, 0, 1);
            mtl.set_buf(enc, b_pair_tok, 0, 2); mtl.set_buf(enc, b_pair_exp, 0, 3);
            mtl.set_buf(enc, b_pair_w, 0, 4); mtl.set_bytes(enc, &MGP, sizeof(MGP), 5);
        }
        mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(32, 1, 1));
        encode_fp8_linear(mtl, enc, b_sh_mid, L.shared_w2, b_sh_out, M);
        if (with_hc) membar(mtl, enc);

        bool use_v13_moe = (M >= 256u && !(mtl.stable&2));
        // Tile metadata lives in the decode-only dedup scratch. One trailing
        // tile of at most eight rows per expert fits in 384 * 16 bytes.
        // Long chunks already fill the large tiles. Preserve the original
        // path there, for image rows and for other expert layouts.
        const bool short_prefill = M < 1024u && mtl.stable == 1 && L.gates_paired &&
                                   L.n_routed_experts == 384u && L.topk_experts == 6u && !has_img;
        static constexpr PsoId tile_pso[] = {
            PSO_prefill_gates_8, PSO_prefill_gates272_16, PSO_prefill_gates272_32,
            PSO_prefill_down_8, PSO_prefill_down_16, PSO_mxfp4_grouped_w2_mpp_32
        };
        static constexpr uint32_t tile_columns[] = {16, 64, 64, 32, 32, 64};
        static constexpr uint32_t tile_threads[] = {32, 128, 128, 64, 64, 128};
        MoeParams BP{M, L.n_routed_experts, 5120, L.topk_experts, npairs, 10.0f};
        mtl.set_pso(enc, short_prefill ? PSO_route_short_prefill : (mtl.stable&1) ?
            (use_v13_moe ? PSO_stable_moe_build_buckets_and_tiles_v13 : PSO_stable_moe_build_buckets_and_tiles_v8)
           :(use_v13_moe ? PSO_moe_build_buckets_and_tiles_v13 : PSO_moe_build_buckets_and_tiles_v8));
        mtl.set_buf(enc, b_pair_tok, 0, 0); mtl.set_buf(enc, b_pair_exp, 0, 1);
        mtl.set_buf(enc, b_pair_w, 0, 2); mtl.set_buf(enc, eng.b_moe_sorted_tok, 0, 3);
        mtl.set_buf(enc, eng.b_moe_sorted_w, 0, 4); mtl.set_buf(enc, eng.b_moe_pair_to_s, 0, 5);
        mtl.set_buf(enc, eng.b_moe_tiles, 0, 6); mtl.set_buf(enc, eng.b_moe_tiles32, 0, 7);
        mtl.set_buf(enc, eng.b_moe_ind_w13, 0, 8); mtl.set_buf(enc, eng.b_moe_ind_w2, 0, 9);
        mtl.set_bytes(enc, &BP, sizeof(BP), 10);
        if (short_prefill) {
            mtl.set_buf(enc, eng.b_moe_dedup, 0, 11);
            mtl.set_bytes(enc, tile_columns, sizeof(tile_columns), 12);
        }
        mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        if (with_hc) membar(mtl, enc);

        MoeParams MP13{M, 2304, 5120, L.topk_experts, npairs, 10.0f};
        auto split_tiles = [&](bool gate) {
            for (unsigned i=0; i<(use_v13_moe ? 3u : 2u); ++i) {
                unsigned j = gate ? i : i+3u;
                mtl.set_pso(enc, tile_pso[j]);
                mtl.set_buf(enc,i==0 ? eng.b_moe_dedup : i==1 ? eng.b_moe_tiles : eng.b_moe_tiles32,
                            0,gate ? 7 : 3);
                mtl.disp_ind(enc,gate ? eng.b_moe_ind_w13 : eng.b_moe_ind_w2,
                             12*i,MTLSizeMake(tile_threads[j],1,1));
            }
        };
        mtl.set_buf(enc, b_x, 0, 0);
        mtl.set_buf(enc, L.exp_w1, 0, 1); mtl.set_buf(enc, L.exp_s1, 0, 2);
        mtl.set_buf(enc, L.exp_w3, 0, 3); mtl.set_buf(enc, L.exp_s3, 0, 4);
        mtl.set_buf(enc, eng.b_moe_sorted_tok, 0, 5); mtl.set_buf(enc, eng.b_moe_sorted_w, 0, 6);
        mtl.set_buf(enc, b_moe_mid, 0, 8);
        mtl.set_bytes(enc, &MP13, sizeof(MP13), 9);
        if (short_prefill) {
            split_tiles(true);
        } else {
            // Disjoint tiles, one command per size. The legacy 16-row
            // indirect command follows the 32-row command only for v13.
            if (use_v13_moe) {
                mtl.set_pso(enc, L.gates_paired ? PSO_prefill_gates272_32 : PSO_mxfp4_grouped_w13_swiglu_mpp_32_v13);
                mtl.set_buf(enc, eng.b_moe_tiles32, 0, 7);
                mtl.disp_ind(enc, eng.b_moe_ind_w13, 0, MTLSizeMake(128, 1, 1));
            }
            mtl.set_pso(enc, L.gates_paired ? PSO_prefill_gates272_16 : PSO_mxfp4_grouped_w13_swiglu_mpp_16);
            mtl.set_buf(enc, eng.b_moe_tiles, 0, 7);
            mtl.disp_ind(enc, eng.b_moe_ind_w13, use_v13_moe ? 12 : 0, MTLSizeMake(128, 1, 1));
        }
        if (with_hc) membar(mtl, enc);

        MoeParams MP2{M, 5120, 2304, L.topk_experts, npairs, 10.0f};
        if (!short_prefill) mtl.set_pso(enc, PSO_mxfp4_grouped_w2_mpp_32);
        mtl.set_buf(enc, b_moe_mid, 0, 0);
        mtl.set_buf(enc, L.exp_w2, 0, 1); mtl.set_buf(enc, L.exp_s2, 0, 2);
        mtl.set_buf(enc, eng.b_moe_tiles32, 0, 3); mtl.set_buf(enc, eng.b_moe_sorted_out, 0, 4);
        mtl.set_bytes(enc, &MP2, sizeof(MP2), 5);
        if (short_prefill) split_tiles(false);
        else mtl.disp_ind(enc, eng.b_moe_ind_w2, 0, MTLSizeMake(128, 1, 1));
        if (with_hc) membar(mtl, enc);

        mtl.set_pso(enc, PSO_moe_unpermute_add_shared);
        mtl.set_buf(enc, eng.b_moe_sorted_out, 0, 0); mtl.set_buf(enc, eng.b_moe_pair_to_s, 0, 1);
        mtl.set_buf(enc, b_sh_out, 0, 2); mtl.set_buf(enc, b_sub_out, 0, 3);
        mtl.set_bytes(enc, &MP2, sizeof(MP2), 4);
        mtl.disp_th(enc, MTLSizeMake(5120, M, 1), MTLSizeMake(256, 1, 1));
    } else {
        // M == 1: overlap shared_w2 with moe_gate_select_topk + hc_ffn_sinkhorn!
        if (with_hc) encode_hc_sinkhorn(mtl, enc, eng.b_hc_mixes, L.hc_ffn_scale, L.hc_ffn_base, nxt_pre, b_post, b_comb, M);
        mtl.set_pso(enc, PSO_moe_gate_select_topk);
        mtl.set_buf(enc, b_gate_scores, 0, 0); mtl.set_buf(enc, L.gate_bias, 0, 1);
        mtl.set_buf(enc, b_pair_tok, 0, 2); mtl.set_buf(enc, b_pair_exp, 0, 3);
        mtl.set_buf(enc, b_pair_w, 0, 4); mtl.set_bytes(enc, &MGP, sizeof(MGP), 5);
        mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(32, 1, 1));
        encode_fp8_linear(mtl, enc, b_sh_mid, L.shared_w2, b_sh_out, M);
        if (with_hc) membar(mtl, enc);

        MoeParams MP{M, 2304, 5120, L.topk_experts, npairs, 10.0f};
        mtl.set_pso(enc, L.gates_paired?PSO_single_gates272:PSO_mxfp4_moe_w13_swiglu);
        mtl.set_buf(enc, b_x, 0, 0);
        mtl.set_buf(enc, L.exp_w1, 0, 1); mtl.set_buf(enc, L.exp_s1, 0, 2);
        mtl.set_buf(enc, L.exp_w3, 0, 3); mtl.set_buf(enc, L.exp_s3, 0, 4);
        mtl.set_buf(enc, b_pair_tok, 0, 5); mtl.set_buf(enc, b_pair_exp, 0, 6);
        mtl.set_buf(enc, b_pair_w, 0, 7); mtl.set_buf(enc, b_moe_mid, 0, 8);
        mtl.set_bytes(enc, &MP, sizeof(MP), 9);
        mtl.disp_tg(enc, MTLSizeMake((2304 + 7) / 8, npairs, 1), MTLSizeMake(128, 1, 1));
        if (with_hc) membar(mtl, enc);

        MoeParams MP2{M, 5120, 2304, L.topk_experts, npairs, 10.0f};
        mtl.set_pso(enc, PSO_mxfp4_moe_w2_reduce_add_shared);
        mtl.set_buf(enc, b_moe_mid, 0, 0);
        mtl.set_buf(enc, L.exp_w2, 0, 1); mtl.set_buf(enc, L.exp_s2, 0, 2);
        mtl.set_buf(enc, b_pair_exp, 0, 3); mtl.set_buf(enc, b_sh_out, 0, 4);
        mtl.set_buf(enc, b_sub_out, 0, 5); mtl.set_bytes(enc, &MP2, sizeof(MP2), 6);
        mtl.disp_tg(enc, MTLSizeMake((5120 + 7) / 8, M, 1), MTLSizeMake(128, 1, 1));
    }
}

bool DS41Engine::prime234(const LayerWeights& L,id<MTLBuffer> tok234,unsigned count,
                                id<MTLBuffer> fixed234,id<MTLBuffer> more234) {
    constexpr unsigned B=5u;
    if(!count || count%5u || !tok234 || !fixed234 || !more234 ||
       !L.wq_b.data78 || !L.wq_b.meta78 || L.wq_b.K!=1280 || L.wq_b.N!=32768)return false;
    id<MTLBuffer> cur_h=b_h,cur_pre=b_pre;
    for(unsigned base=0;base<count;base+=B*48)@autoreleasepool{
        auto cb=[mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        for(unsigned off=base;off<std::min(count,base+B*48);off+=B){
        {
            NormParams P{B, 5120, 1e-20f};
            mtl.set_pso(enc, PSO_embed_lookup_expand_hc);
            mtl.set_buf(enc, tok234, 4u*off, 0); mtl.set_buf(enc, embed_w, 0, 1);
            mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, cur_pre, 0, 3);
            mtl.set_bytes(enc, &P, sizeof(P), 4);
            mtl.disp_th(enc, MTLSizeMake(5120, B, 1), MTLSizeMake(256, 1, 1));
        }
        membar(mtl, enc);

        encode_hc_rms(mtl, enc, cur_h, b_inv_rms, B);
        {
            NormParams NP{B, 5120, 1e-20f};
            mtl.set_pso(enc, PSO_hc_pre_rmsnorm);
            mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
            [enc setBuffer:L.attn_norm offset:0 atIndex:2]; mtl.set_buf(enc, b_x, 0, 3);
            mtl.set_bytes(enc, &NP, sizeof(NP), 4);
            mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
        }
        membar(mtl, enc);

            encode_hc_dots(mtl,enc,cur_h,L.hc_attn_fn,b_inv_rms,b_hc_mixes,B);
            encode_qkv(mtl,enc,b_x,L,b_qr,b_kv,B);
            membar(mtl,enc);
            encode_hc_sinkhorn(mtl,enc,b_hc_mixes,L.hc_attn_scale,L.hc_attn_base,b_pre_next,b_post,b_comb,B);
            {
                NormParams NP{B, 1280, 1e-20f};
                mtl.set_pso(enc, PSO_q163_3);
                mtl.set_buf(enc, b_qr, 0, 0); mtl.set_buf(enc, L.q_norm, 0, 1);
                mtl.set_buf(enc, b_qr_norm, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
            }
            membar(mtl,enc);

            mtl.set_pso(enc,PSO_save234);
            mtl.set_buf(enc,more234,size_t(off)*1120u,0);
            mtl.set_buf(enc,b_kv,0,1);
            mtl.set_buf(enc,b_pre_next,0,2);mtl.set_buf(enc,b_post,0,3);mtl.set_buf(enc,b_comb,0,4);

            mtl.disp_tg(enc,MTLSizeMake(1,B,1),MTLSizeMake(64,1,1));
            WqbRopeParams p{B,32768,1280,0u,0u,1u};
            mtl.set_pso(enc,PSO_prime234);
            mtl.set_buf(enc,b_qr_norm,0,0);
            mtl.set_buf(enc,L.wq_b.data78,0,1);
            mtl.set_buf(enc,L.wq_b.meta78,0,6);
            mtl.set_buf(enc,L.wq_b.s,0,2);
            mtl.set_buf(enc,freqs_swa,0,3);
            mtl.set_buf(enc,fixed234,size_t(off)*32768u*4u,4);
            mtl.set_bytes(enc,&p,sizeof(p),5);
            mtl.disp_tg(enc,MTLSizeMake(4096,1,1),MTLSizeMake(64,1,1));
            membar(mtl,enc);
        }
        [enc endEncoding];[cb commit];[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted)return false;
    }
    return true;
}

int32_t DS41Engine::forward(const int32_t* token_ids, uint32_t M, uint32_t start_pos,
                            bool return_all_logits, bool seed_mtp_kv, double* gpu_ms_out, bool greedy_only, int ced_mode,
                            const std::vector<EncodedImageSpan>* image_spans,
                            uint32_t prefetch_start, uint32_t prefetch_M,
                            uint32_t trunk_len, uint32_t leaf_depth,
                            const std::function<bool()>& encoder_checkpoint,
                            const PrefillPairRun* pair) {
    @autoreleasepool {
        const bool pair_active = pair && pair->active;
        GpuLaneBusy lane_busy(gpu_inflight_lanes, pair_active ? 3u : (1u << (current_lane_id & 1u)));
        auto t0 = std::chrono::steady_clock::now();
        // All target verification and one-token decode passes must use
        // these reductions. Prefill and DSpark retain their own paths.
        if (gpu_context_failed) {
            failed113 = true;
            mtl.ordered = false;
            return -1;
        }
        mtl.ordered=(return_all_logits || gpu_ms_out!=nullptr) && M<=12;
        const bool is_tree = (trunk_len >= 2u && trunk_len < M && (M - trunk_len) <= 2u && M <= 12u && leaf_depth>0 && leaf_depth<trunk_len);
        const uint32_t eff_trunk = is_tree ? trunk_len : M;
        const uint32_t n_alt = is_tree ? (M - trunk_len) : 0u;
        const uint32_t tree_trunk = is_tree ? trunk_len : 0u;

        if (!pair_active) {
            if (live_tokens.size() < start_pos + eff_trunk) live_tokens.resize(start_pos + eff_trunk, 0);
            std::memcpy(live_tokens.data() + start_pos, token_ids, eff_trunk * sizeof(int32_t));
            if (live_tokens.size() > start_pos + eff_trunk) live_tokens.resize(start_pos + eff_trunk);
        }

        // V13: Staggered L1-first + Double-Buffered Next-Chunk Async Engram Pipeline!
        bool overlap_l1  = (cfg.num_layers > 1);
        bool overlap_l14 = (cfg.num_layers > 14);
        dispatch_group_t eng_grp = nullptr;
        uint64_t l1_ev = 0, l14_ev = 0;
        dispatch_queue_t eng_q = engram.feeder_queue();

        if (pair_active) {
            wait_engram_prefetch();
            l1_ev  = overlap_l1  ? ++eng_event_val[0] : 0;
            l14_ev = overlap_l14 ? ++eng_event_val[1] : 0;
            if (overlap_l1 || overlap_l14) {
                eng_grp = dispatch_group_create();
                uint16_t* dst0 = (uint16_t*)[b_eng_in[0] contents];
                uint16_t* dst1 = (uint16_t*)[b_eng_in[1] contents];
                id<MTLSharedEvent> ev0 = eng_event[0], ev1 = eng_event[1];
                const auto dispatched = std::chrono::steady_clock::now();
                DS41Engine* self = this;
                const PrefillPairRun run = *pair;
                dispatch_group_async(eng_grp, eng_q, ^{
                    if (overlap_l1)  self->engram_fetch_pair_signal(0, run, dst0, ev0, l1_ev, dispatched);
                    if (overlap_l14) self->engram_fetch_pair_signal(1, run, dst1, ev1, l14_ev, dispatched);
                });
            }
        } else if (M >= 16u && (overlap_l1 || overlap_l14)) {
            bool prefetch_hit = (eng_prefetch_M == M && eng_prefetch_start == start_pos);
            if (prefetch_hit) {
                std::swap(b_eng_in[0], b_eng_next[0]);
                std::swap(b_eng_in[1], b_eng_next[1]);
                std::swap(eng_event[0], eng_next_ev[0]);
                std::swap(eng_event[1], eng_next_ev[1]);
                std::swap(eng_event_val[0], eng_next_val[0]);
                std::swap(eng_event_val[1], eng_next_val[1]);
                l1_ev  = eng_event_val[0];
                l14_ev = eng_event_val[1];
                eng_grp = eng_prefetch_grp; // waited at end of forward() (already signaled!)
                eng_prefetch_grp = nullptr;
                eng_prefetch_M = 0;
                eng_prefetch_start = UINT32_MAX;

                if (prefetch_M > 0u) {
                    eng_prefetch_grp = dispatch_group_create();
                    eng_prefetch_start = prefetch_start;
                    eng_prefetch_M = prefetch_M;
                    uint64_t nl1  = overlap_l1  ? ++eng_next_val[0] : 0;
                    uint64_t nl14 = overlap_l14 ? ++eng_next_val[1] : 0;
                    uint16_t* nd0 = (uint16_t*)[b_eng_next[0] contents];
                    uint16_t* nd1 = (uint16_t*)[b_eng_next[1] contents];
                    id<MTLSharedEvent> nev0 = eng_next_ev[0], nev1 = eng_next_ev[1];
                    const auto dispatched = std::chrono::steady_clock::now();
                    DS41Engine* self = this;
                    dispatch_group_t prev_grp = eng_grp;
                    dispatch_group_async(eng_prefetch_grp, eng_q, ^{
                        if (prev_grp) dispatch_group_wait(prev_grp, DISPATCH_TIME_FOREVER);
                        if (overlap_l1)  self->engram_fetch_signal(0, prefetch_start, prefetch_M, nd0, nev0, nl1, false, 0, 0, 0, 0, 1, dispatched);
                        if (overlap_l14) self->engram_fetch_signal(1, prefetch_start, prefetch_M, nd1, nev1, nl14, false, 0, 0, 0, 0, 1, dispatched);
                    });
                }
            } else {
                wait_engram_prefetch();
                if (engram.seq_cache.size() < start_pos + M) engram.update_tokens(token_ids, M, start_pos);
                else if (prefetch_M == 0u) engram.update_tokens(token_ids, M, start_pos);
                l1_ev  = overlap_l1  ? ++eng_event_val[0] : 0;
                l14_ev = overlap_l14 ? ++eng_event_val[1] : 0;
                uint16_t* dst0 = (uint16_t*)[b_eng_in[0] contents];
                uint16_t* dst1 = (uint16_t*)[b_eng_in[1] contents];
                id<MTLSharedEvent> ev0 = eng_event[0], ev1 = eng_event[1];

                if (prefetch_M > 0u) {
                    eng_prefetch_grp = dispatch_group_create();
                    eng_prefetch_start = prefetch_start;
                    eng_prefetch_M = prefetch_M;
                    uint64_t nl1  = overlap_l1  ? ++eng_next_val[0] : 0;
                    uint64_t nl14 = overlap_l14 ? ++eng_next_val[1] : 0;
                    uint16_t* nd0 = (uint16_t*)[b_eng_next[0] contents];
                    uint16_t* nd1 = (uint16_t*)[b_eng_next[1] contents];
                    id<MTLSharedEvent> nev0 = eng_next_ev[0], nev1 = eng_next_ev[1];
                    const auto dispatched = std::chrono::steady_clock::now();
                    DS41Engine* self = this;
                    dispatch_group_async(eng_prefetch_grp, eng_q, ^{
                        if (overlap_l1)  self->engram_fetch_signal(0, start_pos, M, dst0, ev0, l1_ev, false, 0, 0, 0, 0, 1, dispatched);
                        if (overlap_l14) self->engram_fetch_signal(1, start_pos, M, dst1, ev1, l14_ev, false, 0, 0, 0, 0, 1, dispatched);
                        if (overlap_l1)  self->engram_fetch_signal(0, prefetch_start, prefetch_M, nd0, nev0, nl1, false, 0, 0, 0, 0, 1, dispatched);
                        if (overlap_l14) self->engram_fetch_signal(1, prefetch_start, prefetch_M, nd1, nev1, nl14, false, 0, 0, 0, 0, 1, dispatched);
                    });
                } else {
                    eng_grp = dispatch_group_create();
                    const auto dispatched = std::chrono::steady_clock::now();
                    DS41Engine* self = this;
                    dispatch_group_async(eng_grp, eng_q, ^{
                        if (overlap_l1)  self->engram_fetch_signal(0, start_pos, M, dst0, ev0, l1_ev, false, 0, 0, 0, 0, 1, dispatched);
                        if (overlap_l14) self->engram_fetch_signal(1, start_pos, M, dst1, ev1, l14_ev, false, 0, 0, 0, 0, 1, dispatched);
                    });
                }
            }
        } else {
            wait_engram_prefetch();
            engram.update_tokens(token_ids, eff_trunk, start_pos);
            int32_t lt0 = (n_alt >= 1u) ? token_ids[trunk_len] : 0;
            int32_t lt1 = (n_alt >= 2u) ? token_ids[trunk_len + 1u] : 0;
            if (overlap_l1 || overlap_l14) eng_grp = dispatch_group_create();
            if (overlap_l1) {
                l1_ev = ++eng_event_val[0];
                uint16_t* dst0 = (uint16_t*)[b_eng_in[0] contents];
                id<MTLSharedEvent> ev0 = eng_event[0];
                const auto dispatched = std::chrono::steady_clock::now();
                DS41Engine* self = this;
                dispatch_group_async(eng_grp, eng_q, ^{
                    self->engram_fetch_signal(0, start_pos, M, dst0, ev0, l1_ev, is_tree, trunk_len, lt0, lt1, n_alt, leaf_depth, dispatched);
                });
            }
            if (overlap_l14) {
                l14_ev = ++eng_event_val[1];
                uint16_t* dst1 = (uint16_t*)[b_eng_in[1] contents];
                id<MTLSharedEvent> ev1 = eng_event[1];
                const auto dispatched = std::chrono::steady_clock::now();
                DS41Engine* self = this;
                dispatch_group_async(eng_grp, eng_q, ^{
                    self->engram_fetch_signal(1, start_pos, M, dst1, ev1, l14_ev, is_tree, trunk_len, lt0, lt1, n_alt, leaf_depth, dispatched);
                });
            }
        }

        std::memcpy([b_tok_ids contents], token_ids, M * sizeof(int32_t));
        bool is_prefill = (M > 8);
        int eff_ced = 0;
        if (cfg.ced_prefill && cfg.num_layers > 20) {
            if (ced_mode < 0) eff_ced = (is_prefill && start_pos == 0 && M > 128) ? 2 : 0;
            else eff_ced = ced_mode; // 0=none, 1=skip L20..39, 2=tail128
        }
        bool do_ced_skip = (eff_ced > 0);
        uint32_t cur_M = M;
        uint32_t cur_start_pos = start_pos;

        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        id<MTLBuffer> cur_h = b_h, nxt_h = b_h_tmp;
        id<MTLBuffer> cur_pre = b_pre, nxt_pre = b_pre_next;

        {
            NormParams NP{cur_M, 5120, 0.0f};
            mtl.set_pso(enc, PSO_embed_lookup_expand_hc);
            mtl.set_buf(enc, b_tok_ids, 0, 0); mtl.set_buf(enc, embed_w, 0, 1);
            mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, cur_pre, 0, 3);
            mtl.set_bytes(enc, &NP, sizeof(NP), 4);
            mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
            membar(mtl, enc);
        }
        bool has_img_in_chunk = false;
        if (image_spans && !image_spans->empty()) {
            uint8_t* msk = (uint8_t*)[b_img_mask contents];
            std::memset(msk, 0, cur_M);
            struct ImgMergeP { uint32_t start_m, n_tok, D; };
            for (const auto& sp : *image_spans) {
                uint32_t sp_end = sp.start_pos + sp.n_tokens;
                uint32_t ch_end = cur_start_pos + cur_M;
                uint32_t ov_s = std::max(sp.start_pos, cur_start_pos);
                uint32_t ov_e = std::min(sp_end, ch_end);
                if (ov_s < ov_e) {
                    has_img_in_chunk = true;
                    uint32_t loc_s = ov_s - cur_start_pos;
                    uint32_t cnt = ov_e - ov_s;
                    uint32_t sp_off = ov_s - sp.start_pos;
                    std::memset(msk + loc_s, 1, cnt);
                    ImgMergeP IMP{loc_s, cnt, 5120u};
                    mtl.set_pso(enc, PSO_overwrite_hc_embed_span);
                    mtl.set_buf(enc, cur_h, 0, 0);
                    mtl.set_buf(enc, sp.embeds, size_t(sp_off) * 5120u * 2u, 1);
                    mtl.set_bytes(enc, &IMP, sizeof(IMP), 2);
                    mtl.disp_th(enc, MTLSizeMake(5120, cnt, 1), MTLSizeMake(256, 1, 1));
                }
            }
            if (has_img_in_chunk) membar(mtl, enc);
        }

        id<MTLBuffer> shared_comp_kv = b_dummy;
        id<MTLBuffer> shared_idx_k   = b_dummy;
        id<MTLBuffer> shared_comp_kv0 = b_dummy, shared_comp_kv1 = b_dummy;
        id<MTLBuffer> shared_idx_k0 = b_dummy, shared_idx_k1 = b_dummy;
        size_t shared_alt_comp_off = 0, shared_alt_idx_off = 0;
        uint32_t shared_alt_comp_pos = 0xFFFFFFFFu;
        uint32_t shared_topk_len = 0;
        bool pre_already_ready = false;
        // Row-packed pair state. Primary lane rows are [0, lane_rows[0]),
        // spare lane rows follow. Tail phase starts at layer 20 for CED mode 2.
        bool pair_tail_phase = false;
        const uint32_t p_rows[2] = {pair_active ? pair->lane_rows[0] : 0u, pair_active ? pair->lane_rows[1] : 0u};
        const uint32_t p_start[2] = {pair_active ? pair->lane_start[0] : 0u, pair_active ? pair->lane_start[1] : 0u};
        const uint32_t p_trows[2] = {pair_active ? pair->rows_tail[0] : 0u, pair_active ? pair->rows_tail[1] : 0u};
        const uint32_t p_tstart[2] = {pair_active ? pair->start_tail[0] : 0u, pair_active ? pair->start_tail[1] : 0u};
        uint32_t lane_arows[2] = {0u, 0u}, lane_astart[2] = {0u, 0u}, lane_abase[2] = {0u, 0u};
        id<MTLBuffer> pair_rows = (pair_active && pair->desc_full) ? pair->desc_full : b_dummy;
        auto pair_bind_active = [&]() {
            for (uint32_t l = 0; l < 2u; ++l) {
                lane_arows[l] = pair_tail_phase ? p_trows[l] : p_rows[l];
                lane_astart[l] = pair_tail_phase ? p_tstart[l] : p_start[l];
            }
            lane_abase[0] = 0u;
            lane_abase[1] = lane_arows[0];
            pair_rows = pair_tail_phase ? pair->desc_tail : pair->desc_full;
        };
        if (pair_active) pair_bind_active();

        bool ready318=false;
        bool ced_encoder_only = false;
        // A guest may rotate the double-buffered Engram events. Keep the
        // original event for this chunk, even across a scheduler handoff.
        id<MTLSharedEvent> chunk_event14 = eng_event[1];
        for (int i = 0; i < cfg.num_layers; ++i) {
            if (i == 8 && M >= 4096u && encoder_checkpoint && !is_tree &&
                !has_img_in_chunk && !return_all_logits && !mtl.ordered &&
                layers[i].is_kv_source && layers[i].is_index_source &&
                cur_h==b_h && cur_pre==b_pre && cur_M==M && cur_start_pos==start_pos) {
                // End at the original reduction boundary. The next layer
                // rebuilds both shared key sources. Only the residual, mix,
                // normalization and layer-14 Engram input must survive here.
                [enc endEncoding];
                [cb commit]; [cb waitUntilCompleted];
                if (eng_grp) dispatch_group_wait(eng_grp, DISPATCH_TIME_FOREVER);
                if (!check_cb_done(cb, "encoder checkpoint")) {
                    wait_engram_prefetch();
                    return -1;
                }
                const bool yielded = encoder_checkpoint();
                if (gpu_context_failed) {
                    failed113 = true;
                    mtl.ordered = false;
                    wait_engram_prefetch();
                    return -1;
                }
                if (yielded && (cur_h!=b_h || cur_pre!=b_pre || mtl.ordered))
                    std::abort();
                cb = [mtl.queue commandBuffer];
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            }
            // Split CB before Layer 1 (wait L1 Engram) and Layer 14 (wait L14 Engram)!
            if (i == 1 && overlap_l1) {
                [enc endEncoding];
                [cb commit];
                cb = [mtl.queue commandBuffer];
                [cb encodeWaitForEvent:eng_event[0] value:l1_ev];
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            } else if (i == 14 && overlap_l14) {
                [enc endEncoding];
                [cb commit];
                cb = [mtl.queue commandBuffer];
                [cb encodeWaitForEvent:chunk_event14 value:l14_ev];
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            }
            const auto& L = layers[i];
            auto& C = kv_caches[i];
            id<MTLBuffer> freqs = (L.compress_ratio > 0) ? freqs_comp : freqs_swa;

            bool layer20_ced_precomputed = false;
            auto prep_pair_ced = [&]() {
                // CED at layer 20 (ratio 1): precompute compressed KV for each
                // lane's FULL chunk rows, then compact each lane's tail-128 for
                // layers 20..39. Row descriptors keep both lanes separate.
                auto set_lane_bufs = [&](uint32_t l, __strong id<MTLBuffer>& ckv, __strong id<MTLBuffer>& ik) {
                    ckv = (l == 0u) ? C.comp_kv : spare.kv[i].comp_kv;
                    ik  = (l == 0u) ? C.idx_k  : spare.kv[i].idx_k;
                };
                NormParams NP{cur_M, 5120, 1e-20f};
                mtl.set_pso(enc, PSO_hc_pre_rmsnorm);
                mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
                mtl.set_buf(enc, L.attn_norm, 0, 2); mtl.set_buf(enc, b_x, 0, 3);
                mtl.set_bytes(enc, &NP, sizeof(NP), 4);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                membar(mtl, enc);
                encode_bf16_linear(mtl, enc, b_x, L.comp_wkv, b_comp_kv_raw, cur_M, 512, 5120, false);
                membar(mtl, enc);
                NormParams NP512{cur_M, 512, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, L.comp_norm, 0, 1);
                mtl.set_buf(enc, b_latent, 0, 2); mtl.set_bytes(enc, &NP512, sizeof(NP512), 3);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                membar(mtl, enc);
                encode_bf16_linear(mtl, enc, b_latent, L.idx_wk, b_comp_gate_raw, cur_M, 128, 512, false);
                membar(mtl, enc);
                for (uint32_t l = 0; l < 2u; ++l) {
                    id<MTLBuffer> ckv, ik;
                    set_lane_bufs(l, ckv, ik);
                    const uint32_t ml = p_rows[l], bl = lane_abase[l], sl = p_start[l];
                    NormParams NP128{ml, 128, 1e-20f};
                    mtl.set_pso(enc, PSO_rmsnorm_bf16);
                    mtl.set_buf(enc, b_comp_gate_raw, size_t(bl) * 128u * 2u, 0);
                    mtl.set_buf(enc, L.idx_k_norm, 0, 1);
                    mtl.set_buf(enc, ik, size_t(sl) * 128u * 2u, 2);
                    mtl.set_bytes(enc, &NP128, sizeof(NP128), 3);
                    mtl.disp_tg(enc, MTLSizeMake(ml, 1, 1), MTLSizeMake(128, 1, 1));
                    membar(mtl, enc);
                    RopeParams RPk{ml, 1, 128, 64, sl, 0, 1};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, ik, size_t(sl) * 128u * 2u, 0);
                    mtl.set_buf(enc, freqs_comp, 0, 1);
                    mtl.set_bytes(enc, &RPk, sizeof(RPk), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 1, ml), MTLSizeMake(32, 1, 1));
                    RopeParams RPl{ml, 1, 512, 64, sl, 0, 1};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, b_latent, size_t(bl) * 512u * 2u, 0);
                    mtl.set_buf(enc, freqs_comp, 0, 1);
                    mtl.set_bytes(enc, &RPl, sizeof(RPl), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 1, ml), MTLSizeMake(32, 1, 1));
                    membar(mtl, enc);
                    AttnParams CP_W{ml, 1, 512, cfg.max_seq_len, 0, 0, sl, 0, 0, 0.0f};
                    mtl.set_pso(enc, PSO_window_kv_write);
                    mtl.set_buf(enc, b_latent, size_t(bl) * 512u * 2u, 0);
                    mtl.set_buf(enc, ckv, 0, 1);
                    mtl.set_bytes(enc, &CP_W, sizeof(CP_W), 2);
                    mtl.disp_th(enc, MTLSizeMake(512, ml, 1), MTLSizeMake(128, 1, 1));
                }
                if (eff_ced == 2) {
                    uint32_t tbase = 0u;
                    for (uint32_t l = 0; l < 2u; ++l) {
                        const uint32_t ml = p_rows[l], tl = std::min(128u, ml), sk = ml - tl;
                        const uint32_t src_row = lane_abase[l] + sk;
                        if (tl > 0u) {
                            uint32_t h_elems = tl * 4u * 5120u, p_elems = tl * 4u;
                            mtl.set_pso(enc, PSO_copy_bf16_slice);
                            mtl.set_buf(enc, cur_h, size_t(src_row) * 4u * 5120u * 2u, 0);
                            mtl.set_buf(enc, nxt_h, size_t(tbase) * 4u * 5120u * 2u, 1);
                            mtl.set_bytes(enc, &h_elems, 4, 2);
                            mtl.disp_th(enc, MTLSizeMake(h_elems, 1, 1), MTLSizeMake(256, 1, 1));
                            mtl.set_pso(enc, PSO_copy_f32_slice);
                            mtl.set_buf(enc, cur_pre, size_t(src_row) * 4u * 4u, 0);
                            mtl.set_buf(enc, nxt_pre, size_t(tbase) * 4u * 4u, 1);
                            mtl.set_bytes(enc, &p_elems, 4, 2);
                            mtl.disp_th(enc, MTLSizeMake(p_elems, 1, 1), MTLSizeMake(64, 1, 1));
                        }
                        tbase += tl;
                    }
                }
                membar(mtl, enc);
                if (eff_ced == 1) {
                    ced_encoder_only = true;
                    return;
                }
                if (eff_ced == 2) {
                    std::swap(cur_h, nxt_h);
                    std::swap(cur_pre, nxt_pre);
                    pair_tail_phase = true;
                    pair_bind_active();
                    cur_M = lane_arows[0] + lane_arows[1];
                    cur_start_pos = lane_astart[0];
                }
                shared_comp_kv0 = C.comp_kv; shared_comp_kv1 = spare.kv[i].comp_kv;
                shared_idx_k0 = C.idx_k; shared_idx_k1 = spare.kv[i].idx_k;
                layer20_ced_precomputed = true;
                pre_already_ready = false;
            };
            if (i == 20 && do_ced_skip) {
                if (pair_active) {
                    prep_pair_ced();
                    if (ced_encoder_only) break;
                } else {
                NormParams NP{cur_M, 5120, 1e-20f};
                mtl.set_pso(enc, PSO_hc_pre_rmsnorm);
                mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
                mtl.set_buf(enc, L.attn_norm, 0, 2); mtl.set_buf(enc, b_x, 0, 3);
                mtl.set_bytes(enc, &NP, sizeof(NP), 4);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                membar(mtl, enc);

                encode_bf16_linear(mtl, enc, b_x, L.comp_wkv, b_comp_kv_raw, cur_M, 512, 5120, false);
                membar(mtl, enc);
                NormParams NP512{cur_M, 512, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, L.comp_norm, 0, 1);
                mtl.set_buf(enc, b_latent, 0, 2); mtl.set_bytes(enc, &NP512, sizeof(NP512), 3);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                membar(mtl, enc);

                encode_bf16_linear(mtl, enc, b_latent, L.idx_wk, b_comp_gate_raw, cur_M, 128, 512, false);
                membar(mtl, enc);
                NormParams NP128{cur_M, 128, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_comp_gate_raw, 0, 0); mtl.set_buf(enc, L.idx_k_norm, 0, 1);
                mtl.set_buf(enc, C.idx_k, size_t(cur_start_pos) * 128 * 2, 2); mtl.set_bytes(enc, &NP128, sizeof(NP128), 3);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(128, 1, 1));
                membar(mtl, enc);

                RopeParams RPk{cur_M, 1, 128, 64, cur_start_pos, 0, 1};
                mtl.set_pso(enc, PSO_rope_apply);
                mtl.set_buf(enc, C.idx_k, size_t(cur_start_pos) * 128 * 2, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                mtl.set_bytes(enc, &RPk, sizeof(RPk), 2);
                mtl.disp_th(enc, MTLSizeMake(32, 1, cur_M), MTLSizeMake(32, 1, 1));

                RopeParams RPl{cur_M, 1, 512, 64, cur_start_pos, 0, 1};
                mtl.set_pso(enc, PSO_rope_apply);
                mtl.set_buf(enc, b_latent, 0, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                mtl.set_bytes(enc, &RPl, sizeof(RPl), 2);
                mtl.disp_th(enc, MTLSizeMake(32, 1, cur_M), MTLSizeMake(32, 1, 1));

                uint32_t tail = std::min(128u, cur_M), skip = cur_M - tail;
                if (eff_ced == 2 && skip > 0u) {
                    uint32_t h_elems = tail * 4u * 5120u, p_elems = tail * 4u;
                    mtl.set_pso(enc, PSO_copy_bf16_slice);
                    mtl.set_buf(enc, cur_h, size_t(skip) * 4 * 5120 * 2, 0); mtl.set_buf(enc, nxt_h, 0, 1);
                    mtl.set_bytes(enc, &h_elems, 4, 2);
                    mtl.disp_th(enc, MTLSizeMake(h_elems, 1, 1), MTLSizeMake(256, 1, 1));

                    mtl.set_pso(enc, PSO_copy_f32_slice);
                    mtl.set_buf(enc, cur_pre, size_t(skip) * 4 * 4, 0); mtl.set_buf(enc, nxt_pre, 0, 1);
                    mtl.set_bytes(enc, &p_elems, 4, 2);
                    mtl.disp_th(enc, MTLSizeMake(p_elems, 1, 1), MTLSizeMake(64, 1, 1));
                }
                membar(mtl, enc);

                AttnParams CP_W{cur_M, 1, 512, cfg.max_seq_len, 0, 0, cur_start_pos, 0, 0, 0.0f};
                mtl.set_pso(enc, PSO_window_kv_write);
                mtl.set_buf(enc, b_latent, 0, 0); mtl.set_buf(enc, C.comp_kv, 0, 1);
                mtl.set_bytes(enc, &CP_W, sizeof(CP_W), 2);
                mtl.disp_th(enc, MTLSizeMake(512, cur_M, 1), MTLSizeMake(128, 1, 1));
                membar(mtl, enc);

                if (eff_ced == 1) {
                    ced_encoder_only = true;
                    break;
                }
                if (skip > 0u) {
                    std::swap(cur_h, nxt_h);
                    std::swap(cur_pre, nxt_pre);
                    cur_start_pos += skip;
                    cur_M = tail;
                }
                shared_comp_kv = C.comp_kv;
                shared_idx_k = C.idx_k;
                layer20_ced_precomputed = true;
                pre_already_ready = false;
                }
            }

            if (L.engram_slot >= 0) {
                encode_fp8_linear(mtl, enc, b_eng_in[L.engram_slot], L.eng_wkv, b_eng_kv, cur_M);
                membar(mtl, enc);
                EngramParams EP{cur_M, 5120, 4, 1e-20f, 1e-6f};
                if (has_img_in_chunk) {
                    mtl.set_pso(enc, PSO_engram_gate_add_masked);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, b_eng_kv, 0, 1);
                    mtl.set_buf(enc, L.eng_q_weight, 0, 2); mtl.set_buf(enc, L.eng_k_weight, 0, 3);
                    mtl.set_buf(enc, b_img_mask, 0, 4); mtl.set_bytes(enc, &EP, sizeof(EP), 5);
                } else {
                    mtl.set_pso(enc, PSO_engram_gate_add);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, b_eng_kv, 0, 1);
                    mtl.set_buf(enc, L.eng_q_weight, 0, 2); mtl.set_buf(enc, L.eng_k_weight, 0, 3);
                    mtl.set_bytes(enc, &EP, sizeof(EP), 4);
                }
                mtl.disp_tg(enc, MTLSizeMake(4, cur_M, 1), MTLSizeMake(256, 1, 1));
                membar(mtl, enc);
                pre_already_ready = false;
            }

            if (has_mtp && (i == 37 || i == 38 || i == 39)) {
                uint32_t slot = uint32_t(i - 37);
                if (pair_active) {
                    for (uint32_t l = 0; l < 2u; ++l) {
                        id<MTLBuffer> dst = (l == 0u) ? b_main_hidden : spare.hidden;
                        if (!dst || lane_arows[l] == 0u) continue;
                        NormParams NP{lane_arows[l], 5120, 0.0f};
                        mtl.set_pso(enc, PSO_collect_hc_mean);
                        mtl.set_buf(enc, cur_h, size_t(lane_abase[l]) * 4u * 5120u * 2u, 0);
                        mtl.set_buf(enc, dst, 0, 1);
                        mtl.set_bytes(enc, &NP, sizeof(NP), 2); mtl.set_bytes(enc, &slot, 4, 3);
                        mtl.disp_th(enc, MTLSizeMake(5120, lane_arows[l], 1), MTLSizeMake(256, 1, 1));
                    }
                } else {
                    NormParams NP{cur_M, 5120, 0.0f};
                    mtl.set_pso(enc, PSO_collect_hc_mean);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, b_main_hidden, 0, 1);
                    mtl.set_bytes(enc, &NP, sizeof(NP), 2); mtl.set_bytes(enc, &slot, 4, 3);
                    mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
                }
            }
            // WAVE 1: skipped completely on 34/40 layers because previous layer's hc_post_rms_pre_norm already computed b_inv_rms & b_x!
            uint32_t rows234[12]={};
            bool hit234=i==0 && cur_M==M && cur_M>0 && cur_M<=12 && mtl.ordered && q234 &&
                !has_img_in_chunk && L.engram_slot<0 && L.compress_ratio==0;
            if(hit234){
                for(unsigned j=0;j<cur_M;j++){
                    const unsigned id=unsigned(token_ids[j]);
                    if(id>=129280u || slots234[id]<0){hit234=false;break;}
                    rows234[j]=unsigned(slots234[id]);
                }
            }
            if(hit234){

            mtl.set_pso(enc,PSO_get234);
            mtl.set_buf(enc,mix234,0,0);
            mtl.set_buf(enc,b_kv,0,1);
            mtl.set_buf(enc,nxt_pre,0,2);mtl.set_buf(enc,b_post,0,3);mtl.set_buf(enc,b_comb,0,4);
            mtl.set_bytes(enc,rows234,sizeof(rows234),5);
            mtl.disp_tg(enc,MTLSizeMake(1,cur_M,1),MTLSizeMake(64,1,1));

            WqbRopeParams WP{cur_M,32768,1280,cur_start_pos,tree_trunk,leaf_depth};
            mtl.set_pso(enc,PSO_apply234);
            mtl.set_buf(enc,q234,0,0);mtl.set_buf(enc,freqs,0,1);mtl.set_buf(enc,b_q,0,2);
            mtl.set_bytes(enc,rows234,sizeof(rows234),3);mtl.set_bytes(enc,&WP,sizeof(WP),4);
            mtl.disp_th(enc,MTLSizeMake(16384,cur_M,1),MTLSizeMake(128,1,1));
            }else if (!pre_already_ready) {
                encode_hc_rms(mtl, enc, cur_h, b_inv_rms, cur_M);
                {
                    NormParams NP{cur_M, 5120, 1e-20f};
                    mtl.set_pso(enc, PSO_hc_pre_rmsnorm);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
                    mtl.set_buf(enc, L.attn_norm, 0, 2); mtl.set_buf(enc, b_x, 0, 3);
                    mtl.set_bytes(enc, &NP, sizeof(NP), 4);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                }
                membar(mtl, enc);
            }

            uint32_t comp_len = 0, topk_comp = 0, comp_start = 0, n_new_comp = 0, ratio = 0, end_pos = 0;
            uint32_t cur_eff_trunk = is_tree ? eff_trunk : cur_M;
            bool do_kv_src = false, do_idx_src = false, do_tree_alt_comp = false;
            uint32_t kv_src_slot = (i == 2) ? 0u : ((i == 8) ? 1u : ((i == 14) ? 2u : 3u));
            uint32_t p_clen[2] = {0u, 0u}, p_cstart[2] = {0u, 0u}, p_nnew[2] = {0u, 0u}, p_cbase[2] = {0u, 0u};
            uint32_t p_cmax = 0u, p_nnew_tot = 0u;
            if (L.compress_ratio > 0) {
                ratio = (uint32_t)L.compress_ratio;
                if (pair_active) {
                    for (uint32_t l = 0; l < 2u; ++l) {
                        p_clen[l] = (lane_astart[l] + lane_arows[l]) / ratio;
                        p_cstart[l] = lane_astart[l] / ratio;
                        p_nnew[l] = layer20_ced_precomputed ? 0u : (p_clen[l] - p_cstart[l]);
                        p_cbase[l] = p_nnew_tot;
                        p_nnew_tot += p_nnew[l];
                        p_cmax = std::max(p_cmax, p_clen[l]);
                    }
                    comp_len = p_cmax;
                    comp_start = p_cstart[0];
                    n_new_comp = p_nnew_tot;
                    end_pos = lane_astart[0] + lane_arows[0];
                    do_kv_src = (L.is_kv_source && !layer20_ced_precomputed);
                    shared_alt_comp_pos = 0xFFFFFFFFu;
                    if (do_kv_src) {
                        shared_comp_kv = C.comp_kv; shared_idx_k = C.idx_k;
                        shared_comp_kv0 = C.comp_kv; shared_comp_kv1 = spare.kv[i].comp_kv;
                        shared_idx_k0 = C.idx_k; shared_idx_k1 = spare.kv[i].idx_k;
                    }
                    if (L.is_index_source) {
                        if (p_cmax == 0u) shared_topk_len = 0u;
                        else { shared_topk_len = std::min(512u, p_cmax); do_idx_src = true; }
                    }
                    topk_comp = shared_topk_len;
                } else {
                end_pos = cur_start_pos + cur_eff_trunk;
                comp_len = end_pos / ratio;
                comp_start = cur_start_pos / ratio;
                n_new_comp = comp_len - comp_start;
                do_kv_src = (L.is_kv_source && !layer20_ced_precomputed);
                if (do_kv_src) {
                    shared_comp_kv = C.comp_kv; shared_idx_k = C.idx_k;
                    shared_alt_comp_off = size_t(kv_src_slot) * 2ULL * 512ULL * 2ULL;
                    shared_alt_idx_off  = size_t(kv_src_slot) * 2ULL * 128ULL * 2ULL;
                    if (is_tree && ratio == 2u && ((cur_start_pos+leaf_depth) & 1u) != 0u) {
                        shared_alt_comp_pos = (cur_start_pos+leaf_depth) / 2u;
                        do_tree_alt_comp = true;
                    } else if (is_tree && ratio == 1u) {
                        shared_alt_comp_pos = cur_start_pos + leaf_depth;
                        do_tree_alt_comp = true;
                    } else {
                        shared_alt_comp_pos = 0xFFFFFFFFu;
                    }
                }
                if (L.is_index_source) {
                    if (comp_len == 0) shared_topk_len = 0;
                    else { shared_topk_len = std::min(512u, comp_len); do_idx_src = true; }
                }
                topk_comp = shared_topk_len;
                }
            }

            // WAVE 2 (CONCURRENT): hc_attn_dots + wq_a + wkv + comp_wkv/wgate + idx_weights_proj (+ ring copy if multi-tok start_pos>0)!
            // Logical lookback is 128. Leave room in a 256-entry ring for
            // speculative writes so rejection never evicts a committed key.
            const bool direct_ring = cur_M <= 12u;
            // Before a selection is needed, the selector returns [0,n)
            // in order and masks the rest. Query the same rows directly.
            // Always update index keys for subsequent, longer requests.
            const bool direct102=mtl.ordered && fast_attention && direct_ring && ratio && ratio<=2u &&
                topk_comp>0u && comp_len==topk_comp && comp_len<512u;
            if(direct102)do_idx_src=false;
            bool need_win_concat = (!direct_ring && cur_M > 1u && cur_start_pos > 0u && !(do_ced_skip && i >= 20));
            uint32_t old_cnt = need_win_concat ? std::min(cur_start_pos, 128u) : 0u;
            uint32_t old_start = need_win_concat ? (cur_start_pos - old_cnt) : 0u;
            uint32_t p_prefix[2] = {0u, 0u}, p_wbase[2] = {0u, 0u};
            if (pair_active) {
                uint32_t wacc = 0u;
                for (uint32_t l = 0; l < 2u; ++l) {
                    p_prefix[l] = (pair_tail_phase || lane_astart[l] == 0u) ? 0u : std::min(lane_astart[l], 128u);
                    p_wbase[l] = wacc;
                    wacc += p_prefix[l] + lane_arows[l];
                    if (p_prefix[l] > 0u) {
                        RingCopyParams RCP{lane_astart[l] - p_prefix[l], p_prefix[l], 256u};
                        mtl.set_pso(enc, PSO_copy_ring_to_linear);
                        mtl.set_buf(enc, (l == 0u) ? C.win_kv : spare.kv[i].win_kv, 0, 0);
                        mtl.set_buf(enc, b_win_concat, size_t(p_wbase[l]) * 512u * 2u, 1);
                        mtl.set_bytes(enc, &RCP, sizeof(RCP), 2);
                        mtl.disp_th(enc, MTLSizeMake(128, p_prefix[l], 1), MTLSizeMake(128, 1, 1));
                    }
                }
            } else if (need_win_concat) {
                RingCopyParams RCP{old_start, old_cnt, 256u};
                mtl.set_pso(enc, PSO_copy_ring_to_linear);
                mtl.set_buf(enc, C.win_kv, 0, 0); mtl.set_buf(enc, b_win_concat, 0, 1);
                mtl.set_bytes(enc, &RCP, sizeof(RCP), 2);
                mtl.disp_th(enc, MTLSizeMake(128, old_cnt, 1), MTLSizeMake(128, 1, 1));
            }
            if(!hit234)encode_hc_dots(mtl, enc, cur_h, L.hc_attn_fn, b_inv_rms, b_hc_mixes, cur_M);
            if(!hit234)encode_qkv(mtl,enc,b_x,L,b_qr,b_kv,cur_M);
            if (do_kv_src) {
                if (ratio == 2) {
                    encode_bf16_linear(mtl, enc, b_x, L.comp_wkv, b_comp_kv_raw, cur_M, 512, 5120, true);
                    encode_bf16_linear(mtl, enc, b_x, L.comp_wgate, b_comp_gate_raw, cur_M, 512, 5120, true);
                } else {
                    encode_bf16_linear(mtl, enc, b_x, L.comp_wkv, b_comp_kv_raw, cur_M, 512, 5120, false);
                }
            }
            if (do_idx_src) {
                encode_bf16_linear(mtl, enc, b_x, L.idx_weights_proj, b_idx_w, cur_M, 32, 5120, false);
            }
            membar(mtl, enc);

            // Only small ordered batches read the window directly.
            // Their register-resident normalization preserves the eight
            // original partial sums. The ring write is independent of Q.
            const bool direct_norm=!pair_active && direct_ring && mtl.ordered && cur_M>0u;
            if(!hit234 && !direct_norm)encode_hc_sinkhorn(mtl, enc, b_hc_mixes, L.hc_attn_scale, L.hc_attn_base, nxt_pre, b_post, b_comb, cur_M);
            if(!hit234){
                NormParams NP{cur_M, 1280, 1e-20f};
                mtl.set_pso(enc,direct_norm?PSO_q163_3:PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_qr, 0, 0); mtl.set_buf(enc, L.q_norm, 0, 1);
                mtl.set_buf(enc, b_qr_norm, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
            }
            auto write_window=[&](){
                if (pair_active) {
                    KvFusedParams KP{cur_M, 0u, 256u, 0u, 1e-20f, 0u, 1u, 1u};
                    mtl.set_pso(enc, PSO_kv_norm_rope_win_write);
                    mtl.set_buf(enc, b_kv, 0, 0); mtl.set_buf(enc, L.kv_norm, 0, 1);
                    mtl.set_buf(enc, freqs, 0, 2);
                    mtl.set_buf(enc, b_win_concat, 0, 3);
                    mtl.set_buf(enc, C.win_kv, 0, 4);
                    mtl.set_bytes(enc, &KP, sizeof(KP), 5);
                    mtl.set_buf(enc, spare.kv[i].win_kv, 0, 6);
                    mtl.set_buf(enc, pair_rows, 0, 7);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(128, 1, 1));
                    return;
                }
                uint32_t w_start = (cur_M > 128) ? (cur_M - 128) : 0;
                KvFusedParams KP{cur_M, cur_start_pos, 256, w_start, 1e-20f, tree_trunk, leaf_depth};
                mtl.set_pso(enc,direct_norm?PSO_kv163_3:PSO_kv_norm_rope_win_write);
                mtl.set_buf(enc, b_kv, 0, 0); mtl.set_buf(enc, L.kv_norm, 0, 1);
                mtl.set_buf(enc, freqs, 0, 2);
                mtl.set_buf(enc, (need_win_concat ? b_win_concat : b_kv_norm), (need_win_concat ? size_t(old_cnt) * 512 * 2 : 0), 3);
                mtl.set_buf(enc, C.win_kv, 0, 4); mtl.set_bytes(enc, &KP, sizeof(KP), 5);
                mtl.set_buf(enc, b_dummy, 0, 6);
                mtl.set_buf(enc, b_dummy, 0, 7);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(128, 1, 1));
            };
            if(!direct_norm)write_window();
            if (do_kv_src) {
                if (ratio == 2) {
                    if (pair_active) {
                        if (n_new_comp > 0 && pair->desc_comp) {
                            CompR2Params CP{cur_M, 512, 0u, 1e-20f, 1u};
                            mtl.set_pso(enc, PSO_compressor_r2_pool);
                            mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, b_comp_gate_raw, 0, 1);
                            mtl.set_buf(enc, C.comp_kv_st, 0, 2); mtl.set_buf(enc, C.comp_sc_st, 0, 3);
                            mtl.set_buf(enc, L.comp_norm, 0, 4); mtl.set_buf(enc, b_latent, 0, 5);
                            mtl.set_bytes(enc, &CP, sizeof(CP), 6);
                            mtl.set_buf(enc, spare.kv[i].comp_kv_st, 0, 7);
                            mtl.set_buf(enc, spare.kv[i].comp_sc_st, 0, 8);
                            mtl.set_buf(enc, pair->desc_comp, 0, 9);
                            mtl.disp_tg(enc, MTLSizeMake(n_new_comp, 1, 1), MTLSizeMake(512, 1, 1));
                        }
                        if (n_new_comp > 0) membar(mtl, enc);
                        for (uint32_t l = 0; l < 2u; ++l) {
                            if (((lane_astart[l] + lane_arows[l]) & 1u) == 0u || lane_arows[l] == 0u) continue;
                            uint32_t last_idx = lane_arows[l] - 1u;
                            mtl.set_pso(enc, PSO_compressor_r2_save_tail);
                            mtl.set_buf(enc, b_comp_kv_raw, size_t(lane_abase[l]) * 512u * 4u, 0);
                            mtl.set_buf(enc, b_comp_gate_raw, size_t(lane_abase[l]) * 512u * 4u, 1);
                            mtl.set_buf(enc, (l == 0u) ? C.comp_kv_st : spare.kv[i].comp_kv_st, 0, 2);
                            mtl.set_buf(enc, (l == 0u) ? C.comp_sc_st : spare.kv[i].comp_sc_st, 0, 3);
                            mtl.set_bytes(enc, &last_idx, 4, 4);
                            mtl.disp_th(enc, MTLSizeMake(512, 1, 1), MTLSizeMake(256, 1, 1));
                        }
                    } else {
                    if (return_all_logits && cur_M <= 12 && (i == 2 || i == 8 || i == 14)) {
                        int rs = (i == 2) ? 0 : ((i == 8) ? 1 : 2);
                        mtl.set_pso(enc, PSO_save_r2_verify_snap);
                        mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, b_comp_gate_raw, 0, 1);
                        [enc setBuffer:b_r2_snap_kv[rs] offset:0 atIndex:2]; [enc setBuffer:b_r2_snap_gt[rs] offset:0 atIndex:3];
                        mtl.set_bytes(enc, &cur_M, 4, 4);
                        mtl.disp_th(enc, MTLSizeMake(512, cur_M, 1), MTLSizeMake(256, 1, 1));
                    }
                    if (n_new_comp > 0) {
                        CompR2Params CP{cur_eff_trunk, 512, cur_start_pos, 1e-20f};
                        mtl.set_pso(enc, PSO_compressor_r2_pool);
                        mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, b_comp_gate_raw, 0, 1);
                        mtl.set_buf(enc, C.comp_kv_st, 0, 2); mtl.set_buf(enc, C.comp_sc_st, 0, 3);
                        mtl.set_buf(enc, L.comp_norm, 0, 4); mtl.set_buf(enc, b_latent, 0, 5);
                        mtl.set_bytes(enc, &CP, sizeof(CP), 6);
                        mtl.set_buf(enc, C.comp_kv_st, 0, 7); mtl.set_buf(enc, C.comp_sc_st, 0, 8);
                        mtl.set_buf(enc, b_dummy, 0, 9);
                        mtl.disp_tg(enc, MTLSizeMake(n_new_comp, 1, 1), MTLSizeMake(512, 1, 1));
                    }
                    if (do_tree_alt_comp) {
                        mtl.set_pso(enc, PSO_compressor_r2_pool_alt_v15);
                        mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, b_comp_gate_raw, 0, 1);
                        mtl.set_buf(enc, L.comp_norm, 0, 2); mtl.set_buf(enc, b_tree_comp_kv, shared_alt_comp_off, 3);
                        uint32_t branch[2]={tree_trunk,leaf_depth};
                        mtl.set_bytes(enc,branch,sizeof(branch),4);
                        mtl.disp_tg(enc, MTLSizeMake(n_alt, 1, 1), MTLSizeMake(512, 1, 1));
                    }
                    if ((end_pos & 1u) != 0u) {
                        if (n_new_comp > 0 || do_tree_alt_comp) membar(mtl, enc);
                        uint32_t last_idx = cur_eff_trunk - 1;
                        mtl.set_pso(enc, PSO_compressor_r2_save_tail);
                        mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, b_comp_gate_raw, 0, 1);
                        mtl.set_buf(enc, C.comp_kv_st, 0, 2); mtl.set_buf(enc, C.comp_sc_st, 0, 3);
                        mtl.set_bytes(enc, &last_idx, 4, 4);
                        mtl.disp_th(enc, MTLSizeMake(512, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    }
                } else {
                    NormParams NP{cur_M, 512, 1e-20f};
                    mtl.set_pso(enc, PSO_rmsnorm_bf16);
                    mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, L.comp_norm, 0, 1);
                    mtl.set_buf(enc, b_latent, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                }
            }
            membar(mtl, enc);

            // For long contexts submit Q alongside the index scores.
            // Both are ready at the barrier before index selection.
            if(!hit234 && direct_norm)encode_hc_sinkhorn(mtl, enc, b_hc_mixes, L.hc_attn_scale, L.hc_attn_base, nxt_pre, b_post, b_comb, cur_M);
            bool wqb_fused_rope = (cur_M >= 1 && cur_M <= 12);
            const bool overlap_query=mtl.ordered && wqb_fused_rope &&
                                     do_idx_src && comp_len>shared_topk_len;
            auto project_query=[&](){
                if(hit234)return;
                if (!mtl.ordered && !is_tree && cur_M>=mtl.mma_from && cur_M<=12u && L.wq_b.packed) {
                    encode_packed(mtl,enc,b_qr_norm,L.wq_b,b_q,cur_M,2,freqs,cur_start_pos);
                } else if (wqb_fused_rope && dense_apply(mtl,enc,b_qr_norm,L.wq_b,b_q,cur_M,0u,
                                        freqs,cur_start_pos,tree_trunk,leaf_depth)) {
                    // Rotation is included in the matching small-batch kernel.
                } else if (wqb_fused_rope) {
                    WqbRopeParams WP{cur_M, L.wq_b.N, L.wq_b.K, cur_start_pos, tree_trunk, leaf_depth};
                    static const PsoId wk[13] = {PSO_COUNT, PSO_wq_b_rope_v4_m1, PSO_wq_b_rope_v4_m2, PSO_wq_b_rope_v4_m3, PSO_wq_b_rope_v4_m4,
                                                 PSO_wq_b_rope_v4_m5, PSO_wq_b_rope_v4_m6, PSO_wq_b_rope_v4_m7, PSO_wq_b_rope_v12_m8,
                                                 PSO_wq_b_rope_v12_m9, PSO_wq_b_rope_v12_m10, PSO_wq_b_rope_v12_m11, PSO_wq_b_rope_v12_m12};
                    mtl.set_pso(enc, wk[cur_M]);
                    mtl.set_buf(enc, b_qr_norm, 0, 0); mtl.set_buf(enc, L.wq_b.w, 0, 1);
                    mtl.set_buf(enc, L.wq_b.s, 0, 2); mtl.set_buf(enc, freqs, 0, 3);
                    mtl.set_buf(enc, b_q, 0, 4); mtl.set_bytes(enc, &WP, sizeof(WP), 5);
                    uint32_t wqb_gx = (cur_M <= 7) ? ((L.wq_b.N + 3u) / 4u) : ((L.wq_b.N + 1u) / 2u);
                    mtl.disp_tg(enc, MTLSizeMake(wqb_gx, 1, 1), MTLSizeMake(32, 1, 1));
                } else {
                    encode_fp8_linear(mtl, enc, b_qr_norm, L.wq_b, b_q, cur_M);
                }
            };
            if(!overlap_query)project_query();
            if(direct_norm)write_window();
            if (do_kv_src && n_new_comp > 0) {
                encode_bf16_linear(mtl, enc, b_latent, L.idx_wk, b_comp_gate_raw, n_new_comp, 128, 512, false);
            }
            if (do_kv_src && do_tree_alt_comp) {
                id<MTLBuffer> alt_lat_buf = (ratio == 2u) ? b_tree_comp_kv : b_latent;
                size_t alt_lat_off = (ratio == 2u) ? shared_alt_comp_off : (size_t(tree_trunk) * 512ULL * 2ULL);
                encode_bf16_linear(mtl, enc, alt_lat_buf, L.idx_wk, b_tree_tmp_idx, n_alt, 128, 512, false, alt_lat_off);
            }
            if (do_idx_src) {
                encode_fp8_linear(mtl, enc, b_qr_norm, L.idx_wq_b, b_idx_q, cur_M);
            }
            membar(mtl, enc);

            // WAVE 5: SKIPPED COMPLETELY on normal decode layers when wqb_fused_rope == true!
            if (!wqb_fused_rope || (do_kv_src && (n_new_comp > 0 || do_tree_alt_comp)) || do_idx_src) {
                if (!wqb_fused_rope) {
                    if (pair_active) {
                        for (uint32_t l = 0; l < 2u; ++l) {
                            if (lane_arows[l] == 0u) continue;
                            RopeParams RP{lane_arows[l], 64, 512, 64, lane_astart[l], 0, 1};
                            mtl.set_pso(enc, PSO_rope_apply);
                            mtl.set_buf(enc, b_q, size_t(lane_abase[l]) * 64u * 512u * 2u, 0);
                            mtl.set_buf(enc, freqs, 0, 1);
                            mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                            mtl.disp_th(enc, MTLSizeMake(32, 64, lane_arows[l]), MTLSizeMake(32, 4, 1));
                        }
                    } else {
                        RopeParams RP{cur_M, 64, 512, 64, cur_start_pos, 0, 1, tree_trunk, leaf_depth};
                        mtl.set_pso(enc, PSO_rope_apply);
                        mtl.set_buf(enc, b_q, 0, 0); mtl.set_buf(enc, freqs, 0, 1);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                        mtl.disp_th(enc, MTLSizeMake(32, 64, cur_M), MTLSizeMake(32, 4, 1));
                    }
                }
                if (do_kv_src && n_new_comp > 0) {
                    if (pair_active) {
                        for (uint32_t l = 0; l < 2u; ++l) {
                            if (p_nnew[l] == 0u) continue;
                            id<MTLBuffer> ik = (l == 0u) ? C.idx_k : spare.kv[i].idx_k;
                            NormParams NP{p_nnew[l], 128, 1e-20f};
                            mtl.set_pso(enc, PSO_rmsnorm_bf16);
                            mtl.set_buf(enc, b_comp_gate_raw, size_t(p_cbase[l]) * 128u * 2u, 0);
                            mtl.set_buf(enc, L.idx_k_norm, 0, 1);
                            mtl.set_buf(enc, ik, size_t(p_cstart[l]) * 128u * 2u, 2);
                            mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                            mtl.disp_tg(enc, MTLSizeMake(p_nnew[l], 1, 1), MTLSizeMake(128, 1, 1));
                            RopeParams RP{p_nnew[l], 1, 512, 64, p_cstart[l] * ratio, 0, ratio};
                            mtl.set_pso(enc, PSO_rope_apply);
                            mtl.set_buf(enc, b_latent, size_t(p_cbase[l]) * 512u * 2u, 0);
                            mtl.set_buf(enc, freqs_comp, 0, 1);
                            mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                            mtl.disp_th(enc, MTLSizeMake(32, 1, p_nnew[l]), MTLSizeMake(32, 1, 1));
                        }
                    } else {
                        NormParams NP{n_new_comp, 128, 1e-20f};
                        mtl.set_pso(enc, PSO_rmsnorm_bf16);
                        mtl.set_buf(enc, b_comp_gate_raw, 0, 0); mtl.set_buf(enc, L.idx_k_norm, 0, 1);
                        mtl.set_buf(enc, C.idx_k, size_t(comp_start) * 128 * 2, 2);
                        mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                        mtl.disp_tg(enc, MTLSizeMake(n_new_comp, 1, 1), MTLSizeMake(128, 1, 1));

                        RopeParams RP{n_new_comp, 1, 512, 64, comp_start * ratio, 0, ratio};
                        mtl.set_pso(enc, PSO_rope_apply);
                        mtl.set_buf(enc, b_latent, 0, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                        mtl.disp_th(enc, MTLSizeMake(32, 1, n_new_comp), MTLSizeMake(32, 1, 1));
                    }
                }
                if (do_kv_src && do_tree_alt_comp) {
                    NormParams NP{n_alt, 128, 1e-20f};
                    mtl.set_pso(enc, PSO_rmsnorm_bf16);
                    mtl.set_buf(enc, b_tree_tmp_idx, 0, 0); mtl.set_buf(enc, L.idx_k_norm, 0, 1);
                    mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 2);
                    mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                    mtl.disp_tg(enc, MTLSizeMake(n_alt, 1, 1), MTLSizeMake(128, 1, 1));

                    id<MTLBuffer> alt_lat_buf = (ratio == 2u) ? b_tree_comp_kv : b_latent;
                    size_t alt_lat_off = (ratio == 2u) ? shared_alt_comp_off : (size_t(tree_trunk) * 512ULL * 2ULL);
                    RopeParams RP{n_alt, 1, 512, 64, shared_alt_comp_pos * ratio, 0, 0};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, alt_lat_buf, alt_lat_off, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                    mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 1, n_alt), MTLSizeMake(32, 1, 1));
                }
                if (do_idx_src) {
                    if (pair_active) {
                        for (uint32_t l = 0; l < 2u; ++l) {
                            if (lane_arows[l] == 0u) continue;
                            RopeParams RP{lane_arows[l], 32, 128, 64, lane_astart[l], 0, 1};
                            mtl.set_pso(enc, PSO_rope_apply);
                            mtl.set_buf(enc, b_idx_q, size_t(lane_abase[l]) * 32u * 128u * 2u, 0);
                            mtl.set_buf(enc, freqs_comp, 0, 1);
                            mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                            mtl.disp_th(enc, MTLSizeMake(32, 32, lane_arows[l]), MTLSizeMake(32, 4, 1));
                        }
                    } else {
                        RopeParams RP{cur_M, 32, 128, 64, cur_start_pos, 0, 1, tree_trunk, leaf_depth};
                        mtl.set_pso(enc, PSO_rope_apply);
                        mtl.set_buf(enc, b_idx_q, 0, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                        mtl.disp_th(enc, MTLSizeMake(32, 32, cur_M), MTLSizeMake(32, 4, 1));
                    }
                }
                membar(mtl, enc);
            }

            if (do_kv_src && (n_new_comp > 0 || do_tree_alt_comp)) {
                if (n_new_comp > 0) {
                    if (pair_active) {
                        for (uint32_t l = 0; l < 2u; ++l) {
                            if (p_nnew[l] == 0u) continue;
                            id<MTLBuffer> ik = (l == 0u) ? C.idx_k : spare.kv[i].idx_k;
                            id<MTLBuffer> ckv = (l == 0u) ? C.comp_kv : spare.kv[i].comp_kv;
                            RopeParams RP{p_nnew[l], 1, 128, 64, p_cstart[l] * ratio, 0, ratio};
                            mtl.set_pso(enc, PSO_rope_apply);
                            mtl.set_buf(enc, ik, size_t(p_cstart[l]) * 128u * 2u, 0);
                            mtl.set_buf(enc, freqs_comp, 0, 1);
                            mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                            mtl.disp_th(enc, MTLSizeMake(32, 1, p_nnew[l]), MTLSizeMake(32, 1, 1));
                            AttnParams CP_W{p_nnew[l], 1, 512, cfg.max_seq_len, 0, 0, p_cstart[l], 0, 0, 0.0f};
                            mtl.set_pso(enc, PSO_window_kv_write);
                            mtl.set_buf(enc, b_latent, size_t(p_cbase[l]) * 512u * 2u, 0);
                            mtl.set_buf(enc, ckv, 0, 1);
                            mtl.set_bytes(enc, &CP_W, sizeof(CP_W), 2);
                            mtl.disp_th(enc, MTLSizeMake(512, p_nnew[l], 1), MTLSizeMake(128, 1, 1));
                        }
                    } else {
                        RopeParams RP{n_new_comp, 1, 128, 64, comp_start * ratio, 0, ratio};
                        mtl.set_pso(enc, PSO_rope_apply);
                        mtl.set_buf(enc, C.idx_k, size_t(comp_start) * 128 * 2, 0);
                        mtl.set_buf(enc, freqs_comp, 0, 1);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                        mtl.disp_th(enc, MTLSizeMake(32, 1, n_new_comp), MTLSizeMake(32, 1, 1));

                        AttnParams CP_W{n_new_comp, 1, 512, cfg.max_seq_len, 0, 0, comp_start, 0, 0, 0.0f};
                        mtl.set_pso(enc, PSO_window_kv_write);
                        mtl.set_buf(enc, b_latent, 0, 0); mtl.set_buf(enc, C.comp_kv, 0, 1);
                        mtl.set_bytes(enc, &CP_W, sizeof(CP_W), 2);
                        mtl.disp_th(enc, MTLSizeMake(512, n_new_comp, 1), MTLSizeMake(128, 1, 1));
                    }
                }
                if (do_tree_alt_comp) {
                    RopeParams RP{n_alt, 1, 128, 64, shared_alt_comp_pos * ratio, 0, 0};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 0);
                    mtl.set_buf(enc, freqs_comp, 0, 1);
                    mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 1, n_alt), MTLSizeMake(32, 1, 1));
                    if (ratio == 1u) {
                        AttnParams CP_A{n_alt, 1, 512, 2, 0, 0, 0, 0, 0, 0.0f};
                        mtl.set_pso(enc, PSO_window_kv_write);
                        mtl.set_buf(enc, b_latent, size_t(tree_trunk) * 512ULL * 2ULL, 0);
                        mtl.set_buf(enc, b_tree_comp_kv, shared_alt_comp_off, 1);
                        mtl.set_bytes(enc, &CP_A, sizeof(CP_A), 2);
                        mtl.disp_th(enc, MTLSizeMake(512, n_alt, 1), MTLSizeMake(128, 1, 1));
                    }
                }
                membar(mtl, enc);
            }
            if (do_idx_src) {
                IndexerParams IP{cur_M, 32, 128, comp_len, ratio, shared_topk_len, cur_start_pos, 0,
                                 uint32_t(is_prefill), 0, 0, 2048, 8, 1.0f / 64.0f, tree_trunk, leaf_depth, shared_alt_comp_pos};
                if (pair_active) {
                    IP.start_pos = lane_astart[0];
                    IP.use_rows = 1u;
                    IP.score_stride = comp_len;
                    IP.topk_stride = shared_topk_len;
                }
                if (comp_len > shared_topk_len) {
                    if (!pair_active && cur_M <= 5u && comp_len >= 4096u) {
                        mtl.set_pso(enc, PSO_indexer_scores_mpp_v15);
                        mtl.set_buf(enc, b_idx_q, 0, 0); mtl.set_buf(enc, shared_idx_k, 0, 1);
                        mtl.set_buf(enc, b_idx_w, 0, 2); mtl.set_buf(enc, b_idx_scores, 0, 3);
                        mtl.set_bytes(enc, &IP, sizeof(IP), 4);
                        mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 5);
                        mtl.disp_tg(enc, MTLSizeMake((comp_len + 63) / 64, 1, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        mtl.set_pso(enc, PSO_indexer_scores_mma);
                        mtl.set_buf(enc, b_idx_q, 0, 0);
                        mtl.set_buf(enc, pair_active ? shared_idx_k0 : shared_idx_k, 0, 1);
                        mtl.set_buf(enc, b_idx_w, 0, 2); mtl.set_buf(enc, b_idx_scores, 0, 3);
                        mtl.set_bytes(enc, &IP, sizeof(IP), 4);
                        mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 5);
                        mtl.set_buf(enc, pair_active ? shared_idx_k1 : b_dummy, 0, 6);
                        mtl.set_buf(enc, pair_active ? pair_rows : b_dummy, 0, 7);
                        mtl.disp_tg(enc, MTLSizeMake((comp_len + 63) / 64, cur_M, 1), MTLSizeMake(128, 1, 1));
                    }
                    if(overlap_query)project_query();
                    membar(mtl, enc);
                }
                const bool wide_selection=!pair_active && cur_M<=12u && comp_len>shared_topk_len;
                if (pair_active) {
                    mtl.set_pso(enc, PSO_exact_index_select);
                    mtl.set_buf(enc, b_idx_scores, 0, 0); mtl.set_buf(enc, b_idx_topk, 0, 1);
                    mtl.set_bytes(enc, &IP, sizeof(IP), 2);
                    mtl.set_buf(enc, pair_rows, 0, 3);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256u, 1, 1));
                } else {
                mtl.set_pso(enc,wide_selection?PSO_idx93_1024_11_1_1_0:PSO_exact_index_select);
                mtl.set_buf(enc, b_idx_scores, 0, 0); mtl.set_buf(enc, b_idx_topk, 0, 1);
                mtl.set_bytes(enc, &IP, sizeof(IP), 2);
                mtl.set_buf(enc, b_dummy, 0, 3);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(wide_selection?1024u:256u, 1, 1));
                }
                membar(mtl, enc);
            }

            // Any change to the selected indices or their KV source
            // invalidates the gather before it is considered for reuse.
            if(do_kv_src || do_idx_src || L.is_index_source || L.is_kv_source)ready318=false;
            // WAVE 6: CSA2 Attention WITH FUSED INVERSE-ROPE (8-SG Split-K for M<=8, 32x64 MMA for M>=16!)
            {
                bool use_linear_win = pair_active ? true : (!direct_ring && cur_M > 1u);
                uint32_t win_base = pair_active ? 0u : (need_win_concat ? old_start : (use_linear_win ? cur_start_pos : 0u));
                id<MTLBuffer> win_buf = pair_active ? b_win_concat : (need_win_concat ? b_win_concat : (use_linear_win ? b_kv_norm : C.win_kv));
                // A row's numerical reduction order is set by its position.
                // If the batch straddles the changeover, retain the sparse
                // result for every early row including branches of the tree.
                const uint32_t boundary=ratio*96u;
                bool use_tiles=!pair_active && fast_attention && direct_ring && topk_comp>=96u && topk_comp<=512u &&
                   b_idx_scores.length>=size_t(cur_M)*64u*640u*sizeof(float);
                if(use_tiles){
                    AttnParams AP{cur_M,64,512,128,comp_len,topk_comp,cur_start_pos,0,0,1.0f/std::sqrt(512.0f),tree_trunk,leaf_depth,shared_alt_comp_pos};
                    uint32_t count=(128u+topk_comp+31u)&~31u;
                    if(direct102)AP.win_base_pos=ratio;
                    // Even the first position needs the full window and
                    // 512 compressed keys. This also covers tree leaves.
                    const bool full_tiles=topk_comp==512u && cur_start_pos+1u>=512u*ratio;
                    const bool qfast=full_tiles;
                    const bool vnarrow=full_tiles && cur_M<=2u;
                    const bool pack318=full_tiles && qfast && mtl.ordered && !direct102 && cur_M<=12u;
                    const bool query318=pack318 && ready318;
                    if(pack318 && !ready318){
                        // The first query still reads the source while
                        // gathering. Its existing barrier protects the
                        // value pass and all following queries.
                        mtl.set_pso(enc,PSO_pack318_8_1);
                        mtl.set_buf(enc,shared_comp_kv,0,0);
                        mtl.set_buf(enc,b_idx_topk,0,1);
                        mtl.set_buf(enc,b_tree_comp_kv,shared_alt_comp_off,2);
                        mtl.set_buf(enc,mtl.rows318,0,3);
                        mtl.set_bytes(enc,&AP,sizeof(AP),4);
                        mtl.disp_tg(enc,MTLSizeMake(1u,256u,cur_M),MTLSizeMake(64u,2u,1u));
                        ready318=true;
                    }
                    if(query318)mtl.set_pso(enc,PSO_read318_8_1);
                    else if(direct102)mtl.set_pso(enc,PSO_q101_2_1_8_2_0);
                    else mtl.set_pso(enc,qfast?PSO_q94_2_1_8_2_0_0:PSO_qa_2_1);
                    mtl.set_buf(enc,b_q,0,0);
                    mtl.set_buf(enc,win_buf,0,1);
                    mtl.set_buf(enc,query318?mtl.rows318:shared_comp_kv,0,2);
                    mtl.set_buf(enc,b_idx_topk,0,3);
                    mtl.set_buf(enc,b_tree_comp_kv,shared_alt_comp_off,4);
                    mtl.set_buf(enc,b_idx_scores,0,5);
                    mtl.set_bytes(enc,&AP,sizeof(AP),6);
                    if(direct102)mtl.disp_tg(enc,MTLSizeMake((count+31u)/32u,8u,cur_M),MTLSizeMake(64u,1,1));
                    else mtl.disp_tg(enc,MTLSizeMake(qfast?20u:count/16,8,cur_M),MTLSizeMake(qfast?64u:32u,1,1));
                    membar(mtl,enc);
                    mtl.set_pso(enc,PSO_tile_softmax);
                    mtl.set_buf(enc,b_idx_scores,0,0);
                    mtl.set_buf(enc,L.attn_sink,0,1);
                    mtl.set_bytes(enc,&AP,sizeof(AP),2);
                    mtl.disp_tg(enc,MTLSizeMake(64,cur_M,1),MTLSizeMake(32,1,1));
                    membar(mtl,enc);
                    if(pack318)mtl.set_pso(enc,vnarrow?PSO_few318_8_1:PSO_many318_8_1);
                    else if(direct102)mtl.set_pso(enc,cur_M<=2u?PSO_v101_2_2_2_1_0:PSO_v101_4_2_2_0_0);
                    else mtl.set_pso(enc,vnarrow?PSO_v94_2_2_5_1_0:PSO_va_4_2);
                    mtl.set_buf(enc,b_idx_scores,0,0);
                    mtl.set_buf(enc,win_buf,0,1);
                    mtl.set_buf(enc,pack318?mtl.rows318:shared_comp_kv,0,2);
                    mtl.set_buf(enc,b_idx_topk,0,3);
                    mtl.set_buf(enc,b_tree_comp_kv,shared_alt_comp_off,4);
                    mtl.set_buf(enc,freqs,0,5);
                    mtl.set_buf(enc,b_attn_o,0,6);
                    mtl.set_bytes(enc,&AP,sizeof(AP),7);
                    if(direct102)mtl.disp_tg(enc,cur_M<=2u?MTLSizeMake(4,32,cur_M):MTLSizeMake(32,2,cur_M),MTLSizeMake(256,1,1));
                    else mtl.disp_tg(enc,vnarrow?MTLSizeMake(4,32,cur_M):MTLSizeMake(32,2,cur_M),MTLSizeMake(256,1,1));
                    membar(mtl,enc);
                }
                if(use_tiles && !(mtl.ordered && cur_start_pos+1u<boundary)){
                    // All rows are complete.
                } else if (is_tree || cur_M <= 7 || topk_comp == 0u || mtl.ordered) {
                    AttnParams AP{cur_M, 64, 512, 128, comp_len, topk_comp, cur_start_pos, uint32_t(use_linear_win), win_base, 1.0f / std::sqrt(512.0f), tree_trunk, leaf_depth, shared_alt_comp_pos};
                    if(use_tiles)AP.stop_at=boundary;
                    if(direct102)AP.win_base_pos=ratio;
                    if (pair_active) {
                        AP.start_pos = lane_astart[0];
                        AP.is_prefill = 1u;
                        AP.win_base_pos = 0u;
                        AP.use_rows = 1u; AP.ratio = ratio; AP.topk_stride = topk_comp;
                    }
                    const bool short44=!pair_active && direct_ring && topk_comp==0u && cur_M<=12u;
                    const bool full44=short44 && cur_start_pos>=127u;
                    if(direct102)mtl.set_pso(enc,cur_start_pos>=127u?PSO_partial100_2_2_1_0_0:PSO_partial100_4_0_0_0_0);
                    else mtl.set_pso(enc,short44?(full44?PSO_short44_2_0_1_1:PSO_short44_4_0_0_0):PSO_csa2_sparse_attn_decode_v4);
                    mtl.set_buf(enc, b_q, 0, 0);
                    mtl.set_buf(enc, win_buf, 0, 1);
                    mtl.set_buf(enc, pair_active ? shared_comp_kv0 : shared_comp_kv, 0, 2);
                    mtl.set_buf(enc, b_idx_topk, 0, 3);
                    mtl.set_buf(enc, L.attn_sink, 0, 4);
                    mtl.set_buf(enc, freqs, 0, 5);
                    mtl.set_buf(enc, b_attn_o, 0, 6);
                    mtl.set_bytes(enc, &AP, sizeof(AP), 7);
                    mtl.set_buf(enc, b_tree_comp_kv, shared_alt_comp_off, 8);
                    mtl.set_buf(enc, pair_active ? shared_comp_kv1 : b_dummy, 0, 9);
                    mtl.set_buf(enc, pair_active ? pair_rows : b_dummy, 0, 10);
                    mtl.disp_tg(enc, MTLSizeMake(64, cur_M, 1), MTLSizeMake(256, 1, 1));
                    membar(mtl, enc);
                } else {
                    uint32_t stride_k = ((128u + topk_comp + 63u) / 64u) * 64u;
                    uint32_t k_blks = stride_k / 64u;
                    bool use_csa2_v13 = (size_t(cfg.max_seq_len) * 4u >= size_t(64u) * stride_k * 2u);
                    if (use_csa2_v13) {
                        Csa2MmaParams CP{cur_M, 64, 512, 128, comp_len, topk_comp, cur_start_pos, uint32_t(use_linear_win), 0u, stride_k, win_base, 1.0f / std::sqrt(512.0f)};
                        if (pair_active) {
                            CP.start_pos = lane_astart[0]; CP.is_prefill = 1u; CP.win_base_pos = 0u;
                            CP.use_rows = 1u; CP.ratio = ratio; CP.topk_stride = topk_comp;
                        }
                        mtl.set_pso(enc, PSO_csa2_qk_64x64_mpp_v13);
                        mtl.set_buf(enc, b_q, 0, 0);
                        mtl.set_buf(enc, win_buf, 0, 1);
                        mtl.set_buf(enc, pair_active ? shared_comp_kv0 : shared_comp_kv, 0, 2);
                        mtl.set_buf(enc, b_idx_topk, 0, 3);
                        mtl.set_buf(enc, b_idx_scores, 0, 4);
                        mtl.set_bytes(enc, &CP, sizeof(CP), 5);
                        mtl.set_buf(enc, pair_active ? shared_comp_kv1 : b_dummy, 0, 6);
                        mtl.set_buf(enc, pair_active ? pair_rows : b_dummy, 0, 7);
                        mtl.disp_tg(enc, MTLSizeMake(k_blks, cur_M, 1), MTLSizeMake(128, 1, 1));
                        membar(mtl, enc);

                        mtl.set_pso(enc, PSO_csa2_softmax_64_v13);
                        mtl.set_buf(enc, b_idx_scores, 0, 0);
                        mtl.set_buf(enc, L.attn_sink, 0, 1);
                        mtl.set_bytes(enc, &CP, sizeof(CP), 2);
                        mtl.set_buf(enc, pair_active ? pair_rows : b_dummy, 0, 3);
                        mtl.disp_tg(enc, MTLSizeMake(64, cur_M, 1), MTLSizeMake(32, 1, 1));
                        membar(mtl, enc);

                        mtl.set_pso(enc, PSO_csa2_pv_64x64_mpp_v13);
                        mtl.set_buf(enc, b_idx_scores, 0, 0);
                        mtl.set_buf(enc, win_buf, 0, 1);
                        mtl.set_buf(enc, pair_active ? shared_comp_kv0 : shared_comp_kv, 0, 2);
                        mtl.set_buf(enc, b_idx_topk, 0, 3);
                        mtl.set_buf(enc, freqs, 0, 4);
                        mtl.set_buf(enc, b_attn_o, 0, 5);
                        mtl.set_bytes(enc, &CP, sizeof(CP), 6);
                        mtl.set_buf(enc, pair_active ? shared_comp_kv1 : b_dummy, 0, 7);
                        mtl.set_buf(enc, pair_active ? pair_rows : b_dummy, 0, 8);
                        mtl.disp_tg(enc, MTLSizeMake(8, cur_M, 1), MTLSizeMake(128, 1, 1));
                        membar(mtl, enc);
                    } else {
                        for (uint32_t hh = 0; hh < 64; hh += 32) {
                            Csa2MmaParams CP{cur_M, 64, 512, 128, comp_len, topk_comp, cur_start_pos, uint32_t(use_linear_win), hh, stride_k, win_base, 1.0f / std::sqrt(512.0f)};
                            if (pair_active) {
                                CP.start_pos = lane_astart[0]; CP.is_prefill = 1u; CP.win_base_pos = 0u;
                                CP.use_rows = 1u; CP.ratio = ratio; CP.topk_stride = topk_comp;
                            }
                            mtl.set_pso(enc, PSO_csa2_qk_32x64_mma);
                            mtl.set_buf(enc, b_q, 0, 0);
                            mtl.set_buf(enc, win_buf, 0, 1);
                            mtl.set_buf(enc, pair_active ? shared_comp_kv0 : shared_comp_kv, 0, 2);
                            mtl.set_buf(enc, b_idx_topk, 0, 3);
                            mtl.set_buf(enc, b_moe_sorted_out, 0, 4);
                            mtl.set_bytes(enc, &CP, sizeof(CP), 5);
                            mtl.set_buf(enc, pair_active ? shared_comp_kv1 : b_dummy, 0, 6);
                            mtl.set_buf(enc, pair_active ? pair_rows : b_dummy, 0, 7);
                            mtl.disp_tg(enc, MTLSizeMake(k_blks, cur_M, 1), MTLSizeMake(128, 1, 1));
                            membar(mtl, enc);

                            mtl.set_pso(enc, PSO_csa2_softmax_32);
                            mtl.set_buf(enc, b_moe_sorted_out, 0, 0);
                            mtl.set_buf(enc, L.attn_sink, 0, 1);
                            mtl.set_bytes(enc, &CP, sizeof(CP), 2);
                            mtl.set_buf(enc, pair_active ? pair_rows : b_dummy, 0, 3);
                            mtl.disp_tg(enc, MTLSizeMake(32, cur_M, 1), MTLSizeMake(32, 1, 1));
                            membar(mtl, enc);

                            mtl.set_pso(enc, PSO_csa2_pv_32x64_mma);
                            mtl.set_buf(enc, b_moe_sorted_out, 0, 0);
                            mtl.set_buf(enc, win_buf, 0, 1);
                            mtl.set_buf(enc, pair_active ? shared_comp_kv0 : shared_comp_kv, 0, 2);
                            mtl.set_buf(enc, b_idx_topk, 0, 3);
                            mtl.set_buf(enc, freqs, 0, 4);
                            mtl.set_buf(enc, b_attn_o, 0, 5);
                            mtl.set_bytes(enc, &CP, sizeof(CP), 6);
                            mtl.set_buf(enc, pair_active ? shared_comp_kv1 : b_dummy, 0, 7);
                            mtl.set_buf(enc, pair_active ? pair_rows : b_dummy, 0, 8);
                            mtl.disp_tg(enc, MTLSizeMake(8, cur_M, 1), MTLSizeMake(128, 1, 1));
                            membar(mtl, enc);
                        }
                    }
                }
            }

            encode_wo_a(mtl, enc, b_attn_o, L.wo_a, b_wo_a, cur_M);
            membar(mtl, enc);
            encode_fp8_linear(mtl, enc, b_wo_a, L.wo_b, b_sub_out, cur_M);
            membar(mtl, enc);

            // MEGA-FUSED hc_post_residual + hc_ffn_rms + hc_pre_rmsnorm(ffn_norm) in ONE kernel!
            {
                NormParams NP{cur_M, 5120, 1e-20f};
                if(cur_M<=12u){
                    encode_residual_strips(mtl,enc,cur_h,b_post,b_comb,nxt_pre,L.ffn_norm,
                                            nxt_h,b_inv_rms,b_x,b_attn_o,cur_M,b_sub_out);
                }else{
                    mtl.set_pso(enc, PSO_hc_post_rms_pre_norm);
                    mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                    mtl.set_buf(enc, b_post, 0, 2); mtl.set_buf(enc, b_comb, 0, 3);
                    mtl.set_buf(enc, nxt_pre, 0, 4); mtl.set_buf(enc, L.ffn_norm, 0, 5);
                    mtl.set_buf(enc, nxt_h, 0, 6); mtl.set_buf(enc, b_inv_rms, 0, 7);
                    mtl.set_buf(enc, b_x, 0, 8); mtl.set_bytes(enc, &NP, sizeof(NP), 9);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                }
                membar(mtl, enc);
            }
            std::swap(cur_h, nxt_h);
            std::swap(cur_pre, nxt_pre);

            bool fused_moe_hc = ((cur_M >= 2u || mtl.ordered) && cur_M <= 12u);
            encode_moe_ffn_concurrent(*this, enc, L, cur_h, nxt_pre, b_post, b_comb, b_x, b_sub_out, cur_M, true, fused_moe_hc, has_img_in_chunk);
            membar(mtl, enc);

            // Can we fuse FFN hc_post + NEXT layer's hc_attn_rms + hc_pre_rmsnorm(attn_norm)?
            bool fuse_next = (i + 1 < cfg.num_layers)
                          && (layers[i + 1].engram_slot < 0)
                          && !(i + 1 == 20 && do_ced_skip)
                          && !(has_mtp && (i + 1 == 37 || i + 1 == 38 || i + 1 == 39));
            if (fuse_next) {
                if (fused_moe_hc) {
                    MoeHcFusedParams FP{cur_M, 5120, L.topk_experts, 1e-20f};
                    if(cur_M<=12u){
                        encode_residual_strips(mtl,enc,cur_h,b_post,b_comb,nxt_pre,layers[i + 1].attn_norm,
                                                nxt_h,b_inv_rms,b_x,b_attn_o,cur_M,b_sh_out,b_moe_sorted_out,L.topk_experts);
                    }else{
                        mtl.set_pso(enc,mtl.fast_rms && L.topk_experts==6 ? PSO_rs_fused_k6 :
                                    (mtl.fast_rms && L.topk_experts==3 ? PSO_rs_fused_k3 :
                                     PSO_moe_reduce_hc_post_rms_pre_norm));
                        mtl.set_buf(enc, b_moe_sorted_out, 0, 0); mtl.set_buf(enc, b_sh_out, 0, 1);
                        mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, b_post, 0, 3);
                        mtl.set_buf(enc, b_comb, 0, 4); mtl.set_buf(enc, nxt_pre, 0, 5);
                        [enc setBuffer:layers[i + 1].attn_norm offset:0 atIndex:6]; mtl.set_buf(enc, nxt_h, 0, 7);
                        mtl.set_buf(enc, b_inv_rms, 0, 8); mtl.set_buf(enc, b_x, 0, 9);
                        mtl.set_bytes(enc, &FP, sizeof(FP), 10);
                        mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                } else {
                    NormParams NP{cur_M, 5120, 1e-20f};
                    if(cur_M<=12u){
                        encode_residual_strips(mtl,enc,cur_h,b_post,b_comb,nxt_pre,layers[i + 1].attn_norm,
                                                nxt_h,b_inv_rms,b_x,b_attn_o,cur_M,b_sub_out);
                    }else{
                        mtl.set_pso(enc, PSO_hc_post_rms_pre_norm);
                        mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                        mtl.set_buf(enc, b_post, 0, 2); mtl.set_buf(enc, b_comb, 0, 3);
                        mtl.set_buf(enc, nxt_pre, 0, 4); [enc setBuffer:layers[i + 1].attn_norm offset:0 atIndex:5];
                        mtl.set_buf(enc, nxt_h, 0, 6); mtl.set_buf(enc, b_inv_rms, 0, 7);
                        mtl.set_buf(enc, b_x, 0, 8); mtl.set_bytes(enc, &NP, sizeof(NP), 9);
                        mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                }
                membar(mtl, enc);
                pre_already_ready = true;
            } else {
                if (fused_moe_hc) {
                    MoeHcFusedParams FP{cur_M, 5120, L.topk_experts, 0.0f};
                    mtl.set_pso(enc, PSO_moe_reduce_hc_post_residual);
                    mtl.set_buf(enc, b_moe_sorted_out, 0, 0); mtl.set_buf(enc, b_sh_out, 0, 1);
                    mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, b_post, 0, 3);
                    mtl.set_buf(enc, b_comb, 0, 4); mtl.set_buf(enc, nxt_h, 0, 5);
                    mtl.set_bytes(enc, &FP, sizeof(FP), 6);
                    mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
                } else {
                    NormParams NP{cur_M, 5120, 0.0f};
                    mtl.set_pso(enc, PSO_hc_post_residual);
                    mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                    mtl.set_buf(enc, b_post, 0, 2); mtl.set_buf(enc, b_comb, 0, 3);
                    mtl.set_buf(enc, nxt_h, 0, 4); mtl.set_bytes(enc, &NP, sizeof(NP), 5);
                    mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
                }
                membar(mtl, enc);
                pre_already_ready = false;
            }
            std::swap(cur_h, nxt_h);
            std::swap(cur_pre, nxt_pre);
        }

        const bool pair_seed_any = pair_active && (pair->seed_mtp[0] || pair->seed_mtp[1]);
        if (!ced_encoder_only && has_mtp && (pair_active ? pair_seed_any : seed_mtp_kv)) {
            if (pair_active) {
                // Pack the seeded lanes' main-hidden rows contiguously into
                // b_sub_out so one mtp_main_proj projection serves both lanes.
                uint32_t pack_off[2] = {0u, 0u}, ptotal = 0u;
                for (uint32_t l = 0; l < 2u; ++l) {
                    pack_off[l] = ptotal;
                    if (!pair->seed_mtp[l] || lane_arows[l] == 0u) continue;
                    id<MTLBuffer> srcb = (l == 0u) ? b_main_hidden : spare.hidden;
                    if (!srcb) continue;
                    uint32_t elems = lane_arows[l] * 5120u;
                    mtl.set_pso(enc, PSO_copy_bf16_slice);
                    mtl.set_buf(enc, srcb, 0, 0);
                    mtl.set_buf(enc, b_sub_out, size_t(ptotal) * 5120u * 2u, 1);
                    mtl.set_bytes(enc, &elems, 4, 2);
                    mtl.disp_th(enc, MTLSizeMake(elems, 1, 1), MTLSizeMake(256, 1, 1));
                    ptotal += lane_arows[l];
                }
                membar(mtl, enc);
                if (ptotal > 0u) encode_fp8_linear(mtl, enc, b_sub_out, mtp_main_proj, b_x, ptotal);
                membar(mtl, enc);
                for (uint32_t l = 0; l < 2u; ++l) {
                    if (!pair->seed_mtp[l] || lane_arows[l] == 0u) continue;
                    id<MTLBuffer> dst = (l == 0u) ? b_mtp_main_x : spare.mtp_x;
                    if (!dst) continue;
                    const size_t src_off = size_t(pack_off[l]) * 5120u * 2u;
                    NormParams NP{lane_arows[l], 5120, 1e-20f};
                    mtl.set_pso(enc, PSO_rmsnorm_bf16);
                    mtl.set_buf(enc, b_x, src_off, 0); mtl.set_buf(enc, mtp_main_norm, 0, 1);
                    mtl.set_buf(enc, dst, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                    mtl.disp_tg(enc, MTLSizeMake(lane_arows[l], 1, 1), MTLSizeMake(256, 1, 1));
                }
                membar(mtl, enc);
                for (uint32_t l = 0; l < 2u; ++l) {
                    if (!pair->seed_mtp[l] || lane_arows[l] == 0u) continue;
                    id<MTLBuffer> src = (l == 0u) ? b_mtp_main_x : spare.mtp_x;
                    if (!src) continue;
                    for (int s = 0; s < 3; ++s) {
                        encode_fp8_linear(mtl, enc, src, mtp_layers[s].wkv, b_kv, lane_arows[l]);
                        membar(mtl, enc);
                        uint32_t ws = (lane_arows[l] > 128u) ? (lane_arows[l] - 128u) : 0u;
                        KvFusedParams KP{lane_arows[l], lane_astart[l], 256, ws, 1e-20f};
                        mtl.set_pso(enc, PSO_kv_norm_rope_win_write);
                        mtl.set_buf(enc, b_kv, 0, 0); [enc setBuffer:mtp_layers[s].kv_norm offset:0 atIndex:1];
                        mtl.set_buf(enc, freqs_swa, 0, 2); mtl.set_buf(enc, b_kv_norm, 0, 3);
                        id<MTLBuffer> lkv = (l == 0u) ? mtp_kv_caches[s].win_kv : spare.mtp[s].win_kv;
                        mtl.set_buf(enc, lkv, 0, 4); mtl.set_bytes(enc, &KP, sizeof(KP), 5);
                        mtl.set_buf(enc, b_dummy, 0, 6); mtl.set_buf(enc, b_dummy, 0, 7);
                        mtl.disp_tg(enc, MTLSizeMake(lane_arows[l], 1, 1), MTLSizeMake(128, 1, 1));
                        membar(mtl, enc);
                    }
                }
            } else {
            encode_fp8_linear(mtl, enc, b_main_hidden, mtp_main_proj, b_x, cur_M);
            membar(mtl, enc);
            NormParams NP{cur_M, 5120, 1e-20f};
            mtl.set_pso(enc, PSO_rmsnorm_bf16);
            mtl.set_buf(enc, b_x, 0, 0); mtl.set_buf(enc, mtp_main_norm, 0, 1);
            mtl.set_buf(enc, b_mtp_main_x, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
            mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
            membar(mtl, enc);
            for (int s = 0; s < 3; ++s) {
                encode_fp8_linear(mtl, enc, b_mtp_main_x, mtp_layers[s].wkv, b_kv, cur_M);
                membar(mtl, enc);
                uint32_t ws = (cur_M > 128) ? (cur_M - 128) : 0;
                KvFusedParams KP{cur_M, cur_start_pos, 256, ws, 1e-20f};
                mtl.set_pso(enc, PSO_kv_norm_rope_win_write);
                mtl.set_buf(enc, b_kv, 0, 0); [enc setBuffer:mtp_layers[s].kv_norm offset:0 atIndex:1];
                mtl.set_buf(enc, freqs_swa, 0, 2); mtl.set_buf(enc, b_kv_norm, 0, 3);
                [enc setBuffer:mtp_kv_caches[s].win_kv offset:0 atIndex:4]; mtl.set_bytes(enc, &KP, sizeof(KP), 5);
                mtl.set_buf(enc, b_dummy, 0, 6); mtl.set_buf(enc, b_dummy, 0, 7);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(128, 1, 1));
                membar(mtl, enc);
            }
            }
        }

        if (!ced_encoder_only) {
            NormParams NP{cur_M, 5120, 1e-20f};
            mtl.set_pso(enc, PSO_hc_pre_rmsnorm);
            mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
            mtl.set_buf(enc, norm_w, 0, 2); mtl.set_buf(enc, b_x, 0, 3);
            mtl.set_bytes(enc, &NP, sizeof(NP), 4);
            mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
            membar(mtl, enc);
        }

        // V13: Overlap mtp_main_proj concurrently with bf16_head (and rmsnorm concurrently with reduce_tg_argmax)!
        bool overlap_mtp_proj = (!pair_active && !ced_encoder_only && has_mtp && !seed_mtp_kv && cur_M <= 12u && cfg.load_lm_head);
        mtp_main_x_ready = overlap_mtp_proj;
        if (pair_active) spare.projected = false;
        failed113=false;
        scoresIndexed=false;
        short113=0;
        if (!ced_encoder_only && pair_active && cfg.load_lm_head) {
            // Gather each lane's last active row into two contiguous rows and
            // run one shared LM head projection + argmax for both lanes.
            for (uint32_t l = 0; l < 2u; ++l) {
                if (lane_arows[l] == 0u) continue;
                const uint32_t src_row = lane_abase[l] + lane_arows[l] - 1u;
                uint32_t elems = 5120u;
                mtl.set_pso(enc, PSO_copy_bf16_slice);
                mtl.set_buf(enc, b_x, size_t(src_row) * 5120u * 2u, 0);
                mtl.set_buf(enc, b_sub_out, size_t(l) * 5120u * 2u, 1);
                mtl.set_bytes(enc, &elems, 4, 2);
                mtl.disp_th(enc, MTLSizeMake(elems, 1, 1), MTLSizeMake(256, 1, 1));
            }
            membar(mtl, enc);
            GemmParams P{2u, 129280u, 5120u};
            static const PsoId hk[13] = {PSO_COUNT, PSO_bf16_head_m1, PSO_bf16_head_m2, PSO_bf16_head_m3, PSO_bf16_head_m4,
                                         PSO_bf16_head_m5, PSO_bf16_head_m6, PSO_bf16_head_m7, PSO_bf16_head_m8,
                                         PSO_bf16_head_m9, PSO_bf16_head_m10, PSO_bf16_head_m11, PSO_bf16_head_m12};
            if(use_head12) {
                mtl.set_pso(enc,PsoId(PSO_head12_m1_g4+1u));
                mtl.set_buf(enc,head_main[0],0,4);
                mtl.set_buf(enc,head_side[0],0,5);
            } else mtl.set_pso(enc,hk[2]);
            mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, head_w, 0, 1);
            mtl.set_buf(enc, b_logits, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
            mtl.disp_tg(enc, MTLSizeMake((129280 + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
            membar(mtl, enc);
            GemmParams AP{2u, 129280u, 1u};
            mtl.set_pso(enc, PSO_logits_argmax);
            mtl.set_buf(enc, b_logits, 0, 0); mtl.set_buf(enc, b_argmax, 0, 1);
            mtl.set_bytes(enc, &AP, sizeof(AP), 2);
            mtl.disp_tg(enc, MTLSizeMake(2, 1, 1), MTLSizeMake(256, 1, 1));
        } else if (!ced_encoder_only && cfg.load_lm_head) {
            uint32_t n_log = (return_all_logits && cur_M <= 12) ? cur_M : 1u;
            size_t x_off = (return_all_logits && cur_M <= 12) ? 0 : size_t(cur_M - 1) * 5120 * 2;
            GemmParams P{n_log, 129280, 5120};
            if (overlap_mtp_proj) {
                encode_fp8_linear(mtl, enc, b_main_hidden, mtp_main_proj, b_sub_out, cur_M, 0);
            }
            if (n_log == 1u && greedy_only) {
                uint32_t n_tgs = (129280u + 7u) / 8u;
                mtl.set_pso(enc, PSO_bf16_head_m1_fast_argmax);
                mtl.set_buf(enc, b_x, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                mtl.set_buf(enc, b_tg_vals, 0, 2); mtl.set_buf(enc, b_tg_idxs, 0, 3);
                mtl.set_bytes(enc, &P, sizeof(P), 4);
                mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                membar(mtl, enc);

                mtl.set_pso(enc, PSO_reduce_tg_argmax);
                mtl.set_buf(enc, b_tg_vals, 0, 0); mtl.set_buf(enc, b_tg_idxs, 0, 1);
                mtl.set_buf(enc, b_argmax, 0, 2); mtl.set_bytes(enc, &n_tgs, 4, 3);
                mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            } else if (n_log >= 2u && n_log <= 12u && greedy_only) {
                static const PsoId hfa[13] = {PSO_COUNT, PSO_COUNT, PSO_bf16_head_fast_argmax_m2, PSO_bf16_head_fast_argmax_m3,
                                              PSO_bf16_head_fast_argmax_m4, PSO_bf16_head_fast_argmax_m5, PSO_bf16_head_fast_argmax_m6,
                                              PSO_bf16_head_fast_argmax_m7, PSO_bf16_head_fast_argmax_m8, PSO_bf16_head_fast_argmax_m9,
                                              PSO_bf16_head_fast_argmax_m10, PSO_bf16_head_fast_argmax_m11, PSO_bf16_head_fast_argmax_m12};
                uint32_t n_tgs = (129280u + 3u) / 4u;
                mtl.set_pso(enc, hfa[n_log]);
                mtl.set_buf(enc, b_x, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                mtl.set_buf(enc, b_tg_vals, 0, 2); mtl.set_buf(enc, b_tg_idxs, 0, 3);
                mtl.set_bytes(enc, &P, sizeof(P), 4);
                mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                membar(mtl, enc);

                mtl.set_pso(enc, PSO_reduce_tg_argmax_multi);
                mtl.set_buf(enc, b_tg_vals, 0, 0); mtl.set_buf(enc, b_tg_idxs, 0, 1);
                mtl.set_buf(enc, b_argmax, 0, 2); mtl.set_bytes(enc, &n_tgs, 4, 3);
                mtl.disp_tg(enc, MTLSizeMake(n_log, 1, 1), MTLSizeMake(256, 1, 1));
            } else {
                static const PsoId hk[13] = {PSO_COUNT, PSO_bf16_head_m1, PSO_bf16_head_m2, PSO_bf16_head_m3, PSO_bf16_head_m4,
                                             PSO_bf16_head_m5, PSO_bf16_head_m6, PSO_bf16_head_m7, PSO_bf16_head_m8,
                                             PSO_bf16_head_m9, PSO_bf16_head_m10, PSO_bf16_head_m11, PSO_bf16_head_m12};
                if(radius113>0.f && mtl.quick_sample && use_head12 && !x_off && n_log==cur_M && n_log>=1 && n_log<=12){
                    short113=n_log;
                    scoresIndexed=true;
                    // The transpose is exact. All intervals are for pruning
                    // only, and include the low bits of the BF16 weights
                    // through a conservative bound on the residual norm.
                    mtl.set_pso(enc,PSO_transpose110);
                    mtl.set_buf(enc,b_x,0,0);mtl.set_buf(enc,tr113,0,1);
                    mtl.set_bytes(enc,&n_log,sizeof(n_log),2);
                    mtl.disp_tg(enc,MTLSizeMake(20,(n_log+7)/8,1),MTLSizeMake(256,1,1));
                    mtl.barrier(enc);
                    mtl.set_pso(enc,PsoId(PSO_dot283_1+n_log-1));
                    mtl.set_buf(enc,tr113,0,0);mtl.set_buf(enc,hi113,0,1);
                    mtl.set_buf(enc,z113,0,3);
                    mtl.disp_tg(enc,MTLSizeMake(129280/16,1,1),MTLSizeMake(512,1,1));
                    mtl.barrier(enc);
                    mtl.set_pso(enc,PSO_anchor219);
                    if(scoresIndexed)mtl.set_buf(enc,scoreIndex,0,6);
                    mtl.set_buf(enc,b_x,0,0);mtl.set_buf(enc,head_w,0,1);
                    mtl.set_buf(enc,z113,0,2);mtl.set_buf(enc,bound113,0,3);
                    mtl.set_buf(enc,work113,0,4);mtl.set_bytes(enc,&radius113,4,5);
                    mtl.disp_tg(enc,MTLSizeMake(n_log,1,1),MTLSizeMake(1024,1,1));
                    mtl.barrier(enc);
                    mtl.set_pso(enc,PSO_gather108);
                    mtl.set_buf(enc,rho113,0,0);mtl.set_buf(enc,z113,0,1);
                    mtl.set_buf(enc,bound113,0,2);mtl.set_buf(enc,work113,0,3);
                    mtl.set_buf(enc,ids113,0,4);mtl.set_buf(enc,b_logits,0,5);
                    mtl.disp_tg(enc,MTLSizeMake(129280/256,n_log,1),MTLSizeMake(256,1,1));
                    mtl.barrier(enc);
                    // Only this original BF16 dot product can enter the sampler.
                    mtl.set_pso(enc,PSO_finish283);
                    mtl.set_buf(enc,side113,0,7);mtl.set_buf(enc,rho113,0,8);
                    mtl.set_buf(enc,z113,0,9);
                    if(scoresIndexed)mtl.set_buf(enc,scoreIndex,0,6);
                    if(scoresIndexed)mtl.set_buf(enc,bound113,0,5);
                    mtl.set_buf(enc,b_x,0,0);mtl.set_buf(enc,head_w,0,1);
                    mtl.set_buf(enc,work113,0,2);mtl.set_buf(enc,ids113,0,3);
                    mtl.set_buf(enc,b_logits,0,4);
                    mtl.disp_tg(enc,MTLSizeMake(1024,1,1),MTLSizeMake(128,1,1));
                }else{
                    if(use_head12) {
                        mtl.set_pso(enc,PsoId(PSO_head12_m1_g4+n_log-1u));
                        mtl.set_buf(enc,head_main[0],0,4);
                        mtl.set_buf(enc,head_side[0],0,5);
                    } else mtl.set_pso(enc,hk[n_log]);
                    mtl.set_buf(enc, b_x, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                    mtl.set_buf(enc, b_logits, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
                    mtl.disp_tg(enc, MTLSizeMake((129280 + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
                }
                if(!scoresIndexed){
                    membar(mtl, enc);

                    GemmParams AP{n_log, 129280, 1};
                    mtl.set_pso(enc, PSO_logits_argmax);
                    mtl.set_buf(enc, b_logits, 0, 0); mtl.set_buf(enc, b_argmax, 0, 1);
                    mtl.set_bytes(enc, &AP, sizeof(AP), 2);
                    mtl.disp_tg(enc, MTLSizeMake(n_log, 1, 1), MTLSizeMake(256, 1, 1));
                }
            }
            if (overlap_mtp_proj) {
                NormParams NP{cur_M, 5120, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, mtp_main_norm, 0, 1);
                mtl.set_buf(enc, b_mtp_main_x, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (eng_grp) dispatch_group_wait(eng_grp, DISPATCH_TIME_FOREVER);
        if(short113 && cb.status!=MTLCommandBufferStatusCompleted){
            gpu_context_failed=true;
            std::fprintf(stderr,"Metal interval search failed. %s\n",cb.error.localizedDescription.UTF8String);
            failed113=true;
            short113=0;
            mtl.ordered=false;
            wait_engram_prefetch();
            return -1;
        }
        if (!check_cb_done(cb, "Metal forward")) {
            wait_engram_prefetch();
            return -1;
        }
        if(scoresIndexed && short113){
            auto list=static_cast<ScoreIndex*>(scoreIndex.contents);
            auto out=static_cast<int32_t*>(b_argmax.contents);
            auto logits=static_cast<const float*>(b_logits.contents);
            for(uint32_t r=0;r<short113;r++)out[r]=list[r].prepare(logits+size_t(r)*129280u);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        mtl.ordered=false;
        if (gpu_ms_out) *gpu_ms_out = ms;
        if (!ced_encoder_only && cfg.load_lm_head) {
            uint32_t idx = (return_all_logits && cur_M <= 12) ? (cur_M - 1) : 0;
            return ((int32_t*)[b_argmax contents])[idx];
        }
        return 0;
    }
}

void DS41Engine::flush_mtp(uint32_t count, uint32_t start) {
    // A direct copy proposal skips draft_mtp(), which normally commits
    // the previous main hidden states before their buffer is overwritten.
    if (!count || !has_mtp || !mtp_main_x_ready) return;
    @autoreleasepool {
        auto cb=[mtl.queue commandBuffer];
        auto enc=[cb computeCommandEncoder];
        for(int s=0;s<3;++s) {
            const auto& L=mtp_layers[s];
            encode_fp8_linear(mtl,enc,b_mtp_main_x,L.wkv,b_comp_kv_raw,count);
            KvFusedParams KP{count,start,256,0,1e-20f};
            mtl.set_pso(enc,PSO_kv_norm_rope_win_write);
            mtl.set_buf(enc,b_comp_kv_raw,0,0);
            mtl.set_buf(enc,L.kv_norm,0,1);
            mtl.set_buf(enc,freqs_swa,0,2);
            mtl.set_buf(enc,b_latent,0,3);
            mtl.set_buf(enc,mtp_kv_caches[s].win_kv,0,4);
            mtl.set_bytes(enc,&KP,sizeof(KP),5);
            mtl.set_buf(enc,b_dummy,0,6); mtl.set_buf(enc,b_dummy,0,7);
            mtl.disp_tg(enc,MTLSizeMake(count,1,1),MTLSizeMake(128,1,1));
        }
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        mtp_main_x_ready=false;
    }
}

void DS41Engine::rollback_r2_tail(uint32_t accepted_idx, bool new_pos_is_odd) {
    if (!new_pos_is_odd || accepted_idx >= 12u) return;
    static const int r2_layers[3] = {2, 8, 14};
    for (int r = 0; r < 3; ++r) {
        if (r2_layers[r] >= cfg.num_layers) continue;
        const float* sk = ((const float*)[b_r2_snap_kv[r] contents]) + size_t(accepted_idx) * 512u;
        const float* sg = ((const float*)[b_r2_snap_gt[r] contents]) + size_t(accepted_idx) * 512u;
        std::memcpy([kv_caches[r2_layers[r]].comp_kv_st contents], sk, 512u * 4u);
        std::memcpy([kv_caches[r2_layers[r]].comp_sc_st contents], sg, 512u * 4u);
    }
}

void DS41Engine::commit_tree_alt(uint32_t alt_idx, int32_t alt_tok, uint32_t alt_pos, uint32_t trunk_len, uint32_t leaf_depth) {
    if (alt_idx >= 2u) return;
    @autoreleasepool {
        if (live_tokens.size() < alt_pos + 1u) live_tokens.resize(alt_pos + 1u, 0);
        live_tokens[alt_pos] = alt_tok;
        if (live_tokens.size() > alt_pos + 1u) live_tokens.resize(alt_pos + 1u);
        engram.update_tokens(&alt_tok, 1u, alt_pos);

        if ((alt_pos & 1u) == 0u) {
            rollback_r2_tail(trunk_len + alt_idx, true);
        }

        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        size_t win_dst_off = size_t(alt_pos & 255u) * 512ULL * 2ULL;
        for (int i = 0; i < cfg.num_layers; ++i) {
            size_t win_src_off = size_t((alt_pos-leaf_depth+trunk_len+alt_idx)&255u)*512ULL*2ULL;
            [blit copyFromBuffer:kv_caches[i].win_kv sourceOffset:win_src_off
                        toBuffer:kv_caches[i].win_kv destinationOffset:win_dst_off size:512ULL * 2ULL];
        }
        if ((alt_pos & 1u) == 1u) {
            static const int r2_layers[3] = {2, 8, 14};
            uint32_t c_r2 = alt_pos / 2u;
            for (int r = 0; r < 3; ++r) {
                if (r2_layers[r] >= cfg.num_layers) continue;
                size_t c_src = (size_t(r) * 2ULL + size_t(alt_idx)) * 512ULL * 2ULL;
                size_t k_src = (size_t(r) * 2ULL + size_t(alt_idx)) * 128ULL * 2ULL;
                [blit copyFromBuffer:b_tree_comp_kv sourceOffset:c_src
                            toBuffer:kv_caches[r2_layers[r]].comp_kv destinationOffset:size_t(c_r2) * 512ULL * 2ULL size:512ULL * 2ULL];
                [blit copyFromBuffer:b_tree_idx_k sourceOffset:k_src
                            toBuffer:kv_caches[r2_layers[r]].idx_k destinationOffset:size_t(c_r2) * 128ULL * 2ULL size:128ULL * 2ULL];
            }
        }
        if (20 < cfg.num_layers) {
            size_t c_src = (3ULL * 2ULL + size_t(alt_idx)) * 512ULL * 2ULL;
            size_t k_src = (3ULL * 2ULL + size_t(alt_idx)) * 128ULL * 2ULL;
            [blit copyFromBuffer:b_tree_comp_kv sourceOffset:c_src
                        toBuffer:kv_caches[20].comp_kv destinationOffset:size_t(alt_pos) * 512ULL * 2ULL size:512ULL * 2ULL];
            [blit copyFromBuffer:b_tree_idx_k sourceOffset:k_src
                        toBuffer:kv_caches[20].idx_k destinationOffset:size_t(alt_pos) * 128ULL * 2ULL size:128ULL * 2ULL];
        }
        if (has_mtp) {
            size_t mh_src = size_t(trunk_len + alt_idx) * 3ULL * 5120ULL * 2ULL;
            size_t mh_dst = size_t(leaf_depth) * 3ULL * 5120ULL * 2ULL;
            [blit copyFromBuffer:b_main_hidden sourceOffset:mh_src
                        toBuffer:b_main_hidden destinationOffset:mh_dst size:3ULL * 5120ULL * 2ULL];
            if (mtp_main_x_ready) {
                size_t mx_src = size_t(trunk_len + alt_idx) * 5120ULL * 2ULL;
                size_t mx_dst = size_t(leaf_depth) * 5120ULL * 2ULL;
                [blit copyFromBuffer:b_mtp_main_x sourceOffset:mx_src
                            toBuffer:b_mtp_main_x destinationOffset:mx_dst size:5120ULL * 2ULL];
            }
        }
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

void DS41Engine::draft_mtp(int32_t last_tok, uint32_t start_pos, uint32_t n_new_mh, uint32_t mh_base_pos,
                           int32_t* out_drafts, float* out_conf, double* gpu_ms_out,
                           uint32_t B_draft, bool use_shortlist,
                           int32_t* out_alt, float* out_alt_prob, float coupled_temp, float top_p, uint64_t rng) {
    @autoreleasepool {
        const uint32_t B = (B_draft == 11u) ? 11u : ((B_draft == 9u) ? 9u : ((B_draft == 7u) ? 7u : 5u));
        int32_t draft_in[11] = {last_tok, 128799, 128799, 128799, 128799, 128799, 128799, 128799, 128799, 128799, 128799};
        std::memcpy([b_tok_ids contents], draft_in, B * sizeof(int32_t));
        ((int32_t*)[b_argmax contents])[0] = last_tok;

        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        id<MTLBuffer> cur_h = b_h, nxt_h = b_h_tmp;
        id<MTLBuffer> cur_pre = b_pre, nxt_pre = b_pre_next;

        bool need_mh_proj = (n_new_mh > 0u && !mtp_main_x_ready);
        const uint32_t extra66=mtp_main_x_ready && discarded66<=3u &&
            n_new_mh+discarded66<=12u && start_pos<cfg.max_seq_len &&
            discarded66<cfg.max_seq_len-start_pos ? discarded66:0u;
        discarded66=0;
        const uint32_t pair107[2]={uint32_t(last_tok),uint32_t(wrong107)};
        wrong107=-1;
        const bool use107=extra66 && pair107[0]<129280u && pair107[1]<129280u &&
            pair107[0]!=pair107[1] && (true);
        if(use107){
            mtl.set_pso(enc,PSO_compare107);
            mtl.set_buf(enc,embed_w,0,0);mtl.set_buf(enc,head_w,0,1);
            mtl.set_buf(enc,mtp_markov_embed,0,2);mtl.set_buf(enc,mtp_markov_head,0,3);
            mtl.set_buf(enc,sim107,0,4);mtl.set_bytes(enc,pair107,sizeof(pair107),5);
            mtl.disp_tg(enc,MTLSizeMake(4,1,1),MTLSizeMake(256,1,1));
        }
        if(extra66){
            mtl.set_pso(enc,PSO_mark66);
            mtl.set_buf(enc,b_mtp_main_x,size_t(n_new_mh)*10240u,0);
            mtl.set_buf(enc,map66,0,1);mtl.set_buf(enc,input66,0,2);
            mtl.disp_th(enc,MTLSizeMake(1280,extra66,1),MTLSizeMake(128,1,1));
        }
        mtp_main_x_ready = false;
        // WAVE 0 (CONCURRENT): mtp_main_proj (-> b_sub_out) [skipped when pre-computed in forward()!] + embed_lookup_expand_hc
        if (need_mh_proj) {
            encode_fp8_linear(mtl, enc, b_main_hidden, mtp_main_proj, b_sub_out, n_new_mh, 0);
        }
        {
            NormParams P{B, 5120, 1e-20f};
            mtl.set_pso(enc, PSO_embed_lookup_expand_hc);
            mtl.set_buf(enc, b_tok_ids, 0, 0); mtl.set_buf(enc, embed_w, 0, 1);
            mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, cur_pre, 0, 3);
            mtl.set_bytes(enc, &P, sizeof(P), 4);
            mtl.disp_th(enc, MTLSizeMake(5120, B, 1), MTLSizeMake(256, 1, 1));
        }
        membar(mtl, enc);

        if(use107){
            mtl.set_pso(enc,PSO_bias107);
            mtl.set_buf(enc,sim107,0,0);mtl.set_buf(enc,map66,8192u*4u,1);
            mtl.set_buf(enc,offset107,0,2);mtl.set_bytes(enc,&extra66,4u,3);
            mtl.disp_th(enc,MTLSizeMake(6336u,1,1),MTLSizeMake(128,1,1));
        }
        // WAVE 1 (CONCURRENT): rmsnorm(b_sub_out -> b_mtp_main_x) + stage 0 hc_rms + hc_pre_rmsnorm
        if (need_mh_proj) {
            NormParams NP{n_new_mh, 5120, 1e-20f};
            mtl.set_pso(enc, PSO_rmsnorm_bf16);
            mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, mtp_main_norm, 0, 1);
            mtl.set_buf(enc, b_mtp_main_x, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
            mtl.disp_tg(enc, MTLSizeMake(n_new_mh, 1, 1), MTLSizeMake(256, 1, 1));
        }
        const int entry235=(draftQ235 && B<=7u && uint32_t(last_tok)<129280u) ?
            slots234[uint32_t(last_tok)]:-1;
        if(entry235<0){
        encode_hc_rms(mtl, enc, cur_h, b_inv_rms, B);
        {
            NormParams NP{B, 5120, 1e-20f};
            mtl.set_pso(enc, PSO_hc_pre_rmsnorm);
            mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
            [enc setBuffer:mtp_layers[0].attn_norm offset:0 atIndex:2]; mtl.set_buf(enc, b_x, 0, 3);
            mtl.set_bytes(enc, &NP, sizeof(NP), 4);
            mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
        }
        }
        membar(mtl, enc);

        for (int s = 0; s < 3; ++s) {
            const auto& L = mtp_layers[s];
            auto& C = mtp_kv_caches[s];

            // WAVE 2 (CONCURRENT): hc_attn_dots + L.wq_a + L.wkv(b_x -> b_kv) + L.wkv(b_mtp_main_x -> b_comp_kv_raw)
            const bool use235=(s==0 && entry235>=0);
            if(use235){
                // Masked positions all use the dedicated row at index zero.
                uint32_t rows234[12]={unsigned(entry235)};

            mtl.set_pso(enc,PSO_get234);
            mtl.set_buf(enc,draftMix235,0,0);
            mtl.set_buf(enc,b_kv,0,1);
            mtl.set_buf(enc,nxt_pre,0,2);mtl.set_buf(enc,b_post,0,3);mtl.set_buf(enc,b_comb,0,4);
            mtl.set_bytes(enc,rows234,sizeof(rows234),5);
            mtl.disp_tg(enc,MTLSizeMake(1,B,1),MTLSizeMake(64,1,1));

            WqbRopeParams WP{B,32768,1280,start_pos+1u,0u,1u};
            mtl.set_pso(enc,PSO_apply234);
            mtl.set_buf(enc,draftQ235,0,0);mtl.set_buf(enc,freqs_swa,0,1);mtl.set_buf(enc,b_q,0,2);
            mtl.set_bytes(enc,rows234,sizeof(rows234),3);mtl.set_bytes(enc,&WP,sizeof(WP),4);
            mtl.disp_th(enc,MTLSizeMake(16384,B,1),MTLSizeMake(128,1,1));
            }else{
            encode_hc_dots(mtl, enc, cur_h, L.hc_attn_fn, b_inv_rms, b_hc_mixes, B);
            encode_qkv(mtl,enc,b_x,L,b_qr,b_kv,B);
            }
            if(extra66)encode_fp8_linear(mtl,enc,input66,L.wkv,raw66,extra66);
            if (n_new_mh > 0u) {
                encode_fp8_linear(mtl, enc, b_mtp_main_x, L.wkv, b_comp_kv_raw, n_new_mh);
            }
            membar(mtl, enc);

            // WAVE 3 (CONCURRENT): hc_attn_sinkhorn + q_norm + kv_norm + seed win_kv
            if(!use235){
            encode_hc_sinkhorn(mtl, enc, b_hc_mixes, L.hc_attn_scale, L.hc_attn_base, nxt_pre, b_post, b_comb, B);
            {
                NormParams NP{B, 1280, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_qr, 0, 0); mtl.set_buf(enc, L.q_norm, 0, 1);
                mtl.set_buf(enc, b_qr_norm, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
            }
            }
            {
                NormParams NP{B, 512, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_kv, 0, 0); mtl.set_buf(enc, L.kv_norm, 0, 1);
                mtl.set_buf(enc, b_kv_norm, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
            }
            if(extra66){
                uint32_t pos66=start_pos+1u;
                mtl.set_pso(enc,PSO_aux66);
                mtl.set_buf(enc,raw66,0,0);mtl.set_buf(enc,L.kv_norm,0,1);
                mtl.set_buf(enc,freqs_swa,0,2);mtl.set_buf(enc,kv66,0,3);
                mtl.set_buf(enc,map66,(5120u+1024u*s)*4u,4);mtl.set_bytes(enc,&pos66,4,5);
                mtl.disp_tg(enc,MTLSizeMake(extra66,1,1),MTLSizeMake(128,1,1));
            }
            if (n_new_mh > 0u) {
                KvFusedParams KP{n_new_mh, mh_base_pos, 256, 0, 1e-20f};
                mtl.set_pso(enc, PSO_kv_norm_rope_win_write);
                mtl.set_buf(enc, b_comp_kv_raw, 0, 0); mtl.set_buf(enc, L.kv_norm, 0, 1);
                mtl.set_buf(enc, freqs_swa, 0, 2); mtl.set_buf(enc, b_latent, 0, 3);
                mtl.set_buf(enc, C.win_kv, 0, 4); mtl.set_bytes(enc, &KP, sizeof(KP), 5);
                mtl.set_buf(enc, b_dummy, 0, 6); mtl.set_buf(enc, b_dummy, 0, 7);
                mtl.disp_tg(enc, MTLSizeMake(n_new_mh, 1, 1), MTLSizeMake(128, 1, 1));
            }
            membar(mtl, enc);

            // WAVE 4 (CONCURRENT): fused wq_b_rope_v4_m{5,7} + rope_apply(b_kv_norm)
            if(use235){
                // Projection and position-specific rotation were issued above.
            }else if (B>=mtl.mma_from && L.wq_b.packed) {
                encode_packed(mtl,enc,b_qr_norm,L.wq_b,b_q,B,2,freqs_swa,start_pos+1u);
            } else if (!dense_apply(mtl,enc,b_qr_norm,L.wq_b,b_q,B,0u,freqs_swa,start_pos+1u)) {
                WqbRopeParams WP{B, L.wq_b.N, L.wq_b.K, start_pos + 1u};
                PsoId mwk = (B == 11u) ? PSO_wq_b_rope_v12_m11 : ((B == 9u) ? PSO_wq_b_rope_v12_m9 : ((B == 7u) ? PSO_wq_b_rope_v4_m7 : PSO_wq_b_rope_v4_m5));
                uint32_t mgx = (B <= 8u) ? ((L.wq_b.N + 3u) / 4u) : ((L.wq_b.N + 1u) / 2u);
                mtl.set_pso(enc, mwk);
                mtl.set_buf(enc, b_qr_norm, 0, 0); mtl.set_buf(enc, L.wq_b.w, 0, 1);
                mtl.set_buf(enc, L.wq_b.s, 0, 2); mtl.set_buf(enc, freqs_swa, 0, 3);
                mtl.set_buf(enc, b_q, 0, 4); mtl.set_bytes(enc, &WP, sizeof(WP), 5);
                mtl.disp_tg(enc, MTLSizeMake(mgx, 1, 1), MTLSizeMake(32, 1, 1));
            }
            {
                RopeParams RP{B, 1, 512, 64, start_pos + 1u, 0, 1};
                mtl.set_pso(enc, PSO_rope_apply);
                mtl.set_buf(enc, b_kv_norm, 0, 0); mtl.set_buf(enc, freqs_swa, 0, 1);
                mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                mtl.disp_th(enc, MTLSizeMake(32, 1, B), MTLSizeMake(32, 1, 1));
            }
            membar(mtl, enc);

            // WAVE 5: V10 fused dspark_attn_v3 (inline inverse RoPE!) -> wo_a -> wo_b -> fused hc_post_rms_pre_norm
            {
                AttnParams AP{B, 64, 512, 128, 0, 0, start_pos, 0, 0, 1.0f / std::sqrt(512.0f)};
                AP.stop_at=extra66;
                const bool split114=(true);
                mtl.set_pso(enc,split114 ? PSO_draft114_8_4_4_0 :
                            (extra66?PSO_dspark_aux66:PSO_dspark_attn_v3));
                if(split114 || extra66){
                    mtl.set_buf(enc,kv66,0,7);
                    if(use107)mtl.set_buf(enc,offset107,2112u*s*4u,8);
                    else mtl.set_buf(enc,map66,(8192u+2112u*s)*4u,8);
                }
                mtl.set_buf(enc, b_q, 0, 0); mtl.set_buf(enc, C.win_kv, 0, 1);
                mtl.set_buf(enc, b_kv_norm, 0, 2); mtl.set_buf(enc, L.attn_sink, 0, 3);
                mtl.set_buf(enc, freqs_swa, 0, 4); mtl.set_buf(enc, b_attn_o, 0, 5);
                mtl.set_bytes(enc, &AP, sizeof(AP), 6);
                if(split114)mtl.disp_tg(enc,MTLSizeMake(64,B,1),MTLSizeMake(256,1,1));
                else mtl.disp_tg(enc, MTLSizeMake(64, B, 1), MTLSizeMake(32, 1, 1));
                membar(mtl, enc);
            }
            encode_wo_a(mtl, enc, b_attn_o, L.wo_a, b_wo_a, B);
            membar(mtl, enc);
            encode_fp8_linear(mtl, enc, b_wo_a, L.wo_b, b_sub_out, B);
            membar(mtl, enc);
            {
                NormParams NP{B, 5120, 1e-20f};
                if(B<=12u){
                    encode_residual_strips(mtl,enc,cur_h,b_post,b_comb,nxt_pre,L.ffn_norm,
                                            nxt_h,b_inv_rms,b_x,b_attn_o,B,b_sub_out);
                }else{
                    mtl.set_pso(enc, PSO_hc_post_rms_pre_norm);
                    mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                    mtl.set_buf(enc, b_post, 0, 2); mtl.set_buf(enc, b_comb, 0, 3);
                    mtl.set_buf(enc, nxt_pre, 0, 4); mtl.set_buf(enc, L.ffn_norm, 0, 5);
                    mtl.set_buf(enc, nxt_h, 0, 6); mtl.set_buf(enc, b_inv_rms, 0, 7);
                    mtl.set_buf(enc, b_x, 0, 8); mtl.set_bytes(enc, &NP, sizeof(NP), 9);
                    mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
                }
                membar(mtl, enc);
            }
            std::swap(cur_h, nxt_h);
            std::swap(cur_pre, nxt_pre);

            // WAVE 6 (CONCURRENT): V10 MoE FFN (dedup_v4, deferred reduce!) overlapped with HC FFN dots + sinkhorn!
            encode_moe_ffn_concurrent(*this, enc, L, cur_h, nxt_pre, b_post, b_comb, b_x, b_sub_out, B, true, true);
            membar(mtl, enc);

            // WAVE 7: V10 MEGA-FUSED moe_reduce_hc_post_rms_pre_norm for next stage attn_norm (or mtp_out_norm)!
            {
                id<MTLBuffer> nxt_norm = (s < 2) ? mtp_layers[s + 1].attn_norm : mtp_out_norm;
                MoeHcFusedParams FP{B, 5120, L.topk_experts, 1e-20f};
                if(B<=12u){
                    encode_residual_strips(mtl,enc,cur_h,b_post,b_comb,nxt_pre,nxt_norm,
                                            nxt_h,b_inv_rms,b_x,b_attn_o,B,b_sh_out,b_moe_sorted_out,L.topk_experts);
                }else{
                    mtl.set_pso(enc,mtl.fast_rms && L.topk_experts==6 ? PSO_rs_fused_k6 :
                                    (mtl.fast_rms && L.topk_experts==3 ? PSO_rs_fused_k3 :
                                     PSO_moe_reduce_hc_post_rms_pre_norm));
                    mtl.set_buf(enc, b_moe_sorted_out, 0, 0); mtl.set_buf(enc, b_sh_out, 0, 1);
                    mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, b_post, 0, 3);
                    mtl.set_buf(enc, b_comb, 0, 4); mtl.set_buf(enc, nxt_pre, 0, 5);
                    mtl.set_buf(enc, nxt_norm, 0, 6); mtl.set_buf(enc, nxt_h, 0, 7);
                    mtl.set_buf(enc, b_inv_rms, 0, 8); mtl.set_buf(enc, b_x, 0, 9);
                    mtl.set_bytes(enc, &FP, sizeof(FP), 10);
                    mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
                }
                membar(mtl, enc);
            }
            std::swap(cur_h, nxt_h);
            std::swap(cur_pre, nxt_pre);
        }

        // V11 Single-CB LM head (Zero-Quantization auxiliary shortlist OR Full 129K!) + B=5/7 Markov + Conf!
        {
            const bool sl = (use_shortlist && shortlist_size > 0u && head_w_short != nil && mtp_markov_head_short != nil);
            const bool dynamic=sl && active_count>0u && active_count<shortlist_size;
            const uint32_t V_cur=dynamic?active_count:(sl?shortlist_size:129280u);
            id<MTLBuffer> remap=dynamic?b_active_map:(sl?b_short_map:b_argmax);
            id<MTLBuffer> cur_head = sl && !dynamic ? head_w_short : head_w;
            id<MTLBuffer> cur_mk_h = sl && !dynamic ? mtp_markov_head_short : mtp_markov_head;

            const uint32_t coarse=(use_head12 &&
                use_markov_table && draft_top3 && !dynamic && coupled_temp==0.f)?1536u:0u;
            GemmParams P{B,V_cur,coarse?coarse:5120u};
            PsoId mhk = (B == 11u) ? PSO_bf16_head_m11 : ((B == 9u) ? PSO_bf16_head_m9 : ((B == 7u) ? PSO_bf16_head_m7 : PSO_bf16_head_m5));
            if(dynamic) mhk=B==11?PSO_mapped_draft_11:(B==9?PSO_mapped_draft_9:(B==7?PSO_mapped_draft_7:PSO_mapped_draft_5));
            if(!dynamic && use_head12) {
                mhk=PsoId(PSO_head12_m1_g4+B-1u);
                mtl.set_buf(enc,head_main[int(sl)],0,4);
                mtl.set_buf(enc,head_side[int(sl)],0,5);
            }
            if(coarse)mhk=PsoId(PSO_subset37_m5+(B-5u)/2);
            mtl.set_pso(enc,mhk);
            if(dynamic) mtl.set_buf(enc,remap,0,4);
            mtl.set_buf(enc, b_x, 0, 0); mtl.set_buf(enc, cur_head, 0, 1);
            mtl.set_buf(enc, b_logits_mtp, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
            mtl.disp_tg(enc, MTLSizeMake((V_cur + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
            membar(mtl, enc);

            uint32_t n_tgs = (V_cur + 127u) / 128u;
            for (uint32_t step = 0; step < B; ++step) {
                MarkovStepParams MP{step,V_cur,dynamic?0u:256u};
                if (draft_top3 || (step == 0u && out_alt != nullptr) || coupled_temp > 1.e-4f) {
                    const bool cache_mk=use_markov_table && !dynamic && V_cur<=129280u;
                    const bool id123=coarse && cache_mk && (V_cur%128u==0u);
                    if(id123){
                        mtl.set_pso(enc,PSO_mark123_4_0);
                        mtl.set_buf(enc,b_x,0,10);
                        mtl.set_buf(enc,cur_head,0,11);
                    }else mtl.set_pso(enc,cache_mk?PSO_cached_markov_top3:PSO_markov_add_top3_tg_v15);
                    if(cache_mk){
                        mtl.set_buf(enc,b_markov_table,0,8);
                        mtl.set_buf(enc,b_markov_tags,0,9);
                    }
                    mtl.set_buf(enc, mtp_markov_embed, 0, 0);
                    mtl.set_buf(enc, cur_mk_h, 0, 1);
                    mtl.set_buf(enc, b_argmax, 0, 2);
                    mtl.set_buf(enc, b_logits_mtp, 0, 3);
                    mtl.set_buf(enc, b_tg_vals, 0, 4);
                    mtl.set_buf(enc, b_tg_idxs, 0, 5);
                    mtl.set_bytes(enc, &MP, sizeof(MP), 6);
                    mtl.set_buf(enc,remap,0,7);
                    mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                    membar(mtl, enc);

                    if(coarse && !id123) {
                        MarkovStepParams VP{step,n_tgs*3u,V_cur};
                        mtl.set_pso(enc,PSO_restore37);
                        mtl.set_buf(enc,b_x,0,0);mtl.set_buf(enc,cur_head,0,1);
                        mtl.set_buf(enc,b_argmax,0,2);mtl.set_buf(enc,b_markov_table,0,3);
                        mtl.set_buf(enc,b_tg_idxs,0,4);mtl.set_buf(enc,b_tg_vals,0,5);
                        mtl.set_bytes(enc,&VP,sizeof(VP),6);
                        mtl.disp_tg(enc,MTLSizeMake((VP.V+3)/4,1,1),MTLSizeMake(128,1,1));
                        membar(mtl,enc);
                    }
                    // Peek at a private copy of the target RNG stream. Only
                    // sample_logits advances the real stream, once per token.
                    MarkovStepParams RP{step,n_tgs*3u,uint32_t(sl?1u:0u),coupled_temp,top_p,float(next_uniform(rng))};
                    mtl.set_pso(enc,parallel_top3?PSO_reduce_top3_parallel:PSO_reduce_tg_top3_step_v15);
                    mtl.set_buf(enc, b_tg_vals, 0, 0);
                    mtl.set_buf(enc, b_tg_idxs, 0, 1);
                    mtl.set_buf(enc,remap,0,2);
                    mtl.set_buf(enc, b_argmax, 0, 3);
                    mtl.set_buf(enc, b_conf, 0, 4);
                    mtl.set_bytes(enc, &RP, sizeof(RP), 5);
                    mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    membar(mtl, enc);
                } else {
                    mtl.set_pso(enc, PSO_markov_add_argmax_tg_v10);
                    mtl.set_buf(enc, mtp_markov_embed, 0, 0);
                    mtl.set_buf(enc, cur_mk_h, 0, 1);
                    mtl.set_buf(enc, b_argmax, 0, 2);
                    mtl.set_buf(enc, b_logits_mtp, 0, 3);
                    mtl.set_buf(enc, b_tg_vals, 0, 4);
                    mtl.set_buf(enc, b_tg_idxs, 0, 5);
                    mtl.set_bytes(enc, &MP, sizeof(MP), 6);
                    mtl.set_buf(enc,remap,0,7);
                    mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                    membar(mtl, enc);

                    MarkovStepParams RP{step, n_tgs, 0};
                    if (sl) {
                        mtl.set_pso(enc, PSO_reduce_tg_argmax_step_mapped);
                        mtl.set_buf(enc, b_tg_vals, 0, 0);
                        mtl.set_buf(enc, b_tg_idxs, 0, 1);
                        mtl.set_buf(enc,remap,0,2);
                        mtl.set_buf(enc, b_argmax, 0, 3);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 4);
                    } else {
                        mtl.set_pso(enc, PSO_reduce_tg_argmax_step);
                        mtl.set_buf(enc, b_tg_vals, 0, 0);
                        mtl.set_buf(enc, b_tg_idxs, 0, 1);
                        mtl.set_buf(enc, b_argmax, 0, 2);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 3);
                    }
                    mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    membar(mtl, enc);
                }
            }
            if (mtp_conf_proj != nil) {
                mtl.set_pso(enc, PSO_dspark_confidence_n);
                mtl.set_buf(enc, cur_h, 0, 0);
                mtl.set_buf(enc, cur_pre, 0, 1);
                mtl.set_buf(enc, mtp_markov_embed, 0, 2);
                mtl.set_buf(enc, b_argmax, 0, 3);
                mtl.set_buf(enc, mtp_conf_proj, 0, 4);
                mtl.set_buf(enc, b_conf, 0, 5);
                mtl.set_bytes(enc, &B, sizeof(B), 6);
                mtl.disp_tg(enc, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
            }
        }
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

        const int32_t* res = (const int32_t*)[b_argmax contents];
        const float* cf = (const float*)[b_conf contents];
        for (uint32_t i = 0; i < B; ++i) {
            out_drafts[i] = res[i + 1u];
            if (out_conf) out_conf[i] = (mtp_conf_proj != nil) ? cf[i] : 0.9f;
        }
        if (out_alt) {
            out_alt[0] = res[16];
            out_alt[1] = res[17];
        }
        if (out_alt_prob) {
            out_alt_prob[0] = cf[17];
            out_alt_prob[1] = cf[18];
        }
        if (gpu_ms_out) *gpu_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}

// Recompute all logits, before advancing the RNG, if the upper and lower
// bounds on the omitted probability mass straddle the top-p cutoff.
bool DS41Engine::restore113(){
    if(!short113)return !failed113;
    GemmParams p{short113,129280u,5120u};
    auto cb=[mtl.queue commandBuffer];
    auto enc=[cb computeCommandEncoder];
    mtl.set_pso(enc,PsoId(PSO_head12_m1_g4+short113-1u));
    mtl.set_buf(enc,b_x,0,0);mtl.set_buf(enc,head_w,0,1);
    mtl.set_buf(enc,b_logits,0,2);mtl.set_bytes(enc,&p,sizeof(p),3);
    mtl.set_buf(enc,head_main[0],0,4);mtl.set_buf(enc,head_side[0],0,5);
    mtl.disp_tg(enc,MTLSizeMake(129280/4,1,1),MTLSizeMake(128,1,1));
    [enc endEncoding];[cb commit];[cb waitUntilCompleted];
    if(cb.status!=MTLCommandBufferStatusCompleted){
        std::fprintf(stderr,"Metal output projection failed. %s\n",cb.error.localizedDescription.UTF8String);
        failed113=true;
        short113=0;
        return false;
    }
    short113=0;
    return true;
}

int32_t DS41Engine::sample_logits(uint32_t slot, float temperature, float top_p, uint64_t& rng_state) {
    if (temperature <= 1e-4f) {
        return ((const int32_t*)[b_argmax contents])[slot];
    }
    const float* lg = ((const float*)[b_logits contents]) + size_t(slot) * 129280ULL;
    if(mtl.quick_sample) {
        const auto index=activeScores(slot);
        const auto best=index?static_cast<const int32_t*>(b_argmax.contents)[slot]:-1;
        const int32_t ret=sample_small_nucleus(lg,129280,temperature,top_p,rng_state,index,best);
        if(ret>=0)return ret;
    }
    if(short113 && !restore113())return -1;
    return sample_nucleus(lg,129280,temperature,top_p,rng_state);
}

static bool extract_img_prefix_sigs(const std::vector<ImageSpanSig>* img_sigs, uint32_t len,
                                    std::vector<ImageSpanSig>& out) {
    out.clear();
    if (!img_sigs || img_sigs->empty()) return true;
    for (const auto& sp : *img_sigs) {
        if (sp.start_pos >= len) continue;
        if (sp.start_pos + sp.n_tokens > len) return false; // boundary straddles an image span
        out.push_back(sp);
    }
    return true;
}

void DS41Engine::save_kv_snapshot(const std::vector<int32_t>& seq, uint32_t len, bool mtp_seeded, bool pinned,
                                  const std::vector<ImageSpanSig>* img_sigs, bool disk_ok, uint32_t lane_id) {
    if (gpu_context_failed) return;
    if (lane_id >= 2u || len == 0 || len > seq.size()) return;
    // A snapshot write copies from a lane's live buffers. Never touch a lane
    // while any lane's GPU work may still reference swapped sequence buffers.
    if (gpu_inflight_lanes.load(std::memory_order_acquire)) return;
    const bool lane_current = lane_id == current_lane_id;
    if (!lane_current && (spare.disabled || spare.kv.empty())) return;
    auto& lane_kv = lane_current ? kv_caches : spare.kv;
    auto& lane_mtp = lane_current ? mtp_kv_caches : spare.mtp;
    std::vector<ImageSpanSig> prefix_imgs;
    if (!extract_img_prefix_sigs(img_sigs, len, prefix_imgs)) return;
    @autoreleasepool {
        KVSnapshot snap;
        snap.tokens.assign(seq.begin(), seq.begin() + len);
        snap.img_sigs = std::move(prefix_imgs);
        snap.win_kv.resize(size_t(cfg.num_layers) * 256u * 512u);
        for (int i = 0; i < cfg.num_layers; ++i) {
            std::memcpy(snap.win_kv.data() + size_t(i) * 256u * 512u,
                        [lane_kv[i].win_kv contents], 256u * 512u * 2u);
        }
        snap.has_mtp_kv = (has_mtp && mtp_seeded);
        if (snap.has_mtp_kv) {
            snap.mtp_win_kv.resize(3u * 256u * 512u);
            for (int s = 0; s < 3; ++s) {
                std::memcpy(snap.mtp_win_kv.data() + size_t(s) * 256u * 512u,
                            [lane_mtp[s].win_kv contents], 256u * 512u * 2u);
            }
        }
        static const int r2_layers[3] = {2, 8, 14};
        for (int r = 0; r < 3; ++r) {
            if (r2_layers[r] < cfg.num_layers && lane_kv[r2_layers[r]].comp_kv_st) {
                std::memcpy(snap.r2_kv_st[r], [lane_kv[r2_layers[r]].comp_kv_st contents], 512u * 4u);
                std::memcpy(snap.r2_sc_st[r], [lane_kv[r2_layers[r]].comp_sc_st contents], 512u * 4u);
            }
        }
        // Full GPU-to-GPU blit of comp_kv + idx_k for all 4 KV source layers (survives interleaved requests!)
        static const int kv_src_layers[4] = {2, 8, 14, 20};
        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        bool did_blit = false;
        for (int s = 0; s < 4; ++s) {
            int l = kv_src_layers[s];
            if (l >= cfg.num_layers || !layers[l].is_kv_source) continue;
            uint32_t comp_len = len / layers[l].compress_ratio;
            if (comp_len == 0) continue;
            size_t kb = size_t(comp_len) * 512ULL * 2ULL;
            size_t ib = size_t(comp_len) * 128ULL * 2ULL;
            snap.comp_kv[s] = [mtl.device newBufferWithLength:kb options:MTLResourceStorageModePrivate];
            snap.idx_k[s]   = [mtl.device newBufferWithLength:ib options:MTLResourceStorageModePrivate];
            snap.comp_kv_bytes[s] = kb;
            snap.idx_k_bytes[s]   = ib;
            [blit copyFromBuffer:lane_kv[l].comp_kv sourceOffset:0 toBuffer:snap.comp_kv[s] destinationOffset:0 size:kb];
            [blit copyFromBuffer:lane_kv[l].idx_k   sourceOffset:0 toBuffer:snap.idx_k[s]   destinationOffset:0 size:ib];
            did_blit = true;
        }
        [blit endEncoding];
        if (did_blit) {
            [cb commit]; [cb waitUntilCompleted];
            if (!check_cb_done(cb, "snapshot blit")) return;
        }

        snap.pinned = pinned;
    snap.disk_ok = disk_ok;
        for (size_t idx = 0; idx < kv_snapshots.size(); ++idx) {
            if (kv_snapshots[idx].tokens.size() == snap.tokens.size() &&
                kv_snapshots[idx].tokens == snap.tokens &&
                kv_snapshots[idx].img_sigs == snap.img_sigs) {
                snap.pinned = snap.pinned || kv_snapshots[idx].pinned;
                snap.disk_path = kv_snapshots[idx].disk_path;
                snap.used = kv_snapshots[idx].used;
                kv_snapshots.erase(kv_snapshots.begin() + idx);
                break;
            }
        }
        snap.used = kv_now_s();
        kv_snapshots.push_back(std::move(snap));

        // Bound the hot snapshot pool by count and bytes, reserving pinned prefixes.
        auto snap_gpu_bytes = [](const KVSnapshot& s) -> size_t {
            size_t tot = 0;
            for (int k = 0; k < 4; ++k) tot += s.comp_kv_bytes[k] + s.idx_k_bytes[k];
            return tot;
        };
        constexpr size_t MAX_SLOTS = 32;
        constexpr size_t MAX_PINNED = 8;
        constexpr size_t MAX_GPU_BYTES = 36ULL << 30;

        size_t pinned_cnt = 0, total_gpu_bytes = 0;
        for (const auto& s : kv_snapshots) {
            if (s.pinned) ++pinned_cnt;
            total_gpu_bytes += snap_gpu_bytes(s);
        }
        while (pinned_cnt > MAX_PINNED) {
            bool erased = false;
            for (size_t idx = 0; idx + 1 < kv_snapshots.size(); ++idx) {
                if (kv_snapshots[idx].pinned) {
                    total_gpu_bytes -= snap_gpu_bytes(kv_snapshots[idx]);
                    kv_disk_spill(kv_snapshots[idx]);
                    kv_snapshots.erase(kv_snapshots.begin() + idx);
                    --pinned_cnt;
                    erased = true;
                    break;
                }
            }
            if (!erased) break;
        }
        while (kv_snapshots.size() > MAX_SLOTS || (total_gpu_bytes > MAX_GPU_BYTES && kv_snapshots.size() > 1)) {
            int victim = -1;
            for (size_t idx = 0; idx + 1 < kv_snapshots.size(); ++idx) {
                if (!kv_snapshots[idx].pinned) { victim = (int)idx; break; }
            }
            if (victim < 0) victim = 0;
            if (kv_snapshots[victim].pinned) --pinned_cnt;
            total_gpu_bytes -= snap_gpu_bytes(kv_snapshots[victim]);
            kv_disk_spill(kv_snapshots[victim]);
            kv_snapshots.erase(kv_snapshots.begin() + victim);
        }
    }
}

uint32_t DS41Engine::find_longest_common_prefix(const std::vector<int32_t>& prompt_ids, uint32_t max_len,
                                                const std::vector<ImageSpanSig>* img_sigs) const {
    uint32_t best = 0;
    uint32_t lim_p = std::min<uint32_t>(max_len, (uint32_t)prompt_ids.size());
    std::vector<ImageSpanSig> p_imgs;
    for (const auto& s : kv_snapshots) {
        uint32_t lim = std::min<uint32_t>(lim_p, (uint32_t)s.tokens.size());
        if (lim <= best) continue;
        uint32_t k = 0;
        while (k < lim && s.tokens[k] == prompt_ids[k]) ++k;
        if (k <= best) continue;
        if (img_sigs && !img_sigs->empty()) {
            // Clamp k so it never crosses a mismatched or straddling image span.
            uint32_t clamped = k;
            size_t si = 0;
            for (const auto& sp : *img_sigs) {
                if (sp.start_pos >= clamped) break;
                if (sp.start_pos + sp.n_tokens > clamped) { clamped = sp.start_pos; break; }
                if (si >= s.img_sigs.size() || !(s.img_sigs[si] == sp)) { clamped = sp.start_pos; break; }
                ++si;
            }
            if (si < s.img_sigs.size() && s.img_sigs[si].start_pos < clamped) {
                clamped = s.img_sigs[si].start_pos;
            }
            k = clamped;
        } else if (!s.img_sigs.empty()) {
            if (s.img_sigs[0].start_pos < k) k = s.img_sigs[0].start_pos;
        }
        if (k > best) best = k;
    }
    (void)p_imgs;
    return best;
}

uint32_t DS41Engine::restore_best_prefix(const std::vector<int32_t>& prompt_ids, bool& out_mtp_seeded, bool need_mtp,
                                         const std::vector<ImageSpanSig>* img_sigs, uint32_t lane_id) {
    out_mtp_seeded = false;
    if (gpu_context_failed) return 0;
    if (lane_id >= 2u || gpu_inflight_lanes.load(std::memory_order_acquire)) return 0;
    const bool lane_current = lane_id == current_lane_id;
    if (!lane_current && (spare.disabled || spare.kv.empty())) return 0;
    auto& lane_kv = lane_current ? kv_caches : spare.kv;
    auto& lane_mtp = lane_current ? mtp_kv_caches : spare.mtp;
    int best_idx = -1;
    uint32_t best_len = 0;
    set_lane_disk_last(lane_id, 0);
    std::vector<ImageSpanSig> prefix_imgs;
    for (int idx = 0; idx < (int)kv_snapshots.size(); ++idx) {
        const auto& s = kv_snapshots[idx];
        uint32_t L = (uint32_t)s.tokens.size();
        if (L == 0 || L >= prompt_ids.size() || L <= best_len) continue;
        // Encoder-only snapshots supply all target KV but need a fresh MTP window.
        if (need_mtp && !s.has_mtp_kv && prompt_ids.size()-L < 129u) continue;
        if (std::memcmp(s.tokens.data(), prompt_ids.data(), L * sizeof(int32_t)) != 0) continue;
        if (!extract_img_prefix_sigs(img_sigs, L, prefix_imgs)) continue;
        if (prefix_imgs != s.img_sigs) continue;
        best_idx = idx;
        best_len = L;
    }
    // A file on disk may hold a longer prefix than memory does. The loaded
    // snapshot joins the pool and takes the same restore path as any other.
    auto try_disk = [&](uint32_t min_len) -> bool {
        // Do not keep an index into a vector that a concurrent writer can
        // compact. Retain the matched identity until verification is complete.
        KvDiskEntry match;
        if (prompt_ids.empty()) return false;
        uint32_t max_len = uint32_t(prompt_ids.size()-1);
        if (img_sigs) for (const auto& img : *img_sigs) max_len = std::min(max_len, img.start_pos);
        if (!kv_disk_find(prompt_ids, min_len, max_len, need_mtp, match)) return false;
        KVSnapshot loaded;
        KvReadFailure failure;
        if (!kv_disk_load(match, loaded, failure, lane_id)) {
            set_lane_disk_last(lane_id, 0);
            if (failure.code != KvReadFailure::None) kv_disk_drop(match, failure);
            return false;
        }
        const uint32_t L = (uint32_t)loaded.tokens.size();
        if (L < min_len || L > max_len || L >= prompt_ids.size() ||
            !std::equal(loaded.tokens.begin(), loaded.tokens.end(), prompt_ids.begin()) ||
            (need_mtp && !loaded.has_mtp_kv && prompt_ids.size() - L < 129u) ||
            !extract_img_prefix_sigs(img_sigs, L, prefix_imgs) || prefix_imgs != loaded.img_sigs) {
            set_lane_disk_last(lane_id, 0);
            return false;
        }
        kv_snapshots.push_back(std::move(loaded));
        kv_snapshots.back().used = kv_now_s();
        best_idx = (int)kv_snapshots.size() - 1;
        best_len = L;
        return true;
    };
    if (best_idx < 0) {
        if (!try_disk(1u)) {
            if (lane_current) reset_kv();
            else reset_lane(lane_id);
            return 0;
        }
    } else {
        try_disk(best_len + 1u);
    }
    @autoreleasepool {
        // Move matched snapshot to MRU tail
        if (best_idx + 1 < (int)kv_snapshots.size()) {
            KVSnapshot tmp = std::move(kv_snapshots[best_idx]);
            kv_snapshots.erase(kv_snapshots.begin() + best_idx);
            kv_snapshots.push_back(std::move(tmp));
            best_idx = (int)kv_snapshots.size() - 1;
        }
        kv_snapshots[size_t(best_idx)].used = kv_now_s();
        const auto& snap = kv_snapshots[best_idx];
        for (int i = 0; i < cfg.num_layers; ++i) {
            std::memcpy([lane_kv[i].win_kv contents],
                        snap.win_kv.data() + size_t(i) * 256u * 512u, 256u * 512u * 2u);
        }
        if (snap.has_mtp_kv && has_mtp) {
            for (int s = 0; s < 3; ++s) {
                std::memcpy([lane_mtp[s].win_kv contents],
                            snap.mtp_win_kv.data() + size_t(s) * 256u * 512u, 256u * 512u * 2u);
            }
            out_mtp_seeded = true;
        }
        static const int r2_layers[3] = {2, 8, 14};
        for (int r = 0; r < 3; ++r) {
            if (r2_layers[r] < cfg.num_layers && lane_kv[r2_layers[r]].comp_kv_st) {
                std::memcpy([lane_kv[r2_layers[r]].comp_kv_st contents], snap.r2_kv_st[r], 512u * 4u);
                std::memcpy([lane_kv[r2_layers[r]].comp_sc_st contents], snap.r2_sc_st[r], 512u * 4u);
            }
        }
        static const int kv_src_layers[4] = {2, 8, 14, 20};
        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        bool did_blit = false;
        for (int s = 0; s < 4; ++s) {
            int l = kv_src_layers[s];
            if (l >= cfg.num_layers || !layers[l].is_kv_source) continue;
            if (snap.comp_kv[s] != nil && snap.comp_kv_bytes[s] > 0) {
                [blit copyFromBuffer:snap.comp_kv[s] sourceOffset:0 toBuffer:lane_kv[l].comp_kv destinationOffset:0 size:snap.comp_kv_bytes[s]];
                [blit copyFromBuffer:snap.idx_k[s]   sourceOffset:0 toBuffer:lane_kv[l].idx_k   destinationOffset:0 size:snap.idx_k_bytes[s]];
                did_blit = true;
            }
        }
        [blit endEncoding];
        if (did_blit) {
            [cb commit]; [cb waitUntilCompleted];
            if (!check_cb_done(cb, "restore blit")) return 0;
        }

        if (lane_current) {
            live_tokens = snap.tokens;
            wait_engram_prefetch();
            engram.reset();
            engram.update_tokens(snap.tokens.data(), best_len, 0);
        } else {
            spare.live = snap.tokens;
            wait_engram_prefetch();
            engram.seq_cache.swap(spare.seq);
            engram.reset();
            engram.update_tokens(snap.tokens.data(), best_len, 0);
            engram.seq_cache.swap(spare.seq);
            spare.projected = false;
            spare.active_count = 0;
            spare.discarded = 0;
            spare.wrong = -1;
        }
        return best_len;
    }
}
void DS41Engine::kv_disk_scan_dir(const std::string& dir, bool cold) {
    DIR* d = ::opendir(dir.c_str());
    if (!d) return;
    size_t kept = 0, skipped = 0;
    uint64_t bytes = 0;
    while (struct dirent* ent = ::readdir(d)) {
        const std::string name = ent->d_name;
        if (name.size() < 4 || name.compare(name.size() - 3, 3, ".kv") != 0) continue;
        const std::string path = dir + "/" + name;
        int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
        struct stat st;
        KvFileHeader h;
        bool ok = fd >= 0 && ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
                  st.st_nlink == 1 && kv_read_full(fd, &h, sizeof(h));
        bool readable = ok;
        bool foreign = ok && std::memcmp(h.magic, "DSKV0001", 8) == 0 && !kv_fingerprint_ok(h, kv_fingerprint);
        if (foreign) ok = false;
        if (ok) ok = kv_header_ok(h, kv_fingerprint, cfg.num_layers, cfg.max_seq_len, kv_window_tokens) && uint64_t(st.st_size) == kv_file_bytes(h, cfg.num_layers);
        if (ok) {
            std::vector<int32_t> tokens(h.n_tokens);
            readable = kv_read_full(fd, tokens.data(), size_t(h.n_tokens) * 4u);
            struct stat after {};
            ok = readable && kv_tokens_hash(tokens) == h.tokens_hash &&
                 ::lstat(path.c_str(), &after) == 0 && kv_same_file(st, after);
            if (ok && !foreign) {
                KvDiskEntry e;
                e.tokens = std::move(tokens);
                e.has_mtp_kv = h.has_mtp_kv != 0u;
                e.cold = cold;
                e.path = path;
                e.device = st.st_dev;
                e.inode = st.st_ino;
                e.bytes = uint64_t(st.st_size);
                e.used = uint64_t(st.st_mtime);
                e.pinned = (h.flags & 1u) != 0u;
                bytes += e.bytes;
                kv_disk_index.push_back(std::move(e));
                ++kept;
            }
        }
        if (!ok) {
            ++skipped;
            // A file that was read but fails validation can never be used by this
            // engine and is removed. A file another build wrote is kept: that build
            // may still be the one that runs after the next restart. One that could
            // not be read at all is left alone.
            struct stat current {};
            if (foreign)
                std::printf("[kv-disk] ignored, kept for its build: %s file %s\n", cold ? "cold" : "warm", name.c_str());
            else if (readable && ::lstat(path.c_str(), &current) == 0 && kv_same_file(st, current) && ::unlink(path.c_str()) == 0)
                std::printf("[kv-disk] ignored and removed %s file: %s\n", cold ? "cold" : "warm", name.c_str());
            else
                std::printf("[kv-disk] ignored %s file: %s\n", cold ? "cold" : "warm", name.c_str());
        }
        if (fd >= 0) ::close(fd);
    }
    ::closedir(d);
    std::printf("[kv-disk] scanned %s dir %s: kept %zu, ignored %zu, %.2f GiB\n", cold ? "cold" : "warm", dir.c_str(), kept, skipped,
                double(bytes) / 1073741824.0);
}

void DS41Engine::kv_disk_init() {
    kv_disk_last = 0;
    spare.disk_tokens = 0;
    if (kv_disk_queue == nil) kv_disk_queue = [mtl.device newCommandQueue];
    if (cfg.kv_warm_dir.empty()) return;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // tier lines must reach the log file at once, in order
    if (!kv_make_dirs(cfg.kv_warm_dir)) {
        std::printf("[kv-disk] warm dir unavailable, tiers off: %s\n", cfg.kv_warm_dir.c_str());
        return;
    }
    static const int kv_src_layers[4] = {2, 8, 14, 20};
    for (const auto& c : kv_caches)
        if (c.win_kv) {
            kv_window_tokens = uint32_t([c.win_kv length] / 1024u);
            break;
        }
    std::string layout = "DSKV1|" + std::to_string(cfg.num_layers);
    for (int s = 0; s < 4; ++s)
        layout += "|" + std::to_string(kv_src_layers[s]) + ":" + std::to_string(layers[size_t(kv_src_layers[s])].compress_ratio);
    layout += "|512|128|" + std::to_string(kv_window_tokens);
    // Identity of what produced the KV: the layout, then the tokenizer, the engram tables
    // and whatever config files the model directory carries. A missing file is a dash.
    std::string fp_in = layout;
    for (const char* kv_name : {"/tokenizer.bin", "/engram_tables.bin", "/config.json", "/tokenizer_config.json"}) {
        const std::string d = kv_digest_file(cfg.model_dir + kv_name);
        fp_in += std::string("|") + (d.empty() ? std::string("-") : d);
    }
    // The weights: every shard's size and safetensors header (tensor names, shapes,
    // dtypes). A content change that keeps size and shape is not detected.
    {
        std::vector<std::string> shards;
        if (DIR* wd = ::opendir(cfg.model_dir.c_str())) {
            while (struct dirent* ent = ::readdir(wd)) {
                const std::string n = ent->d_name;
                if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) shards.push_back(n);
            }
            ::closedir(wd);
        }
        std::sort(shards.begin(), shards.end());
        fp_in += "|" + std::to_string(shards.size());
        for (const std::string& n : shards) {
            struct stat st {};
            uint64_t len = 0;
            std::string header;
            const int fd = ::open((cfg.model_dir + "/" + n).c_str(), O_RDONLY);
            if (fd >= 0 && ::fstat(fd, &st) == 0 && kv_read_full(fd, &len, 8) && len > 0 && len < (64u << 20)) {
                header.resize(size_t(len));
                if (!kv_read_full(fd, header.data(), header.size())) header.clear();
            }
            if (fd >= 0) ::close(fd);
            fp_in += "|" + n + ":" + std::to_string(st.st_size) + ":" +
                     (header.empty() ? std::string("-") : kv_digest_bytes(header.data(), header.size()));
        }
    }
    kv_fingerprint = kv_digest_bytes(fp_in.data(), fp_in.size());
    kv_disk_on = true;
    kv_clean_tmp(cfg.kv_warm_dir);
    kv_disk_scan_dir(cfg.kv_warm_dir, false);
    if (!cfg.kv_cold_dir.empty()) {
        if (kv_make_dirs(cfg.kv_cold_dir)) {
            kv_clean_tmp(cfg.kv_cold_dir);
            kv_disk_scan_dir(cfg.kv_cold_dir, true);
        } else std::printf("[kv-disk] cold dir unavailable, cold tier off: %s\n", cfg.kv_cold_dir.c_str());
    }
    kv_disk_enforce();
    std::printf("[kv-disk] tiers on: warm %s (cap %.2f GiB), cold %s (cap %.2f GiB), cold after %u s, large entries to cold from %llu MiB\n", cfg.kv_warm_dir.c_str(),
                double(cfg.kv_warm_bytes) / 1073741824.0, cfg.kv_cold_dir.empty() ? "off" : cfg.kv_cold_dir.c_str(),
                double(cfg.kv_cold_bytes) / 1073741824.0, cfg.kv_cold_after_s, (unsigned long long)(cfg.kv_cold_direct_bytes >> 20));
}

id<MTLBuffer> DS41Engine::kv_disk_serialize(const KVSnapshot& snap) const {
    static const int kv_src_layers[4] = {2, 8, 14, 20};
    if (snap.tokens.empty() || snap.tokens.size() >= cfg.max_seq_len ||
        layers.size() <= 20 || kv_fingerprint.size() != 64 || !kv_disk_queue) return nil;
    const uint32_t n = (uint32_t)snap.tokens.size();
    KvFileHeader h;
    std::memset(&h, 0, sizeof(h));
    std::memcpy(h.magic, "DSKV0001", 8);
    h.version = 2u;
    h.num_layers = (uint32_t)cfg.num_layers;
    h.n_tokens = n;
    h.has_mtp_kv = snap.has_mtp_kv ? 1u : 0u;
    h.flags = snap.pinned ? 1u : 0u;
    size_t gpu = 0;
    for (int s = 0; s < 4; ++s) {
        h.kv_src[s] = (uint32_t)kv_src_layers[s];
        h.compress[s] = (uint32_t)layers[size_t(kv_src_layers[s])].compress_ratio;
        h.comp_bytes[s] = snap.comp_kv_bytes[s];
        h.idx_bytes[s] = snap.idx_k_bytes[s];
        gpu += snap.comp_kv_bytes[s] + snap.idx_k_bytes[s];
    }
    h.tokens_hash = kv_tokens_hash(snap.tokens);
    std::memcpy(h.fingerprint, kv_fingerprint.c_str(), 64);
    h.window_tokens = kv_window_tokens;
    const size_t win = size_t(cfg.num_layers) * size_t(kv_window_tokens) * 512u * 2u;
    const size_t mwin = snap.has_mtp_kv ? size_t(3) * size_t(kv_window_tokens) * 512u * 2u : 0u;
    if (!kv_header_ok(h, kv_fingerprint, cfg.num_layers, cfg.max_seq_len, kv_window_tokens) ||
        snap.win_kv.size() * 2u != win || gpu == 0 ||
        (mwin && snap.mtp_win_kv.size() * 2u != mwin)) return nil;
    for (int s = 0; s < 4; ++s)
        if (snap.comp_kv[s].length < h.comp_bytes[s] || snap.idx_k[s].length < h.idx_bytes[s]) return nil;
    // Write the wire image once. The CPU owns the header and sliding
    // windows, the blit owns the disjoint tail, and the writer retains
    // this shared buffer until publication. The v2 layout is unchanged.
    const size_t bytes = kv_file_bytes(h, cfg.num_layers);
    id<MTLBuffer> stage = [mtl.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    auto* out = static_cast<uint8_t*>(stage.contents);
    if (!out || stage.length != bytes) return nil;
    size_t o = 0;
    std::memcpy(out + o, &h, sizeof(h));
    o += sizeof(h);
    std::memcpy(out + o, snap.tokens.data(), size_t(n) * 4u);
    o += size_t(n) * 4u;
    std::memcpy(out + o, snap.win_kv.data(), win);
    o += win;
    if (mwin) {
        std::memcpy(out + o, snap.mtp_win_kv.data(), mwin);
        o += mwin;
    }
    std::memcpy(out + o, snap.r2_kv_st, sizeof(snap.r2_kv_st));
    o += sizeof(snap.r2_kv_st);
    std::memcpy(out + o, snap.r2_sc_st, sizeof(snap.r2_sc_st));
    o += sizeof(snap.r2_sc_st);
    @autoreleasepool {
        if ((o % 4u) || o + gpu != bytes) return nil;
        id<MTLCommandBuffer> cb = [kv_disk_queue commandBuffer];   // own queue: the copy must not wait for inference work
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        if (!cb || !bl) return nil;
        size_t off = o;
        for (int s = 0; s < 4; ++s) {
            if (snap.comp_kv_bytes[s]) {
                [bl copyFromBuffer:snap.comp_kv[s] sourceOffset:0 toBuffer:stage destinationOffset:off size:snap.comp_kv_bytes[s]];
                off += snap.comp_kv_bytes[s];
            }
            if (snap.idx_k_bytes[s]) {
                [bl copyFromBuffer:snap.idx_k[s] sourceOffset:0 toBuffer:stage destinationOffset:off size:snap.idx_k_bytes[s]];
                off += snap.idx_k_bytes[s];
            }
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || off != bytes) return nil;
    }
    return stage;
}

bool DS41Engine::kv_disk_store(KVSnapshot& snap, bool wait, uint32_t lane_id) {
    // Disk entries are token-keyed and shared across lanes (pinned prefixes
    // stay shared). The explicit lane id validates the lane namespace; it
    // never mutates the other lane's live KV.
    if (lane_id >= 2u || !kv_disk_on || snap.tokens.empty() || !snap.img_sigs.empty()) return false;
    if (uint64_t(snap.tokens.size()) >= cfg.max_seq_len) return false;
    if (!snap.disk_path.empty()) return true;
    const std::string name = kv_hex(kv_tokens_hash(snap.tokens)) + "-" + std::to_string(snap.tokens.size()) + ".kv";
    const bool to_cold = !cfg.kv_cold_dir.empty() && uint64_t(snap.tokens.size()) * 3200u + (16u << 20) >= cfg.kv_cold_direct_bytes;
    const std::string final_path = (to_cold ? cfg.kv_cold_dir : cfg.kv_warm_dir) + "/" + name;
    struct statvfs vf;
    const uint64_t estimate = uint64_t(snap.tokens.size()) * 3200u + (16u << 20);
    if (::statvfs(to_cold ? cfg.kv_cold_dir.c_str() : cfg.kv_warm_dir.c_str(), &vf) == 0 && uint64_t(vf.f_bavail) * uint64_t(vf.f_frsize) < (2ULL << 30) + estimate) {
        std::printf("[kv-disk] %s volume low on space, entry of %zu tokens not written\n", to_cold ? "cold" : "warm", snap.tokens.size());
        return false;
    }
    {
        std::unique_lock<std::mutex> lk(kv_disk_mu);
        for (const auto& e : kv_disk_index)
            if (e.tokens == snap.tokens) {
                snap.disk_path = e.path;
                return true;
            }
        auto [pending, added] = kv_disk_pending.try_emplace(final_path, snap.tokens);
        if (!added) {
            if (pending->second != snap.tokens) return false;
            snap.disk_path = final_path;
            if (!wait) return true;
            while (kv_disk_pending.find(final_path) != kv_disk_pending.end())
                kv_disk_pending_cv.wait(lk);
            for (const auto& e : kv_disk_index)
                if (e.path == final_path) return true;
            snap.disk_path.clear();
            return false;
        }
    }
    struct stat occupied {};
    if (::lstat(final_path.c_str(), &occupied) == 0 || errno != ENOENT) {
        std::lock_guard<std::mutex> lk(kv_disk_mu);
        kv_disk_pending.erase(final_path);
        kv_disk_pending_cv.notify_all();
        return false;
    }
    id<MTLBuffer> payload = kv_disk_serialize(snap);
    if (!payload) {
        std::lock_guard<std::mutex> lk(kv_disk_mu);
        kv_disk_pending.erase(final_path);
        kv_disk_pending_cv.notify_all();
        std::printf("[kv-disk] could not serialise an entry of %zu tokens\n", snap.tokens.size());
        return false;
    }
    const uint64_t bytes = payload.length, now = kv_now_s();
    const uint64_t used = snap.used ? snap.used : now;
    const bool mtp = snap.has_mtp_kv;
    const bool pinned = snap.pinned;
    auto body = [payload, final_path, used, bytes](struct stat& published) -> bool {
        const auto* data = static_cast<const uint8_t*>(payload.contents);
        std::string tmp = final_path + ".XXXXXX.tmp";
        int fd = ::mkstemps(tmp.data(), 4);
        if (fd < 0) return false;
        size_t done = 0;
        while (done < bytes) {
            ssize_t w = ::write(fd, data + done, bytes - done);
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                ::close(fd);
                ::unlink(tmp.c_str());
                return false;
            }
            done += size_t(w);
        }
        const struct timespec ts[2] = {{(time_t)used, 0}, {(time_t)used, 0}};
        struct stat staged {};
        const bool ok = ::futimens(fd, ts) == 0 && ::fstat(fd, &staged) == 0 &&
                        uint64_t(staged.st_size) == bytes;
        if (::close(fd) != 0 || !ok || ::renamex_np(tmp.c_str(), final_path.c_str(), RENAME_EXCL) != 0) {
            ::unlink(tmp.c_str());
            return false;
        }
        return kv_published(final_path, staged, published);
    };
    auto finish = [this, tokens = snap.tokens, mtp, pinned, final_path, bytes, used, to_cold]
                  (bool ok, const struct stat& published) {
        {
            std::lock_guard<std::mutex> lk(kv_disk_mu);
            kv_disk_pending.erase(final_path);
            kv_disk_pending_cv.notify_all();
            if (!ok) {
                std::printf("[kv-disk] write failed: %s\n", kv_basename(final_path).c_str());
                return false;
            }
            bool known = false;
            for (const auto& e : kv_disk_index)
                if (e.path == final_path) known = true;
            if (!known) {
                KvDiskEntry e;
                e.tokens = tokens;
                e.has_mtp_kv = mtp;
                e.cold = to_cold;
                e.pinned = pinned;
                e.path = final_path;
                e.device = published.st_dev;
                e.inode = published.st_ino;
                e.bytes = bytes;
                e.used = used;
                kv_disk_index.push_back(std::move(e));
            }
            std::printf("[kv-disk] stored %zu tokens, %.1f MiB%s: %s\n", tokens.size(), double(bytes) / 1048576.0, to_cold ? " to cold" : "", kv_basename(final_path).c_str());
        }
        kv_disk_enforce();
        return true;
    };
    snap.disk_path = final_path;
    if (wait) {
        std::lock_guard<std::mutex> w(kv_disk_write_mu);
        struct stat published {};
        bool ok = finish(body(published), published);
        if (!ok) snap.disk_path.clear();
        return ok;
    } else {
        ++kv_disk_inflight;
        std::thread([this, body = std::move(body), finish = std::move(finish)]() mutable {
            @autoreleasepool {
                std::lock_guard<std::mutex> w(this->kv_disk_write_mu);
                struct stat published {};
                finish(body(published), published);
            }
            --this->kv_disk_inflight;
        }).detach();
    }
    return true;
}

bool DS41Engine::kv_disk_load(const KvDiskEntry& e, KVSnapshot& snap, KvReadFailure& failure, uint32_t lane_id) {
    failure = {};
    if (lane_id >= 2u) { failure.code = KvReadFailure::Invalid; return false; }
    set_lane_disk_last(lane_id, 0);
    const int fd = ::open(e.path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        if (errno == ENOENT) failure.code = KvReadFailure::Missing;
        return false;
    }
    struct CloseFile { int fd; ~CloseFile() { ::close(fd); } } file{fd};
    auto& st = failure.file;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) return false;
    if (st.st_dev != e.device || st.st_ino != e.inode || st.st_nlink != 1) {
        failure.code = KvReadFailure::Replaced;
        return false;
    }
    KvFileHeader h;
    if (uint64_t(st.st_size) < sizeof(h)) {
        failure.code = KvReadFailure::Invalid;
        return false;
    }
    // Never delete a foreign file or discard a snapshot on a transient I/O error.
    if (!kv_read_full(fd, &h, sizeof(h))) return false;
    if (std::memcmp(h.magic, "DSKV0001", 8) == 0 && !kv_fingerprint_ok(h, kv_fingerprint)) {
        failure.code = KvReadFailure::Foreign;
        return false;
    }
    if (!kv_header_ok(h, kv_fingerprint, cfg.num_layers, cfg.max_seq_len, kv_window_tokens) ||
        kv_file_bytes(h, cfg.num_layers) != uint64_t(st.st_size)) {
        failure.code = KvReadFailure::Invalid;
        return false;
    }
    if (uint64_t(st.st_size) != e.bytes || h.n_tokens != e.tokens.size() ||
        bool(h.has_mtp_kv) != e.has_mtp_kv || bool(h.flags & 1u) != e.pinned) {
        failure.code = KvReadFailure::Replaced;
        return false;
    }
    // Read into a private, provisional snapshot. A failed read cannot
    // disturb the caller or the active context. In particular avoid a
    // second, potentially 800 MiB, copy of the compressed KV and index.
    KVSnapshot loaded{};
    size_t o = sizeof(h);
    const auto read_part = [&](void* dst, size_t bytes) {
        if (!dst || bytes > e.bytes - o || !kv_read_full(fd, dst, bytes)) return false;
        o += bytes;
        return true;
    };
    loaded.tokens.resize(h.n_tokens);
    if (!read_part(loaded.tokens.data(), size_t(h.n_tokens) * 4u)) return false;
    if (kv_tokens_hash(loaded.tokens) != h.tokens_hash) {
        failure.code = KvReadFailure::Invalid;
        return false;
    }
    if (loaded.tokens != e.tokens) {
        failure.code = KvReadFailure::Replaced;
        return false;
    }
    loaded.win_kv.resize(size_t(cfg.num_layers) * size_t(h.window_tokens) * 512u);
    if (!read_part(loaded.win_kv.data(), loaded.win_kv.size() * 2u)) return false;
    loaded.has_mtp_kv = h.has_mtp_kv != 0u;
    if (loaded.has_mtp_kv) {
        loaded.mtp_win_kv.resize(size_t(3) * size_t(h.window_tokens) * 512u);
        if (!read_part(loaded.mtp_win_kv.data(), loaded.mtp_win_kv.size() * 2u)) return false;
    }
    if (!read_part(loaded.r2_kv_st, sizeof(loaded.r2_kv_st)) ||
        !read_part(loaded.r2_sc_st, sizeof(loaded.r2_sc_st))) return false;
    @autoreleasepool {
        for (int s = 0; s < 4; ++s) {
            loaded.comp_kv_bytes[s] = size_t(h.comp_bytes[s]);
            loaded.idx_k_bytes[s] = size_t(h.idx_bytes[s]);
            if (loaded.comp_kv_bytes[s]) {
                loaded.comp_kv[s] = [mtl.device newBufferWithLength:loaded.comp_kv_bytes[s] options:MTLResourceStorageModeShared];
                if (!read_part(loaded.comp_kv[s].contents, loaded.comp_kv_bytes[s])) return false;
            }
            if (loaded.idx_k_bytes[s]) {
                loaded.idx_k[s] = [mtl.device newBufferWithLength:loaded.idx_k_bytes[s] options:MTLResourceStorageModeShared];
                if (!read_part(loaded.idx_k[s].contents, loaded.idx_k_bytes[s])) return false;
            }
        }
    }
    struct stat after {};
    if (o != e.bytes || ::fstat(fd, &after) != 0 || !kv_same_file(st, after)) return false;
    snap = std::move(loaded);
    snap.pinned = e.pinned;
    snap.disk_path = e.path;
    snap.used = kv_now_s();
    set_lane_disk_last(lane_id, h.n_tokens);
    ::futimens(fd, nullptr);
    {
        std::lock_guard<std::mutex> lk(kv_disk_mu);
        for (auto& entry : kv_disk_index)
            if (entry.path == e.path && entry.device == e.device && entry.inode == e.inode &&
                entry.tokens == e.tokens) {
                entry.used = snap.used;
                break;
            }
    }
    std::printf("[kv-disk] loaded %u tokens, %.1f MiB from %s: %s\n", h.n_tokens, double(e.bytes) / 1048576.0,
                e.cold ? "cold" : "warm", kv_basename(e.path).c_str());
    // A used cold entry goes back to the warm tier on the writer thread, not on the request path.
    // Large entries stay on the cold tier: copying them back costs more than the rare restore saves.
    if (e.cold && e.bytes < cfg.kv_cold_direct_bytes) kv_disk_promote_async(e.path);
    return true;
}

bool DS41Engine::kv_disk_find(const std::vector<int32_t>& prompt_ids, uint32_t min_len,
                              uint32_t max_len, bool need_mtp, KvDiskEntry& match) {
    if (!kv_disk_on || !min_len || min_len > max_len) return false;
    std::lock_guard<std::mutex> lk(kv_disk_mu);
    const KvDiskEntry* best = nullptr;
    for (const auto& e : kv_disk_index) {
        const size_t n = e.tokens.size();
        if (n < min_len || n > max_len || n >= prompt_ids.size() || e.moving ||
            (best && n <= best->tokens.size())) continue;
        if (need_mtp && !e.has_mtp_kv && prompt_ids.size()-n < 129u) continue;
        if (std::equal(e.tokens.begin(), e.tokens.end(), prompt_ids.begin())) best = &e;
    }
    if (!best) return false;
    match = *best;
    return true;
}

void DS41Engine::kv_disk_enforce() {
    if (!kv_disk_on) return;
    std::vector<KvMove> moves;
    std::vector<KvErase> erases;
    {
        std::lock_guard<std::mutex> lk(kv_disk_mu);
        kv_plan_locked(kv_disk_index, cfg, moves, erases);
    }
    // Only the writer removes entries. Copy the selected key under the
    // index lock, then do all file operations after releasing that lock.
    for (const auto& m : moves) {
        const std::string name = kv_basename(m.from);
        KvDiskEntry selected;
        {
            std::lock_guard<std::mutex> lk(kv_disk_mu);
            if (m.idx >= kv_disk_index.size() || kv_disk_index[m.idx].path != m.from) continue;
            selected = kv_disk_index[m.idx];
        }
        struct stat before {}, after {};
        const auto owner = kv_ownership(*this, selected, before);
        if (owner == KvOwnership::Stale) {
            std::lock_guard<std::mutex> lk(kv_disk_mu);
            kv_disk_index[m.idx].moving = 3u;
            erases.push_back(KvErase{m.idx, true});
            continue;
        }
        if (owner != KvOwnership::Current || !kv_move_file(m.from, m.to, before, after)) {
            std::printf("[kv-disk] could not move to %s: %s\n", m.to_cold ? "cold" : "warm", name.c_str());
            continue;
        }
        std::lock_guard<std::mutex> lk(kv_disk_mu);
        if (m.idx < kv_disk_index.size() && kv_disk_index[m.idx].path == m.from) {
            auto& e = kv_disk_index[m.idx];
            e.moving = 0u;
            e.cold = m.to_cold;
            e.path = m.to;
            e.device = after.st_dev;
            e.inode = after.st_ino;
            if (m.cooled) std::printf("[kv-disk] warm cap reached, moved to cold: %s\n", name.c_str());
            else if (m.to_cold) std::printf("[kv-disk] moved to cold after %llu s idle: %s\n", (unsigned long long)m.idle, name.c_str());
            else std::printf("[kv-disk] promoted to warm: %s\n", name.c_str());
        }
    }
    {
        // A move that failed leaves its entry where it was, usable again.
        std::lock_guard<std::mutex> lk(kv_disk_mu);
        for (auto& e : kv_disk_index)
            if (e.moving == 1u || e.moving == 2u) e.moving = 0u;
    }
    std::sort(erases.begin(), erases.end(), [](const KvErase& a, const KvErase& b) { return a.idx > b.idx; });
    for (const auto& d : erases) {
        KvDiskEntry e;
        {
            std::lock_guard<std::mutex> lk(kv_disk_mu);
            if (d.idx >= kv_disk_index.size() || kv_disk_index[d.idx].moving != 3u) continue;
            e = kv_disk_index[d.idx];
        }
        struct stat before {};
        const auto owner = d.forget_only ? KvOwnership::Stale : kv_ownership(*this, e, before);
        bool remove = owner == KvOwnership::Stale;
        if (owner == KvOwnership::Current) {
            remove = ::unlink(e.path.c_str()) == 0;
            if (remove) std::printf("[kv-disk] cap reached, deleted %s entry: %s\n",
                                    e.cold ? "cold" : "warm", kv_basename(e.path).c_str());
        }
        std::lock_guard<std::mutex> lk(kv_disk_mu);
        if (remove) kv_disk_index.erase(kv_disk_index.begin() + d.idx);
        else kv_disk_index[d.idx].moving = 0u;
    }
}

void DS41Engine::kv_disk_promote_async(const std::string& path) {
    ++kv_disk_inflight;
    std::thread([this, path]() mutable {
        struct Finished { std::atomic<int>& count; ~Finished() { --count; } } finished{kv_disk_inflight};
        std::lock_guard<std::mutex> w(this->kv_disk_write_mu);
        std::string to;
        KvDiskEntry selected;
        {
            std::lock_guard<std::mutex> lk(this->kv_disk_mu);
            for (auto& e : this->kv_disk_index) {
                if (e.path != path || !e.cold || e.moving) continue;
                if (kv_tier_bytes(this->kv_disk_index, false) + e.bytes > this->cfg.kv_warm_bytes) break;
                to = this->cfg.kv_warm_dir + "/" + kv_basename(path);
                selected = e;
                e.moving = 1u;
                break;
            }
        }
        if (!to.empty()) {
            struct stat before {}, after {};
            const bool ok = kv_ownership(*this, selected, before) == KvOwnership::Current &&
                kv_move_file(path, to, before, after);
            std::lock_guard<std::mutex> lk(this->kv_disk_mu);
            for (auto& e : this->kv_disk_index) {
                if (e.path != path || e.moving != 1u) continue;
                e.moving = 0u;
                if (ok) {
                    e.cold = false;
                    e.path = to;
                    e.device = after.st_dev;
                    e.inode = after.st_ino;
                    std::printf("[kv-disk] promoted to warm: %s\n", kv_basename(to).c_str());
                }
            }
        }
    }).detach();
}

void DS41Engine::kv_disk_drop(const KvDiskEntry& match, const KvReadFailure& failure) {
    // A writer may have an outstanding plan whose indices refer to this
    // vector. Preserve the writer -> index lock order even on read errors.
    std::lock_guard<std::mutex> writer(kv_disk_write_mu);
    struct stat current {};
    const bool exists = ::lstat(match.path.c_str(), &current) == 0;
    if (failure.code == KvReadFailure::None || (!exists && errno != ENOENT)) return;
    if (exists && (failure.code == KvReadFailure::Missing || !kv_same_file(current, failure.file))) return;
    std::lock_guard<std::mutex> lk(kv_disk_mu);
    for (auto it = kv_disk_index.begin(); it != kv_disk_index.end(); ++it) {
        if (it->path != match.path || it->tokens != match.tokens || it->moving ||
            it->inode != match.inode || it->device != match.device) continue;
        if (failure.code == KvReadFailure::Invalid) {
            std::printf("[kv-disk] dropped unreadable entry: %s\n", kv_basename(it->path).c_str());
            if (exists && current.st_dev == it->device && current.st_ino == it->inode &&
                current.st_nlink == 1) ::unlink(it->path.c_str());
        } else if (failure.code == KvReadFailure::Foreign) {
            std::printf("[kv-disk] ignored, kept for its build: %s file %s\n",
                        it->cold ? "cold" : "warm", kv_basename(it->path).c_str());
        }
        kv_disk_index.erase(it);
        return;
    }
}

void DS41Engine::kv_disk_wait_idle(double budget_s) {
    const auto t0 = std::chrono::steady_clock::now();
    while (kv_disk_inflight.load() > 0 &&
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < budget_s)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (kv_disk_inflight.load() > 0)
        std::printf("[kv-disk] %d background writes still running at exit\n", kv_disk_inflight.load());
}

void DS41Engine::kv_disk_spill(KVSnapshot& snap) {
    if (!kv_disk_on || snap.tokens.empty() || !snap.img_sigs.empty() || !snap.disk_path.empty() || !snap.disk_ok) return;
    // The GPU part is copied out here; the file write itself continues in the background.
    kv_disk_store(snap, false);
}

void DS41Engine::kv_disk_flush_all(double budget_s) {
    if (!kv_disk_on) return;
    const auto t0 = std::chrono::steady_clock::now();
    size_t stored = 0;
    for (size_t i = kv_snapshots.size(); i-- > 0;) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > budget_s) break;
        KVSnapshot& s = kv_snapshots[i];
        if (s.disk_ok && s.img_sigs.empty() && s.disk_path.empty() && !s.tokens.empty() && kv_disk_store(s, false)) ++stored;
    }
    const double left = budget_s - std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    kv_disk_drain(left > 0.0 ? left : 0.0);
    std::printf("[kv-disk] stop flush: %zu snapshots handed to disk, %zu in memory\n", stored, kv_snapshots.size());
}

void DS41Engine::kv_disk_drain(double budget_s) {
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < budget_s) {
        if (!kv_disk_inflight.load() && kv_disk_write_mu.try_lock()) {
            kv_disk_write_mu.unlock();
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}

PrefillBlockers DS41Engine::prefill_pair_blockers() const {
    PrefillBlockers b;
    b.supported = true;
    b.reason =
        "row-packed prefill enabled for eligible text pairs; serial fallback for "
        "count<=12, count>4095, mixed/mismatched CED or run_hash, missing spare lane, "
        "or disabled batch_prefill (see docs/batch-prefill.md)";
    return b;
}

PrefillPairOutcome DS41Engine::forward_prefill_pair(const PrefillPairRequest& first,
                                                    const PrefillPairRequest& second) {
    @autoreleasepool {
        PrefillPairOutcome out;
        out.row_packed = false;
        if ((first.lane != 0 && first.lane != 1) || (second.lane != 0 && second.lane != 1) ||
            first.lane == second.lane || !first.tokens || !second.tokens ||
            first.count == 0 || second.count == 0 ||
            first.count > cfg.max_chunk || second.count > cfg.max_chunk ||
            first.start_pos >= cfg.max_seq_len || second.start_pos >= cfg.max_seq_len ||
            first.count > cfg.max_seq_len - first.start_pos ||
            second.count > cfg.max_seq_len - second.start_pos ||
            first.run_key != second.run_key) {
            out.ok[0] = out.ok[1] = false;
            out.next_tok[0] = out.next_tok[1] = -1;
            out.blocker = "invalid prefill pair request";
            return out;
        }
        const PrefillPairEligibility elig = prefill_row_packed_eligible(
            first, second, cfg.max_chunk, cfg.max_seq_len);
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t origin = current_lane_id;
        const PrefillPairRequest* rp[2] = {nullptr, nullptr};
        rp[0] = (first.lane == int32_t(origin)) ? &first : &second;
        rp[1] = (rp[0] == &first) ? &second : &first;
        const int arg_of_primary = (rp[0] == &first) ? 0 : 1;
        const int arg_of_spare = 1 - arg_of_primary;

        auto eff_ced_of = [&](const PrefillPairRequest& r) -> uint32_t {
            if (!(cfg.ced_prefill && cfg.num_layers > 20)) return 0u;
            if (r.ced_mode < 0) return (r.start_pos == 0 && r.count > 128u) ? 2u : 0u;
            return uint32_t(r.ced_mode);
        };
        const char* fallback = elig.fallback;
        if (elig.row_packed) {
            const uint32_t e0 = eff_ced_of(*rp[0]), e1 = eff_ced_of(*rp[1]);
            if (e0 != e1) fallback = "requests resolve to different effective CED modes";
            else if (spare.disabled || spare.kv.empty() || spare.kv.size() != kv_caches.size())
                fallback = "spare lane KV state is not resident";
            else if (has_mtp && (spare.mtp.size() != mtp_kv_caches.size() || !spare.hidden || !spare.mtp_x))
                fallback = "spare lane MTP state is not resident";
            else if (!b_pair_desc[0] || !b_pair_desc[1] || !b_pair_desc[2]) {
                const size_t bytes = size_t(cfg.max_chunk) * sizeof(PrefillRowDesc);
                const_cast<DS41Engine*>(this)->b_pair_desc[0] = mtl.alloc_shared(bytes);
                const_cast<DS41Engine*>(this)->b_pair_desc[1] = mtl.alloc_shared(bytes);
                const_cast<DS41Engine*>(this)->b_pair_desc[2] = mtl.alloc_shared(bytes);
            }
        }
        if (elig.row_packed && !fallback) {
            PrefillPairRun run;
            run.active = true;
            run.eff_ced = eff_ced_of(*rp[0]);
            for (uint32_t l = 0; l < 2u; ++l) {
                run.lane_rows[l] = rp[l]->count;
                run.lane_start[l] = rp[l]->start_pos;
                run.lane_tokens[l] = rp[l]->tokens;
                run.seed_mtp[l] = rp[l]->seed_mtp;
            }
            const uint32_t plan_rows[2] = {rp[0]->count, rp[1]->count};
            const uint32_t plan_start[2] = {rp[0]->start_pos, rp[1]->start_pos};
            PrefillPairPlan plan;
            plan.fill(static_cast<PrefillRowDesc*>([b_pair_desc[0] contents]),
                      static_cast<PrefillRowDesc*>([b_pair_desc[1] contents]),
                      static_cast<PrefillRowDesc*>([b_pair_desc[2] contents]),
                      plan_rows, plan_start, run.eff_ced);
            for (uint32_t l = 0; l < 2u; ++l) {
                run.rows_tail[l] = plan.rows_tail[l];
                run.start_tail[l] = plan.start_tail[l];
            }
            run.desc_full = b_pair_desc[0];
            run.desc_tail = b_pair_desc[1];
            run.desc_comp = b_pair_desc[2];

            std::vector<int32_t> combined;
            combined.reserve(size_t(run.lane_rows[0]) + run.lane_rows[1]);
            combined.insert(combined.end(), rp[0]->tokens, rp[0]->tokens + rp[0]->count);
            combined.insert(combined.end(), rp[1]->tokens, rp[1]->tokens + rp[1]->count);
            auto update_live = [](std::vector<int32_t>& live, const int32_t* toks,
                                  uint32_t count, uint32_t start) {
                if (live.size() < size_t(start) + count) live.resize(size_t(start) + count, 0);
                std::memcpy(live.data() + start, toks, size_t(count) * sizeof(int32_t));
                if (live.size() > size_t(start) + count) live.resize(size_t(start) + count);
            };
            update_live(live_tokens, rp[0]->tokens, rp[0]->count, rp[0]->start_pos);
            update_live(spare.live, rp[1]->tokens, rp[1]->count, rp[1]->start_pos);

            radius113 = 0.f;
            const int32_t ret = forward(combined.data(), uint32_t(combined.size()),
                                        rp[0]->start_pos, false, false, nullptr, false,
                                        int32_t(run.eff_ced), nullptr, 0, 0, 0, 1, {}, &run);
            bool ok = ret >= 0;
            int32_t next0 = 0, next1 = 0;
            if (ok && run.eff_ced != 1u && cfg.load_lm_head) {
                const int32_t* am = static_cast<const int32_t*>([b_argmax contents]);
                next0 = am[0];
                next1 = am[1];
            }
            if (ret < 0) failed113 = true;
            out.ok[arg_of_primary] = ok;
            out.ok[arg_of_spare] = ok;
            out.next_tok[arg_of_primary] = ok ? next0 : -1;
            out.next_tok[arg_of_spare] = ok ? next1 : -1;
            out.row_packed = true;
            out.blocker = nullptr;
            out.gpu_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0).count();
            return out;
        }

        out.blocker = fallback ? fallback : "row-packed prefill unavailable";
        // Exact serial fallback: each lane's own solo forward on its own state.
        const PrefillPairRequest* reqs[2] = {&first, &second};
        if (reqs[0]->lane > reqs[1]->lane) std::swap(reqs[0], reqs[1]);
        bool any_fail = false;
        for (int k = 0; k < 2; ++k) {
            const PrefillPairRequest& r = *reqs[k];
            const int idx = (&r == &first) ? 0 : 1;
            if (current_lane_id != uint32_t(r.lane) && !select_lane(uint32_t(r.lane))) {
                out.ok[idx] = false;
                out.next_tok[idx] = -1;
                any_fail = true;
                continue;
            }
            radius113 = 0.f;
            const int32_t ret = forward(r.tokens, r.count, r.start_pos, false, r.seed_mtp,
                                        nullptr, false, r.ced_mode, nullptr, 0, 0, 0, 1, {});
            out.ok[idx] = ret >= 0;
            out.next_tok[idx] = ret;
            if (ret < 0) any_fail = true;
        }
        if (current_lane_id != origin && !select_lane(origin)) {
            out.ok[0] = out.ok[1] = false;
            out.next_tok[0] = out.next_tok[1] = -1;
            any_fail = true;
            out.blocker = "lane restore failed during prefill pair fallback";
        }
        if (any_fail) failed113 = true;
        out.gpu_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0).count();
        return out;
    }
}

} // namespace ds41

namespace ds41 {

int32_t DS41Engine::paired(const int32_t* token_ids, uint32_t M, uint32_t start_pos,
                   uint32_t split, uint32_t other_start, double* gpu_ms_out) {
    @autoreleasepool {
        GpuLaneBusy lane_busy(gpu_inflight_lanes, 3u);
        if (gpu_context_failed) {
            failed113 = true;
            mtl.ordered = false;
            return -2;
        }
        if (!split || split>=M || M>12 || M>cfg.max_chunk || !has_mtp || !cfg.load_lm_head ||
            spare.kv.size()!=kv_caches.size() || !spare.hidden || !spare.mtp_x ||
            !b_main_hidden || !b_mtp_main_x || start_pos>=cfg.max_seq_len ||
            other_start>=cfg.max_seq_len || split>cfg.max_seq_len-start_pos ||
            M-split>cfg.max_seq_len-other_start || !second_topk || !second_rows ||
            !token_ids || radius113!=0.f)
            return -1;
        // A gap cannot be recovered by ordinary forward(), which would
        // fill missing history with padding. Reject before changing either lane.
        const bool lane0_gap = live_tokens.size()<start_pos || engram.seq_cache.size()<start_pos;
        const bool lane1_gap = spare.live.size()<other_start || spare.seq.size()<other_start;
        if (lane0_gap || lane1_gap) {
            if (cfg.batch_decode < 2u || (lane0_gap && lane1_gap)) return -2;
            return lane0_gap ? -3 : -4;
        }
        auto t0 = std::chrono::steady_clock::now();
        const bool return_all_logits=true, seed_mtp_kv=false, greedy_only=false;
        constexpr int ced_mode=0;
        const std::vector<EncodedImageSpan>* image_spans=nullptr;
        constexpr bool is_tree=false;
        constexpr uint32_t n_alt=0, tree_trunk=0, leaf_depth=1;
        dispatch_group_t eng_grp=nullptr;
        mtl.ordered=true;
        wait_engram_prefetch();
        // Each stream owns its compressed n-gram history. Only the destination
        // for this step's lookup vectors is packed. No cross-stream n-grams.
        for (unsigned lane=0; lane<2; ++lane) {
            const uint32_t a = lane ? split : 0;
            const uint32_t w = lane ? M-split : split;
            const uint32_t pos = lane ? other_start : start_pos;
            auto& live = lane ? spare.live : live_tokens;
            // A preceding speculative verification may have left uncommitted
            // tail rows in the lane's bookkeeping vector. The next target
            // step is authoritative at its committed position, so discard
            // that tail before appending this step's rows.
            if (live.size() > pos) live.resize(pos);
            live.insert(live.end(),token_ids+a,token_ids+a+w);
            if (lane) engram.seq_cache.swap(spare.seq);
            engram.update_tokens(token_ids+a,w,pos);
            for (unsigned k=0; k<2; ++k) {
                if (cfg.num_layers <= (k ? 14 : 1) && !(k && false)) continue;
                auto* dst=static_cast<uint16_t*>(b_eng_in[k].contents)+6144u*a;
                engram.fetch_engram_bf16(k,pos,w,dst);
            }
            if (lane) engram.seq_cache.swap(spare.seq);
        }
        std::memcpy([b_tok_ids contents], token_ids, M * sizeof(int32_t));
        bool is_prefill = (M > 8);
        int eff_ced = 0;
        if (cfg.ced_prefill && cfg.num_layers > 20) {
            if (ced_mode < 0) eff_ced = (is_prefill && start_pos == 0 && M > 128) ? 2 : 0;
            else eff_ced = ced_mode; // 0=none, 1=skip L20..39, 2=tail128
        }
        bool do_ced_skip = (eff_ced > 0);
        uint32_t cur_M = M;
        uint32_t cur_start_pos = start_pos;

        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) {
            mtl.ordered=false;
            return -2;
        }

        id<MTLBuffer> cur_h = b_h, nxt_h = b_h_tmp;
        id<MTLBuffer> cur_pre = b_pre, nxt_pre = b_pre_next;

        {
            NormParams NP{cur_M, 5120, 0.0f};
            mtl.set_pso(enc, PSO_embed_lookup_expand_hc);
            mtl.set_buf(enc, b_tok_ids, 0, 0); mtl.set_buf(enc, embed_w, 0, 1);
            mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, cur_pre, 0, 3);
            mtl.set_bytes(enc, &NP, sizeof(NP), 4);
            mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
            membar(mtl, enc);
        }
        bool has_img_in_chunk = false;
        if (image_spans && !image_spans->empty()) {
            uint8_t* msk = (uint8_t*)[b_img_mask contents];
            std::memset(msk, 0, cur_M);
            struct ImgMergeP { uint32_t start_m, n_tok, D; };
            for (const auto& sp : *image_spans) {
                uint32_t sp_end = sp.start_pos + sp.n_tokens;
                uint32_t ch_end = cur_start_pos + cur_M;
                uint32_t ov_s = std::max(sp.start_pos, cur_start_pos);
                uint32_t ov_e = std::min(sp_end, ch_end);
                if (ov_s < ov_e) {
                    has_img_in_chunk = true;
                    uint32_t loc_s = ov_s - cur_start_pos;
                    uint32_t cnt = ov_e - ov_s;
                    uint32_t sp_off = ov_s - sp.start_pos;
                    std::memset(msk + loc_s, 1, cnt);
                    ImgMergeP IMP{loc_s, cnt, 5120u};
                    mtl.set_pso(enc, PSO_overwrite_hc_embed_span);
                    mtl.set_buf(enc, cur_h, 0, 0);
                    mtl.set_buf(enc, sp.embeds, size_t(sp_off) * 5120u * 2u, 1);
                    mtl.set_bytes(enc, &IMP, sizeof(IMP), 2);
                    mtl.disp_th(enc, MTLSizeMake(5120, cnt, 1), MTLSizeMake(256, 1, 1));
                }
            }
            if (has_img_in_chunk) membar(mtl, enc);
        }

        id<MTLBuffer> comp[2]={b_dummy,b_dummy}, index[2]={b_dummy,b_dummy};
        uint32_t topk[2]={0,0};
        bool ready[2]={false,false}, pre_already_ready=false, ced_encoder_only=false;
        for (int i=0; i<cfg.num_layers; ++i) {
            const auto& L=layers[i];
            id<MTLBuffer> freqs=(L.compress_ratio>0) ? freqs_comp : freqs_swa;
            if (L.engram_slot >= 0) {
                encode_fp8_linear(mtl, enc, b_eng_in[L.engram_slot], L.eng_wkv, b_eng_kv, cur_M);
                membar(mtl, enc);
                EngramParams EP{cur_M, 5120, 4, 1e-20f, 1e-6f};
                if (has_img_in_chunk) {
                    mtl.set_pso(enc, PSO_engram_gate_add_masked);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, b_eng_kv, 0, 1);
                    mtl.set_buf(enc, L.eng_q_weight, 0, 2); mtl.set_buf(enc, L.eng_k_weight, 0, 3);
                    mtl.set_buf(enc, b_img_mask, 0, 4); mtl.set_bytes(enc, &EP, sizeof(EP), 5);
                } else {
                    mtl.set_pso(enc, PSO_engram_gate_add);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, b_eng_kv, 0, 1);
                    mtl.set_buf(enc, L.eng_q_weight, 0, 2); mtl.set_buf(enc, L.eng_k_weight, 0, 3);
                    mtl.set_bytes(enc, &EP, sizeof(EP), 4);
                }
                mtl.disp_tg(enc, MTLSizeMake(4, cur_M, 1), MTLSizeMake(256, 1, 1));
                membar(mtl, enc);
                pre_already_ready = false;
            }

            if (has_mtp && (i >= cfg.num_layers-3)) {
                uint32_t slot = uint32_t(i - (cfg.num_layers-3));
                {
                    NormParams NP{cur_M, 5120, 0.0f};
                    mtl.set_pso(enc, PSO_collect_hc_mean);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, b_main_hidden, 0, 1);
                    mtl.set_bytes(enc, &NP, sizeof(NP), 2); mtl.set_bytes(enc, &slot, 4, 3);
                    mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
                }
            }
            constexpr bool hit234=false, layer20_ced_precomputed=false;
            if (!pre_already_ready) {
                encode_hc_rms(mtl, enc, cur_h, b_inv_rms, cur_M);
                {
                    NormParams NP{cur_M, 5120, 1e-20f};
                    mtl.set_pso(enc, PSO_hc_pre_rmsnorm);
                    mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
                    mtl.set_buf(enc, L.attn_norm, 0, 2); mtl.set_buf(enc, b_x, 0, 3);
                    mtl.set_bytes(enc, &NP, sizeof(NP), 4);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                }
                membar(mtl, enc);
            }

            if(!hit234)encode_hc_dots(mtl, enc, cur_h, L.hc_attn_fn, b_inv_rms, b_hc_mixes, cur_M);
            if(!hit234)encode_qkv(mtl,enc,b_x,L,b_qr,b_kv,cur_M);
            if (L.is_kv_source) {
                if (L.compress_ratio == 2) {
                    encode_bf16_linear(mtl, enc, b_x, L.comp_wkv, b_comp_kv_raw, cur_M, 512, 5120, true);
                    encode_bf16_linear(mtl, enc, b_x, L.comp_wgate, b_comp_gate_raw, cur_M, 512, 5120, true);
                } else {
                    encode_bf16_linear(mtl, enc, b_x, L.comp_wkv, b_comp_kv_raw, cur_M, 512, 5120, false);
                }
            }
            if (L.is_index_source) {
                encode_bf16_linear(mtl, enc, b_x, L.idx_weights_proj, b_idx_w, cur_M, 32, 5120, false);
            }
            membar(mtl, enc);

            encode_hc_sinkhorn(mtl, enc, b_hc_mixes, L.hc_attn_scale, L.hc_attn_base, nxt_pre, b_post, b_comb, cur_M);
            membar(mtl,enc);
            for (unsigned lane=0; lane<2; ++lane) {
                const size_t base = lane ? split : 0;
                const uint32_t cur_M=lane ? M-split : split;
                const uint32_t cur_start_pos=lane ? other_start : start_pos;
                const uint32_t eff_trunk=cur_M;
                auto& C=lane ? spare.kv[i] : kv_caches[i];
                auto& shared_topk_len=topk[lane];
                auto& ready318=ready[lane];
                auto& shared_comp_kv=comp[lane];
                auto& shared_idx_k=index[lane];
                size_t shared_alt_comp_off=0, shared_alt_idx_off=0;
                uint32_t shared_alt_comp_pos=0xffffffffu;
                id<MTLBuffer> b_idx_topk = lane ? second_topk : this->b_idx_topk;
                id<MTLBuffer> packed_rows = lane ? second_rows : mtl.rows318;
            uint32_t comp_len = 0, topk_comp = 0, comp_start = 0, n_new_comp = 0, ratio = 0, end_pos = 0;
            uint32_t cur_eff_trunk = is_tree ? eff_trunk : cur_M;
            bool do_kv_src = false, do_idx_src = false, do_tree_alt_comp = false;
            uint32_t kv_src_slot = (i == 2) ? 0u : ((i == 8) ? 1u : ((i == 14) ? 2u : 3u));
            if (L.compress_ratio > 0) {
                ratio = (uint32_t)L.compress_ratio;
                {
                end_pos = cur_start_pos + cur_eff_trunk;
                comp_len = end_pos / ratio;
                comp_start = cur_start_pos / ratio;
                n_new_comp = comp_len - comp_start;
                do_kv_src = (L.is_kv_source && !layer20_ced_precomputed);
                if (do_kv_src) {
                    shared_comp_kv = C.comp_kv; shared_idx_k = C.idx_k;
                    shared_alt_comp_off = size_t(kv_src_slot) * 2ULL * 512ULL * 2ULL;
                    shared_alt_idx_off  = size_t(kv_src_slot) * 2ULL * 128ULL * 2ULL;
                    if (is_tree && ratio == 2u && ((cur_start_pos+leaf_depth) & 1u) != 0u) {
                        shared_alt_comp_pos = (cur_start_pos+leaf_depth) / 2u;
                        do_tree_alt_comp = true;
                    } else if (is_tree && ratio == 1u) {
                        shared_alt_comp_pos = cur_start_pos + leaf_depth;
                        do_tree_alt_comp = true;
                    } else {
                        shared_alt_comp_pos = 0xFFFFFFFFu;
                    }
                }
                if (L.is_index_source) {
                    if (comp_len == 0) shared_topk_len = 0;
                    else { shared_topk_len = std::min(512u, comp_len); do_idx_src = true; }
                }
                topk_comp = shared_topk_len;
                }
            }

            // WAVE 2 (CONCURRENT): hc_attn_dots + wq_a + wkv + comp_wkv/wgate + idx_weights_proj (+ ring copy if multi-tok start_pos>0)!
            // Logical lookback is 128. Leave room in a 256-entry ring for
            // speculative writes so rejection never evicts a committed key.
            const bool direct_ring = cur_M <= 12u;
            // Before a selection is needed, the selector returns [0,n)
            // in order and masks the rest. Query the same rows directly.
            // Always update index keys for subsequent, longer requests.
            const bool direct102=mtl.ordered && fast_attention && direct_ring && ratio && ratio<=2u &&
                topk_comp>0u && comp_len==topk_comp && comp_len<512u;
            if(direct102)do_idx_src=false;
            bool need_win_concat = (!direct_ring && cur_M > 1u && cur_start_pos > 0u && !(do_ced_skip && i >= 20));
            uint32_t old_cnt = need_win_concat ? std::min(cur_start_pos, 128u) : 0u;
            uint32_t old_start = need_win_concat ? (cur_start_pos - old_cnt) : 0u;
            if (need_win_concat) {
                RingCopyParams RCP{old_start, old_cnt, 256u};
                mtl.set_pso(enc, PSO_copy_ring_to_linear);
                mtl.set_buf(enc, C.win_kv, 0, 0); mtl.set_buf(enc, b_win_concat, 0, 1);
                mtl.set_bytes(enc, &RCP, sizeof(RCP), 2);
                mtl.disp_th(enc, MTLSizeMake(128, old_cnt, 1), MTLSizeMake(128, 1, 1));
            }
            // Only small ordered batches read the window directly.
            // Their register-resident normalization preserves the eight
            // original partial sums. The ring write is independent of Q.
            const bool direct_norm=direct_ring && mtl.ordered && cur_M>0u;
            if(!hit234){
                NormParams NP{cur_M, 1280, 1e-20f};
                mtl.set_pso(enc,direct_norm?PSO_q163_3:PSO_rmsnorm_bf16);
                mtl.set_buf(enc,b_qr,base*1280*2,0); mtl.set_buf(enc, L.q_norm, 0, 1);
                mtl.set_buf(enc, b_qr_norm, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
            }
            auto write_window=[&](){

                uint32_t w_start = (cur_M > 128) ? (cur_M - 128) : 0;
                KvFusedParams KP{cur_M, cur_start_pos, 256, w_start, 1e-20f, tree_trunk, leaf_depth};
                mtl.set_pso(enc,direct_norm?PSO_kv163_3:PSO_kv_norm_rope_win_write);
                mtl.set_buf(enc,b_kv,base*512*2,0); mtl.set_buf(enc, L.kv_norm, 0, 1);
                mtl.set_buf(enc, freqs, 0, 2);
                mtl.set_buf(enc, (need_win_concat ? b_win_concat : b_kv_norm), (need_win_concat ? size_t(old_cnt) * 512 * 2 : 0), 3);
                mtl.set_buf(enc, C.win_kv, 0, 4); mtl.set_bytes(enc, &KP, sizeof(KP), 5);
                mtl.set_buf(enc, b_dummy, 0, 6);
                mtl.set_buf(enc, b_dummy, 0, 7);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(128, 1, 1));
            };
            if(!direct_norm)write_window();
            if (do_kv_src) {
                if (ratio == 2) {
                    {
                    if (return_all_logits && cur_M <= 12 && (i == 2 || i == 8 || i == 14)) {
                        int rs = (i == 2) ? 0 : ((i == 8) ? 1 : 2);
                        mtl.set_pso(enc, PSO_save_r2_verify_snap);
                        mtl.set_buf(enc,b_comp_kv_raw,base*512*(ratio==2?4:2),0); mtl.set_buf(enc,b_comp_gate_raw,base*512*4,1);
                        [enc setBuffer:b_r2_snap_kv[rs] offset:base*512u*4u atIndex:2]; [enc setBuffer:b_r2_snap_gt[rs] offset:base*512u*4u atIndex:3];
                        mtl.set_bytes(enc, &cur_M, 4, 4);
                        mtl.disp_th(enc, MTLSizeMake(512, cur_M, 1), MTLSizeMake(256, 1, 1));
                    }
                    if (n_new_comp > 0) {
                        CompR2Params CP{cur_eff_trunk, 512, cur_start_pos, 1e-20f};
                        mtl.set_pso(enc, PSO_compressor_r2_pool);
                        mtl.set_buf(enc,b_comp_kv_raw,base*512*(ratio==2?4:2),0); mtl.set_buf(enc,b_comp_gate_raw,base*512*4,1);
                        mtl.set_buf(enc, C.comp_kv_st, 0, 2); mtl.set_buf(enc, C.comp_sc_st, 0, 3);
                        mtl.set_buf(enc, L.comp_norm, 0, 4); mtl.set_buf(enc, b_latent, 0, 5);
                        mtl.set_bytes(enc, &CP, sizeof(CP), 6);
                        mtl.set_buf(enc, C.comp_kv_st, 0, 7); mtl.set_buf(enc, C.comp_sc_st, 0, 8);
                        mtl.set_buf(enc, b_dummy, 0, 9);
                        mtl.disp_tg(enc, MTLSizeMake(n_new_comp, 1, 1), MTLSizeMake(512, 1, 1));
                    }
                    if (do_tree_alt_comp) {
                        mtl.set_pso(enc, PSO_compressor_r2_pool_alt_v15);
                        mtl.set_buf(enc,b_comp_kv_raw,base*512*(ratio==2?4:2),0); mtl.set_buf(enc,b_comp_gate_raw,base*512*4,1);
                        mtl.set_buf(enc, L.comp_norm, 0, 2); mtl.set_buf(enc, b_tree_comp_kv, shared_alt_comp_off, 3);
                        uint32_t branch[2]={tree_trunk,leaf_depth};
                        mtl.set_bytes(enc,branch,sizeof(branch),4);
                        mtl.disp_tg(enc, MTLSizeMake(n_alt, 1, 1), MTLSizeMake(512, 1, 1));
                    }
                    if ((end_pos & 1u) != 0u) {
                        if (n_new_comp > 0 || do_tree_alt_comp) membar(mtl, enc);
                        uint32_t last_idx = cur_eff_trunk - 1;
                        mtl.set_pso(enc, PSO_compressor_r2_save_tail);
                        mtl.set_buf(enc,b_comp_kv_raw,base*512*(ratio==2?4:2),0); mtl.set_buf(enc,b_comp_gate_raw,base*512*4,1);
                        mtl.set_buf(enc, C.comp_kv_st, 0, 2); mtl.set_buf(enc, C.comp_sc_st, 0, 3);
                        mtl.set_bytes(enc, &last_idx, 4, 4);
                        mtl.disp_th(enc, MTLSizeMake(512, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    }
                } else {
                    NormParams NP{cur_M, 512, 1e-20f};
                    mtl.set_pso(enc, PSO_rmsnorm_bf16);
                    mtl.set_buf(enc,b_comp_kv_raw,base*512*(ratio==2?4:2),0); mtl.set_buf(enc, L.comp_norm, 0, 1);
                    mtl.set_buf(enc, b_latent, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                }
            }
            membar(mtl, enc);

            // For long contexts submit Q alongside the index scores.
            // Both are ready at the barrier before index selection.
            bool wqb_fused_rope = (cur_M >= 1 && cur_M <= 12);
            const bool overlap_query=mtl.ordered && wqb_fused_rope &&
                                     do_idx_src && comp_len>shared_topk_len;
            auto project_query=[&](){
                if(hit234)return;
                if (!mtl.ordered && !is_tree && cur_M>=mtl.mma_from && cur_M<=12u && L.wq_b.packed) {
                    encode_packed(mtl,enc,b_qr_norm,L.wq_b,b_q,cur_M,2,freqs,cur_start_pos);
                } else if (wqb_fused_rope && dense_apply(mtl,enc,b_qr_norm,L.wq_b,b_q,cur_M,0u,
                                        freqs,cur_start_pos,tree_trunk,leaf_depth)) {
                    // Rotation is included in the matching small-batch kernel.
                } else if (wqb_fused_rope) {
                    WqbRopeParams WP{cur_M, L.wq_b.N, L.wq_b.K, cur_start_pos, tree_trunk, leaf_depth};
                    static const PsoId wk[13] = {PSO_COUNT, PSO_wq_b_rope_v4_m1, PSO_wq_b_rope_v4_m2, PSO_wq_b_rope_v4_m3, PSO_wq_b_rope_v4_m4,
                                                 PSO_wq_b_rope_v4_m5, PSO_wq_b_rope_v4_m6, PSO_wq_b_rope_v4_m7, PSO_wq_b_rope_v12_m8,
                                                 PSO_wq_b_rope_v12_m9, PSO_wq_b_rope_v12_m10, PSO_wq_b_rope_v12_m11, PSO_wq_b_rope_v12_m12};
                    mtl.set_pso(enc, wk[cur_M]);
                    mtl.set_buf(enc, b_qr_norm, 0, 0); mtl.set_buf(enc, L.wq_b.w, 0, 1);
                    mtl.set_buf(enc, L.wq_b.s, 0, 2); mtl.set_buf(enc, freqs, 0, 3);
                    mtl.set_buf(enc, b_q, 0, 4); mtl.set_bytes(enc, &WP, sizeof(WP), 5);
                    uint32_t wqb_gx = (cur_M <= 7) ? ((L.wq_b.N + 3u) / 4u) : ((L.wq_b.N + 1u) / 2u);
                    mtl.disp_tg(enc, MTLSizeMake(wqb_gx, 1, 1), MTLSizeMake(32, 1, 1));
                } else {
                    encode_fp8_linear(mtl, enc, b_qr_norm, L.wq_b, b_q, cur_M);
                }
            };
            if(!overlap_query)project_query();
            if(direct_norm)write_window();
            if (do_kv_src && n_new_comp > 0) {
                encode_bf16_linear(mtl, enc, b_latent, L.idx_wk, b_comp_gate_raw, n_new_comp, 128, 512, false);
            }
            if (do_kv_src && do_tree_alt_comp) {
                id<MTLBuffer> alt_lat_buf = (ratio == 2u) ? b_tree_comp_kv : b_latent;
                size_t alt_lat_off = (ratio == 2u) ? shared_alt_comp_off : (size_t(tree_trunk) * 512ULL * 2ULL);
                encode_bf16_linear(mtl, enc, alt_lat_buf, L.idx_wk, b_tree_tmp_idx, n_alt, 128, 512, false, alt_lat_off);
            }
            if (do_idx_src) {
                encode_fp8_linear(mtl, enc, b_qr_norm, L.idx_wq_b, b_idx_q, cur_M);
            }
            membar(mtl, enc);

            // WAVE 5: SKIPPED COMPLETELY on normal decode layers when wqb_fused_rope == true!
            if (!wqb_fused_rope || (do_kv_src && (n_new_comp > 0 || do_tree_alt_comp)) || do_idx_src) {
                if (!wqb_fused_rope) {
                    {
                        RopeParams RP{cur_M, 64, 512, 64, cur_start_pos, 0, 1, tree_trunk, leaf_depth};
                        mtl.set_pso(enc, PSO_rope_apply);
                        mtl.set_buf(enc, b_q, 0, 0); mtl.set_buf(enc, freqs, 0, 1);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                        mtl.disp_th(enc, MTLSizeMake(32, 64, cur_M), MTLSizeMake(32, 4, 1));
                    }
                }
                if (do_kv_src && n_new_comp > 0) {
                    {
                        NormParams NP{n_new_comp, 128, 1e-20f};
                        mtl.set_pso(enc, PSO_rmsnorm_bf16);
                        mtl.set_buf(enc, b_comp_gate_raw, 0, 0); mtl.set_buf(enc, L.idx_k_norm, 0, 1);
                        mtl.set_buf(enc, C.idx_k, size_t(comp_start) * 128 * 2, 2);
                        mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                        mtl.disp_tg(enc, MTLSizeMake(n_new_comp, 1, 1), MTLSizeMake(128, 1, 1));

                        RopeParams RP{n_new_comp, 1, 512, 64, comp_start * ratio, 0, ratio};
                        mtl.set_pso(enc, PSO_rope_apply);
                        mtl.set_buf(enc, b_latent, 0, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                        mtl.disp_th(enc, MTLSizeMake(32, 1, n_new_comp), MTLSizeMake(32, 1, 1));
                    }
                }
                if (do_kv_src && do_tree_alt_comp) {
                    NormParams NP{n_alt, 128, 1e-20f};
                    mtl.set_pso(enc, PSO_rmsnorm_bf16);
                    mtl.set_buf(enc, b_tree_tmp_idx, 0, 0); mtl.set_buf(enc, L.idx_k_norm, 0, 1);
                    mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 2);
                    mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                    mtl.disp_tg(enc, MTLSizeMake(n_alt, 1, 1), MTLSizeMake(128, 1, 1));

                    id<MTLBuffer> alt_lat_buf = (ratio == 2u) ? b_tree_comp_kv : b_latent;
                    size_t alt_lat_off = (ratio == 2u) ? shared_alt_comp_off : (size_t(tree_trunk) * 512ULL * 2ULL);
                    RopeParams RP{n_alt, 1, 512, 64, shared_alt_comp_pos * ratio, 0, 0};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, alt_lat_buf, alt_lat_off, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                    mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 1, n_alt), MTLSizeMake(32, 1, 1));
                }
                if (do_idx_src) {
                    {
                        RopeParams RP{cur_M, 32, 128, 64, cur_start_pos, 0, 1, tree_trunk, leaf_depth};
                        mtl.set_pso(enc, PSO_rope_apply);
                        mtl.set_buf(enc, b_idx_q, 0, 0); mtl.set_buf(enc, freqs_comp, 0, 1);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                        mtl.disp_th(enc, MTLSizeMake(32, 32, cur_M), MTLSizeMake(32, 4, 1));
                    }
                }
                membar(mtl, enc);
            }

            if (do_kv_src && (n_new_comp > 0 || do_tree_alt_comp)) {
                if (n_new_comp > 0) {
                    {
                        RopeParams RP{n_new_comp, 1, 128, 64, comp_start * ratio, 0, ratio};
                        mtl.set_pso(enc, PSO_rope_apply);
                        mtl.set_buf(enc, C.idx_k, size_t(comp_start) * 128 * 2, 0);
                        mtl.set_buf(enc, freqs_comp, 0, 1);
                        mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                        mtl.disp_th(enc, MTLSizeMake(32, 1, n_new_comp), MTLSizeMake(32, 1, 1));

                        AttnParams CP_W{n_new_comp, 1, 512, cfg.max_seq_len, 0, 0, comp_start, 0, 0, 0.0f};
                        mtl.set_pso(enc, PSO_window_kv_write);
                        mtl.set_buf(enc, b_latent, 0, 0); mtl.set_buf(enc, C.comp_kv, 0, 1);
                        mtl.set_bytes(enc, &CP_W, sizeof(CP_W), 2);
                        mtl.disp_th(enc, MTLSizeMake(512, n_new_comp, 1), MTLSizeMake(128, 1, 1));
                    }
                }
                if (do_tree_alt_comp) {
                    RopeParams RP{n_alt, 1, 128, 64, shared_alt_comp_pos * ratio, 0, 0};
                    mtl.set_pso(enc, PSO_rope_apply);
                    mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 0);
                    mtl.set_buf(enc, freqs_comp, 0, 1);
                    mtl.set_bytes(enc, &RP, sizeof(RP), 2);
                    mtl.disp_th(enc, MTLSizeMake(32, 1, n_alt), MTLSizeMake(32, 1, 1));
                    if (ratio == 1u) {
                        AttnParams CP_A{n_alt, 1, 512, 2, 0, 0, 0, 0, 0, 0.0f};
                        mtl.set_pso(enc, PSO_window_kv_write);
                        mtl.set_buf(enc, b_latent, size_t(tree_trunk) * 512ULL * 2ULL, 0);
                        mtl.set_buf(enc, b_tree_comp_kv, shared_alt_comp_off, 1);
                        mtl.set_bytes(enc, &CP_A, sizeof(CP_A), 2);
                        mtl.disp_th(enc, MTLSizeMake(512, n_alt, 1), MTLSizeMake(128, 1, 1));
                    }
                }
                membar(mtl, enc);
            }
            if (do_idx_src) {
                IndexerParams IP{cur_M, 32, 128, comp_len, ratio, shared_topk_len, cur_start_pos, 0,
                                 uint32_t(is_prefill), 0, 0, 2048, 8, 1.0f / 64.0f, tree_trunk, leaf_depth, shared_alt_comp_pos};

                if (comp_len > shared_topk_len) {
                    if (cur_M <= 5u && comp_len >= 4096u) {
                        mtl.set_pso(enc, PSO_indexer_scores_mpp_v15);
                        mtl.set_buf(enc, b_idx_q, 0, 0); mtl.set_buf(enc, shared_idx_k, 0, 1);
                        mtl.set_buf(enc,b_idx_w,base*32*2,2); mtl.set_buf(enc, b_idx_scores, 0, 3);
                        mtl.set_bytes(enc, &IP, sizeof(IP), 4);
                        mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 5);
                        mtl.disp_tg(enc, MTLSizeMake((comp_len + 63) / 64, 1, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        mtl.set_pso(enc, PSO_indexer_scores_mma);
                        mtl.set_buf(enc, b_idx_q, 0, 0);
                        mtl.set_buf(enc, shared_idx_k, 0, 1);
                        mtl.set_buf(enc,b_idx_w,base*32*2,2); mtl.set_buf(enc, b_idx_scores, 0, 3);
                        mtl.set_bytes(enc, &IP, sizeof(IP), 4);
                        mtl.set_buf(enc, b_tree_idx_k, shared_alt_idx_off, 5);
                        mtl.set_buf(enc, b_dummy, 0, 6);
                        mtl.set_buf(enc, b_dummy, 0, 7);
                        mtl.disp_tg(enc, MTLSizeMake((comp_len + 63) / 64, cur_M, 1), MTLSizeMake(128, 1, 1));
                    }
                    if(overlap_query)project_query();
                    membar(mtl, enc);
                }
                const bool wide_selection=cur_M<=12u && comp_len>shared_topk_len;
                {
                mtl.set_pso(enc,wide_selection?PSO_idx93_1024_11_1_1_0:PSO_exact_index_select);
                mtl.set_buf(enc, b_idx_scores, 0, 0); mtl.set_buf(enc, b_idx_topk, 0, 1);
                mtl.set_bytes(enc, &IP, sizeof(IP), 2);
                mtl.set_buf(enc, b_dummy, 0, 3);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(wide_selection?1024u:256u, 1, 1));
                }
                membar(mtl, enc);
            }

            // Any change to the selected indices or their KV source
            // invalidates the gather before it is considered for reuse.
            if(do_kv_src || do_idx_src || L.is_index_source || L.is_kv_source)ready318=false;
            // WAVE 6: CSA2 Attention WITH FUSED INVERSE-ROPE (8-SG Split-K for M<=8, 32x64 MMA for M>=16!)
            {
                bool use_linear_win = (!direct_ring && cur_M > 1u);
                uint32_t win_base = (need_win_concat ? old_start : (use_linear_win ? cur_start_pos : 0u));
                id<MTLBuffer> win_buf = (need_win_concat ? b_win_concat : (use_linear_win ? b_kv_norm : C.win_kv));
                // A row's numerical reduction order is set by its position.
                // If the batch straddles the changeover, retain the sparse
                // result for every early row including branches of the tree.
                const uint32_t boundary=ratio*96u;
                bool use_tiles=fast_attention && direct_ring && topk_comp>=96u && topk_comp<=512u &&
                   b_idx_scores.length>=size_t(cur_M)*64u*640u*sizeof(float);
                if(use_tiles){
                    AttnParams AP{cur_M,64,512,128,comp_len,topk_comp,cur_start_pos,0,0,1.0f/std::sqrt(512.0f),tree_trunk,leaf_depth,shared_alt_comp_pos};
                    uint32_t count=(128u+topk_comp+31u)&~31u;
                    if(direct102)AP.win_base_pos=ratio;
                    // Even the first position needs the full window and
                    // 512 compressed keys. This also covers tree leaves.
                    const bool full_tiles=topk_comp==512u && cur_start_pos+1u>=512u*ratio;
                    const bool qfast=full_tiles;
                    const bool vnarrow=full_tiles && cur_M<=2u;
                    const bool pack318=full_tiles && qfast && mtl.ordered && !direct102 && cur_M<=12u;
                    const bool query318=pack318 && ready318;
                    if(pack318 && !ready318){
                        // The first query still reads the source while
                        // gathering. Its existing barrier protects the
                        // value pass and all following queries.
                        mtl.set_pso(enc,PSO_pack318_8_1);
                        mtl.set_buf(enc,shared_comp_kv,0,0);
                        mtl.set_buf(enc,b_idx_topk,0,1);
                        mtl.set_buf(enc,b_tree_comp_kv,shared_alt_comp_off,2);
                        mtl.set_buf(enc,packed_rows,0,3);
                        mtl.set_bytes(enc,&AP,sizeof(AP),4);
                        mtl.disp_tg(enc,MTLSizeMake(1u,256u,cur_M),MTLSizeMake(64u,2u,1u));
                        ready318=true;
                    }
                    if(query318)mtl.set_pso(enc,PSO_read318_8_1);
                    else if(direct102)mtl.set_pso(enc,PSO_q101_2_1_8_2_0);
                    else mtl.set_pso(enc,qfast?PSO_q94_2_1_8_2_0_0:PSO_qa_2_1);
                    mtl.set_buf(enc,b_q,0,0);
                    mtl.set_buf(enc,win_buf,0,1);
                    mtl.set_buf(enc,query318?packed_rows:shared_comp_kv,0,2);
                    mtl.set_buf(enc,b_idx_topk,0,3);
                    mtl.set_buf(enc,b_tree_comp_kv,shared_alt_comp_off,4);
                    mtl.set_buf(enc,b_idx_scores,0,5);
                    mtl.set_bytes(enc,&AP,sizeof(AP),6);
                    if(direct102)mtl.disp_tg(enc,MTLSizeMake((count+31u)/32u,8u,cur_M),MTLSizeMake(64u,1,1));
                    else mtl.disp_tg(enc,MTLSizeMake(qfast?20u:count/16,8,cur_M),MTLSizeMake(qfast?64u:32u,1,1));
                    membar(mtl,enc);
                    mtl.set_pso(enc,PSO_tile_softmax);
                    mtl.set_buf(enc,b_idx_scores,0,0);
                    mtl.set_buf(enc,L.attn_sink,0,1);
                    mtl.set_bytes(enc,&AP,sizeof(AP),2);
                    mtl.disp_tg(enc,MTLSizeMake(64,cur_M,1),MTLSizeMake(32,1,1));
                    membar(mtl,enc);
                    if(pack318)mtl.set_pso(enc,vnarrow?PSO_few318_8_1:PSO_many318_8_1);
                    else if(direct102)mtl.set_pso(enc,cur_M<=2u?PSO_v101_2_2_2_1_0:PSO_v101_4_2_2_0_0);
                    else mtl.set_pso(enc,vnarrow?PSO_v94_2_2_5_1_0:PSO_va_4_2);
                    mtl.set_buf(enc,b_idx_scores,0,0);
                    mtl.set_buf(enc,win_buf,0,1);
                    mtl.set_buf(enc,pack318?packed_rows:shared_comp_kv,0,2);
                    mtl.set_buf(enc,b_idx_topk,0,3);
                    mtl.set_buf(enc,b_tree_comp_kv,shared_alt_comp_off,4);
                    mtl.set_buf(enc,freqs,0,5);
                    mtl.set_buf(enc,b_attn_o,base*64*512*2,6);
                    mtl.set_bytes(enc,&AP,sizeof(AP),7);
                    if(direct102)mtl.disp_tg(enc,cur_M<=2u?MTLSizeMake(4,32,cur_M):MTLSizeMake(32,2,cur_M),MTLSizeMake(256,1,1));
                    else mtl.disp_tg(enc,vnarrow?MTLSizeMake(4,32,cur_M):MTLSizeMake(32,2,cur_M),MTLSizeMake(256,1,1));
                    membar(mtl,enc);
                }
                if(use_tiles && !(mtl.ordered && cur_start_pos+1u<boundary)){
                    // All rows are complete.
                } else if (is_tree || cur_M <= 7 || topk_comp == 0u || mtl.ordered) {
                    AttnParams AP{cur_M, 64, 512, 128, comp_len, topk_comp, cur_start_pos, uint32_t(use_linear_win), win_base, 1.0f / std::sqrt(512.0f), tree_trunk, leaf_depth, shared_alt_comp_pos};
                    if(use_tiles)AP.stop_at=boundary;
                    if(direct102)AP.win_base_pos=ratio;

                    const bool short44=direct_ring && topk_comp==0u && cur_M<=12u;
                    const bool full44=short44 && cur_start_pos>=127u;
                    if(direct102)mtl.set_pso(enc,cur_start_pos>=127u?PSO_partial100_2_2_1_0_0:PSO_partial100_4_0_0_0_0);
                    else mtl.set_pso(enc,short44?(full44?PSO_short44_2_0_1_1:PSO_short44_4_0_0_0):PSO_csa2_sparse_attn_decode_v4);
                    mtl.set_buf(enc, b_q, 0, 0);
                    mtl.set_buf(enc, win_buf, 0, 1);
                    mtl.set_buf(enc, shared_comp_kv, 0, 2);
                    mtl.set_buf(enc, b_idx_topk, 0, 3);
                    mtl.set_buf(enc, L.attn_sink, 0, 4);
                    mtl.set_buf(enc, freqs, 0, 5);
                    mtl.set_buf(enc,b_attn_o,base*64*512*2,6);
                    mtl.set_bytes(enc, &AP, sizeof(AP), 7);
                    mtl.set_buf(enc, b_tree_comp_kv, shared_alt_comp_off, 8);
                    mtl.set_buf(enc, b_dummy, 0, 9);
                    mtl.set_buf(enc, b_dummy, 0, 10);
                    mtl.disp_tg(enc, MTLSizeMake(64, cur_M, 1), MTLSizeMake(256, 1, 1));
                    membar(mtl, enc);
                } else {
                    uint32_t stride_k = ((128u + topk_comp + 63u) / 64u) * 64u;
                    uint32_t k_blks = stride_k / 64u;
                    bool use_csa2_v13 = (size_t(cfg.max_seq_len) * 4u >= size_t(64u) * stride_k * 2u);
                    if (use_csa2_v13) {
                        Csa2MmaParams CP{cur_M, 64, 512, 128, comp_len, topk_comp, cur_start_pos, uint32_t(use_linear_win), 0u, stride_k, win_base, 1.0f / std::sqrt(512.0f)};

                        mtl.set_pso(enc, PSO_csa2_qk_64x64_mpp_v13);
                        mtl.set_buf(enc, b_q, 0, 0);
                        mtl.set_buf(enc, win_buf, 0, 1);
                        mtl.set_buf(enc, shared_comp_kv, 0, 2);
                        mtl.set_buf(enc, b_idx_topk, 0, 3);
                        mtl.set_buf(enc, b_idx_scores, 0, 4);
                        mtl.set_bytes(enc, &CP, sizeof(CP), 5);
                        mtl.set_buf(enc, b_dummy, 0, 6);
                        mtl.set_buf(enc, b_dummy, 0, 7);
                        mtl.disp_tg(enc, MTLSizeMake(k_blks, cur_M, 1), MTLSizeMake(128, 1, 1));
                        membar(mtl, enc);

                        mtl.set_pso(enc, PSO_csa2_softmax_64_v13);
                        mtl.set_buf(enc, b_idx_scores, 0, 0);
                        mtl.set_buf(enc, L.attn_sink, 0, 1);
                        mtl.set_bytes(enc, &CP, sizeof(CP), 2);
                        mtl.set_buf(enc, b_dummy, 0, 3);
                        mtl.disp_tg(enc, MTLSizeMake(64, cur_M, 1), MTLSizeMake(32, 1, 1));
                        membar(mtl, enc);

                        mtl.set_pso(enc, PSO_csa2_pv_64x64_mpp_v13);
                        mtl.set_buf(enc, b_idx_scores, 0, 0);
                        mtl.set_buf(enc, win_buf, 0, 1);
                        mtl.set_buf(enc, shared_comp_kv, 0, 2);
                        mtl.set_buf(enc, b_idx_topk, 0, 3);
                        mtl.set_buf(enc, freqs, 0, 4);
                        mtl.set_buf(enc,b_attn_o,base*64*512*2,5);
                        mtl.set_bytes(enc, &CP, sizeof(CP), 6);
                        mtl.set_buf(enc, b_dummy, 0, 7);
                        mtl.set_buf(enc, b_dummy, 0, 8);
                        mtl.disp_tg(enc, MTLSizeMake(8, cur_M, 1), MTLSizeMake(128, 1, 1));
                        membar(mtl, enc);
                    } else {
                        for (uint32_t hh = 0; hh < 64; hh += 32) {
                            Csa2MmaParams CP{cur_M, 64, 512, 128, comp_len, topk_comp, cur_start_pos, uint32_t(use_linear_win), hh, stride_k, win_base, 1.0f / std::sqrt(512.0f)};

                            mtl.set_pso(enc, PSO_csa2_qk_32x64_mma);
                            mtl.set_buf(enc, b_q, 0, 0);
                            mtl.set_buf(enc, win_buf, 0, 1);
                            mtl.set_buf(enc, shared_comp_kv, 0, 2);
                            mtl.set_buf(enc, b_idx_topk, 0, 3);
                            mtl.set_buf(enc, b_moe_sorted_out, 0, 4);
                            mtl.set_bytes(enc, &CP, sizeof(CP), 5);
                            mtl.set_buf(enc, b_dummy, 0, 6);
                            mtl.set_buf(enc, b_dummy, 0, 7);
                            mtl.disp_tg(enc, MTLSizeMake(k_blks, cur_M, 1), MTLSizeMake(128, 1, 1));
                            membar(mtl, enc);

                            mtl.set_pso(enc, PSO_csa2_softmax_32);
                            mtl.set_buf(enc, b_moe_sorted_out, 0, 0);
                            mtl.set_buf(enc, L.attn_sink, 0, 1);
                            mtl.set_bytes(enc, &CP, sizeof(CP), 2);
                            mtl.set_buf(enc, b_dummy, 0, 3);
                            mtl.disp_tg(enc, MTLSizeMake(32, cur_M, 1), MTLSizeMake(32, 1, 1));
                            membar(mtl, enc);

                            mtl.set_pso(enc, PSO_csa2_pv_32x64_mma);
                            mtl.set_buf(enc, b_moe_sorted_out, 0, 0);
                            mtl.set_buf(enc, win_buf, 0, 1);
                            mtl.set_buf(enc, shared_comp_kv, 0, 2);
                            mtl.set_buf(enc, b_idx_topk, 0, 3);
                            mtl.set_buf(enc, freqs, 0, 4);
                            mtl.set_buf(enc,b_attn_o,base*64*512*2,5);
                            mtl.set_bytes(enc, &CP, sizeof(CP), 6);
                            mtl.set_buf(enc, b_dummy, 0, 7);
                            mtl.set_buf(enc, b_dummy, 0, 8);
                            mtl.disp_tg(enc, MTLSizeMake(8, cur_M, 1), MTLSizeMake(128, 1, 1));
                            membar(mtl, enc);
                        }
                    }
                }
            }

                membar(mtl,enc);
            }
            encode_wo_a(mtl, enc, b_attn_o, L.wo_a, b_wo_a, cur_M);
            membar(mtl, enc);
            encode_fp8_linear(mtl, enc, b_wo_a, L.wo_b, b_sub_out, cur_M);
            membar(mtl, enc);

            // MEGA-FUSED hc_post_residual + hc_ffn_rms + hc_pre_rmsnorm(ffn_norm) in ONE kernel!
            {
                NormParams NP{cur_M, 5120, 1e-20f};
                if(cur_M<=12u){
                    encode_residual_strips(mtl,enc,cur_h,b_post,b_comb,nxt_pre,L.ffn_norm,
                                            nxt_h,b_inv_rms,b_x,b_attn_o,cur_M,b_sub_out);
                }else{
                    mtl.set_pso(enc, PSO_hc_post_rms_pre_norm);
                    mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                    mtl.set_buf(enc, b_post, 0, 2); mtl.set_buf(enc, b_comb, 0, 3);
                    mtl.set_buf(enc, nxt_pre, 0, 4); mtl.set_buf(enc, L.ffn_norm, 0, 5);
                    mtl.set_buf(enc, nxt_h, 0, 6); mtl.set_buf(enc, b_inv_rms, 0, 7);
                    mtl.set_buf(enc, b_x, 0, 8); mtl.set_bytes(enc, &NP, sizeof(NP), 9);
                    mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                }
                membar(mtl, enc);
            }
            std::swap(cur_h, nxt_h);
            std::swap(cur_pre, nxt_pre);

            bool fused_moe_hc = ((cur_M >= 2u || mtl.ordered) && cur_M <= 12u);
            encode_moe_ffn_concurrent(*this, enc, L, cur_h, nxt_pre, b_post, b_comb, b_x, b_sub_out, cur_M, true, fused_moe_hc, has_img_in_chunk);
            membar(mtl, enc);

            // Can we fuse FFN hc_post + NEXT layer's hc_attn_rms + hc_pre_rmsnorm(attn_norm)?
            bool fuse_next = (i + 1 < cfg.num_layers)
                          && (layers[i + 1].engram_slot < 0)
                          && !(i + 1 == 20 && do_ced_skip)
                          && !(has_mtp && (i + 1 >= cfg.num_layers-3));
            if (fuse_next) {
                if (fused_moe_hc) {
                    MoeHcFusedParams FP{cur_M, 5120, L.topk_experts, 1e-20f};
                    if(cur_M<=12u){
                        encode_residual_strips(mtl,enc,cur_h,b_post,b_comb,nxt_pre,layers[i + 1].attn_norm,
                                                nxt_h,b_inv_rms,b_x,b_attn_o,cur_M,b_sh_out,b_moe_sorted_out,L.topk_experts);
                    }else{
                        mtl.set_pso(enc,mtl.fast_rms && L.topk_experts==6 ? PSO_rs_fused_k6 :
                                    (mtl.fast_rms && L.topk_experts==3 ? PSO_rs_fused_k3 :
                                     PSO_moe_reduce_hc_post_rms_pre_norm));
                        mtl.set_buf(enc, b_moe_sorted_out, 0, 0); mtl.set_buf(enc, b_sh_out, 0, 1);
                        mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, b_post, 0, 3);
                        mtl.set_buf(enc, b_comb, 0, 4); mtl.set_buf(enc, nxt_pre, 0, 5);
                        [enc setBuffer:layers[i + 1].attn_norm offset:0 atIndex:6]; mtl.set_buf(enc, nxt_h, 0, 7);
                        mtl.set_buf(enc, b_inv_rms, 0, 8); mtl.set_buf(enc, b_x, 0, 9);
                        mtl.set_bytes(enc, &FP, sizeof(FP), 10);
                        mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                } else {
                    NormParams NP{cur_M, 5120, 1e-20f};
                    if(cur_M<=12u){
                        encode_residual_strips(mtl,enc,cur_h,b_post,b_comb,nxt_pre,layers[i + 1].attn_norm,
                                                nxt_h,b_inv_rms,b_x,b_attn_o,cur_M,b_sub_out);
                    }else{
                        mtl.set_pso(enc, PSO_hc_post_rms_pre_norm);
                        mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                        mtl.set_buf(enc, b_post, 0, 2); mtl.set_buf(enc, b_comb, 0, 3);
                        mtl.set_buf(enc, nxt_pre, 0, 4); [enc setBuffer:layers[i + 1].attn_norm offset:0 atIndex:5];
                        mtl.set_buf(enc, nxt_h, 0, 6); mtl.set_buf(enc, b_inv_rms, 0, 7);
                        mtl.set_buf(enc, b_x, 0, 8); mtl.set_bytes(enc, &NP, sizeof(NP), 9);
                        mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                }
                membar(mtl, enc);
                pre_already_ready = true;
            } else {
                if (fused_moe_hc) {
                    MoeHcFusedParams FP{cur_M, 5120, L.topk_experts, 0.0f};
                    mtl.set_pso(enc, PSO_moe_reduce_hc_post_residual);
                    mtl.set_buf(enc, b_moe_sorted_out, 0, 0); mtl.set_buf(enc, b_sh_out, 0, 1);
                    mtl.set_buf(enc, cur_h, 0, 2); mtl.set_buf(enc, b_post, 0, 3);
                    mtl.set_buf(enc, b_comb, 0, 4); mtl.set_buf(enc, nxt_h, 0, 5);
                    mtl.set_bytes(enc, &FP, sizeof(FP), 6);
                    mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
                } else {
                    NormParams NP{cur_M, 5120, 0.0f};
                    mtl.set_pso(enc, PSO_hc_post_residual);
                    mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, cur_h, 0, 1);
                    mtl.set_buf(enc, b_post, 0, 2); mtl.set_buf(enc, b_comb, 0, 3);
                    mtl.set_buf(enc, nxt_h, 0, 4); mtl.set_bytes(enc, &NP, sizeof(NP), 5);
                    mtl.disp_th(enc, MTLSizeMake(5120, cur_M, 1), MTLSizeMake(256, 1, 1));
                }
                membar(mtl, enc);
                pre_already_ready = false;
            }
            std::swap(cur_h, nxt_h);
            std::swap(cur_pre, nxt_pre);
        }

        if (!ced_encoder_only && has_mtp && (seed_mtp_kv)) {
            {
            encode_fp8_linear(mtl, enc, b_main_hidden, mtp_main_proj, b_x, cur_M);
            membar(mtl, enc);
            NormParams NP{cur_M, 5120, 1e-20f};
            mtl.set_pso(enc, PSO_rmsnorm_bf16);
            mtl.set_buf(enc, b_x, 0, 0); mtl.set_buf(enc, mtp_main_norm, 0, 1);
            mtl.set_buf(enc, b_mtp_main_x, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
            mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
            membar(mtl, enc);
            for (int s = 0; s < 3; ++s) {
                encode_fp8_linear(mtl, enc, b_mtp_main_x, mtp_layers[s].wkv, b_kv, cur_M);
                membar(mtl, enc);
                uint32_t ws = (cur_M > 128) ? (cur_M - 128) : 0;
                KvFusedParams KP{cur_M, cur_start_pos, 256, ws, 1e-20f};
                mtl.set_pso(enc, PSO_kv_norm_rope_win_write);
                mtl.set_buf(enc, b_kv, 0, 0); [enc setBuffer:mtp_layers[s].kv_norm offset:0 atIndex:1];
                mtl.set_buf(enc, freqs_swa, 0, 2); mtl.set_buf(enc, b_kv_norm, 0, 3);
                [enc setBuffer:mtp_kv_caches[s].win_kv offset:0 atIndex:4]; mtl.set_bytes(enc, &KP, sizeof(KP), 5);
                mtl.set_buf(enc, b_dummy, 0, 6); mtl.set_buf(enc, b_dummy, 0, 7);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(128, 1, 1));
                membar(mtl, enc);
            }
            }
        }

        if (!ced_encoder_only) {
            NormParams NP{cur_M, 5120, 1e-20f};
            mtl.set_pso(enc, PSO_hc_pre_rmsnorm);
            mtl.set_buf(enc, cur_h, 0, 0); mtl.set_buf(enc, cur_pre, 0, 1);
            mtl.set_buf(enc, norm_w, 0, 2); mtl.set_buf(enc, b_x, 0, 3);
            mtl.set_bytes(enc, &NP, sizeof(NP), 4);
            mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
            membar(mtl, enc);
        }

        // V13: Overlap mtp_main_proj concurrently with bf16_head (and rmsnorm concurrently with reduce_tg_argmax)!
        bool overlap_mtp_proj = (!ced_encoder_only && has_mtp && !seed_mtp_kv && cur_M <= 12u && cfg.load_lm_head);
        mtp_main_x_ready = overlap_mtp_proj;
        failed113=false;
        scoresIndexed=false;
        short113=0;
if (!ced_encoder_only && cfg.load_lm_head) {
            uint32_t n_log = (return_all_logits && cur_M <= 12) ? cur_M : 1u;
            size_t x_off = (return_all_logits && cur_M <= 12) ? 0 : size_t(cur_M - 1) * 5120 * 2;
            GemmParams P{n_log, 129280, 5120};
            if (overlap_mtp_proj) {
                encode_fp8_linear(mtl, enc, b_main_hidden, mtp_main_proj, b_sub_out, cur_M, 0);
            }
            if (n_log == 1u && greedy_only) {
                uint32_t n_tgs = (129280u + 7u) / 8u;
                mtl.set_pso(enc, PSO_bf16_head_m1_fast_argmax);
                mtl.set_buf(enc, b_x, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                mtl.set_buf(enc, b_tg_vals, 0, 2); mtl.set_buf(enc, b_tg_idxs, 0, 3);
                mtl.set_bytes(enc, &P, sizeof(P), 4);
                mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                membar(mtl, enc);

                mtl.set_pso(enc, PSO_reduce_tg_argmax);
                mtl.set_buf(enc, b_tg_vals, 0, 0); mtl.set_buf(enc, b_tg_idxs, 0, 1);
                mtl.set_buf(enc, b_argmax, 0, 2); mtl.set_bytes(enc, &n_tgs, 4, 3);
                mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            } else if (n_log >= 2u && n_log <= 12u && greedy_only) {
                static const PsoId hfa[13] = {PSO_COUNT, PSO_COUNT, PSO_bf16_head_fast_argmax_m2, PSO_bf16_head_fast_argmax_m3,
                                              PSO_bf16_head_fast_argmax_m4, PSO_bf16_head_fast_argmax_m5, PSO_bf16_head_fast_argmax_m6,
                                              PSO_bf16_head_fast_argmax_m7, PSO_bf16_head_fast_argmax_m8, PSO_bf16_head_fast_argmax_m9,
                                              PSO_bf16_head_fast_argmax_m10, PSO_bf16_head_fast_argmax_m11, PSO_bf16_head_fast_argmax_m12};
                uint32_t n_tgs = (129280u + 3u) / 4u;
                mtl.set_pso(enc, hfa[n_log]);
                mtl.set_buf(enc, b_x, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                mtl.set_buf(enc, b_tg_vals, 0, 2); mtl.set_buf(enc, b_tg_idxs, 0, 3);
                mtl.set_bytes(enc, &P, sizeof(P), 4);
                mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                membar(mtl, enc);

                mtl.set_pso(enc, PSO_reduce_tg_argmax_multi);
                mtl.set_buf(enc, b_tg_vals, 0, 0); mtl.set_buf(enc, b_tg_idxs, 0, 1);
                mtl.set_buf(enc, b_argmax, 0, 2); mtl.set_bytes(enc, &n_tgs, 4, 3);
                mtl.disp_tg(enc, MTLSizeMake(n_log, 1, 1), MTLSizeMake(256, 1, 1));
            } else {
                static const PsoId hk[13] = {PSO_COUNT, PSO_bf16_head_m1, PSO_bf16_head_m2, PSO_bf16_head_m3, PSO_bf16_head_m4,
                                             PSO_bf16_head_m5, PSO_bf16_head_m6, PSO_bf16_head_m7, PSO_bf16_head_m8,
                                             PSO_bf16_head_m9, PSO_bf16_head_m10, PSO_bf16_head_m11, PSO_bf16_head_m12};
                if(radius113>0.f && mtl.quick_sample && use_head12 && !x_off && n_log==cur_M && n_log>=1 && n_log<=12){
                    short113=n_log;
                    scoresIndexed=true;
                    // The transpose is exact. All intervals are for pruning
                    // only, and include the low bits of the BF16 weights
                    // through a conservative bound on the residual norm.
                    mtl.set_pso(enc,PSO_transpose110);
                    mtl.set_buf(enc,b_x,0,0);mtl.set_buf(enc,tr113,0,1);
                    mtl.set_bytes(enc,&n_log,sizeof(n_log),2);
                    mtl.disp_tg(enc,MTLSizeMake(20,(n_log+7)/8,1),MTLSizeMake(256,1,1));
                    mtl.barrier(enc);
                    mtl.set_pso(enc,PsoId(PSO_dot283_1+n_log-1));
                    mtl.set_buf(enc,tr113,0,0);mtl.set_buf(enc,hi113,0,1);
                    mtl.set_buf(enc,z113,0,3);
                    mtl.disp_tg(enc,MTLSizeMake(129280/16,1,1),MTLSizeMake(512,1,1));
                    mtl.barrier(enc);
                    mtl.set_pso(enc,PSO_anchor219);
                    if(scoresIndexed)mtl.set_buf(enc,scoreIndex,0,6);
                    mtl.set_buf(enc,b_x,0,0);mtl.set_buf(enc,head_w,0,1);
                    mtl.set_buf(enc,z113,0,2);mtl.set_buf(enc,bound113,0,3);
                    mtl.set_buf(enc,work113,0,4);mtl.set_bytes(enc,&radius113,4,5);
                    mtl.disp_tg(enc,MTLSizeMake(n_log,1,1),MTLSizeMake(1024,1,1));
                    mtl.barrier(enc);
                    mtl.set_pso(enc,PSO_gather108);
                    mtl.set_buf(enc,rho113,0,0);mtl.set_buf(enc,z113,0,1);
                    mtl.set_buf(enc,bound113,0,2);mtl.set_buf(enc,work113,0,3);
                    mtl.set_buf(enc,ids113,0,4);mtl.set_buf(enc,b_logits,0,5);
                    mtl.disp_tg(enc,MTLSizeMake(129280/256,n_log,1),MTLSizeMake(256,1,1));
                    mtl.barrier(enc);
                    // Only this original BF16 dot product can enter the sampler.
                    mtl.set_pso(enc,PSO_finish283);
                    mtl.set_buf(enc,side113,0,7);mtl.set_buf(enc,rho113,0,8);
                    mtl.set_buf(enc,z113,0,9);
                    if(scoresIndexed)mtl.set_buf(enc,scoreIndex,0,6);
                    if(scoresIndexed)mtl.set_buf(enc,bound113,0,5);
                    mtl.set_buf(enc,b_x,0,0);mtl.set_buf(enc,head_w,0,1);
                    mtl.set_buf(enc,work113,0,2);mtl.set_buf(enc,ids113,0,3);
                    mtl.set_buf(enc,b_logits,0,4);
                    mtl.disp_tg(enc,MTLSizeMake(1024,1,1),MTLSizeMake(128,1,1));
                }else{
                    if(use_head12) {
                        mtl.set_pso(enc,PsoId(PSO_head12_m1_g4+n_log-1u));
                        mtl.set_buf(enc,head_main[0],0,4);
                        mtl.set_buf(enc,head_side[0],0,5);
                    } else mtl.set_pso(enc,hk[n_log]);
                    mtl.set_buf(enc, b_x, x_off, 0); mtl.set_buf(enc, head_w, 0, 1);
                    mtl.set_buf(enc, b_logits, 0, 2); mtl.set_bytes(enc, &P, sizeof(P), 3);
                    mtl.disp_tg(enc, MTLSizeMake((129280 + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
                }
                if(!scoresIndexed){
                    membar(mtl, enc);

                    GemmParams AP{n_log, 129280, 1};
                    mtl.set_pso(enc, PSO_logits_argmax);
                    mtl.set_buf(enc, b_logits, 0, 0); mtl.set_buf(enc, b_argmax, 0, 1);
                    mtl.set_bytes(enc, &AP, sizeof(AP), 2);
                    mtl.disp_tg(enc, MTLSizeMake(n_log, 1, 1), MTLSizeMake(256, 1, 1));
                }
            }
            if (overlap_mtp_proj) {
                NormParams NP{cur_M, 5120, 1e-20f};
                mtl.set_pso(enc, PSO_rmsnorm_bf16);
                mtl.set_buf(enc, b_sub_out, 0, 0); mtl.set_buf(enc, mtp_main_norm, 0, 1);
                mtl.set_buf(enc, b_mtp_main_x, 0, 2); mtl.set_bytes(enc, &NP, sizeof(NP), 3);
                mtl.disp_tg(enc, MTLSizeMake(cur_M, 1, 1), MTLSizeMake(256, 1, 1));
            }
        }

        [enc endEncoding];
        auto blit=[cb blitCommandEncoder];
        if (!mtp_main_x_ready || !blit) {
            mtl.ordered=false;
            return -2;
        }
        [blit copyFromBuffer:b_main_hidden sourceOffset:split*15360u*2u
                    toBuffer:spare.hidden destinationOffset:0 size:(M-split)*15360u*2u];
        [blit copyFromBuffer:b_mtp_main_x sourceOffset:split*5120u*2u
                    toBuffer:spare.mtp_x destinationOffset:0 size:(M-split)*5120u*2u];
        [blit endEncoding];
        spare.projected=true;
        [cb commit];
        [cb waitUntilCompleted];
        if (eng_grp) dispatch_group_wait(eng_grp, DISPATCH_TIME_FOREVER);
        probe_gpu_ms = (cb.GPUEndTime - cb.GPUStartTime)*1e3;
        const auto* ids=static_cast<const int32_t*>(b_argmax.contents);
        if (!check_cb_done(cb, "Metal paired forward")) {
            wait_engram_prefetch();
            return -2;
        }
        if (std::any_of(ids,ids+M,[](int32_t id){ return uint32_t(id)>=129280u; })) {
            if (cfg.batch_decode >= 2u) {
                const bool bad0=std::any_of(ids,ids+split,[](int32_t id){ return uint32_t(id)>=129280u; });
                const bool bad1=std::any_of(ids+split,ids+M,[](int32_t id){ return uint32_t(id)>=129280u; });
                if (bad0 != bad1) {
                    std::fprintf(stderr,"[dual] Metal verification failed on lane %d\n", bad0 ? 0 : 1);
                    mtl.ordered=false;
                    return bad0 ? -3 : -4;
                }
            }
            std::fprintf(stderr,"[dual] Metal verification failed, discarding both sequences\n");
            mtl.ordered=false;
            return -2;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        mtl.ordered=false;
        if (gpu_ms_out) *gpu_ms_out = ms;
        if (!ced_encoder_only && cfg.load_lm_head) {
            uint32_t idx = (return_all_logits && cur_M <= 12) ? (cur_M - 1) : 0;
            return ((int32_t*)[b_argmax contents])[idx];
        }
        return 0;
    }
}


} // namespace ds41
