// Check all routed scale codes without initializing Metal or loading the model.
// The pager normally encounters these lazily, only on a cache miss.
#include "expert_cache.hpp"
#include "safetensors.hpp"
#include <cerrno>
#include <sys/resource.h>

using namespace ds41;
using namespace ds41::paging;

static bool check_file(const SafetensorsRepo& repo, const std::string& file,
                       const std::vector<const TensorInfo*>& scales) {
    const int fd = ::open((repo.model_dir + "/" + file).c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    bool ok = ::fcntl(fd, F_NOCACHE, 1) == 0;
    std::vector<uint8_t> bytes(scale_bytes), packed(packed_scale_bytes);
    for (const auto* s : scales) {
        if (!ok) break;
        for (size_t used = 0; used < bytes.size();) {
            auto n = ::pread(fd, bytes.data() + used, bytes.size() - used,
                             off_t(s->data_offset + used));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { ok = false; break; }
            used += size_t(n);
        }
        if (!ok || !pack_scales(packed.data(), bytes.data())) {
            std::fprintf(stderr, "Cannot read or pack %s\n", s->name.c_str());
            ok = false;
            break;
        }
        // Decode each nibble and compare against the original E8M0 byte.
        unsigned diff = 0;
        for (size_t j = 0; j < packed.size(); ++j) {
            diff |= bytes[2*j] ^ (112u + (packed[j] & 15u));
            diff |= bytes[2*j+1] ^ (112u + (packed[j] >> 4));
        }
        if (diff) {
            std::fprintf(stderr, "Scale code mismatch in %s\n", s->name.c_str());
            ok = false;
            break;
        }
    }
    ::close(fd);
    return ok;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    if (::setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_PROCESS, IOPOL_THROTTLE)) {
        std::perror("Setting background disk priority");
        return 1;
    }
    SafetensorsRepo repo;
    if (!repo.load_index(argv[1])) return 1;
    std::unordered_map<std::string, std::vector<const TensorInfo*>> files;
    for (unsigned l = 0; l < 40; ++l) {
        for (unsigned e = 0; e < experts; ++e) {
            for (int w = 1; w <= 3; ++w) {
                const auto name = "layers." + std::to_string(l) + ".ffn.experts." +
                                  std::to_string(e) + ".w" + std::to_string(w) + ".scale";
                const auto it = repo.tensors.find(name);
                if (it == repo.tensors.end()) return 1;
                const auto& s = it->second;
                if (s.dtype != DType::F8_E8M0 || s.nbytes != scale_bytes ||
                    s.shape.size() != 2 || s.shape[0] != (w == 2 ? 5120 : 2304) ||
                    s.shape[1] != (w == 2 ? 72 : 160) || repo.blocked.count(s.file)) return 1;
                files[s.file].push_back(&s);
            }
        }
    }
    uint64_t checked = 0;
    for (auto& [file, scales] : files) {
        std::sort(scales.begin(), scales.end(), [](const auto* a, const auto* b) {
            return a->data_offset < b->data_offset;
        });
        if (!check_file(repo, file, scales)) return 1;
        checked += scales.size();
        if (!(checked % (12u * experts))) {
            std::printf("Checked %llu scale tensors\n", (unsigned long long)checked);
            std::fflush(stdout);
        }
    }
    if (checked != 40u * experts * 3u) return 1;
    std::printf("VERIFIED layers=40 experts=%u tensors=%llu identical_E8M0=%llu\n",
                experts * 40u, (unsigned long long)checked,
                (unsigned long long)(checked * scale_bytes));
}
