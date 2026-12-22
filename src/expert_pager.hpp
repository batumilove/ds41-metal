#pragma once
// Some diagnostic builds supply a different EngineConfig via their -I path.
#include <engine.hpp>
#include "expert_cache.hpp"
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>

namespace ds41 {

// Only a completed, single-owner GPU command buffer may enter this pager.
// Paging never changes the gate or its 384-way score computation. The CPU
// resolves a bank's missing rows between routing and the two projections.
struct ExpertPager {
    struct Part { int fd = -1; off_t offset = 0; };
    using Expert = std::array<Part,6>;
    struct Bank {
        paging::Cache cache;
        id<MTLBuffer> gate[2] = {nil,nil}, down = nil, scale[3] = {nil,nil,nil};
    };
    std::unordered_map<std::string,int> files;
    std::vector<std::vector<Expert>> layers;
    std::vector<Bank> banks;

    explicit ExpertPager(unsigned n) : layers(40), banks(n) {}
    ExpertPager(const ExpertPager&) = delete;
    ExpertPager& operator=(const ExpertPager&) = delete;
    ~ExpertPager() { for (const auto& file: files) ::close(file.second); }

    bool attach(MetalCtx& mtl, const SafetensorsRepo& repo, LayerWeights& L, const std::string& p) {
        using namespace paging;
        if (L.layer_id < 0 || L.layer_id >= 40 || L.n_routed_experts != experts ||
            L.topk_experts != 6 || !mtl.pack_scales || banks.empty()) return false;
        auto& src = layers[L.layer_id];
        src.resize(experts);
        for (unsigned e=0;e<experts;++e) {
            std::string name = p+"ffn.experts."+std::to_string(e)+".";
            static constexpr const char* suffix[] = {
                "w1.weight","w3.weight","w2.weight","w1.scale","w3.scale","w2.scale"
            };
            for (unsigned j=0;j<6;++j) {
                auto it = repo.tensors.find(name+suffix[j]);
                if (it==repo.tensors.end()) return false;
                const auto& ti = it->second;
                const bool down = j%3==2, scale = j>=3;
                if (ti.nbytes != (scale ? scale_bytes : matrix_bytes) ||
                    ti.shape.size()!=2 || ti.shape[0]!=(down ? 5120 : 2304) ||
                    ti.shape[1]!=(down ? 1152 : 2560)/(scale ? 16 : 1) ||
                    ti.dtype!=(scale ? DType::F8_E8M0 : DType::I8)) return false;
                auto found = files.find(ti.file);
                if (found==files.end()) {
                    int fd = ::open((repo.model_dir+"/"+ti.file).c_str(), O_RDONLY|O_CLOEXEC);
                    if (fd<0) return false;
                    if (::fcntl(fd, F_NOCACHE, 1)<0) { ::close(fd); return false; }
                    found = files.emplace(ti.file,fd).first;
                }
                src[e][j] = {found->second,off_t(ti.data_offset)};
            }
        }
        auto& b = banks[L.layer_id % banks.size()];
        if (!b.down) {
            for (auto& g:b.gate) g=mtl.alloc_shared(experts*matrix_bytes);
            b.down=mtl.alloc_shared(experts*matrix_bytes);
            for (auto& s:b.scale) s=mtl.alloc_shared(experts*packed_scale_bytes);
        }
        L.exp_w1=b.gate[0]; L.exp_w3=b.gate[1]; L.exp_w2=b.down;
        L.exp_s1=L.view1=b.scale[0];
        L.exp_s3=L.view3=b.scale[1];
        L.exp_s2=L.view2=b.scale[2];
        // The high bit selects the optional two-bit code. Keep it clear:
        // the four-bit code covers all scales and has a fixed slot pitch.
        for (unsigned e=0;e<experts;++e) L.idx13[e]=L.idx2[e]=e*packed_scale_bytes;
        L.gates_paired=true;
        return true;
    }

    static bool read_part(Part part, uint8_t* dst, size_t bytes) {
        while (bytes) {
            auto n = ::pread(part.fd, dst, bytes, part.offset);
            if (n<0 && errno==EINTR) continue;
            if (n<=0) return false;
            bytes-=size_t(n);
            dst+=n;
            part.offset+=n;
        }
        return true;
    }
    static bool read_one(const Expert& src, Bank& bank, unsigned slot, uint8_t* tmp) {
        using namespace paging;
        auto pair = static_cast<uint8_t*>(bank.gate[slot/192].contents) + (slot%192)*2*matrix_bytes;
        for (unsigned j=0;j<2;++j) {
            if (!read_part(src[j],tmp,matrix_bytes)) return false;
            pair_gate(pair,tmp,j);
        }
        if (!read_part(src[2],static_cast<uint8_t*>(bank.down.contents)+slot*matrix_bytes,matrix_bytes))
            return false;
        for (unsigned j=0;j<3;++j) {
            auto dst = static_cast<uint8_t*>(bank.scale[j].contents) + slot*packed_scale_bytes;
            if (!read_part(src[3+j],tmp,scale_bytes) || !pack_scales(dst,tmp)) return false;
        }
        return true;
    }
    bool resolve(unsigned layer, uint32_t* ids, size_t count, size_t stride) {
        if (banks.empty() || layer>=layers.size() || layers[layer].empty()) return false;
        auto& bank = banks[layer % banks.size()];
        const auto& src = layers[layer];
        return bank.cache.remap(layer,ids,count,stride,[&](const paging::Cache::Miss* todo,unsigned n){
            std::atomic<bool> ok{true};
            const unsigned workers = std::min(n,8u);
            auto* status = &ok;
            dispatch_apply(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t lane) {
                auto* tmp = static_cast<uint8_t*>(std::malloc(paging::matrix_bytes));
                if (!tmp) { status->store(false); return; }
                for (unsigned i=unsigned(lane); i<n && status->load(); i+=workers) {
                    if (!read_one(src[todo[i].expert], bank, todo[i].slot, tmp)) status->store(false);
                }
                std::free(tmp);
            });
            return ok.load();
        });
    }
};

} // namespace ds41
