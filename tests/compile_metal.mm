// Compile the same Metal source and pipeline descriptors used by the server.
// This test reads no model files and submits no command buffers.
#include "metal_ctx.hpp"
#include <cassert>
#include <set>
#include <string>

int main() { @autoreleasepool {
    ds41::MetalCtx ctx;
    if(!ctx.init("shaders/ds41.metal"))return 1;
    ctx.prewarm_all_psos();
    std::set<std::string> names;
    for(uint32_t i=0;i<ds41::PSO_COUNT;i++) {
        assert(ctx.pso_owned[i] && ctx.pso_fast[i]==ctx.pso_owned[i]);
        assert(ctx.pso_owned[i].threadExecutionWidth==32);
        assert(ctx.pso_owned[i].maxTotalThreadsPerThreadgroup>=32);
        assert(names.emplace(ds41::kPsoNames[i]).second);
    }
    assert(ctx.all_buf_cnt==0 && ctx.imp.ready);
    std::printf("VERIFIED %zu pipelines, pack_scales=%d, no dispatches\n",names.size(),int(ctx.pack_scales));
    return 0;
}}
