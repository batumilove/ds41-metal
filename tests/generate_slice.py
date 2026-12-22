"""Build a private token-comparison driver. Never listens, never uses disk KV.

In partial mode the three auxiliary inputs are taken from the last three
loaded layers. Only the test engine admits this mode. In full mode all
target and draft layers use the production inputs. The source guards
require inspection before moving the checkpoint or scheduler boundaries.
"""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
dest = root/'build/slice'
dest.mkdir(exist_ok=True,parents=True)
engine=(root/'src/engine.mm').read_text()
server=(root/'src/server.mm').read_text()


def once(s, before, after):
    if s.count(before)!=1:
        raise RuntimeError('source changed at '+before[:80])
    return s.replace(before,after)


for before, after in [
    # Relocate only for the four-layer probe. The full-model probe keeps
    # the actual 4,096-row threshold and layer 8.
    ('i == 8 && M >= 4096u && encoder_checkpoint',
     '((cfg.num_layers==4 && i==2 && M>=128u) || (cfg.num_layers==40 && i==8 && M>=4096u)) && encoder_checkpoint'),
    ('cfg.num_layers == 40 || cfg.num_layers == 0','cfg.num_layers == 40 || cfg.num_layers == 4'),
    ('i == 37 || i == 38 || i == 39','i >= cfg.num_layers-3'),
    ('uint32_t slot = uint32_t(i - 37);','uint32_t slot = uint32_t(i - (cfg.num_layers-3));'),
    ('i + 1 == 37 || i + 1 == 38 || i + 1 == 39','i + 1 >= cfg.num_layers-3'),
    ('has_mtp && cfg.num_layers==40 && !order235.empty()','has_mtp && !order235.empty()'),
    ('        if (eng_grp) dispatch_group_wait(eng_grp, DISPATCH_TIME_FOREVER);\n        if(short113 && cb.status!=MTLCommandBufferStatusCompleted){',
     '        if (eng_grp) dispatch_group_wait(eng_grp, DISPATCH_TIME_FOREVER);\n        if(cb.status!=MTLCommandBufferStatusCompleted) std::abort();\n        if(short113 && cb.status!=MTLCommandBufferStatusCompleted){')
]:
    engine=once(engine,before,after)
server=server[:server.index('int main(int argc, char** argv)')]
server=once(server,'struct GenStats {','thread_local std::vector<int32_t> observed;\nstruct GenStats {')
server=once(server,'        gen_tokens.push_back(tid);','        gen_tokens.push_back(tid);\n        observed.push_back(tid);')
full=(root/'src/server.mm').read_text()
shortlist=full[full.index('        // Build zero-quantization All-ASCII'):full.index('        ds41::DS41Engine eng;')]
main=(root/'tests/slice.mm').read_text()
(dest/'engine.mm').write_text(engine)
(dest/'driver.mm').write_text(server+once(main,'        // SHORTLIST',shortlist))
# Observe the production rejection call without changing token selection.
requests=(root/'tests/paged_requests.mm').read_text()
server=once(server,'struct GenStats {',
    'thread_local unsigned packed_odd=0;\nstruct GenStats {')
reject='eng.rollback_r2_tail(verify_base + uint32_t(accepted), (pos & 1u) != 0u);'
server=once(server,reject,reject+'\n                            packed_odd += (verify_base != 0 && (pos & 1u));')
(dest/'requests.mm').write_text(server+once(requests,'        // SHORTLIST',shortlist))
