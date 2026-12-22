"""Add control switches only to the isolated prefill and decode verifier."""
from pathlib import Path

root = Path(__file__).resolve().parents[2]
src = root/'src'
out = root/'build/prefill'
out.mkdir(parents=True,exist_ok=True)


def once(s, old, new):
    if s.count(old)!=1:
        raise RuntimeError('Review changed dispatch before testing '+old[:60])
    return s.replace(old,new)


header = (src/'engine.hpp').read_text()
header = once(header,'    void wait_engram_prefetch();','''    bool original_experts = false;
    unsigned short_dispatches = 0, narrow_dispatches = 0;
    void wait_engram_prefetch();''')
impl = (src/'engine.mm').read_text()
for condition, name in [('const bool short_prefill = ', 'short_dispatches'),
                         ('const bool narrow426=', 'narrow_dispatches')]:
    begin = impl.index(condition)
    end = impl.index(';',begin)+1
    original = impl[begin:end]
    selector = condition.split()[2].split('=')[0]
    impl = once(impl, original, original.replace(condition, condition+'!eng.original_experts && ') +
                '\n        if ('+selector+') ++eng.'+name+';')
impl = once(impl,'b_x             = mtl.alloc_private_rw','b_x             = mtl.alloc_shared')
impl = once(impl,'        if (eng_grp) dispatch_group_wait(eng_grp, DISPATCH_TIME_FOREVER);\n        if(short113 && cb.status!=MTLCommandBufferStatusCompleted){',
            '''        if (eng_grp) dispatch_group_wait(eng_grp, DISPATCH_TIME_FOREVER);
        if (cb.status != MTLCommandBufferStatusCompleted) std::abort();
        if(short113 && cb.status!=MTLCommandBufferStatusCompleted){''')
(out/'engine.hpp').write_text(header)
(out/'engine.mm').write_text(impl)
