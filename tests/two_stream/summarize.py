"""Validate paired diagnostics. Compare both orders together for each context
and width. Includes all instrumented iterations, never the serial sentinel.
"""
import json
import math
from pathlib import Path
from statistics import median
import sys

CONTEXTS = ((5,11), (189,263), (1023,1126), (2154,1989))
WIDTHS = ((1,1), (2,3), (4,4), (5,3), (6,6), (7,1), (3,2), (1,4), (4,5),
          (5,5), (2,2), (3,3), (8,4), (9,1), (1,11))


def parse(path):
    if not __debug__:
        raise RuntimeError('Assertions required')
    raw = [l for l in Path(path).read_text().splitlines() if not l.startswith('[engram]')]
    header, = [r for r in raw if r.startswith('TEST ')]
    assert [r for r in raw if r.startswith('VERIFIED ')] == [raw[-1]]
    def fields(line):
        pairs = line.split()[1:]
        result = dict(x.split('=',1) for x in pairs)
        assert len(result)==len(pairs)
        return result
    h = fields(header)
    v = fields(raw[-1])
    assert h['layers']==v['layers'] and h['layout']==v['layout'] and h['head']=='1'
    data = {}
    order = {}
    n = int(h['rounds'])
    assert 1<=n<=8 and 1<=int(h['layers'])<=40
    assert int(h['layout'])==0 or (int(h['layers'])==4 and int(h['layout']) in (14,20))
    rows = 0
    for line in raw:
        if not line.startswith('PAIR '):
            continue
        _, repeat, reverse, a,b, x,y, *ms = line.split()
        batch = tuple(map(int,(repeat,a,b)))
        k = (batch,int(x),int(y))
        readings=data.setdefault(k, {})
        assert reverse not in readings and len(ms)==4
        readings[reverse]=tuple(map(float,ms))
        assert all(math.isfinite(i) and i>0 for i in readings[reverse])
        order.setdefault(batch,[]).append(reverse)
        rows += int(x)+int(y)
    assert list(order)==[(i,*context) for i in range(n) for context in CONTEXTS]
    assert set(data)=={(batch,*width) for batch in order for width in WIDTHS}
    assert len(data)*2==int(v['steps']) and int(v['sentinels'])==8*n
    assert all(x==[str(k[0]%2)]*15 + [str(1-k[0]%2)]*15 for k,x in order.items())
    assert all(set(vals)=={'0','1'} for vals in data.values())
    assert rows+16*n==int(v['rows'])
    assert int(v['logits'])==int(v['rows'])*129280 and int(v['BF16'])==int(v['rows'])*5120
    totals=[sum(vals['0'][i]+vals['1'][i] for vals in data.values()) for i in range(4)]
    for key, t in zip(('serial_ms','paired_ms','gpu_serial','gpu_paired'),totals):
        assert abs(float(v[key])-t)<0.001+int(v['steps'])*.000005
    gpu_ratios=[(x['0'][2]+x['1'][2])/(x['0'][3]+x['1'][3]) for x in data.values()]
    return dict(layers=int(h['layers']),layout=int(h['layout']),seed=int(h['seed']),rounds=n,
                verified_rows=int(v['rows']),bf16=int(v['BF16']),logits=int(v['logits']),
                paired_steps=int(v['steps']),sentinels=int(v['sentinels']),
                kernel_wall_ratio=round(totals[0]/totals[1],4),
                gpu_time_ratio=round(totals[2]/totals[3],4),
                gpu_median_ratio=round(median(gpu_ratios),4))


if __name__=='__main__':
    reports=[parse(p) for p in sys.argv[1:]]
    assert reports and len({(r['layers'],r['layout'],r['seed']) for r in reports})==len(reports)
    print(json.dumps(dict(scope='Target layer and head probe. No MTP, tree, service or fresh score.',
                          reports=reports),indent=2))
