"""Validate both execution orders, exact context/shape coverage and sentinels."""
from hashlib import sha256
from pathlib import Path
import json, math, random, re, statistics, sys

contexts=((263,334),(8931,9262),(26913,65536),(114000,161107),(131071,131072),
          (189700,26715),(211144,189699),(262071,262070))
shapes=((1,1),(2,3),(4,4),(5,3),(6,6),(7,1),(3,2),(1,4),
        (4,5),(5,5),(2,2),(3,3),(8,4),(9,1),(1,11))
def parse(lines):
    start,=[i for i,s in enumerate(lines) if s.startswith('QUERY ')]
    assert not any(s.startswith(('Q ','VERIFIED')) for s in lines[:start])
    head=re.fullmatch(r'QUERY layout=(0|14|20) layers=4 seed=519015',lines[start])
    assert head
    layout=int(head[1])
    at=start+1
    records=[]
    for ctx in contexts:
        first=[]
        for order in range(2):
            seen=[]
            for i in range(len(shapes)):
                assert at<len(lines)
                row=lines[at].split()
                at+=1
                assert len(row)==12 and row[0]=='Q'
                a,b,rev,x,y=map(int,row[1:6])
                assert rev==order and (a,b)==ctx and (x,y) in shapes and (x,y) not in seen
                assert i or (x,y)==(1,1)
                seen.append((x,y))
                timing=tuple(map(float,row[6:]))
                assert all(math.isfinite(z) and z>0 for z in timing)
                assert all(g<=w+.010001 for g,w in zip(timing[3:],timing))
                records.append((layout,ctx,rev,(x,y),timing))
            if order:assert first==seen
            first=seen
    sentinels=2*len(contexts)
    n=sentinels*(2+sum(sum(s) for s in shapes))
    assert at+1==len(lines)
    assert lines[at]==f'VERIFIED-QUERY layout={layout} steps={len(records)} sentinels={sentinels} rows={n} hidden={n*5120} logits={n*129280}'
    return layout,records

def result(records,indices=(1,2)):
    # Treat both lane orders as a pair. The CI resamples whole layout /
    # context blocks to keep shared temperature and timing effects together.
    a,b=indices
    def metric(offset):
        diffs=[]
        blocks={}
        for layout,context,order,shape,t in records:
            before,after=t[offset+a],t[offset+b]
            blocks.setdefault((layout,context),[]).append(math.log(before/after))
            diffs.append(1000*(before-after))
        means=[statistics.fmean(v) for v in blocks.values()]
        mu=math.exp(statistics.fmean(means))
        rng=random.Random(519219)
        dist=sorted(math.exp(statistics.fmean(rng.choices(means,k=len(means)))) for _ in range(3000))
        return dict(speedup=round(mu,6),block_ci95=[round(dist[i],6) for i in (74,2924)],
                    saved_us_median=round(statistics.median(diffs),3),wins=sum(z>0 for z in diffs))
    assert records
    return dict(steps=len(records),wall=metric(0),gpu=metric(3))

def summarize(paths):
    info,all_rows,layouts={},[],set()
    for path in paths:
        data=path.read_bytes()
        layout,rows=parse([l for l in data.decode().splitlines() if not l.startswith('[engram]')])
        assert layout not in layouts
        layouts.add(layout)
        all_rows.extend(rows)
        info[str(path)]=dict(sha256=sha256(data).hexdigest(),layout=layout,**result(rows))
    assert layouts=={0,14,20}
    rows=len(paths)*2*len(contexts)*(2+sum(sum(s) for s in shapes))
    return dict(scope='Four-layer target and full head, synthetic KV histories and prescribed widths. Serial runs first. The two paired paths alternate order. No fleet capacity or generation claim.',
                files=info,hidden=rows*5120,logits=rows*129280,sentinels=len(paths)*2*len(contexts),
                paired=result(all_rows),vs_serial_descriptive=result(all_rows,(0,2)),
                first=[result([r for r in all_rows if r[2]==o]) for o in (0,1)],
                by_width={w:result([r for r in all_rows if sum(r[3])==w]) for w in sorted(set(map(sum,shapes)))},
                by_context={str(c):result([r for r in all_rows if r[1]==c]) for c in contexts})

def test():
    lines=['QUERY layout=14 layers=4 seed=519015']
    for a,b in contexts:
        for rev in range(2):
            for x,y in shapes:
                lines.append(f'Q {a} {b} {rev} {x} {y} 4 3 2 3.9 2.9 1.9')
    n=(2+sum(map(sum,shapes)))*16
    lines.append(f'VERIFIED-QUERY layout=14 steps=240 sentinels=16 rows={n} hidden={n*5120} logits={n*129280}')
    layout,records=parse(lines)
    assert layout==14 and len(records)==240 and result(records)['wall']['speedup']==1.5
    malformed=[lines[:-1],lines+[lines[-1]],lines[1:],lines[:5]+lines[6:],
               lines[:2]+lines[1:],lines[:16]+[lines[18],lines[17],lines[16]]+lines[19:]]
    for idx in range(12):
        r=lines[2].split()
        r[idx]='nan' if idx>=6 else '997'
        malformed.append(lines[:2]+[' '.join(r)]+lines[3:])
    for key in ('layout','steps','sentinels','rows','hidden','logits'):
        malformed.append(lines[:-1]+[lines[-1].replace(key+'=',key+'=1')])
    for trial in malformed:
        try:parse(trial)
        except (AssertionError,ValueError):continue
        raise RuntimeError('Malformed input accepted')
    print('negative cases',len(malformed),'verified')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    if sys.argv[1:]==['test']:test()
    else:print(json.dumps(summarize(list(map(Path,sys.argv[1:]))),indent=2))
