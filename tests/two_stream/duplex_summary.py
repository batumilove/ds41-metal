"""Validate complete proposed, verified and replayed two-lane decoding trials."""
import argparse
import json
import math
from pathlib import Path
import re


def read(path):
    if not __debug__:
        raise RuntimeError('Assertions required')
    lines = [l for l in Path(path).read_text().splitlines() if not l.startswith('[engram]')]
    start, = [i for i,s in enumerate(lines) if s.startswith('TEST ')]
    layers,count,seed=map(int,re.fullmatch(r'TEST layers=(\d+) count=(\d+) seed=(\d+)',lines[start]).groups())
    assert layers in (4,40) and 12<=count<=128 and seed>0
    index=start+1
    detail=[]
    total=[0.]*6
    emitted=joint=jobs=0
    for scenario in range(2):
        a,b=map(int,re.fullmatch(fr'INPUT scenario={scenario} rows=(\d+),(\d+)',lines[index]).groups())
        assert 0<a<4096-count-25 and 0<b<4096-count-12 and a!=b
        combined,solo,x,y=map(int,re.fullmatch(
            fr'PARITY scenario={scenario} joint=(\d+) solo=(\d+) commits=(\d+),(\d+)',lines[index+1]).groups())
        assert combined==min(x,y)>0 and solo==abs(x-y)
        index+=2
        joint+=combined
        jobs+=x+y
        samples=[]
        for r in (0,1):
            name,s,first,left,right,*vals=lines[index].split()
            index+=1
            assert name=='PAIR' and int(s)==scenario and int(first)==(r+scenario)%2
            left,right=int(left),int(right)
            assert x<=left<=min(count+13,x*6) and y<=right<=min(count,y*6)
            if r==0:
                emitted+=left+right
                tokens=(left,right)
            else:
                assert tokens==(left,right)
            v=list(map(float,vals))
            assert len(v)==6 and all(math.isfinite(t) and t>0 for t in v)
            for j in (0,1):
                assert 0<=v[j]-v[j+2]-v[j+4]+.00002<max(1.,.1*v[j])
            samples.append(v)
            total=[p+q for p,q in zip(total,v)]
        serial,paired=[sum(t[j] for t in samples) for j in (0,1)]
        detail.append(dict(prompt_lengths=[a,b],generated=tokens,paired_steps=combined,solo_steps=solo,
                           serial_ms=serial,paired_ms=paired,throughput_ratio=serial/paired))
    assert len(lines)==index+1
    rej,odd,bf,logits=map(int,re.fullmatch(
        fr'VERIFIED duplex layers={layers} emitted={emitted} joint={joint} rejects=(\d+) odd=(\d+) BF16=(\d+) logits=(\d+)',
        lines[index]).groups())
    assert 0<odd<=rej<=jobs and bf%5120==0 and logits==(bf//5120)*129280
    assert emitted+rej<=bf//5120<=6*jobs
    return dict(layers=layers,seed=seed,count=count,generated=emitted,paired_steps=joint,
                solo_steps=jobs-2*joint,rejections=rej,odd_rollbacks=odd,bf16=bf,logits=logits,
                serial_tps=2000*emitted/total[0],paired_tps=2000*emitted/total[1],
                throughput_ratio=total[0]/total[1],draft_ratio=total[2]/total[3],
                verification_ratio=total[4]/total[5],scenarios=detail,
                scope='Two straight five-slot drafts and target sampling. Excludes prefill, trees, HTTP and snapshot work.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log',type=Path)
    print(json.dumps(read(parser.parse_args().log),indent=2))
