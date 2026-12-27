"""Reconcile one interrupted-forward trial. Timings include local copies only."""
import json
import math
from pathlib import Path
import re
import sys


def read(path):
    assert __debug__
    lines=[l for l in Path(path).read_text().splitlines() if not l.startswith('[engram]')]
    header,=[x for x in lines if x.startswith('TEST ')]
    m=re.fullmatch(r'TEST partition layers=(4|40) seed=([1-9]\d*) cut=14',header)
    assert m is not None
    layers,seed=int(m[1]),int(m[2])
    prompts=[127,258,1027]
    steps=[1,4,5,1,7,1,8,12,7,1]
    n=len(prompts)
    frames=n*(1+len(steps))
    tokens=sum(prompts)+n*sum(steps)
    byte_count=frames*80+tokens*(4+40976)
    bf16=tokens*5120
    logits=n*(1+sum(steps))*129280
    summary=(f'VERIFIED partition layers={layers} seed={seed} frames={frames} bytes={byte_count} '
             f'BF16={bf16} logits={logits} leaves=4,5 rollback=3,3')
    assert lines[-1]==summary and sum(x.startswith('VERIFIED ') for x in lines)==1
    results=[x for x in lines if x.startswith('CUT ')]
    prefixes=[x for x in lines if x.startswith('PREFIX ')]
    fingerprints=[x for x in lines if x.startswith('FRAME ')]
    assert len(results)==n and len(fingerprints)==len(prefixes)
    extra=[v for pair in zip(fingerprints,prefixes) for v in pair]
    assert results+extra==lines[lines.index(header)+1:-1]
    states=[]
    for rows in ([511,1024] if layers==40 else []):
        payload=rows*4+20*256*1024+3*2*512*4+(3*(rows//2)+rows)*1280
        states.append(dict(rows=rows,bytes=payload+80,tail=257,BF16=(128+1+3+5)*5120,
                           logits=(1+1+3+5)*129280))
    assert prefixes==['PREFIX rows={rows} bytes={bytes} tail={tail} BF16={BF16} logits={logits}'.format(**s)
                      for s in states]
    for frame,s in zip(fingerprints,states):
        marker='FRAME rows={rows} bytes={bytes} sha256='.format(**s)
        assert re.fullmatch(marker+'[0-9a-f]{64}',frame)
    times=[]
    for prompt,line in zip(prompts,results):
        sample=re.fullmatch(r'CUT prompt=(\d+) plain_s=([\d.]+) framed_s=([\d.]+)',line)
        assert sample is not None and int(sample[1])==prompt
        a,b=map(float,(sample[2],sample[3]))
        assert 0<a and 0<b and math.isfinite(a+b)
        times.append(dict(prompt=prompt,plain_s=a,framed_s=b))
    return dict(layers=layers,seed=seed,cut=14,frames=frames,frame_bytes=byte_count,
                BF16=bf16,logits=logits,leaves=9,rollback=6,local_trials=times,
                prefix_trials=states)


if __name__=='__main__':
    print(json.dumps(read(sys.argv[1]),indent=2))
