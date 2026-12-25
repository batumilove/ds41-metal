"""Reconcile every observation from the paired expert verifier."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import fmean, median

LENGTHS = (15,16,17,64,127,255,256,257,511,1023,1024,2048)
STEPS = (1,2,3,4,5,6,7)


def read(path):
    if not __debug__:
        raise RuntimeError('Assertions required')
    lines = [l for l in Path(path).read_text().splitlines() if not l.startswith('[engram]')]
    header, = [line for line in lines if line.startswith('TEST ')]
    layers,seed,repeats = map(int,re.fullmatch(
        r'TEST layers=(\d+) seed=(\d+) repeats=(\d+)', header).groups())
    assert layers in (4,40) and seed>0 and 2<=repeats<=20 and repeats%2==0
    cases = {}
    assert sum(line.startswith('VERIFIED ') for line in lines)==1
    assert all(not line.startswith('PREFILL ') for line in lines[:lines.index(header)])
    for line in lines:
        if line.startswith('PREFILL '):
            _,m,r,first,*values = line.split()
            key=(int(m),int(r))
            assert key not in cases and first in ('0','1') and len(values)==4
            sample=list(map(float,values))
            assert all(math.isfinite(x) and x>0 for x in sample)
            cases[key]=(int(first),sample)
    assert list(cases)==[(m,i) for m in LENGTHS for i in range(repeats)]
    for m in LENGTHS:
        for i in range(repeats):
            assert cases[m,i][0]==cases[m,0][0]^(i%2)
    hidden=(sum(LENGTHS)*repeats+len(cases)*sum(STEPS))*5120
    scores=len(cases)*(1+sum(STEPS))*129280
    assert lines[-1]==f'VERIFIED prefill layers={layers} pairs={len(cases)} BF16={hidden} logits={scores}'

    def summarize(predicate, col):
        selected=[x for (m,_),(_,x) in cases.items() if predicate(m)]
        ratios=[a[col]/a[col+1] for a in selected]
        return dict(pairs=len(selected),control_s=sum(a[col] for a in selected),
                    candidate_s=sum(a[col+1] for a in selected),
                    paired_geomean=math.exp(fmean(math.log(x) for x in ratios)),
                    paired_median=median(ratios),wins=sum(x>1 for x in ratios))

    return dict(layers=layers, seed=seed, repeats=repeats, pairs=len(cases), BF16=hidden, logits=scores,
                prefill_16_255=summarize(lambda m:16<=m<256,0),
                prefill_256_1023=summarize(lambda m:256<=m<1024,0),
                unchanged_prefill=summarize(lambda m:m<16 or m>=1024,0),
                ordered_steps=summarize(lambda m:True,2),
                by_length={m:summarize(lambda n:n==m,0) for m in LENGTHS})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    args=parser.parse_args()
    print(json.dumps(read(args.path),indent=2))
