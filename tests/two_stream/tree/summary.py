"""Reconstruct every issued and committed row, independent of the GPU."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

LENGTHS=((26913,65536),(114000,161107),(131071,131072),
         (189700,26715),(211144,189699),(262071,262070))

def lane(start, length, phase):
    events=[]
    cursor=start
    while cursor<start+length:
        remain=start+length-cursor
        step=len(events)
        k=(step+phase)%9
        alts=(1,2,1,2,1,2,1,2,0)[k] if remain>1 else 0
        trunk=min(remain,(8,4,7,4,8,5,8,8,7)[k]-alts)
        d=1+(phase+step//2)%(trunk-1) if alts else 1
        hit=(1,1,1,2,0,0,0,0,0)[k] if remain>1 else 0
        if hit:
            count=d+1
        elif k in (4,5):
            count=d
        elif k==6:
            count=1
        elif k==7:
            count=min(d+1,trunk)
        else:
            count=trunk
        assert 1<=count<=trunk and hit<=alts
        events.append((phase,step,cursor,trunk+alts,trunk,d,hit,count))
        cursor+=count
    assert cursor==start+length
    return events


def expected(layout):
    assert layout in (0,14,20)
    lines=[f'TEST-TREE layers=4 count=22 seed=500217 layout={layout}']
    totals=Counter()
    combos=Counter()
    widths=Counter()
    hits=Counter()
    for i,(a,b) in enumerate(LENGTHS):
        lines.append(f'INPUT scenario={i} rows={a},{b}')
        x,y=lane(a,35,i),lane(b,22,i+3)
        together=[a[3]+b[3]<=12 for a,b in zip(x,y)]
        j=sum(together)
        s=len(x)+len(y)-2*j
        n=sum(t[3] for t in x+y)
        bad=[t for t in x+y if not t[6] and t[7]<t[4]]
        odd=sum((t[2]+t[7])%2 for t in bad)
        assert sum(t[7] for t in x+y)==57
        for order in (0,1):
            for turn in (0,1):
                pair=order^turn
                lines.append(f'START scenario={i} order={order} paired={pair}')
                for step in range(max(len(x),len(y))):
                    merged=pair and step<len(together) and together[step]
                    if pair and step<len(together) and not merged:
                        totals['oversize_fallbacks']+=1
                    if merged:
                        w=x[step][3]+y[step][3]
                        assert w<=12
                        totals[f'pair_{x[step][3]}_{y[step][3]}']+=1
                        widths[w]+=1
                        combos[int(bool(x[step][6]))*2+int(bool(y[step][6]))]+=1
                    for side,events in enumerate([x,y]):
                        if step>=len(events):
                            continue
                        phase,slot,pos,w,t,d,hit,advance=events[step]
                        off=x[step][3] if side and merged else 0
                        lines.append(f'EVENT phase={phase} step={slot} pos={pos} w={w} t={t} d={d} hit={hit} advance={advance} offset={off}')
                        if pair and hit:
                            hits[hit,(pos+d)%2]+=1
                            totals['leaf_hits']+=1
                            totals['leaf_with_next_step']+=int(step+1<len(events))
                            totals['right_packed_hits']+=int(bool(off))
                            totals['right_packed_even']+=int(bool(off) and (pos+d)%2==0)
                            totals['right_packed_odd']+=int(bool(off) and (pos+d)%2==1)
                        if pair:
                            totals['one_leaf' if w==t+1 else 'two_leaves' if w==t+2 else 'straight']+=1
            lines.append(f'MATCH-TREE scenario={i} first={order} joint={j} solo={s} commits={len(x)},{len(y)} rows={n} tokens=57 rejects={len(bad)} odd={odd}')
            totals.update(joint=j,solo=s,evaluated=n,emitted=57,rejects=len(bad),odd=odd)
    d=totals
    d['bf16']=d['evaluated']*5120
    d['logits']=d['evaluated']*129280
    ratio=1 if layout==20 else 2
    d['cache']=sum(2*(4*1024*length+1280*((start+length)//ratio-start//ratio)
                   +4096*int(ratio==2 and (start+length)%2))
                   for pair in LENGTHS for start,length in zip(pair,(35,22)))
    d['pending']=40960*d['emitted']
    lines.append(f"VERIFIED-TREE layers=4 emitted={d['emitted']} joint={d['joint']} rejects={d['rejects']} odd={d['odd']} BF16={d['bf16']} logits={d['logits']} cache={d['cache']} pending={d['pending']}")
    assert d['emitted']==684 and d['joint']==sum(widths.values())==sum(combos.values())
    assert d['joint']*2+d['solo']==sum(d[k] for k in ('one_leaf','two_leaves','straight'))
    assert set(combos)=={0,1,2,3} and 12 in widths and len(hits)==4
    assert min(d[k] for k in ('pair_8_4','pair_4_8','pair_7_5','pair_5_7','oversize_fallbacks'))>0
    assert d['right_packed_odd']>0 and d['right_packed_even']>0
    return lines,dict(layout=layout,reference_steps=342,**d,packed_widths=widths,
                      paired_hits={k:combos[i] for i,k in enumerate(('none','right','left','both'))},
                      hit_by_slot_and_position={f'{i} {p}':hits[i,j] for i in (1,2) for j,p in enumerate(('even','odd'))})


def parse(lines):
    idx,=[i for i,x in enumerate(lines) if x.startswith('TEST-TREE ')]
    assert not any(x.startswith(('INPUT ','EVENT ','START ','MATCH','VERIFIED')) for x in lines[:idx])
    layout=int(re.fullmatch(r'TEST-TREE layers=4 count=22 seed=500217 layout=(0|14|20)',lines[idx])[1])
    want,summary=expected(layout)
    for i,(x,y) in enumerate(zip(want,lines[idx:])):
        if x!=y:
            raise AssertionError((i,x,y))
    assert len(lines)-idx==len(want)
    return summary


def test():
    for layout in (0,14,20):
        lines,t=expected(layout)
        assert parse(lines)==t
        malformed=[lines[:-1],lines+[lines[-1]],lines[1:],lines[:3]+lines[4:]]
        for key in ['offset','w','t','d','hit','pos','advance','step','paired','joint','odd','tokens','logits','cache','pending']:
            bad=re.sub(r'\b'+key+r'=\d+',key+'=999994', '\n'.join(lines),count=1).splitlines()
            assert bad!=lines
            malformed.append(bad)
        for trial in malformed:
            try:parse(trial)
            except (AssertionError,ValueError):continue
            raise RuntimeError('accepted invalid result')
        print('simulated',layout,len(lines),'records',len(malformed),'negative controls')
    print('expected events per layout',json.dumps(t))


if __name__=='__main__':
    assert __debug__
    if sys.argv[1:]==['test']:
        test()
    else:
        reports=[parse([l for l in Path(f).read_text().splitlines() if not l.startswith('[engram]')]) for f in sys.argv[1:]]
        assert len(reports)==len({r['layout'] for r in reports})>0
        print(json.dumps(dict(scope='Isolated four-layer alternate-leaf checks against single-token decoding and serial tree verification. Forced proposal outcomes on synthetic histories only. Totals include both execution orders except reference_steps.',reports=reports),indent=2))
