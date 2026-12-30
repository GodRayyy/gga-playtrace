import json
import zipfile
from collections import Counter


def replay(ns,paths):
    traces=decisions=0
    chains=Counter()
    after=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                last=None
                for row in rows:
                    if row['tool']=='skip':
                        continue
                    n=ns.click_count(row['tool'],row['params'])
                    if n>=2:
                        chains[name.split('/')[-3]]+=1
                        assert row['tool']=='sequence'
                        steps=row['params']['steps']
                        assert all(not s['keys'] and s['buttons'] in ([],['left']) for s in steps)
                        assert n==sum(bool(s['buttons']) for s in steps)
                    if n and last and last[0]>=2 and row['applied'] and last[1]:
                        after[row['applied']-last[1]]+=1
                    last=n,row['applied'] if row.get('ok') and not row.get('dropped') else None
    if paths:
        assert traces==48 and decisions==16135
    cases=0
    for shift in range(-1,14):
        for width in (1,2,3):
            f=400
            start=f+shift
            receipt=dict(frame=f,ok=True,tool='sequence')
            down=dict(x=330,y=82,keys=[],buttons=['left'],start_frame=start,end_frame=start+width)
            up=dict(down,buttons=[],start_frame=start+width,end_frame=start+width+1)
            tail=ns.click_tail([down,up],f,receipt)
            match=shift if 4<=shift<12 and width<=2 else None
            assert tail==match
            for issue in ('notice','dropped','error'):
                assert ns.click_tail([down,up],f,dict(receipt,**{issue:'x'})) is None
            assert ns.click_tail([dict(down,keys=['a']),up],f,receipt) is None
            assert ns.click_tail([down,dict(up,x=338)],f,receipt) is None
            cases+=6
    for tail in (None,4,5,7,8,11):
        for elapsed in (0.,.19,.2,.22,.4,.41):
            for pad in (0.,.16,.2,.38,.4,.48):
                goal=.2 if tail and tail<8 else .4 if tail else 0.
                expected=goal+.002 if max(elapsed,pad)<goal else pad
                assert ns.click_wait(tail,elapsed,pad)==expected
                cases+=1
    return dict(traces=traces,decisions=decisions,synthetic_cases=cases,left_click_sequences=dict(chains),
                next_click_frame_gaps=dict(after))
