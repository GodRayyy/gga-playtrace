import json
import zipfile
from collections import Counter
import numpy as np


def replay(ns, paths):
    traces=decisions=0
    timed=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/trace.json')):
                traces+=1
                rows=json.loads(z.read(name))
                decisions+=len(rows)
                for a,b,c in zip(rows,rows[1:],rows[2:]):
                    if any(r['mode']!='act' for r in (a,b,c)):
                        continue
                    if not .19<=c['t']-b['t']<=1.21:
                        continue
                    if all(ns.applied_click(dict(r,frame=r.get('applied')),s.get('frame')) for r,s in ((a,b),(b,c))):
                        timed[name.split('/')[-3]]+=1
    if paths:
        assert traces==48 and decisions==16135
    a=np.zeros((54,96),np.float32)
    b=a.copy()
    b[25:29,46:50]=.2
    cases=[(a,.5,.5,False),(b,.5,.5,True),(b,.2,.9,False),(a+.18,.5,.5,False)]
    for cur,x,y,want in cases:
        assert ns.focused_delta(a,a,cur,x,y)==want
    assert ns.applied_click(dict(ok=True,tool='click',frame=4),4)
    return dict(traces=traces,decisions=decisions,synthetic_cases=len(cases)+1,click_pairs=dict(timed))
