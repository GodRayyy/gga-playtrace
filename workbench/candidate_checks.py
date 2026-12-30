import json
import zipfile
from collections import Counter
from itertools import product


def replay(ns,paths):
    traces=decisions=0
    possible=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                last=None
                for k,row in enumerate(rows):
                    if row.get('mode')=='turn':
                        last=k
                    elif row.get('mode')!='turn-wait':
                        last=None
                    elif last is not None and row.get('pending') and not rows[k-1].get('pending'):
                        assert k>last
                        possible[name.split('/')[-3]]+=1
                        last=None
    if paths:
        assert traces==48 and decisions==16135
    cases=eligible=0
    for n,on,queued,ready,when,moves,ctl in product((0,2,3,8),(True,False),(True,False),(True,False),
                                                  (.5,1.,1.2),(0,1,2),(False,True)):
        actual=ns.inherited_stall(n,on,[] if queued else None,1. if ready else None,when,moves,ctl)
        target=(n in (3,8) and on and not queued and ready and when in (1.,1.2) and moves>0 and not ctl)
        assert actual==target
        cases+=1
        eligible+=int(actual)
    assert eligible==8
    return dict(traces=traces,decisions=decisions,synthetic_cases=cases,settled_requests=dict(possible))
