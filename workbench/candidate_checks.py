import json
import zipfile
from collections import Counter
from itertools import product


def replay(ns,paths):
    traces=decisions=checks=0
    windows=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                starts=0
                light=False
                for i,r in enumerate(rows):
                    if not r.get('pending') or i and rows[i-1].get('pending'):
                        continue
                    light=ns.ordinary_review(starts,light,r.get('refused'),0,False,False,
                                             r['mode']=='ctl',True)
                    starts+=1
                    if light:
                        windows[name.split('/')[-3]]+=1
    if paths:
        assert traces==48 and decisions==16135
    for turns,frozen,flags in product((0,1,2,10),(0,2,3,5),product((True,False),repeat=6)):
        previous,refused,loop,changed,controller,notes=flags
        expected=turns>1 and frozen<=2 and not any(flags[:-1]) and notes
        assert ns.ordinary_review(turns,previous,refused,frozen,loop,changed,controller,notes)==expected
        checks+=1
    return dict(traces=traces,decisions=decisions,synthetic_cases=checks,
                approximate_requests=dict(windows))
