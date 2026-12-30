from collections import Counter
import zipfile
import json
import numpy as np


def replay(ns,paths):
    traces=decisions=0
    lag=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(i for i in z.namelist() if i.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                for a,b in zip(rows,rows[1:]):
                    if a.get('mode')==b.get('mode')=='act' and a.get('applied') is not None:
                        receipt=dict(a,frame=a['applied'])
                        ticks=ns.fast_receipt(a,receipt,b['frame'],4)
                        if ticks is not None:
                            assert a['frame']+4*ticks==b['frame']
                            lag[ticks]+=1
    if paths:
        assert traces==48 and decisions==16135
    first=np.zeros((54,96),dtype=np.float32)
    other=first.copy()
    other[12:22,14:24]=.4
    cases=0
    for w,h,accept in ((1024,512,True),(810,600,False),(1200,400,False),(650,910,True)):
        for gap in range(1,6):
            for streak in range(4):
                got=ns.compact_view((w,h),first,other,gap,streak)
                assert got==(accept and streak<3 and (streak>0 or gap>=3))
                cases+=1
    return dict(traces=traces,decisions=decisions,synthetic_cases=cases,intervals=dict(lag))
