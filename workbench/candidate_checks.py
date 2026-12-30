import json
import zipfile
from collections import Counter


def replay(ns,paths):
    traces=decisions=0
    neighbors=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                previous=None
                for row in rows:
                    if row['tool']=='skip':
                        continue
                    if previous and previous['tool']=='sequence' and previous.get('applied') and row.get('applied'):
                        assert row['applied']>=previous['applied']
                        neighbors[name.split('/')[-3]]+=1
                    previous=row
    if paths:
        assert traces==48 and decisions==16135
    cases=0
    for begin in (0,4,40,200):
        dispatch=[]
        for i in range(5):
            for delta in (0,1):
                dispatch.append(dict(start_frame=begin+i*2+delta,x=3+i,y=20,keys=[],buttons=[] if delta else ['left']))
        for delay in range(1,16):
            frame=begin+delay
            receipt=dict(tool='click',ok=True,replaced=dict(tool='sequence'),frame=frame)
            match=sum(2*i>=delay for i in range(1,5))
            expected=(match,0,0) if match else None
            assert ns.interrupted_inputs(dispatch,receipt,frame)==expected
            for field in ('dropped','notice','error'):
                assert ns.interrupted_inputs(dispatch,dict(receipt,**{field:'yes'}),frame) is None
            assert ns.interrupted_inputs(dispatch,dict(receipt,frame=frame+1),frame) is None
            assert ns.interrupted_inputs(dispatch,dict(receipt,replaced={}),frame) is None
            assert ns.interrupted_inputs(dispatch,dict(receipt,ok=False),frame) is None
            cases+=7
    return dict(traces=traces,decisions=decisions,synthetic_cases=cases,replaced_or_finished=dict(neighbors))
