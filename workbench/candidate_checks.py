import json
import zipfile
from collections import Counter


def replay(ns,paths):
    traces=decisions=0
    choices=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(i for i in z.namelist() if i.endswith('/trace.json')):
                traces+=1
                rows=json.loads(z.read(name))
                decisions+=len(rows)
                for a,b,c in zip(rows,rows[1:],rows[2:]):
                    if (a.get('tool') not in ('press_key','click','scroll') or not a.get('ok')
                            or a.get('dropped') or a.get('applied')!=b.get('frame')
                            or b.get('frame') is None or c.get('frame') is None):
                        continue
                    record=dict(t=b['t'],end=b['t']+.1,frame=b['frame'],crop=None,size=(1,1))
                    if ns.frame_window(record,c['t'],c['frame'],None,(1,1)):
                        choices[a['tool']]+=1
    if paths:
        assert traces==48 and decisions==16135
    checks=0
    for i in range(1,45):
        record=dict(t=1.,end=1.35,frame=20,crop=None,size=(640,480))
        t=1+i/5
        assert ns.frame_window(record,t,20+4*i,None,(640,480))==(2<=i<=14)
        assert not ns.frame_window(record,t,20,None,(640,480))
        assert not ns.frame_window(record,t,20+4*i,(0,0,120,40),(640,480))
        checks+=3
    return dict(traces=traces,decisions=decisions,adjacent=dict(choices),synthetic_cases=checks)
