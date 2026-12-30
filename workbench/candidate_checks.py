from collections import Counter,deque
from types import SimpleNamespace
import json
import zipfile
import numpy as np


def test_pair(dx,dy):
    a=np.zeros((120,200,3),np.int16)
    a[54:66,95:105]=(201,60,155)
    b=np.roll(a,(dy,dx),(0,1))
    actor=SimpleNamespace(x=round((99+dx)*999/199),y=round((59+dy)*999/119),w=52,h=98,n=120,
                          r=201,g=60,b=155,static=False)
    track=dict(blob=actor,seen=1.,velocity=(dx*999/199/.4,dy*999/119/.4))
    return track,a,b


def replay(ns,paths):
    traces=decisions=0
    opportunities=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/trace.json')):
                traces+=1
                rows=json.loads(z.read(name))
                decisions+=len(rows)
                delays=deque(maxlen=7)
                for a,b in zip(rows,rows[1:]):
                    if a['mode']=='act' and 0<b['t']-a['t']<=2:
                        delays.append(b['t']-a['t'])
                    if b['mode']=='act':
                        lag=ns.landing_time(delays)
                        assert .2<=lag<=.6
                        opportunities[round(lag*1000)]+=1
    if paths:
        assert traces==48 and decisions==16135 and sum(opportunities.values())>0
    checks=0
    for dx,dy in [(6,3),(-6,-2),(0,-7),(9,-3)]:
        tr,a,b=test_pair(dx,dy)
        project=lambda x,y:ns.project_tracks([tr],1.,.4,x,y,.4)
        assert project(a,b) and not project(b,b) and not project(b,a)
        assert ns.motion_line(project(a,b),.4)
        checks+=4
    return dict(traces=traces,decisions=decisions,synthetic_cases=checks,estimated_latency_ms=dict(opportunities))
