import json
import zipfile
from collections import Counter

import numpy as np


def simplify(step):
    p=step['params']
    if step['tool']=='click':
        return f"click {p['x']} {p['y']}"
    if step['tool']=='drag':
        return 'drag '+' '.join(str(p[x]) for x in ('x1','y1','x2','y2'))
    if step['tool']=='press_key':
        return f"tap {p['key']}"
    if step['tool']=='sequence':
        for sub in p['steps']:
            if sub.get('buttons') and 'x' in sub and 'y' in sub:
                return f"click {sub['x']} {sub['y']}"
            if sub.get('keys'):
                return 'tap '+sub['keys'][0]


def replay(ns,paths):
    total=episodes=actor=requests=edges=0
    by_game=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/trace.json')):
                trace=json.loads(z.read(name))
                graph=ns.Routes()
                episodes+=1
                total+=len(trace)
                indices=[i for i,s in enumerate(trace) if s['tool']!='skip' and s['mode']!='open']
                for i,j in zip(indices,indices[1:]):
                    start,end=trace[i],trace[j]
                    cmd=simplify(start)
                    if cmd and start['ok'] and j+1<len(trace):
                        src,dst=trace[i+1]['screen'],trace[j+1]['screen']
                        graph.record(trace[j+1]['t'],src,cmd,dst,src==dst)
                        edges+=1
                    if j+1<len(trace) and trace[j+1]['mode']=='act':
                        actor+=1
                        now=trace[j+1]
                        if graph.evidence(now['t'],now['screen']):
                            requests+=1
                            by_game[name.split('/')[-3]]+=1
    if paths:
        assert episodes==48 and total==16135 and requests>0 and edges>0
    m=ns.ActionMemory()
    a=np.zeros((54,96),np.float32)
    b=a.copy()
    b[18:42,30:50]=1.
    entry={'cmd':'click 220 481','commit':0.}
    for i in range(2):
        obj=dict(entry)
        m.see(float(i),a,'fixed',obj,False)
        m.see(float(i)+.4,a,'fixed',obj,False)
    assert 'almost no' in m.routes.evidence(1.5,m.state)
    assert not m.routes.evidence(100.,m.state)
    m.see(2.,b,'fixed',dict(entry),True)
    assert not m.routes.evidence(2.,m.state)
    m.see(2.4,b,'fixed',None,False)
    assert len(m.routes.edges)==2
    m.see(2.6,a,'cropped',None,False)
    assert not m.routes.edges
    for i in range(2):
        m.routes.record(4*i,1,'tap a',2,False)
        m.routes.record(4*i+1,2,'tap b',1,False)
    assert 'back within' in m.routes.evidence(6,1)
    for i in range(4):
        m.routes.record(6+i,i+1,'tap x',i+2,False)
    assert 'away for' in m.routes.evidence(12,1)
    return dict(traces=episodes,decisions=total,synthetic_cases=7,
                exact_image_proxy=dict(edges=edges,sampled_actors=actor,recalls=requests,by_game=dict(by_game)))
