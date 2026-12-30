import json
import zipfile
import itertools
import numpy as np


def replay(ns,paths):
    traces=decisions=turns=windows=0
    for path in paths:
        with zipfile.ZipFile(path)as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                for x in rows:
                    if x['mode']=='turn' and x['ok'] and ns.mouse_turn(x['tool'],x['params']):
                        turns+=1
                    if x['mode']=='turn-wait' and x.get('turn_until') and x['t']<x['turn_until']:
                        windows+=1
    if paths:
        assert traces==48 and decisions==16135
    count=0
    for a,b,c,d,e,f in itertools.product((0,1),repeat=6):
        held=dict(buttons=['left']if a else [],keys=['KeyA']if b else [])
        state=dict(buttons=['left']if c else [],keys=['KeyA']if d else [],start_frame=40,end_frame=60)
        prog=[state]*(1+e)
        assert ns.released(44,held,.2*f,prog)==(a+b+c+d+e+f==0)
        count+=1
    for k in range(25):
        p=np.zeros((54,96),np.float32)
        t=p.copy()
        t.ravel()[:k]=.1
        s=ns.stable_release(None,12,p,p)
        s=ns.stable_release(s,16,p,t)
        s=ns.stable_release(s,20,p,p)
        assert (s[2]==3)==(k<8)
        count+=1
    return dict(traces=traces,decisions=decisions,mouse_turns=turns,settle_steps=windows,synthetic_cases=count)
