import json
import zipfile

import numpy as np


def replay(ns,paths):
    traces=decisions=slow=0
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                data=json.loads(z.read(name))
                traces+=1
                decisions+=len(data)
                slow+=sum(b['t']-a['t']>.45 for a,b in zip(data,data[1:]))
    if paths:
        assert traces==48 and decisions==16135
    rng=np.random.default_rng(7854)
    trials=0
    for n in range(1,13):
        tape=ns.CueTape()
        frame=np.full((80,128,3),22,dtype=np.int16)
        tape.add(0.,frame)
        expected=[]
        for j in range(n):
            t=.6*j+.2
            x,y=rng.integers(3,112),rng.integers(3,67)
            frame2=frame.copy()
            frame2[y:y+9,x:x+10]=rng.integers(100,255)
            tape.add(t,frame2)
            tape.add(t+.2,frame)
            expected.append(((x+5)/128,(y+4.5)/80))
            trials+=1
        seen=[(x,y) for _,_,x,y,_ in tape.recent(t+.2)]
        assert seen==expected
    return dict(traces=traces,decisions=decisions,synthetic_cases=trials,
                slow_windows=slow)
