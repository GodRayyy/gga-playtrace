import json
import zipfile
from collections import Counter


def replay(ns,paths):
    traces=decisions=0
    timed=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                for a,b,c in zip(rows,rows[1:],rows[2:]):
                    if any(s['mode']!='act' for s in (a,b,c)):
                        continue
                    if not all(ns.confirmed_click(dict(x,frame=x.get('applied')),y['frame'],{},0.)
                               and .19<=y['t']-x['t']<=1.21 for x,y in ((a,b),(b,c))):
                        continue
                    if b.get('screen')!=c.get('screen'):
                        timed[name.split('/')[-3]]+=1
    if paths:
        assert traces==48 and decisions==16135
    n=0
    for click in ('Click','Tapping','tap','Clicks'):
        for phrase in ('','Hold to draw','release it','aim at it','held down','steering'):
            assert ns.discrete_pointer(click+' the tile. '+phrase)==(not phrase)
            n+=1
    prior=.6,b'old',None,'click 200 200'
    for i in range(1,21):
        age=i*.1
        t=.6+age
        new=t,b'new',None,'click 100 100'
        assert bool(ns.feedback_window(prior,new,t,None,b'new'))==(2<=i<=12)
        n+=1
    return dict(traces=traces,decisions=decisions,synthetic_cases=n,possible_windows=dict(timed))
