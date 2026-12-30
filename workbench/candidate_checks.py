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
                    if not all(ns.read_click(dict(x,frame=x.get('applied')),y['frame'],{},0.)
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
    verified=0
    for frame in (4,20,744,1440):
        for x,y in ((5,15),(33,38),(300,0),(0,0)):
            state=dict(keys=[],buttons=['left'],pointer=[x,y])
            ack=dict(ok=True,tool='click',frame=frame)
            step=dict(buttons=['left'],keys=[],x=x,y=y,start_frame=frame,end_frame=frame+2)
            up=dict(buttons=[],keys=[],x=None,y=None,start_frame=frame+2,end_frame=frame+202)
            assert ns.read_click(ack,frame,state,.1,[step,up])
            assert not ns.read_click(ack,frame,state,.1,[step])
            assert not ns.read_click(ack,frame,state,.1,[step,dict(up,buttons=['left'])])
            assert not ns.read_click(ack,frame,state,.3,[step,up])
            verified+=4
    return dict(application_checks=verified,traces=traces,decisions=decisions,synthetic_cases=n,possible_windows=dict(timed))
