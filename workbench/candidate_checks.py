import json
import zipfile
from collections import Counter
from PIL import Image


def replay(ns,paths):
    traces=decisions=0
    opportunities=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                for a,b,c in zip(rows,rows[1:],rows[2:]):
                    if not ns.read_click(dict(a,frame=a.get('applied')),b['frame'],{}):
                        continue
                    if b.get('applied')!=c['frame'] or not b.get('ok') or b.get('dropped'):
                        continue
                    if not (.19<=b['t']-a['t']<=1.21 and .19<=c['t']-b['t']<=1.21):
                        continue
                    if b.get('screen')!=c.get('screen') and all(s['mode']!='open' for s in (a,b,c)):
                        opportunities[name.split('/')[-3]]+=1
    if paths:
        assert traces==48 and decisions==16135
    cases=0
    for w,h in ((512,320),(300,500),(768,480)):
        for x,y in ((10,20),(60,80),(w//2,h-18),(w-16,h//2)):
            earlier=Image.new('L',(w,h),64)
            for d in (3,35,36,80,160):
                now=earlier.copy()
                now.paste(64+d,(x,y,x+8,y+12))
                target=(w//3,h//3)
                hit=ns.local_delta(earlier,earlier,now,target,None)
                assert bool(hit)==(d>=36)
                assert not ns.local_delta(earlier,earlier,now,(x+3,y+4),None)
                assert not ns.local_delta(now,earlier,now,target,None)
                cases+=3
    for x,y in ((0,0),(20,40),(399,299),(191,166)):
        target=x,y
        old=Image.new('L',(400,300),30)
        for delta in (0,12,13,30):
            picture=Image.new('RGB',(400,300),(30+delta,)*3)
            for age in (0.,.2,1.,20.,20.2):
                marker=(2.,None,target,old)
                assert ns.stable_repeat(marker,2.+age,-10.,target,picture.size,None,picture)==(delta<=12 and age<=20.)
                assert not ns.stable_repeat(marker,2.+age,2.+age-1.8,target,picture.size,None,picture)
                cases+=2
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
    return dict(application_checks=verified,traces=traces,decisions=decisions,synthetic_cases=cases,click_changes=dict(opportunities))
