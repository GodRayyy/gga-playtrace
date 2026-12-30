import json
import zipfile
from itertools import product


def replay(ns,paths):
    traces=decisions=near=0
    for path in paths:
        with zipfile.ZipFile(path)as z:
            for name in sorted(p for p in z.namelist()if p.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                recent=[]
                for r in rows:
                    p=r['params']
                    if (r['tool']!='click' or p.get('button','left')!='left'
                            or r.get('dropped') or not r.get('ok')):
                        recent=[]
                        continue
                    recent=(recent+[(p['x'],p['y'])])[-4:]
                    near+=int(ns.cluster(recent))
    if paths:
        assert traces==48 and decisions==16135
    n=0
    for x,y,gap,nsteps in product((0,20,400,980,999),(0,498,999),(0,1,23,24,25,72),range(2,7)):
        points=[(x,y)]*(nsteps-1)+[(x+gap,y)]
        assert ns.cluster(points)==(gap<=24 and nsteps in (4,5))
        assert ns.same_area(points[-1],points[0])==(gap<=24)
        n+=1
    for size in ((200,160),(480,320),(1280,720)):
        w,h=size
        old=ns.Image.new('RGB',size,'gray')
        new=old.copy()
        for x in [16,32]:
            for y in [16,33,46]:
                new.paste((0,0,0),(x,y,x+4,y+5))
                for test in [True,False]:
                    target=(w-1,h-1) if test else (x,y)
                    assert ns.remote_ink(old,new,target,None)==test
                    assert not ns.remote_ink(old,old,target,None)
                    assert not ns.remote_ink(old,new,target,(0,y+1,w,h))
                    n+=1
                old=new
                new=old.copy()
    return dict(traces=traces,decisions=decisions,nearby_clicks_pixels=near,synthetic_cases=n)
