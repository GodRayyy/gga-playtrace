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
        items={chr(65+i):v for i,v in enumerate(points)}
        assert ns.read_choice('X',items) is None
        assert ns.read_choice('C A',items) is None
        assert ns.read_choice(chr(64+nsteps),items)==points[-1]
        n+=1
    return dict(traces=traces,decisions=decisions,nearby_clicks_pixels=near,synthetic_cases=n)
