import json
import math
import zipfile
from collections import Counter


def replay(ns,paths):
    traces=observations=eligible=0
    coverage=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/trace.json')):
                traces+=1
                trace=json.loads(z.read(name))
                observations+=len(trace)
                old=sent=None
                quiet=0
                checked=-100.
                for s in trace:
                    quiet=quiet+1 if old==s['screen'] else 0
                    old=s['screen']
                    if s['tool']=='skip':
                        continue
                    params=s['params']
                    again=sent==params
                    sent=params
                    if s['tool']!='click' or params.get('button','left')!='left':
                        continue
                    if ns.may_zoom(s['mode'],quiet,s['t'],checked,again):
                        eligible+=1
                        checked=s['t']
                        coverage[name.split('/')[-3]]+=1
    if paths:
        assert traces==48 and observations==16135 and eligible>0
    checked=0
    for w,h in [(1600,1000),(1280,720),(801,481),(331,213),(266,163)]:
        for x in range(0,1000,27):
            for y in range(0,1000,37):
                win=ns.ClickWindow(w,h,(x,y))
                assert 0<=win.box[0]<win.box[2]<=w and 0<=win.box[1]<win.box[3]<=h
                assert all(0<=u<=999 for u in win.center)
                assert math.dist((x,y),win.project(win.center))<=1.
                assert not win.correction('click %s %s'%win.center)
                checked+=1
    q=ns.ClickWindow(1440,810,(510,490))
    for invalid in ['click 5 999','click 195 248','click -22 489','KEEP','click 548 499; click 500 500']:
        assert not q.correction(invalid)
    point=q.correction('click 548 499')
    assert point and 520<point[0]<536 and abs(point[1]-490)<=1
    return dict(traces=traces,decisions=observations,exact_image_windows=eligible,
                by_game=dict(coverage),coordinate_roundtrips=checked,synthetic_cases=6)
