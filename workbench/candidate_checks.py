import json
import zipfile
from collections import Counter


def replay(ns, paths):
    traces=decisions=0
    windows=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/trace.json')):
                traces+=1
                rows=json.loads(z.read(name))
                decisions+=len(rows)
                last=None
                for i,r in enumerate(rows):
                    if r['mode']=='turn':
                        last=r['t']
                    if last is not None and r['mode']=='turn-wait' and r.get('pending') and i and not rows[i-1].get('pending'):
                        if ns.routine_turn(3,True,0,r['t']-last,0,False):
                            windows[name.split('/')[-3]]+=1
                        last=None
    if paths:
        assert traces==48 and decisions==16135
    gestures={'click 20 6':'click 20 6','DRAG 0 0 999 999':'drag 0 0 999 999',
              'tap Enter':None,'drag 8 8 9 9':None,'click 5 9; tap Tab':None,'click -1 888':None,
              'click 10 1000':None,'THINK':None,'click 99 8\nclick 2 3':None}
    for command,expected in gestures.items():
        assert ns.one_gesture(command)==expected
    assert ns.routine_turn(3,True,0,1.5,0,False)
    return dict(traces=traces,decisions=decisions,synthetic_cases=len(gestures)+1,
                turn_age_windows=dict(windows))
