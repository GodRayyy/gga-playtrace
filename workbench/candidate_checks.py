import json
import zipfile
from collections import Counter


def nominal(steps):
    total=0
    result=[]
    for s in steps:
        start=round(total/50)
        total+=s.get('duration_ms',50*s.get('duration_frames',0))
        result.append(dict(keys=s.get('keys',[]),buttons=s.get('buttons',[]),x=s.get('x'),y=s.get('y'),
                           start_frame=start,end_frame=round(total/50)))
    return result


def replay(ns,paths):
    traces=observations=sequences=0
    possible=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/trace.json')):
                traces+=1
                rows=json.loads(z.read(name))
                observations+=len(rows)
                for r in rows:
                    if r['tool']!='sequence':
                        continue
                    sequences+=1
                    prog=nominal(r['params']['steps'])
                    match=ns.input_tail(prog,0)
                    if match:
                        kind,delay=match
                        assert kind in ('drag','tap','press') and 4<=delay<12
                        possible[name.split('/')[-3]]+=1
    if paths:
        assert traces==48 and observations==16135 and sum(possible.values())>0
    start=dict(x=10,y=70,buttons=['left'],duration_ms=200)
    finish=dict(start,x=40,duration_ms=50)
    path=nominal([start,finish])
    assert ns.input_tail(path,0)==('drag',4)
    assert not ns.input_tail(path,4)
    assert not ns.input_tail(nominal([start,dict(finish,buttons=[])]),0)
    assert not ns.input_tail(nominal([dict(start,duration_ms=600),finish]),0)
    assert not ns.input_tail(nominal([start,dict(finish,duration_ms=900)]),0)
    assert ns.input_tail(nominal([start,dict(keys=['a'],duration_ms=100)]),0)==('tap',4)
    assert ns.input_tail(nominal([dict(duration_ms=350),finish]),0)==('press',7)
    return dict(traces=traces,decisions=observations,sequences=sequences,synthetic_cases=7,
                nominal_first_frame_windows=dict(possible))
