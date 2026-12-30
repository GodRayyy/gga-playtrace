import itertools
import json
import zipfile


def replay(ns,paths):
    traces=decisions=after=0
    for path in paths:
        with zipfile.ZipFile(path)as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                after+=sum(row['mode']=='open' and row['t']>15 for row in rows)
    if paths:
        assert traces==48 and decisions==16135
    count=kept=0
    for route in ('direct','visual','original'):
        for elapsed in (15,15.2,45):
            for wait in (0.,9.8,10.,25.):
                for step in (47,50):
                    for fields in itertools.product((True,False),repeat=4):
                        old=fields==(True,True,False,False) and (wait<10 or step==50)
                        changed=ns.keep_playing(route,elapsed,15,wait,10,step,*fields)
                        assert changed==(old and elapsed>15 and route=='direct')
                        count+=1
                        kept+=changed
    return dict(traces=traces,decisions=decisions,synthetic_cases=count,
                opening_after_window=after,synthetic_redirects=kept)
