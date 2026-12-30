import json
import zipfile
from itertools import product


def replay(ns,paths):
    traces=decisions=0
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            for name in sorted(k for k in archive.namelist() if k.endswith('/trace.json')):
                log=json.loads(archive.read(name))
                traces+=1
                decisions+=len(log)
    if paths:
        assert traces==48 and decisions==16135
    trials=matches=0
    for w,h in product(range(157,2081,41),range(120,1621,73)):
        target=ns.area_size(w,h)
        if target:
            x,y=target
            assert 160<=min(target)<=max(target)<=1600
            assert x%32==y%32==0 and x*y<=864*1024
            scales=x/w,y/h
            assert max(scales)/min(scales)<=1.018
            assert min(scales)>=1.05*min(1,1024/max(w,h))
            if max(w,h)<=1024:
                assert w%32 and h%32 and min(scales)>=1.125
            assert max(scales)<=1.25
            matches+=1
        trials+=1
    assert 0<matches<trials
    return dict(traces=traces,decisions=decisions,synthetic_cases=trials,synthetic_selected=matches)
