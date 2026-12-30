import json
import zipfile
from collections import Counter


def replay(ns,paths):
    traces=decisions=checks=0
    windows=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                for i,row in enumerate(rows):
                    if row.get('pending') and (not i or not rows[i-1].get('pending')):
                        windows[name.split('/')[-3]]+=1
    if paths:
        assert traces==48 and decisions==16135
    for n in (-3000,-1,0,5,50,1500,350000,2000000):
        for num in (str(n),format(n,','),format(n,'.2f')):
            for suffix in ('',' coins','s','/20','%',' pts',' lives',':30',' + 3'):
                report=ns.reported_number('SCREEN: lights\nSCORE: '+num+suffix+'\nPLAN: advance')
                assert report==(('other',None) if suffix else ('number',float(n)))
                checks+=1
    return dict(traces=traces,decisions=decisions,synthetic_cases=checks,request_edges=dict(windows))
