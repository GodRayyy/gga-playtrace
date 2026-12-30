import json
import zipfile

import numpy as np


def replay(ns,paths):
    traces=decisions=checks=0
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
    if paths:
        assert traces==48 and decisions==16135
    a=np.zeros((54,96),dtype=np.float32)
    for count in range(151):
        for value in (.001,.01,.03,.059,.061,.1,1.):
            b=a.copy()
            b.ravel()[:count]=value
            result=ns.view_changed(a,b)
            assert result==(count>=52 and value>.06)
            assert result==ns.view_changed(b,a)
            checks+=1
    return dict(traces=traces,decisions=decisions,synthetic_cases=checks)
