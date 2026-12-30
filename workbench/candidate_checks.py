import json
import zipfile
from itertools import product
from copy import deepcopy


def replay(ns,paths):
    traces=decisions=keys=0
    for path in paths:
        with zipfile.ZipFile(path)as z:
            for name in sorted(k for k in z.namelist()if k.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                for x in rows:
                    p=x['params']
                    keys+=int(any(s.get('keys')or s.get('key') for s in p.get('steps',[p])))
    if paths:
        assert traces==48 and decisions==16135
    cases=0
    for letters,buttons,point,tap,delay,key_text in product(([],['Tab'],['a','b']),([],['left']),
                                                           (None,(17,121)),(False,True),(False,True),(False,True)):
        ops=[]
        if point:
            ops.append(dict(op='click',xy=point,b='left'))
        if tap:
            ops.append(dict(op='tap',key='Enter',n=1))
        if delay:
            ops.append(dict(op='wait',ms=200))
        if buttons or letters:
            ops.append(dict(op='hold',keys=letters,buttons=buttons,xy=point,ms=120))
        if key_text:
            ops.append(dict(op='type',text='h'))
        before=deepcopy(ops)
        filtered,n=ns.pointer_subset(ops)
        assert ops==before
        assert n==int(tap)+int(key_text)+int(bool(letters))
        assert len(filtered)==int(point is not None)+int(bool(buttons))+int(delay)
        assert all(not op.get('keys') and op['op'] in ('hold','click','wait') for op in filtered)
        assert ns.pointer_subset(filtered)==(filtered,0)
        cases+=1
    return dict(traces=traces,decisions=decisions,keyboard_programs=keys,synthetic_cases=cases)
