import json
import zipfile
from collections import Counter


def replay(ns,paths):
    traces=decisions=0
    kinds=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(key for key in z.namelist() if key.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                for r in rows:
                    p=r.get('params') or {}
                    groups=[p,*p.get('steps',[])]
                    found=[k for a in groups for k in a.get('keys',[a.get('key')]) if k]
                    if 'Tab' not in found:
                        continue
                    ops=[dict(op='tap',key=k,n=1) for k in found]
                    keep,cut,bad=ns.in_game(ops,(True,False),None)
                    assert cut and not bad and not any(o['key']=='Tab' for o in keep)
                    assert ns.in_game(ops,(False,False),None)==(ops,0,0)
                    kinds[r['tool']]+=1
    if paths:
        assert traces==48 and decisions==16135
    cases=0
    for x in range(4):
        for y in range(4):
            ops=[dict(op='click',xy=(x,y),b='left'),dict(op='tap',key='Tab',n=2),
                 dict(op='tap',key='Enter',n=1),dict(op='clicks',xy=(2,3),n=3)]
            keep,keys,links=ns.in_game(ops,(True,True),lambda p:p==(x,y))
            assert keys==2 and links==1+int((x,y)==(2,3))
            assert keep==([] if links==2 else [ops[-1]])
            cases+=1
    return dict(traces=traces,decisions=decisions,tab_programs=dict(kinds),synthetic_cases=cases)
