import json
import zipfile
from collections import Counter


def replay(ns,paths):
    traces=decisions=0
    opportunities=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/trace.json')):
                traces+=1
                rows=json.loads(z.read(name))
                decisions+=len(rows)
                started=None
                seen=None
                for item in rows:
                    if item.get('pending') and started is None:
                        started=item['t']
                    if started is not None and not item.get('pending'):
                        seen=started
                        started=None
                    if seen is not None and item.get('mode')=='act':
                        opportunities['fresh' if item['t']-seen<=9 else 'later']+=1
    if paths:
        assert traces==48 and decisions==16135
    f=ns.policy_fields('SCREEN: grid\nLEARNED: jump\nPLAN: rule\nMODE: live\nACT: tap z')
    cases=[(8,False,'Example'),(10,False,'rule'),(5,True,'jump'),(33,False,'jump'),(76,False,None)]
    for age,changed,part in cases:
        note=ns.advice_text(f,age,changed)
        assert part in note if part else note is None
    return dict(traces=traces,decisions=decisions,synthetic_cases=len(cases),actor_after_advice=dict(opportunities))
