import json
import zipfile
from itertools import product


def replay(ns,paths):
    traces=decisions=chains=0
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                active=[]
                for row in rows:
                    if row.get('tool')=='skip':
                        continue
                    active.append((row.get('tool'),json.dumps(row.get('params'),sort_keys=True)))
                    if len(active)>=4 and len(set(active[-4:]))==1:
                        chains+=1
    if paths:
        assert traces==48 and decisions==16135
    cases=changed=0
    for streak,loop,turns,count,width in product((0,1,2,3,4,100),(True,False),(True,False),range(6),(0,2,60,64,128)):
        quiet=[str(k)+'x'*width for k in range(count)]
        text=ns.visual_feedback(streak,loop,quiet,turns)
        assert bool(text)==(streak>=3 or loop or count>0)
        assert ('last four' in text)==loop
        assert ('Earlier fast play' in text)==(streak>=3 and turns)
        assert ('similar screens' in text)==bool(count)
        assert ('x'*61) not in text
        assert 'Enter' not in text and 'Space' not in text
        cases+=1
        changed+=int(bool(text))
    return dict(traces=traces,decisions=decisions,synthetic_cases=cases,rewritten=changed,repeated_chains=chains)
