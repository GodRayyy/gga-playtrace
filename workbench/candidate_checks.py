import json
import zipfile
from itertools import product
from types import SimpleNamespace


def replay(ns,paths):
    traces=decisions=sequences=six=0
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            for name in sorted(k for k in archive.namelist() if k.endswith('/trace.json')):
                log=json.loads(archive.read(name))
                traces+=1
                decisions+=len(log)
                for row in log:
                    if row['tool']!='sequence' or row['mode']!='act':
                        continue
                    events=[s['buttons'] for s in row['params']['steps']]
                    sequences+=1
                    six+=int(events==[[],['left'],[]]*6+[[]])
    if paths:
        assert traces==48 and decisions==16135
    trials=0
    for x,y,count in product([0,4,10,58,302,999],[0,7,42,90,148,850,999],range(2,8)):
        ask=[]
        player=SimpleNamespace(turn_events=[])
        line='; '.join([f'click {x} {y}']*count)
        def choose(system,images,text,prefill,limit,mode):
            ask.append(limit)
            return line
        client=ns.ClickBudget(SimpleNamespace(generate=choose),player)
        result=client.generate('',[],'','',56,'line')
        assert ask==[60]
        use=count*(4+len(str(x))+len(str(y)))-1>56
        assert bool(player.turn_events)==use
        assert result==('; '.join([f'click {x} {y}']*6) if use else line)
        trials+=1
    return dict(traces=traces,decisions=decisions,recorded_actor_sequences=sequences,six_click_patterns=six,synthetic_cases=trials)
