import json
import zipfile
from collections import Counter


def replay(ns, paths):
    traces=decisions=0
    windows=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/trace.json')):
                traces+=1
                rows=json.loads(z.read(name))
                decisions+=len(rows)
                ready=None
                streak=0
                for row in rows:
                    if row.get('dropped') or row.get('refused') or not row['ok']:
                        ready=None
                        streak=0
                    if ready is not None and ns.ready_for_actor(row['t'],ready,{},0,False):
                        if row['mode']=='turn-wait' and streak>=2:
                            windows[name.split('/')[-3]]+=1
                        ready=None
                    if row['mode']=='turn' and row['tool']!='skip' and row['ok'] and not row.get('dropped'):
                        streak+=1
                        ready=row.get('turn_until')
                    elif row['mode']!='turn-wait':
                        ready=None
                        streak=0
    if paths:
        assert traces==48 and decisions==16135
    eligible=['Mouse only. Click the colored regions.','Tap or click the fruits.']
    protected=['Click or tap to start. Use arrows to steer.','Click or tap. Each turn costs a life.',
               'Click to enter. Click a piece, then drag.','Click or tap. You have 5 moves.','']
    for c in eligible+protected:
        assert ns.repeatable_clicks(dict(controls=c))==(c in eligible)
    return dict(traces=traces,decisions=decisions,synthetic_cases=len(eligible+protected),
                turn_timing_windows=dict(windows))
