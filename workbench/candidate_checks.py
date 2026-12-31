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
                for row in rows:
                    if row.get('dropped') or row.get('refused') or not row['ok']:
                        ready=None
                        continue
                    if row['mode']=='turn' and row['tool']=='click' and row['params'].get('button','left')=='left':
                        ready=row.get('turn_until')
                    elif row['mode']!='turn-wait':
                        ready=None
                    elif ns.ready_to_play(row['t'],ready,{},0.):
                        windows[name.split('/')[-3]]+=1
                        ready=None
                    if row.get('pending'):
                        ready=None
    if paths:
        assert traces==48 and decisions==16135
    eligible=['Mouse only. Click the colored regions.','Tap or click the fruits.']
    protected=['Click or tap to start. Use arrows to steer.','Click or tap. Each turn costs a life.',
               'Click to enter. Click a piece, then drag.','Click or tap. You have 5 moves.','']
    for c in eligible+protected:
        assert ns.repeatable_clicks(dict(controls=c))==(c in eligible)
    return dict(traces=traces,decisions=decisions,synthetic_cases=len(eligible+protected),
                turn_timing_windows=dict(windows))
