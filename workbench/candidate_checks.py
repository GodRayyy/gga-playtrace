import json
import zipfile
from collections import Counter


def replay(ns,paths):
    traces=decisions=0
    windows=Counter()
    observe=ns.after_input
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/trace.json')):
                traces+=1
                rows=json.loads(z.read(name))
                decisions+=len(rows)
                for r,n in zip(rows,rows[1:]):
                    if r['mode']!='act' or r['tool']!='click' or n['mode']!='act':
                        continue
                    receipt=dict(tool=r['tool'],ok=r['ok'],dropped=r['dropped'],frame=r['applied'])
                    match=observe([dict(op='click')],'click',receipt,n['frame'],[],'')
                    if match:
                        assert match==('click',.2)
                        windows[name.split('/')[-3]]+=1
    if paths:
        assert traces==48 and decisions==16135 and sum(windows.values())>0
    receipt=dict(ok=True,tool='click',frame=24)
    def click(**kw):
        return observe([dict(op='click')],'click',dict(receipt,**kw),24,[],'')
    assert click()==('click',.2)
    for change in [dict(ok=False),dict(tool='skip'),dict(frame=20),dict(dropped=[1]),dict(notice='unavailable')]:
        assert not click(**change)
    return dict(traces=traces,decisions=decisions,synthetic_cases=6,consecutive_click_windows=dict(windows))
