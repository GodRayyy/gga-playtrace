import json
import zipfile
from types import SimpleNamespace


def replay(ns,paths):
    traces=decisions=reloads=windows=0
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/trace.json')):
                data=json.loads(z.read(name))
                traces+=1
                decisions+=len(data)
                stamp=-1
                pending=False
                for item in data:
                    receipt={'dropped':item.get('dropped') or []}
                    obs=SimpleNamespace(info=dict(description='goal'),elapsed_s=item['t'],last_action=receipt)
                    restart=ns.retry_restart('goal',stamp,obs)
                    assert restart==any(d.get('code') in ('reload','relaunch') for d in receipt['dropped'])
                    reloads+=int(restart)
                    stamp=item['t']
                    windows+=int(pending and not item.get('pending'))
                    pending=item.get('pending')
    if paths:
        assert traces==48 and decisions==16135
    tests=0
    for n in range(16):
        book=ns.RetryBook()
        for idx in range(n):
            note=f'RETRY: missed target {idx} -> wait for the signal'
            assert book.update(note)=='added'
            assert not book.update(note)
            assert not book.update('RETRY: none')
            assert list(book.notes)==list(range(max(1,idx-1),idx+2))
            tests+=3
        if n:
            assert book.update(f'RETRY: forget {n}')=='removed'
            tests+=1
    return dict(traces=traces,decisions=decisions,synthetic_cases=tests,
                restarts=reloads,planner_finishes=windows)
