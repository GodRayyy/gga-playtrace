from types import SimpleNamespace
import json
import zipfile


def replay(ns,paths):
    traces=decisions=starts=checks=0
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                data=json.loads(z.read(name))
                traces+=1
                decisions+=len(data)
                pending=False
                for step in data:
                    if step.get('pending') and not pending:
                        starts+=1
                        msg=('system',[],str(step['t']),'SCREEN:',1000,'plan',None,SimpleNamespace(tokens=0))
                        out=ns.budget_request(msg)
                        assert out[4]==1800 and out[:4]==msg[:4] and out[5:]==msg[5:]
                    if step.get('mode')=='act':
                        cmd=('system',[],str(step['t']),'',56,'line')
                        assert ns.budget_request(cmd) is cmd
                    pending=bool(step.get('pending'))
    if paths:
        assert traces==48 and decisions==16135 and starts>0
    for size in (0,100,43999,44000,65536):
        for mode in ('line','plan'):
            for cap in (56,500,1000,1800,2400):
                for convo in (None,SimpleNamespace(tokens=size)):
                    msg=('system',[],'','',cap,mode,None,convo)
                    out=ns.budget_request(msg)
                    change=size<44000 and mode=='plan' and cap==1000 and convo is not None
                    assert (msg is not out)==change and out[4]==(1800 if change else cap)
                    assert out[:4]==msg[:4] and out[5:]==msg[5:]
                    checks+=1
    return dict(traces=traces,decisions=decisions,synthetic_cases=checks,pending_transitions=starts)
