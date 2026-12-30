import json
import zipfile


def replay(ns,paths):
    traces=decisions=samples=covered=0
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                data=json.loads(z.read(name))
                traces+=1
                decisions+=len(data)
                clock=ns.DecisionClock()
                count=0
                for a,b in zip(data,data[1:]):
                    if not a.get('ok') or a.get('applied') is None or b.get('frame') is None:
                        continue
                    step=(a['t'],a['tool'],a['mode'])
                    was=len(clock.actor)
                    if a['mode']=='act' and a['tool']!='skip':
                        count+=int(ns.approved_tick(dict(a,frame=a['applied']),b['frame'],step,b['t']) is not None)
                    clock.add(dict(a,frame=a['applied']),b['frame'],step,b['t'])
                    assert was<=len(clock.actor)<=18
                covered+=int(count>=3)
                samples+=count
                assert not clock.guidance(120)
    if paths:
        assert traces==48 and decisions==16135
    checks=0
    for d in (.2,.4,.6,1.2):
        for count in range(22):
            c=ns.DecisionClock()
            for i in range(count):
                c.add(dict(frame=i+1,tool='click',ok=True),i+1,(i,'click','act'),i+d)
            c.finish(3,11)
            assert bool(c.guidance(90))==(count>=3)
            if count>=3:
                assert c.costs()==(d,8.)
            checks+=1
    return dict(traces=traces,decisions=decisions,synthetic_cases=checks,
                actor_samples=samples,traces_with_cadence=covered)
