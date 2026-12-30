import json
import zipfile


def replay(ns,paths):
    traces=decisions=starts=0
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                turns=json.loads(z.read(name))
                traces+=1
                decisions+=len(turns)
                pending=False
                for t in turns:
                    starts+=int(t.get('pending',False) and not pending)
                    pending=t.get('pending',False)
    if paths:
        assert traces==48 and decisions==16135
    count=grown=0
    for w in (120,384,800,1024,1176,1280,1600,1920,2160,3840):
        for h in (120,240,480,720,832,1024,1080,1280,1440,2160):
            scale=min(1.,1024/max(w,h))
            old=round(w*scale),round(h*scale)
            new=ns.detail_size((w,h),old)
            if new:
                assert new[0]*new[1]<=1048576 and max(new)<=1600
                assert old[0]<new[0]<=w and old[1]<new[1]<=h
                assert abs(new[0]/w-new[1]/h)<1/min(w,h)
                grown+=1
            count+=1
    assert 0<grown<count
    return dict(traces=traces,decisions=decisions,synthetic_cases=count,
                changed_sizes=grown,observed_pending_starts=starts)
