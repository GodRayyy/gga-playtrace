import json
import zipfile


def replay(ns,paths):
    traces=decisions=turns=moves=0
    for path in paths:
        with zipfile.ZipFile(path)as z:
            for name in sorted(p for p in z.namelist()if p.endswith('/trace.json')):
                traces+=1
                rows=json.loads(z.read(name))
                decisions+=len(rows)
                for q in rows:
                    t=q.get('applied')
                    if type(t) is not int:
                        continue
                    visible=ns.valid_frame(dict(ok=q.get('ok'),frame=t,dropped=q.get('dropped'),
                                                error=q.get('refused')),t)
                    if not visible:
                        continue
                    turns+=int(ns.landing_frame(q['mode'],q['tool'],''))
                    moves+=int(ns.landing_frame(q['mode'],q['tool'],'Click a tile.'))
    if paths:
        assert traces==48 and decisions==16135 and moves>=turns
    n=0
    for a in range(1,30):
        frames=[(i/5,bytes([i]))for i in range(31)]
        now=frames[-1][0]
        for b in range(1,30):
            before=frames[b][0]
            slots=[(before,None),(now,None)]
            actual=ns.align_images(slots,frames,frames[a][0],now)
            assert actual==(frames[a][1] if a!=b and a>=5 else None)
            n+=1
    return dict(traces=traces,decisions=decisions,turn_inputs=turns,with_click_controls=moves,synthetic_cases=n)
