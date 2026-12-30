import io
import json
import zipfile
from collections import Counter
from PIL import Image,ImageDraw


def card(x=100,color=(230,180,50),size=(320,240),quality=88):
    im=Image.new('RGB',size,(42,60,48))
    if x is not None:
        ImageDraw.Draw(im).rectangle((x-13,106,x+13,134),fill=color)
    out=io.BytesIO()
    im.save(out,format='JPEG',quality=quality)
    return out.getvalue()


def replay(ns,paths):
    traces=decisions=0
    windows=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/trace.json')):
                traces+=1
                rows=json.loads(z.read(name))
                decisions+=len(rows)
                started=None
                for row in rows:
                    if row['pending']:
                        if started is None:
                            started=row['t']
                            moves=0
                            active=row['mode']=='turn-wait'
                        moves+=int(row['tool']!='skip')
                    else:
                        if started is not None and row['mode']=='turn' and ns.can_check_turn(started,row['t'],moves,active):
                            windows[name.split('/')[-3]]+=1
                        started=None
    if paths:
        assert traces==48 and decisions==16135
    a=(None,card())
    checks=[(card(),False),(card(120),True),(card(None),True),(card(quality=72),False)]
    for b,expected in checks:
        assert ns.intent_changed(a,(None,b),(313,502))==expected
    return dict(traces=traces,decisions=decisions,synthetic_cases=len(checks),turn_timing_windows=dict(windows))
