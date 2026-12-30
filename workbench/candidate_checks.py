import io
import json
import zipfile

import numpy as np
from PIL import Image


def rectangle(x,y,side,w,h):
    return (round(999*x/(w-1)),round(999*y/(h-1)),round(side*1000/w),round(side*1000/h))


def trial(ns):
    rng=np.random.default_rng(774)
    bank=ns.LandmarkBank()
    h,w=131,207
    blank=np.full((h,w,3),46,dtype=np.int16)
    ref=blank.copy()
    ref[15:26,55:66]=rng.integers(0,256,(11,11,3))
    x,y,a,b=rectangle(60,20,10,w,h)
    assert bank.update(f'MARK: emblem {x} {y} {a} {b}; flat 500 500 60 80',ref,'A',2.)==1
    moved=blank.copy()
    for cx,cy in ((100,60),(150,70)):
        moved[cy-5:cy+6,cx-5:cx+6]=ref[15:26,55:66]
    moved=np.clip(moved+rng.integers(-14,15,moved.shape,dtype=np.int16),0,255)
    found=bank.find('emblem',moved,'A',4.)
    assert len(found)==2 and min(p[4] for p in found)>.96
    assert {p[:2] for p in found}=={rectangle(x,y,10,w,h)[:2] for x,y in ((100,60),(150,70))}
    assert not bank.find('emblem',moved,'B',4.)
    assert not bank.find('emblem',moved[1:],'A',4.)
    assert not bank.find('emblem',moved,'A',70.)
    assert not bank.find('emblem',blank,'A',4.)
    assert not bank.find('emblem',255-ref,'A',4.)
    assert not bank.find('emblem',rng.integers(0,256,(h,w,3),dtype=np.int16),'A',4.)
    assert bank.update('MARK: invalid -1 600 74 53; wrong 55 9',ref,'A',4.)==0
    return 10


def replay(ns,paths):
    cases=trial(ns)
    traces=observations=tested=exact=absent=0
    rng=np.random.default_rng(851)
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/trace.json')):
                trace=json.loads(z.read(name))
                traces+=1
                observations+=len(trace)
                file=name.removesuffix('trace.json')+'first.jpg'
                if file not in z.namelist():
                    continue
                with Image.open(io.BytesIO(z.read(file))) as src:
                    frame=np.asarray(src.convert('RGB').resize((192,120)),np.int16)
                options=[]
                for y in (18,39,60,81,102):
                    for x in (18,46,74,102,130,158):
                        roi=frame[y-6:y+7,x-6:x+7]
                        options.append((roi.std((0,1)).mean(),x,y))
                std,x,y=max(options)
                if std<16:
                    continue
                patch=rectangle(x,y,12,192,120)
                icon=ns.VisualIcon(frame,patch)
                moved=np.roll(frame,(5,8),axis=(0,1))
                target=rectangle(x+8,y+5,12,192,120)
                hits=icon.locate(ns.IconView(moved))
                tested+=1
                exact+=int(target[:2] in [p[:2] for p in hits])
                negative=rng.integers(0,255,frame.shape,dtype=np.int16)
                absent+=int(not icon.locate(ns.IconView(negative)))
    if paths:
        assert traces==48 and observations==16135 and tested>0
        assert exact>=.9*tested and absent==tested
    return dict(traces=traces,decisions=observations,synthetic_cases=cases,shifted_patches=tested,
                known_shift_found=exact,rejected_noise=absent)
