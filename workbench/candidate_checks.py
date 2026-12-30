import io
import json
import math
import zipfile
from collections import Counter
import numpy as np
from PIL import Image


def moving_frames(dx,dy,stop=False,noise=0,seed=1):
    rng=np.random.default_rng(seed)
    frames=[]
    for i in range(-3,1):
        canvas=np.full((256,384,3),28,np.uint8)
        step=i if not stop or i==0 else i+1
        u,v=192+step*dx,128+step*dy
        canvas[v-5:v+6,u-5:u+6]=[100,185,230]
        canvas[v-3:v+3,u-2:u+4]=[240,60,140]
        if noise:
            canvas=np.clip(canvas.astype(int)+rng.integers(-noise,noise+1,canvas.shape),0,255).astype(np.uint8)
        raw=io.BytesIO()
        Image.fromarray(canvas).save(raw,format='JPEG',quality=88)
        frames.append((.6+i*.05,raw.getvalue()))
    return frames


def replay(ns,paths):
    traces=decisions=0
    windows=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/trace.json')):
                traces+=1
                rows=json.loads(z.read(name))
                decisions+=len(rows)
                for row in rows:
                    if row['mode'] in ('act','ctl') and row['tool'] in ('click','move') and row['ok']:
                        windows[name.split('/')[-3]]+=1
    if paths:
        assert traces==48 and decisions==16135
    cases=[(2,0),(0,-2),(-1,-1),(2,-1),(-1,2)]
    for dx,dy in cases:
        target=ns.intercept(moving_frames(dx,dy),192,128,.2,(384,256))
        assert target and math.dist(target,(192+4*dx,128+4*dy))<=2
    assert ns.intercept(moving_frames(0,0),192,128,.2,(384,256)) is None
    return dict(traces=traces,decisions=decisions,synthetic_cases=len(cases)+1,point_inputs=dict(windows))


def solid_motion(dx,dy,offsets=None,noise=0,seed=1):
    rng=np.random.default_rng(seed)
    frames=[]
    for k in range(4):
        canvas=np.full((360,520,3),24,np.uint8)
        u,v=(260+(k-3)*dx,172+(k-3)*dy)if offsets is None else offsets[k]
        canvas[v-10:v+11,u-12:u+13]=[209,60,107]
        if noise:
            canvas=np.clip(canvas.astype(int)+rng.integers(-noise,noise+1,canvas.shape),0,255).astype(np.uint8)
        raw=io.BytesIO()
        Image.fromarray(canvas).save(raw,format='JPEG',quality=87)
        frames.append((.45+k*.05,raw.getvalue()))
    return frames
