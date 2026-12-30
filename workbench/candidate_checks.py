import json
import zipfile
from itertools import product

from PIL import Image,ImageDraw


def replay(ns,paths):
    traces=decisions=0
    for path in paths:
        with zipfile.ZipFile(path)as z:
            for name in sorted(p for p in z.namelist()if p.endswith('/trace.json')):
                steps=json.loads(z.read(name))
                traces+=1
                decisions+=len(steps)
    if paths:
        assert (traces,decisions)==(48,16135)
    try:
        import cv2
    except (ImportError,OSError):
        cv2=None
    seen=cases=0
    colors={'red':(230,25,28),'green':(26,211,48),'yellow':(246,211,20),'blue':(26,76,220)}
    for (name,rgb),ratio,scale,x,y in product(colors.items(),(1,3),(1,2,5),(44,142,274),(24,103,152)):
        size=(320*scale,180*scale)
        frame=Image.new('RGB',size,(23,24,32))
        draw=ImageDraw.Draw(frame)
        r=6*scale
        draw.rectangle((x*scale-r*ratio,y*scale-r,x*scale+r*ratio-1,y*scale+r-1),fill=rgb)
        points=ns.detail_patches(frame)
        if cv2 is None:
            assert not points
        else:
            (tag,u,v),=points
            assert tag==('wide 'if ratio==3 else '')+name
            assert abs(u*320/999-x)<1 and abs(v*180/999-y)<1
            assert ns.patch_note(points)
            seen+=1
        cases+=1
    return dict(traces=traces,decisions=decisions,synthetic_cases=cases,detected=seen)
