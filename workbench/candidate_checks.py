import json
import zipfile
from itertools import product
from PIL import Image,ImageDraw


def replay(ns,paths):
    traces=decisions=0
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
    if paths:
        assert traces==48 and decisions==16135
    cases=0
    for scale,size,shape,fill,bg in product((1,2,3),(6,11),('ellipse','rectangle'),
                                            ('red','white','blue'),('black','#646455')):
        w,h=scale*240,scale*180
        r=size*scale
        frames=[]
        for a,b in ((67,54),(185,136)):
            x,y=scale*a,scale*b
            photo=Image.new('RGB',(w,h),bg)
            bounds=(x-r,y-r,x+r,y+r)
            getattr(ImageDraw.Draw(photo),shape)(bounds,fill=fill)
            grid=tuple(round(999*t/(d-1))for t,d in zip(bounds,(w,h,w,h)))
            frames.append((ns.sprite_view(photo),grid))
        line='WATCH: subject '+' '.join(map(str,frames[0][1]))
        bounds=ns.read_watches(line)['subject']
        assert bounds==frames[0][1]
        template=ns.sprite_model(frames[0][0],bounds)
        if ns._vision is None:
            assert template is None and ns.sprite_hits(frames[1][0],template)==[]
        else:
            assert template is not None
            points=ns.sprite_hits(frames[1][0],template)
            assert len(points)==1 and ns.watch_text(dict(subject=points))
            assert abs(points[0][0]*(w-1)/999-x)<=3
            assert abs(points[0][1]*(h-1)/999-y)<=3
            assert not ns.sprite_hits(ns.sprite_view(Image.new('RGB',(w,h),bg)),template)
        cases+=1
    return dict(traces=traces,decisions=decisions,synthetic_cases=cases,vision=ns._vision is not None)
