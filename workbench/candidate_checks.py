import json
import zipfile
from collections import Counter

import numpy as np
from PIL import Image


def replay(ns,paths):
    traces=decisions=0
    opportunities=Counter()
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('/trace.json')):
                traces+=1
                rows=json.loads(z.read(name))
                decisions+=len(rows)
                for a,b in zip(rows,rows[1:]):
                    if (ns.echo_point(a['tool'],a['params']) is not None and a.get('ok',True)
                            and not a.get('dropped') and b.get('mode')=='act'):
                        opportunities[name.split('/')[-3]]+=1
    if paths:
        assert traces==48 and decisions==16135
    a=np.zeros((54,96),dtype=np.float32)
    assert ns.echo_visible(a,a,0) and not ns.echo_visible(a,a+1,.4)
    cases=0
    for w,h in ((640,480),(1280,720),(1024,1024),(1375,967)):
        for x,y in ((0,0),(w-1,h-1),(w//2,h//2),(w//3,h//7)):
            pixel,grid=ns.echo_position((x,y),(0,0,w,h),(w,h))
            assert pixel==(x,y)
            im=Image.new('RGB',(w,h))
            ns.draw_echo(im,pixel)
            assert im.getpixel(pixel)==(0,0,0) and im.getbbox()
            cases+=1
    return dict(traces=traces,decisions=decisions,synthetic_cases=cases+2,possible_windows=dict(opportunities))
