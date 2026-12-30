import json
import zipfile
from itertools import product
from PIL import Image,ImageDraw


def replay(ns,paths):
    traces=decisions=clicks=0
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/trace.json')):
                rows=json.loads(z.read(name))
                traces+=1
                decisions+=len(rows)
                clicks+=sum(q['tool']=='click'for q in rows)
    if paths:
        assert traces==48 and decisions==16135
    cases=0
    for cols,rows,stride,stroke,dark in product((5,8,12),(5,7),(22,35,52),(1,2,3),(True,False)):
        w,h=(cols+1)*stride,(rows+1)*stride
        x,y=stride//2,stride//2
        image=Image.new('L',(w,h),18 if dark else 220)
        draw=ImageDraw.Draw(image)
        for i in range(cols+1):
            a=x+stride*i
            draw.line((a,y,a,y+rows*stride),fill=160,width=stroke)
        for i in range(rows+1):
            b=y+stride*i
            draw.line((x,b,x+cols*stride,b),fill=160,width=stroke)
        result=ns.layout_data(image)
        assert result and result[0]=='grid'
        for got,n,dim in zip(result[1],(cols,rows),(w,h)):
            assert len(got)==n
            for j,value in enumerate(got):
                assert abs(value*(dim-1)/999-(stride//2+(j+.5)*stride))<=1.5
        assert ns.geometry_text(*result)
        cases+=1
    return dict(traces=traces,decisions=decisions,clicks=clicks,synthetic_cases=cases)
