import re
import numpy as np
from PIL import Image


def component_boxes(picture,threshold=55):
    try:
        import cv2
    except (ImportError,OSError):
        return []
    im=np.asarray(picture.convert('RGB'))
    w,h=picture.size
    grad=cv2.morphologyEx(im,cv2.MORPH_GRADIENT,np.ones((2,2),np.uint8))
    r,g,b=cv2.split(grad)
    edge=cv2.compare(cv2.max(r,cv2.max(g,b)),threshold,cv2.CMP_GE)
    items,_=cv2.findContours(edge,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    if len(items)>3200:
        return []
    found=[]
    for c in items:
        x,y,s,t=cv2.boundingRect(c)
        if min(s,t)<8 or s>.35*w or t>.36*h or not .36<=s/t<=5.:
            continue
        if min(x,y,w-x-s,h-y-t)<1:
            continue
        fill=cv2.contourArea(c)/float((s-1)*(t-1))
        if fill<.66:
            continue
        found.append((x+(s-2)/2,y+(t-2)/2,s,t,min(fill,1.)))
    chosen=[]
    for x,y,s,t,fill in sorted(found,key=lambda row:row[2]*row[3],reverse=True):
        if any(abs(x-a)+s*.37<=u*.55 and abs(y-b)+t*.37<=v*.55 for a,b,u,v,f in chosen):
            continue
        chosen.append((x,y,s,t,fill))
        if len(chosen)>=90:
            break
    return chosen


def aligned_rows(boxes):
    pool=[]
    for axis in (0,1):
        cells=sorted((c[axis],c[1-axis],c[2+axis],c[3-axis],c[4],i)for i,c in enumerate(boxes))
        for j,(x,y,s,t,f,k) in enumerate(cells):
            matches=[q for q in cells[j+1:] if q[0]-x>=.82*max(s,q[2])
                    and abs(q[1]-y)<=max(2.5,.18*min(t,q[3]))
                    and .62<=q[2]/s<=1.62 and .62<=q[3]/t<=1.62]
            for b,(a,d,u,v,f2,k2) in enumerate(matches[:3]):
                step=a-x
                if step>8.*min(s,u):
                    continue
                record=[k,k2]
                gap=0
                for l,m,p,q,_,ix in matches[b+1:]:
                    offset=round((l-x)/step)
                    if offset<len(record)+gap:
                        continue
                    if offset>len(record)+1:
                        break
                    if abs(l-x-step*offset)>max(2.,step*.17):
                        continue
                    gap=offset-len(record)
                    record.append(ix)
                    step=(l-x)/offset
                size=len(record)
                if size<3 or gap and size<5:
                    continue
                rect=sum(boxes[i][4]>=.78 for i in record)
                if size==3 and (rect<3 or min(s,t)<15):
                    continue
                widths=sorted(boxes[i][2+axis] for i in record)
                heights=sorted(boxes[i][3-axis] for i in record)
                centers=[boxes[i][1-axis] for i in record]
                span=widths[size//2]
                tall=heights[size//2]
                if axis==0 and tall>1.2*span and step<tall:
                    continue
                if widths[-1]>widths[0]*1.8 or heights[-1]>heights[0]*1.68:
                    continue
                if min(span,tall)<13 or max(span,tall)<16:
                    continue
                if size>20:
                    continue
                solidity=sum(boxes[i][4]for i in record)/size
                circles=(size>=5 and max(widths[-1],heights[-1])<=1.1*min(widths[0],heights[0])
                         and min(boxes[i][4]for i in record)>=.68)
                if not circles and (step>3.5*span or min(span,tall)<20 and
                                    (max(span,tall)>min(span,tall)*1.85 or step>2.2*span)):
                    continue
                if min(span,tall)<16 and (size<5 or axis==1 and not circles):
                    continue
                if (solidity<.77 and not circles) or (size<5 and solidity<.9):
                    continue
                if max(centers)-min(centers)>max(3.,tall*.11):
                    continue
                weight=(size-.7*gap+.35*rect)*(s*t)**.38
                pool.append((weight,axis,record))
    used=set()
    result=[]
    for _,axis,ids in sorted(pool,reverse=True):
        if used.intersection(ids) or len(ids)+len(used)>20:
            continue
        used.update(ids)
        result.append((axis,ids))
        if len(result)==3:
            break
    return result


def locate_rows(picture):
    if min(picture.size)<100:
        return []
    frame=picture
    width,height=frame.size
    boxes=component_boxes(frame)
    rows=[]
    for axis,ids in aligned_rows(boxes):
        series=[boxes[i]for i in ids]
        points=[(round(x*999/(width-1)),round(y*999/(height-1)))for x,y,_,_,_ in series]
        if max(p[1-axis] for p in points)<42 or min(p[1-axis] for p in points)>948:
            continue
        if len({p[axis]for p in points})!=len(ids):
            continue
        rows.append((axis,points))
    return rows


def line_boundaries(image):
    width=image.shape[1]
    if width<125:
        return []
    strip=image[:,3:-3].astype(np.int16)
    left=strip-image[:,:-6]
    right=strip-image[:,6:]
    edges=np.maximum(np.minimum(left,right),np.minimum(-left,-right))
    hits=np.count_nonzero(edges>=11,axis=0)/image.shape[0]
    pos=np.flatnonzero(hits>=.30)
    if len(pos)<5 or len(pos)>width*.33:
        return []
    segments=np.split(pos,np.flatnonzero(np.diff(pos)>1)+1)
    if len(segments)>128:
        return []
    raw=[]
    for v in segments:
        if len(v)>7:
            continue
        weight=hits[v]
        raw.append((3+np.average(v,weights=weight),float(np.max(weight))))
    return raw


def line_series(edges,width):
    candidates=[]
    for j,(x,w) in enumerate(edges):
        for i,(y,v) in enumerate(edges[j+1:j+5],start=j+1):
            step=y-x
            if not max(13,width/40)<step<width*.24:
                continue
            picks=[j,i]
            for k in range(i+1,len(edges)):
                u=edges[k][0]
                dist=u-x-step*len(picks)
                tol=max(2.2,.045*step)
                if abs(dist)<=tol:
                    step=(u-x)/len(picks)
                    picks.append(k)
                elif dist>tol:
                    break
            if len(picks)>=5 and (len(picks)-1)*step>=width*.42:
                score=sum(edges[k][1]for k in picks)*step**.65
                candidates.append((score,picks))
    if not candidates:
        return []
    best=max(candidates)[1]
    return [edges[k][0] for k in best]


def board_lines(picture):
    a=np.asarray(picture.convert('L'))
    h,w=a.shape
    xs=line_series(line_boundaries(a),w)
    ys=line_series(line_boundaries(a.T),h)
    if xs and ys and .65<((xs[-1]-xs[0])/(len(xs)-1))/((ys[-1]-ys[0])/(len(ys)-1))<1.55:
        return [[round((x+y)*499.5/(n-1))for x,y in zip(v,v[1:])]for v,n in ((xs,w),(ys,h))]
    return []


def repeated_boxes(frame):
    width,height=frame.size
    edges=component_boxes(frame,33)
    choices=[]
    for x,y,w,h,ratio in edges:
        if (ratio>=.91 and min(w,h)>=21 and w*h>=width*height*.0035
                and w/h>=.35 and w/h<=5 and 25<999*x/width<974 and 43<999*y/height<956):
            choices.append((x,y,w,h))
    def same(a,b):
        x,y,w,h=a
        j,k,r,s=b
        wide=.9<=w/r<=1.11
        high=.9<=h/s<=1.11
        return ((wide and high) or (wide and min(h,s)*2.4>=max(h,s) and abs(y-h/2-k+s/2)<min(h,s)*.16)
                or (high and min(w,r)*2.75>=max(w,r) and abs(y-k)<=min(h,s)*.14))
    keep=[cell for cell in choices if sum(same(cell,other)for other in choices)>=3]
    if not 3<=len(keep)<=16:
        return []
    return [(round(x*999/(width-1)),round(y*999/(height-1)))for x,y,w,h in sorted(keep,key=lambda item:(int(item[1]/12),item[0]))]


def discrete_layout(controls):
    t=str(controls or '').lower()
    return bool(re.search(r'\b(?:click(?:ing|s)?|drag(?:ging)?|tap(?:s|ping)?)\b',t)
                and not re.search(r'\b(?:hold(?:ing)?|aim(?:ing)?|steer(?:ing)?|dodge|shoot(?:ing)?|wasd|release|fire)\b',t))


def layout_data(image):
    if image is None or min(image.size)<100:
        return
    f=image.copy()
    f.thumbnail((1152,1152),Image.Resampling.BILINEAR)
    grid=board_lines(f)
    if grid:
        return 'grid',grid
    boxes=repeated_boxes(f)
    if boxes:
        return 'boxes',boxes
    lines=locate_rows(f)
    if lines:
        return 'aligned',[p for a,line in lines for p in line]


def geometry_text(kind,values):
    lead='Approximate geometry in NOW (0-999). Check relevance and interactivity against the image. '
    if kind=='grid':
        x,y=values
        body='Visible grid cell centers along x '+','.join(map(str,x))+' and y '+','.join(map(str,y))+'.'
    else:
        body=('Box centers'if kind=='boxes'else 'Centers of aligned shapes')+' (x,y) '+' '.join(f'({x},{y})'for x,y in values)+'.'
    if len(body)<=210:
        return lead+body


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.layout_frame=None

    def _step(self,obs,tools):
        self.turn_events=[]
        self.layout_frame=None
        try:
            return super()._step(obs,tools)
        finally:
            self.layout_frame=None

    def _update_crop(self,frame,W,H):
        super()._update_crop(frame,W,H)
        self.layout_frame=frame

    def _plan_request(self,info,el,refused):
        args=super()._plan_request(info,el,refused)
        if (self.layout_frame is None or not discrete_layout(info.get('controls'))
                or self.ctl is not None and self.ctl.on or not self.frames or self.frames[-1][0]!=el):
            return args
        image=self.layout_frame.crop(self.fbox) if self.fbox else self.layout_frame
        data=layout_data(image)
        if not data:
            return args
        kind,points=data
        hint=geometry_text(kind,points)
        if not hint:
            return args
        count=sum(map(len,points)) if kind=='grid' else len(points)
        self.turn_events.append(dict(kind='decision',source='layout',shape=kind,count=count))
        return (*args[:2],args[2]+'\n'+hint,*args[3:])


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
