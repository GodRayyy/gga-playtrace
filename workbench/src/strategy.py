import re
import numpy as np


def pointer_task(controls):
    return bool(re.search(r'\b(?:click(?:s|ed|ing)?|drag(?:s|ging)?|tap(?:s|ping)?|mouse|cursor|pointer|touch)\b',str(controls or ''),re.I))


def detail_patches(picture):
    k=max(1,-(-max(picture.size)//448))
    view=picture.reduce(k) if k>1 else picture
    return visible_patches(np.asarray(view))


def visible_patches(view):
    if view is None or view.ndim!=3 or view.shape[2]!=3:
        return []
    h,w=view.shape[:2]
    if min(h,w)<48 or max(h,w)>448:
        return []
    try:
        import cv2
    except (ImportError,OSError):
        return []
    names=('red','orange','yellow','green','cyan','blue','purple','pink','white')
    code=np.zeros(180,np.uint8)
    for i,(a,b) in enumerate(((0,8),(8,21),(21,36),(36,82),(82,97),(97,127),(127,151),(151,173))):
        code[a:b]=i
    hue,sat,val=cv2.split(cv2.cvtColor(view.astype(np.uint8),cv2.COLOR_RGB2HSV))
    colors=code[hue]
    colors[(sat<86)|(val<119)]=255
    colors[(sat<=45)&(val>=215)]=8
    nmin=max(8,round(w*h*.00014))
    kernel=np.ones((3,3),np.uint8)
    found=[]
    for j,name in enumerate(names):
        mask=cv2.compare(colors,j,cv2.CMP_EQ)
        area=cv2.countNonZero(mask)
        if not nmin<=area<=w*h*.17:
            continue
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel) if area<w*h*.015 else mask
        n,_,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
        if n>256:
            continue
        for x,y,a,b,m in stats[1:].tolist():
            if min(a,b)<4 or m<nmin or a>.32*w or b>.27*h or not .21<=a/b<=8.5:
                continue
            if x==0 or y==0 or x+a==w or y+b==h:
                continue
            fill=m/(a*b)
            if fill<.29 or (j==8 and (b<.035*h or y+b<h*.074)):
                continue
            score=(.5+fill)*min(m,120)**.5/(1+area/(w*h*.022))
            if y+b<h*.055:
                score*=.35
            if j==8:
                score*=.72
            cx,cy=x+a*.5,y+b*.5
            found.append((score,name,cx,cy,a,b))
    top=[]
    counts={}
    while found and len(top)<8:
        token=max(found,key=lambda r:(r[0]/(1+counts.get(r[1],0)*.62),r[1:]))
        found.remove(token)
        _,name,x,y,a,b=token
        if any(abs(x-u)<max(a,c)*.38 and abs(y-v)<max(b,d)*.38 for _,_,u,v,c,d in top):
            continue
        top.append(token)
        counts[name]=counts.get(name,0)+1
    return [(('wide ' if a>2.2*b else 'tall ' if b>2.2*a else '')+name,round(x*999/w),round(y*999/h))
            for _,name,x,y,a,b in sorted(top,key=lambda p:p[2])]


def patch_note(items):
    groups={}
    for name,x,y in items:
        groups.setdefault(name,[]).append(f'({x},{y})')
    if not groups:
        return ''
    lines=[name+' '+' '.join(points)for name,points in groups.items()]
    return 'Some centers (X,Y) by color\n'+'\n'.join(lines)+'\nUse only those matching your intended target.'


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.patch_frame=None

    def _update_crop(self,frame,W,H):
        super()._update_crop(frame,W,H)
        self.patch_frame=frame

    def _step(self,obs,tools):
        self.turn_events=[]
        self.patch_frame=None
        try:
            return super()._step(obs,tools)
        finally:
            self.patch_frame=None

    def _act_prompt(self,info,el,refused,skey):
        text=super()._act_prompt(info,el,refused,skey)
        if not pointer_task(info.get('controls')) or self.patch_frame is None:
            return text
        picture=self.patch_frame.crop(self.fbox) if self.fbox else self.patch_frame
        items=detail_patches(picture)
        if not items:
            return text
        self.turn_events.append(dict(kind='decision',source='color-centers',count=len(items)))
        before,last=text.rsplit('\n',1)
        return before+'\n'+patch_note(items)+'\n'+last


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
