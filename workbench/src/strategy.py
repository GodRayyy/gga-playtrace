import re
from collections import deque

import numpy as np


def discrete_pointer(controls):
    text=str(controls or '').lower()
    return bool(re.search(r'\b(?:click(?:s|ing)?|taps?|tapping)\b',text)
                and not re.search(r'\b(?:hold(?:s|ing)?|held|releas(?:e[sd]?|ing)|steer(?:s|ing)?|aim(?:s|ing)?)\b',text))


def landing_press(frame,held,remaining,program):
    if (held.get('keys') or held.get('buttons')!=['left']
            or not isinstance(remaining,(int,float)) or not .095<=remaining<=.105
            or not isinstance(program,(list,tuple)) or len(program)!=2):
        return False
    down,up=program
    if not isinstance(down,dict) or not isinstance(up,dict):
        return False
    x,y=down.get('x'),down.get('y')
    return (type(x) is int and type(y) is int and min(x,y)>=0 and held.get('pointer')==[x,y]
            and down.get('buttons')==['left'] and down.get('keys')==[]
            and down.get('start_frame')==frame and down.get('end_frame')==frame+2
            and up.get('start_frame')==frame+2 and up.get('buttons')==[] and up.get('keys')==[]
            and up.get('x') is None and up.get('y') is None)


def read_click(receipt,frame,held,remaining=0.,program=()):
    if (type(frame) is not int or frame<=0 or type(receipt.get('frame')) is not int
            or receipt.get('frame')!=frame or receipt.get('ok') is not True or receipt.get('tool')!='click'
            or any(receipt.get(k) for k in ('dropped','replaced','error','notice'))):
        return False
    return ((remaining==0 and not held.get('keys') and not held.get('buttons') and not program)
            or landing_press(frame,held,remaining,program))


def underlined_link(frame,x,y):
    w,h=frame.size
    if not (0<=x<w and 0<=y<h):
        return False
    left,top=max(0,x-16),max(0,y-20)
    rgb=np.asarray(frame.crop((left,top,min(w,x+17),min(h,y+23))).convert('RGB'),dtype=np.int16)
    r,g,b=rgb.transpose(2,0,1)
    ink=b-np.maximum(r,g)
    blue=(ink>=35)&(r<200)&(g<200)
    bright=np.min(rgb,axis=2)>211
    under=blue&(np.maximum(r,g)<125)
    for line in range(max(11,y-top-1),min(len(blue)-2,y-top+20)):
        if not under[line,x-left] or under[line].sum()<13:
            continue
        lo=hi=x-left
        while lo>0 and under[line,lo-1]:
            lo-=1
        while hi+1<rgb.shape[1] and under[line,hi+1]:
            hi+=1
        if hi-lo<12:
            continue
        span=slice(lo,hi+1)
        glyphs=blue[line-11:line-1,span]
        if bright[line+1:line+3,span].mean()<.85 or bright[line-11:line-1,span].mean()<.25:
            continue
        if .09<glyphs.mean()<.68 and np.count_nonzero(glyphs.any(axis=1))>=5:
            return True
    return False


def search_clicks(info):
    controls=str(info.get('controls') or '')
    words=controls+' '+str(info.get('description') or '')
    return bool(discrete_pointer(controls) and not re.search(
        r'\b(?:autofire|fire|firing|shoot(?:s|ing)?|spam|rapid(?:ly)?|clicker|rhythm|repeatedly|'
        r'mash|repeat(?:ed)? clicks?|as (?:often|fast) as|per (?:second|click)|double[ -]?click)\b',words,re.I))


def one_target(ops):
    if len(ops)!=1 or ops[0].get('op')!='click' or ops[0].get('b')!='left':
        return
    xy=ops[0].get('xy')
    if isinstance(xy,(tuple,list)) and len(xy)==2 and all(type(a) is int and 0<=a<=999 for a in xy):
        return tuple(xy)


def cluster(points):
    return 4<=len(points)<=5 and all(max(v)-min(v)<=24 for v in zip(*points))


def panel_marks(rgb):
    h,w=rgb.shape[:2]
    rim=np.concatenate([rgb[:3].reshape(-1,3),rgb[-3:].reshape(-1,3)])
    bg=np.median(rim,axis=0).astype(np.int16)
    if np.mean(np.max(np.abs(rim.astype(np.int16)-bg),axis=1)<24)<.72:
        return []
    import cv2
    filled=cv2.inRange(rgb,tuple((bg-42).tolist()),tuple((bg+42).tolist()))==0
    active=filled.mean(axis=1)>.70
    edges=np.flatnonzero(np.diff(np.r_[0,active,0]))
    out=[]
    for top,bottom in edges.reshape(-1,2):
        if top<3 or bottom>h-3 or not max(18,h*.09)<=bottom-top<h*.72:
            continue
        if max(filled[top-3:top].mean(),filled[bottom:bottom+3].mean())>.27:
            continue
        cols=np.flatnonzero(filled[top:bottom].mean(axis=0)>.65)
        if len(cols)<.67*w:
            continue
        band=rgb[top:bottom]
        lum=band.astype(np.int16).mean(axis=2)
        typical=np.median(lum[::3,::3])
        ink=(np.abs(lum-typical)>82)&filled[top:bottom]
        rows=np.flatnonzero(ink.sum(axis=1)>=3)
        if len(rows)<4 or ink.mean()>.13:
            continue
        lines=np.split(rows,np.flatnonzero(np.diff(rows)>2)+1)
        for line in reversed(lines):
            if len(line)<4 or line[-1]-line[0]>.35*len(lum):
                continue
            marks=np.flatnonzero(ink[line].sum(axis=0)>=1)
            if len(marks)<12 or np.max(np.diff(marks))>max(14,.05*w):
                continue
            cx=float(marks[0]+marks[-1])*.5
            cy=float(line[0]+line[-1])*.5+top
            if cy<top+.57*len(lum):
                break
            out.append((2.,cx,cy,'row'))
            break
    return out


def choice_sites(picture):
    try:
        import cv2
    except (ImportError,OSError):
        return []
    w,h=picture.size
    if min(h,w)<48 or max(h,w)>1024:
        return []
    rgb=np.asarray(picture if picture.mode=='RGB' else picture.convert('RGB'))
    items=panel_marks(rgb)
    grad=cv2.morphologyEx(rgb,cv2.MORPH_GRADIENT,np.ones((2,2),np.uint8))
    r,g,b=cv2.split(grad)
    edge=cv2.compare(cv2.max(r,cv2.max(g,b)),48,cv2.CMP_GE)
    contours,_=cv2.findContours(edge,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    bounds=[]
    if len(contours)<3600:
        for c in contours:
            i,j,a,b=cv2.boundingRect(c)
            if (min(i,j,w-i-a,h-j-b)<1 or min(a,b)<12 or a<.025*w or b<.028*h
                    or a>.43*w or b>.48*h or not .36<a/b<=6):
                continue
            fill=cv2.contourArea(c)/((a-1)*(b-1))
            if fill<.71:
                continue
            score=(a*b/(h*w))**.38*min(fill,1.)
            items.append((score,i+(a-2)*.5,j+(b-2)*.5,'box'))
            if a*b>.008*w*h and len(bounds)<100:
                bounds.append((i,j,a,b,score))
    return [(round(x*999/(w-1)),round(y*999/(h-1)),name)
            for score,x,y,name in sorted(items,key=lambda p:(-p[0],p[2],p[1]))[:80]
            if name=='row' or not any(a+2<x<a+c-2 and b+2<y<b+d-2 and
                                     abs(a+(c-2)*.5-x)+abs(b+(d-2)*.5-y)>9 and
                                     s>score*1.7 for a,b,c,d,s in bounds)]


def single_site(frame,box,previous,compiler):
    picture=frame.crop(box) if box else frame.copy()
    picture=picture.convert('RGB')
    picture.thumbnail((1024,1024))
    w,h=picture.size
    sites=[]
    for x,y,kind in choice_sites(picture):
        if min(x,y)<16 or max(x,y)>983:
            continue
        if any(max(abs(x-u),abs(y-v))<65 for u,v in previous):
            continue
        if any(abs(x-u)*(w-1)<37000 and abs(y-v)*(h-1)<36000 for u,v,_ in sites):
            continue
        if underlined_link(frame,*compiler.pix((x,y))):
            continue
        sites.append((x,y,kind))
        if len(sites)>1:
            return
    if sites:
        return sites[0][:2]


def same_area(a,b):
    return max(abs(a[0]-b[0]),abs(a[1]-b[1]))<=24


def remote_ink(then,now,point,view):
    from PIL import ImageChops
    if then.size!=now.size:
        return False
    w,h=now.size
    x,y=point
    if not (0<=x<w and 0<=y<h):
        return False
    mask=ImageChops.difference(then.convert('L'),now.convert('L')).point([0]*36+[255]*220)
    bounds=mask.getbbox()
    if not bounds:
        return False
    a,b,c,d=bounds
    left,top,right,bottom=view or (0,0,w,h)
    if not (0<=left<=a<c<=right<=w and 0<=top<=b<d<=bottom<=h):
        return False
    if (c-a>max(32,w*.07) or d-b>max(24,h*.07) or
            a-18<=x<c+18 and b-18<=y<d+18):
        return False
    return 10<=mask.crop(bounds).histogram()[255]<=max(64,.001*w*h)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.quiet_clicks=deque(maxlen=3)
        self.last_try=-100.
        self.issued=self.landing=self.response=None
        self.trial_frame=None
        self.trial_info=getattr(self,'trial_info',None)

    def _step(self,obs,tools):
        self.turn_events=[]
        prior,self.issued=self.issued,None
        self.landing=None
        info=getattr(obs,'info',None) or {}
        held=getattr(obs,'held',None) or {}
        if (prior and .19<=float(obs.elapsed_s)-prior[0]<=4.81 and held.get('pointer')==list(prior[3]) and
                read_click(getattr(obs,'last_action',None) or {},getattr(obs,'frame',None),held,
                           getattr(obs,'program_left_s',0.) or 0.,getattr(obs,'program',None) or ())):
            self.landing=prior
        self.trial_info=info if search_clicks(info) else None
        self.trial_frame=None
        try:
            return super()._step(obs,tools)
        finally:
            self.trial_frame=self.trial_info=self.landing=None

    def _update_crop(self,frame,W,H):
        super()._update_crop(frame,W,H)
        prior=self.landing
        if (self.trial_info and frame.size==(W,H) and prior and prior[1]==self.game_epoch
                and prior[2]==self.box and self.frames):
            self.trial_frame=frame
        else:
            self.quiet_clicks.clear()
            self.response=None
            self.landing=None
            if self.trial_info and frame.size==(W,H):
                self.trial_frame=frame

    def _try_point(self,point,el,W,H):
        prior=self.landing
        ready,self.response=self.response,None
        if not prior:
            return
        _,_,view,actual,old,target,attempt=prior
        frame=self.trial_frame
        steady=self.frames[-2][1]==self.frames[-1][1] if len(self.frames)>=2 else False
        if attempt:
            self.quiet_clicks.clear()
            if steady and same_area(old,point) and attempt<4:
                self.response=frame,prior
            return
        if ready:
            before,sent=ready
            if (same_area(sent[4],old) and same_area(sent[4],point) and sent[2]==view and
                    remote_ink(before,frame,sent[3],view) and not underlined_link(frame,*sent[3])):
                self.quiet_clicks.clear()
                return sent[5],sent[6]+1
        if not steady:
            self.quiet_clicks.clear()
            return
        self.quiet_clicks.append(old)
        recent=[*self.quiet_clicks,point]
        if el-self.last_try>=3. and cluster(recent):
            self.quiet_clicks.clear()
            self.last_try=el
            comp=Compiler(W,H,self.table,self.pointer,self.box)
            target=single_site(frame,self.box,recent,comp)
            if target:
                return target,1

    def _send(self,ops,W,H,el,skey):
        point=one_target(ops) if self.mode=='act' and self.trial_info and self.trial_frame is not None else None
        attempt=0
        if (point and self.table.has('click') and
                (self.trial_info.get('remaining_s') is None or float(self.trial_info['remaining_s'])>=1.)):
            try:
                decision=self._try_point(point,el,W,H)
            except (ValueError,RuntimeError,OSError):
                decision=None
            if decision:
                target,attempt=decision
                ops=[dict(ops[0],xy=target)]
                self.turn_events.append(dict(kind='decision',source='single-site',attempt=attempt))
        else:
            self.response=None
            self.quiet_clicks.clear()
        action=super()._send(ops,W,H,el,skey)
        if point and action.tool=='click' and action.params.get('button','left')=='left':
            pos=action.params['x'],action.params['y']
            self.issued=el,self.game_epoch,self.box,pos,point,one_target(ops),attempt
        return action


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
