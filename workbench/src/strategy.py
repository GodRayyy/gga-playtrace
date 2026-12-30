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


def repeated_view(samples,before):
    if len(samples) not in (3,4) or any(v is None for v in samples):
        return
    a,b,c=samples[-3:]
    if a.shape!=b.shape or a.shape!=c.shape:
        return
    step1,step2=float(np.abs(a-b).mean()),float(np.abs(c-b).mean())
    if max(step1,step2)<=.0004 and before is not None and a.shape==before.shape:
        if float(np.abs(a-before).mean())<=.0004:
            return 'quiet'
    if min(step1,step2)>=.002 and float(np.abs(c-a).mean())<.0004:
        return 'cycle'
    if (len(samples)==4 and samples[0].shape==c.shape and min(step1,step2)>=.002
            and float(np.abs(c-samples[0]).mean())<.0004):
        return 'cycle3'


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


def mark_picture(frame,box,previous,compiler):
    from PIL import ImageDraw,ImageFont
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
        if len(sites)>=8:
            break
    if not sites:
        return None,{}
    sites.sort(key=lambda c:(round(c[1]*(h-1)/15000),c[0]))
    options={chr(65+i):(x,y) for i,(x,y,_) in enumerate(sites)}
    draw=ImageDraw.Draw(picture)
    try:
        font=ImageFont.load_default(size=20)
    except TypeError:
        font=ImageFont.load_default()
    for k,(u,v) in [('X',previous[-1])]+list(options.items()):
        x,y=round(u*(w-1)/999),round(v*(h-1)/999)
        mx=min(w-15,max(14,x))
        my=y-24 if y>=39 else y+24
        my=min(h-15,max(14,my))
        color='#ff6680' if k=='X' else '#fff33c'
        draw.line((mx,my,x,y),fill='black',width=5)
        draw.line((mx,my,x,y),fill=color,width=3)
        draw.ellipse((x-4,y-4,x+4,y+4),fill=color,outline='black',width=2)
        draw.rectangle((mx-13,my-13,mx+13,my+13),fill=color,outline='black',width=2)
        a,b,c,d=draw.textbbox((0,0),k,font=font)
        draw.text((mx-(a+c)//2,my-(b+d)//2),k,fill='black',font=font,stroke_width=1)
    return picture,options


def read_choice(text,options):
    if not isinstance(text,str):
        return None
    code=text.strip()
    return options.get(code) if len(code)==1 else None


CHOICE_RULE='Choose your next game action. Output exactly one uppercase letter.'


def choice_text(brief,options):
    return (brief+'\nMultiple clicks on red X failed. Choose the best yellow label or X to stay. '
            'No links, credits, reset or quitting.\nOptions: '+', '.join([*options,'X'])+'\nLetter:')


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.selections=deque(maxlen=4)
        self.last_choice=None
        self.checked_at=-100.
        self.choice_previous=self.choice_frame=None
        self.choice_info=getattr(self,'choice_info',None)

    def _step(self,obs,tools):
        self.turn_events=[]
        info=getattr(obs,'info',None) or {}
        previous,self.last_choice=self.last_choice,None
        self.choice_info=info if search_clicks(info) else None
        if (not self.choice_info or not previous or
                not read_click(getattr(obs,'last_action',None) or {},getattr(obs,'frame',None),
                               getattr(obs,'held',None) or {},getattr(obs,'program_left_s',0.) or 0.,
                               getattr(obs,'program',None) or ()) or
                not .19<=float(obs.elapsed_s)-previous[0]<=4.81):
            self.selections.clear()
            previous=None
        self.choice_previous=previous
        self.choice_frame=None
        try:
            return super()._step(obs,tools)
        finally:
            self.choice_previous=self.choice_frame=self.choice_info=None

    def _update_crop(self,frame,W,H):
        super()._update_crop(frame,W,H)
        self.choice_frame=frame
        prior=self.choice_previous
        if prior and prior[1]==self.box and prior[3]==self.game_epoch:
            self.selections.append((prior[2],self.prev_small,prior[4]))
        else:
            self.selections.clear()

    def _other_click(self,points,el,W,H):
        info=self.choice_info
        comp=Compiler(W,H,self.table,self.pointer,self.box)
        try:
            pic,options=mark_picture(self.choice_frame,self.box,points,comp)
            if not options:
                return None,'empty'
            brief=self._brief(info)+'\n'+self._time(info,el)
            answer=MANAGER.generate(CHOICE_RULE,[pic],choice_text(brief,options),'',6,'line')
        except (ValueError,OSError,TimeoutError,RuntimeError):
            return None,'error'
        target=read_choice(answer,options)
        return (target,'switch') if target else (None,'keep')

    def _send(self,ops,W,H,el,skey):
        point=one_target(ops) if self.mode=='act' and self.choice_info else None
        if (point and len(self.selections)>=3 and self.choice_frame is not None
                and self.choice_frame.size==(W,H) and el-self.checked_at>=3.
                and (self.choice_info.get('remaining_s') is None or float(self.choice_info['remaining_s'])>=2.)
                and self.table.has('click')):
            samples=list(self.selections)
            points=[xy for xy,_,_ in samples]+[point]
            if len(samples)==4 and not cluster(points):
                samples,points=samples[1:],points[1:]
            state=None
            if cluster(points):
                state=repeated_view([pic for _,pic,_ in samples],samples[-3][2])
            if state:
                self.checked_at=el
                alternative,outcome=self._other_click(points,el,W,H)
                self.turn_events.append(dict(kind='decision',source='marked-choice',state=state,outcome=outcome))
                self.selections.clear()
                if alternative:
                    point=alternative
                    ops=[dict(ops[0],xy=point)]
        action=super()._send(ops,W,H,el,skey)
        if point and action.tool=='click' and action.params.get('button','left')=='left':
            self.last_choice=el,self.box,point,self.game_epoch,self.prev_small
        return action


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
