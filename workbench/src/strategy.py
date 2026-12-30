import re
import io
import math
import time
import numpy as np
from PIL import Image


def target_patch(data,point,shape,side):
    with Image.open(io.BytesIO(data)) as src:
        w,h=shape
        if src.size!=shape:
            return
        if min(w,h)>=500:
            src.draft('RGB',(w//2,h//2))
        scale=np.array(src.size,dtype=np.float32)/(w,h)
        u,v=np.rint(np.asarray(point)*scale).astype(int)
        patch=src.crop((u-side,v-side,u+side+1,v+side+1))
        return np.asarray(patch.convert('RGB'),np.float32),scale


def track_patch(ref,old,radius,search):
    side=old.shape[0]//2
    axis=np.arange(-radius,radius+1,max(1,radius//5))
    oy,ox=np.meshgrid(axis,axis,indexing='ij')
    ix,iy=side+ox.ravel(),side+oy.ravel()
    colors=ref[iy,ix]
    if colors.std(0).max()<25:
        return
    def costs(dx,dy):
        samples=old[dy[:,None]+iy,dx[:,None]+ix]
        return np.minimum(110,np.abs(samples-colors)).mean((1,2))
    offsets=np.arange(-search,search+1,2)
    dx,dy=[d.ravel() for d in np.meshgrid(offsets,offsets)]
    err=costs(dx,dy)
    best=err.argmin()
    x,y=dx[best],dy[best]
    if max(abs(x),abs(y))>=search:
        return
    k=np.arange(-2,3)
    xx,yy=[d.ravel() for d in np.meshgrid(k+x,k+y)]
    fit=costs(xx,yy)
    i=int(fit.argmin())
    x,y=int(xx[i]),int(yy[i])
    lower=float(fit[i])
    static=float(err[len(err)//2])
    far=err[(dx-x)**2+(dy-y)**2>=max(3,radius*.6)**2]
    if lower>15 or lower>.6*static or static<3.5 or not len(far) or far.min()<lower*1.45+1.5:
        return
    return np.array([x,y],np.float32)


def intercept(frames,x,y,delay,shape):
    try:
        return estimate_pointer(frames,x,y,delay,shape)
    except (OSError,ValueError,TypeError,IndexError):
        return


def estimate_pointer(frames,x,y,delay,shape):
    if not frames or len(frames)<4 or not .19<=delay<=.61:
        return
    w,h=shape
    times=[float(t) for t,_ in frames[-4:]]
    if not all(.04<=b-a<=.06 for a,b in zip(times,times[1:])):
        return
    factor=2 if min(shape)>=500 else 1
    radius=max(5,min(12,round(min(shape)*.021/factor)))
    if min(x,w-1-x,y,h-1-y)<radius*factor:
        return
    search=radius*2
    estimates=[]
    for i in (-1,-3,-4):
        data=target_patch(frames[i][1],(x,y),shape,search+radius+2)
        if data is None:
            return
        patch,scale=data
        if i==-1:
            ref=patch
            continue
        v=track_patch(ref,patch,radius,search)
        if v is None:
            return
        estimates.append(-v/(times[-1]-times[i]))
    recent,full=estimates
    if np.linalg.norm(recent-full)>max(6,.32*np.linalg.norm(full)):
        return
    final_step=target_patch(frames[-2][1],(x,y),shape,search+radius+2)
    if final_step is None:
        return
    region=slice(search+2,search+2+radius*2+1)
    old=final_step[0][region,region]
    last=np.abs(ref[region,region]-old).mean()
    span=np.abs(ref[region,region]-patch[region,region]).mean()
    if last<max(1.2,.12*span):
        return
    dx,dy=np.rint(-recent*(times[-1]-times[-2])).astype(int)
    if dx==0 and dy==0:
        return
    aligned=final_step[0][region.start+dy:region.stop+dy,region.start+dx:region.stop+dx]
    if np.abs(ref[region,region]-aligned).mean()>=.92*last:
        return
    move=(recent*.35+full*.65)*delay/scale
    if not radius*factor*.45<=np.linalg.norm(move)<=min(w,h)*.16:
        return
    a,b=int(round(x+move[0])),int(round(y+move[1]))
    if 0<=a<w and 0<=b<h:
        return a,b


def pointer_game(info):
    controls=str(info.get('controls') or '').lower()
    if re.search(r'\b(?:drag|release|charge|turns?|power|swipe)\b',controls):
        return False
    mouse=r'\b(?:mouse|pointer|cursor)\b'
    shooting=r'\b(?:aim(?:s|ing)?|shoot(?:s|ing)?|fire|fires|firing|throw(?:s|ing)?)\b'
    click=r'\b(?:click(?:ing)?|(?:left|mouse) button)\b'
    for section in re.split(r'[.;!?\n]',controls):
        if not re.search(shooting,section):
            continue
        if re.search(mouse,section) and re.search(r'\baim(?:s|ing)?\b',section):
            return True
        if re.search(click+r'(?: to| anywhere.{0,32} to| lets you| and| will| on.{0,18} to)? '+shooting,section):
            return True
        if re.search(shooting+r'.{0,22}(?:with|by|using) '+r'.{0,14}'+click,section):
            return True
    return False


def aiming_action(ops):
    if len(ops)!=1 or ops[0].get('xy') is None:
        return False
    o=ops[0]
    return ((o['op']=='click' and o.get('b')=='left') or
            (o['op']=='hold' and 'left' in o.get('buttons',())) or
            (o['op']=='move' and not o.get('ms')))


def action_grid(point,bounds):
    x,y=point
    x0,y0,x1,y1=bounds
    if x0<=x<x1 and y0<=y<y1 and min(x1-x0,y1-y0)>=2:
        return round((x-x0)*999/(x1-x0-1)),round((y-y0)*999/(y1-y0-1))


def slot(seconds,pad):
    return .2*max(1,math.ceil(max(seconds,pad)*5))


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]

    def _step(self,obs,tools):
        self.pointer_start=time.perf_counter()
        self.turn_events=[]
        info=getattr(obs,'info',None) or {}
        self.fast_frames=()
        if (pointer_game(info) and info.get('fps',20)==20 and info.get('grid_frames',4)==4
                and not _refusal(getattr(obs,'last_action',None))
                and not (getattr(obs,'last_action',None) or {}).get('dropped')):
            self.fast_frames=getattr(obs,'frames',None) or ()
        try:
            return super()._step(obs,tools)
        finally:
            self.fast_frames=()

    def _send(self,ops,W,H,el,skey):
        report=None
        if self.fast_frames and self.mode=='act' and aiming_action(ops):
            x,y=Compiler(W,H,self.table,self.pointer,self.box).pix(ops[0]['xy'])
            pad=T('ACT_SECONDS')
            delay=slot(time.perf_counter()-self.pointer_start+.015,pad)
            future=intercept(self.fast_frames,x,y,delay,(W,H)) if delay>=.4 else None
            if future:
                target=action_grid(future,self.box or (0,0,W,H))
                if target and slot(time.perf_counter()-self.pointer_start+.005,pad)==delay:
                    ops=[dict(ops[0],xy=target)]
                    report=dict(kind='decision',source='pointer-'+self.mode,delay_ms=round(delay*1000))
        sent=super()._send(ops,W,H,el,skey)
        if report and sent.tool!='skip':
            self.turn_events.append(report)
        return sent


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
