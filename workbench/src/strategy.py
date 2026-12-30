import re
import numpy as np
from PIL import Image

try:
    import cv2 as _vision
except (ImportError,OSError):
    _vision=None


def sprite_view(image,box=None):
    if _vision is None or image is None:
        return
    if box:
        image=image.crop(box)
    w,h=image.size
    if min(w,h)<60:
        return
    side=max(w,h)
    if side>400:
        image=image.resize((round(w*400/side),round(h*400/side)),Image.Resampling.BILINEAR)
    if min(image.size)<32:
        return
    rgb=np.asarray(image.convert('RGB'))
    q=(rgb>>4).astype(np.int32)
    index=(q[:,:,0]*16+q[:,:,1])*16+q[:,:,2]
    return rgb,index


def sprite_hist(values):
    counts=np.bincount(values.ravel(),minlength=4096).reshape(16,16,16).astype(np.float32)
    for k in range(3):
        p=counts.swapaxes(0,k)
        temp=p.copy()
        p[1:]+=.28*temp[:-1]
        p[:-1]+=.28*temp[1:]
    return counts.ravel()/max(1,len(values.ravel()))


def elongation(values):
    stats=_vision.moments(values)
    x,y,z=stats['mu20'],stats['mu02'],stats['mu11']
    return float(np.hypot(x-y,2*z))/max(x+y,.0001)


def sprite_model(view,bounds):
    if view is None or not isinstance(bounds,(list,tuple)) or len(bounds)!=4 or any(type(n) is not int for n in bounds):
        return
    rgb,code=view
    h,w=code.shape
    a,b,c,d=bounds
    if not(0<=a<c<=999 and 0<=b<d<=999):
        return
    x,y,r,l=[round(v*(dim-1)/999)for v,dim in zip(bounds,(w,h,w,h))]
    u,v=r-x+1,l-y+1
    if min(u,v)<3 or max(u,v)>137 or u>.42*w or v>.47*h or u*v>5200:
        return
    patch=code[y:l+1,x:r+1]
    inner=sprite_hist(patch)
    near=code[max(0,y-v):l+v+1,max(0,x-u):r+u+1]
    outer=(sprite_hist(near)*near.size-inner*patch.size)/max(1,near.size-patch.size)
    scene=sprite_hist(code)
    penalty=np.maximum(outer,scene)
    lut=np.maximum(0,inner-.87*penalty)/(inner+.8*penalty+.008)
    lut[scene>.22]=0
    near_x,near_y=max(1,round(.27*u)),max(1,round(.27*v))
    i,j=max(0,x-near_x),max(0,y-near_y)
    e,f=min(w,r+near_x+1),min(h,l+near_y+1)
    mask=lut[code[j:f,i:e]]
    area=lut[patch]
    if np.count_nonzero(area>.35)<max(4,.045*patch.size) or mask.std()<.13:
        return
    yy,xx=np.indices(mask.shape)
    selected=mask**2
    centre_x,centre_y=(x+r)/2-i,(y+l)/2-j
    left=((xx-centre_x)/u)**2+((yy-centre_y)/v)**2
    mass=selected*np.exp(-2*left)
    total=mass.sum()
    dx=float((mass*xx).sum()/total)
    dy=float((mass*yy).sum()/total)
    luma=_vision.cvtColor(rgb[j:f,i:e],_vision.COLOR_RGB2GRAY)
    feature=luma[mask>.35]
    coverage=float(np.sum(lut[code]**2)/selected.sum())
    gray=luma if coverage>4 and feature.size>=10 and feature.std()>=22 and luma.std()>24 else None
    palette=sprite_hist(code[j:f,i:e])*lut
    palette/=max(.0001,palette.sum())
    return (code.shape,lut,mask,dx,dy,u,v,gray,palette,elongation(selected.astype(np.float32)))


def sprite_similarity(image,mask,energy,squares,mean):
    product=_vision.matchTemplate(image,mask,_vision.TM_CCORR)
    response=2*product/(energy+squares+.0001)
    total=mask.sum()
    variance=energy-mask.mean()*total+squares-mask.size*mean*mean
    centered=2*(product-total*mean)/np.maximum(variance+.0001,.0001)
    return np.minimum(response,.5*(response+centered))


def sprite_hits(view,template):
    if view is None or not template:
        return []
    rgb,code=view
    shape,lut,mask,dx,dy,u,v,gray,palette,aspect=template
    if shape!=code.shape:
        return []
    h,w=shape
    a,b=mask.shape
    image=lut[code]
    sq=_vision.boxFilter(image*image,-1,(b,a),anchor=(0,0),normalize=False)[:h-a+1,:w-b+1]
    square=float(np.sum(mask**2))
    if gray is None and float(sq.max())<.45*square:
        return []
    avg=_vision.boxFilter(image,-1,(b,a),anchor=(0,0),normalize=True)[:h-a+1,:w-b+1]
    overlap=sprite_similarity(image,mask,square,sq,avg)
    best=float(overlap.max())
    if best<.83 and aspect<.62 and max(a,b)<56 and .55<a/b<1.8:
        for angle in (90,180,270):
            transform=_vision.getRotationMatrix2D((dx,dy),angle,1.)
            turned=_vision.warpAffine(mask,transform,(b,a))
            energy=float(np.sum(turned**2))
            if energy<.62*square:
                continue
            overlap=np.maximum(overlap,sprite_similarity(image,turned,energy,sq,avg)-.055)
        best=float(overlap.max())
    peaks=None
    if gray is not None and best<.92:
        peaks=_vision.matchTemplate(_vision.cvtColor(rgb,_vision.COLOR_RGB2GRAY),gray,_vision.TM_CCOEFF_NORMED)
        high=float(peaks.max())
        if high>=.917:
            overlap=np.maximum(overlap,np.where(peaks>=.917,peaks-.02,0.))
            best=float(overlap.max())
    threshold=max(.62,.84*best)
    if best<threshold:
        return []
    points=[]
    for _ in range(14):
        _,quality,_,(x,y)=_vision.minMaxLoc(overlap)
        if quality<threshold:
            break
        ox,oy=x+dx,y+dy
        ratio=sq[y,x]/square
        valid=.45<=ratio<=1.8
        if quality<.84 and valid:
            valid=abs(elongation(image[y:y+a,x:x+b]**2)-aspect)<.56
        if quality<.82 and valid:
            sample=sprite_hist(code[y:y+a,x:x+b])*lut
            sample/=max(.0001,sample.sum())
            similarity=float(np.minimum(palette,sample).sum())
            valid=similarity>.42 and (quality>=.73 or similarity>.61)
        if valid or peaks is not None and peaks[y,x]>=.917:
            points.append((round(999*ox/(w-1)),round(999*oy/(h-1)),round(999*u/w),round(999*v/h),quality))
            if len(points)==10:
                break
        rx,ry=max(2,round(u*.72)),max(2,round(v*.72))
        overlap[max(0,y-ry):y+ry+1,max(0,x-rx):x+rx+1]=-1
    return points


WATCH_REQUEST=(
    "WATCH: name x1 y1 x2 y2; ... or none. Mark up to 3 distinctive small objects in NOW "
    "(avatar, target, item, button). Tight boxes, top left to bottom right on 0-999. "
    "Example: ship 285 440 322 504; enemy 591 60 621 97. Use single short names. "
    "Fresh appearance matches will be estimated from later pixels. Your control(s) can call "
    "s.locate('ship') for a list of matching blobs, strongest first. Check for [] before using. "
    "Write keep to retain earlier examples."
)


def read_watches(text):
    row=None
    for line in text.splitlines():
        if re.match(r'^\s*\**CODE\**\s*:',line,re.I):
            break
        match=re.match(r'^\s*\**WATCH\**\s*:\s*\**(.*?)\s*$',line,re.I)
        if match:
            if row is not None:
                return
            row=match[1].strip().lower()
    if not row or row in ('keep','keep.'):
        return
    if row in ('-','none','none.','stop'):
        return {}
    selected={}
    for item in row[:330].split(';')[:5]:
        atoms=re.sub(r'[\[\](),:=]',' ',item).split()
        if len(atoms)!=5 or not re.fullmatch('[a-z][a-z0-9_]{0,16}',atoms[0]):
            continue
        if not all(re.fullmatch('[0-9]{1,3}',v)for v in atoms[1:]):
            continue
        a,b,c,d=map(int,atoms[1:])
        if a<c and b<d and atoms[0] not in selected:
            selected[atoms[0]]=a,b,c,d
        if len(selected)==3:
            break
    return selected or None


def watch_text(observations):
    active=[]
    for name,rows in observations.items():
        if rows:
            coords=' '.join(f'({x},{y})' for x,y,*_ in rows[:4])
            active.append(name+' '+coords)
    if not active:
        return ''
    return 'Possible centers NOW from earlier marked objects, 0-999. Verify visually. '+' | '.join(active)


def watch_lookup(matches,counter=None):
    def locate(name):
        if type(name) is not str:
            return []
        result=[]
        hits=matches.get(name[:18].lower(),())
        if counter is not None:
            counter[0]+=1
            counter[1]+=int(bool(hits))
        for x,y,w,h,quality in hits:
            left,top=max(0,x-w//2),max(0,y-h//2)
            right,bottom=min(999,left+w-1),min(999,top+h-1)
            result.append(Blob(x,y,right-left+1,bottom-top+1,1,left,top,right,bottom))
        return result
    return locate


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.examples={}
        self.query_count=None
        self.expiry=-1.
        self.scope=self.anchor=self.prior_small=None
        self.picture=self.sample=self.hits=None

    def _step(self,obs,tools):
        self.turn_events=[]
        self.picture=self.sample=self.hits=None
        try:
            return super()._step(obs,tools)
        finally:
            self.picture=self.sample=self.hits=None

    def _update_crop(self,frame,W,H):
        super()._update_crop(frame,W,H)
        scope=(frame.size,self.fbox)
        shifted=self.prior_small is not None and float(np.abs(self.prev_small-self.prior_small).mean())>BIG_CHANGE
        if shifted or self.scope!=scope or self.last_elapsed>self.expiry:
            self.examples={}
        if shifted or self.scope!=scope:
            self.anchor=None
        self.prior_small=self.prev_small
        self.scope=scope
        self.picture=frame

    def _watch_frame(self):
        if self.sample is None:
            self.sample=sprite_view(self.picture,self.fbox)
        return self.sample

    def _watch_hits(self):
        if not self.examples or self.picture is None:
            return {}
        if self.hits is None:
            image=self._watch_frame()
            self.hits={name:sprite_hits(image,model)for name,model in self.examples.items()}
        return self.hits

    def _plan_request(self,info,el,refused):
        args=super()._plan_request(info,el,refused)
        marker='\nCODE: none, keep, or a controller'
        if _vision is None or marker not in args[0] or self.picture is None:
            return args
        image=self._watch_frame()
        if image is None:
            return args
        self.anchor=el,self.scope,image
        system=args[0].replace(marker,'\n'+WATCH_REQUEST+marker,1)
        hits=self._watch_hits()
        note=watch_text(hits)
        self.turn_events.append(dict(kind='decision',source='watch-request',
                                     active=len(hits),seen=sum(bool(v)for v in hits.values())))
        return (system,args[1],args[2]+('\n'+note if note else ''),*args[3:])

    def _read_advice(self,out,el,*,allow_actions=True):
        old,self.anchor=self.anchor,None
        if old and allow_actions and old[:2]==(el,self.scope) and 0<=self.last_elapsed-el<=35:
            targets=read_watches(out)
            if targets is not None:
                pending={k:sprite_model(old[2],b)for k,b in targets.items()}
                self.examples={k:v for k,v in pending.items()if v is not None}
                self.hits=None
                self.expiry=el+40
                self.turn_events.append(dict(kind='watch',source='watch-boxes',marked=len(targets),
                                             built=len(self.examples)))
        return super()._read_advice(out,el,allow_actions=allow_actions)

    def _act_prompt(self,info,el,refused,skey):
        text=super()._act_prompt(info,el,refused,skey)
        found=self._watch_hits()
        note=watch_text(found)
        if not note:
            return text
        self.turn_events.append(dict(kind='decision',source='watch-actor',seen=sum(bool(v)for v in found.values())))
        return note+'\n'+text

    def _watch_compile(self,src):
        fn,error=ctl_compile(src)
        if fn is None or 'locate' not in src:
            return fn,error
        def measured(state):
            current=state._cur is self.ctl_vnow
            positions=self._watch_hits()if current else {}
            state.locate=watch_lookup(positions,self.query_count if current else None)
            return fn(state)
        return measured,error

    def _ctl_advice(self,out):
        if 'locate' not in out or _vision is None:
            return super()._ctl_advice(out)
        from types import FunctionType
        base=QwenAgent._ctl_advice
        scope=dict(base.__globals__,ctl_compile=self._watch_compile)
        advise=FunctionType(base.__code__,scope,base.__name__,base.__defaults__,base.__closure__)
        return advise(self,out)

    def _ctl_step(self,frame,el,delta,refused,W,H,skey):
        if not self.ctl or 'locate' not in self.ctl.src:
            return super()._ctl_step(frame,el,delta,refused,W,H,skey)
        self._watch_hits()
        self.query_count=[0,0]
        try:
            return super()._ctl_step(frame,el,delta,refused,W,H,skey)
        finally:
            count,seen=self.query_count
            self.query_count=None
            if count:
                self.turn_events.append(dict(kind='watch',source='watch-controller',asked=count,seen=seen))


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
