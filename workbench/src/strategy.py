from collections import deque
from types import FunctionType
from PIL import Image
import re
import numpy as np


def image_ok(frame):
    return frame is not None and frame.ndim==3 and frame.shape[2]==3 and min(frame.shape[:2])>=8 and max(frame.shape[:2])<=256


def integral_sum(grid,h,w):
    return grid[h:,w:]+grid[:-h,:-w]-grid[h:,:-w]-grid[:-h,w:]


def smooth_view(frame,box):
    image=frame.crop(box) if box else frame
    scale=min(1.,240/max(image.size))
    size=tuple(max(1,round(x*scale)) for x in image.size)
    return np.asarray(image.resize(size,Image.Resampling.BILINEAR).convert('RGB'),dtype=np.int16)


class IconView:
    def __init__(self,frame):
        self.raw=frame
        self.shape=frame.shape[:2]
        pixels=frame.astype(np.float32)
        self.fft=np.fft.rfft2(pixels,axes=(0,1))
        self.stat=np.zeros((self.shape[0]+1,self.shape[1]+1,4),np.float64)
        self.stat[1:,1:,:3]=pixels
        self.stat[1:,1:,3]=np.square(pixels).sum(2)
        np.cumsum(self.stat,axis=0,out=self.stat)
        np.cumsum(self.stat,axis=1,out=self.stat)
        self.hits={}


class VisualIcon:
    def __init__(self,frame,rect):
        x,y,w,h=rect
        if not (image_ok(frame) and 0<=x<=999 and 0<=y<=999 and 8<=w<=240 and 8<=h<=240):
            raise ValueError('Invalid landmark')
        H,W=self.shape=frame.shape[:2]
        cx,cy=round(x*(W-1)/999),round(y*(H-1)/999)
        rx,ry=max(2,round(w*W/2000)),max(2,round(h*H/2000))
        left,top=max(0,cx-rx),max(0,cy-ry)
        self.dx,self.dy=cx-left,cy-top
        pixels=frame[top:cy+ry+1,left:cx+rx+1].astype(np.float32)
        self.h,self.w=pixels.shape[:2]
        if min(self.w,self.h)<4:
            raise ValueError('Small landmark')
        self.n=self.w*self.h
        self.mean=pixels.mean((0,1))
        center=pixels-self.mean
        self.energy=float(np.square(center).sum())
        if self.energy<3*self.n*11**2:
            raise ValueError('Flat landmark')
        self.pattern=np.fft.rfft2(center,s=self.shape,axes=(0,1)).conj()
        self.alternates=[]
        image=Image.fromarray(pixels.astype(np.uint8))
        for step in ((0,-1,1) if min(self.h,self.w)>=8 else (0,)):
            dw,dh=step*max(1,round(.055*self.w)),step*max(1,round(.055*self.h))
            width,height=self.w+2*dw,self.h+2*dh
            item=np.asarray(image.resize((width,height),Image.Resampling.BILINEAR),np.float32)
            yy,xx=np.mgrid[:height,:width]
            radius=((xx+.5)/width-.5)**2+((yy+.5)/height-.5)**2
            weights=np.exp(-radius/.09).astype(np.float32)
            weights=(weights/weights.sum())[:,:,None]
            mean=(item*weights).sum((0,1))
            signal=item-mean
            power=float((weights*signal**2).sum())
            self.alternates.append((weights,signal*weights,mean,power,dw,dh))

    def refine(self,view,x,y):
        H,W=self.shape
        best=0.
        for weights,signal,mean,power,dx,dy in self.alternates:
            h,w=weights.shape[:2]
            left,top=x-dx,y-dy
            if left<0 or top<0 or left+w>W or top+h>H:
                continue
            block=view.raw[max(0,top-1):top+h+1,max(0,left-1):left+w+1].astype(np.float32)
            patches=np.lib.stride_tricks.sliding_window_view(block,(h,w),axis=(0,1)).transpose(0,1,3,4,2)
            offset=(weights*patches).sum((2,3),keepdims=True)
            part=patches-offset
            corr=(part*signal).sum((2,3,4))
            denom=(weights*part**2).sum((2,3,4))+power
            denom+=.55*np.square(offset-mean).sum((2,3,4))
            best=max(best,float((2*corr/np.maximum(1.,denom)).max()))
            if best>=.84:
                break
        return best

    def locate(self,view):
        if view.shape!=self.shape:
            return []
        H,W=self.shape
        sums=integral_sum(view.stat,self.h,self.w)
        energy=sums[:,:,3]-np.square(sums[:,:,:3]).sum(2)/self.n
        shift=np.square(sums[:,:,:3]/self.n-self.mean).sum(2)*self.n
        mixed=np.sum(view.fft*self.pattern,axis=2)
        corr=np.fft.irfft2(mixed,s=self.shape,axes=(0,1))[:H-self.h+1,:W-self.w+1]
        scores=2*corr/(self.energy+np.maximum(energy,0)+.55*shift)
        found=[]
        for _ in range(6):
            j,i=np.unravel_index(scores.argmax(),scores.shape)
            score=float(scores[j,i])
            if score<.37:
                break
            if score<.97:
                score=self.refine(view,i,j)
            if score>=.8:
                found.append((int(round((i+self.dx)*999/(W-1))),int(round((j+self.dy)*999/(H-1))),
                              round(self.w*1000/W),round(self.h*1000/H),score))
            dx,dy=max(2,self.w*2//3),max(2,self.h*2//3)
            scores[max(0,j-dy):j+dy+1,max(0,i-dx):i+dx+1]=0.
        found.sort(key=lambda hit:-hit[-1])
        return [hit for hit in found if hit[-1]>=found[0][-1]-.10]


class LandmarkBank:
    def __init__(self):
        self.index={}
        self.cache=None

    def update(self,reply,frame,bounds,now):
        line=re.search(r'(?im)^[ \t*]*MARK[ \t*]*:[ \t*]*([^\r\n]*)',reply)
        if not line or not image_ok(frame):
            return 0
        seen=set()
        spec=line.group(1).strip().lower()
        if spec=='clear':
            self.index.clear()
            self.cache=None
            return 0
        for item in spec[:320].split(';')[:3]:
            tokens=re.findall(r'[a-z][a-z0-9_]*|-?\d+',item)
            if len(tokens)!=5 or not re.fullmatch(r'[a-z][a-z0-9_]{0,19}',tokens[0]):
                continue
            label=tokens[0]
            try:
                icon=VisualIcon(frame,tuple(map(int,tokens[1:])))
            except ValueError:
                continue
            self.index.pop(label,None)
            self.index[label]=(icon,bounds,now)
            seen.add(label)
        while len(self.index)>4:
            del self.index[next(iter(self.index))]
        if seen:
            self.cache=None
        return len(seen)

    def find(self,label,frame,bounds,now):
        if not isinstance(label,str) or label.lower() not in self.index or not image_ok(frame):
            return []
        icon,crop,t=self.index[label.lower()]
        if bounds!=crop or now-t>60. or icon.shape!=frame.shape[:2]:
            return []
        if self.cache is None or self.cache.raw is not frame:
            self.cache=IconView(frame)
        if icon not in self.cache.hits:
            self.cache.hits[icon]=icon.locate(self.cache)
        return self.cache.hits[icon]

    def describe(self,frame,bounds,now):
        names=[]
        for name in self.index:
            hits=self.find(name,frame,bounds,now)
            if hits:
                names.append(name+' '+' '.join(f'({x},{y})' for x,y,_,_,_ in hits[:3]))
        if names:
            return 'Possible visual matches NOW (check visually before acting): '+'; '.join(names)


MARK_FORMAT=(
    'MARK: mark up to 3 useful visible objects, controls or targets to find again in other frames. '
    'Use name centerX centerY width height on the 0-999 grid of NOW, separated by semicolons. '
    'Tight boxes around distinctive patterns, size 15-200. Use keep to reuse previous marks. '
    'For example player 514 641 45 50; play 500 700 120 45. '
    'The player gets new matching positions. In CODE s.icons("player") returns matching blobs, best first or [].'
)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.marks=LandmarkBank()
        self.anchor=None
        self.saved_views=deque(maxlen=3)
        self.current_view=None
        self.testing_vision=False

    def _update_crop(self,frame,W,H):
        super()._update_crop(frame,W,H)
        self.current_view=smooth_view(frame,self.fbox)

    def _step(self,obs,tools):
        self.turn_events=[]
        result=super()._step(obs,tools)
        if self.ctl_vnow is not None:
            self.saved_views.append((self.ctl_vnow,self.current_view,self.fbox))
        return result

    def _locations(self,role):
        text=self.marks.describe(self.current_view,self.fbox,self.last_elapsed)
        if text:
            self.turn_events.append(dict(kind='decision',source='marks-'+role))
        return text

    def _plan_request(self,info,el,refused):
        args=super()._plan_request(info,el,refused)
        self.anchor=(el,self.current_view,self.fbox)
        message=self._locations('planner')
        system=args[0].replace('\nCODE: none, keep','\n'+MARK_FORMAT+'\nCODE: none, keep')
        text=args[2]+('\n'+message if message else '')
        self.turn_events.append(dict(kind='mark-request'))
        return (system,args[1],text)+args[3:]

    def _act_prompt(self,info,el,refused,skey):
        text=super()._act_prompt(info,el,refused,skey)
        message=self._locations('actor')
        if message:
            text=text.replace('The screenshot is NOW.',message+'\nThe screenshot is NOW.')
        return text

    def _read_advice(self,out,el,*,allow_actions=True):
        if allow_actions and self.anchor and self.anchor[0]==el:
            _,frame,bounds=self.anchor
            if bounds==self.fbox:
                count=self.marks.update(out,frame,bounds,el)
                if count:
                    self.turn_events.append(dict(kind='mark-learned',count=count))
        self.anchor=None
        return super()._read_advice(out,el,allow_actions=allow_actions)

    def _icons(self,view,label):
        raw=self.current_view if view is self.ctl_vnow else next(
            (img for original,img,bounds in self.saved_views if original is view and bounds==self.fbox),None)
        hits=self.marks.find(label,raw,self.fbox,self.last_elapsed)
        if hits and not self.testing_vision and not any(e.get('source')=='marks-control' for e in self.turn_events):
            self.turn_events.append(dict(kind='decision',source='marks-control'))
        found=[]
        for x,y,w,h,score in hits:
            x0,y0=max(0,x-w//2),max(0,y-h//2)
            found.append(Blob(x,y,w,h,1,x0,y0,min(999,x0+w-1),min(999,y0+h-1)))
        return found

    def _icon_compile(self,source):
        fn,err=ctl_compile(source)
        if fn is None or 'icons' not in source:
            return fn,err
        def run(state):
            view=state._cur
            state.icons=lambda label:self._icons(view,label)
            return fn(state)
        return run,err

    def _ctl_advice(self,out):
        method=QwenAgent._ctl_advice
        local=dict(method.__globals__,ctl_compile=self._icon_compile)
        self.testing_vision=True
        try:
            return FunctionType(method.__code__,local)(self,out)
        finally:
            self.testing_vision=False


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
