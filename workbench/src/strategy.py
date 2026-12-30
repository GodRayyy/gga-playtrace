from collections import deque
import io
import re

import numpy as np
from PIL import Image


def cue_picture(jpeg):
    im=Image.open(io.BytesIO(jpeg))
    im.draft('RGB',(112,70))
    return np.asarray(im.convert('RGB').resize((128,80),Image.Resampling.BILINEAR),dtype=np.int16)


def lit_patch(old,cur):
    gain=(cur-old).sum(axis=2)
    y,x=np.nonzero(gain>156)
    if not 14<=len(x)<=gain.size*.14:
        return
    if np.count_nonzero(gain< -156)>.48*len(x):
        return
    x0,x1=np.quantile(x,(.02,.98),method='nearest')
    y0,y1=np.quantile(y,(.02,.98),method='nearest')
    w,h=x1-x0+1,y1-y0+1
    if min(w,h)<3 or max(w,h)>4*min(w,h) or len(x)<.44*w*h:
        return
    if np.count_nonzero(gain[y0:y1+1,x0:x1+1]>156)<len(x)*.78:
        return
    return tuple(int(i) for i in (x0,y0,x1+1,y1+1))


def cue_samples(obs):
    now=float(obs.elapsed_s)
    samples=[]
    for packet in ('history','frames'):
        for item in getattr(obs,packet,None) or ():
            if isinstance(item,(tuple,list)) and len(item)==2 and isinstance(item[1],bytes) and item[1]:
                t=float(item[0])
                if now-1.65<=t<now-.01:
                    samples.append((t,item[1]))
    samples.sort(key=lambda x:x[0])
    return samples+[(now,obs.image)]


class CueTape:
    def __init__(self):
        self.last=None
        self.time=-1.
        self.live=[]
        self.events=deque(maxlen=24)

    def add(self,t,cur):
        if t<=self.time:
            return
        old,gap=self.last,t-self.time
        self.last,self.time=cur,t
        if old is None or gap>.75 or old.shape!=cur.shape:
            self.live=[]
            self.events.clear()
            return
        if np.abs(cur-old).mean()>48:
            self.live=[]
            self.events.clear()
            return
        kept=[]
        for start,box,origin,color in self.live:
            x,y,u,v=box
            region=cur[y:v,x:u]
            if t-start>1.8:
                continue
            if np.abs(region-origin).mean()<20:
                if t-start>=.085:
                    self.events.append((start,t,(x+u)/(2*cur.shape[1]),(y+v)/(2*cur.shape[0]),color))
            else:
                kept.append((start,box,origin,color))
        self.live=kept[-5:]
        box=lit_patch(old,cur)
        if box is None:
            return
        x,y,u,v=box
        if any(a<=(x+u)*.5<b and c<=(y+v)*.5<d for _,(a,c,b,d),_,_ in self.live):
            return
        color=tuple(int(k) for k in cur[y:v,x:u].mean(axis=(0,1)))
        self.live.append((t,box,old[y:v,x:u].copy(),color))

    def observe(self,obs):
        for t,jpeg in cue_samples(obs):
            if t-self.time>=.085 or (t==obs.elapsed_s and t>self.time):
                self.add(t,cue_picture(jpeg))

    def recent(self,now,seconds=10):
        return sorted(v for v in self.events if 0<=now-v[0]<=seconds and v[1]<=now)

    def describe(self,now,size,crop,explicit):
        w,h=size
        left,top,right,bottom=crop or (0,0,w,h)
        recent=self.recent(now,16 if explicit else 5)
        entries=[]
        for start,stop,fx,fy,rgb in recent:
            x,y=fx*w,fy*h
            if left<=x<right and top<=y<bottom:
                u=round(999*(x-left)/(right-left))
                v=round(999*(y-top)/(bottom-top))
                entries.append((start,u,v))
        if not entries or not explicit and len({(x//40,y//40) for _,x,y in entries})<2:
            return ''
        selected=entries[-16:] if explicit else entries[-6:]
        points=' '.join(f'{t:.2f}s=({x},{y})' for t,x,y in selected)
        return ('Brief local flashes detected, then returned to their earlier appearance. '
                'In time order on the current grid: '+points+'. Check which are relevant to the game.')


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.tape=CueTape()
        self.cue_line=''

    def _step(self,obs,tools):
        self.turn_events=[]
        self.packet=obs
        try:
            return super()._step(obs,tools)
        finally:
            self.packet=None

    def _update_crop(self,frame,W,H):
        super()._update_crop(frame,W,H)
        info=self.packet.info
        self.cue_line=''
        explicit=re.search(r'\b(?:lights? up|flash\w*|sequence|memor\w*|repeat\w*|backwards|rhythm)\b',
                           str(info.get('description','')),re.I)
        if not explicit and (self.ctl is not None and self.ctl.on):
            self.tape=CueTape()
            return
        receipt=self.packet.last_action or {}
        if receipt.get('dropped') or receipt.get('notice'):
            self.tape=CueTape()
            return
        self.tape.observe(self.packet)
        self.cue_line=self.tape.describe(self.last_elapsed,frame.size,self.fbox,bool(explicit))

    def _act_prompt(self,info,el,refused,skey):
        text=super()._act_prompt(info,el,refused,skey)
        if self.cue_line:
            self.turn_events.append(dict(kind='decision',source='flashes',role='actor'))
            text=text.replace('The screenshot is NOW.',self.cue_line+'\nThe screenshot is NOW.')
        return text

    def _plan_request(self,info,el,refused):
        args=super()._plan_request(info,el,refused)
        if self.cue_line:
            self.turn_events.append(dict(kind='decision',source='flashes',role='coach'))
            return (*args[:2],args[2]+'\n'+self.cue_line,*args[3:])
        return args


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
