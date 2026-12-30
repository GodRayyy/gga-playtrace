import math
import re
from functools import lru_cache
from PIL import Image


def discrete_pointer(controls):
    text=str(controls or '').lower()
    return bool(re.search(r'\b(?:click(?:s|ing)?|taps?|tapping)\b',text)
                and not re.search(r'\b(?:hold(?:s|ing)?|held|releas(?:e[sd]?|ing)|steer(?:s|ing)?|aim(?:s|ing)?)\b',text))


@lru_cache(maxsize=128)
def area_size(w,h,side=1024):
    if min(w,h)<160 or max(w,h)<448 or side!=1024:
        return
    scale=min(1.25,1600/max(w,h),math.sqrt(864*1024/(w*h)))
    ref=min(1,side/max(w,h))
    if max(w,h)<=side and (w%32==0 or h%32==0):
        return
    minimum=1.125 if max(w,h)<=side else 1.05*ref
    if scale<minimum:
        return
    cols,rows=round(w*scale/32),round(h*scale/32)
    options=[]
    for i in range(max(5,cols-3),min(50,cols+1)+1):
        for j in range(max(5,rows-3),min(50,rows+1)+1):
            x,y=32*i/w,32*j/h
            if i*j>864 or not minimum<=min(x,y)<=max(x,y)<=1.25:
                continue
            drift=max(x,y)/min(x,y)-1
            if drift<=.018:
                cost=abs(x/scale-1)+abs(y/scale-1)+2*drift
                options.append((cost,(32*i,32*j)))
    if options:
        return min(options)[1]


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]

    def _step(self,obs,tools):
        self.turn_events=[]
        self.area_active=discrete_pointer((getattr(obs,'info',None) or {}).get('controls'))
        self.area_plan=False
        try:
            return super()._step(obs,tools)
        finally:
            self.area_active=False

    def _plan_request(self,info,el,refused):
        self.area_plan=True
        try:
            return super()._plan_request(info,el,refused)
        finally:
            self.area_plan=False

    def _view(self,frame):
        if not getattr(self,'area_active',False) or self.area_plan:
            return super()._view(frame)
        a,b,c,d=self.fbox or (0,0,*frame.size)
        target=area_size(c-a,d-b,IMG_SIDE)
        if target is None:
            return super()._view(frame)
        frame=frame.crop(self.fbox) if self.fbox else frame.copy()
        if frame.size!=target:
            frame=frame.resize(target,Image.Resampling.LANCZOS)
        self.view_box=self.box
        picture=grid_overlay(frame) if GRID_OVERLAY else frame
        self.turn_events.append(dict(kind='decision',source='area-act',width=target[0],height=target[1]))
        return picture


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
