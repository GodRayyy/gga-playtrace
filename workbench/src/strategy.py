import math
import re
from PIL import Image


def detail_size(native,previous):
    width,height=native
    if min(width,height)<160 or max(width,height)<=max(previous):
        return
    k=min(1.,1600/max(native),math.sqrt(1048576/(width*height)))
    target=int(width*k),int(height*k)
    if min(target)>=160 and min(new/old for new,old in zip(target,previous))>=1.12:
        return target


def detail_controls(controls):
    return bool(re.search(r'\b(?:mouse|pointer|drag(?:ging)?|click(?:s|ing)?|touch|tap|trackpad)\b',
                          str(controls or ''),re.I))


def detail_frame(picture,crop,views,current,paint):
    index=next((i for i,item in enumerate(views) if item is current),None)
    if index is None or picture is None or current is None:
        return
    width,height=picture.size
    x,y,right,bottom=crop or (0,0,width,height)
    if not (0<=x<right<=width and 0<=y<bottom<=height):
        return
    target=detail_size((right-x,bottom-y),current.size)
    if not target:
        return
    change=picture.crop(crop) if crop else picture.copy()
    if change.size!=target:
        change=change.resize(target,Image.Resampling.LANCZOS)
    updated=views.copy()
    updated[index]=paint(change)
    return updated,index,target


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.page=self.present=None

    def _step(self,obs,tools):
        self.turn_events=[]
        try:
            return super()._step(obs,tools)
        finally:
            self.page=self.present=None

    def _update_crop(self,frame,W,H):
        super()._update_crop(frame,W,H)
        self.page=frame

    def _plan_images(self,el):
        snaps=super()._plan_images(el)
        if snaps and snaps[-1][0]==el:
            self.present=snaps[-1][1]
        return snaps

    def _plan_request(self,info,el,refused):
        self.present=None
        args=super()._plan_request(info,el,refused)
        if not detail_controls(info.get('controls')) or self.ctl is not None and self.ctl.on:
            return args
        result=detail_frame(self.page,self.fbox,args[1],self.present,grid_overlay if GRID_OVERLAY else lambda x:x)
        if not result:
            return args
        views,i,shape=result
        self.turn_events.append(dict(kind='decision',source='plan-pixels',image=i,
                                     before=self.present.size,after=shape))
        return (args[0],views,*args[2:])


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
