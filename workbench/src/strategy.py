import numpy as np
from PIL import Image


def fast_receipt(last,result,frame,step):
    if not last or type(frame) is not int or type(step) is not int or step<1:
        return
    if (result.get('tool')!=last['tool'] or result.get('ok') is not True or result.get('frame')!=frame
            or any(result.get(k) for k in ('error','notice','dropped','replaced'))):
        return
    elapsed=frame-last['frame']
    if elapsed%step==0 and 0<elapsed<=8*step:
        return elapsed//step


def compact_view(size,old,now,gap,streak):
    if gap is None or not 0<=streak<3 or (not streak and gap<3):
        return False
    w,h=size
    if max(w,h)<880 or min(w,h)*736<336*max(w,h):
        return False
    if old is None or now is None or old.shape!=now.shape:
        return False
    change=np.abs(old-now)
    return bool(.003<float(change.mean())<.16 and .007<float((change>.04).mean())<.56)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.prev_call=self.actor_call=self.gap=None
        self.drawing_plan=False

    def _step(self,obs,tools):
        self.turn_events=[]
        self.actor_call=None
        frame=getattr(obs,'frame',None)
        self.gap=fast_receipt(self.prev_call,getattr(obs,'last_action',None) or {},frame,
                              obs.info.get('grid_frames',4))
        result=super()._step(obs,tools)
        self.prev_call=None
        if self.actor_call is not None and type(frame) is int and result[0].tool!='skip':
            self.prev_call=dict(self.actor_call,frame=frame,tool=result[0].tool)
        return result

    def _plan_request(self,info,el,refused):
        self.drawing_plan=True
        try:
            return super()._plan_request(info,el,refused)
        finally:
            self.drawing_plan=False

    def _view(self,frame):
        if self.drawing_plan or self.mode!='act':
            return super()._view(frame)
        old=self.prev_call
        w,h=frame.size
        x0,y0,x1,y1=self.fbox or (0,0,w,h)
        size=x1-x0,y1-y0
        self.actor_call=dict(scene=self.prev_small,crop=self.fbox,size=frame.size,streak=0)
        if (not old or old['crop']!=self.fbox or old['size']!=frame.size or self.frozen>=2
                or not compact_view(size,old['scene'],self.prev_small,self.gap,old['streak'])):
            return super()._view(frame)
        shot=frame.crop(self.fbox) if self.fbox else frame.copy()
        shot.thumbnail((736,736),Image.Resampling.BILINEAR)
        self.view_box=self.box
        self.actor_call['streak']=old['streak']+1
        self.turn_events.append(dict(kind='decision',source='compact-actor',intervals=self.gap,
                                     streak=self.actor_call['streak'],width=shot.width,height=shot.height))
        return grid_overlay(shot) if GRID_OVERLAY else shot


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
