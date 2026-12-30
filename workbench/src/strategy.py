import io
import numpy as np
from PIL import Image


def first_target(ops):
    for op in ops:
        if op.get('op') in ('wait','move'):
            continue
        if op.get('op') in ('click','clicks','drag','hold'):
            return op.get('xy')
        return


def intent_region(data,box,point):
    with Image.open(io.BytesIO(data)) as src:
        x,y,x1,y1=box or (0,0,*src.size)
        if not (0<=x<x1<=src.width and 0<=y<y1<=src.height):
            return
        w,h=x1-x,y1-y
        r=max(6,round(min(w,h)*.016))
        u=x+round(point[0]*(w-1)/999)
        v=y+round(point[1]*(h-1)/999)
        r=min(r,u-x,x1-1-u,v-y,y1-1-v)
        if r<4:
            return
        bounds=u-r,v-r,u+r+1,v+r+1
        part=src.crop(bounds).convert('RGB').resize((20,20),Image.BILINEAR)
        return np.asarray(part,np.float32)


def intent_changed(prior,current,point):
    if not point or prior[0]==current[0] and prior[1] is current[1]:
        return False
    try:
        old=intent_region(prior[1],prior[0],point)
        new=intent_region(current[1],current[0],point)
    except (OSError,ValueError,TypeError,IndexError):
        return False
    if old is None or new is None:
        return False
    distance=np.abs(old-new).mean(axis=2)
    core=distance[5:15,5:15]
    if (distance>30).mean()<.38 or (core>30).mean()<.48 or core.mean()<40:
        return False
    test=np.lib.stride_tricks.sliding_window_view(new,(10,10,3))[:,:,0]
    err=np.abs(test-old[5:15,5:15]).mean(axis=(2,3,4))
    return bool(err.min()>=max(18.,.45*core.mean()))


def can_check_turn(issued,now,moves,already_playing):
    return not already_playing and moves>=2 and 1.<=now-issued<=75.


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.advice_view=None
        self.intervening=0

    def _step(self,obs,tools):
        self.turn_events=[]
        return super()._step(obs,tools)

    def _plan_request(self,info,el,refused):
        args=super()._plan_request(info,el,refused)
        self.advice_view=None if self.turn_hold else (self.fbox,self.frames[-1][1])
        self.intervening=0
        return args

    def _send(self,ops,W,H,el,skey):
        action=super()._send(ops,W,H,el,skey)
        if self.advice_view is not None and self.pending_plan is not None and action.tool!='skip':
            self.intervening+=1
        return action

    def _turn_advice(self,fields):
        active=self.turn_hold
        super()._turn_advice(fields)
        view,self.advice_view=self.advice_view,None
        if (view is None or not self.turn_hold or not self.turn_ops or self.plan_t is None
                or not can_check_turn(self.plan_t,self.last_elapsed,self.intervening,active)):
            return
        point=first_target(self.turn_ops)
        if point and intent_changed(view,(self.fbox,self.frames[-1][1]),point):
            self.turn_hold=False
            self.turn_ops=None
            self.turn_events.append(dict(kind='decision',source='changed-target',
                                         lag=round(self.last_elapsed-self.plan_t,2),actions=self.intervening))


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
