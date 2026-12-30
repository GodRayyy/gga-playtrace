import io
import numpy as np
from PIL import Image


def mouse_turn(tool,params):
    if tool in ('click','drag'):
        return params.get('button','left')=='left'
    if tool!='sequence':
        return False
    rows=params.get('steps')
    return bool(isinstance(rows,list) and rows and all(isinstance(s,dict) and not s.get('keys')
                and not s.get('wheel') and s.get('buttons') in ([],['left'])for s in rows)
                and any(s['buttons']for s in rows))


def mouse_receipt(receipt,expected,frame):
    return (type(frame)is int and frame>0 and type(receipt.get('frame'))is int
            and receipt['frame']==frame and receipt.get('tool')==expected and receipt.get('ok') is True
            and not any(receipt.get(k) for k in ('dropped','replaced','notice','error')))


def released(frame,held,left,program):
    if (not isinstance(held,dict) or held.get('buttons')!=[] or held.get('keys')!=[]
            or left!=0 or not isinstance(program,(list,tuple)) or len(program)>1):
        return False
    if not program:
        return True
    state=program[0]
    return (isinstance(state,dict) and state.get('buttons')==[] and state.get('keys')==[]
            and type(state.get('start_frame'))is int and type(state.get('end_frame'))is int
            and 0<=state['start_frame']<=frame<state['end_frame'])


def close_image(a,b):
    if a is None or b is None or a.shape!=b.shape:
        return False
    delta=np.abs(a-b)
    return bool(delta.mean()<.001 and np.count_nonzero(delta>.065)<8)


def stable_release(previous,frame,small,early):
    n=1
    if previous is not None:
        at,picture,count=previous
        if at+4==frame and close_image(picture,small) and close_image(early,small):
            n=count+1
    return frame,small,n


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.released_state=self.expected_tool=self.old_until=self.turn_obs=None
        self.turn_area=None

    def _step(self,obs,tools):
        self.turn_events=[]
        self.turn_obs=obs if self.expected_tool else None
        self.old_until=None
        try:
            result=super()._step(obs,tools)
        finally:
            self.turn_obs=None
            if self.old_until is not None:
                until,now=self.old_until
                if self.turn_until==now:
                    self.turn_until=until
                if self.plan_t==now and self.pending_plan is not None:
                    self.turn_events.append(dict(kind='decision',source='settled-replan',
                                                 lead_ms=round(1000*(until-now)),move=self.turn_moves))
                self.old_until=None
        if self.mode!='turn-wait' or self.pending_plan is not None:
            self.expected_tool=self.released_state=None
        if self.mode=='turn' and mouse_turn(result[0].tool,result[0].params):
            self.expected_tool=result[0].tool
            self.turn_area=self.fbox
        return result

    def _update_crop(self,frame,W,H):
        super()._update_crop(frame,W,H)
        obs=self.turn_obs
        now=self.last_elapsed
        if obs is None:
            return
        f=getattr(obs,'frame',None)
        if (not self.turn_hold or self.turn_ops is not None or self.turn_until is None
                or now>=self.turn_until or self.fbox!=self.turn_area or self.pending_plan is not None
                or self.ctl is not None and self.ctl.on
                or not mouse_receipt(getattr(obs,'last_action',None) or {},self.expected_tool,f)):
            self.expected_tool=self.released_state=None
            return
        self.expected_tool='skip'
        if not released(f,getattr(obs,'held',None),getattr(obs,'program_left_s',None),getattr(obs,'program',None)):
            self.released_state=None
            return
        recent=getattr(obs,'frames',None) or ()
        early=_jpeg_of(recent[0]) if len(recent)>=2 else None
        if not early:
            self.released_state=None
            return
        small=self.prev_small
        before=small
        if self.released_state is not None and early!=obs.image:
            with Image.open(io.BytesIO(early)) as photo:
                before=_small(photo)
        self.released_state=stable_release(self.released_state,f,small,before)
        if self.released_state[2]>=3 and self.turn_still>=3:
            self.old_until=self.turn_until,now
            self.turn_until=now


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
