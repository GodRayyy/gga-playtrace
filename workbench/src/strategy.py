from types import FunctionType
import numpy as np


def applied_click(receipt,frame):
    return bool(receipt and frame is not None and receipt.get('ok') is True
                and receipt.get('tool')=='click' and receipt.get('frame')==frame
                and not any(receipt.get(k) for k in ('dropped','error','replaced')))


def focused_delta(earlier,before,current,x,y):
    if earlier.shape!=before.shape or before.shape!=current.shape or not (0<=x<1 and 0<=y<1):
        return False
    d=np.abs(before-current)
    h,w=d.shape
    ix,iy=int(x*w),int(y*h)
    region=d[max(0,iy-4):iy+5,max(0,ix-6):ix+7]
    center=d[max(0,iy-1):iy+2,max(0,ix-1):ix+2]
    if (center>.055).sum()<2:
        return False
    prior=np.abs(earlier-before)
    previous=prior[max(0,iy-4):iy+5,max(0,ix-6):ix+7]
    middle=prior[max(0,iy-1):iy+2,max(0,ix-1):ix+2]
    change=d>.055
    count=int(change.sum())
    near=int((region>.055).sum())
    return bool(1<=count<=.06*d.size and near>=3 and near/region.size>=2.5*count/d.size
                and (previous>.055).sum()*4<=near and (middle>.055).sum()<2)


class FeedbackActor:
    def __init__(self,manager,agent):
        self.manager=manager
        self.agent=agent

    def ready(self):
        return self.manager.ready()

    def generate(self,system,images,text,prefill,max_new,mode,*args,**kwargs):
        player=self.agent
        prior=player.outcome() if mode=='line' and len(images)==1 else None
        if prior is not None:
            image,age,command,pending=prior
            text=(f'Image 1 is when {command} was applied {age:.1f}s ago. Image 2 is NOW. '
                  f'Check what changed near that click. The newer {pending} just arrived and its '
                  'effect may still be invisible. Use Image 2 for coordinates.\n'+text)
            images=[image,images[0]]
            player.turn_events.append(dict(kind='decision',source='click-outcome',age_ms=round(age*1000)))
        return self.manager.generate(system,images,text,prefill,max_new,mode,*args,**kwargs)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.sent_click=None
        self.previous_click=None
        self.effect=None

    def _step(self,obs,tools):
        self.turn_events=[]
        ack=getattr(obs,'last_action',None)
        click=self.sent_click if applied_click(ack,getattr(obs,'frame',None)) else None
        self.sent_click=None
        self.effect=(self.previous_click,click) if self.previous_click and click else None
        self.previous_click=None
        epoch=self.game_epoch
        if not hasattr(self,'feedback_step'):
            method=QwenAgent._step
            env=dict(method.__globals__,MANAGER=FeedbackActor(MANAGER,self))
            self.feedback_step=FunctionType(method.__code__,env,method.__name__,method.__defaults__,method.__closure__)
        result=self.feedback_step(self,obs,tools)
        if click and epoch==self.game_epoch and click[1]==self.fbox:
            self.previous_click=(self.last_elapsed,obs.image,self.prev_small,click)
        action=result[0]
        if action.tool=='click' and self.mode=='act' and self.next_entry is not None:
            cmd=self.next_entry['cmd']
            if re.fullmatch(r'r?click \d+ \d+',cmd):
                w,h=obs.info.get('width'),obs.info.get('height')
                if w and h:
                    x,y=action.params['x'],action.params['y']
                    self.sent_click=(cmd,self.fbox,(x+.5)/w,(y+.5)/h,self.prev_small,self.last_elapsed)
        return result

    def outcome(self):
        if self.effect is None:
            return
        (t,jpeg,small,(command,box,x,y,earlier,sent)),(pending,other,*_)=self.effect
        age=self.last_elapsed-t
        if not .19<=age<=1.21 or box!=other or other!=self.fbox:
            return
        if not .19<=t-sent<=1.21 or not focused_delta(earlier,small,self.prev_small,x,y):
            return
        with Image.open(io.BytesIO(jpeg)) as original:
            prior=original.crop(box) if box else original.copy()
        prior.thumbnail((448,448),Image.Resampling.BILINEAR)
        return prior.convert('RGB'),age,command,pending


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
