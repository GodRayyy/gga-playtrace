import re
from types import FunctionType


def discrete_pointer(controls):
    text=str(controls or '').lower()
    return bool(re.search(r'\b(?:click(?:s|ing)?|taps?|tapping)\b',text)
                and not re.search(r'\b(?:hold(?:s|ing)?|held|releas(?:e[sd]?|ing)|steer(?:s|ing)?|aim(?:s|ing)?)\b',text))


def landing_press(frame,held,remaining,program):
    if (held.get('keys') or held.get('buttons')!=['left']
            or not isinstance(remaining,(int,float)) or not .095<=remaining<=.105
            or not isinstance(program,(list,tuple)) or len(program)!=2):
        return False
    down,up=program
    if not isinstance(down,dict) or not isinstance(up,dict):
        return False
    x,y=down.get('x'),down.get('y')
    return (type(x) is int and type(y) is int and min(x,y)>=0 and held.get('pointer')==[x,y]
            and down.get('buttons')==['left'] and down.get('keys')==[]
            and down.get('start_frame')==frame and down.get('end_frame')==frame+2
            and up.get('start_frame')==frame+2 and up.get('buttons')==[] and up.get('keys')==[]
            and up.get('x') is None and up.get('y') is None)


def read_click(receipt,frame,held,remaining=0.,program=()):
    if (type(frame) is not int or frame<=0 or type(receipt.get('frame')) is not int
            or receipt.get('frame')!=frame or receipt.get('ok') is not True or receipt.get('tool')!='click'
            or any(receipt.get(k) for k in ('dropped','replaced','error','notice'))):
        return False
    return ((remaining==0 and not held.get('keys') and not held.get('buttons') and not program)
            or landing_press(frame,held,remaining,program))


def feedback_window(prior,latest,now,scope,jpeg):
    if not prior or not latest:
        return
    then,old,view,first=prior
    at,_,other,second=latest
    age=now-then
    if (view==other==scope and at==now and old!=jpeg and .19<=age<=1.21
            and first.startswith('click ') and second.startswith('click ')):
        return age,old,first,second


class ClickPairActor:
    def __init__(self,manager,player):
        self.manager=manager
        self.player=player

    def ready(self):
        return self.manager.ready()

    def generate(self,system,images,text,prefill,max_new,mode,*args,**kwargs):
        player=self.player
        if mode=='line' and len(images)==1 and player.pair:
            t,jpeg=player.frames[-1]
            pair=feedback_window(*player.pair,t,player.fbox,jpeg)
            if pair:
                age,old,first,second=pair
                with Image.open(io.BytesIO(old)) as source:
                    prior=source.crop(player.fbox) if player.fbox else source.copy()
                prior.thumbnail((448,448),Image.Resampling.BILINEAR)
                images=[prior.convert('RGB'),images[0]]
                text=(f'Image 1 is from the frame where {first} took effect {age:.1f}s ago. '
                      f'Image 2 is NOW. Check what changed. The later {second} just took effect and '
                      'may not be visible yet. Use image 2 for coordinates.\n'+text)
                player.turn_events.append(dict(kind='decision',source='click-pair',
                                               age_ms=round(age*1000),repeat=first==second))
        return self.manager.generate(system,images,text,prefill,max_new,mode,*args,**kwargs)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.pending_click=self.first_click=self.pair=None

    def _step(self,obs,tools):
        self.turn_events=[]
        self.pair=None
        pending,self.pending_click=self.pending_click,None
        prior,self.first_click=self.first_click,None
        if (pending and discrete_pointer(obs.info.get('controls'))
                and read_click(getattr(obs,'last_action',None) or {},getattr(obs,'frame',None),
                                    getattr(obs,'held',None) or {},getattr(obs,'program_left_s',0.) or 0.,
                                    getattr(obs,'program',None) or ())):
            at=float(obs.elapsed_s)
            sent,view,cmd=pending
            if .19<=at-sent<=1.21:
                self.first_click=(at,obs.image,view,cmd)
                if prior:
                    self.pair=prior,self.first_click
        if not hasattr(self,'click_step'):
            step=QwenAgent._step
            env=dict(step.__globals__,MANAGER=ClickPairActor(MANAGER,self))
            self.click_step=FunctionType(step.__code__,env,step.__name__,step.__defaults__,step.__closure__)
        result=self.click_step(self,obs,tools)
        action=result[0]
        if self.first_click and self.first_click[2]!=self.fbox:
            self.first_click=None
        if (self.mode=='act' and action.tool=='click' and self.next_entry is not None
                and action.params.get('button','left')=='left'):
            cmd=self.next_entry['cmd']
            if re.fullmatch(r'click \d+ \d+',cmd):
                self.pending_click=self.last_elapsed,self.fbox,cmd
        return result


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
