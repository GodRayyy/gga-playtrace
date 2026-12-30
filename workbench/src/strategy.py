import re
from types import FunctionType


def discrete_pointer(controls):
    text=str(controls or '').lower()
    return bool(re.search(r'\b(?:click(?:s|ing)?|taps?|tapping)\b',text)
                and not re.search(r'\b(?:hold(?:s|ing)?|held|releas(?:e[sd]?|ing)|steer(?:s|ing)?|aim(?:s|ing)?)\b',text))


def past_frame(frames):
    if len(frames)<2:
        return
    now,current=frames[-1]
    choices=[]
    for t,image in reversed(frames):
        age=now-t
        if age>1.21:
            break
        if age>=.19 and image!=current:
            choices.append((abs(age-.6),age,image))
    if choices:
        _,age,jpeg=min(choices,key=lambda c:c[0])
        return age,jpeg


class TemporalActor:
    def __init__(self,manager,player):
        self.manager=manager
        self.player=player

    def ready(self):
        return self.manager.ready()

    def generate(self,system,images,text,prefill,max_new,mode,*args,**kwargs):
        player=self.player
        past=past_frame(player.frames) if mode=='line' and len(images)==1 else None
        if past:
            age,jpeg=past
            with Image.open(io.BytesIO(jpeg)) as prev:
                prior=prev.crop(player.fbox) if player.fbox else prev.copy()
            prior.thumbnail((448,448),Image.Resampling.BILINEAR)
            images=[prior.convert('RGB'),images[0]]
            text=(f'The first image is {age:.1f}s earlier. The second is NOW. Compare them to infer motion '
                  'and input effects. Use only the second image for coordinates.\n'+text)
            player.turn_events.append(dict(kind='decision',source='temporal',age_ms=round(1000*age)))
        return self.manager.generate(system,images,text,prefill,max_new,mode,*args,**kwargs)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]

    def _step(self,obs,tools):
        self.turn_events=[]
        if not discrete_pointer((getattr(obs,'info',None) or {}).get('controls')):
            return super()._step(obs,tools)
        if not hasattr(self,'temporal_step'):
            method=QwenAgent._step
            env=dict(method.__globals__,MANAGER=TemporalActor(MANAGER,self))
            self.temporal_step=FunctionType(method.__code__,env,method.__name__,method.__defaults__,method.__closure__)
        return self.temporal_step(self,obs,tools)


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
