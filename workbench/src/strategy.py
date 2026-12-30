import re
from types import FunctionType


def click_input(info):
    controls=str((info or {}).get('controls') or '')
    return bool(re.search(r'\b(?:click(?:s|ing)?|taps?|tapping)\b',controls,re.I)
                and not re.search(r'\b(?:hold(?:s|ing)?|held|releas(?:e[sd]?|ing)|steer(?:s|ing)?|aim(?:s|ing)?)\b',controls,re.I))


def click_window(text,limit):
    if not isinstance(text,str):
        return
    parts=text.split(';')
    if len(parts)<6:
        return
    total=-1
    for i,part in enumerate(parts):
        match=re.fullmatch(r'click ([0-9]{1,3}) ([0-9]{1,3})',part.strip())
        if not match:
            return
        x,y=match.groups()
        total+=4+len(x)+len(y)
        if total>limit:
            return ';'.join(parts[:max(6,i)]).strip(),total


class ClickBudget:
    def __init__(self,manager,player):
        self.manager=manager
        self.player=player

    def ready(self):
        return self.manager.ready()

    def generate(self,system,images,text,prefill,max_new,mode,*args,**kwargs):
        if mode!='line' or max_new!=56 or prefill:
            return self.manager.generate(system,images,text,prefill,max_new,mode,*args,**kwargs)
        answer=self.manager.generate(system,images,text,prefill,60,mode,*args,**kwargs)
        seq=click_window(answer,max_new)
        if seq:
            self.player.turn_events.append(dict(kind='decision',source='click-budget',length=seq[1]))
            return seq[0]
        return answer


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]

    def _step(self,obs,tools):
        self.turn_events=[]
        if not click_input(getattr(obs,'info',None)):
            return super()._step(obs,tools)
        if not hasattr(self,'budget_step'):
            method=QwenAgent._step
            env=dict(method.__globals__,MANAGER=ClickBudget(MANAGER,self))
            self.budget_step=FunctionType(method.__code__,env,method.__name__,method.__defaults__,method.__closure__)
        return self.budget_step(self,obs,tools)


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
