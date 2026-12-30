import re


def repeatable_clicks(info):
    controls=str(info.get('controls') or '').lower()
    task=str(info.get('description') or '').lower()
    if not re.search(r'\b(?:click|tap)\b',controls):
        return False
    if re.search(r'\b(?:drag\w*|swipe\w*|press\w*|hold\w*|release\w*|scroll\w*|wheel|'
                 r'keyboard|keys?|arrows?|space(?:bar)?|enter|wasd|shift|ctrl|esc|escape|'
                 r'cursor|hover|aim|type in|right[ -]?click|double[ -]?click)\b',controls):
        return False
    if re.search(r'\b(?:turns?|turn[ -]?based|board|chess|cards?|limited|moves?|'
                 r'at most|only once|penalt\w*|penal\w*|mistakes?|wrong|lose points?|'
                 r'costs? (?:you )?(?:a life|time|points?)|undo|irreversible|one shot)\b',task+' '+controls):
        return False
    cues=re.findall(r'\b(?:click|tap|touch|mouse only|only the mouse|mouse or touch)\b',controls)
    return len(cues)>=2


def ready_for_actor(now,until,held,remaining,blocked):
    return bool(until is not None and until<=now<=until+3 and not blocked
                and not held.get('keys') and not held.get('buttons') and remaining<=.001)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.exclusive=0

    def _step(self,obs,tools):
        self.turn_events=[]
        info=getattr(obs,'info',None) or {}
        status=getattr(obs,'last_action',None) or {}
        if status.get('ok') is False or any(status.get(k) for k in ('dropped','notice','error','reason')):
            self.exclusive=0
        now=float(getattr(obs,'elapsed_s',0.) or 0.)
        if (self.exclusive>=2 and self.turn_hold and self.turn_ops is None
                and str(info.get('description',''))==self.desc and now>=self.last_elapsed
                and ready_for_actor(now,self.turn_until,getattr(obs,'held',None) or {},
                                    getattr(obs,'program_left_s',0.) or 0.,
                                    self.pending_plan is not None or (self.ctl and self.ctl.on))):
            self.turn_hold=False
            self.turn_until=None
            self.exclusive=0
            self.turn_events.append(dict(kind='decision',source='resume-clicks',turn=self.turn_moves))
        result=super()._step(obs,tools)
        if self.mode=='turn':
            self.exclusive=self.exclusive+1 if result[0].tool!='skip' and repeatable_clicks(info) else 0
        elif self.mode!='turn-wait':
            self.exclusive=0
        return result


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
