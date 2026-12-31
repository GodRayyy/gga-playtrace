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


def tap_program(ops):
    return bool(ops) and all(o.get('op') in ('click','clicks') and o.get('b','left')=='left' for o in ops)


def ready_to_play(now,until,held,remaining):
    return bool(until is not None and 0<=until<=now<30. and now-until<=2.
                and not held.get('keys') and not held.get('buttons') and remaining<=.001)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.early_tap=False

    def _send(self,ops,W,H,el,skey):
        result=super()._send(ops,W,H,el,skey)
        self.early_tap=(self.mode=='turn' and el<30. and tap_program(ops)
                        and result.tool in ('click','sequence'))
        return result

    def _step(self,obs,tools):
        self.turn_events=[]
        if self.early_tap:
            info=getattr(obs,'info',None) or {}
            status=getattr(obs,'last_action',None) or {}
            now=float(getattr(obs,'elapsed_s',0.) or 0.)
            if (not self.turn_hold or self.turn_ops is not None or self.pending_plan is not None
                    or (self.ctl and self.ctl.on) or str(info.get('description',''))!=self.desc
                    or now<self.last_elapsed or now>=30. or status.get('ok') is False
                    or any(status.get(k) for k in ('dropped','notice','error','reason'))
                    or not repeatable_clicks(info)):
                self.early_tap=False
            elif ready_to_play(now,self.turn_until,getattr(obs,'held',None) or {},
                               getattr(obs,'program_left_s',0.) or 0.):
                self.early_tap=False
                self.turn_hold=False
                self.turn_until=None
                self.turn_events.append(dict(kind='decision',source='opening-tempo',turn=self.turn_moves))
        return super()._step(obs,tools)


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
