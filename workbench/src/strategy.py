import re


TURN_SYSTEM = (
    "Take one precise move in a turn-based visual game. The screenshot is current. "
    "A slower planner has already thought through the strategy. Continue it only if the next move is clear and legal. "
    "Use the magenta 0-999 grid, x from left, y from top. Check the current position of the target. "
    "Reply on a single line with click X Y or drag X1 Y1 X2 Y2. "
    "If uncertain, the plan no longer fits, or a new strategy is needed, reply THINK."
)


def one_gesture(text):
    if not isinstance(text, str) or len(text)>60:
        return
    text=text.strip().lower()
    if not re.fullmatch(r'(?:click(?: +[0-9]{1,3}){2}|drag(?: +[0-9]{1,3}){4})',text):
        return
    parts=text.split()
    points=tuple(map(int,parts[1:]))
    if len(points)==4 and sum(abs(a-b) for a,b in zip(points[:2],points[2:]))<12:
        return
    return ' '.join((parts[0],*map(str,points)))


def routine_turn(still,quiet,remaining,age,recent,refused):
    return bool(still>=3 and quiet and remaining<=.001 and .6<=age<=8 and recent<2 and not refused)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.quick=None
        self.tactics=[]
        self.occupied=True
        self.rest=0.
        self.force_review=False
        self.turn_box=None

    def _step(self,obs,tools):
        self.turn_events=[]
        held=getattr(obs,'held',None) or {}
        self.occupied=bool(held.get('buttons') or held.get('keys'))
        self.rest=getattr(obs,'program_left_s',0.) or 0.
        if _refusal(getattr(obs,'last_action',None)) or (getattr(obs,'last_action',None) or {}).get('dropped'):
            self.force_review=True
        result=super()._step(obs,tools)
        if self.mode=='turn':
            self.turn_box=self.fbox
        return result

    def _can_continue(self,el,refused):
        if not self.turn_hold or self.turn_ops is not None or not self.turn_moves or self.quick is not None:
            return False
        if self.ctl is not None and self.ctl.on or self.turn_box!=self.fbox or not self.notes:
            return False
        if not self.run_entry or self.run_entry['active']>=BIG_CHANGE or self.run_entry['change'] is None:
            return False
        if self.tactics and self.run_entry['active']<FROZEN_EPS:
            return False
        return routine_turn(self.turn_still,not self.occupied,self.rest,el-self.turn_t,len(self.tactics),refused or self.force_review)

    def _plan_request(self,info,el,refused):
        if self._can_continue(el,refused):
            frame=Image.open(io.BytesIO(self.frames[-1][1])).convert('RGB')
            shot=self._view(frame)
            text=[self._brief(info),self._time(info,el),'Plan from the last review',self.notes,
                  'Most recent inputs',self._log_text(4)]
            warning=self._warnings(refused,_screen_key(self.prev_small))
            if warning:
                text.append(warning)
            text.append('Make one move or request a review.')
            self.quick=el,self.fbox
            self.turn_events.append(dict(kind='decision',source='quick-request',index=len(self.tactics)+1))
            return TURN_SYSTEM,[shot],'\n'.join(text),'',32,'line',None,None
        args=super()._plan_request(info,el,refused)
        if self.tactics:
            report='Between reviews the player continued with '+', then '.join(self.tactics)+'. Check the new position.'
            prompt=re.sub(r'MODE turns: only your ACT lines play [^\n]*',report,args[2])
            if report not in prompt:
                prompt+='\n'+report
            args=(*args[:2],prompt,*args[3:])
        self.quick=None
        self.tactics=[]
        self.force_review=False
        return args

    def _read_advice(self,out,el,*,allow_actions=True):
        if self.quick is None:
            return super()._read_advice(out,el,allow_actions=allow_actions)
        at,box=self.quick
        self.quick=None
        command=one_gesture(out)
        accept=(command and allow_actions and at==el and 0<=self.last_elapsed-el<=2.0 and box==self.fbox
                and self.turn_hold and self.turn_ops is None and not self.occupied and self.rest<=.001
                and not self.force_review and self.turn_still>=2 and not (self.ctl and self.ctl.on)
                and self.run_entry and command!=self.run_entry['cmd']
                and command not in self.noop.get(_screen_key(self.prev_small),()))
        if accept:
            self._turn_advice({'MODE':'turns','ACT':command})
            if self.turn_ops:
                self.tactics.append(command)
                self.turn_events.append(dict(kind='quick-played',gesture=command.split()[0]))
                return
        self.force_review=True
        self.turn_events.append(dict(kind='quick-review'))


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
