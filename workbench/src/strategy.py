import re


TURN_SYSTEM = (
    "You are playing one turn. Use the current screenshot to select the best legal scoring move. "
    "Check which items can be acted on now. Locate the intended target before giving coordinates. "
    "Use the magenta 0-999 grid, x from left, y from top. Reply with two short lines.\n"
    "TARGET: name the visible object and its destination if needed\n"
    "ACT: click X Y or drag X1 Y1 X2 Y2\n"
    "Use ACT: REVIEW only if there is no legal mouse move or the previous strategy must change."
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


def selected_action(text):
    if not isinstance(text,str) or len(text)>512:
        return None,'format'
    value=text.strip()
    lines=[x.strip() for x in value.splitlines() if x.strip()]
    if len(lines)==2 and re.fullmatch(r'(?i)TARGET[ \t]*:[ \t]*\S.{0,239}',lines[0]):
        lines=lines[1:]
        if not re.match(r'(?i)ACT[ \t]*:',lines[0]):
            return None,'format'
    if len(lines)!=1:
        return None,'format'
    value=re.sub(r'(?i)^ACT[ \t]*:[ \t]*','',lines[0])
    if value.upper() in ('REVIEW','THINK'):
        return None,'requested'
    gesture=one_gesture(value)
    return (gesture,'valid') if gesture else (None,'format')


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
        if self.quick is not None and self.pending_plan is None:
            self.turn_events.append(dict(kind='quick-review',cause='no-reply'))
            self.force_review=True
        if self._can_continue(el,refused):
            frame=Image.open(io.BytesIO(self.frames[-1][1])).convert('RGB')
            shot=self._view(frame)
            text=[self._brief(info),self._time(info,el),'Plan from the last review',self.notes,
                  'Most recent inputs',self._log_text(4)]
            warning=self._warnings(refused,_screen_key(self.prev_small))
            if warning:
                text.append(warning)
            text.append('Locate the target in the current image and play one move.')
            self.quick=el,self.fbox
            self.turn_events.append(dict(kind='decision',source='quick-request',index=len(self.tactics)+1))
            return TURN_SYSTEM,[shot],'\n'.join(text),'',96,'direct',None,None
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
        command,cause=selected_action(out)
        if not command:
            self.force_review=True
            self.turn_events.append(dict(kind='quick-review',cause=cause))
            return
        if not allow_actions or at!=el or box!=self.fbox:
            cause='scene'
        elif not 0<=self.last_elapsed-el<=2.0:
            cause='late'
        elif not self.turn_hold or self.turn_ops is not None or self.occupied or self.rest>.001:
            cause='busy'
        elif self.force_review or self.turn_still<2 or (self.ctl and self.ctl.on):
            cause='unstable'
        elif not self.run_entry or command==self.run_entry['cmd']:
            cause='repeat'
        elif command in self.noop.get(_screen_key(self.prev_small),()):
            cause='no-effect'
        else:
            self._turn_advice({'MODE':'turns','ACT':command})
            if self.turn_ops:
                self.tactics.append(command)
                self.turn_events.append(dict(kind='quick-played',gesture=command.split()[0]))
                return
            cause='compile'
        self.force_review=True
        self.turn_events.append(dict(kind='quick-review',cause=cause))


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
