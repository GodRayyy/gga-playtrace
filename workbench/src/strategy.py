from collections import deque
from statistics import median


def approved_tick(receipt,frame,step,now):
    if (not step or receipt.get('ok') is not True or receipt.get('frame')!=frame
            or step[1]!=receipt.get('tool') or receipt.get('error') or receipt.get('notice')
            or receipt.get('dropped') or receipt.get('replaced')):
        return
    delay=round(now-step[0],3)
    if .19<=delay<=2.4:
        return delay


class DecisionClock:
    def __init__(self):
        self.actor=deque(maxlen=18)
        self.advisor=deque(maxlen=4)
        self.waited=0.

    def add(self,receipt,frame,step,now):
        delay=approved_tick(receipt,frame,step,now)
        if not delay:
            return
        if step[2]=='act' and step[1]!='skip':
            self.actor.append(delay)
        if step[2]=='turn-wait':
            self.waited+=delay

    def finish(self,start,now):
        if start is not None and .19<=now-start<=75:
            self.advisor.append(round(now-start,3))

    def costs(self):
        if not self.advisor or len(self.actor)<3:
            return
        return median(self.actor),median(self.advisor)

    def guidance(self,left):
        costs=self.costs()
        if not costs:
            return ''
        quick,deep=costs
        text=(f'Timing measured in this game. Median fast input delay {quick:.1f}s, '
              f'median planning delay {deep:.1f}s. Already spent {self.waited:.1f}s waiting in turns mode.')
        if isinstance(left,(int,float)) and 0<left<=3600:
            text+=f' At that pace about {int(left/deep)} full reviews could fit, before animation and input time.'
        return (text+' Choose MODE for scoring rate. In live, the player can act on fresh views as you plan. '
                'Prefer live for many independent low-risk attempts and any objective with a running clock. '
                'Use turns when a wrong move is costly and an exact mouse move needs the extra thinking. '
                'In live give a visible cue and an action the player can keep applying.')


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.clock=DecisionClock()
        self.clock_step=None

    def _step(self,obs,tools):
        self.turn_events=[]
        receipt=getattr(obs,'last_action',None) or {}
        frame=getattr(obs,'frame',None)
        if type(frame) is int:
            self.clock.add(receipt,frame,self.clock_step,float(obs.elapsed_s))
        result=super()._step(obs,tools)
        self.clock_step=(self.last_elapsed,result[0].tool,self.mode)
        return result

    def _read_advice(self,out,el,*,allow_actions=True):
        self.clock.finish(el,self.last_elapsed)
        super()._read_advice(out,el,allow_actions=allow_actions)
        if self.clock.costs():
            mode='controller' if self.ctl is not None and self.ctl.on else ('turns' if self.turn_hold else 'live')
            self.turn_events.append(dict(kind='mode-observed',mode=mode))

    def _plan_request(self,info,el,refused):
        args=super()._plan_request(info,el,refused)
        hint=self.clock.guidance(info.get('remaining_s'))
        if not hint:
            return args
        quick,deep=self.clock.costs()
        self.turn_events.append(dict(kind='decision',source='decision-clock',actor=quick,
                                     planner=deep,waited=round(self.clock.waited,2)))
        return (*args[:2],args[2]+'\n'+hint,*args[3:])


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
