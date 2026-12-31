from copy import copy
from types import FunctionType


def budget_request(args):
    if (len(args)==8 and args[5]=='plan' and args[7] is not None
            and args[4]==1000 and getattr(args[7],'tokens',0)<44000):
        return (*args[:4],1800,*args[5:])
    return args


class PlanUsage:
    def __init__(self,post):
        self.post=post
        self.counts=[]

    def __call__(self,body,timeout):
        reply,usage=self.post(body,timeout)
        tokens=(usage or {}).get('completion_tokens')
        if isinstance(tokens,int) and tokens>=0:
            self.counts.append((int(body['max_tokens']),tokens,reply.get('finish_reason')=='length'))
        return reply,usage

    def event(self,acted):
        if not self.counts:
            return
        crossed=any(n>=limit-800 for limit,n,_ in self.counts)
        return dict(kind='decision' if crossed else 'plan-result',source='plan-budget',
                    passes=len(self.counts),tokens=[n for _,n,_ in self.counts],
                    clipped=any(c for _,_,c in self.counts),allow_actions=bool(acted))


class PlanQueue:
    def __init__(self,queue,agent):
        self.queue=queue
        self.agent=agent

    def available(self):
        return self.queue.available()

    def start(self,args):
        target=self.queue
        self.agent.plan_usage=None
        new=budget_request(args)
        if new is args or not hasattr(getattr(target,'client',None),'_post_full'):
            return target.start(args)
        client=copy(target.client)
        self.agent.plan_usage=PlanUsage(client._post_full)
        client._post_full=self.agent.plan_usage
        target.current=target.pool.submit(client.generate,*new)
        self.agent.turn_events.append(dict(kind='plan-request',source='plan-budget',limit=new[4]))
        return target.current


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.plan_usage=None

    def _step(self,obs,tools):
        self.turn_events=[]
        if not hasattr(self,'budget_step'):
            step=QwenAgent._step
            env=dict(step.__globals__,BACKGROUND_COACH=PlanQueue(BACKGROUND_COACH,self))
            self.budget_step=FunctionType(step.__code__,env,step.__name__,step.__defaults__,step.__closure__)
        return self.budget_step(self,obs,tools)

    def _read_advice(self,out,el,*,allow_actions=True):
        if self.plan_usage is not None:
            event=self.plan_usage.event(allow_actions)
            if event:
                self.turn_events.append(event)
            self.plan_usage=None
        return super()._read_advice(out,el,allow_actions=allow_actions)


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
