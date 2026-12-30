from copy import copy
from types import FunctionType
from urllib.error import HTTPError


def ordinary_review(turns,previous,refused,frozen,loop,changed,controller,notes):
    return bool(turns>=2 and not previous and not refused and frozen<3
                and not loop and not changed and not controller and notes)


def complete_review(text):
    if 'def control' in text:
        return False
    fields={}
    for line in text.splitlines():
        m=re.fullmatch(r'\s*(SCREEN|SCORE|LEARNED|PLAN|MODE|ACT|CODE)\s*:\s*(.*)',line)
        if m:
            if m[1] in fields:
                return False
            fields[m[1]]=m[2].strip()
    return (all(fields.get(k) for k in ('SCREEN','PLAN','MODE','ACT','LEARNED'))
            and fields['MODE'].lower() in ('live','turns')
            and fields.get('CODE','none').lower().rstrip('.') in ('none','keep','n/a','-'))


class QuickReview:
    def __init__(self,post,limit):
        self.post=post
        self.limit=limit
        self.result='untried'
        self.tokens=0

    def __call__(self,body,timeout):
        opts=body.get('chat_template_kwargs',{})
        if self.result!='untried' or not opts.get('enable_thinking'):
            return self.post(body,timeout)
        short=dict(body,temperature=0.,top_p=1.,top_k=1,max_tokens=self.limit,
                   chat_template_kwargs=dict(opts,enable_thinking=False))
        self.result='retry'
        try:
            reply,usage=self.post(short,timeout)
        except HTTPError as exc:
            if exc.code not in (400,422):
                raise
            self.result='format'
            return self.post(body,timeout)
        self.tokens=int(usage.get('completion_tokens') or 0)
        answer=(reply.get('message') or {}).get('content') or ''
        clean=re.sub(r'(?s)<think>.*?</think>','',answer).strip()
        if reply.get('finish_reason')=='length' or not complete_review(clean):
            return self.post(body,timeout)
        self.result='ok'
        return reply,usage


class ReviewQueue:
    def __init__(self,queue,agent):
        self.queue=queue
        self.agent=agent

    def available(self):
        return self.queue.available()

    def start(self,request):
        agent=self.agent
        agent.quick=None
        target=self.queue
        if (not agent.want_quick or len(request)!=8 or request[5]!='plan' or request[7] is None
                or not hasattr(getattr(target,'client',None),'_post_full')):
            agent.was_quick=False
            return target.start(request)
        client=copy(target.client)
        agent.quick=QuickReview(client._post_full,request[4])
        client._post_full=agent.quick
        target.current=target.pool.submit(client.generate,*request)
        agent.was_quick=True
        agent.turn_events.append(dict(kind='decision',source='alternate-review',turns=bool(agent.turn_hold)))
        return target.current


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.was_quick=False
        self.quick_disabled=False
        self.want_quick=False
        self.quick=None
        self.turn_events=[]

    def _step(self,obs,tools):
        self.turn_events=[]
        if not hasattr(self,'review_step'):
            step=QwenAgent._step
            env=dict(step.__globals__,BACKGROUND_COACH=ReviewQueue(BACKGROUND_COACH,self))
            self.review_step=FunctionType(step.__code__,env,step.__name__,step.__defaults__,step.__closure__)
        return self.review_step(self,obs,tools)

    def _plan_request(self,info,el,refused):
        changed=self.big_before is not None and (self.plan_t is None or self.big_before[2]>self.plan_t)
        self.want_quick=ordinary_review(self.convo.turns,self.was_quick or self.quick_disabled,refused,self.frozen,
                                        self._looping(),changed,self.ctl is not None,self.notes)
        return super()._plan_request(info,el,refused)

    def _read_advice(self,out,el,*,allow_actions=True):
        if self.quick is not None:
            if self.quick.result=='format':
                self.quick_disabled=True
            self.turn_events.append(dict(kind='quick-result',outcome=self.quick.result,tokens=self.quick.tokens,
                                         used=bool(allow_actions),elapsed=round(self.last_elapsed-el,2)))
            self.quick=None
        return super()._read_advice(out,el,allow_actions=allow_actions)


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
