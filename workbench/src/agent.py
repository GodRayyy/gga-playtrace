class RecallQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.memory=Recall()
        self.turn_events=[]
        self.recall_at=None
        self.recalled=set()
        self.memory_shape=None

    def _step(self,obs,tools):
        self.turn_events=[]
        action,pad=super()._step(obs,tools)
        now=self.last_elapsed
        receipt=obs.last_action or {}
        w,h=obs.info['width'],obs.info['height']
        if self.memory_shape!=(w,h) or receipt.get('dropped') or receipt.get('notice') or not receipt.get('ok',True):
            self.memory=Recall()
            self.memory_shape=(w,h)
            self.recalled.clear()
        view=hashlib.sha256(obs.image).hexdigest()[:16]
        self.memory.see(now,view)
        self.memory.remember(action.tool,action.params)
        if action.tool!='skip' or self.mode!='turn-wait' or self.pending_plan is None:
            return action,pad
        if self.pending_plan[0].done() or not self.coach_reply_can_act or not self.table.has('click'):
            return action,pad
        if self.turn_until is None or now<self.turn_until or view in self.recalled:
            return action,pad
        if obs.program_left_s>.001 or (obs.held or {}).get('keys') or (obs.held or {}).get('buttons'):
            return action,pad
        choice=self.memory.choose(now)
        if not choice:
            return action,pad
        x,y=choice['x'],choice['y']
        x0,y0,x1,y1=self.box or (0,0,w,h)
        if not (x0<=x<x1 and y0<=y<y1):
            return action,pad
        xy=round((x-x0)*999/max(1,x1-x0-1)),round((y-y0)*999/max(1,y1-y0-1))
        if Compiler(w,h,self.table,self.pointer,self.box).pix(xy)!=(x,y) or self.pending_plan[0].done():
            return action,pad
        self.mode='recall'
        self.coach_reply_can_act=False
        self.turn_t=now
        self.turn_until=now+self.lat_est+TURN_SETTLE_S
        self.turn_live=self.turn_live_prev=0.
        self.recalled.add(view)
        self.recall_at=now
        self.turn_events.append(dict(kind='recall',**choice))
        ops=[dict(op='click',xy=xy,b='left')]
        return self._send(ops,w,h,now,_screen_key(self.prev_small)),0.

    def _plan_request(self,info,el,refused):
        request=super()._plan_request(info,el,refused)
        if self.recall_at is not None and self.plan_t is not None and self.plan_t<=self.recall_at:
            self.recall_at=None
            note='A previously responsive control was clicked while waiting. Check the current screen before choosing the next move.'
            prompt=re.sub(r'MODE turns: only your ACT lines play [^\n]*',note,request[2])
            if note not in prompt:
                prompt+='\n'+note
            return (*request[:2],prompt,*request[3:])
        return request

class RecallAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=RecallQwen()
        super().__init__(fallback=starter)
