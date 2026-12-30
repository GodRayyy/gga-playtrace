def inherited_stall(frozen,holding,ops,until,elapsed,moves,busy):
    return (frozen>=3 and holding and ops is None and until is not None
            and elapsed>=until and moves>0 and not busy)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]

    def _step(self,obs,tools):
        self.turn_events=[]
        return super()._step(obs,tools)

    def _plan_request(self,info,el,refused):
        busy=self.ctl is not None and self.ctl.on
        if not inherited_stall(self.frozen,self.turn_hold,self.turn_ops,self.turn_until,el,self.turn_moves,busy):
            return super()._plan_request(info,el,refused)
        saved=self.frozen
        self.frozen=0
        try:
            request=super()._plan_request(info,el,refused)
        finally:
            self.frozen=saved
        self.turn_events.append(dict(kind='decision',source='turn-feedback',streak=saved))
        return request


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
