def keep_playing(route,elapsed,window,wait,patience,step,on_menu,recognized,turn,controller):
    return bool(route=='direct' and elapsed>window and on_menu and recognized
                and not turn and not controller and (wait<patience or step%5==0))


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]

    def _step(self,obs,tools):
        self.turn_events=[]
        return super()._step(obs,tools)


class DirectOpening(OpeningStart):
    def _menu_state(self,obs,scene):
        super()._menu_state(obs,scene)
        if not self.on_menu or self.route!='direct' or obs.elapsed_s<=PROBE_OPEN_S:
            return
        bot=self.gemma
        controller=bot.ctl is not None and bot.ctl.on
        if keep_playing(self.route,obs.elapsed_s,PROBE_OPEN_S,obs.elapsed_s-self.menu_since,
                        START_PATIENCE_S,self.steps,self.on_menu,coach_reads_menu(bot.notes),
                        bot.turn_hold,controller):
            self.direct_step=True
            self.on_menu=False

    def step(self,obs,tools):
        self.direct_step=False
        try:
            action=super().step(obs,tools)
            if self.direct_step and self.gemma.last_elapsed==obs.elapsed_s:
                self.gemma.turn_events.append(dict(kind='decision',source='stay-with-player',
                                                  mode=self.gemma.mode))
            return action
        finally:
            if self.direct_step:
                self.on_menu=True
            self.direct_step=False


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=DirectOpening()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
