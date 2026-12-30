def visual_feedback(streak,loop,quiet,turns):
    facts=[]
    if streak>=3:
        if turns:
            facts.append('Earlier fast play had little overall visual change.')
        else:
            facts.append('Little overall visual change over '+str(streak)+' decisions.')
    if loop:
        facts.append('Your last four commands match.')
    if quiet:
        facts.append('Little motion previously on similar screens with '+' | '.join(cmd[:60] for cmd in quiet))
    if facts:
        facts.append('Check small or delayed progress. If stuck, change tactics using the stated controls.')
    return '\n'.join(facts)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]

    def _step(self,obs,tools):
        self.turn_events=[]
        return super()._step(obs,tools)

    def _warnings(self,refused,skey):
        quiet=sorted(self.noop.get(skey,()))[:5]
        loop=self._looping()
        text=visual_feedback(self.frozen,loop,quiet,self.turn_hold)
        if not text:
            return super()._warnings(refused,skey)
        self.turn_events.append(dict(kind='decision',source='screen-evidence',still=self.frozen>=3,
                                     repeat=bool(loop),quiet=len(quiet),turns=bool(self.turn_hold)))
        if refused:
            return f'The game refused your previous input: {refused}\n'+text
        return text


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
