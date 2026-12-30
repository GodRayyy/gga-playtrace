class SafeRecallQwen(RecallQwen):
    def _step(self,obs,tools):
        action,pad=super()._step(obs,tools)
        params,cut=safe_input(action.tool,action.params,str(obs.info.get('controls','')))
        if cut:
            self.turn_events.append(dict(kind='navigation',removed=cut))
            action=Action(action.tool,params) if params is not None else Action('skip')
            self.last_tool=action.tool
            self.last_action=f'[{self.mode}] navigation keys omitted'
            if self.next_entry is not None:
                self.next_entry.update(cmd='navigation keys omitted',ops=None)
        return action,pad

class SafeRecallAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=SafeRecallQwen()
        super().__init__(fallback=starter)
