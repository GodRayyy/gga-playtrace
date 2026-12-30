import numpy as np


def view_changed(before,now):
    if before is None or now is None or before.shape!=now.shape or before.ndim!=2:
        return False
    delta=np.abs(now-before)
    return bool(delta.size and ((delta>.06).mean()>=.01 or delta.mean()>=.02))


def filter_snapshot(prompt,notes):
    line,_,remaining=notes.partition('\n')
    if not line.startswith('SCREEN: '):
        return prompt
    title='NOTES from your coach:\n'
    footer='\nRecent inputs (oldest first):\n'
    original=title+notes+footer
    if prompt.count(original)!=1:
        return prompt
    return prompt.replace(original,(title+remaining+footer) if remaining else footer[1:],1)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.request_view=None
        self.advice_view=None

    def _step(self,obs,tools):
        self.turn_events=[]
        return super()._step(obs,tools)

    def _plan_request(self,info,el,refused):
        request=super()._plan_request(info,el,refused)
        self.request_view=(el,self.prev_small.copy()) if self.prev_small is not None else None
        return request

    def _read_advice(self,out,el,*,allow_actions=True):
        old=self.notes
        result=super()._read_advice(out,el,allow_actions=allow_actions)
        if self.notes is not old:
            ref=self.request_view
            self.advice_view=ref if ref is not None and ref[0]==el and self.notes.startswith('SCREEN: ') else None
        self.request_view=None
        return result

    def _act_prompt(self,info,el,refused,skey):
        prompt=super()._act_prompt(info,el,refused,skey)
        ref=self.advice_view
        if ref is None or el<=ref[0] or not view_changed(ref[1],self.prev_small):
            return prompt
        updated=filter_snapshot(prompt,self.notes)
        if updated!=prompt:
            self.turn_events.append(dict(kind='decision',source='transient-notes',age=round(el-ref[0],2)))
        return updated


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
