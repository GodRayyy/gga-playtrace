import re


def after_input(ops,tool,receipt,frame,program,brief,grid=4,fps=20):
    if not ops or len(ops)!=1 or tool not in ('click','drag','sequence'):
        return
    op=ops[0]
    kind=op.get('op')
    if kind not in ('click','drag') or op.get('b','left')!='left':
        return
    if tool!='sequence' and tool!=kind:
        return
    if not receipt or not receipt.get('ok') or receipt.get('tool')!=tool or receipt.get('frame')!=frame:
        return
    if any(receipt.get(k) for k in ('dropped','error','notice')) or frame is None or grid<=0 or fps<=0:
        return
    if kind=='click' and re.search(r'\b(?:clicker|rapid(?:ly)?|repeatedly|double[- ]click|spam|as fast as|per click)\b',brief,re.I):
        return
    ahead=0
    for step in program or ():
        if step.get('keys') or any(b!='left' for b in step.get('buttons',())):
            return
        if 'left' in step.get('buttons',()):
            ahead=max(ahead,step['end_frame']-frame)
    if ahead>=3*grid:
        return
    return kind,(1+ahead//grid)*grid/fps


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.feedback=None

    def _step(self,obs,tools):
        self.turn_events=[]
        entry=self.next_entry
        now=obs.elapsed_s
        if entry is not None:
            self.feedback=None
            if self.mode=='act' and now>entry['t']:
                info=obs.info
                request=after_input(entry['ops'],self.last_tool,obs.last_action,obs.frame,obs.program,
                                    str(info.get('controls',''))+' '+str(info.get('description','')),
                                    info.get('grid_frames',4),info.get('fps',20))
                if request:
                    kind,wait=request
                    latency=min(1.5,max(.2,.7*self.lat_est+.3*(now-entry['t'])))
                    if entry['commit']<latency+wait:
                        self.feedback=entry,kind,now+entry['commit'],now+wait
                        entry['commit']=latency+wait
        result=super()._step(obs,tools)
        if self.feedback:
            target,kind,original,deadline=self.feedback
            if self.mode!='commit' or self.run_entry is not target or now>=deadline-.01:
                self.feedback=None
            elif now+self.lat_est>=original-.05:
                self.turn_events.append(dict(kind='decision',source='observe',action=kind,remaining_ms=round((deadline-now)*1000)))
        return result


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
