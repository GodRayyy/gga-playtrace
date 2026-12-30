def interrupted_inputs(program,receipt,frame):
    if (not program or type(frame) is not int or receipt.get('ok') is not True or receipt.get('frame')!=frame
            or not isinstance(receipt.get('replaced'),dict) or receipt['replaced'].get('tool')!='sequence'
            or any(receipt.get(k) for k in ('error','dropped','notice'))):
        return
    press=motion=keys=0
    for previous,next_step in zip(program,program[1:]):
        if next_step['start_frame']<frame:
            continue
        before=set(previous['buttons'])
        after=set(next_step['buttons'])
        press+=int(bool(after-before))
        keys+=int(bool(set(next_step['keys'])-set(previous['keys'])))
        if before & after and next_step.get('x') is not None:
            motion+=int((previous.get('x'),previous.get('y'))!=(next_step['x'],next_step['y']))
    if press or motion or keys:
        return press,motion,keys


def unfinished_note(counts):
    labels=('mouse press','drag step','key press')
    suffix=('es','s','es')
    skipped=[str(n)+' '+label+(ending if n!=1 else '') for n,label,ending in zip(counts,labels,suffix) if n]
    return ' [Interrupted before '+', '.join(skipped)+']' if skipped else ''


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.pending_receipt=None

    def _step(self,obs,tools):
        self.turn_events=[]
        frame=getattr(obs,'frame',None)
        receipt=getattr(obs,'last_action',None) or {}
        if self.pending_receipt is not None:
            prior,tool,program,entry,epoch=self.pending_receipt
            self.pending_receipt=None
            if (type(frame) is int and frame>prior and self.game_epoch==epoch and entry is self.run_entry
                    and receipt.get('tool')==tool):
                missing=interrupted_inputs(program,receipt,frame)
                if missing:
                    entry['unfinished']=missing
        epoch=self.game_epoch
        was_sequence=self.last_tool=='sequence'
        action,pad=super()._step(obs,tools)
        program=getattr(obs,'program',None)
        if (was_sequence and action.tool!='skip' and epoch==self.game_epoch and type(frame) is int and program
                and self.run_entry is not None and receipt.get('ok') is True and receipt.get('frame')==frame
                and receipt.get('tool') in ('sequence','skip') and not any(receipt.get(k) for k in ('error','dropped','notice'))):
            self.pending_receipt=frame,action.tool,program,self.run_entry,epoch
        return action,pad

    def _log_text(self,n):
        original=super()._log_text(n)
        entries=list(self.log)[-n:]
        rows=original.split('\n')
        if len(rows)!=len(entries):
            return original
        edits=0
        for i,entry in enumerate(entries):
            if entry.get('unfinished'):
                rows[i]+=unfinished_note(entry['unfinished'])
                edits+=1
        if not edits:
            return original
        self.turn_events.append(dict(kind='decision',source='partial-input',items=edits,history=n))
        return '\n'.join(rows)


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
