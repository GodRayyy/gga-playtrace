import time


def input_tail(program,frame):
    if not program or frame is None or len(program)<2:
        return
    last=None
    for a,b in zip(program,program[1:]):
        start=b['start_frame']
        if start<frame+4:
            continue
        if start>=frame+12:
            if b['buttons'] or b['keys']:
                return
            continue
        if b['end_frame']-start>4:
            continue
        buttons=set(b['buttons'])
        if buttons-set(a['buttons']):
            last=('press',start-frame)
        elif buttons.intersection(a['buttons']) and (a['x'],a['y'])!=(b['x'],b['y']):
            last=('drag',start-frame)
        elif set(b['keys'])-set(a['keys']):
            last=('tap',start-frame)
    return last


def minimum_time(tail,elapsed,pad):
    if tail:
        boundary=tail[1]//4*.2
        if elapsed<boundary and pad<boundary:
            return boundary+.002
    return pad


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]

    def _step(self,obs,tools):
        started=time.perf_counter()
        self.turn_events=[]
        epoch=self.game_epoch
        previous=self.prev_small
        receipt=getattr(obs,'last_action',None) or {}
        pending=None
        if self.last_tool=='sequence' and receipt.get('ok',True) and not receipt.get('dropped'):
            pending=input_tail(getattr(obs,'program',None),getattr(obs,'frame',None))
        action,pad=super()._step(obs,tools)
        if (pending and action.tool!='skip' and self.game_epoch==epoch and previous is not None
                and float(np.abs(self.prev_small-previous).mean())<=BIG_CHANGE):
            spent=time.perf_counter()-started
            new=minimum_time(pending,spent,pad)
            if new>pad:
                kind,frames=pending
                self.turn_events.append(dict(kind='decision',source='finish-'+kind,frames=frames,
                                             added_ms=round(1000*(new-max(pad,spent)))))
                pad=new
        return action,pad


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
