import time


def click_count(tool,params):
    if tool=='click':
        return int(params.get('button','left')=='left')
    if tool!='sequence' or set(params)!={'steps'}:
        return 0
    steps=params['steps']
    if not isinstance(steps,list) or not 4<=len(steps)<=19:
        return 0
    previous=None
    down=False
    count=0
    for i,s in enumerate(steps):
        if not isinstance(s,dict) or set(s)!={'keys','buttons','duration_ms','x','y'} or s['keys']:
            return 0
        xy=s['x'],s['y']
        if s['buttons']==['left']:
            if xy!=previous or down or s['duration_ms'] not in (30,50):
                return 0
            count+=1
            down=True
        elif s['buttons']==[]:
            if i==len(steps)-1:
                return count if s['duration_ms']==0 and xy==previous and not down else 0
            if down:
                if xy!=previous or s['duration_ms'] not in (30,40):
                    return 0
            elif s['duration_ms']!=20:
                return 0
            down=False
        else:
            return 0
        previous=xy
    return 0


def click_tail(program,frame,receipt):
    if (not program or type(frame) is not int or receipt.get('frame')!=frame
            or receipt.get('tool') not in ('sequence','skip') or receipt.get('ok') is not True
            or any(receipt.get(k) for k in ('dropped','notice','error'))):
        return
    last=None
    for i,step in enumerate(program):
        if step.get('keys') or step.get('buttons') not in ([],['left']):
            return
        if not step['buttons']:
            continue
        duration=step['end_frame']-step['start_frame']
        if not 1<=duration<=2 or i+1==len(program):
            return
        release=program[i+1]
        if (release.get('buttons') or release['start_frame']!=step['end_frame']
                or (step['x'],step['y'])!=(release['x'],release['y'])):
            return
        last=step['start_frame']-frame
    if last is not None and 4<=last<12:
        return last


def click_wait(tail,spent,pad):
    if tail is not None:
        after=tail//4*.2
        if max(spent,pad)<after:
            return after+.002
    return pad


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.click_chain=False
        self.turn_events=[]

    def _step(self,obs,tools):
        started=time.perf_counter()
        self.turn_events=[]
        epoch=self.game_epoch
        previous=self.prev_small
        tail=None
        if self.click_chain:
            tail=click_tail(getattr(obs,'program',None),getattr(obs,'frame',None),
                            getattr(obs,'last_action',None) or {})
        action,pad=super()._step(obs,tools)
        if action.tool=='skip':
            if tail is None:
                self.click_chain=False
            return action,pad
        count=click_count(action.tool,action.params)
        self.click_chain=count>=2
        if (tail is not None and count and self.game_epoch==epoch and previous is not None
                and self.prev_small is not None and float(np.abs(self.prev_small-previous).mean())<=BIG_CHANGE):
            spent=time.perf_counter()-started
            new=click_wait(tail,spent,pad)
            if new>pad:
                self.turn_events.append(dict(kind='decision',source='finish-click',frames=tail,
                                             added_ms=round(1000*(new-max(pad,spent)))))
                pad=new
        return action,pad


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
