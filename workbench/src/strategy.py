import re


RETRY_SPEC = (
    'RETRY: none unless you saw a move fail, a life lost or a run end. '
    'Then write "visible failure and likely cause -> one change for the next attempt" '
    'in under 24 words, no fixed coordinates. To retract a disproved retry note write "forget N" instead.'
)


def retry_system(text):
    return text.replace('\nPLAN:', '\n'+RETRY_SPEC+'\nPLAN:', 1)


def retry_line(response):
    for line in response.splitlines():
        line=line.strip().strip('*_').strip()
        if line.startswith(chr(96)*3) or re.match(r'CODE[*_ ]*:',line,re.I):
            return ''
        m=re.match(r'RETRY[*_ ]*:[*_ ]*(.*?)$',line,re.I)
        if m:
            return ' '.join(m[1].strip(' "\'*').split())
    return ''


def retry_restart(previous,stamp,obs):
    now=float(obs.elapsed_s)
    old=previous is not None and previous==str(obs.info.get('description',''))
    drops=(obs.last_action or {}).get('dropped') or ()
    return old and now>=stamp and any(d.get('code') in ('reload','relaunch') for d in drops)


def keep_retry(slot,player,last,obs):
    if obs.elapsed_s<last or obs.elapsed_s==last and not obs.last_action:
        return
    if retry_restart(player.desc,player.last_elapsed,obs):
        return player.desc,player.retry
    if slot and slot[0]==str(obs.info.get('description','')):
        return slot


class RetryBook:
    def __init__(self):
        self.notes={}
        self.next_id=1
        self.changed=False

    def update(self,response):
        line=retry_line(response)
        if not line or len(line)>190:
            return
        forget=re.fullmatch(r'forget\s+#?([0-9]{1,4})[.]?',line,re.I)
        if forget:
            if self.notes.pop(int(forget[1]),None) is not None:
                self.changed=True
                return 'removed'
            return
        parts=re.split(r'\s*(?:->|→)\s*',line)
        if len(parts)!=2 or min(map(len,parts))<3:
            return
        if any(re.match(r'^(?:none|n/?a|unknown|unclear)\b',p,re.I) for p in parts):
            return
        if re.search(r'(?i)\b(?:SCREEN|SCORE|PLAN|ACT|CODE|MODE|LEARNED|RETRY)\s*:',line):
            return
        note=' -> '.join(parts)
        key=lambda s:re.sub(r'[\W_]+','',s.casefold())
        if any(key(old)==key(note) for old in self.notes.values()):
            return
        self.notes[self.next_id]=note
        self.next_id+=1
        if len(self.notes)>3:
            self.notes.pop(next(iter(self.notes)))
        self.changed=True
        return 'added'

    def text(self):
        if not self.notes:
            return ''
        lines=[f'[{n}] {s}' for n,s in self.notes.items()]
        return ('Previous failures in this game. Use a change only if the situation matches NOW. '
                'New observations override these guesses.\n'+'\n'.join(lines))


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.retry=getattr(self,'carry_retry',None) or RetryBook()

    def _step(self,obs,tools):
        self.turn_events=[]
        if retry_restart(self.desc,self.last_elapsed,obs):
            self.carry_retry=self.retry
        try:
            return super()._step(obs,tools)
        finally:
            self.carry_retry=None

    def _read_advice(self,out,el,*,allow_actions=True):
        super()._read_advice(out,el,allow_actions=allow_actions)
        change=self.retry.update(out)
        if change:
            self.turn_events.append(dict(kind='retry',change=change,notes=len(self.retry.notes)))

    def _plan_request(self,info,el,refused):
        old=self.convo.trims
        args=super()._plan_request(info,el,refused)
        system=retry_system(args[0])
        text=args[2]
        refresh=self.retry.changed or not self.convo.turns or self.convo.trims!=old
        if refresh:
            notes=self.retry.text()
            if notes:
                text+='\n'+notes
            elif self.retry.changed:
                text+='\nNo previous retry notes remain valid.'
            self.retry.changed=False
        self.turn_events.append(dict(kind='decision',source='request-retry',notes=len(self.retry.notes),
                                     refresh=refresh))
        return (system,args[1],text,*args[3:])

    def _act_prompt(self,info,el,refused,skey):
        text=super()._act_prompt(info,el,refused,skey)
        notes=self.retry.text()
        if notes:
            self.turn_events.append(dict(kind='decision',source='recall-retry',notes=len(self.retry.notes)))
            text=text.replace('The screenshot is NOW.',notes+'\nThe screenshot is NOW.',1)
        return text


class RetryOpening(OpeningStart):
    def __init__(self):
        self.slot=None
        super().__init__()
        self.gemma=ExperimentQwen()

    def reset_game(self):
        self.slot=None
        super().reset_game()

    def step(self,obs,tools):
        player=self.gemma
        self.slot=keep_retry(self.slot,player,self.last_elapsed,obs)
        player.carry_retry=self.slot[1] if self.slot else None
        try:
            return super().step(obs,tools)
        finally:
            if player.last_elapsed==obs.elapsed_s:
                self.slot=None
            player.carry_retry=None


class ExperimentAgent(Dispatch):
    def __init__(self):
        super().__init__(fallback=RetryOpening())
