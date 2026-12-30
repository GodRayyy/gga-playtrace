import re


def objective_clause(description):
    brief=' '.join(str(description or '').split())
    hits=list(re.finditer(r'(?:^|[.!?;]\s+)((?:your )?score\s+(?:is|equals|counts|increases|measures)\b|'
                          r'(?:your )?scor(?:e|ing)\s*:)',brief,re.I))
    if len(hits)!=1:
        return
    goal=brief[hits[0].start(1):].strip()
    if not 8<=len(goal)<=320 or not re.search('[a-zA-Z0-9]',brief[hits[0].end():]):
        return
    return goal


def objective_prompt(request,goal):
    if not goal:
        return request
    system,n=re.subn(r'^SCORE:[^\n]*$',
        'SCORE: one number for the current scoring objective in the brief, or ? if uncertain. '
        'Do not substitute another visible counter.',request[0],flags=re.M)
    if n!=1:
        return request
    question=(request[2]+'\nScoring rule from the brief: '+goal+
              '\nCheck whether your last tactic advanced this objective when choosing the next move.')
    return (system,request[1],question,*request[3:])


def reported_number(reply):
    values=re.findall(r'^[ \t]*SCORE[ \t]*:[ \t]*([^\n]*)$',reply,re.M)
    if len(values)!=1:
        return 'missing',None
    text=values[0].strip()
    if text in ('','?'):
        return 'unknown',None
    if not re.fullmatch(r'[-+]?(?:[0-9]{1,12}|[0-9]{1,3}(?:,[0-9]{3}){1,3})(?:[.][0-9]{1,6})?',text):
        return 'other',None
    return 'number',float(text.replace(',',''))


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.objective_at=None

    def _step(self,obs,tools):
        self.turn_events=[]
        return super()._step(obs,tools)

    def _plan_request(self,info,el,refused):
        request=super()._plan_request(info,el,refused)
        updated=objective_prompt(request,objective_clause(info.get('description')))
        self.objective_at=None
        if updated is not request:
            self.objective_at=el
            self.turn_events.append(dict(kind='decision',source='objective-reading'))
        return updated

    def _read_advice(self,out,el,*,allow_actions=True):
        if self.objective_at==el:
            category,value=reported_number(out)
            self.turn_events.append(dict(kind='metric-return',category=category,value=value,
                                         observed_at=el,allowed=bool(allow_actions)))
        self.objective_at=None
        return super()._read_advice(out,el,allow_actions=allow_actions)


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
