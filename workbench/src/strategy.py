import re

SHORT_POLICY = (
    'a compact rule the fast player can apply repeatedly from fresh frames. Write '
    'IF visible cue THEN concrete move or sequence UNTIL visible success or failure ELSE recovery. '
    'Make the cue and stopping condition observable. For moving targets use relative positions, '
    'for fixed controls give coordinates. Optimize the score described in the brief.'
)


def policy_fields(response):
    found={}
    for line in response.splitlines():
        m=re.fullmatch(r'\s*(SCREEN|LEARNED|PLAN|MODE|ACT)\s*:\s*(.*?)\s*',line)
        if m and m[2]:
            found[m[1]]=m[2][:450]
        if re.match(r'^\s*CODE\s*:',line):
            break
    return found


def advice_text(policy,age,changed):
    if not policy or age<0:
        return
    learned=policy.get('LEARNED')
    tactic=policy.get('PLAN')
    if not learned and not tactic:
        return
    lines=[]
    if learned and age<=75:
        lines.append('Earlier observations to check: '+learned)
    if tactic and age<=32 and not changed:
        lines.append('Use only when the visible cue matches: '+tactic)
        if age<=9 and policy.get('ACT') and policy.get('MODE','').lower().startswith('live'):
            lines.append('Example at that time, re-aim on NOW: '+policy['ACT'][:120])
    if not lines:
        return
    return f'Coach saw the game {age:.1f}s ago. Current pixels take priority.\n'+'\n'.join(lines)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.rule=None
        self.issued=None
        self.rule_changed=False
        self.rule_origin=None
        self.rule_box=None

    def _step(self,obs,tools):
        self.turn_events=[]
        return super()._step(obs,tools)

    def _plan_request(self,info,el,refused):
        req=super()._plan_request(info,el,refused)
        system,n=re.subn(r'(?m)^PLAN: the best concrete tactic for the next 30 seconds[^\n]*',
                         'PLAN: '+SHORT_POLICY,req[0],count=1)
        if n:
            self.turn_events.append(dict(kind='decision',source='request-policy'))
        self.rule_origin=self.fbox
        return (system,*req[1:])

    def _read_advice(self,out,el,*,allow_actions=True):
        super()._read_advice(out,el,allow_actions=allow_actions)
        rule=policy_fields(out)
        if not (rule.get('LEARNED') or rule.get('PLAN')):
            if rule.get('SCREEN'):
                self.rule=None
            return
        self.rule=rule
        self.issued=el
        self.rule_box=self.rule_origin
        self.rule_changed=not allow_actions or self.rule_origin!=self.fbox

    def _act_prompt(self,info,el,refused,skey):
        text=super()._act_prompt(info,el,refused,skey)
        if not self.rule or not self.notes or self.issued is None:
            return text
        if self.rule_box!=self.fbox or (self.big_before and self.big_before[2]>self.issued):
            self.rule_changed=True
        age=el-self.issued
        note=advice_text(self.rule,age,self.rule_changed or bool(refused))
        before='NOTES from your coach:\n'+self.notes+'\n'
        if before not in text:
            return text
        self.turn_events.append(dict(kind='decision',source='use-policy' if note else 'expire-policy',
                                     age=round(age,2),scene_changed=self.rule_changed))
        return text.replace(before,note+'\n' if note else '',1)


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
