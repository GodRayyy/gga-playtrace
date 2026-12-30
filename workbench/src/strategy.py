import re
from types import FunctionType


def gesture_set(info):
    control=' '.join(str(info.get('controls') or '').lower().split())
    note=' '.join(str(info.get('description') or '').lower().split())
    if not control:
        return ()
    normalized=re.sub(r'\b(?:no|without) (?:a )?keyboard(?: controls?)?\b','',control)
    normalized=re.sub(r'\b(?:press(?:ing)? (?:and )?)?hold (?:the )?(?:left |right )?mouse(?: button)?\b',
                      'mouse',normalized)
    joined=normalized+' '+note
    if re.search(r'\b(?:keyboard|keys?|keypad|typing|letters?|ctrl|shift|alt|enter|return key|spacebar|esc(?:ape)?|'
                 r'arrow keys?|wasd|gamepad|hotkeys?|shortcuts?|numpad|backspace|accelerate with)\b',joined):
        return ()
    if re.search(r'\b(?:arrows?|space|tab|press|type (?!of\b|and\b|or\b|then\b)\w+)\b',normalized):
        return ()
    if re.search(r"(?<!['’])\b[a-z0-9] (?:to|for|moves?|fires?|starts?|restarts?|pauses?|jumps?|toggles?)\b|"
                 r'\b(?:hit|press|tap|use|hold) (?:[a-z0-9](?! [a-z])|space|tab)\b|'
                 r'\b(?:[a-z0-9][ /,+-])+(?:and |or )?[a-z0-9]\b',normalized):
        return ()
    if re.search(r'\b(?:press|type|hit|use|tap) (?:[a-z0-9]\b(?! [a-z])|space\b|tab\b)',note):
        return ()
    if re.search(r"\b(?:[B-Z]|F\d{1,2})\b",str(info.get('controls') or '')):
        return ()
    if re.search(r'[←↑→↓]|\barrow(?:left|right|up|down)\b|\b(?:hold|hit|use|tap|press) '
                 r'(?:[b-z0-9]\b|a (?:to|or|and|then)\b)',joined):
        return ()
    mouse=bool(re.search(r'\b(?:mouse|pointer|touch|trackpad)\b',control))
    dragging=bool(re.search(r'\b(?:drag(?:ging)?|swipe)\b',control))
    clicks=len(re.findall(r'\b(?:click(?:ing|s)?|tap(?:ping|s)?)\b',control))
    if not ((mouse and (clicks or dragging or 'hold' in control)) or clicks>=2 or dragging and clicks):
        return ()
    choices=['click','move']
    if 'right click' in control or 'right-click' in control or 'right mouse' in control:
        choices.append('rclick')
    if clicks:
        choices.append('clicks')
    if dragging:
        choices.append('drag')
    if re.search(r'\b(?:hold|holding|release|aim|down)\b',control) or dragging:
        choices.append('hold')
    if 'scroll' in control or 'wheel' in control:
        choices.append('scroll')
    return tuple(choices)+('wait',)


GESTURES={
    'click':'click X Y  left click',
    'move':'move X Y [MS]  move the pointer, optionally pause',
    'rclick':'rclick X Y  right click',
    'clicks':'clicks X Y N  repeat a left click up to 40 times only for repeatable actions',
    'drag':'drag X1 Y1 X2 Y2  press at the source, drag to destination and release',
    'hold':'hold Mouse X Y MS  keep the left button down for this duration',
    'scroll':'scroll X Y DY  wheel over the target, positive down',
    'wait':'wait MS  allow time for an animation'
}


def mouse_instructions(choices):
    return '\n'.join([
        'Game controls use the pointer. Coordinates go from 0 to 999 on BOTH axes of the picture.',
        'X increases right and Y increases down. Magenta grid spacing is 100. MS means milliseconds.',
        *(GESTURES[k] for k in choices),
        'Separate actions in a short sequence with semicolons. Use a sequence only if every step is predictable.',
        'Pick a visible in-game control. If an input fails, check the target and rules before trying another.',
        'Stay inside the game. Avoid page links and browser focus changes.'
    ])


def pointer_system(original,commands,choices):
    if not choices or not commands or original.count(commands)!=1:
        return original
    prompt=original.replace(commands,mouse_instructions(choices))
    prompt=prompt.replace(' or press the key it names (often Enter or Space)','')
    return prompt+'\nFor this game use only the pointer commands listed above, including at menus. Ignore keyboard examples.'


def clean_ops(ops):
    output=[]
    for op in ops:
        if op['op'] in ('tap','type','clear'):
            continue
        if op['op']=='hold' and op.get('keys'):
            if not op.get('buttons'):
                continue
            op=dict(op,keys=[])
        output.append(op)
    return output


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]

    def _step(self,obs,tools):
        self.turn_events=[]
        choices=gesture_set(obs.info or {})
        self.choices=choices
        if not choices:
            return super()._step(obs,tools)
        if getattr(self,'scope_cache',None)!=choices:
            fn=QwenAgent._step
            local=dict(fn.__globals__,SYSTEM_ACT=pointer_system(SYSTEM_ACT,COMMANDS,choices),
                       UNSTICK_AFTER=float('inf'))
            self.scoped=FunctionType(fn.__code__,local,fn.__name__,fn.__defaults__,fn.__closure__)
            self.scope_cache=choices
        return self.scoped(self,obs,tools)

    def _warnings(self,refused,skey):
        warning=super()._warnings(refused,skey)
        if self.choices:
            warning=warning.replace('click a visible button, Enter, Space, other keys','check visible pointer targets')
        return warning

    def _plan_request(self,info,el,refused):
        args=super()._plan_request(info,el,refused)
        if not self.choices:
            return args
        prompt=pointer_system(args[0],COMMANDS,self.choices)
        self.turn_events.append(dict(kind='decision',source='control-palette',path='planner'))
        return (prompt,*args[1:])

    def _act_prompt(self,info,el,refused,skey):
        text=super()._act_prompt(info,el,refused,skey)
        if self.choices:
            self.turn_events.append(dict(kind='decision',source='control-palette',path='actor'))
        return text

    def _send(self,ops,W,H,el,skey):
        if not self.choices:
            return super()._send(ops,W,H,el,skey)
        clean=clean_ops(ops)
        if ops!=clean:
            self.turn_events.append(dict(kind='decision',source='control-palette',path='filtered',left=len(clean)))
        return super()._send(clean,W,H,el,skey if clean else None)


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
