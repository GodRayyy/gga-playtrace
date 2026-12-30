import re
import numpy as np
from types import FunctionType


def underlined_link(frame,x,y):
    w,h=frame.size
    if not (0<=x<w and 0<=y<h):
        return False
    left,top=max(0,x-16),max(0,y-20)
    rgb=np.asarray(frame.crop((left,top,min(w,x+17),min(h,y+23))).convert('RGB'),dtype=np.int16)
    r,g,b=rgb.transpose(2,0,1)
    ink=b-np.maximum(r,g)
    blue=(ink>=35)&(r<200)&(g<200)
    bright=np.min(rgb,axis=2)>211
    under=blue&(np.maximum(r,g)<125)
    for line in range(max(11,y-top-1),min(len(blue)-2,y-top+20)):
        if not under[line,x-left] or under[line].sum()<13:
            continue
        lo=hi=x-left
        while lo>0 and under[line,lo-1]:
            lo-=1
        while hi+1<rgb.shape[1] and under[line,hi+1]:
            hi+=1
        if hi-lo<12:
            continue
        span=slice(lo,hi+1)
        if not blue[max(0,y-top-2):min(line+1,y-top+4),span].any():
            continue
        glyphs=blue[line-11:line-1,span]
        if bright[line+1:line+3,span].mean()<.85 or bright[line-11:line-1,span].mean()<.25:
            continue
        if .09<glyphs.mean()<.68 and np.count_nonzero(glyphs.any(axis=1))>=5:
            return True
    return False


def protect_links(info):
    text=' '.join(str(info.get(k)or '')for k in ('controls','description'))
    return not re.search(r'\b(?:hyperlinks?|links?|urls?|websites?|underlined|hypertext)\b',text,re.I)


def retain_targets(ops,check):
    result=[]
    removed=0
    for op in ops:
        kind=op['op']
        left=kind=='clicks' or (kind=='click' and op.get('b','left')=='left')
        left=left or (kind=='hold' and 'left' in op.get('buttons',()))
        if left and op.get('xy') is not None and check(op['xy']):
            removed+=1
        else:
            result.append(op)
    if removed and all(x['op']=='wait'for x in result):
        result=[]
    return result,removed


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
    choices=()
    link_frame=None
    link_guard=False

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
        self.link_frame=None
        self.link_guard=protect_links(obs.info or {})
        try:
            return self.scoped(self,obs,tools)
        finally:
            self.link_frame=None

    def _update_crop(self,frame,W,H):
        if self.choices and self.link_guard:
            self.link_frame=frame
        return super()._update_crop(frame,W,H)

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
        if clean and self.link_frame is not None and self.link_frame.size==(W,H):
            converter=Compiler(W,H,self.table,self.pointer,self.box)
            def check(target):
                return underlined_link(self.link_frame,*converter.pix(target))
            clean,n=retain_targets(clean,check)
            if n:
                self.turn_events.append(dict(kind='decision',source='control-palette',path='link',count=n))
        return super()._send(clean,W,H,el,skey if clean else None)


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
