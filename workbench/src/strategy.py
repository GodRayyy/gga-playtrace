import io
import re
import numpy as np
from PIL import Image


def click_interface(info):
    controls=' '.join(str(info.get('controls') or '').lower().split())
    description=' '.join(str(info.get('description') or '').lower().split())
    if not re.search(r'\b(?:click|clicks|clicking|tap|taps)\b',controls):
        return False
    if re.search(r'\b(?:keys?|keyboard|typing|letters?|control|ctrl|shift|alt|enter|return|space(?:bar)?|'
                 r'esc(?:ape)?|tab|arrows?|wasd|gamepad|directional|hotkeys?|shortcuts?|numpad|backspace|'
                 r'press(?:ing)?|hold(?:ing)?|held|release|steer|aim|drag(?:ging)?|swipe|hover|scroll|wheel)\b',controls):
        return False
    if re.search(r'\btype (?!then |and |or )\w|\b(?:[a-z0-9][ /,+-])+(?:and |or )?[a-z0-9]\b',controls):
        return False
    if re.search(r'\b(?:key|keys|keyboard|shift|ctrl|enter|spacebar|wasd|hotkeys?|shortcuts?)\b|'
                 r'\b(?:press|tap|hit|use) [a-z0-9]\b(?! [a-z])|\b[a-z0-9] (?:to |for )',description+' '+controls):
        return False
    return bool(re.search(r'\b(?:mouse|pointer|touch|trackpad)\b',controls)
                or len(re.findall(r'\b(?:click|tap)\b',controls))>=2)


def pointer_subset(ops):
    result=[]
    removed=0
    for op in ops:
        if op['op'] in ('tap','type','clear'):
            removed+=1
            continue
        if op['op']=='hold' and op.get('keys'):
            removed+=1
            if not op.get('buttons'):
                continue
            op=dict(op,keys=[])
        result.append(op)
    return result,removed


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
        glyphs=blue[line-11:line-1,span]
        if bright[line+1:line+3,span].mean()<.85 or bright[line-11:line-1,span].mean()<.25:
            continue
        if .09<glyphs.mean()<.68 and np.count_nonzero(glyphs.any(axis=1))>=5:
            return True
    return False


def single_option(text):
    if not isinstance(text,str):
        return
    m=re.fullmatch(r'(?i)\s*(?:ACT\s*:\s*)?click +(\d{1,3}) +(\d{1,3})\s*',text,re.ASCII)
    if m:
        return tuple(map(int,m.groups()))


POINT_TASK=(
    'Play the game using its stated mouse controls. You have one left click, no keys. '
    'Locate the most useful visible game target on the latest screenshot. '
    'Use the center of a button or item. No credits, links, resets or quitting. '
    'The magenta grid is a guide. Both axes go from 0 to 999. '
    'Write only click X Y or wait if no suitable target is visible.'
)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.repair_at=-100.

    def _step(self,obs,tools):
        self.turn_events=[]
        self.pointer_obs=obs
        try:
            return super()._step(obs,tools)
        finally:
            self.pointer_obs=None

    def _ask_pointer(self,frame,W,H,el):
        obs=self.pointer_obs
        if (self.mode not in ('act','unstick','repeat') or el-self.repair_at<1.
                or not self.table.has('click') or frame.size!=(W,H) or not MANAGER.ready()):
            return [],'defer'
        left=(obs.info or {}).get('remaining_s')
        if isinstance(left,(float,int)) and left<.8:
            return [],'late'
        self.repair_at=el
        text=self._brief(obs.info)+'\n'+self._time(obs.info,el)
        if self.notes:
            text+='\nEarlier guidance:\n'+self.notes
        text+='\nRecent inputs:\n'+self._log_text(4)+'\nPick one useful in-game click now.'
        try:
            answer=MANAGER.generate(POINT_TASK,[self._view(frame)],text,'',18,'line')
        except (OSError,TimeoutError,ValueError):
            return [],'error'
        xy=single_option(answer)
        if xy is None:
            return [],'decline'
        a,b=Compiler(W,H,self.table,self.pointer,self.box).pix(xy)
        x,y,r,d=self.box or (0,0,W,H)
        if min(a-x,b-y,r-a-1,d-b-1)<3 or underlined_link(frame,a,b):
            return [],'outside'
        return [dict(op='click',b='left',xy=xy)],'click'

    def _send(self,ops,W,H,el,skey):
        if not ops or not any(op['op'] in ('tap','type','clear') or op['op']=='hold' and op.get('keys')for op in ops):
            return super()._send(ops,W,H,el,skey)
        obs=self.pointer_obs
        if obs is None or not click_interface(obs.info or {}):
            return super()._send(ops,W,H,el,skey)
        chosen,count=pointer_subset(ops)
        reason='preserve'
        if not any(s['op'] in ('click','clicks','drag','move','scroll','hold')for s in chosen):
            with Image.open(io.BytesIO(obs.image)) as src:
                chosen,reason=self._ask_pointer(src.convert('RGB'),W,H,el)
        self.turn_events.append(dict(kind='decision',source='pointer-repair',route=self.mode,
                                     removed=count,kept=len(chosen),outcome=reason))
        return super()._send(chosen,W,H,el,skey if chosen else None)


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
