import re
from collections import deque

import numpy as np


def discrete_pointer(controls):
    text=str(controls or '').lower()
    return bool(re.search(r'\b(?:click(?:s|ing)?|taps?|tapping)\b',text)
                and not re.search(r'\b(?:hold(?:s|ing)?|held|releas(?:e[sd]?|ing)|steer(?:s|ing)?|aim(?:s|ing)?)\b',text))


def landing_press(frame,held,remaining,program):
    if (held.get('keys') or held.get('buttons')!=['left']
            or not isinstance(remaining,(int,float)) or not .095<=remaining<=.105
            or not isinstance(program,(list,tuple)) or len(program)!=2):
        return False
    down,up=program
    if not isinstance(down,dict) or not isinstance(up,dict):
        return False
    x,y=down.get('x'),down.get('y')
    return (type(x) is int and type(y) is int and min(x,y)>=0 and held.get('pointer')==[x,y]
            and down.get('buttons')==['left'] and down.get('keys')==[]
            and down.get('start_frame')==frame and down.get('end_frame')==frame+2
            and up.get('start_frame')==frame+2 and up.get('buttons')==[] and up.get('keys')==[]
            and up.get('x') is None and up.get('y') is None)


def read_click(receipt,frame,held,remaining=0.,program=()):
    if (type(frame) is not int or frame<=0 or type(receipt.get('frame')) is not int
            or receipt.get('frame')!=frame or receipt.get('ok') is not True or receipt.get('tool')!='click'
            or any(receipt.get(k) for k in ('dropped','replaced','error','notice'))):
        return False
    return ((remaining==0 and not held.get('keys') and not held.get('buttons') and not program)
            or landing_press(frame,held,remaining,program))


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


def search_clicks(info):
    controls=str(info.get('controls') or '')
    words=controls+' '+str(info.get('description') or '')
    return bool(discrete_pointer(controls) and not re.search(
        r'\b(?:autofire|fire|firing|shoot(?:s|ing)?|spam|rapid(?:ly)?|clicker|rhythm|repeatedly|'
        r'mash|repeat(?:ed)? clicks?|as (?:often|fast) as|per (?:second|click)|double[ -]?click)\b',words,re.I))


def one_target(ops):
    if len(ops)!=1 or ops[0].get('op')!='click' or ops[0].get('b')!='left':
        return
    xy=ops[0].get('xy')
    if isinstance(xy,(tuple,list)) and len(xy)==2 and all(type(a) is int and 0<=a<=999 for a in xy):
        return tuple(xy)


def cluster(points):
    return 4<=len(points)<=5 and all(max(v)-min(v)<=24 for v in zip(*points))


def repeated_view(samples,before):
    if len(samples) not in (3,4) or any(v is None for v in samples):
        return
    a,b,c=samples[-3:]
    if a.shape!=b.shape or a.shape!=c.shape:
        return
    step1,step2=float(np.abs(a-b).mean()),float(np.abs(c-b).mean())
    if max(step1,step2)<=.0004 and before is not None and a.shape==before.shape:
        if float(np.abs(a-before).mean())<=.0004:
            return 'quiet'
    if min(step1,step2)>=.002 and float(np.abs(c-a).mean())<.0004:
        return 'cycle'
    if (len(samples)==4 and samples[0].shape==c.shape and min(step1,step2)>=.002
            and float(np.abs(c-samples[0]).mean())<.0004):
        return 'cycle3'


def new_point(answer,previous):
    option=single_option(answer)
    if (option and min(option)>=7 and max(option)<=992 and previous
            and all(max(abs(option[0]-x),abs(option[1]-y))>=65 for x,y in previous)):
        return option


OTHER_TARGET=(
    'You play a screenshot game. Several clicks at one location left the view nearly unchanged '
    'or toggled it back. Decide if another object would make progress. '
    'If a tool or item is already selected, click where to use it. If repeated clicks are useful '
    'or no safe alternative is clear, reply KEEP. Avoid links, credits, resets and quitting. '
    'Use the magenta grid with X and Y from 0 to 999. Reply only click X Y or KEEP.'
)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.selections=deque(maxlen=4)
        self.last_choice=None
        self.checked_at=-100.
        self.choice_previous=self.choice_frame=None
        self.choice_info=getattr(self,'choice_info',None)

    def _step(self,obs,tools):
        self.turn_events=[]
        info=getattr(obs,'info',None) or {}
        previous,self.last_choice=self.last_choice,None
        self.choice_info=info if search_clicks(info) else None
        if (not self.choice_info or not previous or
                not read_click(getattr(obs,'last_action',None) or {},getattr(obs,'frame',None),
                               getattr(obs,'held',None) or {},getattr(obs,'program_left_s',0.) or 0.,
                               getattr(obs,'program',None) or ()) or
                not .19<=float(obs.elapsed_s)-previous[0]<=4.81):
            self.selections.clear()
            previous=None
        self.choice_previous=previous
        self.choice_frame=None
        try:
            return super()._step(obs,tools)
        finally:
            self.choice_previous=self.choice_frame=self.choice_info=None

    def _update_crop(self,frame,W,H):
        super()._update_crop(frame,W,H)
        self.choice_frame=frame
        prior=self.choice_previous
        if prior and prior[1]==self.box and prior[3]==self.game_epoch:
            self.selections.append((prior[2],self.prev_small,prior[4]))
        else:
            self.selections.clear()

    def _other_click(self,points,el,W,H):
        info=self.choice_info
        last=points[-1]
        text=(self._brief(info)+'\n'+self._time(info,el)+
              f'\nYou kept clicking near ({last[0]},{last[1]}). Choose a different object or KEEP.')
        try:
            ans=MANAGER.generate(OTHER_TARGET,[self._view(self.choice_frame)],text,'',18,'line')
        except (ValueError,OSError,TimeoutError,RuntimeError):
            return None,'error'
        option=new_point(ans,points)
        if not option:
            return None,'keep'
        x,y=Compiler(W,H,self.table,self.pointer,self.box).pix(option)
        if underlined_link(self.choice_frame,x,y):
            return None,'link'
        return option,'switch'

    def _send(self,ops,W,H,el,skey):
        point=one_target(ops) if self.mode=='act' and self.choice_info else None
        if (point and len(self.selections)>=3 and self.choice_frame is not None
                and self.choice_frame.size==(W,H) and el-self.checked_at>=3.
                and (self.choice_info.get('remaining_s') is None or float(self.choice_info['remaining_s'])>=2.)
                and self.table.has('click')):
            samples=list(self.selections)
            points=[xy for xy,_,_ in samples]+[point]
            if len(samples)==4 and not cluster(points):
                samples,points=samples[1:],points[1:]
            state=None
            if cluster(points):
                state=repeated_view([pic for _,pic,_ in samples],samples[-3][2])
            if state:
                self.checked_at=el
                alternative,outcome=self._other_click(points,el,W,H)
                self.turn_events.append(dict(kind='decision',source='alternate-target',state=state,outcome=outcome))
                self.selections.clear()
                if alternative:
                    point=alternative
                    ops=[dict(ops[0],xy=point)]
        action=super()._send(ops,W,H,el,skey)
        if point and action.tool=='click' and action.params.get('button','left')=='left':
            self.last_choice=el,self.box,point,self.game_epoch,self.prev_small
        return action


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
