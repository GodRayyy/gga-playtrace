from PIL import ImageChops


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


def local_delta(before,applied,current,point,view,moving=False):
    if not (before.size==applied.size==current.size and before.mode==applied.mode==current.mode=='L'):
        return
    w,h=current.size
    x,y=point
    if not (0<=x<w and 0<=y<h):
        return
    mask=ImageChops.difference(applied,current).point([0]*36+[255]*220)
    box=mask.getbbox()
    if not box:
        return
    a,b,c,d=box
    if c-a>.5*w or d-b>.52*h or (c-a)*(d-b)>.16*w*h:
        return
    left,top,right,bottom=view or (0,0,w,h)
    if not (0<=left<=a<c<=right<=w and 0<=top<=b<d<=bottom<=h):
        return
    margin=max(8,round(.01*min(w,h)))
    if a-margin<=x<c+margin and b-margin<=y<d+margin:
        return
    count=mask.crop(box).histogram()[255]
    if not 10<=count<=w*h*.035:
        return
    if moving and count<max(128,w*h*.0002):
        return
    old=ImageChops.difference(before.crop(box),applied.crop(box))
    if sum(old.histogram()[36:])*4>count:
        return
    u=round(999*((a+c)/2-left)/(right-left))
    v=round(999*((b+d)/2-top)/(bottom-top))
    return u,v,count


def feedback_text(cmd,position):
    x,y,_=position
    return (f'After {cmd}, a small region near {x} {y} changed despite little overall movement. '
            'Check whether this was progress or animation before repeating.')


def clean_warnings(text,command,age):
    keep=[]
    for line in text.splitlines():
        if line.startswith('You repeated the same input 4 times') and age<4:
            continue
        if line.startswith('The screen has not changed for ') and len(line.split())>6:
            ticks=line.split()[6]
            if ticks.isdigit() and age<int(ticks):
                continue
        prefix='On this screen these inputs did nothing: '
        if line.startswith(prefix):
            left=[v for v in line[len(prefix):].split(' | ') if v!=command]
            if not left:
                continue
            line=prefix+' | '.join(left)
        keep.append(line)
    return '\n'.join(keep)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.clear_feedback()

    def clear_feedback(self):
        self.sent=self.applied_click=self.response=self.mentioned=None
        self.picture=None
        self.clean_receipt=False
        self.stationary=False
        self.gray=None

    def _gray(self):
        if self.gray is None:
            self.gray=self.picture.convert('L')
        return self.gray

    def _step(self,obs,tools):
        self.turn_events=[]
        self.mentioned=None
        receipt=getattr(obs,'last_action',None) or {}
        frame=getattr(obs,'frame',None)
        self.clean_receipt=(type(frame) is int and frame>0 and receipt.get('frame')==frame
                            and receipt.get('ok') is True and not any(receipt.get(k) for k in ('notice','error','dropped')))
        epoch=self.game_epoch
        self.stationary=bool(self.frames and self.frames[-1][1]==obs.image)
        pending,self.sent=self.sent,None
        self.gray=pending[3] if pending and self.stationary else None
        try:
            result=super()._step(obs,tools)
            if self.picture is None:
                return result
            self.applied_click=None
            if (pending and epoch==self.game_epoch and pending[0] is self.run_entry
                    and pending[1]==self.fbox and .19<=self.last_elapsed-pending[0]['t']<=1.21
                    and read_click(receipt,frame,getattr(obs,'held',None) or {},
                                   getattr(obs,'program_left_s',0.) or 0.,getattr(obs,'program',None) or ())):
                self.applied_click=(*pending,self.last_elapsed,self._gray(),self.stationary)
            action=result[0]
            if (action.tool=='click' and self.mode in ('act','turn','repeat','unstick')
                    and self.next_entry is not None and self.next_entry['cmd'].startswith('click ')
                    and ';' not in self.next_entry['cmd']):
                w,h=self.picture.size
                W,H=obs.info.get('width',w),obs.info.get('height',h)
                if W and H:
                    target=(action.params['x']*w/W,action.params['y']*h/H)
                    self.sent=(self.next_entry,self.fbox,target,self._gray())
            return result
        finally:
            self.picture=self.gray=None

    def _update_crop(self,frame,W,H):
        super()._update_crop(frame,W,H)
        self.picture=frame
        if not self.clean_receipt or self.win_active>=.02:
            self.response=None
        if not self.clean_receipt or self.stationary or not self.applied_click:
            return
        entry,view,point,before,at,applied,steady=self.applied_click
        if (view!=self.fbox or entry['change'] is None or entry['active']>=FROZEN_EPS
                or not .19<=self.last_elapsed-at<=1.21):
            return
        region=local_delta(before,applied,self._gray(),point,view,moving=not steady)
        if region:
            self.response=(entry,view,at,region)
            self.turn_events.append(dict(kind='local-change',at=at,pixels=region[2]))

    def _log_text(self,n):
        text=super()._log_text(n)
        self.mentioned=None
        if not self.response:
            return text
        entry,view,at,region=self.response
        if (self.fbox!=view or not 0.<self.last_elapsed-at<=5. or entry['active']>=FROZEN_EPS
                or not any(row is entry for row in list(self.log)[-n:])):
            return text
        age=next(i for i,e in enumerate(reversed(self.log)) if e is entry)
        self.mentioned=entry['cmd'],age
        self.turn_events.append(dict(kind='decision',source='local-feedback',at=at,planner=n==8))
        return text+'\n'+feedback_text(entry['cmd'],region)

    def _warnings(self,refused,skey):
        text=super()._warnings(refused,skey)
        return clean_warnings(text,*self.mentioned) if self.mentioned else text


class FeedbackOpening(OpeningStart):
    def __init__(self):
        super().__init__()
        self.gemma=ExperimentQwen()

    def step(self,obs,tools):
        result=super().step(obs,tools)
        if self.gemma.last_elapsed!=obs.elapsed_s:
            self.gemma.clear_feedback()
        return result


class ExperimentAgent(Dispatch):
    def __init__(self):
        super().__init__(fallback=FeedbackOpening())
