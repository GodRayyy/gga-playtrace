import io
import re

from PIL import Image


def discrete_pointer(controls):
    text=str(controls or '').lower()
    return bool(re.search(r'\b(?:click(?:s|ing)?|taps?|tapping)\b',text)
                and not re.search(r'\b(?:hold(?:s|ing)?|held|releas(?:e[sd]?|ing)|steer(?:s|ing)?|aim(?:s|ing)?)\b',text))


def valid_frame(receipt,frame):
    return (isinstance(receipt,dict) and type(frame) is int and frame>0
            and type(receipt.get('frame')) is int and receipt['frame']==frame
            and receipt.get('ok') is True and not any(receipt.get(k) for k in
                ('dropped','replaced','notice','error')))


def landing_frame(mode,tool,controls):
    if mode=='turn':
        return tool in ('click','drag','sequence')
    return mode=='act' and tool=='click' and discrete_pointer(controls)


def align_images(images,frames,at,now):
    if len(images)<2 or at is None or not .19<=now-at<=5.01:
        return
    old,current=images[-2][0],images[-1][0]
    if old==at or current!=now or (len(images)>2 and at<=images[-3][0]):
        return
    prior=actual=None
    for t,jpeg in frames:
        if t==old:
            prior=jpeg
        if t==at:
            actual=jpeg
    if prior and actual and actual!=prior:
        return actual


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.landing=None
        self.applied=None
        self.frame_note=None
        self.sent=None

    def _step(self,obs,tools):
        self.turn_events=[]
        now=float(getattr(obs,'elapsed_s',0.) or 0.)
        receipt=getattr(obs,'last_action',None) or {}
        previous,self.sent=self.sent,None
        self.applied=None
        if (not previous or not valid_frame(receipt,getattr(obs,'frame',None))
                or receipt.get('tool')!=previous[0] or not previous[1]<now<=previous[1]+5.01):
            self.landing=None
        else:
            tool,_,mode=previous
            self.applied=self.landing
            if tool!='skip':
                controls=(getattr(obs,'info',None) or {}).get('controls','')
                self.landing=(now,mode,tool) if landing_frame(mode,tool,controls) else None
        try:
            action,delay=super()._step(obs,tools)
            self.sent=(action.tool,now,self.mode)
            return action,delay
        finally:
            self.applied=None
            self.frame_note=None

    def _plan_images(self,el):
        images=super()._plan_images(el)
        if not self.applied:
            return images
        t,mode,tool=self.applied
        if self.plan_t is not None and t<=self.plan_t:
            return images
        jpeg=align_images(images,self.frames,t,el)
        if not jpeg:
            return images
        try:
            with Image.open(io.BytesIO(jpeg)) as f:
                before=self._view(f.convert('RGB'))
        except (OSError,ValueError):
            return images
        if before.size!=images[-1][1].size:
            return images
        self.frame_note=(el-t,mode,tool)
        return images[:-2]+[(t,before),images[-1]]

    def _plan_request(self,info,el,refused):
        self.frame_note=None
        if refused:
            self.applied=None
        plan=super()._plan_request(info,el,refused)
        if not self.frame_note:
            return plan
        age,mode,tool=self.frame_note
        self.turn_events.append(dict(kind='decision',source='action-frame',age_ms=round(age*1000),mode=mode))
        detail=(f'\nThe screenshot immediately before NOW shows the instant just before a {tool} '
                f'started {age:.1f}s ago. Compare with NOW for its effects. Animation can also change pixels.')
        return (*plan[:2],plan[2]+detail,*plan[3:])


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
