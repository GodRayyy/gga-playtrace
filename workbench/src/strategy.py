import io
from PIL import Image


def frame_receipt(result,frame):
    return (type(frame) is int and result.get('frame')==frame and result.get('ok') is True
            and bool(result.get('tool')) and not any(result.get(k) for k in
            ('dropped','replaced','error','notice')))


def frame_action(tool,ops):
    if not ops or len(ops)!=1:
        return False
    op=ops[0]
    kind=op.get('op')
    if tool=='press_key':
        return kind=='tap' and op.get('n')==1
    if tool=='sequence':
        return kind=='drag'
    return tool in ('click','scroll','drag') and tool==kind


def frame_window(record,now,frame,crop,size):
    return bool(record and record['size']==size and record['crop']==crop
                and record['frame']<frame and record['end']<now-.025
                and .19<=now-record['t']<=2.8)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.sent_move=self.action_start=self.review_frame=None
        self.review_next=self.review_note=None

    def _send(self,ops,W,H,el,skey):
        action=super()._send(ops,W,H,el,skey)
        if self.mode in ('act','turn','repeat') and frame_action(action.tool,ops):
            self.sent_move=dict(tool=action.tool,cmd=fmt_program(ops),crop=self.fbox,size=(W,H))
        return action

    def _record_frame(self,obs):
        now=float(obs.elapsed_s)
        frame=getattr(obs,'frame',None)
        result=getattr(obs,'last_action',None) or {}
        previous,self.sent_move=self.sent_move,None
        current,self.action_start=self.action_start,None
        self.review_frame=self.review_next=self.review_note=None
        if not frame_receipt(result,frame):
            return
        new=result['tool']!='skip'
        if new:
            if previous is None or previous['tool']!=result['tool']:
                return
            self.action_start=dict(previous,t=now,frame=frame,image=obs.image,
                                   end=now+float(obs.program_left_s))
            self.review_next=previous['cmd']
        else:
            if previous is not None:
                return
            self.action_start=current
            held=obs.held or {}
            if obs.program_left_s>0 or held.get('keys') or held.get('buttons'):
                return
        size=obs.info.get('width'),obs.info.get('height')
        if frame_window(current,now,frame,self.fbox,size):
            self.review_frame=current

    def _step(self,obs,tools):
        self.turn_events=[]
        self._record_frame(obs)
        return super()._step(obs,tools)

    def _plan_images(self,el):
        images=super()._plan_images(el)
        record=self.review_frame
        if (not record or len(images)<2 or record['crop']!=self.fbox
                or self.ctl is not None and self.ctl.on
                or self.big_before is not None and self.big_before[2]>=record['t']
                or record['t']<images[-2][0]):
            return images
        t=record['t']
        if t!=images[-2][0]:
            view=self._view(Image.open(io.BytesIO(record['image'])).convert('RGB'))
            if view.size!=images[-1][1].size:
                return images
            images[-2]=(t,view)
        self.review_note=record
        return images

    def _plan_request(self,info,el,refused):
        if refused:
            self.review_frame=None
        args=super()._plan_request(info,el,refused)
        record=self.review_note
        if not record:
            return args
        age=el-record['t']
        token=f'{age:.0f} s ago, and NOW'
        head,sep,tail=args[2].rpartition(token)
        text=head+f'{age:.1f} s ago, and NOW'+tail if sep else args[2]
        text+=(f"\nThe screenshot just before NOW is from when {record['cmd']} began. "
               "Compare it to NOW. Identify what changed at the target, allowing for game motion. "
               "Use that evidence to check your rule or correct a miss.")
        if self.review_next:
            text+=f" A newer input ({self.review_next}) starts at NOW. Its effect may be unseen."
        self.turn_events.append(dict(kind='decision',source='action-frames',age=round(age,2),
                                     tool=record['tool'],newer=bool(self.review_next)))
        return (*args[:2],text,*args[3:])


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
