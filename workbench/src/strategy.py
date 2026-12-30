import io
import math
import re
from PIL import Image


FOCUS_SYSTEM=(
    'Verify one proposed click on a static game screen. The first image shows the whole game. '
    'The second is a magnified detail of that exact frame. Each image has a separate 0-999 grid. '
    'The player selected the task. Preserve it. Find the intended button, tile, item or person. '
    'If the point is already inside it or if the correction is ambiguous, reply KEEP. '
    'Only if it clearly misses or lands on the edge, reply click X Y using the SECOND image grid '
    'for the center of that same target. No other words. Never select another object, link or reset.'
)


class ClickWindow:
    def __init__(self,w,h,xy):
        self.size=w,h
        self.xy=xy
        dims=[min(d,max(96,round(d*.34))) for d in self.size]
        self.origin=[max(0,min(d-z,round(x*(d-1)/999-(z-1)/2))) for x,d,z in zip(xy,self.size,dims)]
        self.zoom=dims
        self.box=tuple(self.origin+[p+z for p,z in zip(self.origin,dims)])
        self.center=tuple(round((u*(d-1)-p*999)/(z-1)) for u,d,p,z in zip(xy,self.size,self.origin,dims))

    def project(self,xy):
        return tuple(round((p*999+x*(z-1))/(d-1)) for x,p,d,z in zip(xy,self.origin,self.size,self.zoom))

    def correction(self,reply):
        match=re.fullmatch(r'\s*click\s+(\d{1,3})[\s,]+(\d{1,3})\s*',reply,flags=re.I)
        if not match:
            return
        local=tuple(map(int,match.groups()))
        if any(v<40 or v>959 for v in local):
            return
        point=self.project(local)
        if math.dist(point,self.xy)<4 or math.dist(point,self.xy)>40:
            return
        if all(7<=x<=992 for x in point):
            return point


def may_zoom(mode,still,now,previous,repeated):
    return (now-previous>=1.8 and still>=1 and
            (mode=='turn' or mode=='act' and still>=2 and repeated))


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.zoom_time=-100.

    def _step(self,obs,tools):
        self.turn_events=[]
        held=getattr(obs,'held',None) or {}
        receipt=getattr(obs,'last_action',None) or {}
        self.zoom_allowed=receipt.get('ok',True) and not (held.get('buttons') or held.get('keys') or receipt.get('dropped')
                               or receipt.get('error') or (getattr(obs,'program_left_s',0) or 0)>.001)
        self.zoom_info=obs.info or {}
        return super()._step(obs,tools)

    def _target(self,xy,el):
        if not self.zoom_allowed or not self.frames or self.frames[-1][0]!=el:
            return
        prev=self.run_entry
        repeated=bool(prev and prev.get('cmd')==f'click {xy[0]} {xy[1]}')
        if not may_zoom(self.mode,self.turn_still,el,self.zoom_time,repeated):
            return
        frame=Image.open(io.BytesIO(self.frames[-1][1])).convert('RGB')
        view=frame.crop(self.fbox) if self.fbox else frame
        if min(view.size)<160:
            return
        window=ClickWindow(*view.size,xy)
        detail=view.crop(window.box)
        scale=min(3.,640/max(detail.size))
        detail=detail.resize(tuple(max(1,round(s*scale)) for s in detail.size),Image.Resampling.BILINEAR)
        x,y=window.center
        prompt=(self._brief(self.zoom_info)[:950]+'\nCurrent plan: '+self.notes[-720:]+
                f'\nProposed click on image one: {xy[0]} {xy[1]}. On image two this is {x} {y}. '
                'Reply KEEP or click X Y on image two.')
        self.zoom_time=el
        self.turn_events.append(dict(kind='zoom-request'))
        try:
            reply=MANAGER.generate(FOCUS_SYSTEM,[self._view(frame),grid_overlay(detail)],prompt,'',18,'line')
        except Exception:
            self.turn_events.append(dict(kind='zoom-failed'))
            return
        return window.correction(reply or '')

    def _send(self,ops,W,H,el,skey):
        if len(ops)==1 and ops[0].get('op')=='click' and ops[0].get('b')=='left':
            xy=ops[0]['xy']
            point=self._target(xy,el)
            if point:
                self.turn_events.append(dict(kind='decision',source='zoom-'+self.mode,shift=round(math.dist(xy,point))))
                ops=[dict(ops[0],xy=point)]
        return super()._send(ops,W,H,el,skey)


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
