import math
import numpy as np
from collections import deque


def landing_time(delays):
    if not delays:
        return .4
    recent=sorted(delays)
    return max(.2,min(.6,round(5*recent[len(recent)//2])*.2))


def follows_motion(earlier,later,blob,point,dt,delay):
    if earlier is None or later is None or earlier.shape!=later.shape or not (.09<=dt<=.8) or delay<=0:
        return False
    h,w=earlier.shape[:2]
    dx=(point[0]-blob.x)*dt/delay
    dy=(point[1]-blob.y)*dt/delay
    if math.hypot(dx,dy)<10 or not (0<=blob.x-dx<=999 and 0<=blob.y-dy<=999):
        return False
    rx=max(2,min(8,round(blob.w*w/2000)))
    ry=max(2,min(8,round(blob.h*h/2000)))
    x=round(blob.x*(w-1)/999)
    y=round(blob.y*(h-1)/999)
    u=round((blob.x-dx)*(w-1)/999)
    v=round((blob.y-dy)*(h-1)/999)
    if min(x-rx,u-rx-1,w-1-x-rx,w-2-u-rx,y-ry,v-ry-1,h-1-y-ry,h-2-v-ry)<0:
        return False
    patch=later[y-ry:y+ry+1,x-rx:x+rx+1].astype(np.float32)
    color=np.asarray((blob.r,blob.g,blob.b),np.float32)
    hits=(np.abs(patch-color).max(2)<=40)
    if not hits[ry-1:ry+2,rx-1:rx+2].any() and hits.mean()<.25:
        return False
    old=earlier[y-ry:y+ry+1,x-rx:x+rx+1]
    costs=np.abs(patch-old)
    flat=costs.mean()
    if flat<7:
        return False
    area=earlier[v-ry-1:v+ry+2,u-rx-1:u+rx+2]
    tests=np.lib.stride_tricks.sliding_window_view(area,(2*ry+1,2*rx+1),axis=(0,1)).transpose(0,1,3,4,2)
    error=float(np.abs(tests-patch).mean((2,3,4)).min())
    return error<=min(.78*flat,35)


def project_tracks(tracks,stamp,delay,earlier,later,dt,limit=4):
    items=[]
    for tr in tracks:
        if tr.get('seen')!=stamp or not tr.get('velocity'):
            continue
        b=tr['blob']
        vx,vy=tr['velocity']
        if b.static or b.n<4 or max(b.w,b.h)>220 or min(b.w,b.h)<5:
            continue
        if not all(math.isfinite(x) for x in [vx,vy]) or delay<=0:
            continue
        speed=math.hypot(vx,vy)
        if not 12<=speed*delay<=156:
            continue
        x,y=b.x+vx*delay,b.y+vy*delay
        if not (0<=x<=999 and 0<=y<=999):
            continue
        importance=min(120,b.n)**.5*min(100,speed*delay)**.5
        items.append((importance,b,(round(x),round(y))))
    picked=[]
    for _,b,ahead in sorted(items,key=lambda r:-r[0]):
        if any(math.hypot(b.x-c.x,b.y-c.y)<max(28.,(b.w+c.w)*.4) for c,_ in picked):
            continue
        if not follows_motion(earlier,later,b,ahead,dt,delay):
            continue
        picked.append((b,ahead))
        if len(picked)>=limit:
            break
    return picked


def motion_line(points,delay):
    if not points:
        return
    words=[f'rgb({b.r},{b.g},{b.b}) ({b.x},{b.y})->({x},{y})' for b,(x,y) in points]
    return (f'Motion estimates from recent frames. Positions now -> when your input lands in ~{delay:.1f}s '
            'if motion continues. Identify the objects visually and anticipate their movement.\n'+' | '.join(words))


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.actor_delays=deque(maxlen=7)

    def _step(self,obs,tools):
        self.turn_events=[]
        if self.mode=='act' and self.next_entry is not None:
            duration=obs.elapsed_s-self.next_entry['t']
            if 0<duration<=2.:
                self.actor_delays.append(duration)
        return super()._step(obs,tools)

    def _act_prompt(self,info,el,refused,skey):
        prompt=super()._act_prompt(info,el,refused,skey)
        if refused or self.frozen>0 or not self.ctl_track or self.ctl_track.t!=el or len(self.frames)<2:
            return prompt
        delay=landing_time(self.actor_delays)
        projections=project_tracks(self.ctl_track.tracks,el,delay,self.ctl_track.prev,self.ctl_track.view,el-self.frames[-2][0])
        hint=motion_line(projections,delay)
        if hint and 'The screenshot is NOW.' in prompt:
            self.turn_events.append(dict(kind='decision',source='motion',lead_ms=round(1000*delay),points=len(projections)))
            return prompt.replace('The screenshot is NOW.',hint+'\nThe screenshot is NOW.')
        return prompt


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
