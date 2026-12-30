import re
import numpy as np
from PIL import Image

POINTER_WORDS=re.compile(r'\b(click|clicks|mouse|drag|touch|tap|pointer|left.button|right.button)\b',re.I)
REPEAT_WORDS=re.compile(r'\b(?:clicker|incremental|per click|each click|click repeatedly|repeatedly click|rapid clicks?|spam click|double.click|auto.fire|click to (?:fire|shoot)|shoots?|aims?|hold to|real.time|continuous|rhythm)\b',re.I)
SAFE_TAB=re.compile(r'\btab\b',re.I)

def safe_input(tool,params,controls):
    if tool not in ('sequence','press_key','hold_keys','key_down') or not POINTER_WORDS.search(controls) or SAFE_TAB.search(controls):
        return params,0
    if tool!='sequence':
        keys=params.get('keys',[params.get('key')])
        if 'Tab' not in keys:
            return params,0
        keep=[k for k in keys if k not in ('Tab','Enter','Space')]
        return (dict(params,keys=keep) if keep else None),len(keys)-len(keep)
    steps=params['steps']
    if not any('Tab' in s.get('keys',()) for s in steps):
        return params,0
    clean=[]
    tab=False
    dropped=0
    for step in steps:
        keys=step.get('keys',[])
        tab=tab or 'Tab' in keys
        if tab and keys:
            new=[k for k in keys if k not in ('Tab','Enter','Space')]
            dropped+=len(keys)-len(new)
            step=dict(step,keys=new)
        clean.append(step)
    return dict(params,steps=clean),dropped

def pointer_sites(tool,params,w,h):
    coords=[]
    if tool in ('click','scroll'):
        coords=[(params['x'],params['y'])]
    elif tool=='drag':
        coords=[(params['x1'],params['y1']),(params['x2'],params['y2'])]
    elif tool=='sequence':
        coords=[(s['x'],s['y']) for s in params['steps'] if s.get('buttons') and 'x' in s and 'y' in s]
    return tuple(dict.fromkeys((x/max(w,1),y/max(h,1)) for x,y in coords))

def mini_frame(frame):
    return np.asarray(frame.resize((256,144),Image.Resampling.BILINEAR),dtype=np.int16)

def compare_views(a,b,sites):
    changed=np.any(np.abs(a-b)>18,axis=2)
    count=int(changed.sum())
    if not count:
        return 'same',count
    h,w=changed.shape
    for u,v in sites:
        x,y=int(u*w),int(v*h)
        if changed[max(0,y-4):y+5,max(0,x-4):x+5].any():
            return 'local',count
    return ('remote' if count<=7 else 'changed'),count

class BoardWatch:
    def __init__(self):
        self.block_until=-1.
        self.reset()

    def reset(self):
        self.frame=None
        self.original=None
        self.sites=()
        self.until=None
        self.stage=None
        self.scope=None
        self.runs=0
        self.failed=()
        self.time=-100.

    def record(self,now,scope,view,sites,original=None):
        if (not sites or self.stage!='still' or self.scope!=scope or now-self.time>30
                or self.original!=original
                or compare_views(self.frame,view,self.sites)[0] not in ('same','remote')):
            self.reset()
        if sites:
            self.frame=view
            self.original=original
            self.sites=sites
            self.scope=scope
            self.stage='sent'
            self.time=now
            self.first=None
            self.landed=None
            self.previous=None
            self.changed=False

    def tick(self,now,scope,view,due,busy,quiet,original=None):
        if self.frame is None:
            return
        if scope!=self.scope or due is None or now>due+2.0:
            if self.stage!='still':
                self.reset()
            return
        if self.stage=='still':
            if self.original!=original or compare_views(self.frame,view,self.sites)[0] not in ('same','remote'):
                self.reset()
            return
        kind,pixels=compare_views(self.frame,view,self.sites)
        stable=kind in ('same','remote')
        if not stable:
            self.changed=True
        if busy:
            self.first=self.landed=self.previous=None
            return
        if self.landed is None:
            self.landed=now
        settled=self.previous is not None and compare_views(self.previous,view,self.sites)[0] in ('same','remote')
        self.previous=view
        if self.changed:
            early=(not stable and settled and quiet and now-self.landed>=.39 and now-self.time>=.59 and now<due-.09)
            if early or now>=due:
                event=dict(kind='early' if early else 'changed',start=self.time,pixels=pixels,local=kind=='local',due=round(due,3))
                self.reset()
                return event
            return
        if now<due:
            return
        if self.original!=original:
            event=dict(kind='subtle',start=self.time,pixels=pixels)
            self.reset()
            return event
        if self.first is None:
            self.first=now
            return
        if now-self.first<.35:
            return
        self.stage='still'
        self.runs+=1
        self.failed=(self.failed+self.sites)[-32:]
        return dict(kind='probe' if self.runs>=2 and now>=self.block_until else 'still',start=self.time,pixels=pixels,streak=self.runs)

    def cool(self,now):
        self.reset()
        self.block_until=now+20
