import re
import numpy as np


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


def input_scope(controls):
    controls=str(controls or '').lower()
    pointer=re.search(r'\b(?:click(?:s|ing)?|mouse|pointer|touch|drag|tap|trackpad)\b',controls)
    if not pointer:
        return False,False
    focus=not re.search(r'\btab\b',controls)
    links=not re.search(r'\b(?:hyperlinks?|links?|url|website|underlined)\b',controls)
    return focus,links


def scope_hint(scope):
    focus,links=scope
    parts=[]
    if focus:
        parts.append('Use the stated game controls directly. Avoid Tab and browser focus navigation.')
    if links:
        parts.append('Leave web links and credits alone. Choose controls inside the game.')
    return ' '.join(parts)


def in_game(ops,scope,link_at):
    focus,links=scope
    tab_seen=False
    keys=bad=0
    result=[]
    for op in ops:
        kind=op['op']
        if focus and kind in ('tap','hold'):
            current=[op['key']] if kind=='tap' else op['keys']
            lowered=[k.lower() for k in current]
            tab_seen=tab_seen or 'tab' in lowered
            if tab_seen:
                keep=[k for k in current if k.lower() not in ('tab','enter','space',' ')]
                if len(keep)<len(current) and all(k.lower() in ('control','alt','meta','shift') for k in keep):
                    keep=[]
                keys+=len(current)-len(keep)
                if not keep and not op.get('buttons'):
                    continue
                if kind=='hold':
                    op={**op,'keys':keep}
        if links and (kind in ('click','clicks') or (kind=='hold' and op.get('buttons'))):
            point=op.get('xy')
            if point and link_at(point):
                bad+=1
                if kind=='hold' and op['keys']:
                    op={**op,'buttons':[],'xy':None}
                else:
                    continue
        if kind in ('click','clicks','drag'):
            tab_seen=False
        result.append(op)
    if (keys or bad) and not any(o['op']!='wait' for o in result):
        result=[]
    return result,keys,bad


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.hint_at=-100.
        self.suppressed=''

    def _step(self,obs,tools):
        self.turn_events=[]
        self.scope=input_scope((obs.info or {}).get('controls'))
        self.picture=None
        try:
            return super()._step(obs,tools)
        finally:
            self.picture=None

    def _update_crop(self,frame,W,H):
        self.picture=frame
        return super()._update_crop(frame,W,H)

    def _brief(self,info):
        text=super()._brief(info)
        hint=scope_hint(self.scope)
        if not hint:
            return text
        self.turn_events.append(dict(kind='decision',source='control-brief'))
        return text+'\n'+hint

    def _warnings(self,refused,skey):
        message=super()._warnings(refused,skey)
        if self.suppressed and 0<=self.last_elapsed-self.hint_at<=9:
            message=(message+' '+self.suppressed).strip()
        return message

    def _send(self,ops,W,H,el,skey):
        if not ops or not any(self.scope):
            return super()._send(ops,W,H,el,skey)
        def link_at(xy):
            if self.picture is None or self.picture.size!=(W,H):
                return False
            px=Compiler(W,H,self.table,self.pointer,self.box).pix(xy)
            return underlined_link(self.picture,*px)
        clean,focus,links=in_game(ops,self.scope,link_at)
        if focus or links:
            self.hint_at=el
            self.suppressed='Skipped '+('focus navigation' if focus else 'a likely external link')+'. Try a game control.'
            self.turn_events.append(dict(kind='decision',source='blocked-navigation',focus=focus,links=links))
        return super()._send(clean,W,H,el,skey)


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
