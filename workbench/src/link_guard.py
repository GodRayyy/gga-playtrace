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

class LinkRecallQwen(SafeRecallQwen):
    def _step(self,obs,tools):
        action,pad=super()._step(obs,tools)
        if self.mode!='turn' or action.tool!='click' or action.params.get('button','left')!='left':
            return action,pad
        x,y=action.params['x'],action.params['y']
        if not underlined_link(Image.open(io.BytesIO(obs.image)),x,y):
            return action,pad
        self.memory.prior=None
        self.turn_events.append(dict(kind='link',x=x,y=y))
        self.last_tool='skip'
        self.last_action='Possible external link skipped'
        if self.next_entry is not None:
            self.next_entry.update(cmd=self.last_action,ops=None,key=None)
        return Action('skip'),pad

class LinkRecallAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=LinkRecallQwen()
        super().__init__(fallback=starter)
