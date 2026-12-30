from collections import deque

class Recall:
    def __init__(self):
        self.last=None
        self.quiet=None
        self.prior=None
        self.older=None
        self.hits={}
        self.tried=set()
        self.cooldown=-1.
        self.latest={}
        self.still=set()
        self.previous_still=False

    def see(self,now,view):
        changed=view!=self.last
        if self.last is not None and self.older is not None:
            pos=self.older
            if changed and now-self.quiet>=.8:
                evidence=self.hits.setdefault(pos,deque(maxlen=6))
                if not evidence or now-evidence[-1][0]>1.:
                    evidence.append((now,self.last))
            if not changed and self.previous_still:
                self.still.add(pos)
            self.latest[pos]=now
        if changed:
            self.quiet=now
            self.tried.clear()
            self.still.clear()
        self.previous_still=not changed
        self.last=view
        self.older=self.prior
        self.prior=None

    def remember(self,tool,p):
        if tool=='click' and p.get('button','left')=='left':
            self.prior=(p['x'],p['y'])

    def suggest(self,now):
        if now-self.quiet<3. or now<self.cooldown:
            return
        scores=[]
        for pos,observations in self.hits.items():
            fresh={screen for t,screen in observations if now-t<45}
            if len(fresh)<2 or self.latest.get(pos,-1)>self.quiet or pos in self.tried:
                continue
            scores.append((len(fresh),observations[-1][0],pos))
        if not scores:
            return
        support,_,pos=max(scores)
        return dict(x=pos[0],y=pos[1],support=support)

    def alternative(self,now,point):
        if point not in self.still:
            return
        choice=self.suggest(now)
        if choice and (choice['x'],choice['y']) not in (point,self.older):
            return dict(choice,original=list(point))

    def commit(self,now,choice):
        self.tried.add((choice['x'],choice['y']))
        self.cooldown=now+8.

    def choose(self,now):
        choice=self.suggest(now)
        if choice:
            self.commit(now,choice)
        return choice
