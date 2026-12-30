from collections import Counter,deque
import numpy as np


class ViewIndex:
    def __init__(self,capacity=96):
        self.bank=np.empty((capacity,27,48),np.float32)
        self.codes=np.zeros(capacity,np.int64)
        self.n=0

    def lookup(self,small):
        thumb=small[::2,::2]
        n=min(self.n,len(self.bank))
        if n:
            dist=np.abs(self.bank[:n]-thumb)
            mae=dist.mean((1,2))
            valid=(mae<=.018)&((dist>.12).mean((1,2))<=.04)
            top=np.flatnonzero(valid)
            if len(top):
                blocks=dist[top].reshape(len(top),9,3,16,3).mean((2,4))
                local=blocks.max((1,2))
                passing=top[local<=.105]
                if len(passing):
                    return int(self.codes[passing[mae[passing].argmin()]])
        slot=self.n%len(self.bank)
        self.n+=1
        self.bank[slot]=thumb
        self.codes[slot]=self.n
        return self.n


def action_key(text):
    words=text.split()
    if not words or 'type ' in text or len(text)>80 or words[0] not in ('click','rclick','tap','drag','scroll','hold','move'):
        return
    if ';' in text:
        return text
    if words[0] in ('click','rclick','move','drag'):
        try:
            return (words[0],*(round(float(x)/20) for x in words[1:]))
        except (ValueError,OverflowError):
            return
    return text


class Routes:
    def __init__(self):
        self.edges=deque(maxlen=160)

    def record(self,t,start,text,end,quiet):
        key=action_key(text)
        if key is not None:
            self.edges.append((t,start,text,end,quiet,key))

    def evidence(self,t,state):
        rows=[e for e in self.edges if 0<=t-e[0]<=75]
        still=Counter()
        back=Counter()
        left=Counter()
        names={}
        for i,(at,src,cmd,dst,quiet,key) in enumerate(rows):
            if src!=state:
                continue
            names[key]=cmd
            if src==dst:
                if quiet:
                    still[key]+=1
                continue
            path=rows[i+1:i+5]
            if any(e[3]==state and e[0]-at<=12 for e in path):
                back[key]+=1
            elif len(path)>=3 and path[2][0]-at<=15 and all(e[1]!=state and e[3]!=state for e in path[:3]):
                left[key]+=1
        repeats=[(k,n) for k,n in still.most_common() if n>=2 and n>left[k]]
        cycles=[(k,n) for k,n in back.most_common() if n>=2 and n>left[k]]
        departures=[(k,n) for k,n in left.most_common() if n>back[k]+still[k]]
        lines=[]
        for counts,label,limit in [(repeats,'almost no visual change',2),(cycles,'back within 4 inputs',1),
                                   (departures,'away for 3+ inputs',1)]:
            for key,n in counts[:limit]:
                lines.append(f'{names[key]} ({label}, {n}x)')
        if not lines:
            return
        return 'Earlier inputs on similar screens: '+' | '.join(lines)+'. Check progress in the HUD. Break pointless loops; repeat productive moves.'


class ActionMemory:
    def __init__(self):
        self.views=ViewIndex()
        self.routes=Routes()
        self.state=None
        self.entry=None
        self.pending=None
        self.bounds=None

    def see(self,now,small,bounds,entry,refused):
        if self.bounds!=bounds:
            self.__init__()
            self.bounds=bounds
        self.state=self.views.lookup(small)
        if self.pending:
            at,src,prior,command,delay=self.pending
            age=now-at
            if age>=delay+.39 or entry is not self.entry:
                if delay+.19<=age<=max(3.,delay+1.):
                    diff=np.abs(small-prior)
                    quiet=diff.mean()<.003 and (diff>.045).mean()<.004
                    self.routes.record(now,src,command,self.state,quiet)
                self.pending=None
        if entry is not self.entry:
            self.entry=entry
            if entry is not None and not refused:
                self.pending=(now,self.state,small,entry['cmd'],entry['commit'])


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.action_memory=ActionMemory()

    def _step(self,obs,tools):
        self.turn_events=[]
        self.last_refusal=_refusal(getattr(obs,'last_action',None))
        return super()._step(obs,tools)

    def _update_crop(self,frame,W,H):
        super()._update_crop(frame,W,H)
        self.action_memory.see(self.last_elapsed,self.prev_small,(W,H,self.fbox),self.run_entry,self.last_refusal)

    def _recall(self,t,role):
        m=self.action_memory
        note=m.routes.evidence(t,m.state)
        if note:
            self.turn_events.append(dict(kind='decision',source='memory-'+role))
        return note

    def _act_prompt(self,info,el,refused,skey):
        text=super()._act_prompt(info,el,refused,skey)
        note=self._recall(el,'actor')
        return text.replace('The screenshot is NOW.',note+'\nThe screenshot is NOW.') if note else text

    def _plan_request(self,info,el,refused):
        args=super()._plan_request(info,el,refused)
        note=self._recall(el,'planner')
        if note:
            args=args[:2]+(args[2]+'\n'+note,)+args[3:]
        return args


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
