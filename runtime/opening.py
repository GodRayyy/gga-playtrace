from o1_actions import Option as MenuOption

def menu_targets(jpeg):
    im=Image.open(io.BytesIO(jpeg))
    im.draft('RGB',(320,240))
    im=im.convert('RGB')
    im.thumbnail((288,216))
    a=np.asarray(im,dtype=np.int16)
    h,w=a.shape[:2]
    edges=np.concatenate([a[0],a[-1],a[:,0],a[:,-1]])
    bg=np.median(edges,axis=0)
    if np.mean(np.max(np.abs(edges-bg),axis=1)>50)>.22:
        return []
    ink=np.max(np.abs(a-bg),axis=2)>65
    share=ink.mean()
    if not .001<share<.54:
        return []
    found=[]
    for y,x in zip(*np.nonzero(ink)):
        if not ink[y,x]:
            continue
        x,y=int(x),int(y)
        stack=[(x,y)]
        ink[y,x]=False
        lo=hi=x
        top=bottom=y
        n=0
        while stack:
            u,v=stack.pop()
            n+=1
            lo=min(lo,u)
            hi=max(hi,u)
            top=min(top,v)
            bottom=max(bottom,v)
            for i,j in ((u-1,v),(u+1,v),(u,v-1),(u,v+1)):
                if 0<=i<w and 0<=j<h and ink[j,i]:
                    ink[j,i]=False
                    stack.append((i,j))
        dx,dy=hi-lo+1,bottom-top+1
        if not max(5,w*.022)<=dx<=w*.45 or not max(4,h*.022)<=dy<=h*.26:
            continue
        density=n/(dx*dy)
        if .8<=dx/dy<=7 and density>=.54:
            found.append(((lo+hi+1)/2,(top+bottom+1)/2,dx,dy,density))
    if len(found)>24:
        return []
    ranked=[]
    for x,y,dx,dy,fill in found:
        peers=sum(1 for u,v,b,c,_ in found if .8<=b/dx<=1.25 and .8<=c/dy<=1.25 and (abs(x-u)<dx*.22 or abs(y-v)<dy*.22))-1
        if peers<1 and not (dx/dy>1.7 and dx>.08*w and fill>.72 and abs(x/w-.5)<.24):
            continue
        if peers>6:
            continue
        ranked.append((-min(peers,3),round(y/h,2),x/w,(x/w,y/h)))
    return [t[-1] for t in sorted(ranked)[:2]]

class OpeningStart(StartStepAgent):
    def _new_game(self,info):
        super()._new_game(info)
        controls=str((info or {}).get('controls','')).lower()
        self.route='original'
        self.targets_open=None
        self.tries_open=0
        self.stop_open=None
        self.last_probe=None
        self.probe_scene=None
        if re.search(r'\b(click|mouse|drag|touch|tap)\b',controls):
            start=r'\b(start|begin|play|continue|select a level)\b'
            cues=[s for s in re.split(r'[.;\n]',controls) if re.search(start,s)]
            if any(re.search(r'\b(press|key|enter|space|keyboard)\b',c) for c in cues):
                return
            if any(re.search(r'\b(click|touch|mouse|tap)\b',c) for c in cues):
                self.route='visual'
            elif not cues and not re.search(r'\b(press|hit) (?:any|enter|space)\b',controls):
                self.route='direct'

    def _menu_state(self,obs,scene):
        super()._menu_state(obs,scene)
        if self.route=='original' or obs.elapsed_s>PROBE_OPEN_S:
            return
        if self.stop_open is not None:
            self.on_menu=False
            return
        if not self.on_menu:
            self.stop_open='scene-changed' if self.tries_open else 'no-menu'
            return
        if self.route=='direct':
            self.stop_open='no-start-cue'
        elif self.tries_open and scene.distance(self.probe_scene)>.08:
            self.stop_open='scene-changed'
        elif self.last_probe is not None and obs.elapsed_s-self.last_probe<.4-1e-6:
            return
        else:
            if self.targets_open is None:
                self.targets_open=menu_targets(obs.image)
            if self.tries_open>=len(self.targets_open):
                self.stop_open='no-change' if self.tries_open else 'no-target'
            elif obs.elapsed_s-self.menu_since>=1.6:
                self.stop_open='opening-budget'
        if self.stop_open is not None:
            self.on_menu=False

    def _start_candidate(self,obs):
        if self.route=='original' or obs.elapsed_s>PROBE_OPEN_S:
            return super()._start_candidate(obs)
        if self.steps%2 or self.last_probe is not None and obs.elapsed_s-self.last_probe<.4-1e-6:
            return None
        if self.targets_open is None or self.tries_open>=len(self.targets_open):
            return None
        target=self.targets_open[self.tries_open]
        self.tries_open+=1
        self.last_probe=obs.elapsed_s
        self.probe_scene=self.last_scene
        self.last_candidate=MenuOption(f'visual {self.tries_open}','starter_click',target=target)
        return self.last_candidate

class OpeningAgent(Dispatch):
    def __init__(self):
        super().__init__(fallback=OpeningStart())
