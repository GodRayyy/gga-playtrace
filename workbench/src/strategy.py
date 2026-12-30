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

def available_slot(now,until,started,last,count):
    return (count<3 and until is not None and now>=until and started is not None
            and now-started>=.8 and now-last>=1.2)


def ready_input(obs):
    last=obs.last_action or {}
    held=obs.held or {}
    return (last.get('ok',True) and not last.get('dropped') and not last.get('notice') and not last.get('error')
            and obs.program_left_s<=.001 and not held.get('keys') and not held.get('buttons'))


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.paced_turn=-1
        self.paced_plan=None
        self.paced_count=0
        self.paced_last=-100.
        self.paced_sent=[]
        self.paced_update=[]

    def _step(self,obs,tools):
        self.turn_events=[]
        result=super()._step(obs,tools)
        now=self.last_elapsed
        if self.mode!='turn-wait' or result[0].tool!='skip' or not ready_input(obs):
            return result
        if not self.pending_plan or self.pending_plan[0].done() or self.turn_ops:
            return result
        if self.paced_turn!=self.turn_moves:
            self.paced_turn=self.turn_moves
            self.paced_plan=self.plan_t
            self.paced_count=0
            self.paced_sent=[]
        if self.plan_t!=self.paced_plan or not (self.coach_reply_can_act or self.paced_sent):
            return result
        if not available_slot(now,self.turn_until,self.plan_t,self.paced_last,self.paced_count):
            return result
        self.paced_count+=1
        self.paced_last=now
        frame=Image.open(io.BytesIO(obs.image)).convert('RGB')
        key=_screen_key(self.prev_small)
        prompt=self._act_prompt(obs.info,now,'',key)
        prompt+=('\nA turn has settled. Continue the plan with ONE clearly useful click or drag. '
                 'Check the result of the last input first. Never click a link, quit, reset or skip a level. '
                 'If a move is unsafe or needs deeper reasoning, reply wait 200.')
        text=MANAGER.generate(SYSTEM_ACT,[self._view(frame)],prompt,'',32,'line')
        ops=parse_program(text)
        if len(ops)!=1 or ops[0]['op'] not in ('click','drag') or ops[0].get('b','left')!='left':
            return result
        w,h=obs.info['width'],obs.info['height']
        comp=Compiler(w,h,self.table,self.pointer,self.box)
        x,y=comp.pix(ops[0]['xy'])
        if min(x,y,w-1-x,h-1-y)<3 or underlined_link(frame,x,y):
            return result
        if ops[0]['op']=='click' and not self.table.has('click'):
            return result
        if ops[0]['op']=='drag' and not (self.table.has('sequence') or self.table.has('drag')):
            return result
        if any(k==key and abs(px-x)<=5 and abs(py-y)<=5 for k,px,py in self.paced_sent):
            return result
        if self.pending_plan[0].done():
            return result
        self.mode='paced'
        action=self._send(ops,w,h,now,key)
        if action.tool=='skip':
            return result
        self.coach_reply_can_act=False
        self.paced_sent.append((key,x,y))
        self.paced_update.append(fmt_program(ops))
        self.turn_t=now
        self.turn_until=now+self.lat_est+self.last_prog_s+.55
        self.turn_live=self.turn_live_prev=0.
        self.turn_events.append(dict(kind='decision',source='paced',move=self.turn_moves,attempt=self.paced_count))
        return action,0.

    def _plan_request(self,info,el,refused):
        request=super()._plan_request(info,el,refused)
        if not self.paced_update:
            return request
        note=('The fast player continued during your last analysis with '+', '.join(self.paced_update[-3:])+
              '. Your previous proposed move was not applied. Inspect the current position before choosing a new move.')
        self.paced_update=[]
        text=re.sub(r'MODE turns: only your ACT lines play [^\n]*',lambda m:note,request[2])
        if note not in text:
            text+='\n'+note
        return (*request[:2],text,*request[3:])


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
