import numpy as np
from PIL import ImageDraw


def echo_point(tool,params):
    if tool!='click' or params.get('button','left')!='left':
        return
    x,y=params.get('x'),params.get('y')
    if type(x) is int and type(y) is int and min(x,y)>=0:
        return x,y


def echo_position(point,bounds,size):
    x,y=point
    left,top,right,bottom=bounds
    w,h=size
    if not (left<=x<right and top<=y<bottom and w>=80 and h>=60):
        return
    x=(x-left)/max(1,right-left-1)
    y=(y-top)/max(1,bottom-top-1)
    return (round(x*(w-1)),round(y*(h-1))),(round(x*999),round(y*999))


def echo_visible(before,now,age):
    if not 0<=age<=3.0 or before is None or now is None or before.shape!=now.shape:
        return False
    delta=np.abs(before-now)
    return bool(delta.mean()<=.038 and (delta>.12).mean()<=.11)


def draw_echo(im,point):
    x,y=point
    scale=max(1,min(2,round(min(im.size)/480)))
    space=5*scale
    d=ImageDraw.Draw(im)
    for dx,dy in ((0,1),(0,-1),(1,0),(-1,0)):
        a=x+dx*space,y+dy*space
        b=x+dx*space*2,y+dy*space*2
        d.line((a,b),fill=(10,16,28),width=scale+4)
        d.line((a,b),fill=(0,255,238),width=scale+2)


class ExperimentQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.turn_events=[]
        self.echo=None
        self.echo_image=None
        self.echo_now=None

    def _step(self,obs,tools):
        self.turn_events=[]
        self.echo_image=self.echo_now=None
        result=getattr(obs,'last_action',None) or {}
        if self.echo:
            if result.get('ok') is not True or result.get('dropped') or result.get('error'):
                self.echo=None
            elif self.echo['applied'] is None:
                self.echo['applied']=float(obs.elapsed_s)
        try:
            return super()._step(obs,tools)
        finally:
            self.echo_image=self.echo_now=None

    def _send(self,ops,W,H,el,skey):
        reply=super()._send(ops,W,H,el,skey)
        point=echo_point(reply.tool,reply.params or {})
        if reply.tool!='skip':
            self.echo=None
        if point is not None and self.mode in ('act','turn'):
            self.echo=dict(point=point,bounds=self.box or (0,0,W,H),size=(W,H),
                           crop=self.fbox,scene=self.prev_small,applied=None)
        return reply

    def _view(self,frame):
        im=super()._view(frame)
        self.echo_image=im
        return im

    def _plan_images(self,el):
        images=super()._plan_images(el)
        self.echo_now=images[-1][1]
        return images

    def _annotate(self,im,info,el,role):
        e=self.echo
        if not e or im is None or e['applied'] is None or (self.ctl and self.ctl.on):
            return ''
        age=el-e['applied']
        if (self.fbox!=e['crop'] or e['size']!=(info.get('width'),info.get('height'))
                or not echo_visible(e['scene'],self.prev_small,age)):
            self.echo=None
            return ''
        target=echo_position(e['point'],e['bounds'],im.size)
        if target is None:
            return ''
        pixels,(x,y)=target
        draw_echo(im,pixels)
        self.turn_events.append(dict(kind='decision',source='click-echo',role=role,age=round(age,2)))
        timing='Its effect may only appear next frame.' if age<.18 else f'It was applied {age:.1f}s ago.'
        return (f'The cyan crosshair on NOW marks your last click ({x}, {y}). {timing} '
                'Compare it to the intended target and correct any miss.')

    def _act_prompt(self,info,el,refused,skey):
        text=super()._act_prompt(info,el,refused,skey)
        note=self._annotate(self.echo_image,info,el,'actor')
        return text.replace('The screenshot is NOW.',note+'\nThe screenshot is NOW.') if note else text

    def _plan_request(self,info,el,refused):
        args=super()._plan_request(info,el,refused)
        note=self._annotate(self.echo_now,info,el,'coach')
        return (*args[:2],args[2]+'\n'+note,*args[3:]) if note else args


class ExperimentAgent(Dispatch):
    def __init__(self):
        starter=OpeningStart()
        starter.gemma=ExperimentQwen()
        super().__init__(fallback=starter)
