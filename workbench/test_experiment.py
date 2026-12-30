import unittest

from . import build, offline, upstream, variant
from .protocol import reviewed_panel


@unittest.skipUnless(variant.PARTS == variant.SINGLE, 'Single-policy experiments only')
class Experiment(unittest.TestCase):
    def test_replay_source(self):
        result = offline.run()
        path = build.HERE / 'src/strategy.py'
        self.assertEqual(result['source_sha256'], {'strategy': build.sha(path.read_bytes())})
        self.assertFalse(result['model_inference'])
        self.assertEqual(result['replay']['traces'], result['legacy_regression']['replay']['traces'])

    @unittest.skipUnless(upstream.SOURCE.exists(), 'Needs pinned model source')
    def test_consistent_arms(self):
        info, panel, release, payload = build.assemble('smoke')
        self.assertEqual(panel.ACTIONS, {'decision'})
        self.assertEqual(set(info['sources']), {'strategy'})
        self.assertTrue(set(build.sources(release)).isdisjoint(variant.LEGACY))
        doc = build.render(info, payload, 'screen')
        self.assertEqual(reviewed_panel(doc, info).ACTIONS, panel.ACTIONS)
        bad = dict(info, sources={'strategy': 'a' * 64})
        with self.assertRaisesRegex(ValueError, 'source drift'):
            reviewed_panel(doc, bad)

    def policy(self):
        from types import SimpleNamespace
        class Agent(offline.RecordedAgent):
            def _new_game(self):
                super()._new_game()
                self.game_epoch=getattr(self,'game_epoch',0)+1
                self.frames=[]
            def _update_crop(self,frame,w,h):
                pass
            def _step(self,obs,tools):
                if getattr(obs,'reset',False):
                    self._new_game()
                self.mode=obs.mode
                self._update_crop(obs.pic,*obs.pic.size)
                self.frames.append((obs.elapsed_s,obs.pic.tobytes()))
                return self._send(obs.commands,*obs.pic.size,obs.elapsed_s,None),0.
        env=dict(vars(offline._candidate()[0]),QwenAgent=Agent)
        exec((build.HERE/'src/strategy.py').read_text(),env)
        policy=SimpleNamespace(**env)
        env['choice_sites']=lambda img:[(800,200,'box')]
        return policy

    def test_recognize(self):
        p=self.policy()
        for word in ('click a block','Tap a tile','Left Click to select a card.'):
            self.assertTrue(p.search_clicks({'controls':word}))
            for stop in (' hold',' steering',' aim',' release',' rapidly',' to shoot',' per second'):
                self.assertFalse(p.search_clicks({'controls':word+stop}))
        self.assertFalse(p.search_clicks(dict(controls='Click here',description='A rhythm game')))
        self.assertFalse(p.search_clicks({}))
        at=dict(op='click',xy=(300,200),b='left')
        self.assertEqual(p.one_target([at]),at['xy'])
        for seq in ([],[at,at],[dict(at,xy=None)],[dict(at,b='right')],[dict(at,op='move')]):
            self.assertIsNone(p.one_target(seq))

    def test_panel_row(self):
        p=self.policy()
        img=p.np.full((220,640,3),250,p.np.uint8)
        self.assertFalse(p.panel_marks(img))
        img[40:142,25:608]=145
        self.assertFalse(p.panel_marks(img))
        img[56:70,46:210:3]=10
        self.assertFalse(p.panel_marks(img))
        img[113:132,80:176:3]=16
        points=p.panel_marks(img)
        self.assertEqual(len(points),1)
        self.assertLess(abs(points[0][1]-126),4)
        self.assertEqual(points[0][2],122)
        self.assertEqual(points[0][3],'row')

    def test_landing(self):
        p=self.policy()
        f=48
        seen=dict(ok=True,tool='click',frame=f)
        held=dict(keys=[],buttons=['left'],pointer=[32,65])
        program=[dict(start_frame=f,end_frame=f+2,keys=[],buttons=['left'],x=32,y=65),
                 dict(start_frame=f+2,keys=[],buttons=[],x=None,y=None)]
        self.assertTrue(p.read_click(seen,f,held,.1,program))
        self.assertFalse(p.read_click(seen,f,held,.1,program[:1]))
        self.assertFalse(p.read_click(seen,f,dict(held,pointer=[65,32]),.1,program))
        self.assertFalse(p.read_click(seen,f,held,.1,[dict(program[0],y=64),program[1]]))

    def test_rectangles(self):
        p=self.policy()
        try:
            import cv2
        except (ImportError,OSError):
            self.skipTest('Optional OpenCV')
        p.single_site.__globals__['choice_sites']=p.choice_sites
        img=p.Image.new('RGB',(720,400),'black')
        c=p.Compiler(*img.size,None,None,None)
        for i in range(2):
            img.paste((190,110,80),(40+i*170,60,166+i*170,180))
        pt=img.copy()
        m=p.single_site(img,None,[(142,300)]*4,c)
        x,y=c.pix(m)
        self.assertLess(abs(x-272),2)
        self.assertLess(abs(y-120),2)
        self.assertIsNone(p.single_site(img,None,[(525,600)]*4,c))
        self.assertEqual(img.tobytes(),pt.tobytes())

    def issue(self,p,bot,n,ink=0,xy=(400,500),alter=None):
        from types import SimpleNamespace
        f=n*12
        pt=list(bot.issued[3]) if bot.issued else None
        img=p.Image.new('RGB',(420,320))
        if ink:
            img.paste((255,255,255),(24+ink*4,110,28+ink*4,115))
        o=SimpleNamespace(mode='act',elapsed_s=f/20,frame=f,pic=img,
            info=dict(controls='Click an object.'),commands=[dict(op='click',xy=xy,b='left')],
            held=dict(pointer=pt),last_action=dict(tool='click',frame=f,ok=True) if n>1 else {})
        if alter:
            alter(o)
        action,_=bot._step(o,[])
        self.assertIsNone(bot.trial_frame)
        self.assertIsNone(bot.trial_info)
        self.assertIsNone(bot.landing)
        return action.params

    def test_counter(self):
        p=self.policy()
        a=p.Image.new('RGB',(420,320))
        self.assertFalse(p.remote_ink(a,a,(20,40),None))
        for box,valid in (((32,32,35,36),True),((34,32,35,33),False),
                          ((45,31,132,60),False),((180,171,186,188),False),
                          ((0,0,12,10),False),((40,40,70,60),False)):
            b=a.copy()
            b.paste((205,205,200),box)
            self.assertEqual(p.remote_ink(a,b,(183,175),(20,20,381,310)),valid)
            self.assertFalse(p.remote_ink(b,a,(box[0],box[1]),None))
        self.assertFalse(p.remote_ink(a,b,(420,1),None))
        self.assertFalse(p.remote_ink(a,b.crop((0,0,220,64)),(10,10),None))

    def test_unique_only(self):
        p=self.policy()
        frame=p.Image.new('RGB',(420,320))
        c=p.Compiler(*frame.size,None,None,None)
        g=p.single_site.__globals__
        eligible=(800,200,'row')
        near=[(802,204,'box'),(401,503,'box'),(998,100,'box')]
        g['choice_sites']=lambda f:[eligible,*near]
        self.assertEqual(p.single_site(frame,None,[(400,500)]*4,c),eligible[:2])
        for options in ([],near[1:],[eligible,(100,100,'box')]):
            g['choice_sites']=lambda f:options
            self.assertIsNone(p.single_site(frame,None,[(400,500)]*4,c))
        g['choice_sites']=lambda f:[eligible]
        g['underlined_link']=lambda *args:True
        self.assertIsNone(p.single_site(frame,None,[(400,500)]*4,c))

    def test_capped_response(self):
        p=self.policy()
        bot=p.ExperimentQwen()
        normal=dict(x=168,y=160)
        other=dict(x=336,y=64)
        for i in range(1,13):
            ink=max(0,(i-4)//2)
            use=4<=i<=10 and i%2==0
            obs=self.issue(p,bot,i,ink)
            self.assertEqual(obs,other if use else normal)
            self.assertEqual(bot.turn_events,[dict(kind='decision',source='single-site',attempt=i//2-1)] if use else [])
        bot._new_game()
        self.assertEqual(len(bot.quiet_clicks),0)
        self.assertIsNone(bot.response)
        self.assertIsNone(bot.issued)
        self.assertLess(bot.last_try,0.)

    def test_exclude_interruptions(self):
        p=self.policy()
        for modify in (lambda o:o.last_action.update(ok=False),lambda o:o.last_action.update(frame=o.frame-1),
                       lambda o:o.last_action.update(notice='changed'),lambda o:o.last_action.update(replaced=True),
                       lambda o:o.last_action.update(error='refused'),lambda o:o.held.update(pointer=[0,0]),
                       lambda o:o.last_action.update(dropped=[{}]),lambda o:o.held.update(keys=['a']),
                       lambda o:o.info.update(controls='Hold to charge, click to fire.'),
                       lambda o:setattr(o,'elapsed_s',15.),lambda o:setattr(o,'mode','turn'),
                       lambda o:setattr(o,'reset',True),lambda o:setattr(o,'program_left_s',.1),
                       lambda o:o.info.update(remaining_s=.4)):
            for index in (4,5,6):
                bot=p.ExperimentQwen()
                for n in range(1,7):
                    self.issue(p,bot,n,int(n==6),alter=modify if index==n else None)
                    if n>=index:
                        self.assertFalse(bot.turn_events)

    def test_choose_different(self):
        p=self.policy()
        for detour in [3,4,5,6]:
            bot=p.ExperimentQwen()
            for n in range(1,7):
                self.issue(p,bot,n,int(n==6),xy=(425,500) if n==detour else (400,500))
                if n>=detour:
                    self.assertFalse(bot.turn_events)

    def test_no_change(self):
        p=self.policy()
        bot=p.ExperimentQwen()
        for n in range(1,9):
            self.issue(p,bot,n)
            self.assertEqual(bool(bot.turn_events),n==4)

    def test_reset_on_first_observation(self):
        p=self.policy()
        bot=p.ExperimentQwen()
        for n in range(1,5):
            self.issue(p,bot,n,alter=(lambda o:setattr(o,'reset',True)) if n==1 else None)
            self.assertEqual(bool(bot.turn_events),n==4)
