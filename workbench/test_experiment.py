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
        from unittest.mock import Mock
        from types import SimpleNamespace
        class Agent(offline.RecordedAgent):
            def _new_game(self):
                super()._new_game()
                self.game_epoch=getattr(self,'game_epoch',0)+1
            def _update_crop(self,frame,w,h):
                pass
            def _step(self,obs,tools):
                if getattr(obs,'reset',False):
                    self._new_game()
                self.mode=obs.mode
                self.prev_small=obs.sample
                self._update_crop(obs.pic,*obs.pic.size)
                return self._send(obs.commands,*obs.pic.size,obs.elapsed_s,None),0.
            def _brief(self,info):
                return str(info.get('controls'))
            def _time(self,info,el):
                return str(el)
            def _view(self,frame):
                return frame
        manager=Mock()
        manager.generate.return_value='A'
        env=dict(vars(offline._candidate()[0]),QwenAgent=Agent,MANAGER=manager)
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

    def test_marks(self):
        p=self.policy()
        from unittest.mock import patch
        from PIL import Image
        pic=Image.new('RGB',(420,320),'gray')
        crop=(110,50,390,235)
        c=p.Compiler(*pic.size,None,None,crop)
        calls=[]
        def check(frame,x,y):
            self.assertIs(frame,pic)
            calls.append((x,y))
            return (x,y)==c.pix((830,530))
        sites=[(15,42,'row'),(441,505,'box'),(420,300,'box'),(640,722,'box'),
               (641,744,'box'),(830,530,'box'),(800,984,'box')]
        with patch.dict(p.mark_picture.__globals__,choice_sites=lambda img:sites,underlined_link=check):
            stamped,options=p.mark_picture(pic,crop,[(393,501)]*4,c)
        self.assertEqual(stamped.size,(280,185))
        self.assertNotEqual(stamped.tobytes(),pic.crop(crop).tobytes())
        self.assertEqual(pic.getextrema(),((128,128),)*3)
        self.assertEqual(options,{'A':(420,300),'B':(640,722)})
        self.assertEqual(calls,[c.pix(pt)for pt in [(420,300),(640,722),(830,530)]])
        self.assertEqual(p.read_choice(' A\n',options),(420,300))
        self.assertEqual(p.read_choice('B',options),(640,722))
        for word in ('','X','B A','A\nX','Z','C',None,2,'ā','b',"B!",'AB','click 420 300'):
            self.assertIsNone(p.read_choice(word,options))

    def test_no_mark(self):
        p=self.policy()
        bot=p.ExperimentQwen()
        bot._other_click.__globals__['choice_sites']=lambda img:[]
        for i in range(1,5):
            result=self.issue(p,bot,i)
        self.assertEqual(result,dict(x=168,y=160))
        self.assertEqual(bot.turn_events[0]['outcome'],'empty')
        p.MANAGER.generate.assert_not_called()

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

    def test_rectangles(self):
        p=self.policy()
        try:
            import cv2
        except (ImportError,OSError):
            self.skipTest('Optional OpenCV')
        im=p.Image.new('RGB',(720,400),'black')
        for i in range(4):
            im.paste((190,110,80),(40+i*170,60,166+i*170,180))
        pt=im.copy()
        p.mark_picture.__globals__['choice_sites']=p.choice_sites
        candidates=p.choice_sites(im)
        options=p.mark_picture(im,None,[(142,300)]*4,p.Compiler(*im.size,None,None,None))[1]
        self.assertEqual(len(options),3)
        for n,xy in enumerate(options.values(),1):
            self.assertLess(abs(xy[0]*719/999-102-170*n),2)
            self.assertLess(abs(xy[1]*399/999-120),2)
        self.assertEqual(im.tobytes(),pt.tobytes())
        self.assertEqual(candidates,p.choice_sites(pt))

    def issue(self,p,bot,n,brightness=0,pt=(400,500),mode='act',alter=None):
        from types import SimpleNamespace
        f=n*12
        obs=SimpleNamespace(mode=mode,elapsed_s=f/20,frame=f,pic=p.Image.new('RGB',(420,320)),
            info=dict(controls='Click an object.'),commands=[dict(op='click',xy=pt,b='left')],
            sample=p.np.full((20,40),brightness,dtype=p.np.float32),
            last_action=dict(tool='click',frame=f,ok=True)if n>1 else {})
        if alter:
            alter(obs)
        out,_=bot._step(obs,[])
        self.assertIsNone(bot.choice_frame)
        self.assertIsNone(bot.choice_info)
        return out.params

    def test_three_confirmed_before_intervention(self):
        p=self.policy()
        bot=p.ExperimentQwen()
        for n in range(1,4):
            self.assertEqual(self.issue(p,bot,n),dict(x=168,y=160))
        p.MANAGER.generate.assert_not_called()
        self.assertEqual(self.issue(p,bot,4),dict(x=336,y=64))
        self.assertEqual(len(bot.turn_events),1)
        evt,=bot.turn_events
        self.assertEqual((evt['state'],evt['outcome']),('quiet','switch'))
        for n in range(5,9):
            self.issue(p,bot,n)
        self.assertEqual(p.MANAGER.generate.call_count,1)
        bot._new_game()
        self.assertFalse(bot.selections)
        self.assertIsNone(bot.last_choice)
        self.assertLess(bot.checked_at,0.)

    def test_cycle(self):
        for values,state in [([1,0,1,0],'cycle'),([1,0,.4,.7,0],'cycle3')]:
            p=self.policy()
            bot=p.ExperimentQwen()
            for n,value in enumerate(values,1):
                self.issue(p,bot,n,value)
            self.assertEqual(bot.turn_events[0]['state'],state)
            self.assertEqual(p.MANAGER.generate.call_count,1)

    def test_no_switch(self):
        for alter in (lambda o:o.last_action.update(dropped=['reload']),lambda o:o.last_action.update(ok=False),
                      lambda o:o.last_action.update(frame=9),lambda o:o.last_action.update(error='refused'),
                      lambda o:o.info.update(controls='Hold to charge and click'),
                      lambda o:setattr(o,'program_left_s',.12),lambda o:setattr(o,'mode','turn'),
                      lambda o:setattr(o,'held',{'keys':['k']}),lambda o:o.commands[0].update(xy=(425,500))):
            p=self.policy()
            bot=p.ExperimentQwen()
            for n in range(1,5):
                self.issue(p,bot,n,alter=alter if n==3 else None)
            p.MANAGER.generate.assert_not_called()

    def test_decline_and_failure(self):
        for outcome in ('X','A B','B','KEEP','click 400 515','tap Enter','invalid',ValueError('test')):
            p=self.policy()
            bot=p.ExperimentQwen()
            if isinstance(outcome,Exception):
                p.MANAGER.generate.side_effect=outcome
            else:
                p.MANAGER.generate.return_value=outcome
            for n in range(1,5):
                result=self.issue(p,bot,n)
            self.assertEqual(result,dict(x=168,y=160))
            self.assertEqual(bot.turn_events[0]['outcome'],'error' if isinstance(outcome,Exception) else 'keep')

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

    def test_initial_change(self):
        p=self.policy()
        bot=p.ExperimentQwen()
        for n,value in enumerate((.55,.3,.3,.3),1):
            self.issue(p,bot,n,value)
        p.MANAGER.generate.assert_not_called()
        self.issue(p,bot,5,.3)
        self.assertEqual(bot.turn_events[0]['state'],'quiet')
        for n in range(1,9):
            self.issue(p,bot,n+5,.3+n*.001)
        self.assertEqual(p.MANAGER.generate.call_count,1)

    def test_first_observation_restarts_game(self):
        p=self.policy()
        bot=p.ExperimentQwen()
        reset=lambda o:setattr(o,'reset',True)
        for i in range(1,5):
            self.issue(p,bot,i,alter=reset if i==1 else None)
        self.assertEqual(p.MANAGER.generate.call_count,1)
        self.assertEqual(bot.turn_events[0]['state'],'quiet')
        self.issue(p,bot,5,alter=reset)
        self.assertFalse(bot.selections)
        self.assertEqual(bot.last_choice[0],3.)
        self.assertIsNone(bot.choice_info)
