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

    def make(self):
        import io
        from types import SimpleNamespace
        from PIL import Image
        class Stub(offline.RecordedAgent):
            def _new_game(self):
                super()._new_game()
                self.plan_t=None
                self.frames=[]
                self.recorded=[]
                self.mode=''
            def _view(self,frame):
                return frame.copy()
            def _plan_images(self,el):
                picks=[x for x in self.frames[:-1] if x[0]<=el-2.4]
                return [(t,self._view(Image.open(io.BytesIO(b))))for t,b in picks[-1:]+self.frames[-1:]]
            def _plan_request(self,info,el,refused):
                imgs=[im for _,im in self._plan_images(el)]
                return ('system',imgs,'game','','limit','plan',None,'memory')
            def _step(self,o,tools):
                if o.reset:self._new_game()
                self.frames.append((o.elapsed_s,o.image))
                if o.plan:
                    self.recorded.append(self._plan_request(o.info,o.elapsed_s,o.refused))
                    self.plan_t=o.elapsed_s
                self.mode=o.mode
                return offline.Action(o.tool),.1
        env=dict(vars(offline._candidate()[0]),QwenAgent=Stub)
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return SimpleNamespace(**env)

    def step(self,bot,t,tool='skip',mode='turn-wait',plan=False,reset=False,refused='',controls='Click a tile.',bad=None,shade=None):
        from types import SimpleNamespace
        import io
        from PIL import Image
        f=round(t*20)
        seen={} if not bot.sent else dict(tool=bot.sent[0],frame=f,ok=True)
        if bad:seen.update(bad)
        b=io.BytesIO()
        Image.new('RGB',(40,35),(shade if shade is not None else f,0,0)).save(b,'PNG')
        obs=SimpleNamespace(elapsed_s=t,frame=f,info=dict(controls=controls),reset=reset,
                 image=b.getvalue(),last_action=seen,mode=mode,plan=plan,tool=tool,refused=refused)
        act,pad=bot._step(obs,[])
        self.assertEqual((act.tool,pad),(tool,.1))
        self.assertIsNone(bot.applied)
        self.assertIsNone(bot.frame_note)
        self.assertTrue(len(bot.turn_events)<=1)

    def test_valid(self):
        p=self.make()
        for frame in (True,'3',3.,-1,0,None):
            self.assertFalse(p.valid_frame(dict(ok=True,frame=frame),frame))
        for corrupt in ('dropped','replaced','notice','error'):
            self.assertFalse(p.valid_frame(dict(ok=True,frame=3,**{corrupt:1}),3))
        self.assertTrue(p.valid_frame({'frame':8,'ok':True},8))
        self.assertFalse(p.valid_frame({'frame':8,'ok':True},4))
        self.assertFalse(p.valid_frame({'frame':8,'ok':1},8))

    def test_control(self):
        p=self.make()
        for tool in ('click','drag','sequence'):
            self.assertTrue(p.landing_frame('turn',tool,''))
        self.assertTrue(p.landing_frame('act','click','Left click.'))
        for words in ('hold and click','aim with taps','steer with a click','','release then tap'):
            self.assertFalse(p.landing_frame('act','click',words))
        self.assertFalse(p.landing_frame('act','drag','click'))
        self.assertFalse(p.landing_frame('ctl','click','click'))

    def test_timing(self):
        p=self.make()
        b=p.ExperimentQwen()
        self.step(b,.2,plan=True)
        self.step(b,2.,'sequence','turn')
        self.step(b,2.2)
        self.step(b,2.4)
        self.step(b,3.6,plan=True)
        self.assertEqual(b.turn_events,[dict(kind='decision',source='action-frame',mode='turn',age_ms=1400)])
        msg=b.recorded[-1]
        self.assertEqual(msg[0],'system')
        self.assertIn('sequence',msg[2])
        self.assertIn('1.4s',msg[2])
        self.assertEqual(msg[3:],('','limit','plan',None,'memory'))
        self.assertEqual([im.getpixel((0,0))[0]for im in msg[1]],[44,72])
        self.step(b,4.,plan=True)
        self.assertFalse(b.turn_events)
        self.assertEqual(b.recorded[-1][2],'game')

    def test_latest_visible(self):
        p=self.make()
        b=p.ExperimentQwen()
        self.step(b,.2)
        self.step(b,2.,'click','act')
        self.step(b,2.6,'click','act')
        self.step(b,3.2,'click','act',plan=True)
        self.assertEqual(b.turn_events[0]['mode'],'act')
        self.assertEqual([im.getpixel((0,0))[0]for im in b.recorded[-1][1]],[52,64])
        self.assertEqual(b.landing,(3.2,'act','click'))

    def test_drop(self):
        for opt in [dict(bad=dict(ok=False)),dict(bad=dict(frame=48)),dict(bad={'tool':'drag'}),
                    dict(bad={'notice':'late'}),dict(bad=dict(dropped=['relaunch'])),
                    dict(reset=True),dict(controls='Right click to aim.')]:
            p=self.make()
            b=p.ExperimentQwen()
            self.step(b,.2)
            self.step(b,1.2,'click','act')
            self.step(b,1.8,**opt)
            self.step(b,3.2,plan=True)
            self.assertFalse(b.turn_events)
            self.assertEqual(b.recorded[-1][2],'game')

    def test_on_receipt(self):
        p=self.make()
        b=p.ExperimentQwen()
        self.step(b,.2)
        self.step(b,2.6,'drag','turn')
        self.step(b,3.2,plan=True)
        self.assertFalse(b.turn_events)
        self.assertEqual([im.getpixel((0,0))[0]for im in b.recorded[-1][1]],[4,64])

    def test_frame_checks(self):
        p=self.make()
        imgs=[(0,None),(1,None),(5,None)]
        frames=[(0,b'a'),(1,b'b'),(2,b'b'),(4,b'c'),(5,b'd')]
        for t in (0,1,2,3,5,None):
            self.assertIsNone(p.align_images(imgs,frames,t,5))
        self.assertIsNone(p.align_images(imgs,frames,4,6))
        self.assertIsNone(p.align_images(imgs[-1:],frames,4,5))
        self.assertEqual(p.align_images(imgs,frames,4,5),b'c')
