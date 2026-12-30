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
        env=vars(offline._candidate()[0]).copy()
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return SimpleNamespace(**env)

    def test_control_type(self):
        policy=self.policy()
        self.assertTrue(policy.discrete_pointer('Tap on each light.'))
        self.assertTrue(policy.discrete_pointer('Drag items or click a button.'))
        for text in ('Hold the button to act.','Click start, then hold the button and release.',
                     'Click and keep the button held.','Aim with the mouse and click.',
                     'Steer with the mouse. Click to accelerate.',None,'Keys only.'):
            self.assertFalse(policy.discrete_pointer(text))

    def test_input_receipt(self):
        check=self.policy().read_click
        ok=dict(ok=True,frame=40,tool='click')
        self.assertTrue(check(ok,40,{},0))
        for part in [dict(ok=False),dict(frame=44),dict(tool='sequence'),dict(error='error'),
                     dict(replaced={'tool':'hold'}),dict(notice='late'),dict(dropped=[{'code':'reload'}])]:
            self.assertFalse(check({**ok,**part},40,{},0))
        self.assertFalse(check(ok,40,{},.1))
        for part in [dict(buttons=['left']),dict(keys=['KeyA'])]:
            self.assertFalse(check(ok,40,part,0))
        for frame in [None,-1,False,40.]:
            self.assertFalse(check(dict(ok,frame=frame),frame,{},0))

    def test_unchanged_surface_and_crop(self):
        check=self.policy().feedback_window
        old=.2,b'earlier',None,'click 10 200'
        new=.8,b'next',None,'click 50 200'
        self.assertEqual(check(old,new,.8,None,b'next')[1:],(b'earlier',old[-1],new[-1]))
        self.assertIsNone(check(old,new,.8,None,b'earlier'))
        self.assertIsNone(check(old,new,.8,(1,0,100,300),b'next'))
        self.assertIsNone(check(old,new,.9,None,b'next'))
        self.assertIsNone(check(old,(.8,b'next',None,'tap Q'),.8,None,b'next'))

    def test_actor_coordinates_and_modes(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        ns=self.policy()
        data=ns.io.BytesIO()
        ns.Image.new('RGB',(800,400),'red').save(data,'JPEG')
        box=0,0,700,350
        old=.2,data.getvalue(),box,'click 10 200'
        new=.8,b'now',box,'click 50 200'
        player=SimpleNamespace(frames=[(.8,b'now')],fbox=box,pair=(old,new),turn_events=[])
        manager=Mock()
        mgr=ns.ClickPairActor(manager,player)
        latest=ns.Image.new('RGB',(650,310),'white')
        for mode in ('plan','direct','line'):
            ret=mgr.generate('task',[latest],'test','',56,mode)
            self.assertIs(ret,manager.generate.return_value)
            args=manager.generate.call_args.args
            self.assertIs(args[1][-1],latest)
            self.assertEqual(args[3:],('',56,mode))
            if mode=='line':
                self.assertEqual(args[1][0].size,(448,224))
                self.assertEqual(args[1][0].mode,'RGB')
                self.assertEqual(len(player.turn_events),1)
                self.assertEqual(player.turn_events[0]['age_ms'],600)
                self.assertIn(old[3],args[2])
                self.assertIn(new[3],args[2])
            else:
                self.assertFalse(player.turn_events)
                self.assertEqual(args[2],'test')
                self.assertEqual(len(args[1]),1)

    def test_clear_between_games(self):
        agent=self.policy().ExperimentQwen()
        agent.first_click=agent.pending_click=agent.pair=True
        agent._new_game()
        self.assertFalse(agent.pair or agent.pending_click or agent.first_click)

    def test_click_at_its_application_frame(self):
        check=self.policy().read_click
        receipt=dict(frame=64,ok=True,tool='click')
        held=dict(keys=[],buttons=['left'],pointer=[31,37])
        down=dict(keys=[],buttons=['left'],x=31,y=37,start_frame=64,end_frame=66)
        up=dict(keys=[],buttons=[],x=None,y=None,start_frame=66,end_frame=266)
        steps=[down,up]
        self.assertTrue(check(receipt,64,held,.1,steps))
        for patched in (dict(dropped=[dict(code='input_failed')]),dict(ok=False),dict(frame=65),dict(frame=64.),
                        dict(tool='sequence'),dict(notice='late'),dict(replaced={'tool':'click'}),dict(error='failed')):
            self.assertFalse(check({**receipt,**patched},64,held,.1,steps))
        for change in (dict(buttons=['left','right']),dict(keys=['Space']),dict(pointer=[32,37]),dict(buttons=[])):
            self.assertFalse(check(receipt,64,{**held,**change},.1,steps))
        for changed in (dict(end_frame=67),dict(x=37),dict(y=-37),dict(buttons=['middle']),
                        dict(keys=['w']),dict(start_frame=60)):
            self.assertFalse(check(receipt,64,held,.1,[{**down,**changed},up]))
        for changed in (dict(start_frame=71),dict(buttons=['left']),dict(x=2),dict(keys=['Space'])):
            self.assertFalse(check(receipt,64,held,.1,[down,{**up,**changed}]))
        for duration in (-.1,0,.05,.2,.5,None):
            self.assertFalse(check(receipt,64,held,duration,steps))
        for incomplete in ([],None,[down],[None,up],[down,up,down]):
            self.assertFalse(check(receipt,64,held,.1,incomplete))
