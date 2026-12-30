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

    def ns(self):
        env=vars(offline._candidate()[0]).copy()
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return env

    def test_pointer_controls(self):
        allowed=self.ns()['pointer_game']
        for text in ['Aim with the mouse.', 'Use the mouse to aim and fire.',
                     'Left click shoots at the target.', 'Click to shoot.', 'Fire with the left mouse button.']:
            self.assertTrue(allowed(dict(controls=text)),text)
        for text in ['Click a tile to light a fire.', 'Click to start. Space shoots.',
                     'Aim with the mouse, release to shoot.', 'Hold to charge. Click to shoot.',
                     'Click to play. Arrow keys steer. Z fires.', 'Click to purchase ammunition.']:
            self.assertFalse(allowed(dict(controls=text)),text)

    def test_recent_motion(self):
        from .candidate_checks import moving_frames
        predict=self.ns()['intercept']
        for delay in [.2,.4]:
            shots=moving_frames(2,-1,noise=5)
            self.assertEqual(predict(shots,192,128,delay,(384,256)),
                             (192+round(40*delay),128-round(20*delay)))
            self.assertIsNone(predict(moving_frames(2,0,True),192,128,delay,(384,256)))
            shots[-2]=(shots[-2][0],moving_frames(-2,1,noise=3)[-2][1])
            self.assertIsNone(predict(shots,192,128,delay,(384,256)))

    def test_reject_unusable_frames(self):
        from .candidate_checks import moving_frames
        predict=self.ns()['intercept']
        s=moving_frames(1,1)
        for frames in [[],s[1:],s[:-1]+s[-2:-1],s[:-1]+[(.6,b'bad')],[(.3,b'')]*4]:
            self.assertIsNone(predict(frames,192,128,.2,(384,256)))
        self.assertIsNone(predict(s,192,128,.2,(386,256)))
        self.assertIsNone(predict(s,1,4,.2,(384,256)))
        self.assertIsNone(predict(s,192,128,1.,(384,256)))

    def test_commands(self):
        allow=self.ns()['aiming_action']
        p=(230,400)
        good=dict(op='click',b='left',xy=p)
        self.assertTrue(allow([good]))
        self.assertTrue(allow([dict(op='hold',buttons=['left'],keys=['w'],xy=p)]))
        self.assertTrue(allow([dict(op='move',ms=0,xy=p)]))
        for ops in [[],[good,good],[dict(good,b='right')],[dict(op='drag',xy=p)],
                    [dict(op='hold',keys=['w'])],[dict(op='move',xy=p,ms=30)]]:
            self.assertFalse(allow(ops))

    def test_coordinates_and_time(self):
        grid=self.ns()['action_grid']
        self.assertEqual(grid((89,139),(10,20,90,140)),(999,999))
        self.assertEqual(grid((10,20),(10,20,90,140)),(0,0))
        self.assertIsNone(grid((90,20),(10,20,90,140)))
        slot=self.ns()['slot']
        self.assertAlmostEqual(slot(.04,0),.2)
        self.assertAlmostEqual(slot(.14,.25),.4)
        self.assertAlmostEqual(slot(.41,.25),.6)

    def test_actor_only(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        env=self.ns()
        env['time']=SimpleNamespace(perf_counter=lambda:1.03)
        env['intercept']=Mock(return_value=(40,55))
        agent=env['ExperimentQwen']()
        agent.pointer_start=1.
        agent.fast_frames=[(0,b'')]*4
        ops=[dict(op='click',b='left',xy=(500,500))]
        for mode,pad in [('ctl',.25),('turn',.25),('act',0.),('repeat',.3)]:
            agent.mode=mode
            env['T']=lambda key:pad
            action=agent._send(ops,1000,1000,0.,None)
            self.assertEqual(action.params,dict(x=500,y=500))
            self.assertFalse(agent.turn_events)
        env['intercept'].assert_not_called()
        agent.mode='act'
        env['T']=lambda key:.25
        action=agent._send(ops,1000,1000,0.,None)
        self.assertEqual(action.params,dict(x=40,y=55))
        self.assertEqual(ops[0]['xy'],(500,500))
        self.assertEqual(agent.turn_events,[dict(kind='decision',source='pointer-act',delay_ms=400)])

    def test_piece_trajectory(self):
        from .candidate_checks import solid_motion
        try:
            import cv2
        except (ImportError,OSError):
            self.skipTest('Requires OpenCV')
        predict=self.ns()['colored_lead']
        for dx,dy in [(2,0),(0,-3),(2,-1),(-1,2)]:
            seq=solid_motion(dx,dy,noise=5)
            for t in (.4,.6):
                answer=predict(seq,260,172,t,(520,360))
                self.assertIsNotNone(answer)
                for actual,start,v in zip(answer,(260,172),(dx,dy)):
                    self.assertAlmostEqual(actual,start+v*20*t*.9,delta=3.)
        steady=solid_motion(0,0)
        self.assertIsNone(predict(steady,260,172,.4,(520,360)))

    def test_piece_uncertainty(self):
        from .candidate_checks import solid_motion
        predict=self.ns()['colored_lead']
        seq=solid_motion(2,0)
        for states in [[],seq[:3],seq[:3]+[(.6,b'bad')],seq[:3]+[seq[2]],solid_motion(0,0,
                       offsets=[(252,172),(258,172),(265,172),(260,172)])]:
            self.assertIsNone(predict(states,260,172,.4,(520,360)))
        for x,y,dt in [(1,30,.4),(260,172,1.2),(39,85,.4)]:
            self.assertIsNone(predict(seq,x,y,dt,(520,360)))

    def test_piece_latency(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        env=self.ns()
        env['T']=lambda key:.25
        env['colored_lead']=Mock(return_value=(415,480))
        env['intercept']=Mock(return_value=(290,360))
        bot=env['ExperimentQwen']()
        bot.fast_frames=[(0,b'')]*4
        bot.pointer_start=1.
        bot.mode='act'
        ops=[dict(op='click',b='left',xy=(500,500))]
        env['time']=SimpleNamespace(perf_counter=Mock(side_effect=[1.29,1.31,1.36,1.42]))
        landed=bot._send(ops,1000,1000,0.,None)
        self.assertEqual(landed.params,dict(x=415,y=480))
        self.assertEqual(bot.turn_events,[dict(kind='decision',source='piece-act',delay_ms=400)])
        bot.turn_events=[]
        late=bot._send(ops,1000,1000,0.,None)
        self.assertEqual(late.params,dict(x=500,y=500))
        self.assertFalse(bot.turn_events)
        env['intercept'].assert_not_called()
        self.assertEqual(ops[0]['xy'],(500,500))
