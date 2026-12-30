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
        env.update(BIG_CHANGE=.22,FROZEN_EPS=.004)
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return env

    def test_turn_limits(self):
        allowed=self.ns()['routine_turn']
        inputs=[4,True,0,3,1,False]
        self.assertTrue(allowed(*inputs))
        for i,value in [(0,2),(1,False),(2,.1),(3,.2),(3,9),(4,2),(5,True)]:
            args=list(inputs)
            args[i]=value
            self.assertFalse(allowed(*args))

    def test_single_move(self):
        convert=self.ns()['one_gesture']
        for value in ['click 003 84','CLICK 3 84 ','click 3   84']:
            self.assertEqual(convert(value),'click 3 84')
        self.assertEqual(convert('drag 100 23 122 23'),'drag 100 23 122 23')
        for value in [None,'click','turn','think','hold w','clicks 2 3 5','click 4 3; click 10 21',
                      'drag 1 1 4 4','click 2 3\nCODE: none','click 1.5 8','click 1024 2','click 3 -1']:
            self.assertIsNone(convert(value))

    def test_followup_requires_a_result(self):
        player=self.ns()['ExperimentQwen']()
        player.turn_hold=True
        player.turn_moves=1
        player.turn_ops=None
        player.turn_t=1.
        player.ctl=None
        player.fbox=None
        player.occupied=False
        player.notes='move'
        player.turn_still=4
        player.run_entry=dict(active=.0,change=.0)
        self.assertTrue(player._can_continue(3.,''))
        player.tactics.append('click 500 500')
        self.assertFalse(player._can_continue(3.,''))
        player.run_entry.update(active=.02,change=.02)
        self.assertTrue(player._can_continue(3.,''))
        player.tactics.append('drag 205 205 95 71')
        self.assertFalse(player._can_continue(3.,''))

    def test_selected_action(self):
        select=self.ns()['selected_action']
        for message in ('ACT: click 280 830','TARGET: exit\nact: Click 280 830','click 280 830',
                        ' \nTarget : the open gates\n\n ACT : click 280 830\n'):
            self.assertEqual(select(message),('click 280 830','valid'))
        self.assertEqual(select('TARGET: gem onto bar\nACT: drag 70 357 12 234'),('drag 70 357 12 234','valid'))
        self.assertEqual(select('TARGET: no match\nACT: REVIEW'),(None,'requested'))
        self.assertEqual(select('think'),(None,'requested'))
        for message in (None,'','TARGET: x\nclick 1 3','ACT: click 1 3\nACT: click 5 4','TARGET: x\nACT: tap Tab',
                        'ACT: click 500 440; click 470 420','TARGET: x\nACT: click 1000 776','ACT: drag 1 1 1 3'):
            self.assertEqual(select(message),(None,'format'))
