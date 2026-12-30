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


    def config(self):
        from types import SimpleNamespace
        env=vars(offline._candidate()[0]).copy()
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return SimpleNamespace(**env)

    def test_age(self):
        check=self.config().can_check_turn
        self.assertTrue(check(1,2,2,False))
        for row in [(1,1.8,2,False),(1,.5,5,False),(1,76.1,4,False),
                    (1,5,1,False),(1,5,2,True)]:
            self.assertFalse(check(*row))

    def test_pointer(self):
        first=self.config().first_target
        click=dict(op='click',xy=(10,150))
        self.assertEqual(first([dict(op='wait'),dict(op='move'),click]),(10,150))
        self.assertEqual(first([dict(op='drag',xy=(5,60),xy2=(60,10))]),(5,60))
        self.assertIsNone(first([dict(op='tap'),click]))
        self.assertIsNone(first([dict(op='hold'),click]))
        self.assertIsNone(first([]))

    def test_pixel_comparison(self):
        from .candidate_checks import card
        changed=self.config().intent_changed
        old=(None,card())
        new=(None,card(220))
        self.assertTrue(changed(old,new,(313,502)))
        self.assertFalse(changed(old,new,(500,502)))
        self.assertFalse(changed(old,(None,card(101)),(313,502)))
        self.assertFalse(changed(old,(None,card(quality=60)),(313,502)))
        self.assertTrue(changed(old,((120,0,320,240),card()),(313,502)))
        self.assertFalse(changed(old,((120,0,320,240),card(182)),(313,502)))

    def test_invalid_images(self):
        from .candidate_checks import card
        changed=self.config().intent_changed
        old=(None,card())
        for current in [(None,b''),(None,b'bad'),((-1,0,100,110),card()),((120,0,100,240),card())]:
            self.assertFalse(changed(old,current,(313,502)))
        self.assertFalse(changed(old,(None,card(None)),None))
        self.assertFalse(changed(old,(None,card(None)),(0,0)))

    def test_takeover(self):
        from .candidate_checks import card

        class Planner(offline.RecordedAgent):
            def _turn_advice(self,fields):
                self.turn_hold=bool(fields)
                self.turn_ops=fields

        env=vars(offline._candidate()[0]).copy()
        env['QwenAgent']=Planner
        exec((build.HERE/'src/strategy.py').read_text(),env)
        for active,moves,moved,expected in [(False,2,True,True),(False,2,False,False),
                                            (False,1,True,False),(True,4,True,False)]:
            bot=env['ExperimentQwen']()
            bot.turn_hold=active
            bot.plan_t=10.
            bot.last_elapsed=12.
            bot.advice_view=None,card()
            bot.intervening=moves
            bot.fbox=None
            bot.frames=[(12.,card(200 if moved else 100))]
            ops=[dict(op='click',xy=(313,502))]
            bot._turn_advice(ops)
            self.assertIsNone(bot.advice_view)
            self.assertEqual(bot.turn_hold,not expected)
            self.assertEqual(bot.turn_ops,None if expected else ops)
            self.assertEqual(bool(bot.turn_events),expected)
            bot._new_game()
            self.assertEqual(bot.intervening,0)
            self.assertFalse(bot.turn_events)
