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

    def test_choices(self):
        check=self.ns()['repeatable_clicks']
        self.assertFalse(check({}))
        self.assertTrue(check(dict(controls='Click a tool, then click its destination.')))
        for text in ['Limited resources', 'Collect cards', 'Wrong moves cost time',
                     'Alternate turns on the board', 'One shot', 'Click only once']:
            self.assertFalse(check(dict(controls='Mouse only. Click the target.',description=text)))
        for text in ['Shift', 'Space', 'WASD', 'Right-click', 'press B', 'mouse wheel', 'hold for power']:
            self.assertFalse(check(dict(controls='Tap or click an icon. '+text)))

    def test_clock(self):
        ready=self.ns()['ready_for_actor']
        self.assertTrue(ready(6.,6.,{},.0,False))
        for args in [(5.9,6.,{},0,False),(7.,6.,{},.1,False),(7.,None,{},0,False),
                     (9.1,6.,{},0,False),(7.,6.,{'keys':['w']},0,False),
                     (7.,6.,{'buttons':['left']},0,False),(7.,6.,{},0,True)]:
            self.assertFalse(ready(*args))

    def test_release_once(self):
        bot=self.ns()['ExperimentQwen']()
        x=offline._observation(offline.Action('click',{'x':2,'y':4}),controls='Click or tap.',t=8.)
        x.elapsed_s=x.t
        bot._step(x,[])
        self.assertEqual(bot.exclusive,1)
        x.t=x.elapsed_s=8.1
        bot._step(x,[])
        self.assertEqual(bot.exclusive,2)
        bot.turn_hold=True
        bot.turn_ops=bot.ctl=None
        bot.turn_moves=2
        bot.turn_until=9.
        bot.desc=''
        x.mode='turn-wait'
        for now,want in [(8.6,False),(9.,True),(9.2,False)]:
            x.t=x.elapsed_s=now
            bot._step(x,[])
            self.assertEqual(bool(bot.turn_events),want)
        self.assertFalse(bot.turn_hold)
        bot._new_game()
        self.assertFalse(bot.exclusive)
