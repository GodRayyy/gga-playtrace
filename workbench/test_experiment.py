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


    def model(self):
        from types import SimpleNamespace
        env=dict(vars(offline._candidate()[0]),SYSTEM_ACT='act COMMON',COMMANDS='COMMON')
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return SimpleNamespace(**env)

    def test_pointer_only(self):
        ns=self.model()
        for control in ('Click one tile. Click a second tile.',"Click Let's start, then click a button.",
                        'Press and hold the mouse button and drag. No keyboard controls.',
                        'Hold the mouse and release.', 'Mouse only. Click anywhere to start.'):
            self.assertIn('click',ns.gesture_set(dict(controls=control)),control)
        self.assertFalse(ns.gesture_set({}))

    def test_other_controls_remain_available(self):
        check=self.model().gesture_set
        prefix='Use mouse to click a tile and click again. '
        for tail in ('Press D to deal.', 'Use WASD.', 'Arrow keys.', 'Space starts', 'hold W',
                     'Press X', 'Up arrow fires', 'Use A or B', 'F toggles', 'W/S', '1-4',
                     'press Shift', 'Keyboard optional.', 'Tab to swap', 'type your name','Hold w and jump','Q boosts',
                     'Hold A then click', 'Turn ↑', 'F2 menu', 'Move with ArrowUp'):
            self.assertFalse(check(dict(controls=prefix+tail)),tail)
        for note in ('Press Enter to start','Press Q','Tap Space','Use WASD','Use Tab to stop.'):
            self.assertFalse(check(dict(controls=prefix,description=note)),note)

    def test_gestures(self):
        ns=self.model()
        both=ns.gesture_set(dict(controls='Right click or drag, scroll with the mouse.'))
        self.assertIn('drag',both)
        self.assertIn('hold',both)
        self.assertIn('scroll',both)
        self.assertIn('rclick',both)
        simple=ns.gesture_set(dict(controls="Click to play. Click an item."))
        self.assertEqual(simple,('click','move','clicks','wait'))
        text=ns.mouse_instructions(simple)
        self.assertIn('0 to 999',text)
        for name in ('tap','hold','drag','scroll','rclick'):
            self.assertNotIn(name+' ',text)

    def test_unknown_template_falls_back(self):
        ns=self.model()
        value='prefix instructions suffix'
        for pattern,choices in [('missing',('click',)),('instructions',()),('',('click',))]:
            self.assertEqual(ns.pointer_system(value,pattern,choices),value)
        actual=ns.pointer_system(value,'instructions',('click',))
        self.assertTrue(actual.startswith('prefix '))
        self.assertIn(' suffix',actual)
        self.assertNotIn('instructions',actual)

    def test_no_global_rewrite(self):
        ns=self.model()
        bot=ns.ExperimentQwen()
        target=offline.Action('skip')
        obs=offline._observation(target,controls='Mouse only. Click to play.')
        plain=offline._observation(target,controls='Click or press Space to play.')
        self.assertEqual(bot._step(obs,[])[0],target)
        local=bot.scoped.__globals__
        self.assertNotIn('COMMON',local['SYSTEM_ACT'])
        self.assertNotEqual(local['UNSTICK_AFTER'],6)
        self.assertIsNot(local,offline.RecordedAgent._step.__globals__)
        self.assertEqual(bot._step(plain,[])[0],target)
        self.assertFalse(bot.choices)
        self.assertEqual(ns.SYSTEM_ACT,'act COMMON')

    def test_keyboard_hold_preserves_mouse(self):
        ns=self.model()
        hold=dict(op='hold',keys=['w'],buttons=['left'],xy=(120,50))
        program=[dict(op='tap'),dict(op='type'),hold,dict(op='clear')]
        self.assertEqual(ns.clean_ops(program),[dict(hold,keys=[])])
        self.assertEqual(hold['keys'],['w'])
        self.assertFalse(ns.clean_ops([dict(hold,buttons=[])]))

    def test_plain_actions(self):
        ns=self.model()
        program=[dict(op=k)for k in ('drag','click','move','scroll','wait')]
        self.assertEqual(ns.clean_ops(program),program)
        self.assertEqual(ns.clean_ops([]),[])
