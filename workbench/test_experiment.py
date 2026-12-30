from collections import deque
import unittest
from types import SimpleNamespace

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

    def test_manager_isolation(self):
        env = dict(MANAGER=SimpleNamespace(ready=lambda: True), deque=deque)
        exec("""
class QwenAgent:
    def __init__(self):
        self._new_game()
    def _new_game(self):
        self.frames=deque()
    def _step(self,obs,tools):
        return MANAGER
class Dispatch:
    pass
""", env)
        exec((build.HERE / 'src/strategy.py').read_text(), env)
        base = env['QwenAgent']()
        player = env['ExperimentQwen']()
        click = SimpleNamespace(info={'controls': 'Click one item.'})
        drive = SimpleNamespace(info={'controls': 'Click Play, then steer.'})
        manager = player._step(click, None)
        self.assertIs(manager.manager, env['MANAGER'])
        self.assertIs(manager.player, player)
        self.assertIs(base._step(None, None), env['MANAGER'])
        self.assertIs(player._step(drive, None), env['MANAGER'])
        self.assertIs(player._step(None, None), env['MANAGER'])
        self.assertIs(player._step(click, None), manager)
        player.turn_events.append('stale')
        player._new_game()
        self.assertEqual(player.turn_events, [])

    def policy(self):
        ns = vars(offline._candidate()[0]).copy()
        exec((build.HERE / 'src/strategy.py').read_text(), ns)
        return SimpleNamespace(**ns)

    def test_scope(self):
        check = self.policy().discrete_pointer
        for text in ('Click to place.', 'Tap to play.', 'Click or drag a tile.', 'It takes two clicks.'):
            self.assertTrue(check(text), text)
        for text in (None, 'Run and jump.', 'Steer and click.', 'Aim by clicking.', 'Hold to fire, click to start.',
                     'Click and release.', 'Tapping and holding.', 'Release after two taps.', 'Clicker'):
            self.assertFalse(check(text), text)

    def test_recent_alternate_only(self):
        previous = self.policy().past_frame
        points = [(.8, 'start'), (1.4, 'past'), (1.6, 'recent'), (1.8, 'now'), (2., 'now')]
        age, tag = previous(points)
        self.assertAlmostEqual(age, .6)
        self.assertEqual(tag, 'past')
        self.assertIsNone(previous([(0., 'start'), (1.9, 'near'), (2., 'now')]))
        self.assertIsNone(previous([(1., 'now'), (2., 'now')]))
