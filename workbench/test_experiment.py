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

    def test_slot_boundaries(self):
        env = vars(offline._candidate()[0])
        exec((build.HERE / 'src/strategy.py').read_text(), env)
        valid = env['available_slot']
        self.assertFalse(valid(5., 4., 3., 4.5, 1))
        self.assertFalse(valid(5., None, 3., 2., 0))
        self.assertFalse(valid(5., 4., None, 2., 0))
        self.assertTrue(valid(5., 4., 3., 3.5, 2))
        self.assertFalse(valid(5., 4., 3., 3.5, 3))
        for receipt in (dict(dropped=['reload']), dict(notice='warning'), dict(error='no'), dict(ok=False)):
            self.assertFalse(env['ready_input'](SimpleNamespace(last_action=receipt, held={}, program_left_s=0.)))
