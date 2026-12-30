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

    def test_live(self):
        e=self.config()
        rule=e.policy_fields('PLAN: cross\nMODE: live\nACT: tap x\nCODE: none\nACT: bad')
        self.assertIn('tap x',e.advice_text(rule,9,False))
        self.assertNotIn('tap x',e.advice_text(rule,9.2,False))
        self.assertNotIn('bad',e.advice_text(rule,3,False))
        self.assertIsNone(e.advice_text(rule,1,True))
        self.assertIsNone(e.advice_text(rule,33,False))

    def test_keep_only_observations(self):
        e=self.config()
        rule=e.policy_fields('LEARNED: blue means safe\nPLAN: use tile\nMODE: turns\nACT: click 500 500')
        self.assertNotIn('click',e.advice_text(rule,3,False))
        self.assertNotIn('tile',e.advice_text(rule,5,True))
        self.assertIn('blue',e.advice_text(rule,40,False))
        self.assertIsNone(e.advice_text(rule,76,False))
        self.assertIsNone(e.advice_text(rule,-1,False))

    def test_malformed(self):
        e=self.config()
        for message in ('', 'PLAN: ', 'CODE: test\nPLAN: attack', 'SCREEN: 2\nACT: skip'):
            self.assertIsNone(e.advice_text(e.policy_fields(message),1,False))
        self.assertEqual(len(e.policy_fields('LEARNED: '+'x'*500)['LEARNED']),450)
