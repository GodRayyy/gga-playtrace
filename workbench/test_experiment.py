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

    def test_stable_requests_only(self):
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE / 'src/strategy.py').read_text(),ns)
        allow=ns['may_zoom']
        self.assertFalse(allow('turn',0,3,0,False))
        self.assertTrue(allow('turn',1,3,0,False))
        self.assertFalse(allow('act',9,3,0,False))
        self.assertTrue(allow('act',3,3,0,True))
        self.assertFalse(allow('act',3,3,2,True))
        self.assertFalse(allow('ctl',5,20,2,True))

    def test_ambiguous_reply_keeps_original_choice(self):
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE / 'src/strategy.py').read_text(),ns)
        w=ns['ClickWindow'](1440,810,(900,875))
        self.assertFalse(w.correction("adjust click 765 580"))
        self.assertFalse(w.correction("click 800 800"))
        self.assertFalse(w.correction("click 611 500"))
        self.assertFalse(w.correction("click 520 525 next"))
