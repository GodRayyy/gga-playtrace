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


    def helpers(self):
        from types import SimpleNamespace
        env=vars(offline._candidate()[0]).copy()
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return SimpleNamespace(**env)

    def test_lag_is_rounded_and_bounded(self):
        lag=self.helpers().landing_time
        for delays,expected in [([],.4),([.01],.2),([.4,.6,.4,1.2,.2],.4),([1.2,1.2,1.1],.6)]:
            self.assertAlmostEqual(lag(delays),expected)

    def test_unreliable_matches_are_removed(self):
        from .candidate_checks import test_pair
        ns=self.helpers()
        item,a,b=test_pair(6,3)
        project=lambda *items:ns.project_tracks(items,1.,.4,a,b,.4)
        self.assertEqual(len(project(item,item,item)),1)
        for change in [dict(seen=.6),dict(velocity=None),dict(velocity=(0,0)),dict(velocity=(float('nan'),2)),
                       dict(velocity=(900,0)),dict(velocity=(-80,0))]:
            self.assertFalse(project(dict(item,**change)))
        item['blob'].static=True
        self.assertFalse(project(item))

    def test_missing_or_stale_pixels(self):
        from .candidate_checks import test_pair
        ns=self.helpers()
        item,a,b=test_pair(-7,3)
        for left,right,seconds in [(a,None,.4),(None,b,.4),(a,b[1:],.4),(a,b,1.4),(b,b,.4)]:
            self.assertEqual(ns.project_tracks([item],1.,.4,left,right,seconds),[])
        self.assertIsNone(ns.motion_line([],.4))
