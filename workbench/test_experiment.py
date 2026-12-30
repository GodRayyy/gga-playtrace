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

    def test_critical_frames(self):
        from .candidate_checks import nominal
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE / 'src/strategy.py').read_text(),ns)
        tail=ns['input_tail']
        for offset in range(1,21):
            plan=nominal([dict(duration_ms=50*offset),dict(keys=['w'],duration_ms=50)])
            for step in plan:
                step['start_frame']+=200
                step['end_frame']+=200
            self.assertEqual(tail(plan,200),('tap',offset) if 4<=offset<12 else None)
        self.assertFalse(tail(None,None))

    def test_no_veto_of_steady_holds(self):
        from .candidate_checks import nominal
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE / 'src/strategy.py').read_text(),ns)
        tail=ns['input_tail']
        plan=nominal([dict(keys=['w'],duration_ms=350),dict(keys=['a'],duration_ms=800)])
        self.assertIsNone(tail(plan,0))
        move=nominal([dict(x=0,y=0,duration_ms=200),dict(x=30,y=50,duration_ms=50)])
        self.assertIsNone(tail(move,0))

    def test_latency_counts_toward_required_time(self):
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE / 'src/strategy.py').read_text(),ns)
        minimum=ns['minimum_time']
        self.assertEqual(minimum(None,.1,.25),.25)
        for frames in range(4,12):
            boundary=frames//4*.2
            edge=('tap',frames)
            self.assertAlmostEqual(minimum(edge,0.,0.),boundary+.002)
            self.assertEqual(minimum(edge,boundary,.1),.1)
            self.assertEqual(minimum(edge,.08,boundary),boundary)
            self.assertEqual(minimum(edge,.6,.25),.25)
            self.assertLessEqual(minimum(edge,.05,0.),.402)
