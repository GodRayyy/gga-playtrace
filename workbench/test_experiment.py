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

    def test_receipt(self):
        valid=self.ns()['applied_click']
        r=dict(tool='click',ok=True,frame=12)
        self.assertTrue(valid(r,12))
        self.assertFalse(valid(r,16))
        self.assertFalse(valid({},12))
        self.assertFalse(valid(dict(r,frame=None),None))
        for change in [dict(tool='drag'),dict(replaced={'tool':'sequence'}),dict(error='bad'),
                       dict(ok=False),dict(dropped=[dict(code='release_failed')])]:
            self.assertFalse(valid(dict(r,**change),12))

    def test_locality(self):
        import numpy as np
        check=self.ns()['focused_delta']
        blank=np.zeros((54,96),np.float32)
        a=blank.copy()
        a[:2,:4]=.25
        self.assertTrue(check(blank,blank,a,0,0))
        self.assertFalse(check(blank,blank,a,1,1))
        self.assertFalse(check(blank,blank,a,-.001,0))
        self.assertFalse(check(blank,blank,a[1:],0,0))
        self.assertFalse(check(blank,blank,a*.1,0,0))
        self.assertFalse(check(a,blank,a,0,0))
        a[::4,::2]=.25
        self.assertFalse(check(blank,blank,a,.5,.5))
