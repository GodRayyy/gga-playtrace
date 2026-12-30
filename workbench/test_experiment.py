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

    def test_view_lifetime(self):
        import numpy as np
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE / 'src/strategy.py').read_text(),ns)
        views=ns['ViewIndex'](capacity=2)
        a=np.zeros((54,96),np.float32)
        self.assertEqual(views.lookup(a),views.lookup(a+.003))
        i=views.lookup(a)
        new=a.copy()
        new[12:18,24:30]=.75
        self.assertNotEqual(i,views.lookup(new))
        self.assertNotEqual(i,views.lookup(a+.3))
        self.assertNotEqual(i,views.lookup(a+.6))
        self.assertNotEqual(i,views.lookup(a))

    def test_pending_has_no_immediate_credit(self):
        import numpy as np
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE / 'src/strategy.py').read_text(),ns)
        memory=ns['ActionMemory']()
        a=np.zeros((54,96),np.float32)
        obj={'cmd':'click 120 480','commit':1.2}
        memory.see(0.,a,'fixed',obj,False)
        memory.see(1.,a,'fixed',obj,False)
        memory.see(1.2,a,'fixed',None,False)
        self.assertEqual(len(memory.routes.edges),0)
        memory.see(1.4,a,'fixed',obj,False)
        memory.see(3.0,a,'fixed',None,False)
        self.assertEqual(len(memory.routes.edges),1)
