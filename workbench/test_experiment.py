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

    def test_constant_feature_is_rejected(self):
        import numpy as np
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE / 'src/strategy.py').read_text(),ns)
        bank=ns['LandmarkBank']()
        frame=np.full((100,160,3),120,dtype=np.int16)
        self.assertEqual(bank.update('MARK: icon 512 421 52 34',frame,None,3.),0)
        self.assertFalse(bank.describe(frame,None,4.))

    def test_per_game_memory_is_bounded(self):
        import numpy as np
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE / 'src/strategy.py').read_text(),ns)
        bank=ns['LandmarkBank']()
        frame=np.random.default_rng(31).integers(0,255,(117,205,3),dtype=np.int16)
        for i in range(10):
            count=bank.update(f'MARK: target{i} 512 421 52 55',frame,None,3.)
            self.assertEqual(count,1)
        self.assertEqual(set(bank.index),{'target'+str(k) for k in range(6,10)})
        self.assertIn('target9',bank.describe(frame,None,3.))
        self.assertIsNone(bank.describe(frame,None,65.))
        bank.update('MARK: clear',frame,None,4.)
        self.assertIsNone(bank.cache)
        self.assertEqual(bank.index,{})

    def test_nearby_decoy_after_scaling(self):
        import numpy as np
        from PIL import Image, ImageDraw
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE / 'src/strategy.py').read_text(),ns)

        def render(size,positions):
            image=Image.new('RGB',(960,600),(50,45,65))
            draw=ImageDraw.Draw(image)
            for side,x,y in positions:
                r=size//2
                draw.rounded_rectangle((x-r,y-r,x+r,y+r),7,(224,97,35),(244,199,160),width=4)
                draw.line((x-r//2,y-side*r//3,x,y+side*r//3,x+r//2,y-side*r//3),
                          fill=(250,250,250),width=9)
            return ns['smooth_view'](image,None)

        bank=ns['LandmarkBank']()
        first=render(88,[(1,480,300)])
        self.assertEqual(bank.update('MARK: v 500 500 94 150',first,None,0.),1)
        self.assertEqual(bank.find('v',render(88,[(-1,480,300)]),None,1.),[])
        hits=bank.find('v',render(80,[(-1,480,300),(1,720,180)]),None,2.)
        self.assertEqual(len(hits),1)
        self.assertLess(abs(hits[0][0]-750)+abs(hits[0][1]-300),15)
