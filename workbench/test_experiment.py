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

    def test_points(self):
        e=self.config()
        self.assertEqual(e.echo_point('click',dict(x=0,y=513)),(0,513))
        self.assertIsNone(e.echo_point('click',dict(x=0,y=7,button='right')))
        self.assertIsNone(e.echo_point('move',dict(x=300,y=23)))
        self.assertIsNone(e.echo_point('click',dict(x=-1,y=34)))
        self.assertIsNone(e.echo_point('click',dict(x=3.2,y=1)))

    def test_crop_roundtrip(self):
        e=self.config()
        for w,h in ((319,162),(767,431),(1513,897)):
            b=18,15,w+18,h+15
            for i in range(0,1000,13):
                p=round(i*(w-1)/999)+18,round((999-i)*(h-1)/999)+15
                (x,y),(a,c)=e.echo_position(p,b,(899,755))
                self.assertLessEqual(abs(a-i),2)
                self.assertLessEqual(abs(c-999+i),4)
                self.assertLessEqual(abs(x-898*a/999),1)
                self.assertLessEqual(abs(y-754*c/999),1)
            self.assertIsNone(e.echo_position((w+18,h+14),b,(899,755)))
            self.assertIsNone(e.echo_position((18,14),b,(899,755)))

    def test_fade(self):
        import numpy as np
        e=self.config()
        a=np.zeros((54,96),dtype=np.float32)
        b=a.copy()
        b[:10]=.16
        self.assertFalse(e.echo_visible(a,b,.2))
        self.assertFalse(e.echo_visible(a,a,3.01))
        self.assertFalse(e.echo_visible(a,a,-.01))
        self.assertFalse(e.echo_visible(a,b[:10],1))
        self.assertTrue(e.echo_visible(a,a+.012,.8))

    def test_open_cross(self):
        from PIL import Image
        e=self.config()
        for size in [(399,407),(1001,900)]:
            im=Image.new('RGB',size)
            e.draw_echo(im,(120,107))
            self.assertIsNone(im.crop((116,103,125,112)).getbbox())
            self.assertIsNotNone(im.getbbox())
