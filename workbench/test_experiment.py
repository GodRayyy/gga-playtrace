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

    def test_samples(self):
        from types import SimpleNamespace
        e=self.config()
        o=SimpleNamespace(history=[(.1,b'x'),(.6,b'a'),(.75,b'b'),(3,b'd')],elapsed_s=2.,
                          frames=[(1.95,b'e'),(2,b'f')],image=b'g')
        self.assertEqual(e.cue_samples(o),[(.6,b'a'),(.75,b'b'),(1.95,b'e'),(2.,b'g')])

    def test_flash_and_crop(self):
        e=self.config()
        tape=e.CueTape()
        empty=e.np.zeros((80,128,3),dtype=e.np.int16)
        lit=empty.copy()
        lit[14:26,26:38]=242
        for t,frame in [(0.,empty),(.2,lit),(.3,lit),(.6,empty)]:
            tape.add(t,frame)
        self.assertEqual(len(tape.events),1)
        self.assertEqual(tape.recent(.7),[(.2,.6,.25,.25,(242,242,242))])
        self.assertFalse(tape.describe(1,(128,80),None,False))
        self.assertIn('(250,250)',tape.describe(1,(128,80),None,True))
        self.assertIn('(500,500)',tape.describe(1,(128,80),(0,0,64,40),True))
        self.assertFalse(tape.describe(1,(128,80),(64,0,128,80),True))
        self.assertFalse(tape.recent(13.))
        tape.add(5.,lit)
        self.assertFalse(tape.events)

    def test_motion_and_scene_change(self):
        e=self.config()
        tape=e.CueTape()
        a=e.np.zeros((80,128,3),dtype=e.np.int16)
        for i in range(20):
            b=a.copy()
            b[20:30,10+2*i:24+2*i]=215
            tape.add(i*.2,b)
        self.assertFalse(tape.events)
        tape.add(4.,a+200)
        self.assertFalse(tape.live)

    def test_packets(self):
        from types import SimpleNamespace
        from io import BytesIO
        from PIL import Image,ImageDraw
        e=self.config()
        tape=e.CueTape()
        def encode(flash):
            img=Image.new('RGB',(640,400),(18,12,22))
            if flash:
                ImageDraw.Draw(img).rectangle((160,130,256,180),fill='white')
            buf=BytesIO()
            img.save(buf,format='JPEG')
            return buf.getvalue()
        off,on=encode(False),encode(True)
        o=SimpleNamespace(history=[(.1,off),(.25,on),(.45,on)],frames=[(.55,off),(.6,off)],
                          elapsed_s=.6,image=off)
        tape.observe(o)
        tape.observe(o)
        self.assertEqual(len(tape.recent(.6)),1)
        first=tape.recent(.6)[0]
        self.assertAlmostEqual(first[2],.325,delta=.01)
        self.assertAlmostEqual(first[3],.388,delta=.01)

    def test_no_partial_event(self):
        e=self.config()
        tape=e.CueTape()
        a=e.np.zeros((80,128,3),dtype=e.np.int16)
        b=a.copy()
        b[35:48,26:41]=235
        tape.add(.1,a)
        for i in range(1,14):
            tape.add(.1+i*.2,b)
        tape.add(3.,a)
        self.assertFalse(tape.events)
        self.assertFalse(tape.live)
