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

    def test_pixel_budget(self):
        size=self.config().detail_size
        self.assertEqual(size((1600,260),(1024,166)),(1600,260))
        self.assertEqual(size((2560,2560),(1024,1024)),None)
        self.assertEqual(size((2560,1440),(1024,576)),(1365,768))
        self.assertIsNone(size((1150,125),(1024,110)))
        self.assertIsNone(size((800,400),(800,400)))

    def test_pointer(self):
        allowed=self.config().detail_controls
        for controls in ('MOUSE','Use Drag and drop','Click a square','Move the pointer','tap here'):
            self.assertTrue(allowed(controls))
        for controls in (None,'use W','Press Space', 'tape','clicker'):
            self.assertFalse(allowed(controls))

    def test_only_current(self):
        e=self.config()
        page=e.Image.new('RGB',(1440,810),'white')
        page.putpixel((39,25),(19,41,5))
        current=e.Image.new('RGB',(1024,360),'gray')
        backdrop=current.copy()
        chroma=current.copy()
        views=[backdrop,current,chroma]
        result=e.detail_frame(page,(20,12,1420,512),views,current,lambda v:v)
        updated,index,size=result
        self.assertEqual(size,(1400,500))
        self.assertEqual(index,1)
        self.assertEqual(updated[index].getpixel((19,13)),(19,41,5))
        self.assertIs(updated[0],backdrop)
        self.assertIs(updated[-1],chroma)
        self.assertEqual(views[1].size,(1024,360))
        self.assertIs(views[1],current)

    def test_no_target(self):
        e=self.config()
        page=e.Image.new('RGB',(1600,800))
        now=e.Image.new('RGB',(1024,512))
        for box in ((-4,0,1350,720),(0,0,9999,300),(1,1,1,1),(0,0,80,99)):
            self.assertIsNone(e.detail_frame(page,box,[now],now,None))
        self.assertIsNone(e.detail_frame(page,None,[now.copy()],now,None))
        self.assertIsNone(e.detail_frame(None,None,[now],now,None))
