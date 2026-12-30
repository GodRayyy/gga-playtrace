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
        ns=vars(offline._candidate()[0]).copy()
        exec((build.HERE/'src/strategy.py').read_text(),ns)
        return SimpleNamespace(**ns)

    def board(self):
        from PIL import Image,ImageDraw
        image=Image.new('RGB',(540,360),(22,66,90))
        pen=ImageDraw.Draw(image)
        for j in range(9):
            pen.line((30+60*j,30,30+60*j,330),fill='white',width=2)
        for j in range(6):
            pen.line((30,30+60*j,510,30+60*j),fill='white',width=2)
        return image

    def test_controls(self):
        check=self.config().discrete_layout
        for t in ('Click a tile','Clicking the store','Tap icons','Drag an item'):
            self.assertTrue(check(t))
        for t in (None,'','Hold to charge','Click and hold','Drag to aim','WASD, click to fire'):
            self.assertFalse(check(t))

    def test_partial_or_plain(self):
        from PIL import Image,ImageDraw
        ns=self.config()
        for dim in ((10,40),(141,98),(432,211)):
            self.assertFalse(ns.layout_data(Image.new('RGB',dim,'black')))
        img=Image.new('RGB',(600,500),'white')
        for k in range(8):
            ImageDraw.Draw(img).line((50+60*k,1,50+60*k,495),fill='black')
        self.assertFalse(ns.board_lines(img))
        self.assertFalse(ns.geometry_text('boxes',[(501,112)]*40))

    def test_normalized_centers(self):
        ns=self.config()
        im=self.board()
        before=im.tobytes()
        kind,centers=ns.layout_data(im)
        self.assertEqual('grid',kind)
        self.assertEqual([8,5],list(map(len,centers)))
        for dim,points in zip(im.size,centers):
            for n,p in enumerate(points,1):
                self.assertAlmostEqual(p*(dim-1)/999,60*n,delta=1)
        self.assertEqual(im.tobytes(),before)

    def test_shapes(self):
        from PIL import Image,ImageDraw
        from importlib.util import find_spec
        if find_spec('cv2') is None:
            self.skipTest('Optional contour library')
        ns=self.config()
        for kind,n,side,gap in [('aligned',8,22,36),('boxes',5,47,94)]:
            img=Image.new('RGB',(600,320),'white')
            pen=ImageDraw.Draw(img)
            for j in range(n):
                x=40+j*gap
                func=pen.ellipse if kind=='aligned'else pen.rectangle
                func((x,100,x+side,100+side),fill='red')
            shape,points=ns.layout_data(img)
            self.assertEqual(shape,kind)
            self.assertEqual(n,len(points))
            for j,(x,y)in enumerate(points):
                self.assertAlmostEqual(x*599/999,40+j*gap+side/2,delta=1)
                self.assertAlmostEqual(y*319/999,100+side/2,delta=1)

    def test_missing_contour_module(self):
        from unittest.mock import patch
        from PIL import Image
        ns=self.config()
        with patch.dict('sys.modules',{'cv2':None}):
            self.assertEqual(ns.component_boxes(self.board()),[])
            self.assertEqual(ns.layout_data(self.board())[0],'grid')
            self.assertIsNone(ns.layout_data(Image.new('RGB',(350,400),'white')))

    def test_narrow_repeated_glyphs(self):
        ns=self.config()
        digits=[(30+18*i,151,16,23,.87)for i in range(7)]
        self.assertFalse(ns.aligned_rows(digits))
        self.assertTrue(ns.aligned_rows([(35+28*i,151,20,20,.81)for i in range(7)]))

    def test_request_route(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from PIL import Image
        ns=self.config()
        bot=ns.ExperimentQwen()
        placeholder=object()
        original=('system',[placeholder],'body','p',123,'plan',None,placeholder)
        boxed=Image.new('RGB',(900,640),'white')
        boxed.paste(self.board(),(120,72))
        bot.layout_frame=boxed
        bot.fbox=(120,72,660,432)
        bot.ctl=None
        bot.frames=[(1.,b'')]
        game=dict(controls='Click the square')
        with patch.object(offline.RecordedAgent,'_plan_request',lambda *args:original,create=True):
            self.assertIs(bot._plan_request(game,2.,''),original)
            self.assertIs(bot._plan_request({},1.,''),original)
            bot.ctl=SimpleNamespace(on=True)
            self.assertIs(bot._plan_request(game,1.,''),original)
            bot.ctl=None
            self.assertFalse(bot.turn_events)
            out=bot._plan_request(game,1.,'')
            self.assertEqual(out[:2],original[:2])
            self.assertEqual(out[3:],original[3:])
            self.assertEqual(out[2],'body\n'+ns.geometry_text(*ns.layout_data(self.board())))
            self.assertEqual(bot.turn_events,[dict(kind='decision',source='layout',shape='grid',count=13)])
        bot._new_game()
        self.assertFalse(bot.turn_events)
        self.assertIsNone(bot.layout_frame)
