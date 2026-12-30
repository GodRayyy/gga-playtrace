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

    def policy(self):
        from types import SimpleNamespace
        env=dict(vars(offline._candidate()[0]))
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return SimpleNamespace(**env)

    def test_control_filter(self):
        choose=self.policy().discrete_pointer
        for text in ('Click on a tile','Tapping an icon','mouse clicks or tap','click and drag a card'):
            self.assertTrue(choose(text))
        for text in ('Hold to click','Arrow keys','click to aim','Tap to steer','click or release','',None):
            self.assertFalse(choose(text))

    def test_area(self):
        size=self.policy().area_size
        for sample,target in [((1600,1000),(1184,736)),((1600,262),(1568,256)),((896,860),None),
                              ((320,280),None),((1200,150),None),((1600,0),None)]:
            self.assertEqual(size(*sample),target)
            self.assertEqual(size(*sample[::-1]),target[::-1] if target else None)
        self.assertIsNone(size(1600,1000,640))
        self.assertIsNone(size(1000,1000))
        for width,height in [(704,531),(398,576),(814,877),(808,860)]:
            self.assertIsNone(size(width,height))
            self.assertIsNone(size(height,width))
        self.assertIsNotNone(size(845,733))
        self.assertEqual(size.cache_info().maxsize,128)

    def driver(self):
        from types import SimpleNamespace
        env=dict(vars(self.policy()),IMG_SIDE=1024,GRID_OVERLAY=True,grid_overlay=lambda p:p)
        exec("""class Parent:
    def __init__(self):
        self._new_game()
    def _new_game(self):
        self.box=self.fbox=(25,28,1625,1028)
        self.view_box=None
    def _step(self,obs,tools):
        if tools=='restart':
            self._new_game()
        if tools=='raise':
            raise ValueError()
        if tools=='plan':
            self.plan=self._plan_request(obs.image,0,'')
        return self._view(obs.image)
    def _view(self,frame):
        return frame.size
    def _plan_request(self,info,el,refused):
        if info is None:
            raise ValueError()
        return self._view(info),self._view(info)
""",env)
        env['QwenAgent']=env['Parent']
        exec((build.HERE/'src/strategy.py').read_text(),env)
        return env,env['ExperimentQwen']()

    def test_selection(self):
        from types import SimpleNamespace
        env,bot=self.driver()
        original=env['Image'].new('RGB',(1670,1070),(170,151,90))
        o=SimpleNamespace(image=original,info=dict(controls='click points'))
        for case in ('act','plan','restart'):
            result=bot._step(o,case)
            self.assertEqual(result.size,(1184,736))
            self.assertEqual(bot.view_box,bot.box)
            self.assertEqual(result.getpixel((243,345)),(170,151,90))
            self.assertEqual([r['source'] for r in bot.turn_events],['area-act'])
            if case=='plan':
                self.assertEqual(bot.plan,(original.size,original.size))
            self.assertFalse(bot.area_active or bot.area_plan)
        o.info['controls']='click and hold'
        self.assertEqual(bot._step(o,'act'),original.size)
        self.assertFalse(bot.turn_events)

    def test_same_crop(self):
        from types import SimpleNamespace
        env,bot=self.driver()
        original=env['Image'].new('RGB',(1700,1080),(105,112,85))
        original.paste('yellow',(25,28,1625,1028))
        o=SimpleNamespace(image=original,info=dict(controls='tap a tile'))
        box=bot.fbox
        result=bot._step(o,'act')
        self.assertEqual(result.getpixel((0,0)),(255,255,0))
        self.assertEqual(result.getpixel((1183,735)),(255,255,0))
        self.assertEqual(bot.fbox,box)
        self.assertEqual(original.getpixel((0,0)),(105,112,85))
        bot.fbox=bot.box=None
        self.assertNotIsInstance(bot._step(o,'act'),tuple)
        self.assertIsNone(bot.view_box)

    def test_fallbacks(self):
        from types import SimpleNamespace
        env,bot=self.driver()
        frame=env['Image'].new('RGB',(1700,1080))
        o=SimpleNamespace(image=frame,info=dict(controls='click'))
        bot.fbox=bot.box=(23,98,290,420)
        self.assertEqual(bot._step(o,'act'),frame.size)
        self.assertFalse(bot.turn_events)
        with self.assertRaises(ValueError):
            bot._step(o,'raise')
        with self.assertRaises(ValueError):
            bot._plan_request(None,0,'')
        self.assertFalse(bot.area_active or bot.area_plan)
        self.assertEqual(bot._view(frame),frame.size)
