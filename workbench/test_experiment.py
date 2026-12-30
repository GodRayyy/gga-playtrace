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
        scope=vars(offline._candidate()[0]).copy()
        exec((build.HERE/'src/strategy.py').read_text(),scope)
        return SimpleNamespace(**scope)

    def test_prompt_controls(self):
        ns=self.config()
        for s in ('click on a flag','Clicking a piece','Right-click','Use the mouse','Drag items','Tap when ready'):
            self.assertTrue(ns.pointer_task(s))
        for s in (None,'','WASD','Press Space to jump','The tapestry starts here'):
            self.assertFalse(ns.pointer_task(s))

    def test_empty_and_unsupported(self):
        import sys
        import numpy as np
        from unittest.mock import patch
        ns=self.config()
        self.assertEqual(ns.patch_note([]),'')
        for frame in (None,np.zeros((80,80)),np.zeros((24,128,3)),np.zeros((80,80,4)),np.full((80,80,3),220)):
            self.assertEqual(ns.visible_patches(frame),[])
        with patch.dict(sys.modules,{'cv2':None}):
            self.assertEqual(ns.visible_patches(np.zeros((256,128,3))),[])

    def test_group_centers(self):
        ns=self.config()
        out=ns.patch_note([('red',55,317),('wide blue',830,451),('red',584,62)])
        self.assertIn('red (55,317) (584,62)\nwide blue (830,451)',out)
        self.assertLess(len(out),200)

    def test_area_bounds(self):
        from PIL import Image,ImageDraw
        try:
            import cv2
        except (ImportError,OSError):
            self.skipTest('Optional OpenCV')
        ns=self.config()
        im=Image.new('RGB',(801,450),(12,15,26))
        d=ImageDraw.Draw(im)
        for x in range(30,790,70):
            d.ellipse((x-12,118,x+12,142),fill=(234,28,24))
        items=ns.detail_patches(im)
        self.assertEqual(len(items),8)
        for name,x,y in items:
            self.assertEqual(name,'red')
            self.assertIn(x,range(1000))
            self.assertLess(abs(y-290),5)

    def test_actor_only(self):
        from unittest.mock import patch
        from PIL import Image
        ns=self.config()
        bot=ns.ExperimentQwen()
        pic=Image.new('RGB',(1100,760),(10,12,28))
        region=(166,170,726,600)
        template='brief\nact'
        calls=[]
        def find(image):
            calls.append(image.size)
            return [('blue',110,755)]
        source=ns.ExperimentQwen._act_prompt.__globals__
        with patch.object(offline.RecordedAgent,'_act_prompt',lambda *args:template,create=True),patch.dict(source,detail_patches=find):
            self.assertEqual(bot._act_prompt({'controls':'Click'},1.,'',None),template)
            bot.fbox=region
            bot.patch_frame=pic
            self.assertEqual(bot._act_prompt({'controls':'Arrow keys'},1.,'',None),template)
            self.assertFalse(calls)
            got=bot._act_prompt({'controls':'Click'},1.,'',None)
            self.assertEqual(got,'brief\n'+ns.patch_note([('blue',110,755)])+'\nact')
            self.assertEqual(calls,[(560,430)])
            self.assertEqual(bot.turn_events,[dict(kind='decision',source='color-centers',count=1)])
            bot._new_game()
            self.assertEqual(bot.turn_events,[])
            self.assertIsNone(bot.patch_frame)

    def test_release_after_error(self):
        from unittest.mock import patch
        ns=self.config()
        bot=ns.ExperimentQwen()
        def abort(self,*args):
            self.patch_frame=object()
            raise RuntimeError('stop')
        with patch.object(offline.RecordedAgent,'_step',abort),self.assertRaisesRegex(RuntimeError,'stop'):
            bot._step(None,None)
        self.assertIsNone(bot.patch_frame)

    def test_pair_geometry(self):
        from PIL import Image,ImageDraw
        try:
            import cv2
        except (ImportError,OSError):
            self.skipTest('Optional OpenCV')
        ns=self.config()
        for scale in (1,2,4):
            img=Image.new('RGB',(600*scale,320*scale),(58,92,119))
            pen=ImageDraw.Draw(img)
            def square(x,y,c):
                pen.rectangle((x*scale,y*scale,(x+12)*scale-1,(y+12)*scale-1),fill=c)
            for x in (30,185,358,523):
                square(x,20,'yellow')
                square(x,32,'blue')
                square(x,190,'red')
                square(x+12,190,'lime')
            hits=ns.detail_patches(img)
            self.assertEqual(len(hits),8)
            sampling=.5*(-(-img.width//800))/scale if scale>2 else 0
            for j,x in enumerate((30,185,358,523)):
                for tag,u,v,a,b in ((*hits[2*j],x+6,32),(*hits[2*j+1],x+12,196)):
                    self.assertEqual(tag,'yellow over blue' if b==32 else 'red beside green')
                    self.assertAlmostEqual(u*600/999,a,delta=sampling+300/999)
                    self.assertAlmostEqual(v*320/999,b,delta=sampling+160/999)

    def test_quiet_and_crowded(self):
        from PIL import Image,ImageDraw
        from unittest.mock import patch
        import sys
        ns=self.config()
        for mode in ('RGBA','L','RGB'):
            self.assertEqual(ns.compact_colors(Image.new(mode,(400,300))),[])
        img=Image.new('RGB',(640,480))
        pen=ImageDraw.Draw(img)
        for i in range(26):
            x,y=20+i%8*76,20+i//8*100
            pen.rectangle((x,y,x+13,y+13),fill='blue')
            pen.rectangle((x,y+14,x+13,y+27),fill='red' if i%2 else 'yellow')
            if i==3:
                self.assertEqual(ns.compact_colors(img),[])
        with patch.dict(sys.modules,{'cv2':None}):
            self.assertEqual(ns.detail_patches(img),[])
        try:
            import cv2
        except (ImportError,OSError):
            self.skipTest('Optional OpenCV')
        hits=ns.detail_patches(img)
        self.assertEqual(len(hits),len(set(hits)))
        self.assertEqual(len(hits),20)
        self.assertTrue(all(label in ('blue over yellow','blue over red') for label,x,y in hits))

    def test_far_apart_hues_are_not_joined(self):
        from PIL import Image,ImageDraw
        ns=self.config()
        image=Image.new('RGB',(520,288))
        pen=ImageDraw.Draw(image)
        for i in range(16):
            x,y=48+i%4*104,24+i//4*72
            pen.rectangle((x,y,x+10,y+10),fill=('red','yellow','blue')[i%3])
        self.assertEqual(ns.compact_colors(image),[])
        self.assertLessEqual(len(ns.detail_patches(image)),8)
